//! Pipelines a game makes but doesn't draw with.
//!
//! Games make every pipeline they might need while loading: Horizon Zero Dawn 26,000 of them,
//! which came to about 1.5 GB of Metal objects on a Mac with 16 GB. So a pipeline that isn't
//! bound soon after it's made is let go of, and made again when it is. That's quick: its shaders
//! are in Doors' disk cache, and Metal keeps the GPU code it compiled the first time.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLRenderPipelineState;

pub(crate) type Metal = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// How many of the newest unbound pipelines are kept: a game often binds one right away.
/// `DOORS_D3D12_SPARE_PIPELINES` changes it; with 0, each is made again when it's bound.
fn newest() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DOORS_D3D12_SPARE_PIPELINES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256))
}

struct Inner {
    /// Once it's been bound, for good.
    bound: OnceLock<Metal>,
    /// Until then, while it's among the newest.
    fresh: Mutex<Option<Metal>>,
    make: Option<Box<dyn Fn() -> Metal + Send + Sync>>,
}

// SAFETY: render pipeline states may be used and released from any thread.
unsafe impl Send for Inner {}
// SAFETY: as above.
unsafe impl Sync for Inner {}

/// A Metal render pipeline that may have to be made again. Cloning shares it.
#[derive(Clone)]
pub(crate) struct State(Arc<Inner>);

impl From<Metal> for State {
    /// One that's always kept.
    fn from(state: Metal) -> Self {
        let bound = OnceLock::new();
        let _ = bound.set(state);
        Self(Arc::new(Inner { bound, fresh: Mutex::new(None), make: None }))
    }
}

/// Pipelines made again, and the microseconds that took, together and at most.
static AGAIN: AtomicU64 = AtomicU64::new(0);
static TIME: AtomicU64 = AtomicU64::new(0);
static LONGEST: AtomicU64 = AtomicU64::new(0);

/// Those since the last call, for [`crate::pass_stats`].
pub(crate) fn made_again() -> [u64; 3] {
    [&AGAIN, &TIME, &LONGEST].map(|n| n.swap(0, Ordering::Relaxed))
}

static NEW: Mutex<VecDeque<Weak<Inner>>> = Mutex::new(VecDeque::new());

impl State {
    /// One that `make` can make again.
    pub fn spare(state: Metal, make: impl Fn() -> Metal + Send + Sync + 'static) -> Self {
        let inner = Arc::new(Inner { bound: OnceLock::new(), fresh: Mutex::new(Some(state)), make: Some(Box::new(make)) });
        let old = {
            let mut new = NEW.lock().unwrap_or_else(|e| e.into_inner());
            new.push_back(Arc::downgrade(&inner));
            if new.len() > newest() { new.pop_front() } else { None }
        };
        if let Some(old) = old.and_then(|o| o.upgrade()) {
            old.let_go();
        }
        Self(inner)
    }

    /// The pipeline, to bind.
    pub fn get(&self) -> &Metal {
        self.0.bound.get_or_init(|| {
            let fresh = self.0.fresh.lock().unwrap_or_else(|e| e.into_inner()).take();
            fresh.unwrap_or_else(|| {
                let start = std::time::Instant::now();
                let made = self.0.make.as_ref().expect("a pipeline that isn't bound can be made")();
                let took = start.elapsed().as_micros() as u64;
                AGAIN.fetch_add(1, Ordering::Relaxed);
                TIME.fetch_add(took, Ordering::Relaxed);
                LONGEST.fetch_max(took, Ordering::Relaxed);
                made
            })
        })
    }

    #[cfg(test)]
    pub fn let_go(&self) {
        self.0.let_go();
    }

    /// Whether there's a Metal pipeline now.
    #[cfg(test)]
    pub fn is_held(&self) -> bool {
        self.0.bound.get().is_some() || self.0.fresh.lock().unwrap().is_some()
    }
}

impl Inner {
    fn let_go(&self) {
        // Dropped after the lock is released.
        let _state = self.fresh.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}
