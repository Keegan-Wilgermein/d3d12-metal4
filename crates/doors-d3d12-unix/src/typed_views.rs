//! Typed buffer views (`Buffer<float4>`, `RWBuffer<uint>`), kept exactly as long as a
//! descriptor names one.
//!
//! Metal reads a typed buffer through a texture-buffer view, and a view can only start up to
//! 255 elements before the descriptor's address, so every new offset into a buffer needs its own
//! view. Games write such descriptors at a new offset every frame (ring buffers of per-frame
//! data), so views kept for the life of their buffer pile up without end.
//!
//! D3D12 descriptors own nothing, but every write into a CBV/SRV/UAV slot comes through this
//! layer (`Create*View`, `CopyDescriptors*`), and heaps start zeroed. So each write tells
//! [`wrote`] what the slot held and what it holds now, and each view counts the slots naming it.
//! A view no slot names is released after [`GRACE`], long enough for GPU work already submitted
//! with it to finish (D3D12 forbids changing descriptors in-flight work uses), and is revived if
//! the same view is wanted again before then.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use doors_d3d12::resource::{Descriptor, Texture};

/// How long a view no descriptor names is kept.
const GRACE: Duration = Duration::from_secs(2);

/// The buffer object, DXGI format, byte offset, elements and UAV-ness of a view.
pub type Key = (u64, u32, u64, u64, bool);

struct Entry {
    key: Key,
    view: Texture,
    skip: u32,
    /// Descriptor slots naming this view.
    slots: u64,
    /// When `slots` last fell to zero (or the view was made).
    unused_since: Option<Instant>,
}

struct Registry {
    by_id: HashMap<u64, Entry>,
    by_key: HashMap<Key, u64>,
    last_sweep: Instant,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut guard = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(|| Registry { by_id: HashMap::new(), by_key: HashMap::new(), last_sweep: Instant::now() });
    f(reg)
}

/// The view for `key`, made by `make` (view and element offset) if there is none.
pub fn get_or_make(key: Key, make: impl FnOnce() -> Option<(Texture, u32)>) -> Option<(Texture, u32)> {
    with(|reg| {
        if let Some(e) = reg.by_key.get(&key).and_then(|id| reg.by_id.get(id)) {
            return Some((e.view.clone(), e.skip));
        }
        let (view, skip) = make()?;
        let id = view.resource_id();
        reg.by_key.insert(key, id);
        reg.by_id.insert(id, Entry { key, view: view.clone(), skip, slots: 0, unused_since: Some(Instant::now()) });
        sweep(reg);
        Some((view, skip))
    })
}

/// A view of ours by its resource ID.
pub fn by_id(id: u64) -> Option<Texture> {
    with(|reg| reg.by_id.get(&id).map(|e| e.view.clone()))
}

/// The typed buffer view a descriptor names (its resource ID), if it names one.
fn named(d: &Descriptor) -> Option<u64> {
    (d.metadata >> 63 == 1 && d.texture_view_id != 0).then_some(d.texture_view_id)
}

/// A CBV/SRV/UAV slot that held `old` now holds `new`.
pub fn wrote(old: &Descriptor, new: &Descriptor) {
    let (old, new) = (named(old), named(new));
    if old == new {
        return;
    }
    with(|reg| {
        if let Some(e) = new.and_then(|id| reg.by_id.get_mut(&id)) {
            e.slots += 1;
            e.unused_since = None;
        }
        if let Some(e) = old.and_then(|id| reg.by_id.get_mut(&id)) {
            e.slots = e.slots.saturating_sub(1);
            if e.slots == 0 {
                e.unused_since = Some(Instant::now());
            }
        }
        sweep(reg);
    });
}

/// A slot holding `d` went away with its heap.
pub fn forgot(d: &Descriptor) {
    wrote(d, &Descriptor::default());
}

/// Releases views unnamed for longer than [`GRACE`], at most once a second.
fn sweep(reg: &mut Registry) {
    let now = Instant::now();
    if now.duration_since(reg.last_sweep) < Duration::from_secs(1) {
        return;
    }
    reg.last_sweep = now;
    let old: Vec<u64> = reg
        .by_id
        .iter()
        .filter(|(_, e)| e.slots == 0 && e.unused_since.is_some_and(|t| now.duration_since(t) >= GRACE))
        .map(|(id, _)| *id)
        .collect();
    for id in old {
        if let Some(e) = reg.by_id.remove(&id) {
            reg.by_key.remove(&e.key);
        }
    }
}

/// Views alive now (for tests and the object census).
pub fn live() -> usize {
    with(|reg| reg.by_id.len())
}
