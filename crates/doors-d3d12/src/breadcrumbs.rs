//! GPU breadcrumbs (`DOORS_D3D12_BREADCRUMBS=1`): finding the command a GPU hang is stuck on.
//!
//! When a game's GPU work times out, Metal says only that a commit failed. With breadcrumbs on,
//! every encoder (render pass or compute encoder) writes a timestamp as it ends, into the next
//! slot of a ring of counter heaps every list shares, and its recording keeps a summary of what
//! the encoder ran: its draws, dispatches and clears, by pipeline
//! ([`label`](crate::metal4::Pipeline::label)). When Metal reports a failed commit, its
//! recordings' slots are read back on the CPU: the first encoder with no timestamp is the one
//! that didn't finish, and it's logged.
//!
//! One precise timestamp per encoder, at its end, costs little. One per draw split every render
//! pass (tried: Satisfactory slowed to a crawl); a relaxed one may be taken as the encoder
//! starts, so a hung encoder would look finished.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4ComputeCommandEncoder, MTL4CounterHeap, MTL4CounterHeapDescriptor, MTL4CounterHeapType, MTL4RenderCommandEncoder,
    MTL4TimestampGranularity, MTLDevice, MTLRenderStages,
};

use crate::metal4::CommandList;

/// Entries per counter heap (Metal's limit).
const HEAP: usize = 4096;
/// Heaps the breadcrumbs share. A process gets only 32 counter heaps, and the game's own
/// timestamp queries need some.
const HEAPS: usize = 8;

/// Whether `DOORS_D3D12_BREADCRUMBS` is set.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DOORS_D3D12_BREADCRUMBS").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// The breadcrumb slots every list writes into, taken in turn.
struct Ring {
    heaps: Vec<Retained<ProtocolObject<dyn MTL4CounterHeap>>>,
    next: AtomicUsize,
    /// Timestamp ticks per second.
    frequency: u64,
}

// SAFETY: Metal counter heaps may be used from any thread.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

fn ring(device: &ProtocolObject<dyn MTLDevice>) -> Option<&'static Ring> {
    static RING: OnceLock<Option<Ring>> = OnceLock::new();
    RING.get_or_init(|| {
        let d = MTL4CounterHeapDescriptor::new();
        d.setType(MTL4CounterHeapType::Timestamp);
        // SAFETY: within Metal's limit.
        unsafe { d.setCount(HEAP) };
        let heaps: Vec<_> = (0..HEAPS).filter_map(|_| device.newCounterHeapWithDescriptor_error(&d).ok()).collect();
        if heaps.is_empty() {
            crate::unsupported!("breadcrumbs: no counter heaps");
            return None;
        }
        Some(Ring { heaps, next: AtomicUsize::new(0), frequency: device.queryTimestampFrequency().max(1) })
    })
    .as_ref()
}

/// One recording's breadcrumbs: which ring slot each command wrote, and what it was.
pub struct Crumbs {
    ring: &'static Ring,
    slots: Mutex<Vec<(usize, String)>>,
    /// The open encoder's commands so far.
    pending: Mutex<Vec<String>>,
}

impl Crumbs {
    pub(crate) fn new(device: &ProtocolObject<dyn MTLDevice>) -> Option<Arc<Self>> {
        Some(Arc::new(Self { ring: ring(device)?, slots: Mutex::new(Vec::new()), pending: Mutex::new(Vec::new()) }))
    }

    /// The first command that didn't finish, if the GPU stopped partway through.
    pub fn report(&self) -> Option<String> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = |slot: usize| {
            let heap = &self.ring.heaps[slot / HEAP];
            // SAFETY: one entry within the heap; the commit it belongs to has failed.
            let data = unsafe { heap.resolveCounterRange(NSRange { location: slot % HEAP, length: 1 }) }?;
            Some(u64::from_le_bytes(data.to_vec().get(..8)?.try_into().ok()?))
        };
        let stamps: Vec<u64> = slots.iter().map(|(slot, _)| stamp(*slot).unwrap_or(0)).collect();
        if let Some(first) = stamps.iter().position(|&t| t == 0) {
            let before = if first == 0 { "first in its list".to_owned() } else { format!("after {}", slots[first - 1].1) };
            return Some(format!("encoder {} of {} didn't finish: {} ({before})", first + 1, slots.len(), slots[first].1));
        }
        // Every encoder has a timestamp, but a compute encoder's may be written before its
        // dispatches finish: then the slow one shows as the longest gap between timestamps.
        let (i, gap) = stamps.windows(2).enumerate().map(|(i, w)| (i + 1, w[1].saturating_sub(w[0]))).max_by_key(|&(_, g)| g)?;
        let ms = gap as f64 * 1000.0 / self.ring.frequency as f64;
        if ms < 100.0 {
            return None;
        }
        Some(format!(
            "all {} encoders finished; the slowest gap, {ms:.1} ms, ends at encoder {}: {} (after {})",
            slots.len(),
            i + 1,
            slots[i].1,
            slots[i - 1].1
        ))
    }
}

impl Crumbs {
    /// The first and last timestamps of this recording's encoders, in seconds, and how many.
    pub fn span(&self) -> Option<(f64, f64, usize)> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last) = (slots.first()?.0, slots.last()?.0);
        let stamp = |slot: usize| {
            let heap = &self.ring.heaps[slot / HEAP];
            // SAFETY: one entry within the heap; the commit is done.
            let data = unsafe { heap.resolveCounterRange(NSRange { location: slot % HEAP, length: 1 }) }?;
            Some(u64::from_le_bytes(data.to_vec().get(..8)?.try_into().ok()?))
        };
        let f = self.ring.frequency as f64;
        let (a, b) = (stamp(first)?, stamp(last)?);
        (a != 0 && b != 0).then(|| (a as f64 / f, b as f64 / f, slots.len()))
    }

    /// Each encoder's end, in milliseconds, with its label, in the order they were recorded.
    pub fn ends(&self) -> Vec<(f64, String)> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = |slot: usize| {
            let heap = &self.ring.heaps[slot / HEAP];
            // SAFETY: one entry within the heap; the commit is done.
            let data = unsafe { heap.resolveCounterRange(NSRange { location: slot % HEAP, length: 1 }) }?;
            Some(u64::from_le_bytes(data.to_vec().get(..8)?.try_into().ok()?)).filter(|&t| t != 0)
        };
        slots.iter().filter_map(|(slot, label)| Some((stamp(*slot)? as f64 * 1000.0 / self.ring.frequency as f64, label.clone()))).collect()
    }

    /// The `n` slowest encoders (time since the timestamp before), with labels.
    pub fn slowest(&self, n: usize) -> Vec<(f64, String)> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = |slot: usize| {
            let heap = &self.ring.heaps[slot / HEAP];
            // SAFETY: one entry within the heap; the commit is done.
            let data = unsafe { heap.resolveCounterRange(NSRange { location: slot % HEAP, length: 1 }) }?;
            Some(u64::from_le_bytes(data.to_vec().get(..8)?.try_into().ok()?))
        };
        let stamps: Vec<u64> = slots.iter().map(|(slot, _)| stamp(*slot).unwrap_or(0)).collect();
        let mut out: Vec<(f64, String)> = (1..stamps.len())
            .filter(|&i| stamps[i] != 0 && stamps[i - 1] != 0)
            .map(|i| (stamps[i].saturating_sub(stamps[i - 1]) as f64 * 1000.0 / self.ring.frequency as f64, slots[i].1.clone()))
            .collect();
        out.sort_by(|a, b| b.0.total_cmp(&a.0));
        out.truncate(n);
        out
    }

    /// Encoders that took over 250 ms (between the timestamp before and theirs), with labels.
    pub fn slow(&self) -> Vec<String> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = |slot: usize| {
            let heap = &self.ring.heaps[slot / HEAP];
            // SAFETY: one entry within the heap; the commit is done.
            let data = unsafe { heap.resolveCounterRange(NSRange { location: slot % HEAP, length: 1 }) }?;
            Some(u64::from_le_bytes(data.to_vec().get(..8)?.try_into().ok()?))
        };
        let stamps: Vec<u64> = slots.iter().map(|(slot, _)| stamp(*slot).unwrap_or(0)).collect();
        let mut out = Vec::new();
        for i in 1..stamps.len() {
            if stamps[i] == 0 || stamps[i - 1] == 0 {
                continue;
            }
            let ms = stamps[i].saturating_sub(stamps[i - 1]) as f64 * 1000.0 / self.ring.frequency as f64;
            if ms > 250.0 && ms < 60_000.0 {
                out.push(format!("{ms:.0} ms: {}", slots[i].1));
            }
        }
        out
    }
}

impl CommandList {
    /// Notes the command just recorded, labelled by `label`, in its encoder's breadcrumb.
    pub(crate) fn crumb(&mut self, label: impl FnOnce() -> String) {
        if let Some(c) = &self.crumbs {
            c.pending.lock().unwrap_or_else(|e| e.into_inner()).push(label());
        }
    }

    /// As an encoder ends: its breadcrumb, if it ran anything noted.
    pub(crate) fn crumb_encoder_end(&mut self) {
        let Some(c) = &self.crumbs else { return };
        let mut commands = std::mem::take(&mut *c.pending.lock().unwrap_or_else(|e| e.into_inner()));
        if commands.is_empty() {
            // Barriers, load-action clears or a resolve: no less able to hang.
            commands.push("nothing noted (clears, resolves or barriers)".to_owned());
        }
        let ring = c.ring;
        let slot = ring.next.fetch_add(1, Ordering::Relaxed) % (ring.heaps.len() * HEAP);
        let (heap, at) = (&ring.heaps[slot / HEAP], slot % HEAP);
        let kind;
        // SAFETY: `at` is within the heap. The slot was last used a whole ring of encoders ago.
        unsafe {
            heap.invalidateCounterRange(NSRange { location: at, length: 1 });
            if let Some(enc) = self.render.as_deref() {
                enc.writeTimestampWithGranularity_afterStage_intoHeap_atIndex(MTL4TimestampGranularity::Precise, MTLRenderStages::Fragment, heap, at);
                kind = "render pass";
            } else if let Some(enc) = self.compute.as_deref() {
                enc.writeTimestampWithGranularity_intoHeap_atIndex(MTL4TimestampGranularity::Precise, heap, at);
                kind = "compute encoder";
            } else {
                return;
            }
        }
        c.slots.lock().unwrap_or_else(|e| e.into_inner()).push((slot, summary(kind, &commands)));
    }

    /// This recording's breadcrumbs, for reporting a failed commit.
    pub(crate) fn crumbs(&self) -> Option<Arc<Crumbs>> {
        self.crumbs.clone()
    }
}

const _: fn(&ProtocolObject<dyn MTL4ComputeCommandEncoder>) = |_| {};
const _: fn(&ProtocolObject<dyn MTL4RenderCommandEncoder>) = |_| {};

/// An encoder's commands in brief: how many, and each pipeline with how many it ran.
fn summary(kind: &str, commands: &[String]) -> String {
    let mut by_pipeline: Vec<(&str, usize)> = Vec::new();
    for c in commands {
        let pipeline = c.rsplit_once(" of ").map_or(c.as_str(), |(_, p)| p);
        match by_pipeline.iter_mut().find(|(p, _)| *p == pipeline) {
            Some((_, n)) => *n += 1,
            None => by_pipeline.push((pipeline, 1)),
        }
    }
    let list: Vec<String> = by_pipeline.iter().take(12).map(|(p, n)| format!("{n}x [{p}]")).collect();
    let more = if by_pipeline.len() > 12 { format!(" and {} more pipelines", by_pipeline.len() - 12) } else { String::new() };
    format!("{kind} of {} commands (first {}, last {}): {}{more}", commands.len(), commands[0], commands[commands.len() - 1], list.join(", "))
}
