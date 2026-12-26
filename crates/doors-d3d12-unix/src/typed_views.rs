//! Typed buffer views (`Buffer<float4>`, `RWBuffer<uint>`), kept as long as their buffer lives
//! and a descriptor names one.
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
//!
//! A view also keeps its buffer allocated, and with it the whole heap the buffer was placed in.
//! Games free buffers and leave the descriptors of them as they are, so once the buffer is
//! released ([`gone`]) its views go too, named or not. Their resource IDs are then used again for
//! new views, which old slots name as well as the new ones: so slots are counted for each ID,
//! whether there's a view with it or not.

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
    /// When the last slot naming it was overwritten, or the view was made, or its buffer went.
    unused_since: Option<Instant>,
    /// Its buffer went.
    dead: bool,
}

struct Registry {
    by_id: HashMap<u64, Entry>,
    by_key: HashMap<Key, u64>,
    /// The resource IDs of each buffer's views.
    of_buffer: HashMap<u64, Vec<u64>>,
    /// How many descriptor slots name each resource ID, where any do.
    slots: HashMap<u64, u64>,
    last_sweep: Instant,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut guard = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(|| Registry { by_id: HashMap::new(), by_key: HashMap::new(), of_buffer: HashMap::new(), slots: HashMap::new(), last_sweep: Instant::now() });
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
        reg.of_buffer.entry(key.0).or_default().push(id);
        // Slots may name it already, from when another view had its ID.
        let unused_since = (!reg.slots.contains_key(&id)).then(Instant::now);
        reg.by_id.insert(id, Entry { key, view: view.clone(), skip, unused_since, dead: false });
        sweep(reg);
        Some((view, skip))
    })
}

/// A view of ours by its resource ID.
pub fn by_id(id: u64) -> Option<Texture> {
    with(|reg| reg.by_id.get(&id).map(|e| e.view.clone()))
}

/// The typed buffer or counter view a descriptor names (its resource ID), if it names one.
fn named(d: &Descriptor) -> Option<u64> {
    d.buffer_view()
}

/// A CBV/SRV/UAV slot that held `old` now holds `new`.
pub fn wrote(old: &Descriptor, new: &Descriptor) {
    let (old, new) = (named(old), named(new));
    if old == new {
        return;
    }
    with(|reg| {
        if let Some(id) = new {
            *reg.slots.entry(id).or_insert(0) += 1;
            if let Some(e) = reg.by_id.get_mut(&id).filter(|e| !e.dead) {
                e.unused_since = None;
            }
        }
        if let Some(id) = old
            && let Some(n) = reg.slots.get_mut(&id)
        {
            *n -= 1;
            if *n == 0 {
                reg.slots.remove(&id);
                if let Some(e) = reg.by_id.get_mut(&id).filter(|e| !e.dead) {
                    e.unused_since = Some(Instant::now());
                }
            }
        }
        sweep(reg);
    });
}

/// A slot holding `d` went away with its heap.
pub fn forgot(d: &Descriptor) {
    wrote(d, &Descriptor::default());
}

/// The game released `buffer` (its object's ID): its views go after [`GRACE`], whatever still
/// names them.
pub fn gone(buffer: u64) {
    with(|reg| {
        for id in reg.of_buffer.remove(&buffer).unwrap_or_default() {
            if let Some(e) = reg.by_id.get_mut(&id) {
                e.dead = true;
                e.unused_since = Some(Instant::now());
                reg.by_key.remove(&e.key);
            }
        }
        sweep(reg);
    });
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
        .filter(|(_, e)| e.unused_since.is_some_and(|t| now.duration_since(t) >= GRACE))
        .map(|(id, _)| *id)
        .collect();
    for id in old {
        if let Some(e) = reg.by_id.remove(&id)
            && !e.dead
        {
            reg.by_key.remove(&e.key);
            if let Some(ids) = reg.of_buffer.get_mut(&e.key.0) {
                ids.retain(|i| *i != id);
                if ids.is_empty() {
                    reg.of_buffer.remove(&e.key.0);
                }
            }
        }
    }
}

/// Views alive now (for tests and the object census).
pub fn live() -> usize {
    with(|reg| reg.by_id.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use doors_d3d12::metal4::Device;
    use doors_d3d12::state::Storage;

    /// Lets [`GRACE`] pass, and sweeps.
    fn later() {
        with(|reg| {
            for t in reg.by_id.values_mut().filter_map(|e| e.unused_since.as_mut()) {
                *t -= GRACE;
            }
            reg.last_sweep -= Duration::from_secs(1);
            sweep(reg);
        });
    }

    #[test]
    fn views_last_while_they_are_named_and_their_buffer_lives() {
        if !doors_d3d12::shader::available() {
            return;
        }
        let Ok(dev) = Device::new() else { return };
        const R32_UINT: u32 = 42;
        let none = Descriptor::default();
        // As `Resource::typed_buffer` does.
        let view = |b: &doors_d3d12::metal4::Buffer| {
            let (t, skip) = get_or_make((b.object_id(), R32_UINT, 0, 16, false), || dev.typed_buffer_view(b, R32_UINT, 0, 16, false).ok()).unwrap();
            Descriptor::typed_buffer(b.gpu_address(), &t, skip)
        };
        let before = live();
        let buffer = dev.buffer(4096, Storage::Private).unwrap();
        let d = view(&buffer);
        wrote(&none, &d);
        wrote(&none, &d);
        later();
        assert_eq!(live(), before + 1, "named twice");
        wrote(&d, &none);
        later();
        assert_eq!(live(), before + 1, "named once");
        wrote(&d, &none);
        assert_eq!(live(), before + 1, "work that uses it may still run");
        later();
        assert_eq!(live(), before, "not named");

        // A slot goes on naming a view whose buffer is released.
        let stale = view(&buffer);
        wrote(&none, &stale);
        gone(buffer.object_id());
        assert_eq!(live(), before + 1, "work that uses it may still run");
        later();
        assert_eq!(live(), before, "its buffer is gone");

        // New views until one gets the same ID (Metal uses them again), named by another slot.
        let id = stale.buffer_view().unwrap();
        let (mut others, mut again) = (Vec::new(), None);
        for _ in 0..64 {
            let b = dev.buffer(4096, Storage::Private).unwrap();
            let d = view(&b);
            wrote(&none, &d);
            others.push((b, d));
            if d.buffer_view() == Some(id) {
                again = Some(d);
                break;
            }
        }
        let n = live();
        wrote(&stale, &none);
        later();
        assert_eq!(live(), n, "overwriting the stale slot takes nothing from the new view");
        if let Some(d) = again {
            wrote(&d, &none);
            later();
            assert_eq!(live(), n - 1);
        }
        eprintln!("the ID came back: {}", again.is_some());
        for (b, _) in &others {
            gone(b.object_id());
        }
        later();
        assert_eq!(live(), before);
    }
}
