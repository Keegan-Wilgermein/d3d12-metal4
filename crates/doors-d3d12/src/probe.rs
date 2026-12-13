//! A debugging probe (`DOORS_D3D12_PROBE_PS=<pixel shader id>`, with breadcrumbs on): at draws
//! with that pixel shader, follows the root arguments' GPU addresses back to CPU-visible memory
//! and logs what a constant buffer there holds, to check the data a shader reads.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

/// The pixel shader id to probe, if any.
pub(crate) fn target() -> Option<&'static str> {
    static T: OnceLock<Option<String>> = OnceLock::new();
    T.get_or_init(|| std::env::var("DOORS_D3D12_PROBE_PS").ok().filter(|s| !s.is_empty())).as_deref()
}

struct Map(BTreeMap<u64, (u64, usize, Retained<ProtocolObject<dyn MTLBuffer>>)>);
// SAFETY: buffers may be read from any thread; the map is locked.
unsafe impl Send for Map {}

fn map() -> &'static Mutex<Map> {
    static M: OnceLock<Mutex<Map>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(Map(BTreeMap::new())))
}

/// Notes a CPU-visible buffer (kept alive: debugging only).
pub(crate) fn register(buffer: &Retained<ProtocolObject<dyn MTLBuffer>>) {
    if target().is_none() {
        return;
    }
    let start = buffer.gpuAddress();
    let ptr = buffer.contents().as_ptr() as usize;
    map().lock().unwrap_or_else(|e| e.into_inner()).0.insert(start, (buffer.length() as u64, ptr, buffer.clone()));
}

/// `len` bytes at GPU address `va`, if CPU-visible memory holds them.
fn read(va: u64, len: usize) -> Option<Vec<u8>> {
    let m = map().lock().unwrap_or_else(|e| e.into_inner());
    let (&start, &(size, ptr, _)) = m.0.range(..=va).next_back()?;
    if va + len as u64 > start + size {
        return None;
    }
    // SAFETY: inside a live, CPU-visible buffer (kept alive by the map).
    Some(unsafe { std::slice::from_raw_parts((ptr + (va - start) as usize) as *const u8, len) }.to_vec())
}

/// Logs what each GPU address in `root` (a root argument buffer) points at.
pub(crate) fn probe(label: &str, root: &[u8]) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 6 {
        return;
    }
    crate::unsupported!("probe: draw of {label}, {} root bytes", root.len());
    for (i, w) in root.chunks_exact(8).enumerate() {
        let va = u64::from_le_bytes(w.try_into().unwrap());
        if va == 0 {
            continue;
        }
        let describe = |va: u64| -> String {
            match read(va, 1072) {
                Some(b) => {
                    let i32_at = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                    let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                    format!(
                        "reg0 [{:.3} {:.3} {:.3} {:.3}] reg64.x int {} reg65 [{:.3} {:.3} {:.3} {:.3}] reg66 [{:.3} {:.3} {:.3} {:.3}]",
                        f32_at(0), f32_at(4), f32_at(8), f32_at(12), i32_at(1024),
                        f32_at(1040), f32_at(1044), f32_at(1048), f32_at(1052),
                        f32_at(1056), f32_at(1060), f32_at(1064), f32_at(1068)
                    )
                }
                None => match read(va, 24) {
                    Some(_) => "CPU-visible, under 1072 bytes".to_owned(),
                    None => "not CPU-visible".to_owned(),
                },
            }
        };
        let mut line = format!("probe:   root word {i} = {va:#x}: {}", describe(va));
        // A descriptor table: its first descriptor's address.
        if let Some(d) = read(va, 24) {
            let inner = u64::from_le_bytes(d[..8].try_into().unwrap());
            if inner != 0 && inner != va {
                line += &format!(" | as a table, descriptor 0 -> {inner:#x}: {}", describe(inner));
            }
        }
        crate::unsupported!("{line}");
    }
}
