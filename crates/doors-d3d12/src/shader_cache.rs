//! A cache of converted shaders, so `Create*PipelineState` doesn't run Metal Shader Converter
//! again for DXIL it has seen.
//!
//! Metal caches its own GPU compiles across launches already (measured: about 0.8 ms cold,
//! 0.05–0.2 ms after). The DXIL-to-Metal conversion has no such cache. It costs about 1 ms
//! for small shaders and tens of ms for large ones, which is where first-use hitches come from.
//!
//! - Memory: games build many pipelines from the same shader (one vertex shader with many pixel
//!   shaders), so conversions are kept for the process. The memory layer is capped at
//!   [`MEMORY_LIMIT`], oldest out first, so a game with thousands of shaders doesn't grow
//!   without bound. Anything evicted is still on disk, 26 µs away.
//! - Disk: `~/Library/Caches/Doors/d3d12-shaders`, or `DOORS_D3D12_SHADER_CACHE` (`off`
//!   disables it). Entries are written to a temporary name and renamed into place, so a crash
//!   never leaves a half-written one. A damaged or foreign entry is ignored and converted again.
//!   Once per process, on a background thread, the folder is pruned to [`DISK_TRIM_TO`] when it
//!   holds more than [`DISK_LIMIT`]. The oldest entries go first.
//!
//! The key is a SHA-256 of everything that affects the output: the DXIL, the entry point, the
//! stage, the root signature, and the converter library's identity (path, size and modification
//! time), so a Metal Shader Converter update starts a fresh cache.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use sha2::{Digest, Sha256};

use crate::shader::{Converted, Stage};

pub(crate) type Key = [u8; 32];

const MAGIC: &[u8; 8] = b"DRSC0003";

/// When the disk layer exceeds this, it's trimmed to [`DISK_TRIM_TO`].
pub const DISK_LIMIT: u64 = 1 << 30;
pub const DISK_TRIM_TO: u64 = 768 << 20;

/// Deletes the entries used longest ago in `dir` until it holds at most `trim_to` bytes, if it holds more
/// than `limit`. Returns the bytes left.
pub fn prune(dir: &std::path::Path, limit: u64, trim_to: u64) -> u64 {
    let Ok(read) = std::fs::read_dir(dir) else { return 0 };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = read
        .filter_map(|e| {
            let e = e.ok()?;
            let m = e.metadata().ok()?;
            m.is_file().then(|| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    if total <= limit {
        return total;
    }
    files.sort();
    for (modified, len, path) in files {
        if total <= trim_to {
            break;
        }
        // Used since the folder was listed: a pipeline may need it again.
        if std::fs::metadata(&path).and_then(|m| m.modified()).is_ok_and(|now| now != modified) {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= len;
        }
    }
    total
}

/// Bytes of metallib the memory layer keeps at most.
pub const MEMORY_LIMIT: usize = 64 << 20;

#[derive(Default)]
struct Memory {
    entries: HashMap<Key, Converted>,
    /// Insertion order, for eviction.
    order: VecDeque<Key>,
    bytes: usize,
}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);
static DIR_OVERRIDE: Mutex<Option<Option<PathBuf>>> = Mutex::new(None);

/// Hits and misses so far, for diagnostics and tests: (memory hits, disk hits, conversions).
static STATS: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));

fn converter_identity() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let path = crate::shader::library_path();
        let meta = std::fs::metadata(&path).ok();
        let modified = meta.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        format!("{}:{}:{:?}", path.display(), meta.map_or(0, |m| m.len()), modified)
    })
}

pub(crate) fn key(dxil: &[u8], entry: &str, stage: Stage, root_signature: Option<&Key>) -> Key {
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update(crate::dxil_patch::VERSION.to_le_bytes());
    h.update(converter_identity().as_bytes());
    h.update([stage as u8]);
    h.update((entry.len() as u64).to_le_bytes());
    h.update(entry.as_bytes());
    match root_signature {
        Some(k) => {
            h.update([1]);
            h.update(k);
        }
        None => h.update([0]),
    }
    h.update(dxil);
    h.finalize().into()
}

/// Hashes a parsed root signature (its `Debug` form is a complete, stable rendering of it).
pub(crate) fn root_signature_key(rs: &crate::root_signature::RootSignature) -> Key {
    Sha256::digest(format!("{rs:?}").as_bytes()).into()
}

pub(crate) fn dir() -> Option<PathBuf> {
    if let Some(d) = DIR_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return d;
    }
    match std::env::var_os("DOORS_D3D12_SHADER_CACHE") {
        Some(v) if v == "off" || v == "0" => None,
        Some(v) => Some(PathBuf::from(v)),
        None => std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/Doors/d3d12-shaders")),
    }
}

/// Points the disk cache somewhere else (`Some(None)` turns it off), for tests and front ends.
pub fn set_dir(dir: Option<Option<PathBuf>>) {
    *DIR_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = dir;
}

/// (memory hits, disk hits, conversions) so far.
pub fn stats() -> (u64, u64, u64) {
    *STATS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Empties the memory layer (the disk layer stays), for tests and benchmarks.
/// Tests that clear or measure the shared memory layer take turns through this.
#[cfg(test)]
pub(crate) static TEST_TURN: Mutex<()> = Mutex::new(());

pub fn clear_memory() {
    *MEMORY.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn hex(key: &Key) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn get(key: &Key) -> Option<Converted> {
    if let Some(c) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.entries.get(key)) {
        STATS.lock().unwrap_or_else(|e| e.into_inner()).0 += 1;
        return Some(c.clone());
    }
    let path = dir()?.join(hex(key));
    let bytes = std::fs::read(&path).ok()?;
    let converted = Converted { cached: Some(*key), ..decode(&bytes)? };
    // Pruning takes the ones used longest ago.
    let _ = std::fs::File::open(&path).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    STATS.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
    remember(*key, &converted);
    Some(converted)
}

/// Whether [`get`] can find it on disk.
pub(crate) fn stored(key: &Key) -> bool {
    dir().is_some_and(|d| d.join(hex(key)).is_file())
}

fn remember(key: Key, converted: &Converted) {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let m = guard.get_or_insert_with(Memory::default);
    match m.entries.insert(key, converted.clone()) {
        None => m.order.push_back(key),
        // The same key again: its old size goes.
        Some(old) => m.bytes -= old.metallib.len(),
    }
    m.bytes += converted.metallib.len();
    while m.bytes > MEMORY_LIMIT {
        let Some(old) = m.order.pop_front() else { break };
        if let Some(c) = m.entries.remove(&old) {
            m.bytes -= c.metallib.len();
        }
    }
}

/// Bytes of metallib held in memory now.
pub fn memory_bytes() -> usize {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.bytes)
}

pub(crate) fn put(key: &Key, converted: &Converted) {
    STATS.lock().unwrap_or_else(|e| e.into_inner()).2 += 1;
    remember(*key, converted);
    let Some(dir) = dir() else { return };
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    static PRUNED: std::sync::Once = std::sync::Once::new();
    PRUNED.call_once(|| {
        let dir = dir.clone();
        std::thread::spawn(move || prune(&dir, DISK_LIMIT, DISK_TRIM_TO));
    });
    let path = dir.join(hex(key));
    let tmp = dir.join(format!("{}.tmp.{}", hex(key), std::process::id()));
    let written = std::fs::File::create(&tmp).and_then(|mut f| f.write_all(&encode(converted)));
    if written.is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn encode(c: &Converted) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let u32 = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    u32(&mut out, c.stage as u32);
    let tg = c.threadgroup.unwrap_or([0; 3]);
    u32(&mut out, u32::from(c.threadgroup.is_some()));
    for v in tg {
        u32(&mut out, v);
    }
    u32(&mut out, u32::from(c.needs_draw_params));
    u32(&mut out, c.vertex_inputs.len() as u32);
    for (name, attr) in &c.vertex_inputs {
        u32(&mut out, name.len() as u32);
        out.extend(name.as_bytes());
        u32(&mut out, *attr);
    }
    u32(&mut out, c.entry.len() as u32);
    out.extend(c.entry.as_bytes());
    u32(&mut out, c.metallib.len() as u32);
    out.extend(&c.metallib);
    out
}

fn decode(bytes: &[u8]) -> Option<Converted> {
    struct R<'a>(&'a [u8]);
    impl R<'_> {
        fn take(&mut self, n: usize) -> Option<&[u8]> {
            let (head, rest) = (self.0.get(..n)?, self.0.get(n..)?);
            self.0 = rest;
            Some(head)
        }
        fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn string(&mut self) -> Option<String> {
            let n = self.u32()? as usize;
            String::from_utf8(self.take(n)?.to_vec()).ok()
        }
    }
    let mut r = R(bytes);
    if r.take(8)? != MAGIC {
        return None;
    }
    let stage = match r.u32()? {
        1 => Stage::Vertex,
        2 => Stage::Fragment,
        5 => Stage::Mesh,
        6 => Stage::Amplification,
        7 => Stage::Geometry,
        8 => Stage::Compute,
        9 => Stage::ClosestHit,
        10 => Stage::Intersection,
        11 => Stage::AnyHit,
        12 => Stage::Miss,
        13 => Stage::RayGeneration,
        14 => Stage::Callable,
        _ => return None,
    };
    let has_tg = r.u32()? != 0;
    let tg = [r.u32()?, r.u32()?, r.u32()?];
    let needs_draw_params = r.u32()? != 0;
    let inputs = r.u32()? as usize;
    let mut vertex_inputs = Vec::with_capacity(inputs.min(64));
    for _ in 0..inputs {
        vertex_inputs.push((r.string()?, r.u32()?));
    }
    let entry = r.string()?;
    let n = r.u32()? as usize;
    let metallib = r.take(n)?.to_vec();
    if !r.0.is_empty() {
        return None;
    }
    Some(Converted { metallib, entry, stage, threadgroup: has_tg.then_some(tg), vertex_inputs, needs_draw_params, cached: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Converted {
        Converted {
            metallib: vec![1, 2, 3, 4, 5],
            entry: "vs_main".into(),
            stage: Stage::Vertex,
            threadgroup: None,
            vertex_inputs: vec![("position0".into(), 11), ("color0".into(), 12)],
            needs_draw_params: true,
            cached: None,
        }
    }

    #[test]
    fn entries_round_trip_and_damage_is_rejected() {
        let c = sample();
        let bytes = encode(&c);
        let back = decode(&bytes).unwrap();
        assert_eq!((back.metallib, back.entry, back.vertex_inputs, back.needs_draw_params), (c.metallib, c.entry, c.vertex_inputs, true));
        assert!(decode(&bytes[..bytes.len() - 1]).is_none(), "truncated");
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode(&extra).is_none(), "trailing bytes");
        let mut magic = bytes;
        magic[0] = b'X';
        assert!(decode(&magic).is_none(), "foreign file");
    }

    #[test]
    fn the_disk_layer_survives_losing_memory() {
        let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("doors-shader-cache-test-{}", std::process::id()));
        let k = key(format!("disk test {:?}", std::time::SystemTime::now()).as_bytes(), "main", Stage::Vertex, None);
        // Other tests may convert meanwhile; pointing them here too is harmless.
        set_dir(Some(Some(dir.clone())));
        put(&k, &sample());
        assert!(dir.join(hex(&k)).exists(), "written to disk");
        clear_memory();
        let modified = || std::fs::metadata(dir.join(hex(&k))).unwrap().modified().unwrap();
        let long_ago = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1 << 30);
        std::fs::File::open(dir.join(hex(&k))).unwrap().set_modified(long_ago).unwrap();
        let back = get(&k).expect("read back from disk");
        assert!(modified() > long_ago, "marked as used, so it's pruned later");
        assert_eq!(back.cached, Some(k));
        assert_eq!(back.metallib, sample().metallib);
        std::fs::write(dir.join(hex(&k)), b"garbage").unwrap();
        clear_memory();
        assert!(get(&k).is_none(), "a damaged entry is a miss, not an error");
        set_dir(None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_memory_layer_is_bounded() {
        let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let big = Converted { metallib: vec![0; MEMORY_LIMIT / 4], ..sample() };
        for i in 0..8u8 {
            remember(key(&[i, 0xee], "bound", Stage::Vertex, None), &big);
        }
        assert!(memory_bytes() <= MEMORY_LIMIT, "{} bytes held", memory_bytes());
        assert!(get(&key(&[7, 0xee], "bound", Stage::Vertex, None)).is_some(), "the newest stays");
        clear_memory();
    }

    #[test]
    fn pruning_removes_the_oldest_first() {
        let dir = std::env::temp_dir().join(format!("doors-shader-prune-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..4 {
            let path = dir.join(format!("entry{i}"));
            std::fs::write(&path, vec![0u8; 100]).unwrap();
            let when = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000 + i);
            std::fs::File::options().write(true).open(&path).unwrap().set_modified(when).unwrap();
        }
        assert_eq!(prune(&dir, 1000, 100), 400, "under the limit: nothing goes");
        assert_eq!(prune(&dir, 300, 200), 200);
        assert!(!dir.join("entry0").exists() && !dir.join("entry1").exists(), "the two oldest went");
        assert!(dir.join("entry3").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keys_change_with_every_input() {
        let rs = [7u8; 32];
        let base = key(b"dxil", "main", Stage::Compute, Some(&rs));
        assert_ne!(base, key(b"dxil!", "main", Stage::Compute, Some(&rs)));
        assert_ne!(base, key(b"dxil", "main2", Stage::Compute, Some(&rs)));
        assert_ne!(base, key(b"dxil", "main", Stage::Vertex, Some(&rs)));
        assert_ne!(base, key(b"dxil", "main", Stage::Compute, None));
        assert_eq!(base, key(b"dxil", "main", Stage::Compute, Some(&rs)));
    }
}
