//! `ID3D12ShaderCacheSession`: a key-value store the game keeps compiled things in, in memory
//! or in a file of the prefix.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::types;

/// `D3D12_SHADER_CACHE_SESSION_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Desc {
    identifier: Guid,
    mode: u32,
    flags: u32,
    max_bytes: u32,
    max_entries: u32,
    max_file_bytes: u32,
    version: u64,
}

const _: () = assert!(size_of::<Desc>() == 48);

#[derive(Default)]
struct State {
    entries: HashMap<Vec<u8>, Vec<u8>>,
    bytes: usize,
    changed: bool,
    delete: bool,
}

pub struct Session {
    desc: Desc,
    /// Where a disk session lives.
    file: Option<PathBuf>,
    state: Mutex<State>,
}

/// The sessions open now: D3D12 allows one of each identifier.
static OPEN: Mutex<Vec<Guid>> = Mutex::new(Vec::new());

static IIDS: [Guid; 3] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12SHADERCACHESESSION];

const MAGIC: &[u8; 8] = b"DOORSSC1";

/// The file's entries, if it holds this version of the cache.
fn parse(bytes: &[u8], version: u64) -> Option<HashMap<Vec<u8>, Vec<u8>>> {
    let (stored, mut at) = bytes.strip_prefix(MAGIC)?.split_first_chunk::<8>()?;
    if u64::from_le_bytes(*stored) != version {
        return None;
    }
    let mut entries = HashMap::new();
    while !at.is_empty() {
        let (k, rest) = at.split_first_chunk::<4>()?;
        let (v, rest) = rest.split_first_chunk::<4>()?;
        let (key, rest) = rest.split_at_checked(u32::from_le_bytes(*k) as usize)?;
        let (value, rest) = rest.split_at_checked(u32::from_le_bytes(*v) as usize)?;
        entries.insert(key.to_vec(), value.to_vec());
        at = rest;
    }
    Some(entries)
}

fn serialize(entries: &HashMap<Vec<u8>, Vec<u8>>, version: u64) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend(version.to_le_bytes());
    for (k, v) in entries {
        out.extend((k.len() as u32).to_le_bytes());
        out.extend((v.len() as u32).to_le_bytes());
        out.extend(k);
        out.extend(v);
    }
    out
}

impl Drop for Session {
    fn drop(&mut self) {
        OPEN.lock().unwrap_or_else(|e| e.into_inner()).retain(|g| *g != self.desc.identifier);
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let Some(file) = &self.file else { return };
        if state.delete {
            let _ = std::fs::remove_file(file);
        } else if state.changed {
            if let Some(dir) = file.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            // Written beside and renamed, so a crash can't leave half a cache.
            let part = file.with_extension("part");
            if std::fs::write(&part, serialize(&state.entries, self.desc.version)).is_ok() {
                let _ = std::fs::rename(&part, file);
            }
        }
    }
}

/// `CreateShaderCacheSession(desc, riid, out)`.
pub fn create(dev: &Object<Device>, c: &Call) -> u64 {
    // SAFETY: a `const D3D12_SHADER_CACHE_SESSION_DESC *`.
    let Some(mut desc) = (unsafe { types::read::<Desc>(c.args[1]) }) else { return hr::E_INVALIDARG };
    if desc.identifier == Guid(0, 0, 0, [0; 8]) {
        return hr::E_INVALIDARG;
    }
    // D3D12's defaults.
    for (field, default) in [(&mut desc.max_bytes, 1024), (&mut desc.max_entries, 128), (&mut desc.max_file_bytes, 128 << 20)] {
        if *field == 0 {
            *field = default;
        }
    }
    if c.args[3] == 0 {
        return hr::S_FALSE;
    }
    {
        let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        if open.contains(&desc.identifier) {
            return hr::DXGI_ERROR_ALREADY_EXISTS;
        }
        open.push(desc.identifier);
    }
    let file = (desc.mode == 1)
        .then(|| std::env::var_os("WINEPREFIX"))
        .flatten()
        .map(|p| PathBuf::from(p).join(format!("drive_c/ProgramData/doors-d3d12/{:?}.cache", desc.identifier)));
    let entries = file.as_ref().and_then(|f| std::fs::read(f).ok()).and_then(|b| parse(&b, desc.version)).unwrap_or_default();
    let bytes = entries.iter().map(|(k, v)| k.len() + v.len()).sum();
    let session = Session { desc, file, state: Mutex::new(State { entries, bytes, ..State::default() }) };
    com::make(g::VTBL_ID3D12SHADERCACHESESSION, Kind::ShaderCache, &IIDS, Some(&dev.header), session, c.args[2], c.args[3])
}

/// The game's `len` bytes at `ptr`.
fn bytes<'a>(ptr: u64, len: u64) -> Option<&'a [u8]> {
    // SAFETY: checked non-null; the game's bytes, for the call.
    (ptr != 0 && len as u32 != 0).then(|| unsafe { std::slice::from_raw_parts(ptr as *const u8, len as u32 as usize) })
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !(g::ID3D12SHADERCACHESESSION_FINDVALUE..=g::ID3D12SHADERCACHESESSION_GETDESC).contains(&index) {
        return None;
    }
    // SAFETY: `This` of a session method.
    let s = &unsafe { com::get::<Session>(c.args[0], Kind::ShaderCache) }?.inner;
    let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
    Some(match index {
        g::ID3D12SHADERCACHESESSION_FINDVALUE => {
            // (key, key_size, value, value_size *): the size alone with no value pointer.
            // SAFETY: a `UINT *`.
            let (Some(key), Some(room)) = (bytes(c.args[1], c.args[2]), unsafe { types::read::<u32>(c.args[4]) }) else {
                return Some(hr::E_INVALIDARG);
            };
            let Some(value) = state.entries.get(key) else { return Some(hr::DXGI_ERROR_NOT_FOUND) };
            // SAFETY: as above.
            unsafe { types::write(c.args[4], value.len() as u32) };
            if c.args[3] == 0 {
                return Some(hr::S_OK);
            }
            if (room as usize) < value.len() {
                return Some(hr::DXGI_ERROR_MORE_DATA);
            }
            // SAFETY: `room` writable bytes, checked to be enough.
            unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), c.args[3] as *mut u8, value.len()) };
            hr::S_OK
        }
        g::ID3D12SHADERCACHESESSION_STOREVALUE => {
            let (Some(key), Some(value)) = (bytes(c.args[1], c.args[2]), bytes(c.args[3], c.args[4])) else { return Some(hr::E_INVALIDARG) };
            if state.entries.contains_key(key) {
                return Some(hr::DXGI_ERROR_ALREADY_EXISTS);
            }
            let size = key.len() + value.len();
            // A disk session spills to its file; a memory one is only as big as it says.
            let room = if s.desc.mode == 1 { s.desc.max_file_bytes } else { s.desc.max_bytes } as usize;
            if state.bytes + size > room || (s.desc.mode == 0 && state.entries.len() >= s.desc.max_entries as usize) {
                return Some(hr::DXGI_ERROR_CACHE_FULL);
            }
            state.entries.insert(key.to_vec(), value.to_vec());
            state.bytes += size;
            state.changed = true;
            hr::S_OK
        }
        g::ID3D12SHADERCACHESESSION_SETDELETEONDESTROY => {
            state.delete = true;
            0
        }
        g::ID3D12SHADERCACHESESSION_GETDESC => {
            // SAFETY: the hidden return pointer.
            unsafe { types::write(c.args[1], s.desc) };
            c.args[1]
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_hold_one_version() {
        let entries: HashMap<_, _> = [(vec![1, 2], vec![3; 100]), (vec![9], vec![])].into();
        let file = serialize(&entries, 7);
        assert_eq!(parse(&file, 7), Some(entries));
        assert_eq!(parse(&file, 8), None);
        assert_eq!(parse(&file[..file.len() - 1], 7), None, "cut short");
    }
}
