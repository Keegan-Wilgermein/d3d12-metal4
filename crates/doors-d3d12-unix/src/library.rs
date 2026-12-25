//! `ID3D12PipelineLibrary`: pipelines kept by name.
//!
//! What a library is for (skipping compilation on the next run) is done for every pipeline by
//! Doors' own caches of converted shaders and Metal binaries. So a serialized library is only
//! the names in it: loading one that was stored in an earlier run makes the pipeline from its
//! description, through those caches.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::pipeline;

/// Live pipelines by name (each holding a reference); `None` for names only known from the
/// serialized library.
pub struct Library {
    pipelines: Mutex<HashMap<String, Option<u64>>>,
}

impl Drop for Library {
    fn drop(&mut self) {
        for p in self.pipelines.get_mut().unwrap_or_else(|e| e.into_inner()).values().flatten() {
            // SAFETY: a pipeline this library holds a reference to.
            if let Some(h) = unsafe { com::header(*p) } {
                com::release(h);
            }
        }
    }
}

static IIDS: [Guid; 4] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PIPELINELIBRARY, g::IID_ID3D12PIPELINELIBRARY1];

const MAGIC: &[u8; 8] = b"DOORSPL1";

fn parse(blob: &[u8]) -> Option<HashMap<String, Option<u64>>> {
    let mut at = blob.strip_prefix(MAGIC)?;
    let mut names = HashMap::new();
    while !at.is_empty() {
        let (len, rest) = at.split_first_chunk::<4>()?;
        let (name, rest) = rest.split_at_checked(u32::from_le_bytes(*len) as usize)?;
        names.insert(String::from_utf8(name.to_vec()).ok()?, None);
        at = rest;
    }
    Some(names)
}

fn serialize(names: &HashMap<String, Option<u64>>) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    for n in names.keys() {
        out.extend((n.len() as u32).to_le_bytes());
        out.extend(n.as_bytes());
    }
    out
}

/// `CreatePipelineLibrary(blob, size, riid, out)`.
pub fn create(dev: &Object<Device>, c: &Call) -> u64 {
    let pipelines = if c.args[1] == 0 || c.args[2] == 0 {
        HashMap::new()
    } else {
        // SAFETY: the game's blob of that many bytes.
        let blob = unsafe { std::slice::from_raw_parts(c.args[1] as *const u8, c.args[2] as usize) };
        match parse(blob) {
            Some(p) => p,
            // Another driver's library: the game starts an empty one.
            None => return hr::D3D12_ERROR_DRIVER_VERSION_MISMATCH,
        }
    };
    let library = Library { pipelines: Mutex::new(pipelines) };
    com::make(g::VTBL_ID3D12PIPELINELIBRARY1, Kind::PipelineLibrary, &IIDS, Some(&dev.header), library, c.args[3], c.args[4])
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !(g::ID3D12PIPELINELIBRARY_STOREPIPELINE..=g::ID3D12PIPELINELIBRARY1_LOADPIPELINE).contains(&index) {
        return None;
    }
    // SAFETY: `This` of a library method, whose device is a device of ours.
    let (l, dev) = unsafe {
        let l = com::get::<Library>(c.args[0], Kind::PipelineLibrary)?;
        (l, com::get::<Device>(com::device_of(&l.header) as u64, Kind::Device)?)
    };
    let mut pipelines = l.inner.pipelines.lock().unwrap_or_else(|e| e.into_inner());
    Some(match index {
        g::ID3D12PIPELINELIBRARY_STOREPIPELINE => {
            let Some(p) = pipeline::pipeline_state(c.args[2]) else { return Some(hr::E_INVALIDARG) };
            let slot = pipelines.entry(com::wide(c.args[1])).or_insert(None);
            if slot.is_some() {
                return Some(hr::E_INVALIDARG); // the name is taken
            }
            com::add_ref(&p.header);
            *slot = Some(c.args[2]);
            hr::S_OK
        }
        g::ID3D12PIPELINELIBRARY_LOADGRAPHICSPIPELINE | g::ID3D12PIPELINELIBRARY_LOADCOMPUTEPIPELINE | g::ID3D12PIPELINELIBRARY1_LOADPIPELINE => {
            let (desc, riid, out) = (c.args[2], c.args[3], c.args[4]);
            let name = com::wide(c.args[1]);
            let Some(slot) = pipelines.get(&name) else { return Some(hr::E_INVALIDARG) };
            // SAFETY: a pipeline this library holds a reference to.
            if let Some(h) = slot.and_then(|p| unsafe { com::header(p) }) {
                return Some(com::query(h, riid, out));
            }
            let call = Call { args: [c.args[0], desc, riid, out, 0, 0, 0, 0, 0, 0, 0, 0], ret: 0 };
            drop(pipelines); // games load from many threads, and this compiles
            let result = match index {
                g::ID3D12PIPELINELIBRARY_LOADGRAPHICSPIPELINE => pipeline::create_graphics(dev, &call),
                g::ID3D12PIPELINELIBRARY_LOADCOMPUTEPIPELINE => pipeline::create_compute(dev, &call),
                _ => pipeline::create_from_stream(dev, &call),
            };
            // SAFETY: on success the game's `void **` holds the new pipeline.
            if result == hr::S_OK
                && let Some(p) = unsafe { crate::types::read::<u64>(out) }
                && let Some(pso) = pipeline::pipeline_state(p)
                && let Some(slot @ None) = l.inner.pipelines.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&name)
            {
                com::add_ref(&pso.header);
                *slot = Some(p);
            }
            result
        }
        g::ID3D12PIPELINELIBRARY_GETSERIALIZEDSIZE => serialize(&pipelines).len() as u64,
        g::ID3D12PIPELINELIBRARY_SERIALIZE => {
            let bytes = serialize(&pipelines);
            if c.args[1] == 0 || (c.args[2] as usize) < bytes.len() {
                return Some(hr::E_INVALIDARG);
            }
            // SAFETY: the game's buffer, checked to be large enough.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), c.args[1] as *mut u8, bytes.len()) };
            hr::S_OK
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libraries_serialize_their_names() {
        let names: HashMap<_, _> = [("a".to_string(), None), ("terrain Ω".to_string(), None)].into();
        assert_eq!(parse(&serialize(&names)), Some(names));
        assert_eq!(parse(MAGIC), Some(HashMap::new()));
        assert_eq!(parse(b"NVIDIA library"), None);
        assert_eq!(parse(b"DOORSPL1\xff\0\0\0a"), None, "cut short");
    }
}
