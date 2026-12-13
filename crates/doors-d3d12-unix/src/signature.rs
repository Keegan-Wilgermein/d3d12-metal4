//! `ID3D12CommandSignature`: the renderer's [`CommandSignature`], with root parameter indices
//! turned into root-argument offsets through the root signature.

use doors_d3d12::indirect::{CommandSignature, IndirectArgument};

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::pipeline;

pub struct Signature {
    pub core: CommandSignature,
}

static IIDS: [Guid; 4] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12COMMANDSIGNATURE];

fn u32_at(p: u64, off: u64) -> u32 {
    // SAFETY: inside the desc structs the game passed (layouts checked in layout_check.c).
    unsafe { ((p + off) as *const u32).read_unaligned() }
}

/// `CreateCommandSignature(desc, root_signature, riid, out)`.
pub fn create(dev: &Object<Device>, c: &Call) -> u64 {
    let d = c.args[1];
    if d == 0 {
        return hr::E_INVALIDARG;
    }
    // D3D12_COMMAND_SIGNATURE_DESC: stride, count, arguments pointer at 8.
    let (stride, count) = (u32_at(d, 0), u32_at(d, 4));
    // SAFETY: a pointer field of the desc.
    let args = unsafe { ((d + 8) as *const u64).read_unaligned() };
    let rs = pipeline::root_signature(c.args[2]);
    let offset = |param: u32| -> Option<u32> { rs?.inner.core.layout().offsets.get(param as usize).copied() };
    let mut list = Vec::with_capacity(count as usize);
    for i in 0..u64::from(count) {
        // D3D12_INDIRECT_ARGUMENT_DESC: type, then a union of up to three values; 16 bytes.
        let a = args + 16 * i;
        let arg = match u32_at(a, 0) {
            0 => IndirectArgument::Draw,
            1 => IndirectArgument::DrawIndexed,
            2 => IndirectArgument::Dispatch,
            3 => IndirectArgument::VertexBufferView { slot: u32_at(a, 4) },
            4 => IndirectArgument::IndexBufferView,
            5 => {
                let Some(root_offset) = offset(u32_at(a, 4)) else { return hr::E_INVALIDARG };
                IndirectArgument::Constant { root_offset, dest_offset: u32_at(a, 8), count: u32_at(a, 12) }
            }
            6..=8 => {
                let Some(root_offset) = offset(u32_at(a, 4)) else { return hr::E_INVALIDARG };
                IndirectArgument::RootDescriptor { root_offset }
            }
            _ => IndirectArgument::Other,
        };
        list.push(arg);
    }
    let core = match CommandSignature::new(&list, stride) {
        Ok(s) => s,
        Err(why) => {
            doors_d3d12::invalid!("CreateCommandSignature: {why}");
            return hr::E_INVALIDARG;
        }
    };
    let obj = com::create(g::VTBL_ID3D12COMMANDSIGNATURE, Kind::CommandSignature, &IIDS, Some(&dev.header), Signature { core });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[3], c.args[4]);
    com::release(header);
    result
}
