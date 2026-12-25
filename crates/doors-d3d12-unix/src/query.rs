//! `ID3D12QueryHeap`.

use doors_d3d12::query::{QueryHeap as CoreHeap, QueryHeapKind};

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;

pub struct QueryHeap {
    pub core: CoreHeap,
}

static IIDS: [Guid; 4] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12QUERYHEAP];

/// `CreateQueryHeap(desc, riid, out)`.
pub fn create(dev: &Object<Device>, c: &Call) -> u64 {
    // D3D12_QUERY_HEAP_DESC: type, count, node mask.
    // SAFETY: a `const D3D12_QUERY_HEAP_DESC *`.
    let Some([ty, count, _]) = (unsafe { crate::types::read::<[u32; 3]>(c.args[1]) }) else { return hr::E_INVALIDARG };
    let kind = match ty {
        0 => QueryHeapKind::Occlusion,
        1 | 5 => QueryHeapKind::Timestamp,
        2 => QueryHeapKind::PipelineStatistics,
        3 => QueryHeapKind::StreamOutput,
        other => {
            doors_d3d12::unsupported!("query heap type {other}");
            return hr::E_NOTIMPL;
        }
    };
    let core = match dev.inner.core.query_heap(kind, count) {
        Ok(h) => h,
        Err(e) => {
            doors_d3d12::unsupported!("CreateQueryHeap: {e}");
            return hr::E_OUTOFMEMORY;
        }
    };
    let obj = com::create(g::VTBL_ID3D12QUERYHEAP, Kind::QueryHeap, &IIDS, Some(&dev.header), QueryHeap { core });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[2], c.args[3]);
    com::release(header);
    result
}

pub fn this<'a>(ptr: u64) -> Option<&'a Object<QueryHeap>> {
    // SAFETY: a query heap pointer from the game.
    unsafe { com::get::<QueryHeap>(ptr, Kind::QueryHeap) }
}
