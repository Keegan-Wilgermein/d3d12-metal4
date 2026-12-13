//! `ID3D12Fence`: a Metal shared event.

use std::time::Duration;

use doors_d3d12::metal4;

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;

pub struct Fence {
    pub core: metal4::Fence,
    flags: u32,
}

static IIDS: [Guid; 5] =
    [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12FENCE, g::IID_ID3D12FENCE1];

/// `CreateFence(initial, flags, riid, out)`.
pub fn create(dev: &Object<Device>, initial: u64, flags: u64, riid: u64, out: u64) -> u64 {
    let core = match dev.inner.core.fence(initial) {
        Ok(f) => f,
        Err(_) => return hr::E_OUTOFMEMORY,
    };
    let obj = com::create(g::VTBL_ID3D12FENCE1, Kind::Fence, &IIDS, Some(&dev.header), Fence { core, flags: flags as u32 });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, riid, out);
    com::release(header);
    result
}

/// `DOORS_FENCE_WAIT(fence, value, timeout_ms)`: 1 once the fence reaches `value`, waiting up
/// to the timeout. The PE side's event waiter uses it (`pe/d3d12/fence.c`).
pub fn wait(c: &Call) -> u64 {
    let Some(f) = this(c.args[0]) else { return 1 };
    u64::from(f.inner.core.completed() >= c.args[1] || f.inner.core.wait(c.args[1], Duration::from_millis(c.args[2])))
}

pub fn this<'a>(ptr: u64) -> Option<&'a Object<Fence>> {
    // SAFETY: a fence pointer from the game.
    unsafe { com::get::<Fence>(ptr, Kind::Fence) }
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !matches!(
        index,
        g::ID3D12FENCE_GETCOMPLETEDVALUE | g::ID3D12FENCE_SIGNAL | g::ID3D12FENCE_SETEVENTONCOMPLETION | g::ID3D12FENCE1_GETCREATIONFLAGS
    ) {
        return None;
    }
    let f = this(c.args[0])?;
    Some(match index {
        g::ID3D12FENCE_GETCOMPLETEDVALUE => f.inner.core.completed(),
        g::ID3D12FENCE_SIGNAL => {
            f.inner.core.set(c.args[1]);
            hr::S_OK
        }
        g::ID3D12FENCE1_GETCREATIONFLAGS => u64::from(f.inner.flags),
        g::ID3D12FENCE_SETEVENTONCOMPLETION => {
            // With no event, D3D12 blocks until the value is reached. Waiting with an event
            // goes through the PE side, which owns Windows events (see pe/d3d12/fence.c).
            if c.args[2] != 0 {
                doors_d3d12::invalid!("SetEventOnCompletion with an event reached the Unix side");
                return Some(hr::E_FAIL);
            }
            while !f.inner.core.wait(c.args[1], Duration::from_secs(1)) {}
            hr::S_OK
        }
        _ => unreachable!(),
    })
}
