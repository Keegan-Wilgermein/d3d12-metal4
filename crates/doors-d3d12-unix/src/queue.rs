//! `ID3D12CommandQueue`: a Metal 4 queue of its own.

use std::sync::atomic::{AtomicU32, Ordering};

use doors_d3d12::metal4;

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::types::{self, CommandQueueDesc};

pub struct Queue {
    pub core: metal4::Queue,
    desc: CommandQueueDesc,
    /// `SetProcessPriority` and `SetGlobalPriority`: normal is 0 for both.
    priorities: [AtomicU32; 2],
}

static IIDS: [Guid; 5] =
    [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12COMMANDQUEUE, g::IID_ID3D12COMMANDQUEUE1];

/// `CreateCommandQueue(desc, riid, out)`.
pub fn create(dev: &Object<Device>, desc: u64, riid: u64, out: u64) -> u64 {
    // SAFETY: a `const D3D12_COMMAND_QUEUE_DESC *`.
    let Some(desc) = (unsafe { types::read::<CommandQueueDesc>(desc) }) else { return hr::E_INVALIDARG };
    let core = match dev.inner.core.new_queue() {
        Ok(q) => q,
        Err(_) => return hr::E_OUTOFMEMORY,
    };
    let obj = com::create(g::VTBL_ID3D12COMMANDQUEUE1, Kind::Queue, &IIDS, Some(&dev.header), Queue { core, desc, priorities: Default::default() });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, riid, out);
    com::release(header);
    result
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !matches!(
        index,
        g::ID3D12COMMANDQUEUE_SIGNAL
            | g::ID3D12COMMANDQUEUE_EXECUTECOMMANDLISTS
            | g::ID3D12COMMANDQUEUE_WAIT
            | g::ID3D12COMMANDQUEUE_GETDESC
            | g::ID3D12COMMANDQUEUE_GETTIMESTAMPFREQUENCY
            | g::ID3D12COMMANDQUEUE_GETCLOCKCALIBRATION
            | g::ID3D12COMMANDQUEUE_SETMARKER
            | g::ID3D12COMMANDQUEUE_BEGINEVENT
            | g::ID3D12COMMANDQUEUE_ENDEVENT
            | g::ID3D12COMMANDQUEUE_UPDATETILEMAPPINGS
            | g::ID3D12COMMANDQUEUE_COPYTILEMAPPINGS
            | g::ID3D12COMMANDQUEUE1_SETPROCESSPRIORITY
            | g::ID3D12COMMANDQUEUE1_GETPROCESSPRIORITY
            | g::ID3D12COMMANDQUEUE1_SETGLOBALPRIORITY
            | g::ID3D12COMMANDQUEUE1_GETGLOBALPRIORITY
    ) {
        return None;
    }
    // SAFETY: `This` of a queue method.
    let q = unsafe { com::get::<Queue>(c.args[0], Kind::Queue) }?;
    Some(match index {
        g::ID3D12COMMANDQUEUE_EXECUTECOMMANDLISTS => {
            let (n, ptrs) = (c.args[1] as u32 as usize, c.args[2] as *const u64);
            let mut lists = Vec::with_capacity(n);
            for i in 0..n {
                // SAFETY: `n` list pointers.
                if let Some(l) = crate::list::core(unsafe { *ptrs.add(i) }) {
                    if l.is_open() {
                        doors_d3d12::invalid!("ExecuteCommandLists with a list that isn't closed");
                        return Some(0);
                    }
                    lists.push(l);
                }
            }
            q.inner.core.execute(&lists);
            0
        }
        g::ID3D12COMMANDQUEUE_SIGNAL => match crate::fence::this(c.args[1]) {
            Some(f) => {
                q.inner.core.signal(&f.inner.core, c.args[2]);
                hr::S_OK
            }
            None => hr::E_INVALIDARG,
        },
        g::ID3D12COMMANDQUEUE_WAIT => match crate::fence::this(c.args[1]) {
            Some(f) => {
                q.inner.core.gpu_wait(&f.inner.core, c.args[2]);
                hr::S_OK
            }
            None => hr::E_INVALIDARG,
        },
        g::ID3D12COMMANDQUEUE_GETDESC => {
            // SAFETY: the hidden return pointer.
            unsafe { types::write(c.args[1], q.inner.desc) };
            c.args[1]
        }
        // The rate resolved timestamp queries count in.
        g::ID3D12COMMANDQUEUE_GETTIMESTAMPFREQUENCY => {
            // SAFETY: a queue's device is a device of ours.
            let freq = unsafe { com::get::<Device>(com::device_of(&q.header) as u64, Kind::Device) }
                .map_or(1_000_000_000, |d| d.inner.core.timestamp_frequency());
            // SAFETY: a `UINT64 *`.
            if unsafe { types::write(c.args[1], freq) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        // The GPU half (the PE side adds the CPU's QueryPerformanceCounter).
        g::ID3D12COMMANDQUEUE_GETCLOCKCALIBRATION => {
            // SAFETY: a queue's device is a device of ours.
            let Some(dev) = (unsafe { com::get::<Device>(com::device_of(&q.header) as u64, Kind::Device) }) else { return Some(hr::E_FAIL) };
            // SAFETY: a `UINT64 *`.
            unsafe { types::write(c.args[1], dev.inner.core.gpu_timestamp()) };
            hr::S_OK
        }
        g::ID3D12COMMANDQUEUE_UPDATETILEMAPPINGS => {
            crate::tiles::update_mappings(q, c);
            0
        }
        g::ID3D12COMMANDQUEUE_COPYTILEMAPPINGS => {
            crate::tiles::copy_mappings(q, c);
            0
        }
        // Metal's queues have no priorities among a process's own; both are remembered.
        g::ID3D12COMMANDQUEUE1_SETPROCESSPRIORITY | g::ID3D12COMMANDQUEUE1_SETGLOBALPRIORITY => {
            q.inner.priorities[usize::from(index == g::ID3D12COMMANDQUEUE1_SETGLOBALPRIORITY)].store(c.args[1] as u32, Ordering::Relaxed);
            hr::S_OK
        }
        g::ID3D12COMMANDQUEUE1_GETPROCESSPRIORITY | g::ID3D12COMMANDQUEUE1_GETGLOBALPRIORITY => {
            let p = q.inner.priorities[usize::from(index == g::ID3D12COMMANDQUEUE1_GETGLOBALPRIORITY)].load(Ordering::Relaxed);
            // SAFETY: an enum out-pointer.
            if unsafe { types::write(c.args[1], p) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        // PIX markers: nothing to do.
        g::ID3D12COMMANDQUEUE_SETMARKER | g::ID3D12COMMANDQUEUE_BEGINEVENT | g::ID3D12COMMANDQUEUE_ENDEVENT => 0,
        _ => unreachable!(),
    })
}
