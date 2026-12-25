//! The Unix side of Doors' `d3d12.dll`.
//!
//! Wine loads this library into the game's process. The PE side is nothing but generated
//! trampolines (`pe/d3d12/generated/thunks.c`): each COM method packs `This` and its arguments
//! into a [`Call`] and makes a unix call, which costs about 4 ns here. So every D3D12 method is
//! implemented in Rust, and every object lives on this side ([`com`]).
//!
//! A method with no implementation yet logs its name (`DOORS_D3D12_LOG=warn`) and returns
//! `E_NOTIMPL`, so running a game shows exactly what it uses that Doors lacks.
//!
//! Every entry catches panics: unwinding into Wine's dispatcher would take the game down with
//! no message, while an error status lets the call fail the way D3D12 would.

#![cfg(target_os = "macos")]

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

mod blob;
mod com;
mod debug;
mod device;
mod features;
mod fence;
mod generated;
mod library;
mod list;
mod passes;
mod pipeline;
mod query;
mod queue;
mod resource;
mod rootsig;
mod shader_cache;
mod signature;
mod state_object;
mod swapchain;
mod tiles;
mod typed_views;
mod types;

use generated as g;

/// `NTSTATUS` values used here.
pub mod status {
    pub const SUCCESS: u32 = 0;
    pub const UNSUCCESSFUL: u32 = 0xC000_0001;
    pub const BUFFER_TOO_SMALL: u32 = 0xC000_0023;
    pub const INTERNAL_ERROR: u32 = 0xC000_00E5;
}

pub(crate) type Entry = unsafe extern "C" fn(*mut c_void) -> u32;

/// `struct doors_call` in `pe/d3d12/doors_unixlib.h`.
#[repr(C)]
pub struct Call {
    pub args: [u64; 12],
    pub ret: u64,
}

/// Runs `f`, turning a panic into `STATUS_INTERNAL_ERROR`.
fn guard(f: impl FnOnce() -> u32) -> u32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        doors_d3d12::invalid!("panic in a d3d12 unix call");
        status::INTERNAL_ERROR
    })
}

/// Table entry `I`: one function per index, as Wine's dispatcher passes only the arguments.
///
/// # Safety
/// Called by Wine's unix call dispatcher with the argument struct the PE side built for
/// function `I` (`struct doors_call`, or the probe's own struct for `PROBE`).
pub unsafe extern "C" fn entry<const I: usize>(args: *mut c_void) -> u32 {
    match I {
        g::PROBE => probe(args),
        g::NOP => nop(args),
        _ => {
            pool::tick();
            guard(|| {
                // SAFETY: every other function takes a `struct doors_call`.
                let c = unsafe { &mut *args.cast::<Call>() };
                dispatch(I, c)
            })
        }
    }
}

fn dispatch(index: usize, c: &mut Call) -> u32 {
    match index {
        g::INIT => return com::init(c),
        g::CREATE_DEVICE => c.ret = device::create(c),
        g::GET_DEBUG_INTERFACE => c.ret = debug::get_interface(c),
        g::FENCE_WAIT => c.ret = fence::wait(c),
        g::SERIALIZE_ROOT_SIGNATURE => c.ret = rootsig::serialize(c),
        g::CREATE_ROOT_SIGNATURE_DESERIALIZER => c.ret = rootsig::create_deserializer(c),
        g::ADAPTER_INFO => c.ret = device::adapter_info(c),
        g::CREATE_SWAPCHAIN => c.ret = swapchain::create(c),
        g::PRESENT_WAIT => c.ret = swapchain::present_wait(c),
        g::LOG => {
            // SAFETY: the PE side passes a NUL-terminated message.
            let text = unsafe { std::ffi::CStr::from_ptr(c.args[0] as *const std::ffi::c_char) }.to_string_lossy();
            if c.args[1] == 0 {
                doors_d3d12::unsupported!("{text}");
            } else {
                doors_d3d12::trace!("{text}");
            }
        }
        _ => {
            let handled = com::common(index, c)
                .or_else(|| device::method(index, c))
                .or_else(|| queue::method(index, c))
                .or_else(|| fence::method(index, c))
                .or_else(|| resource::method(index, c))
                .or_else(|| resource::heap_method(index, c))
                .or_else(|| resource::heap_object_method(index, c))
                .or_else(|| list::method(index, c))
                .or_else(|| swapchain::method(index, c))
                .or_else(|| pipeline::method(index, c))
                .or_else(|| library::method(index, c))
                .or_else(|| state_object::method(index, c))
                .or_else(|| shader_cache::method(index, c))
                .or_else(|| rootsig::method(index, c))
                .or_else(|| blob::method(index, c))
                .or_else(|| debug::method(index, c));
            c.ret = handled.unwrap_or_else(|| not_implemented(index));
            doors_d3d12::trace!("{} -> {:#x}", g::NAMES.get(index).copied().unwrap_or("?"), c.ret);
            // Failed calls the game sees (E_NOINTERFACE is logged where it happens).
            let hr = c.ret as u32;
            if g::RETURNS_HRESULT.get(index).copied().unwrap_or(false) && hr & 0x8000_0000 != 0 && hr != 0x8000_4002 && hr != 0x8000_4001 {
                doors_d3d12::unsupported!("{} failed: {hr:#x}", g::NAMES.get(index).copied().unwrap_or("?"));
            }
        }
    }
    status::SUCCESS
}

fn not_implemented(index: usize) -> u64 {
    doors_d3d12::unsupported!("{} is not implemented", g::NAMES.get(index).copied().unwrap_or("?"));
    if g::RETURNS_HRESULT.get(index).copied().unwrap_or(false) { com::hr::E_NOTIMPL } else { 0 }
}

/// `doors_probe_params` in `pe/d3d12/doors_unixlib.h`.
#[repr(C)]
pub struct ProbeParams {
    /// Out: the Metal device's name, NUL-terminated.
    pub name: *mut u8,
    pub name_len: u32,
    /// Out: 1 if the device supports Metal 4.
    pub metal4: u32,
}

/// Reports the GPU, proving the PE → Unix path works.
fn probe(args: *mut c_void) -> u32 {
    guard(|| {
        // SAFETY: the PE side passes a `doors_probe_params`.
        let p = unsafe { &mut *args.cast::<ProbeParams>() };
        let (name, metal4) = match doors_d3d12::metal4::Device::new() {
            Ok(d) => (d.name(), 1),
            Err(e) => (e.to_string(), 0),
        };
        if p.name.is_null() || (p.name_len as usize) < name.len() + 1 {
            return status::BUFFER_TOO_SMALL;
        }
        // SAFETY: `name_len` bytes are writable, checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(name.as_ptr(), p.name, name.len());
            *p.name.add(name.len()) = 0;
        }
        p.metal4 = metal4;
        status::SUCCESS
    })
}

/// Nothing, for measuring what a crossing costs; with a `uint64_t *`, reports the call count.
fn nop(args: *mut c_void) -> u32 {
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if !args.is_null() {
        // SAFETY: a non-null argument is a `uint64_t` to receive the count.
        unsafe { *args.cast::<u64>() = n };
    }
    status::SUCCESS
}

/// Failures worth knowing about even with logging off.
pub(crate) mod errors {
    use std::io::Write;

    /// Appends `msg` to `C:\users\Public\doors-d3d12-errors.txt` in the game's prefix (where
    /// the PE side writes its own failures) and to the D3D12 log.
    pub fn note(msg: &str) {
        doors_d3d12::unsupported!("{msg}");
        let Some(prefix) = std::env::var_os("WINEPREFIX") else { return };
        let path = std::path::Path::new(&prefix).join("drive_c/users/Public/doors-d3d12-errors.txt");
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let _ = writeln!(f, "doors-d3d12 [{secs}] pid {}: {msg}", std::process::id());
        }
    }
}

/// Objective-C autorelease pools for the Wine threads calling in.
///
/// Metal hands back many objects autoreleased (encoders, pass descriptors, drawables), freed
/// when the thread's autorelease pool drains. Wine's threads have none, so those would pile up
/// for the life of the game. Each thread gets one pool, drained and replaced every
/// [`pool::EVERY`] calls: a counter per call, a drain now and then.
mod pool {
    use std::cell::Cell;
    use std::ffi::c_void;

    pub(super) const EVERY: u32 = 64;

    unsafe extern "C" {
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    thread_local! {
        static POOL: Cell<(*mut c_void, u32)> = const { Cell::new((std::ptr::null_mut(), 0)) };
    }

    fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // `DOORS_D3D12_AUTORELEASE=0` turns them off (debugging).
        *ON.get_or_init(|| std::env::var_os("DOORS_D3D12_AUTORELEASE").is_none_or(|v| v != "0"))
    }

    pub(super) fn tick() {
        if !enabled() {
            return;
        }
        POOL.with(|p| {
            let (pool, n) = p.get();
            if pool.is_null() {
                // SAFETY: plain runtime calls; the pool is this thread's and popped only here.
                p.set((unsafe { objc_autoreleasePoolPush() }, 0));
            } else if n + 1 >= EVERY {
                // SAFETY: as above; nothing pushed since by this code is still open.
                unsafe { objc_autoreleasePoolPop(pool) };
                p.set((unsafe { objc_autoreleasePoolPush() }, 0));
            } else {
                p.set((pool, n + 1));
            }
        });
    }
}
