//! `IDXGISwapChain4` for D3D12 queues: back buffers that are ordinary D3D12 textures, shown in
//! the window through the renderer's [`Presenter`].
//!
//! The window's `CAMetalLayer` comes from Doors' build of Wine's Mac driver
//! (`doors_macdrv_metal_layer`, in `wine/patches/winemac-doors-metal-layer.patch`), the same
//! layer a Vulkan surface for the window would get. The PE side (`pe/d3d12/dxgi.c`) handles what
//! needs Windows objects: the factory, outputs, the frame-latency semaphore, and window sizes.

use std::ffi::{CStr, c_void};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use doors_d3d12::format;
use doors_d3d12::present::Presenter;
use doors_d3d12::resource::{TextureDesc, flags};
use doors_d3d12::state::Storage;

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::queue::Queue;
use crate::resource::{self, Resource};
use crate::types::{self, ResourceDesc, SampleDesc};

/// `DXGI_SWAP_CHAIN_DESC1`.
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SwapChainDesc1 {
    pub Width: u32,
    pub Height: u32,
    pub Format: u32,
    pub Stereo: u32,
    pub SampleDesc: SampleDesc,
    pub BufferUsage: u32,
    pub BufferCount: u32,
    pub Scaling: u32,
    pub SwapEffect: u32,
    pub AlphaMode: u32,
    pub Flags: u32,
}

/// `DXGI_SWAP_CHAIN_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SwapChainDesc {
    width: u32,
    height: u32,
    refresh: [u32; 2],
    format: u32,
    scanline: u32,
    scaling: u32,
    sample: SampleDesc,
    usage: u32,
    count: u32,
    window: u64,
    windowed: u32,
    effect: u32,
    flags: u32,
}

const _: () = {
    assert!(size_of::<SwapChainDesc1>() == 48);
    assert!(size_of::<SwapChainDesc>() == 72);
};

const DXGI_STATUS_OCCLUDED: u64 = 0x087A_0001;
const DXGI_ERROR_INVALID_CALL: u64 = 0x887A_0001;
const DXGI_ERROR_FRAME_STATISTICS_DISJOINT: u64 = 0x887A_000B;
/// `DXGI_PRESENT_ALLOW_TEARING`.
const PRESENT_ALLOW_TEARING: u64 = 0x200;

#[allow(non_snake_case)]
mod layer_api {
    use std::ffi::c_void;
    pub type MetalLayer = unsafe extern "C" fn(hwnd: u64, client: *mut *mut c_void) -> *mut c_void;
    pub type Presented = unsafe extern "C" fn(client: *mut c_void);
    pub type Release = unsafe extern "C" fn(client: *mut c_void);
}

unsafe extern "C" {
    // dyld's loaded-image list (libc's wrappers for these are deprecated).
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> *const std::ffi::c_char;
}

struct LayerApi {
    metal_layer: layer_api::MetalLayer,
    presented: layer_api::Presented,
    release: layer_api::Release,
}

/// Doors' functions in the Mac driver Wine has loaded (found among the process's images).
fn layer_api() -> Option<&'static LayerApi> {
    static API: OnceLock<Option<LayerApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: dyld's image list is stable to read; names are NUL-terminated paths.
        let path = unsafe {
            (0.._dyld_image_count()).find_map(|i| {
                let name = _dyld_get_image_name(i);
                (!name.is_null() && CStr::from_ptr(name).to_bytes().ends_with(b"/winemac.so")).then(|| CStr::from_ptr(name))
            })
        };
        let Some(path) = path else {
            doors_d3d12::unsupported!("swapchain: Wine's Mac driver isn't loaded");
            return None;
        };
        // SAFETY: the driver is already loaded; RTLD_NOLOAD only takes a reference.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        let sym = |name: &CStr| {
            // SAFETY: a symbol lookup in a loaded image.
            let p = unsafe { libc::dlsym(handle, name.as_ptr()) };
            (!p.is_null()).then_some(p)
        };
        let (Some(a), Some(b), Some(c)) =
            (sym(c"doors_macdrv_metal_layer"), sym(c"doors_macdrv_presented"), sym(c"doors_macdrv_release_metal_layer"))
        else {
            doors_d3d12::unsupported!("swapchain: Wine's Mac driver lacks Doors' layer functions (run `doors runtime install`)");
            return None;
        };
        // SAFETY: these are the functions declared in the winemac patch.
        Some(unsafe {
            LayerApi {
                metal_layer: std::mem::transmute::<*mut c_void, layer_api::MetalLayer>(a),
                presented: std::mem::transmute::<*mut c_void, layer_api::Presented>(b),
                release: std::mem::transmute::<*mut c_void, layer_api::Release>(c),
            }
        })
    })
    .as_ref()
}

struct State {
    presenter: Presenter,
    desc: SwapChainDesc1,
    hwnd: u64,
    /// The Mac driver's client surface, which keeps the layer on the window.
    client: *mut c_void,
    buffers: Vec<*mut Object<Resource>>,
    index: u32,
    presents: u64,
    latency: u32,
    fullscreen: bool,
}

pub struct SwapChain {
    queue: *const Object<Queue>,
    device: *const Object<Device>,
    state: Mutex<State>,
}

// SAFETY: the queue and device are reference-counted shared objects; `State` is behind a mutex,
// and its raw pointers are objects of ours or the driver's surface.
unsafe impl Send for SwapChain {}
unsafe impl Sync for SwapChain {}

impl Drop for SwapChain {
    fn drop(&mut self) {
        let st = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        // Let the GPU finish with the buffers before they go.
        st.presenter.wait(st.presents, Duration::from_secs(2));
        for b in st.buffers.drain(..) {
            // SAFETY: the swapchain holds one reference on each buffer.
            com::release(unsafe { &(*b).header });
        }
        if let Some(api) = layer_api() {
            // SAFETY: the surface from `metal_layer`, released once.
            unsafe { (api.release)(st.client) };
        }
        // SAFETY: references taken in `create`.
        unsafe {
            com::release(&(*self.queue).header);
        }
    }
}

static IIDS: [Guid; 7] = [
    g::IID_IDXGIOBJECT,
    g::IID_IDXGIDEVICESUBOBJECT,
    g::IID_IDXGISWAPCHAIN,
    g::IID_IDXGISWAPCHAIN1,
    g::IID_IDXGISWAPCHAIN2,
    g::IID_IDXGISWAPCHAIN3,
    g::IID_IDXGISWAPCHAIN4,
];

fn make_buffers(dev: &Object<Device>, desc: &SwapChainDesc1) -> Result<Vec<*mut Object<Resource>>, u64> {
    (0..desc.BufferCount.max(1))
        .map(|_| {
            let td = TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(desc.Format, desc.Width, desc.Height) };
            let texture = dev.inner.core.texture(&td, Storage::Private).map_err(|e| {
                doors_d3d12::unsupported!("swapchain buffer {desc:?}: {e}");
                hr::E_INVALIDARG
            })?;
            let rd = ResourceDesc {
                Dimension: 3,
                Alignment: 0,
                Width: u64::from(desc.Width),
                Height: desc.Height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: desc.Format,
                SampleDesc: SampleDesc { Count: 1, Quality: 0 },
                Layout: 0,
                Flags: flags::ALLOW_RENDER_TARGET,
            };
            Ok(resource::new_texture(dev, texture, rd))
        })
        .collect()
}

/// `DOORS_CREATE_SWAPCHAIN(queue, hwnd, desc1, out)`, from the PE factory.
pub fn create(c: &Call) -> u64 {
    // SAFETY: the device passed to a D3D12 swapchain is the command queue.
    let Some(queue) = (unsafe { com::get::<Queue>(c.args[0], Kind::Queue) }) else {
        doors_d3d12::unsupported!("a swapchain for something other than a D3D12 command queue");
        return hr::E_NOINTERFACE;
    };
    // SAFETY: a queue's device is a device of ours.
    let Some(dev) = (unsafe { com::get::<Device>(com::device_of(&queue.header) as u64, Kind::Device) }) else { return hr::E_FAIL };
    // SAFETY: a `DXGI_SWAP_CHAIN_DESC1 *` the PE side filled.
    let Some(desc) = (unsafe { types::read::<SwapChainDesc1>(c.args[2]) }) else { return DXGI_ERROR_INVALID_CALL };
    let Some(info) = format::translate(desc.Format) else {
        doors_d3d12::unsupported!("swapchain format DXGI {}", desc.Format);
        return hr::E_INVALIDARG;
    };
    let Some(api) = layer_api() else { return hr::E_FAIL };
    let hwnd = c.args[1];
    let mut client = std::ptr::null_mut();
    // SAFETY: on the game's thread, with a window handle the game owns.
    let layer = unsafe { (api.metal_layer)(hwnd, &mut client) };
    if layer.is_null() {
        doors_d3d12::unsupported!("swapchain: no Metal layer for window {hwnd:#x}");
        return hr::E_FAIL;
    }
    // SAFETY: a live CAMetalLayer from the driver.
    let presenter = match unsafe { Presenter::new(&dev.inner.core, &queue.inner.core, layer, info.metal.to_metal(), desc.Width, desc.Height) } {
        Ok(p) => p,
        Err(e) => {
            doors_d3d12::unsupported!("swapchain presenter: {e}");
            // SAFETY: the surface just made.
            unsafe { (api.release)(client) };
            return hr::E_FAIL;
        }
    };
    let buffers = match make_buffers(dev, &desc) {
        Ok(b) => b,
        Err(e) => {
            // SAFETY: as above.
            unsafe { (api.release)(client) };
            return e;
        }
    };
    com::add_ref(&queue.header);
    doors_d3d12::trace!("CreateSwapChain {}x{} DXGI {} x{}", desc.Width, desc.Height, desc.Format, desc.BufferCount);
    let sc = SwapChain {
        queue,
        device: dev,
        state: Mutex::new(State { presenter, desc, hwnd, client, buffers, index: 0, presents: 0, latency: 1, fullscreen: false }),
    };
    let obj = com::create(g::VTBL_IDXGISWAPCHAIN4, Kind::SwapChain, &IIDS, Some(&dev.header), sc);
    com::hand_out(c.args[3], obj)
}

/// `DOORS_PRESENT_WAIT(swapchain, n, timeout_ms)`: 1 once present `n` is done.
pub fn present_wait(c: &Call) -> u64 {
    // SAFETY: a swapchain of ours.
    let Some(sc) = (unsafe { com::get::<SwapChain>(c.args[0], Kind::SwapChain) }) else { return 1 };
    let st = sc.inner.state.lock().unwrap_or_else(|e| e.into_inner());
    u64::from(st.presenter.completed() >= c.args[1] || st.presenter.wait(c.args[1], Duration::from_millis(c.args[2])))
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !(g::IDXGIOBJECT_SETPRIVATEDATA..=g::IDXGISWAPCHAIN4_SETHDRMETADATA).contains(&index) {
        return None;
    }
    // SAFETY: `This` of a swapchain method.
    let sc = unsafe { com::get::<SwapChain>(c.args[0], Kind::SwapChain) }?;
    let a = c.args;
    let mut st = sc.inner.state.lock().unwrap_or_else(|e| e.into_inner());
    Some(match index {
        g::IDXGISWAPCHAIN_PRESENT | g::IDXGISWAPCHAIN1_PRESENT1 => {
            let (sync, flags_) = (a[1] as u32, a[2]);
            doors_d3d12::log::frame();
            com::direct_calls();
            doors_d3d12::targets::frame();
            if doors_d3d12::pass_stats::enabled() {
                doors_d3d12::pass_stats::why(format!("Present(sync {sync}, flags {flags_:#x}), {} buffers", st.desc.BufferCount));
            }
            st.presenter.set_vsync(sync > 0 && flags_ & PRESENT_ALLOW_TEARING == 0);
            let buffer = st.buffers[st.index as usize];
            // SAFETY: the swapchain holds a reference on each buffer.
            let texture = unsafe { (*buffer).inner.texture() }.expect("back buffers are textures").clone();
            // SAFETY: a queue the swapchain holds a reference on.
            let queue = unsafe { &(*sc.inner.queue).inner.core };
            match st.presenter.present(queue, &texture) {
                Ok(n) => {
                    if let Some(api) = layer_api() {
                        // SAFETY: the driver's surface for this window.
                        unsafe { (api.presented)(st.client) };
                    }
                    st.index = (st.index + 1) % st.buffers.len() as u32;
                    st.presents = n;
                    c.args[11] = n;
                    hr::S_OK
                }
                Err(e) => {
                    doors_d3d12::trace!("Present: {e}");
                    // The frame wasn't shown (window hidden or minimized); the game keeps going.
                    queue.frame_ended();
                    st.index = (st.index + 1) % st.buffers.len() as u32;
                    DXGI_STATUS_OCCLUDED
                }
            }
        }
        g::IDXGISWAPCHAIN_GETBUFFER => {
            let Some(&b) = st.buffers.get(a[1] as usize) else { return Some(hr::E_INVALIDARG) };
            // SAFETY: a buffer of ours.
            com::query(unsafe { &(*b).header }, a[2], a[3])
        }
        g::IDXGISWAPCHAIN3_GETCURRENTBACKBUFFERINDEX => u64::from(st.index),
        g::IDXGISWAPCHAIN_RESIZEBUFFERS => {
            let (count, w, h, fmt, fl) = (a[1] as u32, a[2] as u32, a[3] as u32, a[4] as u32, a[5] as u32);
            let mut desc = st.desc;
            if count != 0 {
                desc.BufferCount = count;
            }
            if fmt != 0 {
                desc.Format = fmt;
            }
            desc.Width = w.max(1);
            desc.Height = h.max(1);
            desc.Flags = fl;
            st.presenter.wait(st.presents, Duration::from_secs(2));
            // SAFETY: the swapchain's device.
            let dev = unsafe { &*sc.inner.device };
            let fresh = match make_buffers(dev, &desc) {
                Ok(b) => b,
                Err(e) => return Some(e),
            };
            for b in std::mem::replace(&mut st.buffers, fresh) {
                // SAFETY: the swapchain's reference on the old buffers.
                com::release(unsafe { &(*b).header });
            }
            if desc.Format != st.desc.Format {
                if let Some(info) = format::translate(desc.Format) {
                    st.presenter.set_format(info.metal.to_metal());
                }
            }
            st.presenter.resize(desc.Width, desc.Height);
            st.desc = desc;
            st.index = 0;
            hr::S_OK
        }
        g::IDXGISWAPCHAIN_GETDESC => {
            let d = st.desc;
            let legacy = SwapChainDesc {
                width: d.Width,
                height: d.Height,
                refresh: [0, 1],
                format: d.Format,
                scanline: 0,
                scaling: 0,
                sample: d.SampleDesc,
                usage: d.BufferUsage,
                count: d.BufferCount,
                window: st.hwnd,
                windowed: u32::from(!st.fullscreen),
                effect: d.SwapEffect,
                flags: d.Flags,
            };
            // SAFETY: a `DXGI_SWAP_CHAIN_DESC *`.
            if unsafe { types::write(a[1], legacy) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::IDXGISWAPCHAIN1_GETDESC1 => {
            // SAFETY: a `DXGI_SWAP_CHAIN_DESC1 *`.
            if unsafe { types::write(a[1], st.desc) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::IDXGISWAPCHAIN1_GETFULLSCREENDESC => {
            // DXGI_SWAP_CHAIN_FULLSCREEN_DESC: refresh rate, scanline order, scaling, windowed.
            // SAFETY: a `DXGI_SWAP_CHAIN_FULLSCREEN_DESC *`.
            if unsafe { types::write(a[1], [0u32, 1, 0, 0, u32::from(!st.fullscreen)]) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::IDXGISWAPCHAIN1_GETHWND => {
            // SAFETY: an `HWND *`.
            if unsafe { types::write(a[1], st.hwnd) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::IDXGISWAPCHAIN_SETFULLSCREENSTATE => {
            // The PE side moves the window (dxgi.c).
            st.fullscreen = a[1] as u32 != 0;
            hr::S_OK
        }
        g::IDXGISWAPCHAIN_GETFULLSCREENSTATE => {
            // SAFETY: optional `BOOL *` and `IDXGIOutput **`.
            unsafe {
                types::write(a[1], u32::from(st.fullscreen));
                types::write(a[2], 0u64);
            }
            hr::S_OK
        }
        g::IDXGISWAPCHAIN_RESIZETARGET => hr::S_OK,
        g::IDXGISWAPCHAIN_GETFRAMESTATISTICS => DXGI_ERROR_FRAME_STATISTICS_DISJOINT,
        g::IDXGISWAPCHAIN_GETLASTPRESENTCOUNT => {
            // SAFETY: a `UINT *`.
            unsafe { types::write(a[1], st.presents as u32) };
            hr::S_OK
        }
        g::IDXGISWAPCHAIN2_SETMAXIMUMFRAMELATENCY => {
            st.latency = (a[1] as u32).clamp(1, 16);
            hr::S_OK
        }
        g::IDXGISWAPCHAIN2_GETMAXIMUMFRAMELATENCY => {
            // SAFETY: a `UINT *`.
            unsafe { types::write(a[1], st.latency) };
            hr::S_OK
        }
        g::IDXGISWAPCHAIN3_CHECKCOLORSPACESUPPORT => {
            // DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT: HDR if the display's said to be on.
            use doors_d3d12::present::{color_space as cs, hdr_on};
            let float = st.desc.Format == 10;
            let shown = match a[1] as u32 {
                cs::SRGB => !float,
                cs::SCRGB => float,
                cs::HDR10 | cs::BT2020 => !float && hdr_on(),
                _ => false,
            };
            // SAFETY: a `UINT *`.
            unsafe { types::write(a[2], u32::from(shown)) };
            hr::S_OK
        }
        g::IDXGISWAPCHAIN3_SETCOLORSPACE1 => {
            if !st.presenter.set_color_space(a[1] as u32) {
                doors_d3d12::unsupported!("swapchain color space {}", a[1] as u32);
                return Some(hr::E_INVALIDARG);
            }
            hr::S_OK
        }
        g::IDXGISWAPCHAIN4_SETHDRMETADATA => {
            // DXGI_HDR_METADATA_TYPE_HDR10 is 1: eight primaries of 16 bits, then the most nits
            // and the least, that in ten-thousandths.
            if a[1] as u32 == 1 && a[2] as u32 >= 28 {
                // SAFETY: a `DXGI_HDR_METADATA_HDR10 *` of the size given.
                if let Some([_, _, _, _, most, least, _]) = unsafe { types::read::<[u32; 7]>(a[3]) } {
                    st.presenter.set_hdr_metadata(least as f32 / 10_000.0, most as f32);
                }
            }
            hr::S_OK
        }
        g::IDXGIDEVICESUBOBJECT_GETDEVICE => {
            // SAFETY: the queue the swapchain was made for.
            com::query(unsafe { &(*sc.inner.queue).header }, a[1], a[2])
        }
        g::IDXGISWAPCHAIN1_ISTEMPORARYMONOSUPPORTED => 0,
        g::IDXGISWAPCHAIN1_GETRESTRICTTOOUTPUT => {
            // SAFETY: an `IDXGIOutput **`.
            unsafe { types::write(a[1], 0u64) };
            hr::S_OK
        }
        g::IDXGISWAPCHAIN1_SETBACKGROUNDCOLOR | g::IDXGISWAPCHAIN1_SETROTATION => hr::S_OK,
        g::IDXGISWAPCHAIN1_GETCOREWINDOW
        | g::IDXGISWAPCHAIN2_SETSOURCESIZE
        | g::IDXGISWAPCHAIN2_GETSOURCESIZE
        | g::IDXGISWAPCHAIN2_SETMATRIXTRANSFORM
        | g::IDXGISWAPCHAIN2_GETMATRIXTRANSFORM => DXGI_ERROR_INVALID_CALL,
        _ => {
            drop(st);
            return com::common(index, c);
        }
    })
}
