//! COM objects, owned by the Unix side.
//!
//! Every object is a `#[repr(C)]` [`Object`] whose first field is the PE vtable the game calls
//! through (handed over at start-up by `DOORS_INIT`). So a COM pointer is a pointer to an
//! [`Object`], and each trampoline passes it back here as `This`. Everything common to D3D12
//! objects lives in the [`Header`]: reference counting, which interfaces `QueryInterface`
//! answers, private data and names, and the device a child belongs to.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::Call;
use crate::generated as g;

/// A COM `GUID`, laid out as Windows has it.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Guid(pub u32, pub u16, pub u16, pub [u8; 8]);

impl std::fmt::Debug for Guid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = self.3;
        write!(
            f,
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            self.0, self.1, self.2, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
        )
    }
}

pub mod hr {
    pub const S_OK: u64 = 0;
    pub const S_FALSE: u64 = 1;
    pub const E_NOTIMPL: u64 = 0x8000_4001;
    pub const E_NOINTERFACE: u64 = 0x8000_4002;
    pub const E_POINTER: u64 = 0x8000_4003;
    pub const E_FAIL: u64 = 0x8000_4005;
    pub const E_OUTOFMEMORY: u64 = 0x8007_000E;
    pub const E_INVALIDARG: u64 = 0x8007_0057;
    pub const DXGI_ERROR_NOT_FOUND: u64 = 0x887A_0002;
    pub const DXGI_ERROR_MORE_DATA: u64 = 0x887A_0003;
    pub const DXGI_ERROR_UNSUPPORTED: u64 = 0x887A_0004;
    pub const DXGI_ERROR_DEVICE_REMOVED: u64 = 0x887A_0005;
    pub const DXGI_ERROR_CACHE_FULL: u64 = 0x887A_0034;
    pub const DXGI_ERROR_ALREADY_EXISTS: u64 = 0x887A_0036;
    pub const D3D12_ERROR_DRIVER_VERSION_MISMATCH: u64 = 0x887E_0002;
}

/// What an object is, checked whenever a pointer comes back from the game.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Device = 1,
    Queue,
    Allocator,
    List,
    Fence,
    Resource,
    Heap,
    DescriptorHeap,
    RootSignature,
    PipelineState,
    QueryHeap,
    CommandSignature,
    RootSignatureDeserializer,
    PipelineLibrary,
    Debug,
    Blob,
    SwapChain,
    ShaderCache,
    StateObject,
    StateObjectProperties,
}

const KINDS: usize = Kind::StateObjectProperties as usize + 1;

/// Live objects of each kind (`DOORS_D3D12_COUNT_OBJECTS=1` logs them every 30 s).
static LIVE: [AtomicU32; KINDS] = [const { AtomicU32::new(0) }; KINDS];

fn count_objects() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("DOORS_D3D12_COUNT_OBJECTS").is_some_and(|v| v == "1");
        if on {
            std::thread::spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_secs(30));
                let names: [&str; KINDS] = ["?", "Device", "Queue", "Allocator", "List", "Fence", "Resource", "Heap", "DescriptorHeap", "RootSignature", "PipelineState", "QueryHeap", "CommandSignature", "RootSignatureDeserializer", "PipelineLibrary", "Debug", "Blob", "SwapChain", "ShaderCache", "StateObject", "StateObjectProperties"];
                let counts: Vec<String> = LIVE
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.load(Ordering::Relaxed) > 0)
                    .map(|(i, n)| format!("{} {}", names[i], n.load(Ordering::Relaxed)))
                    .collect();
                doors_d3d12::log::report(doors_d3d12::log::Kind::Unsupported, format_args!("debug: live objects at {:?}: {}, typed buffer views {}", std::time::SystemTime::now(), counts.join(", "), crate::typed_views::live()));
            });
        }
        on
    })
}

/// The PE vtables, by generated index.
static VTABLES: OnceLock<Vec<usize>> = OnceLock::new();

/// Where each loaded DLL (d3d12.dll, dxgi.dll) keeps the dispatcher its calls jump straight to,
/// and that dispatcher: see `doors_direct_dispatcher` in pe/d3d12/unixlib.c.
static DIRECT: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Whether `at` is code of Wine's own ntdll.so.
fn in_wine(at: usize) -> bool {
    // SAFETY: `dladdr` only looks the address up, and fills `info` in when it finds it.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        at != 0
            && libc::dladdr(at as *const _, &mut info) != 0
            && !info.dli_fname.is_null()
            && std::ffi::CStr::from_ptr(info.dli_fname).to_bytes().ends_with(b"/ntdll.so")
    }
}

/// Points the DLLs' calls at Wine's dispatcher, or back at the emulator's wrapper of it while
/// `DOORS_D3D12_SKIP` names `directcalls`. Called at start-up and at each present.
pub fn direct_calls() {
    let on = !doors_d3d12::log::skipped("directcalls");
    for &(slot, dispatcher) in DIRECT.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        // SAFETY: `slot` is a pointer-sized global of a DLL that's never unloaded once in use.
        unsafe { &*(slot as *const std::sync::atomic::AtomicUsize) }.store(if on { dispatcher } else { 0 }, Ordering::Relaxed);
    }
}

/// `DOORS_INIT`: args[0] the vtable array, args[1] its length, args[2] what the DLL takes for
/// Wine's own dispatcher (or 0), args[3] where to store it if it is.
pub fn init(c: &mut Call) -> u32 {
    let (ptr, count) = (c.args[0] as *const usize, c.args[1] as usize);
    if ptr.is_null() || count != g::VTABLES {
        doors_d3d12::invalid!("d3d12.dll and doors_d3d12.so disagree: {count} vtables, expected {}", g::VTABLES);
        return crate::status::UNSUCCESSFUL;
    }
    // SAFETY: the PE side passes its `doors_vtables` array of `count` pointers.
    let tables = unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec();
    let _ = VTABLES.set(tables);
    if in_wine(c.args[2] as usize) && c.args[3] != 0 {
        DIRECT.lock().unwrap_or_else(|e| e.into_inner()).push((c.args[3] as usize, c.args[2] as usize));
        direct_calls();
    }
    crate::status::SUCCESS
}

/// The part of every object the generic methods need.
#[repr(C)]
pub struct Header {
    /// The PE vtable: must stay first.
    vtbl: usize,
    refs: AtomicU32,
    pub kind: Kind,
    /// The interfaces this pointer answers to, besides IUnknown.
    iids: &'static [Guid],
    /// Frees the whole object when the last reference goes.
    free: unsafe fn(*mut Header),
    /// `SetPrivateData` and `SetName` (stored under `WKPDID_D3DDebugObjectNameW`).
    private: Mutex<Vec<(Guid, Vec<u8>)>>,
    /// The device a child belongs to (holding a reference), for `GetDevice`.
    device: *const Header,
}

#[repr(C)]
pub struct Object<T> {
    pub header: Header,
    pub inner: T,
}

// SAFETY: the header's fields are atomics, a mutex, and pointers to objects that are themselves
// shared (devices); `T` is required to be thread-safe.
unsafe impl<T: Send + Sync> Send for Object<T> {}
unsafe impl<T: Send + Sync> Sync for Object<T> {}

unsafe fn free<T>(h: *mut Header) {
    // SAFETY: `h` came from `Box::into_raw` of an `Object<T>` in `create`.
    let obj = unsafe { Box::from_raw(h.cast::<Object<T>>()) };
    if count_objects() {
        LIVE[obj.header.kind as usize].fetch_sub(1, Ordering::Relaxed);
    }
    // `DOORS_D3D12_LOG_FREES=1`: a debugging switch logging each object freed, by name.
    static LOG_FREES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG_FREES.get_or_init(|| std::env::var_os("DOORS_D3D12_LOG_FREES").is_some_and(|v| v == "1")) {
        let name = obj.header.private.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(g, _)| *g == NAME_W).map(|(_, b)| {
            String::from_utf16_lossy(&b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>())
        });
        doors_d3d12::unsupported!("debug: freed {:?} {}", obj.header.kind, name.as_deref().unwrap_or("(unnamed)"));
    }
    let device = obj.header.device;
    drop(obj);
    if !device.is_null() {
        // SAFETY: children hold a reference on their device, released here.
        release(unsafe { &*device });
    }
}

/// A new object with one reference. `vtable` is a generated `VTBL_*` index.
pub fn create<T: Send + Sync>(vtable: usize, kind: Kind, iids: &'static [Guid], device: Option<&Header>, inner: T) -> *mut Object<T> {
    let vtbl = VTABLES.get().map_or(0, |v| v[vtable]);
    let device = match device {
        Some(d) => {
            add_ref(d);
            d as *const Header
        }
        None => std::ptr::null(),
    };
    if count_objects() {
        LIVE[kind as usize].fetch_add(1, Ordering::Relaxed);
    }
    let obj = Object {
        header: Header {
            vtbl,
            refs: AtomicU32::new(1),
            kind,
            iids,
            free: free::<T>,
            private: Mutex::new(Vec::new()),
            device,
        },
        inner,
    };
    Box::into_raw(Box::new(obj))
}

/// Makes an object and answers the game's `riid` with it, for its `void **` at `out`.
#[allow(clippy::too_many_arguments)]
pub fn make<T: Send + Sync>(vtable: usize, kind: Kind, iids: &'static [Guid], device: Option<&Header>, inner: T, riid: u64, out: u64) -> u64 {
    let obj = create(vtable, kind, iids, device, inner);
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = query(header, riid, out);
    release(header);
    result
}

/// The object behind a COM pointer from the game, if it's one of ours of this kind.
///
/// # Safety
/// `ptr` must be null or a pointer the game got from this library (D3D12's own contract: apps
/// may only pass objects the runtime created).
pub unsafe fn get<'a, T>(ptr: u64, kind: Kind) -> Option<&'a Object<T>> {
    let h = ptr as *const Header;
    if h.is_null() {
        return None;
    }
    // SAFETY: see above.
    let header = unsafe { &*h };
    if header.kind != kind {
        doors_d3d12::invalid!("a {:?} passed where a {kind:?} belongs", header.kind);
        return None;
    }
    // SAFETY: the kind says it's an `Object<T>` of this type.
    Some(unsafe { &*h.cast::<Object<T>>() })
}

/// # Safety
/// As for [`get`].
pub unsafe fn header<'a>(ptr: u64) -> Option<&'a Header> {
    // SAFETY: see `get`.
    unsafe { (ptr as *const Header).as_ref() }
}

/// The device a child object belongs to (null for devices themselves).
pub fn device_of(h: &Header) -> *const Header {
    h.device
}

pub fn add_ref(h: &Header) -> u32 {
    h.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub fn release(h: &Header) -> u32 {
    let left = h.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; nothing else can reach the object.
        unsafe { (h.free)(h as *const Header as *mut Header) };
    }
    left
}

/// Writes `obj` to the game's `void **` and returns `S_OK`, or releases it for a null pointer.
pub fn hand_out<T>(out: u64, obj: *mut Object<T>) -> u64 {
    let ptr = out as *mut *mut c_void;
    if ptr.is_null() {
        // SAFETY: `obj` was just created with one reference.
        release(unsafe { &(*obj).header });
        return hr::S_FALSE;
    }
    // SAFETY: the game passes a writable `void **`.
    unsafe { *ptr = obj.cast() };
    hr::S_OK
}

/// Reads a `REFIID` argument.
pub fn iid(ptr: u64) -> Option<Guid> {
    // SAFETY: a REFIID is a pointer to a GUID; null is checked.
    unsafe { (ptr as *const Guid).as_ref().copied() }
}

/// `QueryInterface` against `h`'s list: the same pointer for every interface it answers.
pub fn query(h: &Header, riid: u64, out: u64) -> u64 {
    let ptr = out as *mut *mut c_void;
    if ptr.is_null() {
        return hr::E_POINTER;
    }
    let Some(want) = iid(riid) else { return hr::E_POINTER };
    if want == g::IID_IUNKNOWN || h.iids.contains(&want) {
        add_ref(h);
        // SAFETY: checked non-null above.
        unsafe { *ptr = h as *const Header as *mut c_void };
        return hr::S_OK;
    }
    if h.kind == Kind::StateObject && crate::state_object::PROPERTIES_IIDS.contains(&want) {
        return crate::state_object::properties(h, riid, out);
    }
    // SAFETY: as above.
    unsafe { *ptr = std::ptr::null_mut() };
    match g::IID_NAMES.iter().find(|(g, _)| *g == want) {
        Some((_, name)) => doors_d3d12::unsupported!("QueryInterface of a {:?} for {name}", h.kind),
        None => doors_d3d12::unsupported!("QueryInterface of a {:?} for {want:?}", h.kind),
    }
    hr::E_NOINTERFACE
}

/// `WKPDID_D3DDebugObjectNameW`, under which `SetName` stores names.
const NAME_W: Guid = Guid(0x4cca5fd8, 0x921f, 0x42c8, [0x85, 0x66, 0x70, 0xca, 0xf2, 0xa9, 0xb7, 0x41]);

/// The generic methods every object shares: IUnknown, ID3D12Object, ID3D12DeviceChild.
pub fn common(index: usize, c: &mut Call) -> Option<u64> {
    // SAFETY: `This` is an object of ours for every method of these interfaces.
    let h = unsafe { header(c.args[0]) }?;
    Some(match index {
        g::IUNKNOWN_QUERYINTERFACE => query(h, c.args[1], c.args[2]),
        g::IUNKNOWN_ADDREF => u64::from(add_ref(h)),
        g::IUNKNOWN_RELEASE => u64::from(release(h)),
        g::ID3D12OBJECT_SETNAME => {
            let name = wide(c.args[1]);
            doors_d3d12::trace!("SetName({:?}): {name}", h.kind);
            set_private(h, NAME_W, name.encode_utf16().flat_map(u16::to_le_bytes).collect());
            hr::S_OK
        }
        g::ID3D12OBJECT_SETPRIVATEDATA | g::IDXGIOBJECT_SETPRIVATEDATA => {
            let Some(guid) = iid(c.args[1]) else { return Some(hr::E_INVALIDARG) };
            let (len, data) = (c.args[2] as usize, c.args[3] as *const u8);
            let bytes = if data.is_null() || len == 0 {
                Vec::new()
            } else {
                // SAFETY: the game passes `len` readable bytes.
                unsafe { std::slice::from_raw_parts(data, len) }.to_vec()
            };
            set_private(h, guid, bytes);
            hr::S_OK
        }
        g::ID3D12OBJECT_SETPRIVATEDATAINTERFACE | g::IDXGIOBJECT_SETPRIVATEDATAINTERFACE => {
            // Keeping an interface would mean holding a reference across the boundary; store
            // the pointer value only, which is what the rare callers read back.
            let Some(guid) = iid(c.args[1]) else { return Some(hr::E_INVALIDARG) };
            doors_d3d12::unsupported!("SetPrivateDataInterface: stored without a reference");
            set_private(h, guid, c.args[2].to_le_bytes().to_vec());
            hr::S_OK
        }
        g::ID3D12OBJECT_GETPRIVATEDATA | g::IDXGIOBJECT_GETPRIVATEDATA => {
            let Some(guid) = iid(c.args[1]) else { return Some(hr::E_INVALIDARG) };
            let size = c.args[2] as *mut u32;
            if size.is_null() {
                return Some(hr::E_INVALIDARG);
            }
            let private = h.private.lock().unwrap_or_else(|e| e.into_inner());
            let Some((_, bytes)) = private.iter().find(|(g, _)| *g == guid) else {
                // SAFETY: checked non-null.
                unsafe { *size = 0 };
                return Some(0x887A_0002); // DXGI_ERROR_NOT_FOUND, as D3D12 returns
            };
            let data = c.args[3] as *mut u8;
            // SAFETY: `size` is a valid `UINT *`.
            let room = unsafe { *size } as usize;
            // SAFETY: as above.
            unsafe { *size = bytes.len() as u32 };
            if data.is_null() {
                return Some(hr::S_OK);
            }
            if room < bytes.len() {
                return Some(hr::DXGI_ERROR_MORE_DATA);
            }
            // SAFETY: the game passes `room` writable bytes, at least `bytes.len()`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
            hr::S_OK
        }
        g::ID3D12DEVICECHILD_GETDEVICE => {
            if h.device.is_null() {
                return Some(hr::E_FAIL);
            }
            // SAFETY: children hold a reference on their device.
            query(unsafe { &*h.device }, c.args[1], c.args[2])
        }
        _ => return None,
    })
}

fn set_private(h: &Header, guid: Guid, bytes: Vec<u8>) {
    let mut private = h.private.lock().unwrap_or_else(|e| e.into_inner());
    private.retain(|(g, _)| *g != guid);
    if !bytes.is_empty() {
        private.push((guid, bytes));
    }
}

/// A NUL-terminated `WCHAR *` from the game.
pub fn wide(ptr: u64) -> String {
    let p = ptr as *const u16;
    if p.is_null() {
        return String::new();
    }
    let mut n = 0;
    // SAFETY: the game passes a NUL-terminated string; capped against runaway reads.
    while n < 4096 && unsafe { *p.add(n) } != 0 {
        n += 1;
    }
    // SAFETY: `n` characters were just read.
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, n) })
}
