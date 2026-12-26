//! `ID3D12Resource`, `ID3D12DescriptorHeap` and the views written into them.
//!
//! Descriptor handles are real addresses. A CBV/SRV/UAV or sampler handle points into the
//! heap's GPU-visible memory, where a view is a 24-byte Metal Shader Converter entry written
//! directly. An RTV or DSV handle points to a 32-byte slot holding the texture (or view) to
//! render to. Texture views that differ from the resource (format, mips, slices) are kept by
//! the resource, as D3D12 descriptors own nothing.

use std::sync::Mutex;

use doors_d3d12::format;
use doors_d3d12::metal4::{self, Buffer};
use doors_d3d12::resource::{Descriptor, DescriptorHeap as CoreHeap, DescriptorKind, Dimension, NullKind, Sampler, SamplerDesc, Texture, TextureDesc};
use doors_d3d12::state::{self, Storage};
use objc2_metal::{MTLTexture, MTLTextureType};

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::types::{self, *};

pub enum Memory {
    Buffer(Buffer),
    Texture(Texture),
}

pub struct Resource {
    pub memory: Memory,
    pub desc: ResourceDesc,
    heap: HeapProperties,
    /// The sampler feedback mip region of a `D3D12_RESOURCE_DESC1`.
    feedback_region: [u32; 3],
    /// Views that differ from the texture itself, kept as long as the resource.
    views: Mutex<Vec<(ViewKey, Texture)>>,
    /// A compressed target's writable stand-in ([`doors_d3d12::targets`]): its UAVs are of this.
    pub twin: Option<doors_d3d12::targets::Twin>,
    /// What [`doors_d3d12::targets::note`] was told: 1 used, 2 written; [`DOESNT_CONCERN`].
    noted: std::sync::atomic::AtomicU8,
    /// Held by a buffer acceleration structures may be built in.
    _structures: Option<doors_d3d12::acceleration::Memory>,
}

impl Drop for Resource {
    fn drop(&mut self) {
        if let Memory::Buffer(b) = &self.memory {
            crate::typed_views::gone(b.object_id());
        }
    }
}

/// [`Resource::noted`] of a resource not to note.
const DOESNT_CONCERN: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ViewKey {
    /// Of the twin, not the texture itself.
    twin: bool,
    format: u32,
    ty: u64,
    mips: (u32, u32),
    slices: (u32, u32),
    /// An SRV's channel swizzle ([`format::view_swizzle`]).
    swizzle: Option<[u8; 4]>,
}

static RESOURCE_IIDS: [Guid; 6] = [
    g::IID_ID3D12OBJECT,
    g::IID_ID3D12DEVICECHILD,
    g::IID_ID3D12PAGEABLE,
    g::IID_ID3D12RESOURCE,
    g::IID_ID3D12RESOURCE1,
    g::IID_ID3D12RESOURCE2,
];

impl Resource {
    /// A typed buffer view's descriptor. Views are shared and live while descriptors name them
    /// ([`crate::typed_views`]).
    fn typed_buffer(&self, dev: &doors_d3d12::metal4::Device, format: u32, offset: u64, elements: u64, uav: bool) -> Option<Descriptor> {
        let (tex, skip) = self.buffer_view(dev, format, offset, elements, uav)?;
        Some(Descriptor::typed_buffer(self.buffer()?.gpu_address() + offset, &tex, skip))
    }

    /// The view of a UAV's 32-bit counter at `offset`, and the elements it starts early.
    fn counter(&self, dev: &doors_d3d12::metal4::Device, offset: u64) -> Option<(Texture, u32)> {
        const R32_UINT: u32 = 42;
        self.buffer_view(dev, R32_UINT, offset, 1, true)
    }

    fn buffer_view(&self, dev: &doors_d3d12::metal4::Device, format: u32, offset: u64, elements: u64, uav: bool) -> Option<(Texture, u32)> {
        let b = self.buffer()?;
        let key = (b.object_id(), format, offset, elements, uav);
        crate::typed_views::get_or_make(key, || match dev.typed_buffer_view(b, format, offset, elements, uav) {
            Ok(v) => Some(v),
            Err(e) => {
                doors_d3d12::unsupported!("typed buffer view (DXGI {format}, offset {offset}): {e}");
                None
            }
        })
    }

    /// Whether its contents may be in its twin, or come from there.
    pub fn moved(&self) -> bool {
        self.twin.as_ref().is_some_and(|t| t.awake())
    }

    pub fn texture(&self) -> Option<&Texture> {
        match &self.memory {
            Memory::Texture(t) => Some(t),
            Memory::Buffer(_) => None,
        }
    }

    pub fn buffer(&self) -> Option<&Buffer> {
        match &self.memory {
            Memory::Buffer(b) => Some(b),
            Memory::Texture(_) => None,
        }
    }

    /// The texture, view or typed buffer view of this resource that a descriptor names by its
    /// resource ID.
    pub fn view_by_id(&self, id: u64) -> Option<Texture> {
        let own = [self.texture(), self.twin.as_ref().map(|t| t.texture())];
        if let Some(t) = own.into_iter().flatten().find(|t| t.resource_id() == id) {
            return Some(t.clone());
        }
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = views.iter().find(|(_, v)| v.resource_id() == id) {
            return Some(v.clone());
        }
        self.buffer().and(crate::typed_views::by_id(id))
    }

    fn mips(&self) -> u32 {
        self.texture().map_or(1, |t| t.metal().mipmapLevelCount() as u32)
    }

    fn slices(&self) -> u32 {
        self.texture().map_or(1, |t| t.metal().arrayLength() as u32)
    }

    /// The texture itself if the view covers it as it is, else a view (made once, kept).
    fn view(&self, format: u32, ty: MTLTextureType, mips: (u32, u32), slices: (u32, u32)) -> Option<Texture> {
        self.view_mapped(format, ty, mips, slices, None, false)
    }

    /// Notes how the resource is used, for the game's next launch ([`doors_d3d12::targets`]).
    pub fn note(&self, written: bool) {
        use std::sync::atomic::Ordering;
        let bit = if written { 2 } else { 1 };
        let noted = self.noted.load(Ordering::Relaxed);
        if noted & (bit | DOESNT_CONCERN) != 0 {
            return;
        }
        let desc = texture_desc(&self.desc).filter(doors_d3d12::targets::concerns);
        if let Some(d) = &desc {
            doors_d3d12::targets::note(d, written);
        }
        self.noted.fetch_or(if desc.is_some() { bit } else { DOESNT_CONCERN }, Ordering::Relaxed);
    }

    /// [`Resource::view`] for an SRV: its `Shader4ComponentMapping` (and its format's own
    /// channel layout, as with stencil views) become a Metal swizzle.
    fn srv_view(&self, format: u32, ty: MTLTextureType, mips: (u32, u32), slices: (u32, u32), mapping: u32) -> Option<Texture> {
        let swizzle = format::view_swizzle(if format == 0 { self.desc.Format } else { format }, mapping);
        self.view_mapped(format, ty, mips, slices, swizzle, false)
    }

    fn view_mapped(&self, format: u32, ty: MTLTextureType, mips: (u32, u32), slices: (u32, u32), swizzle: Option<[u8; 4]>, twin: bool) -> Option<Texture> {
        let tex = if twin { self.twin.as_ref()?.texture() } else { self.texture()? };
        let format = if format == 0 { self.desc.Format } else { format };
        let metal = tex.metal();
        let whole = mips == (0, self.mips()) && slices == (0, self.slices());
        if format == self.desc.Format && ty == metal.textureType() && whole && swizzle.is_none() {
            return Some(tex.clone());
        }
        let key = ViewKey { twin, format, ty: ty.0 as u64, mips, slices, swizzle };
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = views.iter().find(|(k, _)| *k == key) {
            return Some(v.clone());
        }
        let Some(info) = format::translate(format) else {
            doors_d3d12::unsupported!("view in DXGI format {format}");
            return None;
        };
        let range = |(a, n): (u32, u32)| a as usize..(a + n) as usize;
        match tex.view_swizzled(info.metal.to_metal(), ty, range(mips), range(slices), swizzle) {
            Ok(v) => {
                views.push((key, v.clone()));
                Some(v)
            }
            Err(e) => {
                doors_d3d12::unsupported!("texture view ({key:?}): {e}");
                None
            }
        }
    }
}

pub fn this<'a>(ptr: u64) -> Option<&'a Object<Resource>> {
    // SAFETY: a resource pointer from the game.
    unsafe { com::get::<Resource>(ptr, Kind::Resource) }
}

pub fn texture_desc(d: &ResourceDesc) -> Option<TextureDesc> {
    let dimension = match d.Dimension {
        2 => Dimension::Texture1D,
        3 => Dimension::Texture2D,
        4 => Dimension::Texture3D,
        _ => return None,
    };
    Some(TextureDesc {
        dimension,
        format: d.Format,
        width: d.Width as u32,
        height: d.Height.max(1),
        depth_or_array_size: u32::from(d.DepthOrArraySize.max(1)),
        mip_levels: u32::from(d.MipLevels),
        sample_count: d.SampleDesc.Count.max(1),
        flags: d.Flags,
    })
}

/// How to make a texture that starts in `state`: as `td`, or compressed with a writable twin.
fn made_as(dev: &Object<Device>, td: TextureDesc, state: u32, layout: bool) -> (TextureDesc, Option<doors_d3d12::targets::Twin>) {
    if starts_written(state, layout) {
        return (td, None);
    }
    let Some(plain) = doors_d3d12::targets::compressed(&td) else { return (td, None) };
    match dev.inner.core.twin(&td) {
        Ok(twin) => (plain, Some(twin)),
        Err(e) => {
            doors_d3d12::unsupported!("twin of {td:?}: {e}");
            (td, None)
        }
    }
}

/// Whether a resource's first state (or layout) is for unordered access.
fn starts_written(state: u32, layout: bool) -> bool {
    if layout { uav_layout(state) } else { state & 8 != 0 }
}

/// `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS`, or the direct or compute queue's.
pub fn uav_layout(layout: u32) -> bool {
    matches!(layout, 3 | 20 | 26)
}

/// `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`: the app doesn't need new memory zeroed.
const HEAP_FLAG_CREATE_NOT_ZEROED: u32 = 0x1000;

/// `CreateCommittedResource(heap, heap_flags, desc, state, clear, riid, out)`.
pub fn create_committed(dev: &Object<Device>, c: &Call) -> u64 {
    committed(dev, c, None, c.args[6], c.args[7])
}

/// A game's list of `n` formats at `p`.
pub fn formats<'a>(n: u64, p: u64) -> &'a [u32] {
    let n = n as u32 as usize;
    if n == 0 || p == 0 {
        return &[];
    }
    // SAFETY: as many DXGI formats as the game says, valid for the call.
    unsafe { std::slice::from_raw_parts(p as *const u32, n) }
}

/// Whether views of a `format` texture in any of `castable` read its bits another way. Metal has
/// to be told of that, and doesn't compress such textures: render targets then cost up to twice
/// the GPU time to draw and to sample. It allows views that differ in sRGB alone anyway.
pub fn reinterprets(format: u32, castable: &[u32]) -> bool {
    let bits = |f: u32| doors_d3d12::format::translate(f).map(|i| i.metal.without_srgb());
    castable.iter().any(|f| bits(*f) != bits(format))
}

/// Every `CreateCommittedResource`: `desc` may be a `D3D12_RESOURCE_DESC1`, which starts as a
/// `D3D12_RESOURCE_DESC` does. `castable`, from the calls that start a texture in a layout rather
/// than a state, lists formats to view it in.
pub fn committed(dev: &Object<Device>, c: &Call, castable: Option<&[u32]>, riid: u64, out: u64) -> u64 {
    // SAFETY: the game passes these structs by pointer.
    let (Some(heap), Some(desc)) = (unsafe { types::read::<HeapProperties>(c.args[1]) }, unsafe { types::read::<ResourceDesc>(c.args[3]) })
    else {
        return hr::E_INVALIDARG;
    };
    let storage = storage_of(&heap);
    let core = &dev.inner.core;
    let mut twin = None;
    let memory = if desc.Dimension == 1 {
        let len = desc.Width.max(1) as usize;
        let made = if holds_structures(c.args[4] as u32, &desc) { core.acceleration_buffer(len) } else { core.buffer(len, storage) };
        match made {
            Ok(b) => {
                // D3D12 zero-fills committed resources unless told not to.
                if c.args[2] as u32 & HEAP_FLAG_CREATE_NOT_ZEROED == 0 {
                    core.zero_later(&b);
                }
                Memory::Buffer(b)
            }
            Err(e) => {
                doors_d3d12::unsupported!("CreateCommittedResource buffer of {} bytes: {e}", desc.Width);
                return hr::E_OUTOFMEMORY;
            }
        }
    } else {
        let Some(mut td) = texture_desc(&desc) else { return hr::E_INVALIDARG };
        if castable.is_some_and(|c| reinterprets(desc.Format, c)) {
            td.flags |= doors_d3d12::resource::flags::CASTABLE;
        }
        // Textures in CPU-visible heaps are rare (CUSTOM heaps); they stay GPU memory here.
        let storage = if storage == Storage::Private { Storage::Private } else { Storage::Shared };
        if storage == Storage::Private {
            (td, twin) = made_as(dev, td, c.args[4] as u32, castable.is_some());
        }
        match core.texture(&td, storage) {
            Ok(t) => Memory::Texture(t),
            Err(e) => {
                doors_d3d12::unsupported!("CreateCommittedResource texture {desc:?}: {e}");
                return hr::E_INVALIDARG;
            }
        }
    };
    finish(dev, memory, twin, desc, (c.args[4] as u32, castable.is_some()), heap, riid, out)
}

/// Where a heap's memory lives.
fn storage_of(heap: &HeapProperties) -> Storage {
    match heap.Type {
        4 => match heap.CPUPageProperty {
            // CUSTOM: NOT_AVAILABLE is GPU-only; WRITE_COMBINE and WRITE_BACK are CPU-visible.
            1 => Storage::Private,
            2 => Storage::SharedWriteCombined,
            _ => Storage::Shared,
        },
        t => state::heap_storage(t).unwrap_or(Storage::Private),
    }
}

/// Whether a buffer is made for acceleration structures: by its state, or (with enhanced
/// barriers, which have none) by its flag.
fn holds_structures(state: u32, desc: &ResourceDesc) -> bool {
    const STATE_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x40_0000;
    const FLAG_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x100;
    desc.Dimension == 1 && (state == STATE_RAYTRACING_ACCELERATION_STRUCTURE || desc.Flags & FLAG_RAYTRACING_ACCELERATION_STRUCTURE != 0)
}

/// Fills in a full mip count and hands the resource out. `state`: its first, or its first layout
/// if the second is true.
#[allow(clippy::too_many_arguments)] // what a resource is made of
pub fn finish(dev: &Object<Device>, memory: Memory, twin: Option<doors_d3d12::targets::Twin>, desc: ResourceDesc, (state, layout): (u32, bool), heap: HeapProperties, riid: u64, out: u64) -> u64 {
    let mut desc = desc;
    let structures = match &memory {
        Memory::Buffer(b) if holds_structures(state, &desc) => Some(dev.inner.core.acceleration_memory(b)),
        _ => None,
    };
    if desc.Dimension != 1 && desc.MipLevels == 0 {
        desc.MipLevels = match &memory {
            Memory::Texture(t) => t.metal().mipmapLevelCount() as u16,
            Memory::Buffer(_) => 1,
        };
    }
    let resource = Resource { memory, desc, heap, feedback_region: [0; 3], views: Mutex::new(Vec::new()), twin, noted: Default::default(), _structures: structures };
    if starts_written(state, layout) {
        resource.note(true);
    }
    hand(dev, resource, riid, out)
}

/// `ID3D12Heap`, which placed resources sub-allocate.
pub struct Heap {
    memory: HeapBacking,
    desc: HeapDesc,
}

enum HeapBacking {
    Metal(doors_d3d12::resource::Heap),
    /// The process's own memory at this address (`OpenExistingHeapFromAddress`).
    Process(usize),
}

/// The Metal heap behind an `ID3D12Heap *`, for tile mappings.
pub fn metal_heap<'a>(ptr: u64) -> Option<&'a doors_d3d12::resource::Heap> {
    // SAFETY: a heap pointer from the game, or null.
    match &unsafe { com::get::<Heap>(ptr, Kind::Heap) }?.inner.memory {
        HeapBacking::Metal(h) => Some(h),
        HeapBacking::Process(_) => None,
    }
}

/// `OpenExistingHeapFromAddress` and its kin, once the PE side has found the allocation:
/// (address, size, riid, out).
pub fn open_existing(dev: &Object<Device>, c: &Call) -> u64 {
    let (address, size) = (c.args[1] as usize, c.args[2]);
    if address == 0 || size == 0 || !address.is_multiple_of(65536) {
        return hr::E_INVALIDARG;
    }
    let desc = HeapDesc {
        SizeInBytes: size,
        // CUSTOM, WRITE_BACK, L0; SHARED | SHARED_CROSS_ADAPTER | buffers only, as D3D12 reports.
        Properties: HeapProperties { Type: 4, CPUPageProperty: 3, MemoryPoolPreference: 1, CreationNodeMask: 1, VisibleNodeMask: 1 },
        Alignment: 65536,
        Flags: 0x1 | 0x20 | 0xc0,
    };
    let heap = Heap { memory: HeapBacking::Process(address), desc };
    com::make(g::VTBL_ID3D12HEAP1, Kind::Heap, &HEAP_OBJECT_IIDS, Some(&dev.header), heap, c.args[3], c.args[4])
}

/// `GetCustomHeapProperties`: the CUSTOM heap that stands for a type, on a GPU sharing the
/// CPU's memory (one pool, L0).
pub fn custom_heap(heap_type: u32) -> HeapProperties {
    let page = match heap_type {
        2 | 5 => 2, // UPLOAD, GPU_UPLOAD: WRITE_COMBINE
        3 => 3,     // READBACK: WRITE_BACK
        _ => 1,     // DEFAULT: NOT_AVAILABLE
    };
    HeapProperties { Type: 4, CPUPageProperty: page, MemoryPoolPreference: 1, CreationNodeMask: 1, VisibleNodeMask: 1 }
}

static HEAP_OBJECT_IIDS: [Guid; 5] =
    [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12HEAP, g::IID_ID3D12HEAP1];

/// `CreateHeap(desc, riid, out)` (and `CreateHeap1`, whose protected session is ignored).
pub fn create_heap_object(dev: &Object<Device>, desc: u64, riid: u64, out: u64) -> u64 {
    // SAFETY: a `const D3D12_HEAP_DESC *`.
    let Some(desc) = (unsafe { types::read::<HeapDesc>(desc) }) else { return hr::E_INVALIDARG };
    let core = match dev.inner.core.heap(desc.SizeInBytes as usize, storage_of(&desc.Properties)) {
        Ok(h) => h,
        Err(e) => {
            doors_d3d12::unsupported!("CreateHeap of {} bytes: {e}", desc.SizeInBytes);
            return hr::E_OUTOFMEMORY;
        }
    };
    if desc.Flags & HEAP_FLAG_CREATE_NOT_ZEROED == 0 {
        core.zero_later(&dev.inner.core);
    }
    let heap = Heap { memory: HeapBacking::Metal(core), desc };
    com::make(g::VTBL_ID3D12HEAP1, Kind::Heap, &HEAP_OBJECT_IIDS, Some(&dev.header), heap, riid, out)
}

/// Every `CreatePlacedResource(heap, offset, desc, state, clear, ..., riid, out)`; see
/// [`committed`].
pub fn placed(dev: &Object<Device>, c: &Call, castable: Option<&[u32]>, riid: u64, out: u64) -> u64 {
    // SAFETY: a heap of ours and a `const D3D12_RESOURCE_DESC *`.
    let (Some(heap), Some(desc)) = (unsafe { com::get::<Heap>(c.args[1], Kind::Heap) }, unsafe { types::read::<ResourceDesc>(c.args[3]) })
    else {
        return hr::E_INVALIDARG;
    };
    let offset = c.args[2] as usize;
    let mut twin = None;
    let memory = if desc.Dimension == 1 {
        let len = desc.Width.max(1) as usize;
        let made = match &heap.inner.memory {
            HeapBacking::Metal(h) => h.buffer(offset, len),
            HeapBacking::Process(_) if offset + len > heap.inner.desc.SizeInBytes as usize => return hr::E_INVALIDARG,
            // SAFETY: inside the allocation the game opened, which it keeps while it's in use.
            HeapBacking::Process(address) => unsafe { dev.inner.core.buffer_over_memory(address + offset, len) },
        };
        match made {
            Ok(b) => Memory::Buffer(b),
            Err(e) => {
                doors_d3d12::unsupported!("CreatePlacedResource buffer at {offset}: {e}");
                return hr::E_INVALIDARG;
            }
        }
    } else {
        let Some(mut td) = texture_desc(&desc) else { return hr::E_INVALIDARG };
        if castable.is_some_and(|c| reinterprets(desc.Format, c)) {
            td.flags |= doors_d3d12::resource::flags::CASTABLE;
        }
        let HeapBacking::Metal(metal) = &heap.inner.memory else { return hr::E_INVALIDARG };
        if storage_of(&heap.inner.desc.Properties) == Storage::Private {
            (td, twin) = made_as(dev, td, c.args[4] as u32, castable.is_some());
        }
        match metal.texture(offset, &td) {
            Ok(t) => Memory::Texture(t),
            Err(e) => {
                doors_d3d12::unsupported!("CreatePlacedResource texture at {offset} {desc:?}: {e}");
                return hr::E_INVALIDARG;
            }
        }
    };
    finish(dev, memory, twin, desc, (c.args[4] as u32, castable.is_some()), heap.inner.desc.Properties, riid, out)
}

pub fn heap_object_method(index: usize, c: &mut Call) -> Option<u64> {
    if matches!(index, g::ID3D12HEAP1_GETPROTECTEDRESOURCESESSION | g::ID3D12RESOURCE1_GETPROTECTEDRESOURCESESSION) {
        return Some(hr::DXGI_ERROR_NOT_FOUND); // nothing is protected
    }
    if index != g::ID3D12HEAP_GETDESC {
        return None;
    }
    // SAFETY: `This` of a heap method.
    let h = unsafe { com::get::<Heap>(c.args[0], Kind::Heap) }?;
    // SAFETY: the hidden return pointer.
    unsafe { types::write(c.args[1], h.inner.desc) };
    Some(c.args[1])
}

/// A resource object for a texture made elsewhere (swapchain back buffers), with one reference.
pub fn new_texture(dev: &Object<Device>, texture: Texture, desc: ResourceDesc) -> *mut Object<Resource> {
    let resource = Resource {
        memory: Memory::Texture(texture),
        desc,
        heap: HeapProperties { Type: 1, ..HeapProperties::default() },
        feedback_region: [0; 3],
        views: Mutex::new(Vec::new()),
        twin: None,
        noted: DOESNT_CONCERN.into(),
        _structures: None,
    };
    com::create(g::VTBL_ID3D12RESOURCE2, Kind::Resource, &RESOURCE_IIDS, Some(&dev.header), resource)
}

/// Wraps `resource` and answers `riid` with it.
pub fn hand(dev: &Object<Device>, resource: Resource, riid: u64, out: u64) -> u64 {
    let obj = com::create(g::VTBL_ID3D12RESOURCE2, Kind::Resource, &RESOURCE_IIDS, Some(&dev.header), resource);
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, riid, out);
    com::release(header);
    result
}

/// `GetCopyableFootprints(desc, first, count, base, layouts, rows, row_sizes, total)`.
pub fn copyable_footprints(c: &Call) {
    // SAFETY: a `const D3D12_RESOURCE_DESC *`.
    let Some(desc) = (unsafe { types::read::<ResourceDesc>(c.args[1]) }) else { return };
    let (first, count, base) = (c.args[2] as u32, c.args[3] as u32, c.args[4]);
    let (layouts, rows_out, sizes_out, total_out) =
        (c.args[5] as *mut PlacedFootprint, c.args[6] as *mut u32, c.args[7] as *mut u64, c.args[8] as *mut u64);
    let mut total = 0u64;
    if desc.Dimension == 1 {
        // A buffer is one subresource, its own width.
        // SAFETY: the out-pointers the game passes are either null or valid for `count` items.
        unsafe {
            if let Some(l) = layouts.as_mut() {
                *l = PlacedFootprint {
                    Offset: base,
                    Footprint: SubresourceFootprint { Format: 0, Width: desc.Width as u32, Height: 1, Depth: 1, RowPitch: desc.Width as u32 },
                };
            }
            if let Some(r) = rows_out.as_mut() {
                *r = 1;
            }
            if let Some(s) = sizes_out.as_mut() {
                *s = desc.Width;
            }
            if let Some(t) = total_out.as_mut() {
                *t = desc.Width;
            }
        }
        return;
    }
    let Some((bytes, bw, bh)) = format::element_size(desc.Format) else {
        doors_d3d12::unsupported!("GetCopyableFootprints for DXGI format {}", desc.Format);
        // SAFETY: as above.
        if let Some(t) = unsafe { total_out.as_mut() } {
            *t = u64::MAX;
        }
        return;
    };
    let mips = u32::from(desc.MipLevels.max(1));
    let three_d = desc.Dimension == 4;
    let array = if three_d { 1 } else { u32::from(desc.DepthOrArraySize.max(1)) };
    let mut offset = 0u64;
    for i in 0..count {
        let sub = first + i;
        let mip = sub % mips;
        let _slice = (sub / mips) % array;
        let w = ((desc.Width as u32) >> mip).max(1);
        let h = (desc.Height >> mip).max(1);
        let d = if three_d { (u32::from(desc.DepthOrArraySize) >> mip).max(1) } else { 1 };
        let (blocks_w, rows) = (w.div_ceil(bw), h.div_ceil(bh));
        let row_size = u64::from(blocks_w) * u64::from(bytes);
        let pitch = row_size.next_multiple_of(256);
        offset = offset.next_multiple_of(512);
        let size = pitch * (u64::from(rows) * u64::from(d) - 1) + row_size;
        // SAFETY: the out-arrays hold `count` entries when not null.
        unsafe {
            if !layouts.is_null() {
                *layouts.add(i as usize) = PlacedFootprint {
                    Offset: base + offset,
                    Footprint: SubresourceFootprint {
                        Format: desc.Format,
                        Width: w.next_multiple_of(bw),
                        Height: h.next_multiple_of(bh),
                        Depth: d,
                        RowPitch: pitch as u32,
                    },
                };
            }
            if !rows_out.is_null() {
                *rows_out.add(i as usize) = rows;
            }
            if !sizes_out.is_null() {
                *sizes_out.add(i as usize) = row_size;
            }
        }
        total = offset + size;
        offset += size;
    }
    // SAFETY: as above.
    if let Some(t) = unsafe { total_out.as_mut() } {
        *t = total;
    }
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !matches!(
        index,
        g::ID3D12RESOURCE_MAP
            | g::ID3D12RESOURCE_UNMAP
            | g::ID3D12RESOURCE_GETDESC
            | g::ID3D12RESOURCE_GETGPUVIRTUALADDRESS
            | g::ID3D12RESOURCE_GETHEAPPROPERTIES
            | g::ID3D12RESOURCE_WRITETOSUBRESOURCE
            | g::ID3D12RESOURCE_READFROMSUBRESOURCE
            | g::ID3D12RESOURCE2_GETDESC1
    ) {
        return None;
    }
    let r = this(c.args[0])?;
    Some(match index {
        g::ID3D12RESOURCE_MAP => {
            // Unified memory: the CPU pointer is the buffer's own storage, no staging.
            let Some(b) = r.inner.buffer() else {
                // Mapping a texture gives no pointer: it's for Write/ReadToSubresource.
                let ok = c.args[3] == 0 && r.inner.texture().is_some_and(Texture::cpu_visible);
                return Some(if ok { hr::S_OK } else { hr::E_INVALIDARG });
            };
            // SAFETY: CPU-visible storage; D3D12 makes the app synchronize with the GPU.
            let Some(bytes) = (unsafe { b.map::<u8>() }) else {
                doors_d3d12::invalid!("Map of a buffer in a GPU-only heap");
                return Some(hr::E_INVALIDARG);
            };
            // SAFETY: a `void **` or null (Map just to make it CPU-visible).
            unsafe { types::write(c.args[3], bytes.as_mut_ptr()) };
            hr::S_OK
        }
        g::ID3D12RESOURCE_UNMAP => 0,
        g::ID3D12RESOURCE_WRITETOSUBRESOURCE => {
            // (subresource, box, data, row pitch, slice pitch)
            let a = c.args;
            let Some(t) = r.inner.texture() else { return Some(hr::E_INVALIDARG) };
            // SAFETY: the game's data at those pitches; it synchronizes with the GPU.
            let ok = unsafe { t.write_from_cpu(a[1] as u32, crate::list::region(a[2]), a[3] as *const u8, a[4] as u32 as usize, a[5] as u32 as usize) };
            if ok { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::ID3D12RESOURCE_READFROMSUBRESOURCE => {
            // (data, row pitch, slice pitch, subresource, box)
            let a = c.args;
            let Some(t) = r.inner.texture() else { return Some(hr::E_INVALIDARG) };
            // SAFETY: as above.
            let ok = unsafe { t.read_to_cpu(a[4] as u32, crate::list::region(a[5]), a[1] as *mut u8, a[2] as u32 as usize, a[3] as u32 as usize) };
            if ok { hr::S_OK } else { hr::E_INVALIDARG }
        }
        g::ID3D12RESOURCE2_GETDESC1 => {
            // D3D12_RESOURCE_DESC1: the desc, then the sampler feedback mip region.
            // SAFETY: the hidden return pointer.
            unsafe {
                types::write(c.args[1], r.inner.desc);
                types::write(c.args[1] + 52, r.inner.feedback_region);
            }
            c.args[1]
        }
        g::ID3D12RESOURCE_GETDESC => {
            // SAFETY: the hidden return pointer.
            unsafe { types::write(c.args[1], r.inner.desc) };
            c.args[1]
        }
        g::ID3D12RESOURCE_GETGPUVIRTUALADDRESS => r.inner.buffer().map_or(0, Buffer::gpu_address),
        g::ID3D12RESOURCE_GETHEAPPROPERTIES => {
            // SAFETY: optional out-pointers.
            unsafe {
                types::write(c.args[1], r.inner.heap);
                types::write(c.args[2], 0u32);
            }
            hr::S_OK
        }
        _ => unreachable!(),
    })
}

// ---- Descriptor heaps ----

/// An RTV or DSV slot: what a handle into such a heap points at.
#[repr(C)]
pub struct TargetSlot {
    /// The texture to render to, owned by the slot (null when empty).
    pub view: *mut Texture,
    _reserved: [u64; 3],
}

const _: () = assert!(size_of::<TargetSlot>() == 32, "matches GetDescriptorHandleIncrementSize");

pub enum HeapMemory {
    /// CBV/SRV/UAV or sampler descriptors in GPU-visible memory.
    Shader(CoreHeap),
    /// RTV or DSV slots in CPU memory.
    Targets(Box<[TargetSlot]>),
}

pub struct DescriptorHeap {
    pub memory: HeapMemory,
    desc: DescriptorHeapDesc,
}

// SAFETY: slots are written by the app at distinct handles (its job, as in D3D12); the
// textures in them are thread-safe.
unsafe impl Send for DescriptorHeap {}
unsafe impl Sync for DescriptorHeap {}

impl Drop for DescriptorHeap {
    fn drop(&mut self) {
        if let HeapMemory::Shader(heap) = &self.memory
            && self.desc.Type == 0
        {
            // SAFETY: the heap's `len()` descriptors, still alive.
            let slots = unsafe { std::slice::from_raw_parts(heap.cpu_address() as *const Descriptor, heap.len()) };
            for d in slots.iter().filter(|d| d.buffer_view().is_some()) {
                crate::typed_views::forgot(d);
            }
        }
        if let HeapMemory::Targets(slots) = &mut self.memory {
            for s in slots.iter_mut() {
                if !s.view.is_null() {
                    // SAFETY: slots own their texture, made by `Box::into_raw`.
                    drop(unsafe { Box::from_raw(s.view) });
                }
            }
        }
    }
}

static HEAP_IIDS: [Guid; 4] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PAGEABLE, g::IID_ID3D12DESCRIPTORHEAP];

/// `CreateDescriptorHeap(desc, riid, out)`.
pub fn create_heap(dev: &Object<Device>, c: &Call) -> u64 {
    // SAFETY: a `const D3D12_DESCRIPTOR_HEAP_DESC *`.
    let Some(desc) = (unsafe { types::read::<DescriptorHeapDesc>(c.args[1]) }) else { return hr::E_INVALIDARG };
    let count = desc.NumDescriptors.max(1) as usize;
    let memory = match desc.Type {
        0 | 1 => {
            let kind = if desc.Type == 0 { DescriptorKind::CbvSrvUav } else { DescriptorKind::Sampler };
            match CoreHeap::new(&dev.inner.core, kind, count) {
                Ok(h) => HeapMemory::Shader(h),
                Err(_) => return hr::E_OUTOFMEMORY,
            }
        }
        2 | 3 => HeapMemory::Targets((0..count).map(|_| TargetSlot { view: std::ptr::null_mut(), _reserved: [0; 3] }).collect()),
        _ => return hr::E_INVALIDARG,
    };
    let obj = com::create(g::VTBL_ID3D12DESCRIPTORHEAP, Kind::DescriptorHeap, &HEAP_IIDS, Some(&dev.header), DescriptorHeap { memory, desc });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[2], c.args[3]);
    com::release(header);
    result
}

pub fn heap_method(index: usize, c: &mut Call) -> Option<u64> {
    if !matches!(
        index,
        g::ID3D12DESCRIPTORHEAP_GETDESC
            | g::ID3D12DESCRIPTORHEAP_GETCPUDESCRIPTORHANDLEFORHEAPSTART
            | g::ID3D12DESCRIPTORHEAP_GETGPUDESCRIPTORHANDLEFORHEAPSTART
    ) {
        return None;
    }
    // SAFETY: `This` of a descriptor heap method.
    let h = unsafe { com::get::<DescriptorHeap>(c.args[0], Kind::DescriptorHeap) }?;
    let value = match index {
        g::ID3D12DESCRIPTORHEAP_GETDESC => {
            // SAFETY: the hidden return pointer.
            unsafe { types::write(c.args[1], h.inner.desc) };
            return Some(c.args[1]);
        }
        g::ID3D12DESCRIPTORHEAP_GETCPUDESCRIPTORHANDLEFORHEAPSTART => match &h.inner.memory {
            HeapMemory::Shader(m) => m.cpu_address(),
            HeapMemory::Targets(s) => s.as_ptr() as u64,
        },
        _ => match &h.inner.memory {
            HeapMemory::Shader(m) if h.inner.desc.Flags & 1 != 0 => m.gpu_address(0),
            _ => 0, // not shader-visible: no GPU handle
        },
    };
    // SAFETY: the hidden return pointer (a handle is one 64-bit value).
    unsafe { types::write(c.args[1], value) };
    Some(c.args[1])
}

// ---- Views ----

fn put(handle: u64, d: Descriptor) {
    if handle == 0 {
        return;
    }
    // SAFETY: a CPU handle into a CBV/SRV/UAV or sampler heap points at a descriptor.
    let old = unsafe { types::read::<Descriptor>(handle) }.unwrap_or_default();
    // SAFETY: as above.
    unsafe { types::write(handle, d) };
    crate::typed_views::wrote(&old, &d);
}

fn put_target(handle: u64, view: Option<Texture>) {
    let slot = handle as *mut TargetSlot;
    if slot.is_null() {
        return;
    }
    // SAFETY: an RTV/DSV handle points at a slot of ours.
    unsafe {
        let old = std::mem::replace(&mut (*slot).view, view.map_or(std::ptr::null_mut(), |v| Box::into_raw(Box::new(v))));
        if !old.is_null() {
            drop(Box::from_raw(old));
        }
    }
}

/// The texture an RTV/DSV handle holds.
pub fn target(handle: u64) -> Option<&'static Texture> {
    // SAFETY: an RTV/DSV handle points at a slot of ours; the slot outlives the recording.
    unsafe { (handle as *const TargetSlot).as_ref().and_then(|s| s.view.as_ref()) }
}

/// An array view's slice count: `ArraySize`, with -1 (all) and overruns cut to what's there.
fn array_size(first: u32, size: u32, total: u32) -> u32 {
    let left = total.saturating_sub(first).max(1);
    if size == u32::MAX || size == 0 { left } else { size.min(left) }
}

fn mip_range(most_detailed: u32, levels: u32, total: u32) -> (u32, u32) {
    let left = total.saturating_sub(most_detailed);
    (most_detailed, if levels == u32::MAX || levels == 0 { left } else { levels.min(left) })
}

/// `CreateShaderResourceView(resource, desc, handle)`.
pub fn srv(dev: &Object<Device>, c: &Call) {
    // SAFETY: an optional `const D3D12_SHADER_RESOURCE_VIEW_DESC *`.
    let desc = unsafe { types::read::<ShaderResourceViewDesc>(c.args[2]) };
    if let Some(d) = desc.filter(|d| d.ViewDimension == 11) {
        // RAYTRACING_ACCELERATION_STRUCTURE: named by address, with no resource. A null one's
        // header is zeros, which rays miss.
        let address = u64::from(d.u[0]) | (u64::from(d.u[1]) << 32);
        let address = if address == 0 { dev.inner.core.null_buffer().map_or(0, |b| b.gpu_address()) } else { address };
        return put(c.args[3], Descriptor { gpu_va: address, ..Descriptor::default() });
    }
    let Some(r) = this(c.args[1]) else {
        // SRV buffer flags are in the fifth word, after the 64-bit first element.
        let d = desc.map(|d| (d.ViewDimension, d.Format, d.u[3] != 0 || d.u[4] & 1 != 0));
        return put(c.args[3], null_view(dev, d));
    };
    let r = &r.inner;
    if let Some(b) = r.buffer() {
        let Some(d) = desc else {
            doors_d3d12::invalid!("buffer SRV without a view desc");
            return;
        };
        let first = u64::from(d.u[0]) | (u64::from(d.u[1]) << 32);
        let (count, stride, flags) = (u64::from(d.u[2]), u64::from(d.u[3]), d.u[4]);
        let stride = if stride != 0 {
            stride
        } else if flags & 1 != 0 {
            4 // RAW
        } else {
            let elem = u64::from(format::element_size(d.Format).map_or(4, |e| e.0));
            if let Some(desc) = r.typed_buffer(&dev.inner.core, d.Format, first * elem, count, false) {
                return put(c.args[3], desc);
            }
            elem
        };
        return put(c.args[3], Descriptor::buffer(b.gpu_address() + first * stride, count * stride));
    }
    let (mips, slices) = (r.mips(), r.slices());
    let mapping = desc.map_or(format::DEFAULT_MAPPING, |d| d.Shader4ComponentMapping);
    let (format, ty, m, s, lod) = match desc {
        None => (0, r.texture().map(|t| t.metal().textureType()).unwrap_or(MTLTextureType::Type2D), (0, mips), (0, slices), 0.0),
        Some(d) => {
            let u = d.u;
            let f = |i: usize| f32::from_bits(u[i]);
            match d.ViewDimension {
                2 => (d.Format, MTLTextureType::Type1D, mip_range(u[0], u[1], mips), (0, 1), f(2)),
                3 => (d.Format, MTLTextureType::Type1DArray, mip_range(u[0], u[1], mips), (u[2], u[3]), f(4)),
                4 => (d.Format, MTLTextureType::Type2D, mip_range(u[0], u[1], mips), (0, 1), f(3)),
                5 => (d.Format, MTLTextureType::Type2DArray, mip_range(u[0], u[1], mips), (u[2], u[3]), f(5)),
                6 => (d.Format, MTLTextureType::Type2DMultisample, (0, 1), (0, 1), 0.0),
                7 => (d.Format, MTLTextureType::Type2DMultisampleArray, (0, 1), (u[0], u[1]), 0.0),
                8 => (d.Format, MTLTextureType::Type3D, mip_range(u[0], u[1], mips), (0, 1), f(2)),
                9 => (d.Format, MTLTextureType::TypeCube, mip_range(u[0], u[1], mips), (0, 6), f(2)),
                10 => (d.Format, MTLTextureType::TypeCubeArray, mip_range(u[0], u[1], mips), (u[2], u[3] * 6), f(4)),
                other => {
                    doors_d3d12::unsupported!("SRV view dimension {other}");
                    return;
                }
            }
        }
    };
    // ResourceMinLODClamp (absolute, from mip 0): converted shaders honour it only for implicit-LOD
    // sampling, so whole mips below it are cut from the view itself; the fraction stays in the
    // descriptor.
    let (m, lod) = if lod >= 1.0 && m.1 > 1 {
        let last = m.0 + m.1 - 1;
        let first = (lod.floor() as u32).clamp(m.0, last);
        ((first, last + 1 - first), (lod - first as f32).max(0.0))
    } else {
        (m, lod)
    };
    if let Some(v) = r.srv_view(format, ty, m, s, mapping) {
        put(c.args[3], Descriptor::texture(&v, lod));
    }
}

/// `CreateUnorderedAccessView(resource, counter, desc, handle)`.
pub fn uav(dev: &Object<Device>, c: &Call) {
    let Some(r) = this(c.args[1]) else {
        // SAFETY: an optional `const D3D12_UNORDERED_ACCESS_VIEW_DESC *`.
        let desc = unsafe { types::read::<UnorderedAccessViewDesc>(c.args[3]) };
        let d = desc.map(|d| (d.ViewDimension, d.Format, d.u[3] != 0 || d.u[6] & 1 != 0));
        return put(c.args[4], null_view(dev, d));
    };
    // SAFETY: an optional `const D3D12_UNORDERED_ACCESS_VIEW_DESC *`.
    let desc = unsafe { types::read::<UnorderedAccessViewDesc>(c.args[3]) };
    let r = &r.inner;
    if let Some(b) = r.buffer() {
        let Some(d) = desc else { return };
        let first = u64::from(d.u[0]) | (u64::from(d.u[1]) << 32);
        let (count, stride, flags) = (u64::from(d.u[2]), u64::from(d.u[3]), d.u[6]);
        let stride = if stride != 0 {
            stride
        } else if flags & 1 != 0 {
            4
        } else {
            let elem = u64::from(format::element_size(d.Format).map_or(4, |e| e.0));
            if let Some(desc) = r.typed_buffer(&dev.inner.core, d.Format, first * elem, count, true) {
                return put(c.args[4], desc);
            }
            elem
        };
        let (at, len) = (b.gpu_address() + first * stride, count * stride);
        let counter = this(c.args[2]).and_then(|k| {
            let offset = u64::from(d.u[4]) | (u64::from(d.u[5]) << 32);
            k.inner.counter(&dev.inner.core, offset)
        });
        return put(c.args[4], match counter {
            Some((view, skip)) => Descriptor::counted_buffer(at, len, &view, skip),
            None => Descriptor::buffer(at, len),
        });
    }
    let slices = r.slices();
    let (format, ty, m, s) = match desc {
        None => (0, r.texture().map(|t| t.metal().textureType()).unwrap_or(MTLTextureType::Type2D), (0, 1), (0, slices)),
        Some(d) => {
            let u = d.u;
            match d.ViewDimension {
                2 => (d.Format, MTLTextureType::Type1D, (u[0], 1), (0, 1)),
                3 => (d.Format, MTLTextureType::Type1DArray, (u[0], 1), (u[1], array_size(u[1], u[2], slices))),
                4 => (d.Format, MTLTextureType::Type2D, (u[0], 1), (0, 1)),
                5 => (d.Format, MTLTextureType::Type2DArray, (u[0], 1), (u[1], array_size(u[1], u[2], slices))),
                8 => (d.Format, MTLTextureType::Type3D, (u[0], 1), (0, 1)),
                other => {
                    doors_d3d12::unsupported!("UAV view dimension {other}");
                    return;
                }
            }
        }
    };
    if let Some(v) = r.view_mapped(format, ty, m, s, None, r.twin.is_some()) {
        put(c.args[4], Descriptor::texture(&v, 0.0));
    }
}

/// A D3D12 null view: reads zero, writes go nowhere that matters. `d` is the view's dimension
/// (SRV and UAV dimensions agree up to 3D), format, and whether a buffer view is raw or
/// structured.
fn null_view(dev: &Object<Device>, d: Option<(u32, u32, bool)>) -> Descriptor {
    let core = &dev.inner.core;
    let Some((dimension, format, raw)) = d else { return Descriptor::default() };
    if doors_d3d12::log::skipped("nullviews") {
        return Descriptor::default();
    }
    let kind = NullKind::of(format);
    let ty = match dimension {
        1 if raw => {
            return core.null_buffer().map_or_else(Descriptor::default, |b| Descriptor::buffer(b.gpu_address(), b.len() as u64));
        }
        1 => {
            return match (core.null_buffer(), core.null_texture(MTLTextureType::TypeTextureBuffer, kind)) {
                (Some(b), Some(t)) => Descriptor::typed_buffer(b.gpu_address(), &t, 0),
                _ => Descriptor::default(),
            };
        }
        2 => MTLTextureType::Type1D,
        3 => MTLTextureType::Type1DArray,
        4 => MTLTextureType::Type2D,
        5 => MTLTextureType::Type2DArray,
        6 => MTLTextureType::Type2DMultisample,
        7 => MTLTextureType::Type2DMultisampleArray,
        8 => MTLTextureType::Type3D,
        9 => MTLTextureType::TypeCube,
        10 => MTLTextureType::TypeCubeArray,
        _ => return Descriptor::default(),
    };
    core.null_texture(ty, kind).map_or_else(Descriptor::default, |t| Descriptor::texture(&t, 0.0))
}

/// `CreateConstantBufferView(desc, handle)`.
pub fn cbv(c: &Call) {
    // SAFETY: a `const D3D12_CONSTANT_BUFFER_VIEW_DESC *`.
    let d = unsafe { types::read::<ConstantBufferViewDesc>(c.args[1]) }.unwrap_or_default();
    put(c.args[2], Descriptor::buffer(d.BufferLocation, u64::from(d.SizeInBytes)));
}

/// `CreateRenderTargetView(resource, desc, handle)`.
pub fn rtv(c: &Call) {
    let Some(r) = this(c.args[1]) else { return put_target(c.args[3], None) };
    let r = &r.inner;
    // SAFETY: an optional `const D3D12_RENDER_TARGET_VIEW_DESC *`.
    let view = match unsafe { types::read::<RenderTargetViewDesc>(c.args[2]) } {
        None => r.view(0, r.texture().map(|t| t.metal().textureType()).unwrap_or(MTLTextureType::Type2D), (0, r.mips()), (0, r.slices())),
        Some(d) => {
            let u = d.u;
            match d.ViewDimension {
                2 => r.view(d.Format, MTLTextureType::Type1D, (u[0], 1), (0, 1)),
                4 => r.view(d.Format, MTLTextureType::Type2D, (u[0], 1), (0, 1)),
                3 => r.view(d.Format, MTLTextureType::Type2D, (u[0], 1), (u[1], 1)),
                // Arrays: several slices are rendered to as layers (SV_RenderTargetArrayIndex).
                5 => match array_size(u[1], u[2], r.slices()) {
                    1 => r.view(d.Format, MTLTextureType::Type2D, (u[0], 1), (u[1], 1)),
                    n => r.view(d.Format, MTLTextureType::Type2DArray, (u[0], 1), (u[1], n)),
                },
                6 => r.view(d.Format, MTLTextureType::Type2DMultisample, (0, 1), (0, 1)),
                7 => match array_size(u[0], u[1], r.slices()) {
                    1 => r.view(d.Format, MTLTextureType::Type2DMultisample, (0, 1), (u[0], 1)),
                    n => r.view(d.Format, MTLTextureType::Type2DMultisampleArray, (0, 1), (u[0], n)),
                },
                // 3D: the mip whole, with its depth slices chosen in the pass.
                8 => {
                    let depth = (u32::from(r.desc.DepthOrArraySize) >> u[0]).max(1);
                    let first = u[1].min(depth - 1);
                    let count = if u[2] == u32::MAX { depth - first } else { u[2].clamp(1, depth - first) };
                    r.view(d.Format, MTLTextureType::Type3D, (u[0], 1), (0, 1)).map(|t| t.with_planes(first, count))
                }
                other => {
                    doors_d3d12::unsupported!("RTV view dimension {other}");
                    None
                }
            }
        }
    };
    put_target(c.args[3], view);
}

/// `CreateDepthStencilView(resource, desc, handle)`.
pub fn dsv(c: &Call) {
    let Some(r) = this(c.args[1]) else { return put_target(c.args[3], None) };
    let r = &r.inner;
    // SAFETY: an optional `const D3D12_DEPTH_STENCIL_VIEW_DESC *`.
    let view = match unsafe { types::read::<DepthStencilViewDesc>(c.args[2]) } {
        None => r.texture().cloned(),
        Some(d) => {
            let u = d.u;
            // Depth views keep the resource's own Metal format: Metal has one depth format per
            // D3D12 family, and typeless depth resources view as it.
            match d.ViewDimension {
                3 => r.view(r.desc.Format, MTLTextureType::Type2D, (u[0], 1), (0, 1)),
                4 => match array_size(u[1], u[2], r.slices()) {
                    1 => r.view(r.desc.Format, MTLTextureType::Type2D, (u[0], 1), (u[1], 1)),
                    n => r.view(r.desc.Format, MTLTextureType::Type2DArray, (u[0], 1), (u[1], n)),
                },
                5 => r.texture().cloned(),
                other => {
                    doors_d3d12::unsupported!("DSV view dimension {other}");
                    None
                }
            }
        }
    };
    put_target(c.args[3], view);
}

/// Samplers made so far, by description: D3D12 writes samplers straight into heaps with no
/// object to own them, and games reuse a handful of descriptions.
static SAMPLERS: Mutex<Vec<((types::SamplerDesc, bool), Sampler)>> = Mutex::new(Vec::new());

/// `CreateSampler(desc, handle)`.
pub fn sampler(dev: &Object<Device>, c: &Call, unnormalized: bool) {
    // SAFETY: a `const D3D12_SAMPLER_DESC *`.
    let Some(d) = (unsafe { types::read::<types::SamplerDesc>(c.args[1]) }) else { return };
    let mut cache = SAMPLERS.lock().unwrap_or_else(|e| e.into_inner());
    let s = match cache.iter().find(|(k, _)| *k == (d, unnormalized)) {
        Some((_, s)) => s.clone(),
        None => {
            let desc = SamplerDesc {
                filter: d.Filter,
                address: [d.AddressU, d.AddressV, d.AddressW],
                mip_lod_bias: d.MipLODBias,
                max_anisotropy: d.MaxAnisotropy,
                comparison: d.ComparisonFunc,
                border_color: d.BorderColor,
                min_lod: d.MinLOD,
                max_lod: d.MaxLOD,
                unnormalized,
            };
            match dev.inner.core.sampler(&desc) {
                Ok(s) => {
                    cache.push(((d, unnormalized), s.clone()));
                    s
                }
                Err(e) => {
                    doors_d3d12::unsupported!("CreateSampler {d:?}: {e}");
                    return;
                }
            }
        }
    };
    put(c.args[2], Descriptor::sampler(&s));
}

/// `CopyDescriptorsSimple(count, dst, src, type)`.
pub fn copy_simple(c: &Call) {
    copy(c.args[2], c.args[3], c.args[1] as usize, c.args[4]);
}

fn copy(dst: u64, src: u64, count: usize, heap_type: u64) {
    if dst == 0 || src == 0 || count == 0 {
        return;
    }
    match heap_type {
        0 | 1 => {
            // SAFETY: both handles point at `count` descriptors in heaps of ours (which may
            // overlap: the source is read whole first).
            let (from, to) = unsafe {
                (
                    std::slice::from_raw_parts(src as *const Descriptor, count).to_vec(),
                    std::slice::from_raw_parts_mut(dst as *mut Descriptor, count),
                )
            };
            for (old, new) in to.iter_mut().zip(&from) {
                crate::typed_views::wrote(old, new);
                *old = *new;
            }
        }
        _ => {
            for i in 0..count as u64 {
                let at = i * size_of::<TargetSlot>() as u64;
                put_target(dst + at, target(src + at).cloned());
            }
        }
    }
}

/// `CopyDescriptors(dst_ranges, dst_starts, dst_sizes, src_ranges, src_starts, src_sizes, type)`.
pub fn copy_ranges(c: &Call) {
    let (nd, dst_starts, dst_sizes) = (c.args[1] as usize, c.args[2] as *const u64, c.args[3] as *const u32);
    let (ns, src_starts, src_sizes) = (c.args[4] as usize, c.args[5] as *const u64, c.args[6] as *const u32);
    let ty = c.args[7];
    let stride = u64::from(crate::device::descriptor_increment(ty));
    // SAFETY: arrays of `nd`/`ns` entries; null sizes mean ranges of one.
    let size = |p: *const u32, i: usize| if p.is_null() { 1 } else { unsafe { *p.add(i) } };
    let (mut di, mut doff, mut si, mut soff) = (0usize, 0u32, 0usize, 0u32);
    while di < nd && si < ns {
        let (dn, sn) = (size(dst_sizes, di), size(src_sizes, si));
        let n = (dn - doff).min(sn - soff);
        // SAFETY: as above.
        let (d, s) = unsafe { (*dst_starts.add(di), *src_starts.add(si)) };
        copy(d + u64::from(doff) * stride, s + u64::from(soff) * stride, n as usize, ty);
        doff += n;
        soff += n;
        if doff == dn {
            di += 1;
            doff = 0;
        }
        if soff == sn {
            si += 1;
            soff = 0;
        }
    }
}

const _: Option<metal4::Fence> = None;
