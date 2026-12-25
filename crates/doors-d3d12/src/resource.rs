//! Resources: textures, heaps and placed resources, samplers and descriptor heaps.
//!
//! | D3D12                                   | Metal 4 here                                        |
//! |-----------------------------------------|-----------------------------------------------------|
//! | `CreateCommittedResource` (texture)     | [`Device::texture`]: a resident `MTLTexture`        |
//! | `CreateHeap` / `CreatePlacedResource`   | [`Device::heap`] + [`Heap::buffer`] / [`Heap::texture`] (placement heap) |
//! | `GetResourceAllocationInfo`             | [`Device::texture_allocation`]                      |
//! | `CreateSampler`                         | [`Device::sampler`]: argument-buffer-capable sampler |
//! | `CreateDescriptorHeap` (shader visible) | [`DescriptorHeap`]: GPU-visible table, 24 B/descriptor |
//! | `CreateShaderResourceView` / `…UAV` / `…CBV` | [`DescriptorHeap::set_texture`] / [`DescriptorHeap::set_buffer`] |
//! | `CopyDescriptors(Simple)`               | [`DescriptorHeap::copy_from`]: a memcpy             |
//! | `GetGPUDescriptorHandleForHeapStart`    | [`DescriptorHeap::gpu_address`], a root descriptor table address |
//!
//! Descriptor entries use the layout of Apple's Metal Shader Converter (`IRDescriptorTableEntry`:
//! GPU address, texture or sampler resource ID, metadata), so the shaders it converts read
//! descriptor heaps bindlessly: binding a table costs one root address and nothing per descriptor.
//!
//! Everything is hazard-untracked (D3D12 apps declare their own barriers) and made resident on
//! the device's residency set when created.

use std::sync::atomic::{AtomicBool, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCompareFunction, MTLDevice, MTLHazardTrackingMode, MTLHeap, MTLHeapDescriptor, MTLHeapType, MTLPixelFormat,
    MTLResourceID, MTLResourceOptions, MTLSamplerBorderColor, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerMipFilter, MTLSamplerReductionMode, MTLSamplerState, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage,
};

use crate::format;
use crate::metal4::{Buffer, Device, Error, Result};
use crate::state::{self, Storage};

/// The 64-bit handle Metal shaders use to find a texture or sampler in an argument buffer.
pub(crate) fn resource_id(id: MTLResourceID) -> u64 {
    // SAFETY: `MTLResourceID` is `#[repr(C)]` around a single `u64`.
    unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
}

fn storage_mode(storage: Storage) -> (MTLStorageMode, MTLResourceOptions) {
    match storage {
        Storage::Private => (MTLStorageMode::Private, MTLResourceOptions::StorageModePrivate),
        Storage::SharedWriteCombined => (
            MTLStorageMode::Shared,
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeWriteCombined,
        ),
        Storage::Shared => (MTLStorageMode::Shared, MTLResourceOptions::StorageModeShared),
    }
}

/// `D3D12_RESOURCE_DIMENSION` for textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Texture1D = 2,
    Texture2D = 3,
    Texture3D = 4,
}

/// The texture part of a `D3D12_RESOURCE_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// `DXGI_FORMAT`.
    pub format: u32,
    pub width: u32,
    pub height: u32,
    /// Depth for 3D textures, array size otherwise.
    pub depth_or_array_size: u32,
    /// 0 means a full mip chain, as in D3D12.
    pub mip_levels: u32,
    pub sample_count: u32,
    /// `D3D12_RESOURCE_FLAGS`.
    pub flags: u32,
}

/// `D3D12_RESOURCE_FLAGS` bits that change how Metal must create the texture.
pub mod flags {
    pub const ALLOW_RENDER_TARGET: u32 = 0x1;
    pub const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    pub const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    pub const DENY_SHADER_RESOURCE: u32 = 0x8;
    /// Doors' own: created with a list of formats it may be viewed in (`CreateCommittedResource3`).
    pub const CASTABLE: u32 = 0x8000_0000;
}

impl TextureDesc {
    /// A 2D texture with one mip and no flags, the shape of most test resources.
    pub fn tex2d(format: u32, width: u32, height: u32) -> Self {
        Self {
            dimension: Dimension::Texture2D,
            format,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            flags: 0,
        }
    }

    fn mip_count(&self) -> u32 {
        if self.mip_levels != 0 {
            return self.mip_levels;
        }
        let largest = self.width.max(self.height).max(if self.dimension == Dimension::Texture3D {
            self.depth_or_array_size
        } else {
            1
        });
        32 - largest.max(1).leading_zeros()
    }

    pub(crate) fn metal(&self, storage: Storage) -> Result<Retained<MTLTextureDescriptor>> {
        let Some(info) = format::translate(self.format) else {
            unsupported!("texture format DXGI {}", self.format);
            return Err(Error::Create("texture in this DXGI format"));
        };
        // An R32_TYPELESS UAV is usually an atomic counter read through integer views: make it
        // R32Uint underneath, so atomics work, and view other 32-bit formats from that.
        let pixel_format = if self.flags & flags::ALLOW_DEPTH_STENCIL != 0 {
            depth_format_for(self.format).unwrap_or_else(|| info.metal.to_metal())
        } else if self.format == 39 && self.flags & flags::ALLOW_UNORDERED_ACCESS != 0 {
            MTLPixelFormat::R32Uint
        } else {
            info.metal.to_metal()
        };
        let desc = MTLTextureDescriptor::new();
        let array = self.depth_or_array_size.max(1) as usize;
        let multisampled = self.sample_count > 1;
        let ty = match (self.dimension, array > 1, multisampled) {
            // 1D textures as one-texel-high 2D ones: converted shaders sample them as 2D (gallery
            // scene "texture types").
            (Dimension::Texture1D, false, _) => MTLTextureType::Type2D,
            (Dimension::Texture1D, true, _) => MTLTextureType::Type2DArray,
            (Dimension::Texture2D, false, false) => MTLTextureType::Type2D,
            (Dimension::Texture2D, true, false) => MTLTextureType::Type2DArray,
            (Dimension::Texture2D, false, true) => MTLTextureType::Type2DMultisample,
            (Dimension::Texture2D, true, true) => MTLTextureType::Type2DMultisampleArray,
            (Dimension::Texture3D, _, _) => MTLTextureType::Type3D,
        };
        let mut usage = MTLTextureUsage::empty();
        if self.flags & flags::DENY_SHADER_RESOURCE == 0 {
            usage |= MTLTextureUsage::ShaderRead;
        }
        if self.flags & (flags::ALLOW_RENDER_TARGET | flags::ALLOW_DEPTH_STENCIL) != 0 {
            usage |= MTLTextureUsage::RenderTarget;
        }
        if self.flags & flags::ALLOW_UNORDERED_ACCESS != 0 {
            usage |= MTLTextureUsage::ShaderWrite;
            // Metal allows texture atomics only on 32-bit integer formats (and RG32Uint for
            // 64-bit); asking for them on any other format fails validation and aborts.
            if matches!(pixel_format, MTLPixelFormat::R32Uint | MTLPixelFormat::R32Sint | MTLPixelFormat::RG32Uint) {
                usage |= MTLTextureUsage::ShaderAtomic;
            }
        }
        let target = self.flags & (flags::ALLOW_RENDER_TARGET | flags::ALLOW_UNORDERED_ACCESS) == flags::ALLOW_RENDER_TARGET;
        if self.flags & flags::CASTABLE != 0 || (info.typeless && !(target && compress_typeless())) {
            usage |= MTLTextureUsage::PixelFormatView; // typed views reinterpret it
        }
        if crate::pass_stats::enabled() && self.flags & flags::ALLOW_RENDER_TARGET != 0 && self.width as u64 * self.height as u64 >= 1 << 19 {
            unsupported!(
                "debug: target {}x{} format {} flags {:#x} typeless {}: {}",
                self.width,
                self.height,
                self.format,
                self.flags,
                info.typeless,
                if usage.intersects(MTLTextureUsage::PixelFormatView | MTLTextureUsage::ShaderWrite) { "uncompressed" } else { "compressed" }
            );
        }
        let (mode, _) = storage_mode(storage);
        // SAFETY: plain property setters on a fresh descriptor; values are validated above.
        unsafe {
            desc.setTextureType(ty);
            desc.setPixelFormat(pixel_format);
            desc.setWidth(self.width.max(1) as usize);
            desc.setHeight(self.height.max(1) as usize);
            if self.dimension == Dimension::Texture3D {
                desc.setDepth(array);
            } else {
                desc.setArrayLength(array);
            }
            desc.setMipmapLevelCount(self.mip_count() as usize);
            desc.setSampleCount(self.sample_count.max(1) as usize);
        }
        desc.setUsage(usage);
        desc.setStorageMode(mode);
        desc.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        Ok(desc)
    }
}

/// `DOORS_D3D12_COMPRESS_TYPELESS=1`: typeless render targets are only viewed in the format Metal
/// has them in, or its sRGB twin, so Metal may compress them. They then cost as little as half
/// the GPU time to draw and sample. A game that views one another way (as integers, say) reads
/// nonsense, which the log tells: it can't be known when the texture is made.
fn compress_typeless() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DOORS_D3D12_COMPRESS_TYPELESS").is_some_and(|v| v == "1"))
}

fn without_srgb(f: MTLPixelFormat) -> MTLPixelFormat {
    match f {
        MTLPixelFormat::RGBA8Unorm_sRGB => MTLPixelFormat::RGBA8Unorm,
        MTLPixelFormat::BGRA8Unorm_sRGB => MTLPixelFormat::BGRA8Unorm,
        other => other,
    }
}

// SAFETY: Metal resources may be used from any thread; their contents are the app's to
// synchronize, as in D3D12.
unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}
unsafe impl Send for Heap {}
unsafe impl Sync for Heap {}
// Descriptor writes go to distinct slots of shared memory (the app's to keep apart, as in
// D3D12); the sampler list is behind a mutex.
unsafe impl Send for DescriptorHeap {}
unsafe impl Sync for DescriptorHeap {}

/// Cloning shares the Metal texture.
#[derive(Clone)]
pub struct Texture {
    pub(crate) texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(crate) id: u64,
    /// The residency of the allocation behind it (shared by views of one texture).
    pub(crate) resident: Option<std::sync::Arc<crate::metal4::Resident>>,
    /// Render target views of 3D textures: the first depth slice and how many. Metal attaches
    /// a 3D texture whole and picks a slice (`depthPlane`) or several (layered rendering) in
    /// the pass, so a view can't narrow it.
    pub(crate) planes: (u32, u32),
    /// D3D12 calls its depth 24-bit normalized; Metal stores floats. Copies to and from buffers
    /// convert ([`crate::copy`]).
    pub(crate) d24: bool,
}

/// `DXGI_FORMAT_R24G8_TYPELESS` and the formats it's viewed in.
fn is_d24(format: u32) -> bool {
    matches!(format, 44..=47)
}

impl Texture {
    /// The handle a descriptor heap stores for this texture.
    pub fn resource_id(&self) -> u64 {
        self.id
    }

    pub fn metal(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.texture
    }

    /// The memory this texture takes, for aliasing barriers.
    pub fn aliased(&self) -> crate::barrier::Aliased {
        use objc2_metal::MTLResource;
        let heap = self.texture.heap().map(|h| &*h as *const _ as *const () as usize);
        crate::barrier::Aliased::of(heap, self.texture.heapOffset() as u64, self.texture.allocatedSize() as u64)
    }

    /// This 3D texture as a render target of `count` depth slices from `first`
    /// (`D3D12_TEX3D_RTV`).
    pub fn with_planes(mut self, first: u32, count: u32) -> Texture {
        self.planes = (first, count);
        self
    }

    /// A view of this texture in another format, type, mip range or slice range (D3D12 SRVs,
    /// UAVs, RTVs and DSVs). The texture needs `PixelFormatView` usage to change format.
    ///
    /// Depth textures keep their depth format in colour views (D3D12 reads depth through
    /// `R32_FLOAT` or `R16_UNORM` SRVs; Metal can't reinterpret depth, and sampling a depth
    /// texture gives depth in `.r` all the same). Stencil views stay stencil.
    pub fn view(&self, format: MTLPixelFormat, ty: MTLTextureType, levels: std::ops::Range<usize>, slices: std::ops::Range<usize>) -> Result<Texture> {
        self.view_swizzled(format, ty, levels, slices, None)
    }

    /// [`Texture::view`] with its channels swizzled (`MTLTextureSwizzle` values, as
    /// [`crate::format::view_swizzle`] gives for an SRV's format and component mapping).
    pub fn view_swizzled(
        &self,
        format: MTLPixelFormat,
        ty: MTLTextureType,
        levels: std::ops::Range<usize>,
        slices: std::ops::Range<usize>,
        swizzle: Option<[u8; 4]>,
    ) -> Result<Texture> {
        use objc2_metal::{MTLTextureSwizzle, MTLTextureSwizzleChannels};
        let own = self.texture.pixelFormat();
        let format = if is_depth(own) && !is_depth(format) && format != MTLPixelFormat::X32_Stencil8 { own } else { format };
        if compress_typeless()
            && !is_depth(own)
            && without_srgb(format) != without_srgb(own)
            && !self.texture.usage().contains(MTLTextureUsage::PixelFormatView)
        {
            unsupported!("a {format:?} view of a {own:?} texture compressed for DOORS_D3D12_COMPRESS_TYPELESS: turn that off for this game");
        }
        // 1D views of the 2D textures that hold D3D12's 1D ones.
        let ty = match ty {
            MTLTextureType::Type1D if self.texture.textureType() == MTLTextureType::Type2D => MTLTextureType::Type2D,
            MTLTextureType::Type1DArray if self.texture.textureType() == MTLTextureType::Type2DArray => MTLTextureType::Type2DArray,
            other => other,
        };
        let range = |r: std::ops::Range<usize>| objc2_foundation::NSRange { location: r.start, length: r.end - r.start };
        // SAFETY: Metal validates the ranges against the texture and returns None if they don't fit.
        let texture = match swizzle {
            None => unsafe { self.texture.newTextureViewWithPixelFormat_textureType_levels_slices(format, ty, range(levels), range(slices)) },
            Some(s) => {
                let c = |i: usize| MTLTextureSwizzle(s[i]);
                let channels = MTLTextureSwizzleChannels { red: c(0), green: c(1), blue: c(2), alpha: c(3) };
                // SAFETY: as above.
                unsafe {
                    self.texture.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(format, ty, range(levels), range(slices), channels)
                }
            }
        }
        .ok_or(Error::Create("texture view"))?;
        let id = resource_id(texture.gpuResourceID());
        Ok(Texture { texture, id, planes: (0, 1), d24: self.d24, resident: self.resident.clone() })
    }
}

/// A `D3D12_SAMPLER_DESC`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDesc {
    /// `D3D12_FILTER`.
    pub filter: u32,
    /// `D3D12_TEXTURE_ADDRESS_MODE` for U, V, W.
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC`, used by comparison filters.
    pub comparison: u32,
    pub border_color: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
    /// Coordinates in texels.
    pub unnormalized: bool,
}

impl SamplerDesc {
    /// Trilinear, wrapping: D3D12_FILTER_MIN_MAG_MIP_LINEAR with WRAP addressing.
    pub fn linear_wrap() -> Self {
        Self {
            filter: 0x15,
            address: [1, 1, 1],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
            unnormalized: false,
        }
    }
}

#[derive(Clone)]
pub struct Sampler {
    state: Retained<ProtocolObject<dyn MTLSamplerState>>,
    id: u64,
    lod_bias: f32,
    /// What shaders do in place of a min/max filter Metal lacks ([`crate::dxil_filter::word`]).
    word: Option<u32>,
}

/// Whether the GPU's samplers have min/max filters.
static NATIVE_MIN_MAX: AtomicBool = AtomicBool::new(false);
/// Whether a sampler heap has held a min/max sampler the shaders must work out themselves.
static MIN_MAX_IN_HEAPS: AtomicBool = AtomicBool::new(false);

pub(crate) fn native_min_max() -> bool {
    NATIVE_MIN_MAX.load(Ordering::Relaxed)
}

/// Whether shaders made now have to expect min/max samplers in heaps. That's from the first one
/// the game makes on; and, as root signatures and pipelines may come before it, from the start
/// for a program that made one in an earlier run (a file by its name, beside the shader cache),
/// or with `DOORS_D3D12_MIN_MAX_HEAPS=1`.
pub fn min_max_in_heaps() -> bool {
    MIN_MAX_IN_HEAPS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn expect_min_max_in_heaps() {
    MIN_MAX_IN_HEAPS.store(true, Ordering::Relaxed);
}

fn min_max_marker() -> Option<std::path::PathBuf> {
    use std::hash::{Hash, Hasher};
    let exe = |a: &String| a.to_lowercase().ends_with(".exe");
    let program = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).find(exe).or_else(|| std::env::args_os().next()?.into_string().ok())?;
    let mut h = std::hash::DefaultHasher::new();
    program.to_lowercase().hash(&mut h);
    Some(crate::shader_cache::dir()?.join(format!("min-max-{:016x}", h.finish())))
}

/// At a device's creation: whether its samplers have min/max filters.
pub(crate) fn learn_min_max(native: bool) {
    NATIVE_MIN_MAX.store(native, Ordering::Relaxed);
    let forced = std::env::var_os("DOORS_D3D12_MIN_MAX_HEAPS").is_some_and(|v| v == "1");
    if forced || min_max_marker().is_some_and(|f| f.exists()) {
        MIN_MAX_IN_HEAPS.store(true, Ordering::Relaxed);
    }
}

fn min_max_sampler_in_a_heap() {
    if MIN_MAX_IN_HEAPS.swap(true, Ordering::Relaxed) {
        return;
    }
    if crate::shader::sampler_tables_made() {
        unsupported!("a min/max sampler after root signatures with sampler tables: shaders of theirs average, until the next launch");
    }
    if let Some(f) = min_max_marker() {
        let _ = f.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(f, b"");
    }
}

impl Sampler {
    /// Its descriptor's metadata, where shaders read the LOD bias. `dxil_filter`'s words are
    /// told from biases by being denormal, so no bias may be.
    fn metadata(&self) -> u64 {
        u64::from(match self.word {
            Some(w) => w,
            None if self.lod_bias.is_normal() => self.lod_bias.to_bits(),
            None => 0,
        })
    }

    pub fn resource_id(&self) -> u64 {
        self.id
    }
}

/// A `D3D12_HEAP_TYPE` heap that resources are placed in at offsets the app chooses.
pub struct Heap {
    heap: Retained<ProtocolObject<dyn MTLHeap>>,
    storage: Storage,
    resident: std::sync::Arc<crate::metal4::Resident>,
}

impl Device {
    /// `CreateCommittedResource` for a texture.
    pub fn texture(&self, desc: &TextureDesc, storage: Storage) -> Result<Texture> {
        let metal = desc.metal(storage)?;
        let texture = self.mtl().newTextureWithDescriptor(&metal).ok_or(Error::Create("texture"))?;
        let resident = Some(self.make_resident(crate::metal4::Allocation::Texture(texture.clone())));
        let id = resource_id(texture.gpuResourceID());
        Ok(Texture { texture, id, planes: (0, 1), d24: is_d24(desc.format), resident })
    }

    /// `CreateReservedResource` for a texture: no memory until its tiles are mapped
    /// ([`crate::metal4::Queue::update_tile_mappings`]).
    pub fn reserved_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        if !self.supports_tiled_resources() || desc.dimension == Dimension::Texture3D {
            return Err(Error::Create("reserved texture of this kind"));
        }
        let metal = desc.metal(Storage::Private)?;
        metal.setPlacementSparsePageSize(objc2_metal::MTLSparsePageSize::Size64);
        // A tile's memory must read the same wherever it's mapped, in this texture or another.
        // Lossless compression keeps metadata per texture, outside the tile.
        metal.setAllowGPUOptimizedContents(false);
        let texture = self.mtl().newTextureWithDescriptor(&metal).ok_or(Error::Create("reserved texture"))?;
        let resident = Some(self.make_resident(crate::metal4::Allocation::Texture(texture.clone())));
        let id = resource_id(texture.gpuResourceID());
        Ok(Texture { texture, id, planes: (0, 1), d24: is_d24(desc.format), resident })
    }

    /// `CreateReservedResource` for a buffer.
    pub fn reserved_buffer(&self, len: usize) -> Result<Buffer> {
        if !self.supports_tiled_resources() {
            return Err(Error::Create("reserved buffer"));
        }
        let len = len.next_multiple_of(crate::tiled::TILE_BYTES as usize);
        let options = MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked;
        // SAFETY: a whole number of pages; Metal returns nil for a length it can't do.
        let buffer = unsafe { self.mtl().newBufferWithLength_options_placementSparsePageSize(len, options, objc2_metal::MTLSparsePageSize::Size64) }
            .ok_or(Error::Create("reserved buffer"))?;
        let resident = Some(self.make_resident(crate::metal4::Allocation::Buffer(buffer.clone())));
        Ok(Buffer { buffer, len, cpu_visible: false, resident })
    }

    /// A buffer over `len` bytes of the process's own memory at `address`, both whole pages
    /// (`OpenExistingHeapFromAddress`). The memory must outlive it.
    ///
    /// # Safety
    /// `address..address + len` must be mapped, readable and writable, for the buffer's life.
    pub unsafe fn buffer_over_memory(&self, address: usize, len: usize) -> Result<Buffer> {
        let page = 16384;
        let bytes = std::ptr::NonNull::new(address as *mut std::ffi::c_void).filter(|_| address.is_multiple_of(page)).ok_or(Error::Create("buffer over this memory"))?;
        let options = MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        // SAFETY: the caller's promise; nothing to free.
        let buffer = unsafe { self.mtl().newBufferWithBytesNoCopy_length_options_deallocator(bytes, len.next_multiple_of(page), options, None) }
            .ok_or(Error::Create("buffer over existing memory"))?;
        let resident = Some(self.make_resident(crate::metal4::Allocation::Buffer(buffer.clone())));
        Ok(Buffer { buffer, len, cpu_visible: true, resident })
    }

    /// A texture-buffer view of `elements` elements of `dxgi_format` starting `offset` bytes into
    /// `buffer`, for a typed buffer SRV or UAV. Metal wants the view's start aligned, so it may
    /// start up to 255 elements early; the returned offset is how many. Shaders add it (DXIL ones
    /// through [`crate::dxil_patch`], as Metal Shader Converter ignores the descriptor's element
    /// offset).
    pub fn typed_buffer_view(&self, buffer: &crate::metal4::Buffer, dxgi_format: u32, offset: u64, elements: u64, uav: bool) -> Result<(Texture, u32)> {
        let info = format::translate(dxgi_format).ok_or(Error::Create("typed buffer view in this DXGI format"))?;
        let (elem, _, _) = format::element_size(dxgi_format).ok_or(Error::Create("typed buffer view format size"))?;
        let elem = u64::from(elem);
        let pixel = info.metal.to_metal();
        let align = (self.mtl().minimumTextureBufferAlignmentForPixelFormat(pixel) as u64).max(1);
        let start = offset / align * align;
        let skip = (offset - start) / elem;
        if skip > 255 || (offset - start) % elem != 0 {
            return Err(Error::Create("typed buffer view at this offset"));
        }
        let mut usage = MTLTextureUsage::ShaderRead;
        if uav {
            usage |= MTLTextureUsage::ShaderWrite;
            if matches!(pixel, MTLPixelFormat::R32Uint | MTLPixelFormat::R32Sint) {
                usage |= MTLTextureUsage::ShaderAtomic;
            }
        }
        let width = (elements + skip).max(1) as usize;
        let options = objc2_metal::MTLResource::resourceOptions(&*buffer.buffer);
        // SAFETY: a texture-buffer descriptor for a range inside `buffer`.
        let desc = unsafe { MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(pixel, width, options, usage) };
        let texture = objc2_metal::MTLBuffer::newTextureWithDescriptor_offset_bytesPerRow(
            &*buffer.buffer,&desc, start as usize, (width as u64 * elem).next_multiple_of(align) as usize)
            .ok_or(Error::Create("typed buffer view"))?;
        let id = resource_id(texture.gpuResourceID());
        Ok((Texture { texture, id, planes: (0, 1), d24: false, resident: buffer.resident.clone() }, skip as u32))
    }

    /// `GetResourceAllocationInfo`: (size, alignment) of `desc` placed in a heap.
    pub fn texture_allocation(&self, desc: &TextureDesc, storage: Storage) -> Result<(usize, usize)> {
        let metal = desc.metal(storage)?;
        let sa = self.mtl().heapTextureSizeAndAlignWithDescriptor(&metal);
        Ok((sa.size, sa.align))
    }

    /// `GetResourceAllocationInfo` for a buffer.
    pub fn buffer_allocation(&self, len: usize, storage: Storage) -> (usize, usize) {
        let (_, options) = storage_mode(storage);
        let sa = self.mtl().heapBufferSizeAndAlignWithLength_options(len, options);
        (sa.size, sa.align)
    }

    /// `CreateHeap`: a placement heap, resident as a whole.
    pub fn heap(&self, size: usize, storage: Storage) -> Result<Heap> {
        let (mode, _) = storage_mode(storage);
        let desc = MTLHeapDescriptor::new();
        desc.setType(MTLHeapType::Placement);
        desc.setStorageMode(mode);
        desc.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        desc.setSize(size);
        // Tiled resources may map to it by the 64 KB tile.
        if storage == Storage::Private && size.is_multiple_of(crate::tiled::TILE_BYTES as usize) && self.supports_tiled_resources() {
            desc.setMaxCompatiblePlacementSparsePageSize(objc2_metal::MTLSparsePageSize::Size64);
        }
        if storage == Storage::SharedWriteCombined {
            desc.setCpuCacheMode(objc2_metal::MTLCPUCacheMode::WriteCombined);
        }
        let heap = self.mtl().newHeapWithDescriptor(&desc).ok_or(Error::Create("heap"))?;
        let resident = self.make_resident(crate::metal4::Allocation::Heap(heap.clone()));
        Ok(Heap { heap, storage, resident })
    }

    /// `CreateSampler`, usable from descriptor heaps.
    pub fn sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        let d = MTLSamplerDescriptor::new();
        // D3D12_FILTER: mip in bits 0-1, mag in bits 2-3, min in bits 4-5 (0 point, 1 linear),
        // 0x40 anisotropic, reduction in bits 7-8 (1 = comparison).
        let linear = |shift: u32| (desc.filter >> shift) & 1 == 1;
        let anisotropic = desc.filter & 0x40 != 0;
        let mm = |on: bool| if on { MTLSamplerMinMagFilter::Linear } else { MTLSamplerMinMagFilter::Nearest };
        d.setMinFilter(mm(linear(4) || anisotropic));
        d.setMagFilter(mm(linear(2) || anisotropic));
        d.setMipFilter(if linear(0) || anisotropic { MTLSamplerMipFilter::Linear } else { MTLSamplerMipFilter::Nearest });
        if anisotropic {
            d.setMaxAnisotropy(desc.max_anisotropy.clamp(1, 16) as usize);
        }
        let address = |v: u32| state::address(v).ok_or(Error::Create("sampler with this address mode"));
        d.setSAddressMode(address(desc.address[0])?);
        d.setTAddressMode(address(desc.address[1])?);
        d.setRAddressMode(address(desc.address[2])?);
        if (desc.filter >> 7) & 3 == 1 {
            d.setCompareFunction(state::compare(desc.comparison).unwrap_or_else(|| {
                invalid!("sampler comparison func {}: always passes", desc.comparison);
                MTLCompareFunction::Always
            }));
        }
        // MINIMUM and MAXIMUM filters take the smallest or largest texel the filter touches.
        let word = crate::dxil_filter::word(desc.filter, desc.mip_lod_bias);
        let word = word.filter(|_| {
            // Metal ignores the mode unless min, mag and mip are all linear. With a point mip
            // filter that's exact at whole mip levels; between two, both count.
            let native = native_min_max() && (anisotropic || (linear(4) && linear(2)));
            if native {
                d.setMipFilter(MTLSamplerMipFilter::Linear);
                d.setReductionMode(match (desc.filter >> 7) & 3 {
                    2 => MTLSamplerReductionMode::Minimum,
                    _ => MTLSamplerReductionMode::Maximum,
                });
            }
            !native
        });
        // Metal only has three border colors; D3D12's arbitrary ones snap to the closest.
        let [r, g, b, a] = desc.border_color;
        let representable = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0; 4]].contains(&desc.border_color);
        if !representable && desc.address.contains(&4) {
            unsupported!("sampler border color {:?}: Metal has only transparent black, opaque black and opaque white; snapped", desc.border_color);
        }
        d.setBorderColor(if a < 0.5 {
            MTLSamplerBorderColor::TransparentBlack
        } else if r + g + b > 1.5 {
            MTLSamplerBorderColor::OpaqueWhite
        } else {
            MTLSamplerBorderColor::OpaqueBlack
        });
        d.setLodMinClamp(desc.min_lod.max(0.0));
        d.setLodMaxClamp(desc.max_lod.max(desc.min_lod.max(0.0)));
        if desc.unnormalized {
            // Metal wants what D3D12 does: one level, one filter, no anisotropy, no wrapping.
            d.setNormalizedCoordinates(false);
            d.setMipFilter(MTLSamplerMipFilter::NotMipmapped);
            d.setMagFilter(d.minFilter());
            d.setMaxAnisotropy(1);
            d.setLodMinClamp(0.0);
            d.setLodMaxClamp(0.0);
        }
        d.setSupportArgumentBuffers(true);
        let state = self.mtl().newSamplerStateWithDescriptor(&d).ok_or(Error::Create("sampler"))?;
        let id = resource_id(state.gpuResourceID());
        Ok(Sampler { state, id, lod_bias: desc.mip_lod_bias, word })
    }
}

impl Heap {
    /// Has the whole heap filled with zeros before any queue's next submission (D3D12 zeroes
    /// new heaps), through a buffer spanning it.
    pub fn zero_later(&self, device: &Device) {
        match self.buffer(0, self.heap.size()) {
            Ok(b) => device.zero_later(&b),
            Err(_) => crate::unsupported!("zero-filling a heap of {} bytes", self.heap.size()),
        }
    }

    /// `CreatePlacedResource` for a buffer at `offset`.
    pub fn buffer(&self, offset: usize, len: usize) -> Result<Buffer> {
        let (_, options) = storage_mode(self.storage);
        // SAFETY: Metal checks the range against the heap and returns nil when it doesn't fit.
        let buffer = unsafe {
            self.heap.newBufferWithLength_options_offset(
                len,
                options | MTLResourceOptions::HazardTrackingModeUntracked,
                offset,
            )
        }
        .ok_or(Error::Create("placed buffer"))?;
        if self.storage != Storage::Private {
            crate::probe::register(&buffer);
        }
        Ok(Buffer { buffer, len, cpu_visible: self.storage != Storage::Private, resident: Some(self.resident.clone()) })
    }

    /// `CreatePlacedResource` for a texture at `offset`.
    pub fn texture(&self, offset: usize, desc: &TextureDesc) -> Result<Texture> {
        let metal = desc.metal(self.storage)?;
        // SAFETY: as above; the offset must honour `texture_allocation`'s alignment.
        let texture = unsafe { self.heap.newTextureWithDescriptor_offset(&metal, offset) }
            .ok_or(Error::Create("placed texture"))?;
        let id = resource_id(texture.gpuResourceID());
        Ok(Texture { texture, id, planes: (0, 1), d24: is_d24(desc.format), resident: Some(self.resident.clone()) })
    }

    pub fn size(&self) -> usize {
        self.heap.size()
    }

    pub(crate) fn metal(&self) -> &ProtocolObject<dyn MTLHeap> {
        &self.heap
    }
}

/// `D3D12_DESCRIPTOR_HEAP_TYPE` for shader-visible heaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorKind {
    CbvSrvUav,
    Sampler,
}

/// One descriptor, as Metal Shader Converter's shaders read it (`IRDescriptorTableEntry`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Descriptor {
    /// Buffer views: the GPU address. Samplers: the sampler's resource ID.
    pub gpu_va: u64,
    /// Texture views: the texture's resource ID.
    pub texture_view_id: u64,
    /// Buffer views: the length in bytes. Textures: min LOD clamp (f32 bits, low half).
    /// Samplers: LOD bias (f32 bits).
    pub metadata: u64,
}

impl Descriptor {
    /// A buffer view (CBV, raw or structured SRV/UAV): its address and length.
    pub fn buffer(gpu_va: u64, len: u64) -> Self {
        Self { gpu_va, texture_view_id: 0, metadata: len.min(u64::from(u32::MAX)) }
    }

    /// A texture view (SRV or UAV).
    pub fn texture(texture: &Texture, min_lod_clamp: f32) -> Self {
        Self { gpu_va: 0, texture_view_id: texture.resource_id(), metadata: u64::from(min_lod_clamp.to_bits()) }
    }

    /// A typed buffer view (`Buffer<float4>`, `RWBuffer<uint>`): the bytes at `gpu_va`, read
    /// through `view`, a texture-buffer view of them starting `element_offset` elements before
    /// `gpu_va` (Metal aligns texture-buffer starts; see [`Device::typed_buffer_view`]). Where a
    /// buffer's length goes is the offset again, for [`crate::dxil_patch`] to read; the length
    /// itself comes from the view.
    pub fn typed_buffer(gpu_va: u64, view: &Texture, element_offset: u32) -> Self {
        let skip = u64::from(element_offset & 0xff);
        let metadata = skip | (skip << 32) | (1 << 63);
        Self { gpu_va, texture_view_id: view.resource_id(), metadata }
    }

    /// A structured buffer UAV with a counter (`AppendStructuredBuffer`, `IncrementCounter`):
    /// the converter's shaders count through `counter`, a texture-buffer view of the 32-bit
    /// counter starting `element_offset` elements early.
    pub fn counted_buffer(gpu_va: u64, len: u64, counter: &Texture, element_offset: u32) -> Self {
        let metadata = (len & 0xffff_ffff) | (u64::from(element_offset & 0xff) << 32);
        Self { gpu_va, texture_view_id: counter.resource_id(), metadata }
    }

    /// Reads its buffer through a texture-buffer view ([`Descriptor::typed_buffer`]).
    pub fn is_typed_buffer(&self) -> bool {
        self.metadata >> 63 == 1
    }

    /// The texture-buffer view a buffer descriptor names: a typed buffer's, or a counter's.
    /// Texture descriptors have no GPU address, buffer ones do.
    pub fn buffer_view(&self) -> Option<u64> {
        (self.gpu_va != 0 && self.texture_view_id != 0).then_some(self.texture_view_id)
    }

    /// A sampler. The sampler must outlive every copy of the descriptor.
    pub fn sampler(sampler: &Sampler) -> Self {
        if sampler.word.is_some() {
            min_max_sampler_in_a_heap();
        }
        Self { gpu_va: sampler.resource_id(), texture_view_id: 0, metadata: sampler.metadata() }
    }
}

/// A shader-visible descriptor heap: descriptors in GPU-visible memory that shaders index
/// bindlessly. Writing a view is a 24-byte store; binding a table is one root address.
pub struct DescriptorHeap {
    kind: DescriptorKind,
    memory: Buffer,
    count: usize,
    /// Sampler heaps keep the samplers they hold alive: in D3D12 `CreateSampler` writes straight
    /// into the heap and there is no sampler object for the app to keep.
    samplers: std::sync::Mutex<Vec<Option<SamplerState>>>,
}

type SamplerState = Retained<ProtocolObject<dyn MTLSamplerState>>;

impl DescriptorHeap {
    /// Bytes per descriptor (`GetDescriptorHandleIncrementSize`).
    pub const STRIDE: usize = size_of::<Descriptor>();

    /// `CreateDescriptorHeap` with `D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE`.
    pub fn new(device: &Device, kind: DescriptorKind, count: usize) -> Result<Self> {
        let memory = device.buffer(count.max(1) * Self::STRIDE, Storage::Shared)?;
        // Slots the app hasn't written yet hold no stale handles.
        // SAFETY: just made; nothing uses it yet.
        if let Some(bytes) = unsafe { memory.map::<u8>() } {
            bytes.fill(0);
        }
        let samplers = std::sync::Mutex::new(match kind {
            DescriptorKind::Sampler => vec![None; count],
            DescriptorKind::CbvSrvUav => Vec::new(),
        });
        Ok(Self { kind, memory, count, samplers })
    }

    pub fn kind(&self) -> DescriptorKind {
        self.kind
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// `GetGPUDescriptorHandleForHeapStart` + `index`: what `SetGraphicsRootDescriptorTable` binds.
    /// Where descriptor 0 is in CPU memory: D3D12 CPU descriptor handles point here.
    pub fn cpu_address(&self) -> u64 {
        self.entries().as_ptr() as u64
    }

    pub fn gpu_address(&self, index: usize) -> u64 {
        self.memory.gpu_address() + (index * Self::STRIDE) as u64
    }

    // The descriptors live in GPU-shared memory, not in `self` (like an `UnsafeCell`).
    #[allow(clippy::mut_from_ref)]
    fn entries(&self) -> &mut [Descriptor] {
        // SAFETY: the heap's memory is shared storage owned by this heap; D3D12 makes the app
        // responsible for not rewriting descriptors the GPU is still reading.
        unsafe { self.memory.map::<Descriptor>() }.expect("descriptor heaps live in shared memory")
    }

    fn put(&self, index: usize, descriptor: Descriptor) {
        assert!(index < self.count, "descriptor {index} past the heap's {}", self.count);
        self.entries()[index] = descriptor;
    }

    /// A buffer view (CBV, raw/structured SRV or UAV): its address and size.
    pub fn set_buffer(&self, index: usize, gpu_va: u64, len: u64) {
        assert_eq!(self.kind, DescriptorKind::CbvSrvUav, "buffer view in a sampler heap");
        self.put(index, Descriptor { gpu_va, texture_view_id: 0, metadata: len });
    }

    /// Any descriptor (a typed buffer view, say), as a CPU handle write does.
    pub fn set(&self, index: usize, descriptor: Descriptor) {
        self.put(index, descriptor);
    }

    /// A texture view (SRV or UAV).
    pub fn set_texture(&self, index: usize, texture: &Texture, min_lod_clamp: f32) {
        assert_eq!(self.kind, DescriptorKind::CbvSrvUav, "texture view in a sampler heap");
        let metadata = u64::from(min_lod_clamp.to_bits());
        self.put(index, Descriptor { gpu_va: 0, texture_view_id: texture.resource_id(), metadata });
    }

    /// A sampler (`CreateSampler` into this heap). The heap keeps it alive.
    pub fn set_sampler(&self, index: usize, sampler: &Sampler) {
        if sampler.word.is_some() {
            min_max_sampler_in_a_heap();
        }
        self.set_static_sampler(index, sampler);
    }

    /// The same for a root signature's static samplers, whose shaders know them.
    pub(crate) fn set_static_sampler(&self, index: usize, sampler: &Sampler) {
        assert_eq!(self.kind, DescriptorKind::Sampler, "sampler in a view heap");
        self.put(index, Descriptor { gpu_va: sampler.resource_id(), texture_view_id: 0, metadata: sampler.metadata() });
        self.samplers.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(sampler.state.clone());
    }

    /// `CopyDescriptorsSimple`: `count` descriptors from `src[src_index..]` to `self[dst_index..]`.
    pub fn copy_from(&self, dst_index: usize, src: &DescriptorHeap, src_index: usize, count: usize) {
        assert_eq!(self.kind, src.kind, "descriptors copied between heap types");
        assert!(dst_index + count <= self.count && src_index + count <= src.count, "copy past a heap's end");
        let from = src.entries()[src_index..src_index + count].to_vec();
        self.entries()[dst_index..dst_index + count].copy_from_slice(&from);
        if self.kind == DescriptorKind::Sampler {
            let kept: Vec<_> = src.samplers.lock().unwrap_or_else(|e| e.into_inner())[src_index..src_index + count].to_vec();
            self.samplers.lock().unwrap_or_else(|e| e.into_inner())[dst_index..dst_index + count].clone_from_slice(&kept);
        }
    }

    pub fn get(&self, index: usize) -> Descriptor {
        self.entries()[index]
    }
}

impl Sampler {
    pub fn metal(&self) -> &ProtocolObject<dyn MTLSamplerState> {
        &self.state
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use objc2_metal::{MTLOrigin, MTLRegion, MTLSize};

    use super::*;

    fn device() -> Option<Device> {
        match Device::new() {
            Ok(d) => Some(d),
            Err(Error::NoDevice | Error::NoMetal4) => {
                eprintln!("skipping: no Metal 4 GPU");
                None
            }
            Err(e) => panic!("{e}"),
        }
    }

    // What Metal Shader Converter's shaders do: descriptor heaps are arrays of entries holding a
    // texture or sampler handle, indexed by the shader.
    const BINDLESS: &str = r"
        #include <metal_stdlib>
        using namespace metal;
        struct View { ulong gpu_va; texture2d<float> texture; ulong metadata; };
        struct Samp { sampler s; ulong texture_view_id; ulong metadata; };
        kernel void read_heap(constant View *views [[buffer(0)]], device float4 *out [[buffer(1)]],
                              constant Samp *samplers [[buffer(2)]], uint i [[thread_position_in_grid]]) {
            texture2d<float> t = views[1].texture; // descriptor 1, like a root table + offset
            out[i] = t.read(uint2(i % 2, i / 2));
            if (i == 0) out[4] = t.sample(samplers[0].s, float2(0.5, 0.5), level(0));
        }";

    #[test]
    fn shaders_read_textures_and_samplers_through_descriptor_heaps() {
        let Some(dev) = device() else { return };
        // A 2x2 RGBA8 texture: red, green / blue, white.
        let texture = dev.texture(&TextureDesc::tex2d(28, 2, 2), Storage::Shared).unwrap();
        let pixels: [u8; 16] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 2, height: 2, depth: 1 } };
        // SAFETY: `pixels` holds 2 rows of 8 bytes, as described.
        unsafe {
            texture.metal().replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region,
                0,
                std::ptr::NonNull::from(&pixels).cast(),
                8,
            )
        };
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 4).unwrap();
        views.set_texture(1, &texture, 0.0);
        let samplers = DescriptorHeap::new(&dev, DescriptorKind::Sampler, 1).unwrap();
        samplers.set_sampler(0, &dev.sampler(&SamplerDesc::linear_wrap()).unwrap());
        let out = dev.buffer(5 * 16, Storage::Shared).unwrap();

        let pipeline = dev.compute_pipeline(BINDLESS, "read_heap").unwrap();
        let fence = dev.fence(0).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_root_address(0, views.gpu_address(0));
        list.set_root_address(1, out.gpu_address());
        list.set_root_address(2, samplers.gpu_address(0));
        list.dispatch([4, 1, 1], [4, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");

        // SAFETY: the GPU is done with `out`.
        let got = unsafe { out.map::<[f32; 4]>() }.unwrap();
        assert_eq!(got[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(got[1], [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(got[2], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(got[3], [1.0, 1.0, 1.0, 1.0]);
        // Bilinear at the centre averages all four.
        for (c, want) in got[4].iter().zip([0.5, 0.5, 0.5, 1.0]) {
            assert!((c - want).abs() < 0.01, "sampled {:?}", got[4]);
        }
    }

    const REDUCTION: &str = r"
        #include <metal_stdlib>
        using namespace metal;
        struct View { ulong gpu_va; texture2d<float> texture; ulong metadata; };
        struct Samp { sampler s; ulong texture_view_id; ulong metadata; };
        kernel void sample_all(constant View *views [[buffer(0)]], device float *out [[buffer(1)]],
                               constant Samp *samplers [[buffer(2)]],
                               uint2 i [[thread_position_in_grid]]) {
            // The centre of mip 0, the centre of mip 1, and texel (1, 1)'s centre in mip 0.
            float3 points[3] = {float3(0.5, 0.5, 0), float3(0.5, 0.5, 1), float3(0.375, 0.375, 0)};
            float3 p = points[i.x];
            out[i.y * 3 + i.x] = views[0].texture.sample(samplers[i.y].s, p.xy, level(p.z)).x;
        }";

    /// D3D12's MINIMUM_* and MAXIMUM_* filters, on GPUs that have them (Apple10 and later); others
    /// must still make the samplers, which average.
    #[test]
    fn min_max_filters_take_the_extreme_texel() {
        let Some(dev) = device() else { return };
        let texture = dev.texture(&TextureDesc { mip_levels: 2, ..TextureDesc::tex2d(41, 4, 4) }, Storage::Shared).unwrap();
        // Mip 0 holds 1 to 16, so its centre touches 6, 7, 10 and 11.
        let mip0: [f32; 16] = std::array::from_fn(|i| (i + 1) as f32);
        let mip1: [f32; 4] = [100.0, 200.0, 300.0, 400.0];
        for (level, size, data) in [(0, 4, &mip0[..]), (1, 2, &mip1[..])] {
            let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: size, height: size, depth: 1 } };
            // SAFETY: `data` holds the level's rows.
            unsafe {
                texture.metal().replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, level, std::ptr::NonNull::from(&data[0]).cast(), size * 4)
            };
        }
        let average = [8.5, 250.0, 6.0];
        let (min, max) = if dev.supports_sampler_reduction() {
            ([6.0, 100.0, 6.0], [11.0, 400.0, 6.0])
        } else {
            eprintln!("this GPU has no min/max sampling: checking only that the samplers work");
            (average, average)
        };
        // MIN_MAG_LINEAR_MIP_POINT, then MINIMUM_ and MAXIMUM_ MIN_MAG_LINEAR_MIP_POINT,
        // MIN_MAG_MIP_LINEAR and ANISOTROPIC.
        let cases = [(0x14, average), (0x114, min), (0x194, max), (0x115, min), (0x195, max), (0x155, min), (0x1d5, max)];
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
        views.set_texture(0, &texture, 0.0);
        let samplers = DescriptorHeap::new(&dev, DescriptorKind::Sampler, cases.len()).unwrap();
        for (i, (filter, _)) in cases.iter().enumerate() {
            let desc = SamplerDesc { filter: *filter, address: [3; 3], max_anisotropy: 4, ..SamplerDesc::linear_wrap() };
            samplers.set_sampler(i, &dev.sampler(&desc).unwrap());
        }
        let out = dev.buffer(3 * cases.len() * 4, Storage::Shared).unwrap();
        let pipeline = dev.compute_pipeline(REDUCTION, "sample_all").unwrap();
        let fence = dev.fence(0).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_root_address(0, views.gpu_address(0));
        list.set_root_address(1, out.gpu_address());
        list.set_root_address(2, samplers.gpu_address(0));
        list.dispatch([3, cases.len(), 1], [1, 1, 1]);
        list.close();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
        // SAFETY: the GPU is done.
        let got = unsafe { out.map::<f32>() }.unwrap();
        for (i, (filter, want)) in cases.iter().enumerate() {
            assert_eq!(&got[i * 3..i * 3 + 3], want, "filter {filter:#x}");
        }
    }

    #[test]
    fn copy_descriptors_is_exact() {
        let Some(dev) = device() else { return };
        let a = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 8).unwrap();
        let b = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 8).unwrap();
        for i in 0..4 {
            a.set_buffer(i, 0x1000 * (i as u64 + 1), 256);
        }
        b.copy_from(4, &a, 0, 4);
        for i in 0..4 {
            assert_eq!(b.get(4 + i), a.get(i));
        }
        assert_eq!(b.gpu_address(4) - b.gpu_address(0), 4 * DescriptorHeap::STRIDE as u64);
        assert_eq!(DescriptorHeap::STRIDE, 24, "Metal Shader Converter's entry size");
    }

    #[test]
    fn placed_resources_share_their_heap() {
        let Some(dev) = device() else { return };
        let (_, align) = dev.buffer_allocation(4096, Storage::Shared);
        let heap = dev.heap(1 << 20, Storage::Shared).unwrap();
        assert!(heap.size() >= 1 << 20);
        let first = heap.buffer(0, 4096).unwrap();
        let second = heap.buffer(align.max(4096) * 4, 4096).unwrap();
        assert_eq!(second.gpu_address() - first.gpu_address(), (align.max(4096) * 4) as u64);
        // Two placed buffers at the same offset alias, as D3D12 allows.
        let alias = heap.buffer(0, 4096).unwrap();
        // SAFETY: no GPU work touches these buffers.
        unsafe {
            first.map::<u32>().unwrap()[7] = 0xd00f;
            assert_eq!(alias.map::<u32>().unwrap()[7], 0xd00f);
        }
        let desc = TextureDesc::tex2d(28, 256, 256);
        let (size, talign) = dev.texture_allocation(&desc, Storage::Private).unwrap();
        assert!(size >= 256 * 256 * 4 && talign.is_power_of_two());
        let private = dev.heap(size * 2, Storage::Private).unwrap();
        assert!(private.texture(0, &desc).is_ok() && private.texture(size.next_multiple_of(talign), &desc).is_ok());
    }

    #[test]
    fn full_mip_chains_and_bad_formats() {
        let desc = TextureDesc { mip_levels: 0, ..TextureDesc::tex2d(28, 1920, 1080) };
        assert_eq!(desc.mip_count(), 11);
        let Some(dev) = device() else { return };
        assert!(dev.texture(&TextureDesc::tex2d(0, 4, 4), Storage::Private).is_err(), "DXGI_FORMAT_UNKNOWN");
        let t = dev.texture(&TextureDesc { mip_levels: 0, ..TextureDesc::tex2d(28, 64, 64) }, Storage::Private).unwrap();
        assert_eq!(t.metal().mipmapLevelCount(), 7);
    }
}

#[cfg(test)]
mod uav_tests {
    use super::*;
    use crate::metal4::{Device, Error};

    /// UAV textures in float formats are created without atomics (asking for them aborts in
    /// Metal's validation); R32 integer ones ask for atomics. Metal doesn't echo the atomic bit
    /// back from a texture, so the descriptor is what's checked.
    #[test]
    fn uav_textures_only_ask_atomics_where_metal_has_them() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let uav = |format| TextureDesc { flags: flags::ALLOW_UNORDERED_ACCESS, ..TextureDesc::tex2d(format, 16, 16) };
        for (format, atomic) in [(2, false), (10, false), (28, false), (24, false), (42, true), (43, true), (39, true)] {
            let d = uav(format).metal(Storage::Private).unwrap();
            assert_eq!(d.usage().contains(MTLTextureUsage::ShaderAtomic), atomic, "DXGI {format}");
            dev.texture(&uav(format), Storage::Private).unwrap();
        }
    }
}

/// D3D12 null views (`CreateShaderResourceView` / `CreateUnorderedAccessView` with no resource)
/// read zeros and drop writes. Metal has no null texture, and a descriptor naming none makes the
/// GPU fault or stall, so null views name small zero-filled resources of the right type instead:
/// one per texture type and component kind, made the first time they're asked for.
#[derive(Default)]
pub struct Nulls {
    textures: std::sync::Mutex<Vec<((usize, NullKind), Texture)>>,
    buffer: std::sync::OnceLock<Option<Buffer>>,
}

/// What a null view's shader reads: its components' type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullKind {
    Float,
    Uint,
    Sint,
}

impl NullKind {
    /// The kind of a view in `dxgi_format` (`DXGI_FORMAT_UNKNOWN` reads floats).
    pub fn of(dxgi_format: u32) -> Self {
        match format::translate(dxgi_format).map(|i| crate::clear::colour_kind(i.metal.to_metal())) {
            Some(crate::clear::Kind::Uint) => NullKind::Uint,
            Some(crate::clear::Kind::Sint) => NullKind::Sint,
            _ => NullKind::Float,
        }
    }

    fn format(self) -> MTLPixelFormat {
        match self {
            NullKind::Float => MTLPixelFormat::RGBA16Float,
            NullKind::Uint => MTLPixelFormat::R32Uint,
            NullKind::Sint => MTLPixelFormat::R32Sint,
        }
    }
}

/// Bytes of zeros behind null buffer views: raw reads at any small index land in it.
const NULL_BUFFER: usize = 1 << 20;

impl Device {
    /// The zero-filled buffer null buffer views read.
    pub fn null_buffer(&self) -> Option<&Buffer> {
        self.nulls
            .buffer
            .get_or_init(|| {
                let b = self.buffer(NULL_BUFFER, Storage::Shared).ok()?;
                // SAFETY: just made; the GPU hasn't seen it.
                unsafe { b.map::<u8>() }?.fill(0);
                Some(b)
            })
            .as_ref()
    }

    /// The stand-in for a null view of type `ty` reading `kind`: one texel (or element) of
    /// zero, in every slice.
    pub fn null_texture(&self, ty: MTLTextureType, kind: NullKind) -> Option<Texture> {
        let mut cache = self.nulls.textures.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, t)) = cache.iter().find(|(k, _)| *k == (ty.0, kind)) {
            return Some(t.clone());
        }
        let format = kind.format();
        let atomic = if kind == NullKind::Float { MTLTextureUsage::empty() } else { MTLTextureUsage::ShaderAtomic };
        let texture = if ty == MTLTextureType::TypeTextureBuffer {
            let buffer = self.null_buffer()?;
            // SAFETY: a one-element texture-buffer descriptor over the zero buffer.
            let d = unsafe {
                MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                    format,
                    1,
                    objc2_metal::MTLResource::resourceOptions(&*buffer.buffer),
                    MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | atomic,
                )
            };
            objc2_metal::MTLBuffer::newTextureWithDescriptor_offset_bytesPerRow(&*buffer.buffer, &d, 0, 256)?
        } else {
            let multisample = matches!(ty, MTLTextureType::Type2DMultisample | MTLTextureType::Type2DMultisampleArray);
            let d = MTLTextureDescriptor::new();
            d.setTextureType(ty);
            d.setPixelFormat(format);
            // SAFETY: plain sizes, all valid for every type here.
            unsafe {
                d.setWidth(1);
                d.setHeight(1);
                d.setDepth(1);
                d.setArrayLength(1);
                d.setSampleCount(if multisample { 4 } else { 1 });
            }
            d.setStorageMode(if multisample { MTLStorageMode::Private } else { MTLStorageMode::Shared });
            d.setUsage(if multisample { MTLTextureUsage::ShaderRead } else { MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite | atomic });
            let t = self.mtl().newTextureWithDescriptor(&d)?;
            if !multisample {
                let slices = if matches!(ty, MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray) { 6 } else { 1 };
                let zeros = [0u8; 16];
                for slice in 0..slices {
                    let region = objc2_metal::MTLRegion {
                        origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
                        size: objc2_metal::MTLSize { width: 1, height: 1, depth: 1 },
                    };
                    // SAFETY: one texel of at most 16 bytes from `zeros`.
                    unsafe {
                        t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                            region,
                            0,
                            slice,
                            std::ptr::NonNull::from(&zeros).cast(),
                            16,
                            16,
                        )
                    };
                }
            }
            t
        };
        let resident = Some(self.make_resident(crate::metal4::Allocation::Texture(texture.clone())));
        let id = resource_id(texture.gpuResourceID());
        let t = Texture { texture, id, planes: (0, 1), d24: false, resident };
        cache.push(((ty.0, kind), t.clone()));
        Some(t)
    }
}

#[cfg(test)]
mod null_tests {
    use super::*;

    #[test]
    fn null_views_exist_for_every_type_and_read_zero() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        use MTLTextureType as T;
        for ty in [T::Type1D, T::Type1DArray, T::Type2D, T::Type2DArray, T::Type2DMultisample, T::Type2DMultisampleArray, T::Type3D, T::TypeCube, T::TypeCubeArray, T::TypeTextureBuffer] {
            for kind in [NullKind::Float, NullKind::Uint, NullKind::Sint] {
                let t = dev.null_texture(ty, kind).unwrap_or_else(|| panic!("{ty:?} {kind:?}"));
                assert_eq!(t.metal().textureType(), ty);
                let again = dev.null_texture(ty, kind).unwrap();
                assert_eq!(t.resource_id(), again.resource_id(), "made once");
            }
        }
        let t = dev.null_texture(T::Type2D, NullKind::Uint).unwrap();
        let mut px = [0xffu8; 4];
        let region = objc2_metal::MTLRegion { origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 }, size: objc2_metal::MTLSize { width: 1, height: 1, depth: 1 } };
        // SAFETY: one 4-byte texel.
        unsafe { t.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::from(&mut px).cast(), 4, region, 0) };
        assert_eq!(px, [0; 4]);
        assert_eq!(NullKind::of(42), NullKind::Uint);
        assert_eq!(NullKind::of(0), NullKind::Float);
        assert!(dev.null_buffer().is_some());
    }

    /// Typeless depth buffers are made in Metal depth formats, and colour views of them (how
    /// D3D12 shaders read depth) keep the depth format.
    #[test]
    fn typeless_depth_buffers_are_depth_textures() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        for (dxgi, want) in [(53, MTLPixelFormat::Depth16Unorm), (39, MTLPixelFormat::Depth32Float), (44, MTLPixelFormat::Depth32Float_Stencil8)] {
            let t = dev
                .texture(&TextureDesc { flags: flags::ALLOW_DEPTH_STENCIL, mip_levels: 1, ..TextureDesc::tex2d(dxgi, 64, 64) }, Storage::Private)
                .unwrap();
            assert_eq!(t.metal().pixelFormat(), want, "DXGI {dxgi}");
            let srv = t.view(MTLPixelFormat::R32Float, MTLTextureType::Type2D, 0..1, 0..1).unwrap();
            assert_eq!(srv.metal().pixelFormat(), want, "a colour view of DXGI {dxgi} stays depth");
        }
        // Without the depth flag, R16_TYPELESS stays a colour texture.
        let c = dev.texture(&TextureDesc { mip_levels: 1, ..TextureDesc::tex2d(53, 8, 8) }, Storage::Private).unwrap();
        assert_eq!(c.metal().pixelFormat(), MTLPixelFormat::R16Float);
    }

    /// New allocations are zero-filled before a queue's next submission, as D3D12's are.
    #[test]
    fn new_allocations_are_zeroed_before_use() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let buffer = dev.buffer(1 << 16, Storage::Shared).unwrap();
        let heap = dev.heap(1 << 20, Storage::Shared).unwrap();
        let placed = heap.buffer(4096, 4096).unwrap();
        // SAFETY: the GPU isn't using them yet.
        unsafe {
            buffer.map::<u8>().unwrap().fill(0xff);
            placed.map::<u8>().unwrap().fill(0xff);
        }
        dev.zero_later(&buffer);
        heap.zero_later(&dev);
        // CPU-visible memory is zeroed at once: what the app writes next must survive.
        // SAFETY: as above.
        unsafe {
            assert!(buffer.map::<u8>().unwrap().iter().all(|&b| b == 0), "zeroed at once");
            buffer.map::<u8>().unwrap()[0] = 7;
        }
        // A GPU-only buffer gets its fill before the next submission.
        let private = dev.buffer(1 << 16, Storage::Private).unwrap();
        dev.zero_later(&private);
        let mut list = dev.command_list().unwrap();
        list.close();
        let fence = dev.fence(0).unwrap();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, std::time::Duration::from_secs(5)));
        // SAFETY: the GPU is done.
        unsafe {
            assert_eq!(buffer.map::<u8>().unwrap()[0], 7, "a CPU write after creation survives the next submission");
            assert!(placed.map::<u8>().unwrap().iter().all(|&b| b == 0), "heap zeroed");
        }
    }

    /// A copy into new memory survives the memory's zero fill whichever thread submits: another
    /// thread's submission may be the one that issues the fill.
    #[test]
    fn zero_fills_never_overtake_copies_on_other_threads() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            // Submits empty lists, and adds big allocations for its submissions to fill.
            let busy = s.spawn(|| {
                let queue = dev.new_queue().unwrap();
                let fence = dev.fence(0).unwrap();
                let mut n = 0;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let big = dev.heap(8 << 20, Storage::Private).unwrap();
                    big.zero_later(&dev);
                    let mut list = dev.command_list().unwrap();
                    list.close();
                    queue.execute(&[&list]);
                    n += 1;
                    queue.signal(&fence, n);
                    assert!(fence.wait(n, std::time::Duration::from_secs(5)));
                }
            });
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let queue = dev.new_queue().unwrap();
                let fence = dev.fence(0).unwrap();
                let upload = dev.buffer(1 << 16, Storage::SharedWriteCombined).unwrap();
                let readback = dev.buffer(1 << 16, Storage::Shared).unwrap();
                // SAFETY: the GPU isn't using it yet.
                unsafe { upload.map::<u8>().unwrap().fill(0xa5) };
                for i in 1..=400u64 {
                    let heap = dev.heap(1 << 20, Storage::Private).unwrap();
                    heap.zero_later(&dev);
                    let placed = heap.buffer(0, 1 << 16).unwrap();
                    let mut list = dev.command_list().unwrap();
                    list.copy_buffer_region(&placed, 0, &upload, 0, 1 << 16);
                    list.close();
                    queue.execute(&[&list]);
                    queue.signal(&fence, 2 * i - 1);
                    assert!(fence.wait(2 * i - 1, std::time::Duration::from_secs(5)));
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    let mut list = dev.command_list().unwrap();
                    list.copy_buffer_region(&readback, 0, &placed, 0, 1 << 16);
                    list.close();
                    queue.execute(&[&list]);
                    queue.signal(&fence, 2 * i);
                    assert!(fence.wait(2 * i, std::time::Duration::from_secs(5)));
                    // SAFETY: the GPU is done.
                    let bad = unsafe { readback.map::<u8>().unwrap().iter().filter(|&&b| b != 0xa5).count() };
                    assert_eq!(bad, 0, "copy {i} lost bytes");
                }
            }));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            busy.join().unwrap();
            result.unwrap();
        });
    }

    /// Metal lets a texture be viewed with and without sRGB conversion though it wasn't told it
    /// would be (the validation layer aborts if not), and compresses it.
    #[test]
    fn srgb_views_need_no_flag() {
        use objc2_metal::MTLAllocation as _;
        let Ok(dev) = Device::new() else { return };
        for (typed, twin, typeless) in [(28, MTLPixelFormat::RGBA8Unorm_sRGB, 27), (91, MTLPixelFormat::BGRA8Unorm, 90)] {
            let desc = |format, more| TextureDesc { flags: flags::ALLOW_RENDER_TARGET | more, ..TextureDesc::tex2d(format, 1024, 1024) };
            let texture = dev.texture(&desc(typed, 0), Storage::Private).unwrap();
            assert!(texture.view(twin, MTLTextureType::Type2D, 0..1, 0..1).is_ok());
            let other = dev.texture(&desc(typeless, flags::CASTABLE), Storage::Private).unwrap();
            assert!(texture.metal().allocatedSize() > other.metal().allocatedSize(), "compression's own data");
        }
    }

    /// Freed resources leave the residency set (which would otherwise keep them alive), once
    /// nothing uses them: a view keeps its texture's place, a placed buffer its heap's.
    #[test]
    fn freed_resources_leave_the_residency_set() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let base = dev.resident_count();
        let buffer = dev.buffer(1 << 16, Storage::Private).unwrap();
        let texture = dev.texture(&TextureDesc { mip_levels: 1, ..TextureDesc::tex2d(28, 64, 64) }, Storage::Private).unwrap();
        let heap = dev.heap(1 << 20, Storage::Private).unwrap();
        let placed = heap.buffer(0, 4096).unwrap();
        assert_eq!(dev.resident_count(), base + 3);
        let view = texture.view(texture.metal().pixelFormat(), MTLTextureType::Type2D, 0..1, 0..1).unwrap();
        drop((buffer, texture));
        assert_eq!(dev.resident_count(), base + 2, "the view keeps the texture resident");
        drop(view);
        drop(heap);
        assert_eq!(dev.resident_count(), base + 1, "the placed buffer keeps its heap resident");
        drop(placed);
        assert_eq!(dev.resident_count(), base);
    }
}

/// The Metal depth format a D3D12 depth-stencil texture in `dxgi` needs. Games create depth
/// buffers typeless (`R16_TYPELESS`, `R32_TYPELESS`, `R24G8_TYPELESS`, `R32G8X24_TYPELESS`) to
/// view them as depth and as colour; Metal needs a depth format to attach one.
pub(crate) fn depth_format_for(dxgi: u32) -> Option<MTLPixelFormat> {
    Some(match dxgi {
        53..=57 => MTLPixelFormat::Depth16Unorm,
        39..=41 => MTLPixelFormat::Depth32Float,
        44..=47 | 19..=22 => MTLPixelFormat::Depth32Float_Stencil8,
        _ => return None,
    })
}

pub(crate) fn is_depth(f: MTLPixelFormat) -> bool {
    matches!(f, MTLPixelFormat::Depth16Unorm | MTLPixelFormat::Depth32Float | MTLPixelFormat::Depth32Float_Stencil8)
}
