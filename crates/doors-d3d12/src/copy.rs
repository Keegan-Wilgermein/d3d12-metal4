//! Copies: `CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`.
//!
//! Metal 4 records copies on the compute encoder (there's no separate blit encoder), so copies
//! and dispatches share one encoder and the barriers between them are encoder barriers over
//! the dispatch and blit stages ([`crate::barrier`]).
//!
//! Buffer-side texture data uses D3D12's placed footprints: a row pitch (256-aligned in D3D12)
//! and rows that count 4x4 blocks for block-compressed formats. Depth-stencil textures copy one
//! plane at a time, as in D3D12.

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLBlitOption, MTLOrigin, MTLPixelFormat, MTLSize, MTLStages, MTLTexture,
};

use crate::metal4::{Buffer, CommandList};
use crate::resource::Texture;

/// D24S8's depth, in buffers as D3D12 lays it out (24-bit normalized in the low bits) and in
/// Metal's textures as floats. `p`: source row, destination row, source slice, destination
/// slice, in words. Written with `fma` (x * (2^24 - 1) = x * 2^24 - x, and its inverse) so that
/// every 24-bit value survives the round trip.
pub(crate) const SHADERS: &str = r"
kernel void doors_depth_to_d24(constant uint4 &p [[buffer(0)]], device const uint *src [[buffer(1)]], device uint *dst [[buffer(2)]], uint3 i [[thread_position_in_grid]])
{
    float d = clamp(as_type<float>(src[i.x + i.y * p.x + i.z * p.z]), 0.0f, 1.0f);
    dst[i.x + i.y * p.y + i.z * p.w] = min(uint(rint(fma(d, 0x1p24f, -d))), 0xffffffu);
}
kernel void doors_d24_to_depth(constant uint4 &p [[buffer(0)]], device const uint *src [[buffer(1)]], device uint *dst [[buffer(2)]], uint3 i [[thread_position_in_grid]])
{
    float v = float(src[i.x + i.y * p.x + i.z * p.z] & 0xffffffu);
    dst[i.x + i.y * p.y + i.z * p.w] = as_type<uint>(fma(v, 0x1p-24f, v * 0x1p-48f));
}
";

/// A `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` (the format is the texture's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    pub offset: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// A `D3D12_BOX`: `left..right`, `top..bottom`, `front..back`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// One texture subresource (`D3D12_TEXTURE_COPY_LOCATION` of type SUBRESOURCE_INDEX).
#[derive(Clone, Copy)]
pub struct Subresource<'a> {
    pub texture: &'a Texture,
    pub level: u32,
    pub slice: u32,
    /// 0 for colour and depth, 1 for stencil.
    pub plane: u32,
}

impl<'a> Subresource<'a> {
    /// From a `D3D12CalcSubresource` index: `mip + slice * mips + plane * mips * array_size`.
    pub fn from_index(texture: &'a Texture, index: u32) -> Self {
        let tex = texture.metal();
        let mips = tex.mipmapLevelCount().max(1) as u32;
        let array = tex.arrayLength().max(1) as u32;
        Self { texture, level: index % mips, slice: (index / mips) % array, plane: index / (mips * array) }
    }

    pub(crate) fn extent(&self) -> [u32; 3] {
        let tex = self.texture.metal();
        let at = |v: usize| (v >> self.level).max(1) as u32;
        let depth = if tex.textureType() == objc2_metal::MTLTextureType::Type3D { at(tex.depth()) } else { 1 };
        [at(tex.width()), at(tex.height()), depth]
    }
}

pub(crate) fn block_compressed(format: MTLPixelFormat) -> bool {
    // BC1_RGBA (130) through BC7_RGBAUnorm_sRGB (153).
    (130..=153).contains(&format.0)
}

fn has_stencil(format: MTLPixelFormat) -> bool {
    matches!(format, MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::X32_Stencil8)
}

/// Bytes per texel, or per 4x4 block, of one plane of a texture in a buffer.
fn texel_bytes(format: MTLPixelFormat, plane: u32) -> Option<u32> {
    use MTLPixelFormat as P;
    Some(match format {
        P::A8Unorm | P::R8Unorm | P::R8Snorm | P::R8Uint | P::R8Sint | P::X32_Stencil8 => 1,
        P::Depth32Float_Stencil8 => if plane == 0 { 4 } else { 1 },
        P::R16Unorm | P::R16Snorm | P::R16Uint | P::R16Sint | P::R16Float | P::RG8Unorm | P::RG8Snorm | P::RG8Uint | P::RG8Sint
        | P::B5G6R5Unorm | P::BGR5A1Unorm | P::ABGR4Unorm | P::Depth16Unorm => 2,
        P::R32Uint | P::R32Sint | P::R32Float | P::RG16Unorm | P::RG16Snorm | P::RG16Uint | P::RG16Sint | P::RG16Float
        | P::RGBA8Unorm | P::RGBA8Unorm_sRGB | P::RGBA8Snorm | P::RGBA8Uint | P::RGBA8Sint | P::BGRA8Unorm | P::BGRA8Unorm_sRGB
        | P::RGB10A2Unorm | P::RGB10A2Uint | P::RG11B10Float | P::RGB9E5Float | P::Depth32Float => 4,
        P::RG32Uint | P::RG32Sint | P::RG32Float | P::RGBA16Unorm | P::RGBA16Snorm | P::RGBA16Uint | P::RGBA16Sint | P::RGBA16Float
        | P::BC1_RGBA | P::BC1_RGBA_sRGB | P::BC4_RUnorm | P::BC4_RSnorm => 8,
        P::RGBA32Uint | P::RGBA32Sint | P::RGBA32Float => 16,
        f if block_compressed(f) => 16,
        _ => return None,
    })
}

/// Metal copies between textures of one format; D3D12 also between block-compressed and
/// uncompressed ones of the same block size, and between depth and colour.
fn copies_directly(dst: MTLPixelFormat, src: MTLPixelFormat) -> bool {
    use crate::resource::is_depth;
    block_compressed(dst) == block_compressed(src) && is_depth(dst) == is_depth(src)
}

/// Which plane of a depth-stencil texture a buffer copy moves.
fn plane_option(sub: &Subresource) -> MTLBlitOption {
    match (has_stencil(sub.texture.metal().pixelFormat()), sub.plane) {
        (true, 0) => MTLBlitOption::DepthFromDepthStencil,
        (true, _) => MTLBlitOption::StencilFromDepthStencil,
        _ => MTLBlitOption::None,
    }
}

/// The copied box: `region` or the whole of `full`, clipped to `limit` (Metal wants real texel
/// counts where D3D12 footprints round block-compressed mips up to whole blocks).
fn clip(region: Option<Region>, full: [u32; 3], origin: [u32; 3], limit: [u32; 3]) -> ([u32; 3], MTLSize) {
    let r = region.unwrap_or(Region { left: 0, top: 0, front: 0, right: full[0], bottom: full[1], back: full[2] });
    let start = [r.left, r.top, r.front];
    let size = |i: usize, end: u32| end.saturating_sub(start[i]).min(limit[i].saturating_sub(origin[i])) as usize;
    (start, MTLSize { width: size(0, r.right), height: size(1, r.bottom), depth: size(2, r.back) })
}

fn start_of(region: Option<Region>) -> [u32; 3] {
    region.map_or([0; 3], |r| [r.left, r.top, r.front])
}

fn origin([x, y, z]: [u32; 3]) -> MTLOrigin {
    MTLOrigin { x: x as usize, y: y as usize, z: z as usize }
}

/// Bytes from the start of a footprint to row `top`, slice `front` of it.
fn footprint_offset(f: &Footprint, format: MTLPixelFormat, plane: u32, left: u32, top: u32, front: u32) -> Option<u64> {
    let (column, row, rows) = if block_compressed(format) { (left / 4, top / 4, f.height.div_ceil(4)) } else { (left, top, f.height) };
    let across = match texel_bytes(format, plane) {
        Some(bytes) => u64::from(column) * u64::from(bytes),
        None if column == 0 => 0,
        None => {
            crate::unsupported!("texture copy in {format:?} from a footprint box with left = {left}: skipped");
            return None;
        }
    };
    Some(f.offset + across + u64::from(row) * u64::from(f.row_pitch) + u64::from(front) * u64::from(f.row_pitch) * u64::from(rows))
}

fn image_bytes(f: &Footprint, format: MTLPixelFormat) -> usize {
    let rows = if block_compressed(format) { f.height.div_ceil(4) } else { f.height };
    f.row_pitch as usize * rows as usize
}

impl CommandList {
    #[track_caller]
    fn copy_encoder(&mut self) -> &ProtocolObject<dyn MTL4ComputeCommandEncoder> {
        // Opened first: a breadcrumb noted before would go to the encoder this one ends.
        self.compute();
        self.crumb(|| "copy".to_owned());
        self.compute.as_deref().expect("just opened")
    }

    /// `CopyBufferRegion`.
    pub fn copy_buffer_region(&mut self, dst: &Buffer, dst_offset: u64, src: &Buffer, src_offset: u64, size: u64) {
        crate::trace!("CopyBufferRegion({size} bytes)");
        if src_offset + size > src.len() as u64 || dst_offset + size > dst.len() as u64 {
            crate::invalid!("CopyBufferRegion past the end of a buffer: skipped");
            return;
        }
        let enc = self.copy_encoder();
        // SAFETY: both ranges were checked against the buffers above.
        unsafe {
            enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &src.buffer,
                src_offset as usize,
                &dst.buffer,
                dst_offset as usize,
                size as usize,
            )
        };
    }

    /// `CopyResource` for buffers.
    pub fn copy_buffer(&mut self, dst: &Buffer, src: &Buffer) {
        let size = src.len().min(dst.len()) as u64;
        if src.len() != dst.len() {
            crate::invalid!("CopyResource between buffers of different sizes: copied the smaller");
        }
        self.copy_buffer_region(dst, 0, src, 0, size);
    }

    /// `CopyTextureRegion` from a placed footprint in a buffer into a texture, at `at`.
    pub fn copy_buffer_to_texture(&mut self, dst: &Subresource, at: [u32; 3], src: &Buffer, footprint: &Footprint, region: Option<Region>) {
        let format = dst.texture.metal().pixelFormat();
        let full = [footprint.width, footprint.height, footprint.depth.max(1)];
        let (start, size) = clip(region, full, at, dst.extent());
        let Some(offset) = footprint_offset(footprint, format, dst.plane, start[0], start[1], start[2]) else { return };
        crate::trace!("CopyTextureRegion(buffer -> texture level {} slice {}, {size:?})", dst.level, dst.slice);
        let (pitch, image) = (footprint.row_pitch as usize, image_bytes(footprint, format));
        let options = plane_option(dst);
        if dst.texture.d24 && dst.plane == 0 && size.width * size.height * size.depth > 0 {
            // Depth textures take floats: converted into scratch memory, then copied from there.
            let row = (size.width * 4).next_multiple_of(256);
            let slice = row * size.height;
            let (scratch, at_scratch, address) = crate::metal4::ring(&mut self.ring).alloc_buffer(slice * size.depth, 256);
            self.convert_d24("doors_d24_to_depth", (src.gpu_address() + offset, pitch, image), (address, row, slice), size);
            let enc = self.copy_encoder();
            // SAFETY: the box is clipped to the destination mip; the scratch space fits it.
            unsafe {
                enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                    &scratch,
                    at_scratch,
                    row,
                    slice,
                    size,
                    dst.texture.metal(),
                    dst.slice as usize,
                    dst.level as usize,
                    origin(at),
                    options,
                )
            };
            return;
        }
        let enc = self.copy_encoder();
        // SAFETY: the box is clipped to the destination mip; the source offsets come from the
        // app's footprint, which D3D12 requires to lie inside the buffer.
        unsafe {
            enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                &src.buffer,
                offset as usize,
                pitch,
                image,
                size,
                dst.texture.metal(),
                dst.slice as usize,
                dst.level as usize,
                origin(at),
                options,
            )
        };
    }

    /// `CopyTextureRegion` from a texture into a placed footprint in a buffer. The box lands at
    /// the footprint's start.
    pub fn copy_texture_to_buffer(&mut self, dst: &Buffer, footprint: &Footprint, src: &Subresource, region: Option<Region>) {
        let format = src.texture.metal().pixelFormat();
        let extent = src.extent();
        // The destination is a buffer: only the source's extent limits the box.
        let (start, size) = clip(region, extent, [0; 3], [u32::MAX; 3]);
        let size = MTLSize {
            width: size.width.min(extent[0].saturating_sub(start[0]) as usize),
            height: size.height.min(extent[1].saturating_sub(start[1]) as usize),
            depth: size.depth.min(extent[2].saturating_sub(start[2]) as usize),
        };
        crate::trace!("CopyTextureRegion(texture level {} slice {} -> buffer, {size:?})", src.level, src.slice);
        let (pitch, image) = (footprint.row_pitch as usize, image_bytes(footprint, format));
        let options = plane_option(src);
        let enc = self.copy_encoder();
        // SAFETY: the box is clipped to the source mip; the footprint lies in the buffer, as
        // D3D12 requires.
        unsafe {
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                src.texture.metal(),
                src.slice as usize,
                src.level as usize,
                origin(start),
                size,
                &dst.buffer,
                footprint.offset as usize,
                pitch,
                image,
                options,
            )
        };
        if src.texture.d24 && src.plane == 0 && size.width * size.height * size.depth > 0 {
            let at = dst.gpu_address() + footprint.offset;
            self.convert_d24("doors_depth_to_d24", (at, pitch, image), (at, pitch, image), size);
        }
    }

    /// Runs a D24 conversion over `size` texels, from and to (address, row bytes, slice bytes).
    fn convert_d24(&mut self, kernel: &'static str, from: (u64, usize, usize), to: (u64, usize, usize), size: MTLSize) {
        let words = [from.1, to.1, from.2, to.2].map(|b| (b / 4) as u32);
        let mut bytes = [0u8; 16];
        for (b, w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *b = w.to_le_bytes();
        }
        let params = crate::metal4::ring(&mut self.ring).push(&bytes, 16);
        // A copy may have written what it reads; the app's barriers name the copy stage only.
        self.after_uav_clear();
        self.run_uav_kernel(kernel, None, &[(0, params), (1, from.0), (2, to.0)], size);
    }

    /// Copies between textures Metal won't copy directly ([`copies_directly`]), through a buffer.
    /// `size` counts source texels.
    fn copy_through_buffer(&mut self, dst: &Subresource, at: [u32; 3], src: &Subresource, start: [u32; 3], size: MTLSize) {
        let (from, to) = (src.texture.metal().pixelFormat(), dst.texture.metal().pixelFormat());
        let (Some(bytes), Some(dst_bytes)) = (texel_bytes(from, src.plane), texel_bytes(to, dst.plane)) else { return };
        if bytes != dst_bytes {
            crate::invalid!("texture copy from {from:?} to {to:?}, of different sizes: skipped");
            return;
        }
        if size.width * size.height * size.depth == 0 {
            return;
        }
        let blocks = |n: usize, format| if block_compressed(format) { n.div_ceil(4) } else { n };
        let (columns, rows) = (blocks(size.width, from), blocks(size.height, from));
        let (row, slice) = ((columns * bytes as usize).next_multiple_of(256), (columns * bytes as usize).next_multiple_of(256) * rows);
        // The same blocks, in the destination's texels, within its mip.
        let extent = dst.extent();
        let texels = |n: usize, i: usize| {
            let n = if block_compressed(to) { n * 4 } else { n };
            n.min(extent[i].saturating_sub(at[i]) as usize)
        };
        let dst_size = MTLSize { width: texels(columns, 0), height: texels(rows, 1), depth: size.depth };
        let (scratch, offset, _) = crate::metal4::ring(&mut self.ring).alloc_buffer(slice * size.depth, 256);
        let (read, write) = (plane_option(src), plane_option(dst));
        let enc = self.copy_encoder();
        // SAFETY: both boxes are clipped to their mips, and the scratch space fits them.
        unsafe {
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                src.texture.metal(),
                src.slice as usize,
                src.level as usize,
                origin(start),
                size,
                &scratch,
                offset,
                row,
                slice,
                read,
            );
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Blit, MTLStages::Blit, MTL4VisibilityOptions::Device);
            enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                &scratch,
                offset,
                row,
                slice,
                dst_size,
                dst.texture.metal(),
                dst.slice as usize,
                dst.level as usize,
                origin(at),
                write,
            );
        }
    }

    /// `CopyTextureRegion` between textures: `region` of `src` (or all of it) to `at` in `dst`.
    pub fn copy_texture_region(&mut self, dst: &Subresource, at: [u32; 3], src: &Subresource, region: Option<Region>) {
        let extent = src.extent();
        if !copies_directly(dst.texture.metal().pixelFormat(), src.texture.metal().pixelFormat()) {
            crate::trace!("CopyTextureRegion(texture -> texture, through a buffer)");
            let (start, size) = clip(region, extent, start_of(region), extent);
            return self.copy_through_buffer(dst, at, src, start, size);
        }
        let (start, size) = clip(region, extent, at, dst.extent());
        crate::trace!("CopyTextureRegion(texture -> texture, {size:?})");
        let enc = self.copy_encoder();
        // SAFETY: the box is clipped to the destination; D3D12 requires it inside the source.
        unsafe {
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                src.texture.metal(),
                src.slice as usize,
                src.level as usize,
                origin(start),
                size,
                dst.texture.metal(),
                dst.slice as usize,
                dst.level as usize,
                origin(at),
            )
        };
    }

    /// `CopyResource` for textures: every subresource.
    pub fn copy_texture(&mut self, dst: &Texture, src: &Texture) {
        crate::trace!("CopyResource(texture)");
        if !copies_directly(dst.metal().pixelFormat(), src.metal().pixelFormat()) {
            let (mips, slices) = (src.metal().mipmapLevelCount() as u32, src.metal().arrayLength() as u32);
            for i in 0..mips * slices {
                self.copy_texture_region(&Subresource::from_index(dst, i), [0; 3], &Subresource::from_index(src, i), None);
            }
            return;
        }
        let enc = self.copy_encoder();
        // SAFETY: D3D12 requires matching size, format and subresource layout.
        unsafe { enc.copyFromTexture_toTexture(src.metal(), dst.metal()) };
    }
}

impl Texture {
    /// `WriteToSubresource`: `region` (all of it when `None`) from rows of texels at `data`. The
    /// texture must be CPU-visible.
    ///
    /// # Safety
    /// `data` must hold the region at those pitches, and the GPU must not be using it.
    pub unsafe fn write_from_cpu(&self, sub: u32, region: Option<Region>, data: *const u8, row_pitch: usize, slice_pitch: usize) -> bool {
        let Some((s, at)) = self.cpu_region(sub, region) else { return false };
        let Some(data) = std::ptr::NonNull::new(data.cast_mut()) else { return false };
        let image = if self.metal().textureType() == objc2_metal::MTLTextureType::Type3D { slice_pitch } else { 0 };
        // SAFETY: the caller's promise.
        unsafe { self.metal().replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(at, s.level as usize, s.slice as usize, data.cast(), row_pitch, image) };
        true
    }

    /// `ReadFromSubresource`.
    ///
    /// # Safety
    /// As for [`Texture::write_from_cpu`], writable.
    pub unsafe fn read_to_cpu(&self, sub: u32, region: Option<Region>, data: *mut u8, row_pitch: usize, slice_pitch: usize) -> bool {
        let Some((s, at)) = self.cpu_region(sub, region) else { return false };
        let Some(data) = std::ptr::NonNull::new(data) else { return false };
        let image = if self.metal().textureType() == objc2_metal::MTLTextureType::Type3D { slice_pitch } else { 0 };
        // SAFETY: the caller's promise.
        unsafe { self.metal().getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(data.cast(), row_pitch, image, at, s.level as usize, s.slice as usize) };
        true
    }

    /// Whether the CPU can reach the texels at all.
    pub fn cpu_visible(&self) -> bool {
        objc2_metal::MTLResource::storageMode(self.metal()) == objc2_metal::MTLStorageMode::Shared
    }

    fn cpu_region(&self, sub: u32, region: Option<Region>) -> Option<(Subresource<'_>, objc2_metal::MTLRegion)> {
        let s = Subresource::from_index(self, sub);
        if !self.cpu_visible() || s.plane != 0 || self.d24 || self.metal().sampleCount() > 1 {
            return None;
        }
        let extent = s.extent();
        let (start, size) = clip(region, extent, [0; 3], [u32::MAX; 3]);
        let left = |i: usize, n: usize| n.min(extent[i].saturating_sub(start[i]) as usize);
        let size = MTLSize { width: left(0, size.width), height: left(1, size.height), depth: left(2, size.depth) };
        let origin = MTLOrigin { x: start[0] as usize, y: start[1] as usize, z: start[2] as usize };
        Some((s, objc2_metal::MTLRegion { origin, size }))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::metal4::{Device, Error};
    use crate::resource::TextureDesc;
    use crate::state::Storage;

    fn device() -> Option<Device> {
        match Device::new() {
            Ok(d) => Some(d),
            Err(Error::NoDevice | Error::NoMetal4) => None,
            Err(e) => panic!("{e}"),
        }
    }

    fn run(dev: &Device, list: &mut CommandList) {
        let fence = dev.fence(0).unwrap();
        list.close();
        dev.execute(&[list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
    }

    /// Upload heap -> GPU-only texture -> readback heap, the way games stream textures, with a
    /// 256-byte row pitch wider than the rows themselves and a buffer-to-buffer copy first.
    #[test]
    fn uploads_and_reads_back_through_footprints() {
        let Some(dev) = device() else { return };
        let (w, h, pitch) = (8u32, 4u32, 256u32);
        let mut texels = vec![0u8; (pitch * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = (y * pitch + x * 4) as usize;
                texels[i..i + 4].copy_from_slice(&[x as u8, y as u8, 7, 255]);
            }
        }
        let staging = dev.buffer(texels.len() + 512, Storage::SharedWriteCombined).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { staging.map::<u8>() }.unwrap()[512..].copy_from_slice(&texels);
        let upload = dev.buffer(texels.len(), Storage::SharedWriteCombined).unwrap();
        let tex = dev.texture(&TextureDesc::tex2d(28, w, h), Storage::Private).unwrap();
        let readback = dev.buffer(texels.len(), Storage::Shared).unwrap();
        let footprint = Footprint { offset: 0, width: w, height: h, depth: 1, row_pitch: pitch };

        let mut list = dev.command_list().unwrap();
        list.copy_buffer_region(&upload, 0, &staging, 512, texels.len() as u64);
        list.resource_barrier(&[crate::barrier::Barrier::Transition { before: 0x400, after: 0x800, subject: crate::barrier::Subject::Unknown }]);
        let sub = Subresource::from_index(&tex, 0);
        list.copy_buffer_to_texture(&sub, [0, 0, 0], &upload, &footprint, None);
        list.resource_barrier(&[crate::barrier::Barrier::Transition { before: 0x400, after: 0x800, subject: crate::barrier::Subject::Unknown }]);
        // Read back only rows 1..3 of columns 0..8, into the footprint's start.
        let rows = Region { left: 0, top: 1, front: 0, right: w, bottom: 3, back: 1 };
        list.copy_texture_to_buffer(&readback, &footprint, &sub, Some(rows));
        run(&dev, &mut list);

        // SAFETY: the GPU is done.
        let out = unsafe { readback.map::<u8>() }.unwrap();
        for y in 0..2u32 {
            for x in 0..w {
                let i = (y * pitch + x * 4) as usize;
                assert_eq!(&out[i..i + 4], &[x as u8, y as u8 + 1, 7, 255], "texel ({x}, {})", y + 1);
            }
        }
    }

    #[test]
    fn subresource_indices_follow_d3d12() {
        let Some(dev) = device() else { return };
        let desc = TextureDesc { mip_levels: 3, depth_or_array_size: 2, ..TextureDesc::tex2d(28, 8, 8) };
        let tex = dev.texture(&desc, Storage::Private).unwrap();
        let s = Subresource::from_index(&tex, 4); // mip 1 of slice 1
        assert_eq!((s.level, s.slice, s.plane), (1, 1, 0));
        assert_eq!(s.extent(), [4, 4, 1]);
    }

    #[test]
    fn block_compressed_footprints_count_block_rows() {
        let f = Footprint { offset: 1024, width: 16, height: 16, depth: 1, row_pitch: 256 };
        let bc1 = MTLPixelFormat::BC1_RGBA;
        assert_eq!(image_bytes(&f, bc1), 4 * 256, "16 rows are 4 block rows");
        assert_eq!(footprint_offset(&f, bc1, 0, 0, 8, 0), Some(1024 + 2 * 256));
        assert_eq!(footprint_offset(&f, bc1, 0, 4, 8, 0), Some(1024 + 2 * 256 + 8), "one block across");
        assert_eq!(footprint_offset(&f, MTLPixelFormat::RGBA8Unorm, 0, 3, 8, 0), Some(1024 + 8 * 256 + 12));
    }

    /// Depth as 24-bit normalized in buffers, through a texture that holds floats.
    #[test]
    fn d24_depth_converts_both_ways() {
        let Some(dev) = device() else { return };
        const D24S8: u32 = 45;
        let desc = TextureDesc { flags: crate::resource::flags::ALLOW_DEPTH_STENCIL, ..TextureDesc::tex2d(D24S8, 8, 4) };
        let tex = dev.texture(&desc, Storage::Private).unwrap();
        let (upload, back) = (dev.buffer(1024, Storage::Shared).unwrap(), dev.buffer(1024, Storage::Shared).unwrap());
        let value = |x: usize, y: usize| [0u32, 1, 0x7f_ffff, 0x80_0000, 0xff_fffe, 0xff_ffff, 12345, 9_999_999][x].wrapping_add(y as u32 * 77) & 0xff_ffff;
        // SAFETY: the GPU isn't using it yet.
        let words = unsafe { upload.map::<u32>() }.unwrap();
        for y in 0..4 {
            for x in 0..8 {
                words[y * 64 + x] = value(x, y) | 0xab00_0000; // the top byte is ignored
            }
        }
        let footprint = Footprint { offset: 0, width: 8, height: 4, depth: 1, row_pitch: 256 };
        let depth = Subresource::from_index(&tex, 0);
        let mut list = dev.command_list().unwrap();
        list.copy_buffer_to_texture(&depth, [0; 3], &upload, &footprint, None);
        list.resource_barrier(&[crate::barrier::Barrier::Transition { before: 0x400, after: 0x800, subject: crate::barrier::Subject::Unknown }]);
        list.copy_texture_to_buffer(&back, &footprint, &depth, None);
        run(&dev, &mut list);
        // SAFETY: the GPU is done.
        let out = unsafe { back.map::<u32>() }.unwrap();
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(out[y * 64 + x], value(x, y), "({x}, {y})");
            }
        }
    }

    /// Blocks written as RGBA32 texels (as GPU block compressors do), copied into a BC7 texture,
    /// and a colour copy of a depth texture; both from a box that starts inside the source.
    #[test]
    fn textures_of_different_kinds_copy_through_a_buffer() {
        let Some(dev) = device() else { return };
        let blocks = dev.texture(&TextureDesc::tex2d(3, 4, 4), Storage::Private).unwrap();
        let bc7 = dev.texture(&TextureDesc::tex2d(98, 10, 10), Storage::Private).unwrap(); // partial edge blocks
        let (upload, back) = (dev.buffer(4096, Storage::Shared).unwrap(), dev.buffer(4096, Storage::Shared).unwrap());
        // SAFETY: the GPU isn't using it yet.
        for (i, b) in unsafe { upload.map::<u8>() }.unwrap().iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let texels = Footprint { offset: 0, width: 4, height: 4, depth: 1, row_pitch: 256 };
        let compressed = Footprint { offset: 0, width: 12, height: 12, depth: 1, row_pitch: 256 };
        let to_source = [crate::barrier::Barrier::Transition { before: 0x400, after: 0x800, subject: crate::barrier::Subject::Unknown }];
        let mut list = dev.command_list().unwrap();
        let (from, to) = (Subresource::from_index(&blocks, 0), Subresource::from_index(&bc7, 0));
        list.copy_buffer_to_texture(&from, [0; 3], &upload, &texels, None);
        list.resource_barrier(&to_source);
        list.copy_texture_region(&to, [0; 3], &from, Some(Region { left: 1, top: 1, front: 0, right: 4, bottom: 4, back: 1 }));
        list.resource_barrier(&to_source);
        list.copy_texture_to_buffer(&back, &compressed, &to, None);
        run(&dev, &mut list);
        // SAFETY: the GPU is done.
        let (sent, got) = unsafe { (upload.map::<u8>().unwrap(), back.map::<u8>().unwrap()) };
        for y in 0..3 {
            assert_eq!(&got[y * 256..y * 256 + 48], &sent[(y + 1) * 256 + 16..(y + 1) * 256 + 64], "block row {y}");
        }
    }
}
