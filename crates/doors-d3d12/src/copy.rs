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
use objc2_metal::{MTL4ComputeCommandEncoder, MTLBlitOption, MTLOrigin, MTLPixelFormat, MTLSize, MTLTexture};

use crate::metal4::{Buffer, CommandList};
use crate::resource::Texture;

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

    fn extent(&self) -> [u32; 3] {
        let tex = self.texture.metal();
        let at = |v: usize| (v >> self.level).max(1) as u32;
        let depth = if tex.textureType() == objc2_metal::MTLTextureType::Type3D { at(tex.depth()) } else { 1 };
        [at(tex.width()), at(tex.height()), depth]
    }
}

fn block_compressed(format: MTLPixelFormat) -> bool {
    // BC1_RGBA (130) through BC7_RGBAUnorm_sRGB (153).
    (130..=153).contains(&format.0)
}

fn has_stencil(format: MTLPixelFormat) -> bool {
    matches!(format, MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::X32_Stencil8)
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

fn origin([x, y, z]: [u32; 3]) -> MTLOrigin {
    MTLOrigin { x: x as usize, y: y as usize, z: z as usize }
}

/// Bytes from the start of a footprint to row `top`, slice `front` of it.
fn footprint_offset(f: &Footprint, format: MTLPixelFormat, left: u32, top: u32, front: u32) -> Option<u64> {
    if left != 0 {
        // Needs the format's bytes per texel; games copy whole rows in practice.
        crate::unsupported!("texture copy from a footprint box with left = {left}: skipped");
        return None;
    }
    let (row, rows) = if block_compressed(format) { (top / 4, f.height.div_ceil(4)) } else { (top, f.height) };
    Some(f.offset + u64::from(row) * u64::from(f.row_pitch) + u64::from(front) * u64::from(f.row_pitch) * u64::from(rows))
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
        let Some(offset) = footprint_offset(footprint, format, start[0], start[1], start[2]) else { return };
        crate::trace!("CopyTextureRegion(buffer -> texture level {} slice {}, {size:?})", dst.level, dst.slice);
        let (pitch, image) = (footprint.row_pitch as usize, image_bytes(footprint, format));
        let options = plane_option(dst);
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
    }

    /// `CopyTextureRegion` between textures: `region` of `src` (or all of it) to `at` in `dst`.
    pub fn copy_texture_region(&mut self, dst: &Subresource, at: [u32; 3], src: &Subresource, region: Option<Region>) {
        let extent = src.extent();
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
        let enc = self.copy_encoder();
        // SAFETY: D3D12 requires matching size, format and subresource layout.
        unsafe { enc.copyFromTexture_toTexture(src.metal(), dst.metal()) };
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
        assert_eq!(footprint_offset(&f, bc1, 0, 8, 0), Some(1024 + 2 * 256));
        assert_eq!(footprint_offset(&f, MTLPixelFormat::RGBA8Unorm, 0, 8, 0), Some(1024 + 8 * 256));
    }
}
