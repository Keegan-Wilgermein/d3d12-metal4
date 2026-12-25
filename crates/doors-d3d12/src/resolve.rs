//! `ResolveSubresourceRegion`, and `WriteBufferImmediate`.
//!
//! Metal resolves whole attachments by averaging. D3D12 can also resolve a rectangle to
//! somewhere else, keep the smallest or largest sample, and resolve depth and stencil. Those are
//! drawn: a pass on the destination alone, whose pixel shader reads every sample of the source.

use std::collections::HashMap;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandBuffer, MTL4CommandEncoder, MTL4RenderCommandEncoder, MTL4RenderPassDescriptor,
    MTL4VisibilityOptions, MTLCompareFunction, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLLibrary, MTLLoadAction, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLRenderStages, MTLResourceID, MTLScissorRect, MTLSize, MTLStages,
    MTLStencilDescriptor, MTLStencilOperation, MTLStoreAction, MTLTexture, MTLTextureType, MTLViewport,
};

use crate::clear::{Kind, colour_kind};
use crate::copy::{Region, Subresource};
use crate::format;
use crate::metal4::{CommandList, ring};
use crate::resource::Texture;

/// Compiled with Doors' other internal shaders.
pub(crate) const SHADERS: &str = r"
#include <metal_stdlib>
using namespace metal;

struct DoorsResolve { int2 offset; uint mode; uint pad; };

template <typename T, typename V> V doors_resolve(T t, uint2 at, uint mode)
{
    V v = V(t.read(at, 0));
    if (mode == 0) return v;
    uint n = t.get_num_samples();
    for (uint i = 1; i < n; i++) {
        V s = V(t.read(at, i));
        v = mode == 1 ? min(v, s) : mode == 2 ? max(v, s) : v + s;
    }
    return mode == 3 ? v / V(n) : v;
}
#define DOORS_RESOLVE_AT uint2(int2(pos.xy) + p.offset)
fragment float4 doors_resolve_float(float4 pos [[position]], constant DoorsResolve &p [[buffer(1)]], texture2d_ms<float> t [[texture(0)]])
    { return doors_resolve<texture2d_ms<float>, float4>(t, DOORS_RESOLVE_AT, p.mode); }
fragment uint4 doors_resolve_uint(float4 pos [[position]], constant DoorsResolve &p [[buffer(1)]], texture2d_ms<uint> t [[texture(0)]])
    { return doors_resolve<texture2d_ms<uint>, uint4>(t, DOORS_RESOLVE_AT, p.mode); }
fragment int4 doors_resolve_sint(float4 pos [[position]], constant DoorsResolve &p [[buffer(1)]], texture2d_ms<int> t [[texture(0)]])
    { return doors_resolve<texture2d_ms<int>, int4>(t, DOORS_RESOLVE_AT, p.mode); }
struct DoorsDepthOut { float depth [[depth(any)]]; };
fragment DoorsDepthOut doors_resolve_depth(float4 pos [[position]], constant DoorsResolve &p [[buffer(1)]], depth2d_ms<float> t [[texture(0)]])
    { return { doors_resolve<depth2d_ms<float>, float>(t, DOORS_RESOLVE_AT, p.mode) }; }
struct DoorsStencilOut { uint stencil [[stencil]]; };
fragment DoorsStencilOut doors_resolve_stencil(float4 pos [[position]], constant DoorsResolve &p [[buffer(1)]], texture2d_ms<uint> t [[texture(0)]])
    { return { doors_resolve<texture2d_ms<uint>, uint4>(t, DOORS_RESOLVE_AT, p.mode).x }; }

struct DoorsWrite { device uint *to; uint value; uint pad; };
kernel void doors_write_immediate(constant DoorsWrite *w [[buffer(0)]], uint i [[thread_position_in_grid]]) { *w[i].to = w[i].value; }
";

/// `D3D12_RESOLVE_MODE` (the sampler feedback ones aside).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveMode {
    /// `DECOMPRESS`: the first sample (a copy, when there's only one).
    Decompress = 0,
    Min = 1,
    Max = 2,
    Average = 3,
}

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type DepthState = Retained<ProtocolObject<dyn MTLDepthStencilState>>;

/// Per-list pipelines for drawn resolves, made as they're needed.
#[derive(Default)]
pub(crate) struct Resolves {
    table: Option<Retained<ProtocolObject<dyn MTL4ArgumentTable>>>,
    pipelines: HashMap<(&'static str, usize), Pipeline>,
    /// Writes depth, or stencil.
    depth_states: [Option<DepthState>; 2],
}

impl Resolves {
    fn table(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> Option<Retained<ProtocolObject<dyn MTL4ArgumentTable>>> {
        if self.table.is_none() {
            let d = MTL4ArgumentTableDescriptor::new();
            d.setMaxBufferBindCount(2);
            d.setMaxTextureBindCount(1);
            self.table = device.newArgumentTableWithDescriptor_error(&d).ok();
        }
        self.table.clone()
    }

    fn pipeline(&mut self, library: &ProtocolObject<dyn MTLLibrary>, name: &'static str, format: MTLPixelFormat, depth: bool) -> Option<Pipeline> {
        if let Some(p) = self.pipelines.get(&(name, format.0)) {
            return Some(p.clone());
        }
        let f = |name: &str| library.newFunctionWithName(&NSString::from_str(name));
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(&*f("doors_clear_vs")?));
        pd.setFragmentFunction(Some(&*f(name)?));
        if depth {
            pd.setDepthAttachmentPixelFormat(format);
            if has_stencil(format) {
                pd.setStencilAttachmentPixelFormat(format);
            }
        } else {
            // SAFETY: attachment 0 always exists.
            unsafe { pd.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(format);
        }
        let state = library.device().newRenderPipelineStateWithDescriptor_error(&pd).ok()?;
        self.pipelines.insert((name, format.0), state.clone());
        Some(state)
    }

    fn depth_state(&mut self, device: &ProtocolObject<dyn MTLDevice>, stencil: bool) -> Option<DepthState> {
        let slot = &mut self.depth_states[usize::from(stencil)];
        if slot.is_none() {
            let d = MTLDepthStencilDescriptor::new();
            d.setDepthCompareFunction(MTLCompareFunction::Always);
            d.setDepthWriteEnabled(!stencil);
            if stencil {
                let s = MTLStencilDescriptor::new();
                s.setStencilCompareFunction(MTLCompareFunction::Always);
                s.setDepthStencilPassOperation(MTLStencilOperation::Replace);
                d.setFrontFaceStencil(Some(&s));
                d.setBackFaceStencil(Some(&s));
            }
            *slot = device.newDepthStencilStateWithDescriptor(&d);
        }
        slot.clone()
    }
}

fn has_stencil(format: MTLPixelFormat) -> bool {
    matches!(format, MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::X32_Stencil8)
}

impl CommandList {
    /// `ResolveSubresourceRegion`: `rect` of `src` (all of it when `None`) into `dst` at `at`, in
    /// the `DXGI_FORMAT` the app names (0: the textures' own).
    pub fn resolve_subresource_region(&mut self, dst: &Subresource, at: [u32; 2], src: &Subresource, rect: Option<Region>, dxgi: u32, mode: ResolveMode) {
        let (s, d) = (src.texture.metal(), dst.texture.metal());
        if s.sampleCount() <= 1 {
            // Decompressing a single-sampled texture, or resolving its one sample: a copy.
            return self.copy_texture_region(dst, [at[0], at[1], 0], src, rect);
        }
        let level = |v: usize| (v >> dst.level).max(1);
        let (w, h) = (level(d.width()), level(d.height()));
        let r = rect.unwrap_or(Region { left: 0, top: 0, front: 0, right: s.width() as u32, bottom: s.height() as u32, back: 1 });
        let whole = at == [0, 0] && (r.left, r.top) == (0, 0) && r.right as usize == w && r.bottom as usize == h;
        let depth = crate::resource::is_depth(s.pixelFormat());
        let own = format::translate(dxgi).map(|f| f.metal.to_metal()).filter(|_| !depth);
        let colour = own.unwrap_or(d.pixelFormat());
        let kind = colour_kind(colour);
        if whole && !depth && mode == ResolveMode::Average && kind == Kind::Float {
            // The hardware's own, through views when the format isn't the textures'.
            let in_format = |t: &Texture| {
                let m = t.metal();
                if m.pixelFormat() == colour { Ok(t.clone()) } else { t.view(colour, m.textureType(), 0..m.mipmapLevelCount(), 0..m.arrayLength()) }
            };
            if let (Ok(sv), Ok(dv)) = (in_format(src.texture), in_format(dst.texture)) {
                self.resolve_subresource(&Subresource { texture: &dv, ..*dst }, &Subresource { texture: &sv, ..*src });
                return self.keep_views([sv, dv]);
            }
        }
        let stencil = depth && src.plane == 1;
        let (name, src_format) = match (depth, stencil, kind) {
            (true, true, _) => ("doors_resolve_stencil", MTLPixelFormat::X32_Stencil8),
            (true, false, _) => ("doors_resolve_depth", s.pixelFormat()),
            (_, _, Kind::Uint) => ("doors_resolve_uint", colour),
            (_, _, Kind::Sint) => ("doors_resolve_sint", colour),
            _ => ("doors_resolve_float", colour),
        };
        let slice = src.slice as usize;
        let source = src.texture.view(src_format, MTLTextureType::Type2DMultisample, 0..1, slice..slice + 1);
        let slice = dst.slice as usize;
        let target_format = if depth { d.pixelFormat() } else { colour };
        let target = dst.texture.view(target_format, MTLTextureType::Type2D, dst.level as usize..dst.level as usize + 1, slice..slice + 1);
        let (Ok(source), Ok(target)) = (source, target) else {
            crate::unsupported!("ResolveSubresourceRegion in DXGI format {dxgi}: no view of the textures in it");
            return;
        };
        let Some(library) = self.internal().map(|i| i.library.clone()) else { return };
        let device = library.device();
        let (Some(pipeline), Some(table)) = (self.resolves.pipeline(&library, name, target_format, depth), self.resolves.table(&device)) else {
            crate::unsupported!("ResolveSubresourceRegion to pixel format {}: skipped", target_format.0);
            return;
        };
        let depth_state = depth.then(|| self.resolves.depth_state(&device, stencil)).flatten();
        crate::trace!("ResolveSubresourceRegion({mode:?}, {name})");
        self.flush_clears();
        self.end_render_pass();
        self.end_compute();
        self.graphics.discards.clear();

        let pass = MTL4RenderPassDescriptor::new();
        let load = if whole && !depth { MTLLoadAction::DontCare } else { MTLLoadAction::Load };
        if depth {
            let da = pass.depthAttachment();
            da.setTexture(Some(target.metal()));
            da.setLoadAction(load);
            da.setStoreAction(MTLStoreAction::Store);
            if has_stencil(target_format) {
                let sa = pass.stencilAttachment();
                sa.setTexture(Some(target.metal()));
                sa.setLoadAction(load);
                sa.setStoreAction(MTLStoreAction::Store);
            }
        } else {
            // SAFETY: attachment 0 always exists.
            let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            ca.setTexture(Some(target.metal()));
            ca.setLoadAction(load);
            ca.setStoreAction(MTLStoreAction::Store);
        }
        // Slot 0 is `doors_clear_vs`'s depth, slot 1 the resolve's own parameters.
        let mut params = [0u8; 32];
        for (i, v) in [r.left as i32 - at[0] as i32, r.top as i32 - at[1] as i32, mode as i32].into_iter().enumerate() {
            params[16 + 4 * i..20 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        let address = ring(&mut self.ring).push(&params, 16);
        // SAFETY: the resident ring, and a texture the app keeps alive.
        unsafe {
            table.setAddress_atIndex(address, 0);
            table.setAddress_atIndex(address + 16, 1);
            table.setTexture_atIndex(std::mem::transmute::<u64, MTLResourceID>(source.resource_id()), 0);
        }
        let enc = self.command_buffer().renderCommandEncoderWithDescriptor(&pass).expect("resolve encoder");
        self.barrier.begin(&*enc, true);
        enc.setArgumentTable_atStages(&table, MTLRenderStages::Vertex | MTLRenderStages::Fragment);
        enc.setRenderPipelineState(&pipeline);
        if let Some(ds) = &depth_state {
            enc.setDepthStencilState(Some(ds));
        }
        enc.setViewport(MTLViewport { originX: 0.0, originY: 0.0, width: w as f64, height: h as f64, znear: 0.0, zfar: 1.0 });
        let (x, y) = ((at[0] as usize).min(w), (at[1] as usize).min(h));
        let (width, height) = ((r.right.saturating_sub(r.left) as usize).min(w - x), (r.bottom.saturating_sub(r.top) as usize).min(h - y));
        if width > 0 && height > 0 {
            enc.setScissorRect(MTLScissorRect { x, y, width, height });
            // SAFETY: three generated vertices, no buffers.
            unsafe { enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        }
        enc.endEncoding();
        self.keep_views([source, target]);
        self.graphics.pass_dirty = true;
        self.barrier.after_clears();
    }

    /// Views made for one command: the GPU reads them after recording, so they are let go of
    /// a while later.
    pub(crate) fn keep_views<const N: usize>(&self, views: [Texture; N]) {
        crate::later::drop_later(views);
    }

    /// `WriteBufferImmediate`: a 32-bit value to each GPU address, after everything recorded
    /// before it.
    pub fn write_buffer_immediate(&mut self, writes: &[(u64, u32)]) {
        if writes.is_empty() {
            return;
        }
        let mut bytes = Vec::with_capacity(16 * writes.len());
        for &(to, value) in writes {
            bytes.extend(to.to_le_bytes());
            bytes.extend(u64::from(value).to_le_bytes());
        }
        let at = ring(&mut self.ring).push(&bytes, 16);
        // The buffer is in a copy or common state, which the kernel's stage isn't covered by.
        self.order_own_kernel();
        self.run_uav_kernel("doors_write_immediate", None, &[(0, at)], MTLSize { width: writes.len(), height: 1, depth: 1 });
    }

    /// Before a kernel of Doors' own standing in for a copy: waits for all earlier work, as
    /// the app's barriers name the stages of the copy it asked for.
    pub(crate) fn order_own_kernel(&mut self) {
        self.barrier.add(MTLStages::All, MTLStages::Dispatch);
        if let Some(enc) = self.compute_encoder() {
            let own = MTLStages::Dispatch | MTLStages::Blit;
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(own, MTLStages::Dispatch, MTL4VisibilityOptions::Device);
            enc.barrierAfterQueueStages_beforeStages_visibilityOptions(MTLStages::All, MTLStages::Dispatch, MTL4VisibilityOptions::Device);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::graphics::{PassBegin, PassEnd, PassTarget};
    use crate::metal4::{Device, Error};
    use crate::resource::{TextureDesc, flags};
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

    /// 4x samples cleared to one value, resolved in each way: every mode gives it back, inside the
    /// rectangle only.
    #[test]
    fn regions_resolve_where_they_are_told() {
        let Some(dev) = device() else { return };
        let ms = |format, flag| TextureDesc { sample_count: 4, flags: flag, ..TextureDesc::tex2d(format, 16, 16) };
        let one = |format, flag| TextureDesc { flags: flag, ..TextureDesc::tex2d(format, 16, 16) };
        let src = dev.texture(&ms(28, flags::ALLOW_RENDER_TARGET), Storage::Private).unwrap();
        let dst = dev.texture(&one(28, flags::ALLOW_RENDER_TARGET), Storage::Shared).unwrap();
        let ids = dev.texture(&ms(42, flags::ALLOW_RENDER_TARGET), Storage::Private).unwrap();
        let ids_out = dev.texture(&one(42, flags::ALLOW_RENDER_TARGET), Storage::Shared).unwrap();
        let zs = dev.texture(&ms(40, flags::ALLOW_DEPTH_STENCIL), Storage::Private).unwrap();
        let zs_out = dev.texture(&one(40, flags::ALLOW_DEPTH_STENCIL), Storage::Shared).unwrap();
        let mut list = dev.command_list().unwrap();
        list.clear_render_target(&src, [1.0, 0.0, 0.0, 1.0]);
        list.clear_render_target(&dst, [0.0, 0.0, 1.0, 1.0]);
        list.clear_render_target(&ids, [7.0, 0.0, 0.0, 0.0]);
        list.clear_render_target(&ids_out, [1.0, 0.0, 0.0, 0.0]);
        list.clear_depth_stencil(&zs, Some(0.25), None);
        list.clear_depth_stencil(&zs_out, Some(1.0), None);
        let part = Some(Region { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 });
        fn sub(t: &Texture) -> Subresource<'_> {
            Subresource::from_index(t, 0)
        }
        list.resolve_subresource_region(&sub(&dst), [8, 8], &sub(&src), part, 28, ResolveMode::Average);
        list.resolve_subresource_region(&sub(&ids_out), [8, 8], &sub(&ids), part, 42, ResolveMode::Max);
        list.resolve_subresource_region(&sub(&zs_out), [8, 8], &sub(&zs), part, 41, ResolveMode::Min);
        run(&dev, &mut list);
        let texel = |t: &Texture, x: usize, y: usize| {
            let mut px = [0u8; 4];
            let region = objc2_metal::MTLRegion { origin: objc2_metal::MTLOrigin { x, y, z: 0 }, size: MTLSize { width: 1, height: 1, depth: 1 } };
            // SAFETY: one 4-byte texel into four bytes.
            unsafe { t.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::new(px.as_mut_ptr()).unwrap().cast(), 64, region, 0) };
            px
        };
        assert_eq!((texel(&dst, 7, 8), texel(&dst, 8, 8), texel(&dst, 11, 11), texel(&dst, 12, 11)), ([0, 0, 255, 255], [255, 0, 0, 255], [255, 0, 0, 255], [0, 0, 255, 255]));
        assert_eq!((texel(&ids_out, 7, 8), texel(&ids_out, 9, 9)), ([1, 0, 0, 0], [7, 0, 0, 0]));
        assert_eq!((texel(&zs_out, 7, 8), texel(&zs_out, 9, 9)), (1.0f32.to_le_bytes(), 0.25f32.to_le_bytes()));
    }

    /// A D3D12 render pass that clears its samples, resolves them and drops them.
    #[test]
    fn render_passes_resolve_at_their_end() {
        let Some(dev) = device() else { return };
        let desc = TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 16, 16) };
        let src = dev.texture(&TextureDesc { sample_count: 4, ..desc }, Storage::Private).unwrap();
        let dst = dev.texture(&desc, Storage::Shared).unwrap();
        let mut list = dev.command_list().unwrap();
        let end = PassEnd::Resolve { into: dst.clone(), level: 0, slice: 0, keep: false };
        list.begin_d3d12_render_pass(&[PassTarget { texture: Some(&src), begin: PassBegin::Clear([0.0, 1.0, 0.0, 1.0]), end }], None);
        list.end_d3d12_render_pass();
        run(&dev, &mut list);
        let mut px = [0u8; 4];
        let region = objc2_metal::MTLRegion { origin: objc2_metal::MTLOrigin { x: 5, y: 9, z: 0 }, size: MTLSize { width: 1, height: 1, depth: 1 } };
        // SAFETY: one 4-byte texel into four bytes.
        unsafe { dst.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::new(px.as_mut_ptr()).unwrap().cast(), 64, region, 0) };
        assert_eq!(px, [0, 255, 0, 255]);
    }

    #[test]
    fn immediate_writes_land_in_order() {
        let Some(dev) = device() else { return };
        let b = dev.buffer(64, Storage::Shared).unwrap();
        let mut list = dev.command_list().unwrap();
        list.write_buffer_immediate(&[(b.gpu_address(), 1), (b.gpu_address() + 8, 2)]);
        list.write_buffer_immediate(&[(b.gpu_address(), 3)]);
        run(&dev, &mut list);
        // SAFETY: the GPU is done.
        let words = unsafe { b.map::<u32>() }.unwrap();
        assert_eq!((words[0], words[1], words[2]), (3, 0, 2));
    }
}
