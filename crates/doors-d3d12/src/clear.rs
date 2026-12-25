//! Clears limited to rectangles (`ClearRenderTargetView` / `ClearDepthStencilView` with
//! `NumRects > 0`).
//!
//! Metal clears whole attachments only, through load actions. A rectangle clear is drawn
//! instead: a pass on the target alone, with a full-screen triangle per rectangle, scissored to
//! it. The pipelines are Doors' own (one per format class and sample count, cached per list),
//! bound through an argument table of their own, so a game's bindings are never touched.
//! Rectangle clears are rare in games, so the extra pass costs little in practice.

use std::collections::HashMap;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandBuffer, MTL4CommandEncoder, MTL4RenderCommandEncoder, MTL4RenderPassDescriptor,
    MTLCompareFunction,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLLibrary, MTLLoadAction, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLRenderStages, MTLScissorRect,
    MTLStencilDescriptor, MTLStencilOperation, MTLStoreAction, MTLTexture, MTLViewport,
};

use objc2_metal::{MTL4ArgumentTableDescriptor, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLComputePipelineState, MTLResourceID, MTLSize, MTLStages, MTLTextureType};

use crate::graphics::Rect;
use crate::metal4::CommandList;
use crate::resource::Texture;

/// The clear shaders, compiled with Doors' other internal kernels.
pub(crate) const SHADERS: &str = r"
#include <metal_stdlib>
using namespace metal;

struct DoorsClearOut { float4 pos [[position]]; };

vertex DoorsClearOut doors_clear_vs(uint vid [[vertex_id]], constant float4 &p [[buffer(0)]]) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    DoorsClearOut o;
    o.pos = float4(uv * 2.0 - 1.0, p.x, 1.0); // p.x: the depth to write
    return o;
}

fragment float4 doors_clear_float(constant float4 &c [[buffer(1)]]) { return c; }
fragment uint4 doors_clear_uint(constant uint4 &c [[buffer(1)]]) { return c; }
fragment int4 doors_clear_sint(constant int4 &c [[buffer(1)]]) { return c; }

// ClearUnorderedAccessView*: one thread per texel or word.
#define DOORS_UAV_CLEARS(T, S) \
kernel void doors_uav_##S##_1d(texture1d<T, access::write> t [[texture(0)]], constant vec<T, 4> &v [[buffer(0)]], constant uint2 &o [[buffer(1)]], uint3 p [[thread_position_in_grid]]) \
    { p.x += o.x; if (p.x < t.get_width()) t.write(v, p.x); } \
kernel void doors_uav_##S##_1da(texture1d_array<T, access::write> t [[texture(0)]], constant vec<T, 4> &v [[buffer(0)]], constant uint2 &o [[buffer(1)]], uint3 p [[thread_position_in_grid]]) \
    { p.x += o.x; if (p.x < t.get_width() && p.y < t.get_array_size()) t.write(v, p.x, p.y); } \
kernel void doors_uav_##S##_2d(texture2d<T, access::write> t [[texture(0)]], constant vec<T, 4> &v [[buffer(0)]], constant uint2 &o [[buffer(1)]], uint3 p [[thread_position_in_grid]]) \
    { p.xy += o; if (p.x < t.get_width() && p.y < t.get_height()) t.write(v, p.xy); } \
kernel void doors_uav_##S##_2da(texture2d_array<T, access::write> t [[texture(0)]], constant vec<T, 4> &v [[buffer(0)]], constant uint2 &o [[buffer(1)]], uint3 p [[thread_position_in_grid]]) \
    { p.xy += o; if (p.x < t.get_width() && p.y < t.get_height() && p.z < t.get_array_size()) t.write(v, p.xy, p.z); } \
kernel void doors_uav_##S##_3d(texture3d<T, access::write> t [[texture(0)]], constant vec<T, 4> &v [[buffer(0)]], constant uint2 &o [[buffer(1)]], uint3 p [[thread_position_in_grid]]) \
    { p.xy += o; if (p.x < t.get_width() && p.y < t.get_height() && p.z < t.get_depth()) t.write(v, p); } \
kernel void doors_uav_##S##_buf(texture_buffer<T, access::write> t [[texture(0)]], constant vec<T, 4> &v [[buffer(0)]], constant uint2 &o [[buffer(1)]], uint3 p [[thread_position_in_grid]]) \
    { p.x += o.x; if (p.x < t.get_width()) t.write(v, p.x); }
DOORS_UAV_CLEARS(float, f)
DOORS_UAV_CLEARS(uint, u)
DOORS_UAV_CLEARS(int, i)

kernel void doors_uav_words(device uint *dst [[buffer(1)]], constant uint2 &v [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    if (i < v.y) dst[i] = v.x;
}
";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Float,
    Uint,
    Sint,
    Depth { depth: bool, stencil: bool },
}

pub(crate) fn colour_kind(format: MTLPixelFormat) -> Kind {
    use MTLPixelFormat as P;
    match format {
        P::R8Uint | P::R16Uint | P::RG8Uint | P::R32Uint | P::RG16Uint | P::RGBA8Uint | P::RGB10A2Uint | P::RG32Uint
        | P::RGBA16Uint | P::RGBA32Uint => Kind::Uint,
        P::R8Sint | P::R16Sint | P::RG8Sint | P::R32Sint | P::RG16Sint | P::RGBA8Sint | P::RG32Sint | P::RGBA16Sint
        | P::RGBA32Sint => Kind::Sint,
        _ => Kind::Float,
    }
}

/// Whether a format's channels read as floats (normalized ones too).
pub fn is_float(format: MTLPixelFormat) -> bool {
    colour_kind(format) == Kind::Float && !crate::resource::is_depth(format)
}

fn has_stencil(format: MTLPixelFormat) -> bool {
    matches!(format, MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::X32_Stencil8)
}

/// Per-list state for rectangle clears and UAV clears.
pub(crate) struct Clears {
    table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    pipelines: HashMap<(usize, usize, Kind), Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    depth_states: HashMap<Kind, Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// UAV clears: their kernels' argument table (made at the first one) and pipelines.
    uav_table: Option<Retained<ProtocolObject<dyn MTL4ArgumentTable>>>,
    uav_pipelines: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

impl Clears {
    pub(crate) fn new(table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>) -> Self {
        Self { table, pipelines: HashMap::new(), depth_states: HashMap::new(), uav_table: None, uav_pipelines: HashMap::new() }
    }

    fn uav_kernel(
        &mut self,
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &'static str,
    ) -> Option<(Retained<ProtocolObject<dyn MTLComputePipelineState>>, Retained<ProtocolObject<dyn MTL4ArgumentTable>>)> {
        let device = library.device();
        if self.uav_table.is_none() {
            let d = MTL4ArgumentTableDescriptor::new();
            d.setMaxBufferBindCount(3);
            d.setMaxTextureBindCount(1);
            self.uav_table = Some(device.newArgumentTableWithDescriptor_error(&d).ok()?);
        }
        let state = match self.uav_pipelines.get(name) {
            Some(p) => p.clone(),
            None => {
                let f = library.newFunctionWithName(&NSString::from_str(name))?;
                let p = device.newComputePipelineStateWithFunction_error(&f).ok()?;
                self.uav_pipelines.insert(name, p.clone());
                p
            }
        };
        Some((state, self.uav_table.clone()?))
    }

    fn pipeline(
        &mut self,
        library: &ProtocolObject<dyn MTLLibrary>,
        format: MTLPixelFormat,
        samples: usize,
        kind: Kind,
    ) -> Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        if let Some(p) = self.pipelines.get(&(format.0, samples, kind)) {
            return Some(p.clone());
        }
        let device = library.device();
        let f = |name: &str| library.newFunctionWithName(&NSString::from_str(name));
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(&*f("doors_clear_vs")?));
        match kind {
            Kind::Depth { .. } => {
                pd.setDepthAttachmentPixelFormat(format);
                if has_stencil(format) {
                    pd.setStencilAttachmentPixelFormat(format);
                }
            }
            _ => {
                let name = match kind {
                    Kind::Uint => "doors_clear_uint",
                    Kind::Sint => "doors_clear_sint",
                    _ => "doors_clear_float",
                };
                pd.setFragmentFunction(Some(&*f(name)?));
                // SAFETY: attachment 0 always exists.
                unsafe { pd.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(format);
            }
        }
        pd.setRasterSampleCount(samples);
        let state = device.newRenderPipelineStateWithDescriptor_error(&pd).ok()?;
        self.pipelines.insert((format.0, samples, kind), state.clone());
        Some(state)
    }

    fn depth_state(&mut self, device: &ProtocolObject<dyn MTLDevice>, kind: Kind) -> Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
        let Kind::Depth { depth, stencil } = kind else { return None };
        if let Some(s) = self.depth_states.get(&kind) {
            return Some(s.clone());
        }
        let d = MTLDepthStencilDescriptor::new();
        d.setDepthCompareFunction(MTLCompareFunction::Always);
        d.setDepthWriteEnabled(depth);
        if stencil {
            let s = MTLStencilDescriptor::new();
            s.setStencilCompareFunction(MTLCompareFunction::Always);
            s.setDepthStencilPassOperation(MTLStencilOperation::Replace);
            s.setWriteMask(0xff);
            d.setFrontFaceStencil(Some(&s));
            d.setBackFaceStencil(Some(&s));
        }
        let state = device.newDepthStencilStateWithDescriptor(&d)?;
        self.depth_states.insert(kind, state.clone());
        Some(state)
    }
}

impl CommandList {
    /// `ClearRenderTargetView` with rectangles. With none, it's the whole view.
    pub fn clear_render_target_rects(&mut self, texture: &Texture, color: [f32; 4], rects: &[Rect]) {
        if rects.is_empty() {
            return self.clear_render_target(texture, color);
        }
        let kind = colour_kind(texture.metal().pixelFormat());
        let bits: [u32; 4] = match kind {
            // D3D12 hands integer formats their clear value as floats, converted.
            Kind::Uint => color.map(|c| c as u32),
            Kind::Sint => color.map(|c| (c as i32) as u32),
            _ => color.map(f32::to_bits),
        };
        self.clear_rects(texture, kind, 0.0, 0, bits, rects);
    }

    /// `ClearDepthStencilView` with rectangles. With none, it's the whole view.
    pub fn clear_depth_stencil_rects(&mut self, texture: &Texture, depth: Option<f32>, stencil: Option<u8>, rects: &[Rect]) {
        if rects.is_empty() {
            return self.clear_depth_stencil(texture, depth, stencil);
        }
        let stencil = stencil.filter(|_| has_stencil(texture.metal().pixelFormat()));
        if depth.is_none() && stencil.is_none() {
            return;
        }
        let kind = Kind::Depth { depth: depth.is_some(), stencil: stencil.is_some() };
        self.clear_rects(texture, kind, depth.unwrap_or(0.0), stencil.unwrap_or(0), [0; 4], rects);
    }

    fn clear_rects(&mut self, texture: &Texture, kind: Kind, depth: f32, stencil: u8, color: [u32; 4], rects: &[Rect]) {
        crate::trace!("clear of {} rectangle(s), {kind:?}", rects.len());
        let tex = texture.metal();
        let (format, samples) = (tex.pixelFormat(), tex.sampleCount());
        let Some(library) = self.internal().map(|i| i.library.clone()) else { return };
        let Some(pipeline) = self.clears.pipeline(&library, format, samples, kind) else {
            crate::unsupported!("rectangle clear of pixel format {}: skipped", format.0);
            return;
        };
        let depth_state = self.clears.depth_state(&library.device(), kind);
        // It writes the target now, after everything recorded before it.
        self.flush_clears();
        self.end_render_pass();
        self.end_compute();

        let pass = MTL4RenderPassDescriptor::new();
        if let Kind::Depth { .. } = kind {
            let da = pass.depthAttachment();
            da.setTexture(Some(tex));
            da.setLoadAction(MTLLoadAction::Load);
            da.setStoreAction(MTLStoreAction::Store);
            if has_stencil(format) {
                let sa = pass.stencilAttachment();
                sa.setTexture(Some(tex));
                sa.setLoadAction(MTLLoadAction::Load);
                sa.setStoreAction(MTLStoreAction::Store);
            }
        } else {
            // SAFETY: attachment 0 always exists.
            let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            ca.setTexture(Some(tex));
            ca.setLoadAction(MTLLoadAction::Load);
            ca.setStoreAction(MTLStoreAction::Store);
        }
        let mut params = [0u8; 32];
        params[..4].copy_from_slice(&depth.to_le_bytes());
        for (i, c) in color.iter().enumerate() {
            params[16 + 4 * i..20 + 4 * i].copy_from_slice(&c.to_le_bytes());
        }
        let at = crate::metal4::ring(&mut self.ring).push(&params, 16);
        let table = self.clears.table.clone();
        // SAFETY: both live in the resident ring.
        unsafe {
            table.setAddress_atIndex(at, 0);
            table.setAddress_atIndex(at + 16, 1);
        }

        let enc = self.command_buffer().renderCommandEncoderWithDescriptor(&pass).expect("clear encoder");
        self.barrier.begin(&*enc, true);
        enc.setArgumentTable_atStages(&table, MTLRenderStages::Vertex | MTLRenderStages::Fragment);
        enc.setRenderPipelineState(&pipeline);
        if let Some(ds) = &depth_state {
            enc.setDepthStencilState(Some(ds));
            enc.setStencilReferenceValue(u32::from(stencil));
        }
        let (w, h) = (tex.width(), tex.height());
        enc.setViewport(MTLViewport { originX: 0.0, originY: 0.0, width: w as f64, height: h as f64, znear: 0.0, zfar: 1.0 });
        for r in rects {
            // Metal needs scissors inside the target.
            let (left, top) = (r.left.clamp(0, w as i32) as usize, r.top.clamp(0, h as i32) as usize);
            let (right, bottom) = (r.right.clamp(0, w as i32) as usize, r.bottom.clamp(0, h as i32) as usize);
            if right <= left || bottom <= top {
                continue;
            }
            enc.setScissorRect(MTLScissorRect { x: left, y: top, width: right - left, height: bottom - top });
            // SAFETY: three generated vertices, no buffers.
            unsafe { enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        }
        enc.endEncoding();
        self.graphics.pass_dirty = true;
        self.barrier.after_clears();
    }
}

/// A `ClearUnorderedAccessViewUint` or `…Float` value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UavValue {
    Uint([u32; 4]),
    Float([f32; 4]),
}

impl UavValue {
    /// The value as a texture of `format` takes it: 16 bytes of float4, uint4 or int4.
    ///
    /// D3D12 converts float values to integer formats, and copies uint values bit for bit into
    /// float formats' channels: each channel's low bits, whatever its width.
    fn for_format(self, format: MTLPixelFormat) -> (Kind, [u8; 16]) {
        let kind = colour_kind(format);
        let words: [u32; 4] = match (self, kind) {
            (UavValue::Uint(v), Kind::Uint | Kind::Sint) => v,
            (UavValue::Float(v), Kind::Uint) => v.map(|f| f as u32),
            (UavValue::Float(v), Kind::Sint) => v.map(|f| f as i32 as u32),
            (UavValue::Float(v), _) => v.map(f32::to_bits),
            (UavValue::Uint(v), _) => channel_bits(format, v).map(f32::to_bits),
        };
        let mut bytes = [0u8; 16];
        for (i, w) in words.iter().enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        (kind, bytes)
    }
}

/// The floats whose encoding in `format` is each channel's low bits of `v`, so that writing them
/// stores those bits.
fn channel_bits(format: MTLPixelFormat, v: [u32; 4]) -> [f32; 4] {
    use MTLPixelFormat as P;
    // A float of `mantissa` bits under 5 of exponent (and a sign, for half floats).
    fn small(bits: u32, mantissa: u32, signed: bool) -> f32 {
        let (m, e) = (bits & ((1 << mantissa) - 1), (bits >> mantissa) & 0x1f);
        let unit = 1.0 / (1u32 << mantissa) as f32;
        let value = match e {
            0 => m as f32 * unit * 2f32.powi(-14),
            31 if m == 0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1.0 + m as f32 * unit) * 2f32.powi(e as i32 - 15),
        };
        if signed && bits >> (mantissa + 5) & 1 == 1 { -value } else { value }
    }
    let unorm = |bits: u32, v: u32| {
        let max = (1u32 << bits) - 1;
        (v & max) as f32 / max as f32
    };
    let snorm = |bits: u32, v: u32| {
        let shift = 32 - bits;
        (((v << shift) as i32 >> shift) as f32 / ((1u32 << (bits - 1)) - 1) as f32).max(-1.0)
    };
    match format {
        P::R32Float | P::RG32Float | P::RGBA32Float => v.map(f32::from_bits),
        P::R16Float | P::RG16Float | P::RGBA16Float => v.map(|u| small(u, 10, true)),
        P::R8Unorm | P::A8Unorm | P::RG8Unorm | P::RGBA8Unorm | P::BGRA8Unorm => v.map(|u| unorm(8, u)),
        P::R8Snorm | P::RG8Snorm | P::RGBA8Snorm => v.map(|u| snorm(8, u)),
        P::R16Unorm | P::RG16Unorm | P::RGBA16Unorm => v.map(|u| unorm(16, u)),
        P::R16Snorm | P::RG16Snorm | P::RGBA16Snorm => v.map(|u| snorm(16, u)),
        P::RGB10A2Unorm => [unorm(10, v[0]), unorm(10, v[1]), unorm(10, v[2]), unorm(2, v[3])],
        P::RG11B10Float => [small(v[0] & 0x7ff, 6, false), small(v[1] & 0x7ff, 6, false), small(v[2] & 0x3ff, 5, false), 1.0],
        _ => {
            if v != [0; 4] {
                crate::unsupported!("ClearUnorderedAccessViewUint on a {format:?} view: values converted, not copied bitwise");
            }
            v.map(|u| u as f32)
        }
    }
}

impl CommandList {
    /// `ClearUnorderedAccessView*` on a raw or structured buffer view: each 32-bit word of the
    /// `len` bytes at `offset` becomes `word`.
    pub fn clear_buffer_uav(&mut self, buffer: &crate::metal4::Buffer, offset: u64, len: u64, word: u32) {
        let len = len.min((buffer.len() as u64).saturating_sub(offset));
        if len == 0 {
            return;
        }
        crate::trace!("ClearUnorderedAccessView(buffer, {len} bytes at {offset}, {word:#x})");
        let bytes = word.to_le_bytes();
        if bytes.iter().all(|&b| b == bytes[0]) {
            let enc = self.compute();
            // SAFETY: the range was cut to the buffer above.
            unsafe { enc.fillBuffer_range_value(&buffer.buffer, NSRange { location: offset as usize, length: len as usize }, bytes[0]) };
            self.crumb(|| format!("ClearUnorderedAccessView fill ({len} bytes at {offset} of {})", buffer.len()));
            self.after_uav_clear();
            return;
        }
        let words = len / 4;
        let mut v = [0u8; 8];
        v[..4].copy_from_slice(&word.to_le_bytes());
        v[4..].copy_from_slice(&(words as u32).to_le_bytes());
        let value = crate::metal4::ring(&mut self.ring).push(&v, 16);
        let grid = MTLSize { width: words as usize, height: 1, depth: 1 };
        self.run_uav_kernel("doors_uav_words", None, &[(0, value), (1, buffer.gpu_address() + offset)], grid);
    }

    /// `ClearUnorderedAccessView*` on a texture view, or a typed buffer's texture-buffer view:
    /// all of it, or `rects` of it (in every slice).
    pub fn clear_texture_uav(&mut self, texture: &Texture, value: UavValue, rects: &[Rect]) {
        let t = texture.metal();
        let (kind, bytes) = value.for_format(t.pixelFormat());
        let prefix = match kind {
            Kind::Uint => "u",
            Kind::Sint => "i",
            _ => "f",
        };
        let (shape, grid) = match t.textureType() {
            MTLTextureType::Type1D => ("1d", (t.width(), 1, 1)),
            MTLTextureType::Type1DArray => ("1da", (t.width(), t.arrayLength(), 1)),
            MTLTextureType::Type2D => ("2d", (t.width(), t.height(), 1)),
            MTLTextureType::Type2DArray => ("2da", (t.width(), t.height(), t.arrayLength())),
            MTLTextureType::Type3D => ("3d", (t.width(), t.height(), t.depth())),
            MTLTextureType::TypeTextureBuffer => ("buf", (t.width(), 1, 1)),
            other => {
                crate::unsupported!("ClearUnorderedAccessView on a {other:?} view: skipped");
                return;
            }
        };
        crate::trace!("ClearUnorderedAccessView({shape} {:?}, {value:?})", t.pixelFormat());
        let name: &'static str = UAV_KERNELS.iter().find(|n| **n == format!("doors_uav_{prefix}_{shape}")).copied().expect("every kernel listed");
        let value = crate::metal4::ring(&mut self.ring).push(&bytes, 16);
        // Rectangles cover texels; a 1D array's second grid axis is its slices, and stays whole.
        let whole = Rect { left: 0, top: 0, right: i32::MAX, bottom: i32::MAX };
        for r in if rects.is_empty() { std::slice::from_ref(&whole) } else { rects } {
            let span = |lo: i32, hi: i32, size: usize| {
                let (lo, hi) = ((lo.max(0) as usize).min(size), (hi.max(0) as usize).min(size));
                (lo, hi.saturating_sub(lo))
            };
            let (x, width) = span(r.left, r.right, grid.0);
            let (y, height) = if shape == "1da" { (0, grid.1) } else { span(r.top, r.bottom, grid.1) };
            let origin = u64::from(x as u32) | (u64::from(y as u32) << 32);
            let origin = crate::metal4::ring(&mut self.ring).push(&origin.to_le_bytes(), 16);
            self.run_uav_kernel(name, Some(texture.resource_id()), &[(0, value), (1, origin)], MTLSize { width, height, depth: grid.2 });
        }
    }

    pub(crate) fn run_uav_kernel(&mut self, name: &'static str, texture: Option<u64>, buffers: &[(usize, u64)], grid: MTLSize) {
        if grid.width == 0 || grid.height == 0 || grid.depth == 0 {
            return;
        }
        let Some(library) = self.internal().map(|i| i.library.clone()) else {
            crate::unsupported!("ClearUnorderedAccessView: Doors' internal shaders failed to compile");
            return;
        };
        let Some((state, table)) = self.clears.uav_kernel(&library, name) else {
            crate::unsupported!("ClearUnorderedAccessView: no {name} kernel");
            return;
        };
        // SAFETY: a texture's resource ID and resident addresses (the ring, or the app's buffer).
        unsafe {
            if let Some(id) = texture {
                table.setTexture_atIndex(std::mem::transmute::<u64, MTLResourceID>(id), 0);
            }
            for &(slot, address) in buffers {
                table.setAddress_atIndex(address, slot);
            }
        }
        let app = self.pipeline.as_ref().map(|p| p.state.clone());
        self.compute();
        let enc = self.compute.clone().expect("just opened");
        enc.setArgumentTable(Some(&table));
        enc.setComputePipelineState(&state);
        let group = if grid.height > 1 { MTLSize { width: 8, height: 8, depth: 1 } } else { MTLSize { width: 64, height: 1, depth: 1 } };
        enc.dispatchThreads_threadsPerThreadgroup(grid, group);
        self.crumb(|| format!("ClearUnorderedAccessView ({name})"));
        // The game's bindings and pipeline are back for its next dispatch.
        enc.setArgumentTable(Some(&self.table));
        if let Some(app) = app {
            enc.setComputePipelineState(&app);
        }
        self.after_uav_clear();
    }

    /// D3D12 orders a UAV clear before later work with a UAV barrier the app issues, but that
    /// barrier maps to shader stages, and a fill runs as a blit: so the clear orders itself.
    pub(crate) fn after_uav_clear(&mut self) {
        let stages = MTLStages::Dispatch | MTLStages::Blit;
        if let Some(enc) = self.compute.as_deref() {
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(stages, stages, MTL4VisibilityOptions::Device);
        }
        self.barrier.add(stages, MTLStages::All);
    }
}

/// Every UAV clear kernel in [`SHADERS`].
const UAV_KERNELS: [&str; 18] = [
    "doors_uav_f_1d", "doors_uav_f_1da", "doors_uav_f_2d", "doors_uav_f_2da", "doors_uav_f_3d", "doors_uav_f_buf",
    "doors_uav_u_1d", "doors_uav_u_1da", "doors_uav_u_2d", "doors_uav_u_2da", "doors_uav_u_3d", "doors_uav_u_buf",
    "doors_uav_i_1d", "doors_uav_i_1da", "doors_uav_i_2d", "doors_uav_i_2da", "doors_uav_i_3d", "doors_uav_i_buf",
];

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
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

    fn texel<const N: usize>(t: &Texture, x: usize, y: usize, slice: usize) -> [u8; N] {
        let mut px = [0u8; N];
        let region = objc2_metal::MTLRegion {
            origin: objc2_metal::MTLOrigin { x, y, z: 0 },
            size: MTLSize { width: 1, height: 1, depth: 1 },
        };
        // SAFETY: one texel into a buffer of its size.
        unsafe {
            t.metal().getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                std::ptr::NonNull::from(&mut px).cast(),
                N,
                N,
                region,
                0,
                slice,
            )
        };
        px
    }

    #[test]
    fn uav_clears_fill_buffers_and_textures() {
        let Some(dev) = device() else { return };
        let buf = dev.buffer(4096, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { buf.map::<u32>() }.unwrap().fill(0xdead_beef);
        let uav = flags::ALLOW_UNORDERED_ACCESS;
        // R32_UINT 2D, R32G32B32A32_FLOAT 2D array of 3, R32_FLOAT 2D.
        let uint2d = dev.texture(&TextureDesc { flags: uav, mip_levels: 1, ..TextureDesc::tex2d(42, 33, 17) }, Storage::Shared).unwrap();
        let array = dev
            .texture(&TextureDesc { flags: uav, mip_levels: 1, depth_or_array_size: 3, ..TextureDesc::tex2d(2, 8, 8) }, Storage::Shared)
            .unwrap();
        let float2d = dev.texture(&TextureDesc { flags: uav, mip_levels: 1, ..TextureDesc::tex2d(41, 4, 4) }, Storage::Shared).unwrap();
        let half = dev.texture(&TextureDesc { flags: uav, mip_levels: 1, ..TextureDesc::tex2d(10, 4, 4) }, Storage::Shared).unwrap();
        let packed = dev.texture(&TextureDesc { flags: uav, mip_levels: 1, ..TextureDesc::tex2d(26, 4, 4) }, Storage::Shared).unwrap();
        let typed = dev.buffer(1024, Storage::Shared).unwrap();
        let (typed_view, _) = dev.typed_buffer_view(&typed, 42, 0, 256, true).unwrap();
        assert_eq!(array.metal().textureType(), MTLTextureType::Type2DArray);

        let mut list = dev.command_list().unwrap();
        list.clear_buffer_uav(&buf, 0, 1024, 0); // a fill
        list.clear_buffer_uav(&buf, 2048, 1024, 0x1234_5678); // the word kernel
        list.clear_texture_uav(&uint2d, UavValue::Uint([7, 0, 0, 0]), &[]);
        list.clear_texture_uav(&array, UavValue::Float([0.5, 1.0, 2.0, 4.0]), &[]);
        list.clear_texture_uav(&float2d, UavValue::Uint([1.5f32.to_bits(), 0, 0, 0]), &[]);
        list.clear_texture_uav(&typed_view, UavValue::Uint([9, 0, 0, 0]), &[]);
        // Two rectangles, one past the edge.
        let rect = |left, top, right, bottom| Rect { left, top, right, bottom };
        list.clear_texture_uav(&uint2d, UavValue::Uint([8, 0, 0, 0]), &[rect(2, 3, 4, 5), rect(30, 15, 99, 99)]);
        // Bits, not values, in narrow float formats: 0.5 in half floats, 11-bit 1.0 and 10-bit 2.0.
        list.clear_texture_uav(&half, UavValue::Uint([0x3800, 0xc000, 0, 0x3c00]), &[]);
        list.clear_texture_uav(&packed, UavValue::Uint([0x3c0, 0, 0x200, 0]), &[]);
        run(&dev, &mut list);

        // SAFETY: the GPU is done.
        let words = unsafe { buf.map::<u32>() }.unwrap();
        assert!(words[..256].iter().all(|&w| w == 0), "filled with zero");
        assert!(words[256..512].iter().all(|&w| w == 0xdead_beef), "between the two clears untouched");
        assert!(words[512..768].iter().all(|&w| w == 0x1234_5678), "word pattern");
        assert!(words[768..].iter().all(|&w| w == 0xdead_beef), "after them untouched");
        let word = |x, y| u32::from_le_bytes(texel::<4>(&uint2d, x, y, 0));
        assert_eq!([word(32, 14), word(2, 2), word(4, 3), word(1, 4), word(29, 16)], [7; 5], "outside the rectangles");
        assert_eq!([word(2, 3), word(3, 4), word(30, 15), word(32, 16)], [8; 4], "inside them, to the far corner");
        assert_eq!(texel::<8>(&half, 1, 1, 0), [0, 0x38, 0, 0xc0, 0, 0, 0, 0x3c], "half float bits");
        assert_eq!(u32::from_le_bytes(texel::<4>(&packed, 1, 1, 0)), 0x3c0 | (0x200 << 22), "R11G11B10 bits");
        let rgba: [u8; 16] = texel(&array, 3, 3, 2);
        let f = |i: usize| f32::from_le_bytes(rgba[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!([f(0), f(1), f(2), f(3)], [0.5, 1.0, 2.0, 4.0], "the last array slice");
        assert_eq!(f32::from_le_bytes(texel::<4>(&float2d, 1, 1, 0)), 1.5, "uint clears copy bits into 32-bit floats");
        // SAFETY: the GPU is done.
        assert!(unsafe { typed.map::<u32>() }.unwrap()[..256].iter().all(|&w| w == 9), "typed buffer view");
    }
}
