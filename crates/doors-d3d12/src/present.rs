//! Showing frames in a window: the Metal side of a DXGI swapchain.
//!
//! The window's `CAMetalLayer` comes from Wine's Mac driver. Each present draws the back buffer
//! into the layer's next drawable with a full-screen triangle, rather than copying it. That
//! takes any back-buffer format (RGBA8 included, which `CAMetalLayer` can't show directly),
//! handles sRGB, and scales when the window and the buffers differ in size. The present runs
//! on the D3D12 queue's own Metal queue, after the frame's work and in order with it.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Duration;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder,
    MTL4CommandQueue, MTL4RenderCommandEncoder, MTL4RenderPassDescriptor, MTL4VisibilityOptions, MTLDevice, MTLDrawable,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLRenderStages, MTLSharedEvent, MTLStages, MTLStoreAction, MTLTexture,
};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceExtendedLinearSRGB, kCGColorSpaceITUR_2020_sRGBGamma, kCGColorSpaceITUR_2100_PQ};
use objc2_quartz_core::{CAEDRMetadata, CAMetalDrawable, CAMetalLayer};

use crate::metal4::{Device, Error, Queue, Result};
use crate::resource::Texture;

/// The present shaders, compiled with Doors' other internal shaders.
pub(crate) const SHADERS: &str = r"
#include <metal_stdlib>
using namespace metal;

struct DoorsPresentOut { float4 pos [[position]]; float2 uv; };

vertex DoorsPresentOut doors_present_vs(uint vid [[vertex_id]]) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    DoorsPresentOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv;
    return o;
}

fragment float4 doors_present_fs(DoorsPresentOut in [[stage_in]], texture2d<float> src [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return src.sample(s, in.uv);
}
";

/// Frames that may be in flight before a present waits for the oldest.
const FRAMES: usize = 3;

/// The drawable format that shows a back buffer of this Metal format.
fn drawable_format(source: MTLPixelFormat) -> MTLPixelFormat {
    use MTLPixelFormat as P;
    match source {
        P::RGBA16Float => P::RGBA16Float,
        P::RGB10A2Unorm | P::BGR10A2Unorm => P::BGR10A2Unorm,
        P::RGBA8Unorm_sRGB | P::BGRA8Unorm_sRGB => P::BGRA8Unorm_sRGB,
        _ => P::BGRA8Unorm,
    }
}

/// `DXGI_COLOR_SPACE_TYPE`s a window can show.
pub mod color_space {
    /// sRGB; for floating-point buffers, DXGI takes this for [`SCRGB`].
    pub const SRGB: u32 = 0;
    /// Linear, with sRGB's primaries, 1 being 80 nits.
    pub const SCRGB: u32 = 1;
    pub const HDR10: u32 = 12;
    /// sRGB's curve with BT.2020 primaries.
    pub const BT2020: u32 = 17;
}

/// Whether games are told that the display does HDR, as Windows does with its HDR setting on:
/// `DOORS_HDR=1`.
pub fn hdr_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DOORS_HDR").is_ok_and(|v| v == "1"))
}

/// One window's presentation.
pub struct Presenter {
    layer: Retained<CAMetalLayer>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pipelines: HashMap<usize, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    allocators: Vec<Retained<ProtocolObject<dyn MTL4CommandAllocator>>>,
    buffer: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    /// Counts finished presents, so allocators are reused only once the GPU is done.
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    frame: u64,
    format: MTLPixelFormat,
    color_space: u32,
    /// The darkest and brightest nits of the content (`SetHDRMetaData`).
    nits: (f32, f32),
}

// SAFETY: a swapchain is presented from one thread at a time (DXGI's rule); the layer and Metal
// objects may be used from any thread.
unsafe impl Send for Presenter {}
unsafe impl Sync for Presenter {}

impl Presenter {
    /// Presentation into `layer` (a `CAMetalLayer *` from Wine's Mac driver) on `queue`, for
    /// back buffers in `source_format` of `width` x `height`.
    ///
    /// # Safety
    /// `layer` must be a live `CAMetalLayer`.
    pub unsafe fn new(device: &Device, queue: &Queue, layer: *mut c_void, source_format: MTLPixelFormat, width: u32, height: u32) -> Result<Self> {
        // SAFETY: see above.
        let layer: Retained<CAMetalLayer> = unsafe { Retained::retain(layer.cast()) }.ok_or(Error::Create("window layer"))?;
        let mtl = device.mtl();
        let library = device.internal_library().ok_or(Error::Create("Doors' internal shaders"))?;
        let format = drawable_format(source_format);
        layer.setDevice(Some(mtl));
        layer.setPixelFormat(format);
        layer.setFramebufferOnly(true);
        layer.setMaximumDrawableCount(3);
        queue.add_residency_set(&layer.residencySet());
        let desc = MTL4ArgumentTableDescriptor::new();
        desc.setMaxTextureBindCount(1);
        let table = mtl.newArgumentTableWithDescriptor_error(&desc).map_err(|e| Error::Metal {
            what: "argument table",
            message: e.localizedDescription().to_string(),
        })?;
        let allocators = (0..FRAMES)
            .map(|_| mtl.newCommandAllocator().ok_or(Error::Create("command allocator")))
            .collect::<Result<Vec<_>>>()?;
        let buffer = mtl.newCommandBuffer().ok_or(Error::Create("command buffer"))?;
        let done = mtl.newSharedEvent().ok_or(Error::Create("event"))?;
        let mut p = Self {
            layer,
            library,
            device: Retained::from(mtl),
            pipelines: HashMap::new(),
            table,
            allocators,
            buffer,
            done,
            frame: 0,
            format,
            color_space: color_space::SRGB,
            nits: (0.0, 1000.0),
        };
        p.set_colors();
        p.resize(width, height);
        Ok(p)
    }

    /// The back buffers have another format (`ResizeBuffers`).
    pub fn set_format(&mut self, source_format: MTLPixelFormat) {
        self.format = drawable_format(source_format);
        self.layer.setPixelFormat(self.format);
        self.set_colors();
    }

    /// `SetColorSpace1`: false if a window can't show it.
    pub fn set_color_space(&mut self, space: u32) -> bool {
        use color_space::*;
        if !matches!(space, SRGB | SCRGB | HDR10 | BT2020) {
            return false;
        }
        self.color_space = space;
        self.set_colors();
        true
    }

    /// `SetHDRMetaData`: the darkest and brightest nits of the content.
    pub fn set_hdr_metadata(&mut self, darkest: f32, brightest: f32) {
        self.nits = (darkest.max(0.0), if brightest > 0.0 { brightest } else { 1000.0 });
        self.set_colors();
    }

    /// Tells the layer what the pixels mean.
    fn set_colors(&self) {
        let float = self.format == MTLPixelFormat::RGBA16Float;
        // SAFETY: constants of CoreGraphics'.
        let (name, hdr) = unsafe {
            match self.color_space {
                color_space::HDR10 => (Some(kCGColorSpaceITUR_2100_PQ), true),
                color_space::BT2020 => (Some(kCGColorSpaceITUR_2020_sRGBGamma), false),
                // Without HDR, 1 is as white as the display's white is.
                _ if float => (Some(kCGColorSpaceExtendedLinearSRGB), self.color_space == color_space::SCRGB || hdr_on()),
                // Unmatched, as other windows' contents are.
                _ => (None, false),
            }
        };
        let space = name.and_then(|n| CGColorSpace::with_name(Some(n)));
        self.layer.setColorspace(space.as_deref());
        self.layer.setWantsExtendedDynamicRangeContent(hdr);
        let metadata = hdr.then(|| {
            // Nits of a value of 1: 80 in scRGB, and all of PQ's.
            let scale = if self.color_space == color_space::HDR10 { 10_000.0 } else { 80.0 };
            CAEDRMetadata::HDR10MetadataWithMinLuminance_maxLuminance_opticalOutputScale(self.nits.0, self.nits.1, scale)
        });
        self.layer.setEDRMetadata(metadata.as_deref());
    }

    /// The window size changed (`ResizeBuffers`).
    pub fn resize(&mut self, width: u32, height: u32) {
        self.layer.setDrawableSize(objc2_core_foundation::CGSize { width: f64::from(width.max(1)), height: f64::from(height.max(1)) });
    }

    /// `Present(SyncInterval)`: 0 shows the frame at once, more waits for the display.
    pub fn set_vsync(&self, on: bool) {
        self.layer.setDisplaySyncEnabled(on);
    }

    fn pipeline(&mut self) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        if let Some(p) = self.pipelines.get(&self.format.0) {
            return Ok(p.clone());
        }
        let f = |name: &str| self.library.newFunctionWithName(&NSString::from_str(name)).ok_or(Error::Create("present shader"));
        let pd = MTLRenderPipelineDescriptor::new();
        pd.setVertexFunction(Some(&*f("doors_present_vs")?));
        pd.setFragmentFunction(Some(&*f("doors_present_fs")?));
        // SAFETY: attachment 0 exists.
        unsafe { pd.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(self.format);
        let state = self.device.newRenderPipelineStateWithDescriptor_error(&pd).map_err(|e| Error::Metal {
            what: "present pipeline",
            message: e.localizedDescription().to_string(),
        })?;
        self.pipelines.insert(self.format.0, state.clone());
        Ok(state)
    }

    /// Draws `source` into the window on `queue`, after everything submitted to it so far.
    /// Returns the present's number, which [`Presenter::wait`] can wait for.
    pub fn present(&mut self, queue: &Queue, source: &Texture) -> Result<u64> {
        if crate::pass_stats::enabled() {
            crate::pass_stats::frame();
        }
        let pipeline = self.pipeline()?;
        let slot = (self.frame as usize) % FRAMES;
        // The allocator for this slot was last used FRAMES presents ago.
        if self.frame >= FRAMES as u64 {
            self.done.waitUntilSignaledValue_timeoutMS(self.frame + 1 - FRAMES as u64, 5000);
        }
        let behind = self.frame.saturating_sub(self.done.signaledValue());
        if behind > 2 {
            crate::unsupported!("debug: presents backed up: {behind} not done");
        }
        let asked = std::time::Instant::now();
        let drawable = self.layer.nextDrawable();
        let waited = asked.elapsed();
        if waited > std::time::Duration::from_millis(100) {
            crate::unsupported!("debug: nextDrawable took {} ms", waited.as_millis() / 100 * 100);
        }
        let Some(drawable) = drawable else {
            return Err(Error::Create("drawable (the window may be hidden)"));
        };
        let allocator = &self.allocators[slot];
        allocator.reset();
        self.buffer.beginCommandBufferWithAllocator(allocator);
        let pass = MTL4RenderPassDescriptor::new();
        // SAFETY: attachment 0 exists.
        let ca = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        let target = drawable.texture();
        ca.setTexture(Some(&target));
        ca.setLoadAction(MTLLoadAction::DontCare);
        ca.setStoreAction(MTLStoreAction::Store);
        let enc = self.buffer.renderCommandEncoderWithDescriptor(&pass).ok_or(Error::Create("present encoder"))?;
        // The frame's rendering, earlier on this queue, finishes before it's read.
        enc.barrierAfterQueueStages_beforeStages_visibilityOptions(MTLStages::All, MTLStages::Fragment, MTL4VisibilityOptions::Device);
        // SAFETY: a resident texture's resource ID.
        unsafe { self.table.setTexture_atIndex(source.metal().gpuResourceID(), 0) };
        enc.setArgumentTable_atStages(&self.table, MTLRenderStages::Fragment);
        enc.setRenderPipelineState(&pipeline);
        // SAFETY: three generated vertices.
        unsafe { enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        enc.endEncoding();
        self.buffer.endCommandBuffer();
        let drawable: &ProtocolObject<dyn MTLDrawable> = ProtocolObject::from_ref(&*drawable);
        self.frame += 1;
        queue.present(&self.buffer, drawable, &self.done, self.frame);
        Ok(self.frame)
    }

    /// Waits until present `n` is done on the GPU, or the timeout passes.
    pub fn wait(&self, n: u64, timeout: Duration) -> bool {
        self.done.waitUntilSignaledValue_timeoutMS(n, timeout.as_millis() as u64)
    }

    /// Presents finished so far.
    pub fn completed(&self) -> u64 {
        self.done.signaledValue()
    }
}

const _: Option<Arc<()>> = None;
const _: fn(&ProtocolObject<dyn CAMetalDrawable>) = |_| {};
const _: fn(&ProtocolObject<dyn MTL4CommandQueue>) = |_| {};
const _: fn(&ProtocolObject<dyn MTLTexture>) = |_| {};
const _: fn(&ProtocolObject<dyn MTL4CommandEncoder>) = |_| {};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{TextureDesc, flags};
    use crate::state::Storage;

    /// The whole present path on a layer outside any window (it still hands out drawables):
    /// pipeline, drawable, queue wait and signal, and completion, for RGBA8 back buffers, which
    /// a layer can't show directly.
    #[test]
    fn presents_rgba8_back_buffers() {
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let queue = dev.new_queue().unwrap();
        let layer = CAMetalLayer::new();
        let ptr = Retained::as_ptr(&layer) as *mut c_void;
        // SAFETY: a live layer.
        let mut p = unsafe { Presenter::new(&dev, &queue, ptr, MTLPixelFormat::RGBA8Unorm, 64, 64) }.unwrap();
        assert_eq!(layer.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
        let back = dev.texture(&TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 64, 64) }, Storage::Private).unwrap();
        let mut last = 0;
        for _ in 0..5 {
            last = p.present(&queue, &back).unwrap();
        }
        assert!(p.wait(last, Duration::from_secs(5)), "presents finish on the GPU");
        assert_eq!(p.completed(), 5);
        // HDR10, then scRGB in other buffers, then back.
        assert!(p.set_color_space(color_space::HDR10) && !p.set_color_space(5));
        assert!(layer.wantsExtendedDynamicRangeContent() && layer.colorspace().is_some());
        p.set_format(MTLPixelFormat::RGBA16Float);
        assert!(p.set_color_space(color_space::SCRGB));
        p.set_hdr_metadata(0.01, 800.0);
        let half = dev.texture(&TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(10, 64, 64) }, Storage::Private).unwrap();
        let last = p.present(&queue, &half).unwrap();
        assert!(p.wait(last, Duration::from_secs(5)));
        p.set_format(MTLPixelFormat::RGBA8Unorm);
        assert!(p.set_color_space(color_space::SRGB) && layer.colorspace().is_none() && !layer.wantsExtendedDynamicRangeContent());
    }
}
