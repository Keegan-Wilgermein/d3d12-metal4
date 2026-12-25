//! `ResourceBarrier` on Metal 4.
//!
//! Resources are hazard-untracked, so Metal orders nothing between encoders by itself. Each
//! D3D12 barrier becomes Metal stage barriers. The `StateBefore` state names the producing
//! stages and `StateAfter` the consuming ones. The next encoder to open waits on the queue for
//! them (`barrierAfterQueueStages`). When the producer may be in the encoder that's open now, an
//! intra-encoder barrier covers it there too.
//!
//! - A transition of one of the open render pass's attachments ends the pass: the next use
//!   (sampling a target just drawn) needs a new pass anyway. So does an aliasing barrier, a
//!   transition of a resource this layer can't identify, and one from UNORDERED_ACCESS to a
//!   state vertex work reads (a pass can't order its fragment work before its vertex work).
//! - An aliasing barrier ends the pass only if the memory coming into use may be its targets'
//!   (transient allocators alias resources between passes all frame long).
//! - Any other transition leaves the pass open: its producer ran in earlier encoders, so a
//!   queue barrier inside the pass orders the draws after it. Every split pass costs a
//!   tile-based GPU a store and a reload of its targets, and games transition resources mid-pass
//!   often (buffers uploaded for the next draws, textures from other passes).
//! - A UAV barrier ends a render pass whose pixel shaders may have written to memory: Apple GPUs
//!   can't wait for a pass's own pixel work inside it. Otherwise it stays inside the open encoder, unless that encoder started after other work
//!   with no queue barrier between. Then the producer may be in that earlier encoder, so the
//!   open one is ended and the next waits properly.
//! - Each command list starts with a full queue barrier, as D3D12 drivers order whole
//!   submissions. Consecutive render passes are ordered fragment to fragment, matching D3D12's
//!   in-order render-target writes across `OMSetRenderTargets`.

use objc2_metal::{MTL4CommandEncoder, MTL4VisibilityOptions, MTLStages};

use crate::metal4::CommandList;

/// The resource a transition names, as far as barriers care.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subject {
    /// Not known: treated as possibly an attachment of the open pass.
    Unknown,
    /// A buffer, never a render pass attachment.
    Buffer,
    /// A texture: its Metal object's address (views of it name it as `parentTexture`) and the
    /// D3D12 subresource index (`u32::MAX` for all of them).
    Texture(usize, u32),
}

/// The memory of the resource an aliasing barrier brings into use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aliased {
    /// Not known (no resource named): it may share the open pass's targets' memory.
    Unknown,
    /// Memory of its own (a committed resource): it shares nothing.
    Committed,
    /// Bytes `start..end` of the Metal heap at address `heap`.
    Placed { heap: usize, start: u64, end: u64 },
}

impl Aliased {
    /// Where a Metal resource lives, given its heap and its offset and size in it.
    pub fn of(heap: Option<usize>, offset: u64, size: u64) -> Self {
        match heap {
            Some(heap) => Aliased::Placed { heap, start: offset, end: offset + size },
            None => Aliased::Committed,
        }
    }
}

/// One `D3D12_RESOURCE_BARRIER`. Metal barriers are by stage; the resource only decides
/// whether an open render pass can stay open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Barrier {
    /// `D3D12_RESOURCE_BARRIER_TYPE_TRANSITION`, with `D3D12_RESOURCE_STATES` bits.
    Transition { before: u32, after: u32, subject: Subject },
    /// `D3D12_RESOURCE_BARRIER_TYPE_UAV`.
    Uav,
    /// `D3D12_RESOURCE_BARRIER_TYPE_ALIASING`, with the memory the resource coming into use
    /// takes.
    Aliasing { after: Aliased },
    /// An enhanced barrier (`Barrier`), with its `D3D12_BARRIER_SYNC` scopes as stages
    /// ([`sync_stages`]) and its accesses. Layouts mean nothing to Metal.
    Enhanced { after: MTLStages, before: MTLStages, from: u32, to: u32, subject: Subject },
}

/// The Metal stages a `D3D12_BARRIER_SYNC` scope covers.
pub fn sync_stages(sync: u32) -> MTLStages {
    let geometry = VERTEX_WORK;
    let mut s = MTLStages::empty();
    for (bits, stages) in [
        (0x1, MTLStages::All),
        (0x2, geometry | MTLStages::Fragment),                          // DRAW
        (0x4 | 0x8, geometry),                                          // INDEX_INPUT, VERTEX_SHADING
        (0x10 | 0x20 | 0x40, MTLStages::Fragment),                      // PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET
        (0x80 | 0x100, MTLStages::Dispatch),                            // COMPUTE_SHADING, RAYTRACING
        (0x200, MTLStages::Blit | MTLStages::Dispatch),                 // COPY (some copies are kernels)
        (0x400, MTLStages::Fragment | MTLStages::Blit),                 // RESOLVE
        (0x800, geometry | MTLStages::Dispatch),                        // EXECUTE_INDIRECT, PREDICATION
        (0x1000, geometry | MTLStages::Fragment | MTLStages::Dispatch), // ALL_SHADING
        (0x2000, geometry | MTLStages::Dispatch),                       // NON_PIXEL_SHADING
        (0x8000, MTLStages::Dispatch | MTLStages::Blit),                // CLEAR_UNORDERED_ACCESS_VIEW
        (0x4000 | 0x80_0000 | 0x100_0000, MTLStages::AccelerationStructure | MTLStages::Dispatch),
        (0x70_0000 | 0x8000_0000, MTLStages::All), // video; the end of a SPLIT barrier
    ] {
        if sync & bits != 0 {
            s |= stages;
        }
    }
    s
}

/// Where D3D12's geometry work runs: vertex shaders, and the object and mesh stages of mesh
/// pipelines (mesh shaders, and emulated geometry and tessellation).
const VERTEX_WORK: MTLStages = MTLStages(MTLStages::Vertex.0 | MTLStages::Object.0 | MTLStages::Mesh.0);

/// The Metal stages that access a resource in the given `D3D12_RESOURCE_STATES`.
pub fn stages(state: u32) -> MTLStages {
    let shaders = VERTEX_WORK | MTLStages::Fragment | MTLStages::Dispatch;
    if state == 0 {
        return MTLStages::All; // COMMON / PRESENT: anything may touch it
    }
    let mut s = MTLStages::empty();
    let mut known = 0u32;
    let mut has = |bits: u32, stages: MTLStages| {
        known |= bits;
        if state & bits != 0 {
            s |= stages;
        }
    };
    has(0x1, shaders); // VERTEX_AND_CONSTANT_BUFFER (CBVs reach every stage)
    has(0x2, VERTEX_WORK); // INDEX_BUFFER
    has(0x4, MTLStages::Fragment); // RENDER_TARGET
    let builds = crate::acceleration::build_stage();
    has(0x8, shaders | builds); // UNORDERED_ACCESS (scratch memory too)
    has(0x10 | 0x20, MTLStages::Fragment); // DEPTH_WRITE, DEPTH_READ
    has(0x40, VERTEX_WORK | MTLStages::Dispatch | builds); // NON_PIXEL_SHADER_RESOURCE
    has(0x80, MTLStages::Fragment); // PIXEL_SHADER_RESOURCE
    has(0x100, VERTEX_WORK | MTLStages::Dispatch); // STREAM_OUT
    has(0x200, VERTEX_WORK | MTLStages::Dispatch); // INDIRECT_ARGUMENT
    has(0x400 | 0x800, MTLStages::Blit); // COPY_DEST, COPY_SOURCE
    has(0x1000 | 0x2000, MTLStages::Fragment | MTLStages::Blit); // RESOLVE_DEST, RESOLVE_SOURCE
    has(0x40_0000, shaders | MTLStages::AccelerationStructure); // RAYTRACING_ACCELERATION_STRUCTURE
    if state & !known != 0 {
        // Shading-rate and video states: not mapped stage by stage yet.
        crate::unsupported!("resource state bits {:#x}: ordered against all stages", state & !known);
        s = MTLStages::All;
    }
    s
}

/// Barrier bookkeeping for one command list.
pub(crate) struct BarrierState {
    /// Stages the next encoder must wait for on the queue: (after, before).
    pending: Option<(MTLStages, MTLStages)>,
    /// The open encoder began after other work in this list with no queue barrier between.
    open_unsynced: bool,
    /// The last encoder opened was a render pass.
    last_was_render: bool,
}

impl Default for BarrierState {
    fn default() -> Self {
        // A new or reset list waits for everything submitted before it.
        Self { pending: Some((MTLStages::All, MTLStages::All)), open_unsynced: false, last_was_render: false }
    }
}

impl BarrierState {
    pub(crate) fn add(&mut self, after: MTLStages, before: MTLStages) {
        let (a, b) = self.pending.unwrap_or((MTLStages::empty(), MTLStages::empty()));
        self.pending = Some((a | after, b | before));
    }

    /// Call as each encoder is created: issues the queue barrier it owes.
    pub(crate) fn begin<E: MTL4CommandEncoder + objc2::Message>(&mut self, enc: &E, render: bool) {
        if render && self.last_was_render {
            self.add(MTLStages::Fragment, MTLStages::Fragment);
        }
        self.last_was_render = render;
        match self.pending.take() {
            Some((after, before)) => {
                enc.barrierAfterQueueStages_beforeStages_visibilityOptions(after, before, MTL4VisibilityOptions::Device);
                self.open_unsynced = false;
            }
            None => self.open_unsynced = true,
        }
    }

    /// After a pass that only cleared: whatever comes next may read what it wrote.
    pub(crate) fn after_clears(&mut self) {
        self.add(MTLStages::Fragment, MTLStages::All);
    }
}

impl CommandList {
    /// `ResourceBarrier`.
    pub fn resource_barrier(&mut self, barriers: &[Barrier]) {
        // Clears recorded before the barrier must happen before it.
        self.flush_clears();
        let builds = crate::acceleration::build_stage();
        let shaders = VERTEX_WORK | MTLStages::Fragment | MTLStages::Dispatch | builds;
        let (mut after, mut before, mut ends_pass, mut in_pass) = (MTLStages::empty(), MTLStages::empty(), false, false);
        // States vertex work reads; UNORDERED_ACCESS, the one a pass may itself have written.
        const VERTEX_READS: u32 = 0x1 | 0x2 | 0x40 | 0x100 | 0x200;
        const UAV: u32 = 0x8;
        for b in barriers {
            match *b {
                Barrier::Transition { before: from, after: to, subject } => {
                    if from == to {
                        continue;
                    }
                    after |= stages(from);
                    before |= stages(to);
                    let attached = match subject {
                        Subject::Unknown => true,
                        Subject::Buffer => false,
                        Subject::Texture(t, sub) => self.attached_subresource(t, sub),
                    };
                    if attached || (from & UAV != 0 && to & VERTEX_READS != 0) {
                        ends_pass = true;
                        if self.render.is_some() && !self.graphics.pass_dirty && crate::pass_stats::enabled() {
                            let kind = match subject {
                                Subject::Unknown => "unknown",
                                Subject::Buffer => "buffer",
                                Subject::Texture(..) if attached => "attached",
                                Subject::Texture(..) => "texture",
                            };
                            let sub = match subject {
                                Subject::Texture(_, s) if s != u32::MAX => format!(" sub {s}"),
                                Subject::Texture(..) => " all".to_owned(),
                                _ => String::new(),
                            };
                            crate::pass_stats::why(format!("{kind}{sub} {from:#x}->{to:#x}"));
                        }
                        if self.render.is_some() && crate::pass_stats::enabled() {
                            crate::pass_stats::ending_because(format!(
                                "{}{from:#x}->{to:#x}",
                                if self.graphics.pass_dirty { "dirty " } else { "" }
                            ));
                        }
                    }
                    in_pass |= from & UAV != 0;
                }
                Barrier::Uav => {
                    after |= shaders;
                    before |= shaders;
                    in_pass = true;
                }
                Barrier::Enhanced { after: a, before: b, from, to, subject } => {
                    // D3D12_BARRIER_ACCESS bits.
                    const TARGETS: u32 = 0x8 | 0x20 | 0x40;
                    const UAV_ACCESS: u32 = 0x10;
                    if a.is_empty() {
                        continue; // nothing earlier to wait for
                    }
                    after |= a;
                    before |= if b.is_empty() { MTLStages::All } else { b };
                    let attached = match subject {
                        // A global barrier: from drawing to anything else.
                        Subject::Unknown => from & TARGETS != 0,
                        Subject::Buffer => false,
                        Subject::Texture(t, sub) => self.attached_subresource(t, sub),
                    };
                    let stays_target = from & !TARGETS == 0 && to & !TARGETS == 0 && from != 0 && to != 0;
                    if (attached && !stays_target) || (from & UAV_ACCESS != 0 && b.intersects(VERTEX_WORK)) {
                        ends_pass = true;
                    }
                    in_pass |= from & UAV_ACCESS != 0 || from == 0;
                }
                Barrier::Aliasing { after: memory } => {
                    after |= MTLStages::All;
                    before |= MTLStages::All;
                    in_pass = true;
                    // Memory the open pass draws to can't be handed to another resource with the
                    // pass still storing its tiles there; any other memory can, mid-pass.
                    let overlaps = match memory {
                        Aliased::Unknown => true,
                        Aliased::Committed => false,
                        Aliased::Placed { heap, start, end } => self.attachments_overlap(heap, start, end),
                    };
                    if !overlaps {
                        continue;
                    }
                    ends_pass = true;
                    if self.render.is_some() && crate::pass_stats::enabled() {
                        let d = if self.graphics.pass_dirty { "dirty " } else { "" };
                        crate::pass_stats::why(format!("{d}aliasing"));
                        crate::pass_stats::ending_because(format!("{d}aliasing"));
                    }
                }
            }
        }
        if after.is_empty() {
            return;
        }
        crate::trace!("ResourceBarrier({} barrier(s)): {after:?} -> {before:?}", barriers.len());
        self.barrier.add(after, before);
        let unsynced = self.barrier.open_unsynced;
        // Inside a pass, work can wait for its vertex stages but not for its pixel shaders.
        if self.render.is_some() && !ends_pass && in_pass && self.graphics.pass_writes && !crate::log::skipped("passwrites") {
            ends_pass = true;
            if crate::pass_stats::enabled() {
                crate::pass_stats::why("pixel shader writes".to_owned());
                crate::pass_stats::ending_because("pixel shader writes".to_owned());
            }
        }
        if self.render.is_some() && ends_pass {
            self.end_render_pass();
            self.graphics.pass_dirty = true;
        } else if let Some(enc) = self.render.as_deref() {
            let raster = VERTEX_WORK | MTLStages::Fragment;
            // Draws after this wait for the producers in earlier encoders...
            let consumers = before & raster;
            if !consumers.is_empty() {
                enc.barrierAfterQueueStages_beforeStages_visibilityOptions(after, consumers, MTL4VisibilityOptions::Device);
            }
            // ...and for what this pass's own vertex work wrote, when the barrier covers that.
            if in_pass {
                enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(VERTEX_WORK, raster, MTL4VisibilityOptions::Device);
            }
        }
        // The compute encoder also carries copies (Metal 4 has no separate blit encoder), so its
        // barrier covers the dispatch and blit stages each side names.
        let work = MTLStages::Dispatch | MTLStages::Blit | builds;
        let (from, to) = (after & work, before & work);
        if self.compute_encoder().is_some() && unsynced {
            self.end_compute();
        } else if let (Some(enc), false) = (self.compute_encoder(), from.is_empty() || to.is_empty()) {
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(from, to, MTL4VisibilityOptions::Device);
        }
    }

    /// `ResourceBarrier` with one UAV barrier.
    pub fn uav_barrier(&mut self) {
        self.resource_barrier(&[Barrier::Uav]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A transition of a buffer, or of a texture the pass doesn't draw to, leaves the open
    /// render pass open (no store and reload of its targets); one of its own target, even
    /// through a view of it, ends it.
    #[test]
    fn only_transitions_of_the_passs_targets_end_it() {
        use crate::metal4::{Device, Error};
        use crate::resource::{TextureDesc, flags};
        use crate::state::Storage;
        use objc2_metal::{MTLPixelFormat, MTLTextureType};

        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let desc = TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 16, 16) };
        let rt = dev.texture(&desc, Storage::Private).unwrap();
        let view = rt.view(MTLPixelFormat::RGBA8Unorm, MTLTextureType::Type2D, 0..1, 0..1).unwrap();
        let other = dev.texture(&desc, Storage::Private).unwrap();
        let ptr = |t: &crate::resource::Texture| t.metal() as *const _ as *const () as usize;
        let mut list = dev.command_list().unwrap();
        list.set_render_targets(&[&view], None);
        assert!(list.ensure_pass());
        let open = |l: &crate::metal4::CommandList| l.render.is_some();
        list.resource_barrier(&[Barrier::Transition { before: 0x400, after: 0x1, subject: Subject::Buffer }]);
        assert!(open(&list), "a buffer upload's transition");
        list.resource_barrier(&[Barrier::Transition { before: 0x4, after: 0x80, subject: Subject::Texture(ptr(&other), u32::MAX) }]);
        assert!(open(&list), "another texture's transition");
        list.resource_barrier(&[Barrier::Transition { before: 0x8, after: 0x40, subject: Subject::Texture(ptr(&other), u32::MAX) }]);
        assert!(!open(&list), "UAV writes this pass may have made, read by vertex work");
        assert!(list.ensure_pass());
        list.resource_barrier(&[Barrier::Transition { before: 0x4, after: 0x80, subject: Subject::Texture(ptr(&rt), u32::MAX) }]);
        assert!(!open(&list), "the pass's own target, attached through a view");
        list.close();
    }

    /// An aliasing barrier ends the open pass only when the memory coming into use may be its
    /// targets'.
    #[test]
    fn aliasing_ends_a_pass_only_over_its_targets() {
        use crate::metal4::{Device, Error};
        use crate::resource::{TextureDesc, flags};
        use crate::state::Storage;

        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let desc = TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 64, 64) };
        let heap = dev.heap(4 << 20, Storage::Private).unwrap();
        let rt = heap.texture(0, &desc).unwrap();
        let elsewhere = heap.texture(2 << 20, &desc).unwrap();
        let mut list = dev.command_list().unwrap();
        list.set_render_targets(&[&rt], None);
        assert!(list.ensure_pass());
        let open = |l: &crate::metal4::CommandList| l.render.is_some();
        list.resource_barrier(&[Barrier::Aliasing { after: Aliased::Committed }]);
        assert!(open(&list), "a committed resource shares nothing");
        list.resource_barrier(&[Barrier::Aliasing { after: elsewhere.aliased() }]);
        assert!(open(&list), "other bytes of the heap");
        list.resource_barrier(&[Barrier::Aliasing { after: rt.aliased() }]);
        assert!(!open(&list), "the target's own bytes");
        assert!(list.ensure_pass());
        list.resource_barrier(&[Barrier::Aliasing { after: Aliased::Unknown }]);
        assert!(!open(&list), "unknown memory");
        list.close();
    }

    /// Draw into a render target, transition it to a shader resource, and sample it from a
    /// compute shader: the dispatch must see the draw, which only the barrier guarantees.
    #[test]
    fn a_dispatch_sees_a_draw_after_a_transition() {
        use std::time::Duration;

        use crate::graphics::{Blend, DepthStencil, GraphicsPipelineDesc, InputElement, Rasterizer, Rect, Viewport};
        use crate::metal4::{Device, Error};
        use crate::resource::{DescriptorHeap, DescriptorKind, TextureDesc, flags};
        use crate::shader::{self, Stage, convert_with};
        use crate::state::Storage;

        if !shader::available() {
            return;
        }
        let dev = match Device::new() {
            Ok(d) => d,
            Err(Error::NoDevice | Error::NoMetal4) => return,
            Err(e) => panic!("{e}"),
        };
        let gfx_rs = dev.root_signature(include_bytes!("../tests/shaders/tri.rs.bin")).unwrap();
        let vs = convert_with(include_bytes!("../tests/shaders/tri_vs.dxil"), "vs_main", Stage::Vertex, Some(&gfx_rs.converter)).unwrap();
        let ps = convert_with(include_bytes!("../tests/shaders/tri_ps.dxil"), "ps_main", Stage::Fragment, Some(&gfx_rs.converter)).unwrap();
        let element = |semantic: &str, format| InputElement {
            semantic: semantic.into(),
            semantic_index: 0,
            format,
            slot: 0,
            offset: crate::graphics::APPEND_ALIGNED,
            per_instance: false,
            step_rate: 0,
        };
        let draw = dev
            .graphics_pipeline(&GraphicsPipelineDesc {
                vs: &vs,
                geometry: None,
                ps: Some(&ps),
                input_layout: vec![element("POSITION", 16), element("COLOR", 2)],
                render_targets: vec![28],
                blend: vec![Blend::default()],
                depth_format: None,
                depth_stencil: DepthStencil::default(),
                sample_count: 1,
                topology_type: 3,
                view: false,
                rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
            })
            .unwrap();
        let cs_rs = dev.root_signature(include_bytes!("../tests/shaders/sample.rs.bin")).unwrap();
        let cs = convert_with(include_bytes!("../tests/shaders/sample.dxil"), "main", Stage::Compute, Some(&cs_rs.converter)).unwrap();
        let sample = dev.converted_compute_pipeline(&cs).unwrap();

        // A full-screen green triangle, into a GPU-only target as a game would have it.
        #[rustfmt::skip]
        let vertices: [f32; 18] = [
            -1.0, -1.0, 0.0, 1.0, 0.0, 1.0,
             3.0, -1.0, 0.0, 1.0, 0.0, 1.0,
            -1.0,  3.0, 0.0, 1.0, 0.0, 1.0,
        ];
        let vb = dev.buffer(size_of_val(&vertices), Storage::SharedWriteCombined).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { vb.map::<f32>() }.unwrap().copy_from_slice(&vertices);
        let rt = dev.texture(&TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 64, 64) }, Storage::Private).unwrap();
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
        views.set_texture(0, &rt, 0.0);
        let output = dev.buffer(64, Storage::Shared).unwrap();

        let mut list = dev.command_list().unwrap();
        list.set_render_targets(&[&rt], None);
        list.clear_render_target(&rt, [1.0, 0.0, 0.0, 1.0]);
        list.set_graphics_pipeline(&draw);
        list.set_graphics_root_signature(&gfx_rs);
        list.set_primitive_topology(4);
        list.set_vertex_buffer(0, vb.gpu_address(), 24);
        list.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }]);
        list.set_scissors(&[Rect { left: 0, top: 0, right: 64, bottom: 64 }]);
        list.draw(3, 1, 0, 0);
        list.resource_barrier(&[Barrier::Transition { before: 0x4, after: 0x40, subject: Subject::Unknown }]); // RT -> NON_PIXEL_SR
        list.set_pipeline(&sample);
        list.set_compute_root_signature(&cs_rs);
        list.set_root_argument_address(cs_rs.layout().offsets[0], output.gpu_address());
        list.set_root_argument_address(cs_rs.layout().offsets[1], views.gpu_address(0));
        list.dispatch([1, 1, 1], [1, 1, 1]);
        list.close();
        let fence = dev.fence(0).unwrap();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
        // SAFETY: the GPU is done.
        let got = unsafe { output.map::<[f32; 4]>() }.unwrap();
        assert_eq!(got[0], [0.0, 1.0, 0.0, 1.0], "the dispatch sampled the drawn green, not the red clear");
        assert_eq!(got[1], [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn states_map_to_the_stages_that_touch_them() {
        assert_eq!(stages(0x4), MTLStages::Fragment, "RENDER_TARGET");
        assert_eq!(stages(0x400), MTLStages::Blit, "COPY_DEST");
        // Whether shaders build acceleration structures too depends on what ran before.
        assert_eq!(stages(0x40 | 0x80) & !MTLStages::AccelerationStructure, VERTEX_WORK | MTLStages::Dispatch | MTLStages::Fragment);
        assert_eq!(stages(0), MTLStages::All, "COMMON");
        assert!(stages(0x0040_0000).contains(MTLStages::AccelerationStructure), "RAYTRACING_ACCELERATION_STRUCTURE");
        assert!(!stages(0x0040_0000).contains(MTLStages::Blit));
    }
}
