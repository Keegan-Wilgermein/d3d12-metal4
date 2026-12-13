//! `ExecuteIndirect` and command signatures.
//!
//! D3D12's indirect draw and dispatch arguments share Metal's layouts (`D3D12_DRAW_ARGUMENTS`
//! is `MTLDrawPrimitivesIndirectArguments`, and likewise for indexed draws and dispatches). So
//! a signature that only draws or dispatches, with no count buffer, runs straight from the app's
//! buffer: one Metal indirect call per command, no copies.
//!
//! Two things Metal can't do from a plain indirect call get a small Doors kernel first
//! ([`KERNEL`]), which runs on the GPU before the commands:
//! - a GPU count buffer: commands past the count get their vertex, index or thread-group counts
//!   zeroed, so they do nothing;
//! - per-command root constants and root CBV/SRV/UAV addresses: each command gets its own copy
//!   of the root arguments with those values patched in, bound before its draw.
//!
//! Vertex and index buffer views that change per command need Metal indirect command buffers.
//! They aren't done yet: such signatures are logged and their commands skipped.
//!
//! The kernel runs on a compute encoder, so a render pass open at that point is ended. In the
//! usual GPU-driven flow (cull, barrier, `ExecuteIndirect`) the barrier already closed it, so
//! nothing is split.

use objc2_metal::{
    MTL4ArgumentTable, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4RenderCommandEncoder, MTL4VisibilityOptions, MTLSize,
    MTLStages,
};

use crate::metal4::{Bind, Buffer, CommandList};

/// `D3D12_INDIRECT_ARGUMENT_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndirectArgument {
    Draw,
    DrawIndexed,
    Dispatch,
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT`. `root_offset` is the parameter's offset in the
    /// root layout ([`crate::shader::RootLayout::offsets`]).
    Constant { root_offset: u32, dest_offset: u32, count: u32 },
    /// `…_CONSTANT_BUFFER_VIEW`, `…_SHADER_RESOURCE_VIEW`, `…_UNORDERED_ACCESS_VIEW`: a GPU address.
    RootDescriptor { root_offset: u32 },
    VertexBufferView { slot: u32 },
    IndexBufferView,
    /// Ray tracing and mesh shader dispatches.
    Other,
}

/// `ID3D12CommandSignature`.
#[derive(Debug, Clone)]
pub struct CommandSignature {
    action: Action,
    /// `ByteStride`: bytes from one command to the next.
    stride: u32,
    /// Where the draw or dispatch arguments sit in each command.
    action_offset: u32,
    /// Per-command root argument patches: (offset in the command, offset in the root
    /// arguments, words).
    patches: Vec<[u32; 3]>,
    /// Why the commands can't run yet, if they can't.
    unsupported: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Draw,
    DrawIndexed,
    Dispatch,
}

impl Action {
    fn words(self) -> u32 {
        match self {
            Action::Draw => 4,
            Action::DrawIndexed => 5,
            Action::Dispatch => 3,
        }
    }

    /// The leading count fields that, zeroed, make the command do nothing.
    fn zero_words(self) -> u32 {
        match self {
            Action::Draw | Action::DrawIndexed => 2, // vertex/index count, instance count
            Action::Dispatch => 3,
        }
    }
}

/// `D3D12_INDIRECT_ARGUMENT_TYPE_*` sizes in a command.
fn size(arg: &IndirectArgument) -> u32 {
    match *arg {
        IndirectArgument::Draw => 16,
        IndirectArgument::DrawIndexed => 20,
        IndirectArgument::Dispatch => 12,
        IndirectArgument::Constant { count, .. } => 4 * count,
        IndirectArgument::RootDescriptor { .. } => 8,
        IndirectArgument::VertexBufferView { .. } | IndirectArgument::IndexBufferView => 16,
        IndirectArgument::Other => 0,
    }
}

impl CommandSignature {
    /// `CreateCommandSignature`. Errors only where D3D12 would (no draw or dispatch, or one
    /// that isn't last); what Doors can't run yet is reported at `ExecuteIndirect` instead,
    /// so games still get their signature.
    pub fn new(arguments: &[IndirectArgument], stride: u32) -> Result<Self, &'static str> {
        let mut offset = 0;
        let mut patches = Vec::new();
        let mut unsupported = None;
        let mut action = None;
        for (i, arg) in arguments.iter().enumerate() {
            let is_last = i + 1 == arguments.len();
            match *arg {
                IndirectArgument::Draw | IndirectArgument::DrawIndexed | IndirectArgument::Dispatch if !is_last => {
                    return Err("the draw or dispatch must be the last indirect argument");
                }
                IndirectArgument::Draw => action = Some((Action::Draw, offset)),
                IndirectArgument::DrawIndexed => action = Some((Action::DrawIndexed, offset)),
                IndirectArgument::Dispatch => action = Some((Action::Dispatch, offset)),
                IndirectArgument::Constant { root_offset, dest_offset, count } => {
                    patches.push([offset, root_offset + 4 * dest_offset, count]);
                }
                IndirectArgument::RootDescriptor { root_offset } => patches.push([offset, root_offset, 2]),
                IndirectArgument::VertexBufferView { .. } | IndirectArgument::IndexBufferView => {
                    unsupported = Some("ExecuteIndirect with per-command vertex or index buffer views");
                }
                IndirectArgument::Other => unsupported = Some("ExecuteIndirect of rays or mesh dispatches"),
            }
            offset += size(arg);
        }
        let Some((action, action_offset)) = action else { return Err("a command signature needs a draw or dispatch") };
        if stride < offset || !stride.is_multiple_of(4) {
            return Err("command signature stride smaller than its arguments or unaligned");
        }
        if patches.len() > 8 {
            unsupported = Some("ExecuteIndirect changing more than 8 root arguments per command");
        }
        Ok(Self { action, stride, action_offset, patches, unsupported })
    }
}

/// Argument-table slots the kernel uses: past everything converted shaders bind (0–2, 4–5,
/// vertex buffers from 6), so a game's bindings are never disturbed.
const KERNEL_SLOTS: usize = 24;
/// Bytes per prepared command; also its alignment.
const PREPARED_STRIDE: u64 = 32;

/// Doors' own MSL kernel: one thread per command.
pub(crate) const KERNEL: &str = r"
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint max_count;
    uint stride_words;     // between commands
    uint action_word;      // where the draw/dispatch arguments start in a command
    uint action_words;
    uint zero_words;       // counts zeroed past the GPU count
    uint has_count;
    uint root_words;       // root arguments per command (0: none patched)
    uint root_stride_words;
    uint patch_count;
    uint count_mode;       // 0: count buffer as a count; 1: a predicate, run if non-zero; 2: run if zero
    uint pad[2];
    uint4 patches[8];      // x: word in the command, y: word in the root arguments, z: words
};

kernel void doors_indirect(
    device const uint *commands [[buffer(24)]],
    device const uint *count [[buffer(25)]],
    device const uint *root [[buffer(26)]],
    device uint *prepared [[buffer(27)]],
    device uint *roots_out [[buffer(28)]],
    constant Params &p [[buffer(29)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.max_count) return;
    uint n = p.has_count ? min(count[0], p.max_count) : p.max_count;
    if (p.count_mode != 0) {
        // SetPredication: a 64-bit predicate decides whether every command runs.
        bool zero = (count[0] | count[1]) == 0;
        n = (p.count_mode == 1) != zero ? p.max_count : 0;
    }
    device const uint *cmd = commands + i * p.stride_words;
    device uint *out = prepared + i * 8;
    for (uint w = 0; w < p.action_words; w++) out[w] = cmd[p.action_word + w];
    if (i >= n) {
        for (uint w = 0; w < p.zero_words; w++) out[w] = 0;
    }
    if (p.root_words != 0) {
        device uint *r = roots_out + i * p.root_stride_words;
        for (uint w = 0; w < p.root_words; w++) r[w] = root[w];
        for (uint k = 0; k < p.patch_count; k++) {
            uint4 q = p.patches[k];
            for (uint w = 0; w < q.z; w++) r[q.y + w] = cmd[q.x + w];
        }
    }
}
";

/// Mirrors the kernel's `Params`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    max_count: u32,
    stride_words: u32,
    action_word: u32,
    action_words: u32,
    zero_words: u32,
    has_count: u32,
    root_words: u32,
    root_stride_words: u32,
    patch_count: u32,
    count_mode: u32,
    pad: [u32; 2],
    patches: [[u32; 4]; 8],
}

impl Params {
    fn bytes(&self) -> &[u8] {
        // SAFETY: plain `repr(C)` integers with no padding bytes.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

impl CommandList {
    /// `ExecuteIndirect`: up to `max_count` commands from `arguments` at `offset`, or as many as
    /// the GPU-written count at `count` says, if given.
    pub fn execute_indirect(
        &mut self,
        signature: &CommandSignature,
        max_count: u32,
        arguments: &Buffer,
        offset: u64,
        count: Option<(&Buffer, u64)>,
    ) {
        // ExecuteIndirect is predicated like any draw; a count buffer and a predicate together
        // are rare enough that the count wins.
        let count = match (count, self.predicate) {
            (Some((b, at)), _) => Some((b.gpu_address() + at, 0)),
            (None, Some(p)) => Some(p),
            (None, None) => None,
        };
        self.execute_indirect_at(signature, max_count, arguments.gpu_address() + offset, count);
    }

    /// [`CommandList::execute_indirect`] from GPU addresses: `count` is the count buffer (mode 0)
    /// or a predicate (modes 1 and 2).
    pub(crate) fn execute_indirect_at(&mut self, signature: &CommandSignature, max_count: u32, arguments: u64, count: Option<(u64, u32)>) {
        if let Some(why) = signature.unsupported {
            crate::unsupported!("{why}: commands skipped");
            return;
        }
        if max_count == 0 {
            return;
        }
        let kind = if signature.action == Action::Dispatch { "indirect-dispatch" } else { "indirect-draw" };
        if crate::log::skipped("indirect") || crate::log::skipped(kind) || (count.is_some() && crate::log::skipped("indirect-count")) {
            return;
        }
        if signature.action != Action::Dispatch && self.graphics.pipeline.as_ref().is_some_and(|p| p.geometry.is_some()) {
            crate::unsupported!("ExecuteIndirect draws through a geometry shader pipeline: skipped");
            return;
        }
        crate::trace!(
            "ExecuteIndirect({:?} x{max_count}, count buffer {}, stride {}, action at {}, {} patches)",
            signature.action,
            count.is_some(),
            signature.stride,
            signature.action_offset,
            signature.patches.len(),
        );
        let bind = if signature.action == Action::Dispatch { Bind::Compute } else { Bind::Graphics };
        let n = max_count as u64;

        // Where each command's Metal arguments are, and its own root arguments if patched.
        let (mut commands, mut command_stride) = (arguments + u64::from(signature.action_offset), u64::from(signature.stride));
        let mut roots = None;
        if count.is_some() || !signature.patches.is_empty() {
            let (root, root_len) = match self.current_root_arguments(bind) {
                Some(r) => r,
                None if signature.patches.is_empty() => (0, 0),
                None => {
                    crate::invalid!("ExecuteIndirect changing root arguments with no root signature set");
                    return;
                }
            };
            let prepared = crate::metal4::ring(&mut self.ring).alloc((n * PREPARED_STRIDE) as usize, 256);
            let root_stride = (root_len as u64).next_multiple_of(64);
            let roots_out = if signature.patches.is_empty() { 0 } else { crate::metal4::ring(&mut self.ring).alloc((n * root_stride) as usize, 64) };
            let mut p = Params {
                max_count,
                stride_words: signature.stride / 4,
                action_word: signature.action_offset / 4,
                action_words: signature.action.words(),
                zero_words: signature.action.zero_words(),
                has_count: u32::from(count.is_some_and(|c| c.1 == 0)),
                count_mode: count.map_or(0, |c| c.1),
                root_words: if signature.patches.is_empty() { 0 } else { root_len as u32 / 4 },
                root_stride_words: (root_stride / 4) as u32,
                patch_count: signature.patches.len() as u32,
                ..Params::default()
            };
            for (dst, [at, to, words]) in p.patches.iter_mut().zip(&signature.patches) {
                *dst = [at / 4, to / 4, *words, 0];
            }
            let params = crate::metal4::ring(&mut self.ring).push(p.bytes(), 16);
            if self.render.is_some() {
                crate::trace!("ExecuteIndirect preparation ends the open render pass");
                self.end_render_pass();
                self.graphics.pass_dirty = true;
            }
            let count_address = count.map_or(params, |c| c.0);
            for (slot, address) in [arguments, count_address, if root == 0 { params } else { root }, prepared, if roots_out == 0 { prepared } else { roots_out }, params]
                .into_iter()
                .enumerate()
            {
                self.set_root_address(KERNEL_SLOTS + slot, address);
            }
            let Some(kernel) = self.internal().map(|i| i.indirect.state.clone()) else { return };
            let app = self.pipeline.as_ref().map(|p| p.state.clone());
            // The kernel reads counts, predicates and arguments the GPU wrote earlier (copies,
            // query resolves, culling dispatches). The app's barrier before them was paid by the
            // first encoder after it, which may not be this one, so this one waits on its own.
            let fresh = self.compute_encoder().is_none();
            if fresh {
                self.barrier.add(MTLStages::Blit | MTLStages::Dispatch, MTLStages::Dispatch);
            }
            let enc = self.compute();
            if !fresh {
                enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Blit | MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    MTL4VisibilityOptions::Device,
                );
            }
            enc.setComputePipelineState(&kernel);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: max_count as usize, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 },
            );
            if let Some(app) = app {
                enc.setComputePipelineState(&app);
            }
            // The commands read what the kernel wrote: in this encoder for dispatches, in the
            // render pass that opens next for draws.
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
            let (action, patches, counted) = (signature.action, signature.patches.len(), count.is_some());
            self.crumb(|| format!("ExecuteIndirect preparation ({action:?} x{max_count}, count buffer {counted}, {patches} patches)"));
            self.barrier.add(MTLStages::Dispatch, MTLStages::Vertex | MTLStages::Fragment);
            (commands, command_stride) = (prepared, PREPARED_STRIDE);
            if roots_out != 0 {
                roots = Some((roots_out, root_stride));
            }
        }

        match signature.action {
            Action::Dispatch => self.indirect_dispatches(n, commands, command_stride, roots),
            draw => self.indirect_draws(draw == Action::DrawIndexed, n, commands, command_stride, roots),
        }
        if self.crumbs.is_some() {
            let label = if signature.action == Action::Dispatch {
                self.pipeline.as_ref().and_then(|p| p.label.clone())
            } else {
                self.graphics.pipeline.as_ref().and_then(|p| p.label.clone())
            };
            let action = signature.action;
            self.crumb(|| format!("ExecuteIndirect({action:?} x{max_count}, count buffer {}) of {}", count.is_some(), label.as_deref().unwrap_or("?")));
        }
    }

    /// `SetPredication`: from here on, draws, dispatches and `ExecuteIndirect` run only if the
    /// 64-bit value at `target` is non-zero (`skip_if_zero`, D3D12_PREDICATION_OP_EQUAL_ZERO) or
    /// zero (NOT_EQUAL_ZERO). `None` turns it off.
    pub fn set_predication(&mut self, target: Option<(&Buffer, u64)>, skip_if_zero: bool) {
        self.predicate = target.map(|(b, at)| (b.gpu_address() + at, if skip_if_zero { 1 } else { 2 }));
    }

    /// A draw or dispatch under `SetPredication`, as one indirect command whose counts the
    /// kernel zeroes when the predicate says so. False when there's no predicate (or the
    /// pipeline can't draw indirectly), and the caller goes ahead directly.
    pub(crate) fn predicated(&mut self, action: IndirectArgument, args: &[u32]) -> bool {
        let Some(predicate) = self.predicate else { return false };
        if action != IndirectArgument::Dispatch && self.graphics.pipeline.as_ref().is_some_and(|p| p.geometry.is_some()) {
            crate::unsupported!("predicated draw through a geometry shader pipeline: drawn regardless");
            return false;
        }
        let Ok(signature) = CommandSignature::new(&[action], (args.len() * 4) as u32) else { return false };
        // SAFETY: plain u32s.
        let bytes = unsafe { std::slice::from_raw_parts(args.as_ptr().cast::<u8>(), args.len() * 4) };
        let at = crate::metal4::ring(&mut self.ring).push(bytes, 16);
        self.execute_indirect_at(&signature, 1, at, Some(predicate));
        true
    }

    fn indirect_dispatches(&mut self, n: u64, commands: u64, stride: u64, roots: Option<(u64, u64)>) {
        let Some(group) = self.pipeline.as_ref().map(|p| p.threadgroup) else {
            crate::invalid!("ExecuteIndirect dispatch with no compute pipeline set");
            return;
        };
        let Some([x, y, z]) = group else {
            crate::unsupported!("ExecuteIndirect dispatch of a pipeline with unknown [numthreads]");
            return;
        };
        let group = MTLSize { width: x as usize, height: y as usize, depth: z as usize };
        // The current root arguments, bound whether or not they changed: preparing the commands
        // may have snapshotted them already, which would make a dirty-only flush skip them.
        if roots.is_none()
            && let Some((address, _)) = self.current_root_arguments(Bind::Compute)
        {
            self.set_root_address(crate::shader::TOP_LEVEL_SLOT, address);
        }
        for i in 0..n {
            if let Some((at, s)) = roots {
                self.set_root_address(crate::shader::TOP_LEVEL_SLOT, at + i * s);
            }
            // SAFETY: the address is inside the app's argument buffer or the resident ring.
            unsafe { self.compute().dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(commands + i * stride, group) };
        }
        // Later dispatches see the root arguments as the app last set them.
        if roots.is_some()
            && let Some((at, _)) = self.current_root_arguments(Bind::Compute)
        {
            self.set_root_address(crate::shader::TOP_LEVEL_SLOT, at);
        }
    }

    fn indirect_draws(&mut self, indexed: bool, n: u64, commands: u64, stride: u64, roots: Option<(u64, u64)>) {
        let index = self.index;
        if indexed && index.is_none() {
            crate::invalid!("ExecuteIndirect indexed draws with no index buffer");
            return;
        }
        if !self.ensure_pass() {
            return;
        }
        self.restore_vertex_slots();
        // As for dispatches: bound whether or not they changed since the last snapshot.
        if roots.is_none()
            && let Some((address, _)) = self.current_root_arguments(Bind::Graphics)
        {
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { self.render_table.setAddress_atIndex(address, crate::shader::TOP_LEVEL_SLOT) };
        }
        // Converted vertex shaders that read draw parameters take them from the command itself,
        // with the index type beside it (`IRRuntimeDrawIndexedPrimitives`, indirect form).
        let uniforms = self.draw_params.then(|| {
            let ty: u16 = match index {
                Some((_, _, t)) if indexed => t.0 as u16 + 1,
                _ => 0,
            };
            crate::metal4::ring(&mut self.ring).push(&ty.to_le_bytes(), 16)
        });
        let primitive = self.primitive;
        // Everything the loop needs, held locally: it runs per command, and going back through
        // `self` each time measurably costs more than the Metal call itself.
        let enc = self.render.clone().expect("ensure_pass opened one");
        let table = self.render_table.clone();
        let index = index.filter(|_| indexed);
        let draw = |command: u64| {
            // SAFETY: ring and app addresses are resident; D3D12 makes the app keep its own alive.
            unsafe {
                match index {
                    Some((address, len, ty)) => {
                        enc.drawIndexedPrimitives_indexType_indexBuffer_indexBufferLength_indirectBuffer(primitive, ty, address, len, command)
                    }
                    None => enc.drawPrimitives_indirectBuffer(primitive, command),
                }
            }
        };
        // The common case on its own: with nothing to bind per command this loop measures as
        // fast as Metal's own indirect draws; sharing it with the binding branches tripled it.
        if roots.is_none() && uniforms.is_none() {
            for i in 0..n {
                draw(commands + i * stride);
            }
            return;
        }
        for i in 0..n {
            let command = commands + i * stride;
            // SAFETY: ring and app addresses are resident; D3D12 makes the app keep its own alive.
            unsafe {
                if let Some((at, s)) = roots {
                    table.setAddress_atIndex(at + i * s, crate::shader::TOP_LEVEL_SLOT);
                }
                if let Some(u) = uniforms {
                    table.setAddress_atIndex(command, 4);
                    table.setAddress_atIndex(u, 5);
                }
            }
            draw(command);
        }
        if roots.is_some()
            && let Some((at, _)) = self.current_root_arguments(Bind::Graphics)
        {
            // SAFETY: the snapshot lives in this list's resident ring.
            unsafe { self.render_table.setAddress_atIndex(at, crate::shader::TOP_LEVEL_SLOT) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use crate::metal4::{Device, Error};
    use crate::resource::{DescriptorHeap, DescriptorKind};
    use crate::shader::{self, Stage, convert_with};
    use crate::state::Storage;

    fn device() -> Option<Device> {
        if !shader::available() {
            return None;
        }
        match Device::new() {
            Ok(d) => Some(d),
            Err(Error::NoDevice | Error::NoMetal4) => None,
            Err(e) => panic!("{e}"),
        }
    }

    fn words(dev: &Device, data: &[u32]) -> Buffer {
        let b = dev.buffer(data.len() * 4, Storage::SharedWriteCombined).unwrap();
        // SAFETY: the GPU isn't using it yet.
        unsafe { b.map::<u32>() }.unwrap().copy_from_slice(data);
        b
    }

    /// Three dispatch commands, each with its own root constants and output buffer (a root UAV
    /// patched per command), and a GPU count of 2: the third must not run.
    #[test]
    fn indirect_dispatches_patch_root_arguments_and_obey_the_count() {
        let Some(dev) = device() else { return };
        let rs = dev.root_signature(include_bytes!("../tests/shaders/affine.rs.bin")).unwrap();
        let cs = convert_with(include_bytes!("../tests/shaders/affine.dxil"), "main", Stage::Compute, Some(&rs.converter)).unwrap();
        let pipeline = dev.converted_compute_pipeline(&cs).unwrap();
        let offsets = rs.layout().offsets.clone();
        let n = 128usize;
        let input = dev.buffer(n * 4, Storage::Shared).unwrap();
        // SAFETY: the GPU isn't using it yet.
        for (i, v) in unsafe { input.map::<f32>() }.unwrap().iter_mut().enumerate() {
            *v = i as f32;
        }
        let views = DescriptorHeap::new(&dev, DescriptorKind::CbvSrvUav, 1).unwrap();
        views.set_buffer(0, input.gpu_address(), (n * 4) as u64);
        let outputs: Vec<Buffer> = (0..3).map(|_| dev.buffer(n * 4, Storage::Shared).unwrap()).collect();

        let sig = CommandSignature::new(
            &[
                IndirectArgument::Constant { root_offset: offsets[0], dest_offset: 0, count: 2 },
                IndirectArgument::RootDescriptor { root_offset: offsets[1] },
                IndirectArgument::Dispatch,
            ],
            28,
        )
        .unwrap();
        let mut commands = Vec::new();
        for (k, out) in outputs.iter().enumerate() {
            let a = out.gpu_address();
            commands.extend([(k as f32 + 2.0).to_bits(), (k as f32 * 100.0).to_bits(), a as u32, (a >> 32) as u32]);
            commands.extend([(n / 64) as u32, 1, 1]);
        }
        let args = words(&dev, &commands);
        let count = words(&dev, &[0, 2]);

        let mut list = dev.command_list().unwrap();
        list.set_pipeline(&pipeline);
        list.set_compute_root_signature(&rs);
        list.set_root_argument_address(offsets[2], views.gpu_address(0));
        list.execute_indirect(&sig, 3, &args, 0, Some((&count, 4)));
        list.close();
        let fence = dev.fence(0).unwrap();
        dev.execute(&[&list]);
        dev.signal(&fence, 1);
        assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");

        for (k, out) in outputs.iter().enumerate() {
            // SAFETY: the GPU is done.
            let got = unsafe { out.map::<f32>() }.unwrap();
            for (i, &v) in got.iter().enumerate() {
                let want = if k < 2 { i as f32 * (k as f32 + 2.0) + k as f32 * 100.0 } else { 0.0 };
                assert_eq!(v, want, "command {k}, element {i}");
            }
        }
    }

    /// Two indirect draws of the SV_InstanceID shader: the second draws two instances, and
    /// instance 1 paints red. A GPU count of 1 must stop it; without the count it runs.
    #[test]
    fn indirect_draws_obey_the_count() {
        use crate::graphics::{Blend, DepthStencil, GraphicsPipelineDesc, Rasterizer, Rect, Viewport};
        use crate::resource::{TextureDesc, flags};
        use objc2_metal::{MTLOrigin, MTLRegion, MTLTexture};

        let Some(dev) = device() else { return };
        let rs = dev.root_signature(include_bytes!("../tests/shaders/tri.rs.bin")).unwrap();
        let vs = convert_with(include_bytes!("../tests/shaders/vid_vs.dxil"), "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
        let ps = convert_with(include_bytes!("../tests/shaders/vid_ps.dxil"), "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        let pipeline = dev
            .graphics_pipeline(&GraphicsPipelineDesc {
                vs: &vs,
                geometry: None,
                ps: Some(&ps),
                input_layout: vec![],
                render_targets: vec![28],
                blend: vec![Blend::default()],
                depth_format: None,
                depth_stencil: DepthStencil::default(),
                sample_count: 1,
                topology_type: 3,
                rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
            })
            .unwrap();
        let sig = CommandSignature::new(&[IndirectArgument::Draw], 16).unwrap();
        let args = words(&dev, &[3, 1, 0, 0, 3, 2, 0, 0]);
        let count = words(&dev, &[1]);
        for use_count in [true, false] {
            let rt = dev.texture(&TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 16, 16) }, Storage::Shared).unwrap();
            let mut list = dev.command_list().unwrap();
            list.set_render_targets(&[&rt], None);
            list.clear_render_target(&rt, [0.0, 0.0, 1.0, 1.0]);
            list.set_graphics_pipeline(&pipeline);
            list.set_graphics_root_signature(&rs);
            list.set_primitive_topology(4);
            list.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]);
            list.set_scissors(&[Rect { left: 0, top: 0, right: 16, bottom: 16 }]);
            list.execute_indirect(&sig, 2, &args, 0, use_count.then_some((&count, 0)));
            list.close();
            let fence = dev.fence(0).unwrap();
            dev.execute(&[&list]);
            dev.signal(&fence, 1);
            assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
            let mut px = [0u8; 4];
            let region = MTLRegion { origin: MTLOrigin { x: 8, y: 8, z: 0 }, size: objc2_metal::MTLSize { width: 1, height: 1, depth: 1 } };
            // SAFETY: one pixel into four bytes.
            unsafe { rt.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::from(&mut px).cast(), 4, region, 0) };
            let want = if use_count { [0, 255, 0, 255] } else { [255, 0, 0, 255] };
            assert_eq!(px, want, "count buffer {use_count}");
        }
    }

    /// SetPredication: a draw runs only when the 64-bit predicate says so (a value whose low
    /// word is zero still counts as non-zero), and normally again once predication is off.
    #[test]
    fn predication_skips_draws_on_the_gpu() {
        use crate::graphics::{Blend, DepthStencil, GraphicsPipelineDesc, Rasterizer, Rect, Viewport};
        use crate::resource::{TextureDesc, flags};
        use objc2_metal::{MTLOrigin, MTLRegion, MTLTexture};

        let Some(dev) = device() else { return };
        let rs = dev.root_signature(include_bytes!("../tests/shaders/tri.rs.bin")).unwrap();
        let vs = convert_with(include_bytes!("../tests/shaders/vid_vs.dxil"), "vs_main", Stage::Vertex, Some(&rs.converter)).unwrap();
        let ps = convert_with(include_bytes!("../tests/shaders/vid_ps.dxil"), "ps_main", Stage::Fragment, Some(&rs.converter)).unwrap();
        let pipeline = dev
            .graphics_pipeline(&GraphicsPipelineDesc {
                vs: &vs,
                geometry: None,
                ps: Some(&ps),
                input_layout: vec![],
                render_targets: vec![28],
                blend: vec![Blend::default()],
                depth_format: None,
                depth_stencil: DepthStencil::default(),
                sample_count: 1,
                topology_type: 3,
                rasterizer: Rasterizer { cull: 1, ..Rasterizer::default() },
            })
            .unwrap();
        // 64-bit predicates: 0, 5, and 1 << 40.
        let values = words(&dev, &[0, 0, 5, 0, 0, 256]);
        let green = [0, 255, 0, 255];
        let blue = [0, 0, 255, 255];
        // (predicate offset, skip if zero, expected): None = predication off.
        let cases: [(Option<u64>, bool, [u8; 4]); 6] = [
            (Some(0), true, [255, 0, 0, 255]),
            (Some(8), true, green),
            (Some(16), true, green),
            (Some(0), false, green),
            (Some(8), false, blue),
            (None, true, green),
        ];
        for (at, skip_if_zero, want) in cases {
            let rt = dev.texture(&TextureDesc { flags: flags::ALLOW_RENDER_TARGET, ..TextureDesc::tex2d(28, 16, 16) }, Storage::Shared).unwrap();
            let mut list = dev.command_list().unwrap();
            list.set_render_targets(&[&rt], None);
            list.clear_render_target(&rt, [0.0, 0.0, 1.0, 1.0]);
            list.set_graphics_pipeline(&pipeline);
            list.set_graphics_root_signature(&rs);
            list.set_primitive_topology(4);
            list.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]);
            list.set_scissors(&[Rect { left: 0, top: 0, right: 16, bottom: 16 }]);
            list.set_predication(at.map(|a| (&values, a)), skip_if_zero);
            list.draw(3, 1, 0, 0);
            if at == Some(0) && skip_if_zero {
                // A second predicated draw in the same list, under a predicate that passes:
                // two instances, the second (red) on top.
                list.set_predication(Some((&values, 8)), true);
                list.draw(3, 2, 0, 0);
            }
            list.close();
            let fence = dev.fence(0).unwrap();
            dev.execute(&[&list]);
            dev.signal(&fence, 1);
            assert!(fence.wait(1, Duration::from_secs(5)), "GPU didn't finish");
            let mut px = [0u8; 4];
            let region = MTLRegion { origin: MTLOrigin { x: 8, y: 8, z: 0 }, size: objc2_metal::MTLSize { width: 1, height: 1, depth: 1 } };
            // SAFETY: one pixel into four bytes.
            unsafe { rt.metal().getBytes_bytesPerRow_fromRegion_mipmapLevel(std::ptr::NonNull::from(&mut px).cast(), 4, region, 0) };
            assert_eq!(px, want, "predicate at {at:?}, skip if zero {skip_if_zero}");
        }
    }

    #[test]
    fn signatures_lay_out_like_d3d12() {
        let sig = CommandSignature::new(
            &[IndirectArgument::Constant { root_offset: 8, dest_offset: 1, count: 2 }, IndirectArgument::RootDescriptor { root_offset: 16 }, IndirectArgument::DrawIndexed],
            36,
        )
        .unwrap();
        assert_eq!(sig.action, Action::DrawIndexed);
        assert_eq!(sig.action_offset, 16, "8 bytes of constants, then an 8-byte address");
        assert_eq!(sig.patches, [[0, 12, 2], [8, 16, 2]]);
        assert!(CommandSignature::new(&[IndirectArgument::Draw, IndirectArgument::Draw], 32).is_err());
        assert!(CommandSignature::new(&[IndirectArgument::Draw], 8).is_err(), "stride smaller than a draw");
        let vb = CommandSignature::new(&[IndirectArgument::VertexBufferView { slot: 0 }, IndirectArgument::Draw], 32).unwrap();
        assert!(vb.unsupported.is_some());
        assert_eq!(size_of::<Params>(), 48 + 128);
    }
}
