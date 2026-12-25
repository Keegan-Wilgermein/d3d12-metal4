//! Stream output (`D3D12_STREAM_OUTPUT_DESC`, `SOSetTargets`), which Metal doesn't have.
//!
//! A pipeline that streams out what its vertex shader outputs draws twice: once as an emulated
//! geometry pipeline whose mesh function writes the vertices of each primitive where they belong
//! in the app's buffers, and, if it rasterizes too, as it is. A primitive's place follows from
//! its number, so they come out in D3D12's order whatever order the GPU runs them in. A kernel
//! then moves the buffers' filled sizes on, and counts for queries.

use std::fmt::Write;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{MTL4ArgumentTable, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4RenderCommandEncoder, MTL4VisibilityOptions, MTLBuffer, MTLDevice, MTLIndexType, MTLLibrary, MTLRenderPipelineState, MTLSize, MTLStages};

use crate::graphics::GeometryDraw;
use crate::conservative::{From, TRIANGLES};
use crate::dxil_stream::{COUNTS, HEADER, Layout};
use crate::metal4::{Bind, CommandList, Pipeline};

/// `D3D12_SO_BUFFER_SLOT_COUNT`.
pub const SLOTS: usize = 4;

/// Where the mesh function finds its [`Targets`]: input slot 1's buffer, for other pipelines.
pub(crate) const TARGETS_SLOT: usize = 7;
const PARAMS_SLOT: usize = 24;

/// A `D3D12_SO_DECLARATION_ENTRY`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declaration {
    pub stream: u32,
    /// `None` leaves a gap.
    pub semantic: Option<String>,
    pub index: u32,
    pub start: u32,
    pub count: u32,
    pub slot: u32,
}

/// A `D3D12_STREAM_OUTPUT_DESC`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamOutput {
    pub declarations: Vec<Declaration>,
    pub strides: Vec<u32>,
    /// `RasterizedStream`; `None` is `D3D12_SO_NO_RASTERIZED_STREAM`.
    pub rasterized: Option<u32>,
}

/// A `D3D12_STREAM_OUTPUT_BUFFER_VIEW`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Target {
    pub address: u64,
    pub size: u64,
    /// Where the count of bytes written lives.
    pub filled: u64,
}

/// One register's worth of a stage's outputs: a line of its signature.
#[derive(Debug, Clone)]
pub struct Output {
    pub semantic: String,
    pub index: u32,
    pub components: u32,
    /// Where it is in a vertex, in bytes.
    pub offset: u32,
}

/// A DXIL shader's outputs as the converter lays a structure of them out, one vector after
/// another in the order they're declared, and the structure's size.
///
/// A shader model 5 shader's are its registers.
pub(crate) fn output_layout(container: &[u8]) -> Result<(Vec<Output>, u32), String> {
    let registers = crate::dxbc::output_registers(container)?;
    if crate::dxbc::is_dxbc(container) {
        let size = registers.iter().filter(|r| r.2 < 64).map(|r| 16 * (r.2 + 1)).max().unwrap_or(16);
        let outputs = registers.into_iter().filter(|r| r.2 < 64 && r.3 != 0).map(|(semantic, index, register, mask)| Output {
            semantic,
            index,
            components: mask.count_ones(),
            offset: 16 * register + 4 * mask.trailing_zeros(),
        });
        return Ok((outputs.collect(), size));
    }
    let m = crate::dxil_edit::Module::parse(crate::dxil_patch::bitcode(container).ok_or("no DXIL")?)?;
    let (mut at, mut align) = (0u32, 4);
    let mut outputs = Vec::new();
    for element in m.outputs() {
        // Type, rows, columns, first row and column.
        let field = |i| m.md_int(element, i).ok_or("an output that's not described");
        let (ty, rows, components, row, column) = (field(2)?, field(6)?, field(7)? as u32, field(8)?, field(9)?);
        if !matches!(ty, 1 | 4 | 5 | 9) {
            return Err("stream output of a shader with outputs that aren't 32-bit".to_owned());
        }
        let size = *[0, 4, 8, 16, 16].get(components as usize).ok_or("an output of more than four components")?;
        align = align.max(size);
        for row in row..row + rows {
            let (semantic, index, ..) = registers
                .iter()
                .find(|(_, _, register, mask)| i64::from(*register) == row && i64::from(mask.trailing_zeros()) == column)
                .ok_or("an output the signature doesn't list")?;
            let offset = at.next_multiple_of(size);
            outputs.push(Output { semantic: semantic.clone(), index: *index, components, offset });
            at = offset + size;
        }
    }
    Ok((outputs, at.next_multiple_of(align)))
}

/// One run of 32-bit values to copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Copy {
    pub from: u32,
    pub slot: u32,
    pub to: u32,
    pub words: u32,
}

impl StreamOutput {
    /// What to copy from each vertex of `stream`, whose outputs are `outputs`.
    pub(crate) fn copies(&self, stream: u32, outputs: &[Output]) -> Result<Vec<Copy>, String> {
        let mut at = [0; SLOTS];
        let mut copies = Vec::new();
        for d in &self.declarations {
            let to = at.get_mut(d.slot as usize).ok_or("stream output to a slot past 3")?;
            if let Some(name) = d.semantic.as_ref().filter(|_| d.stream == stream) {
                let from = outputs
                    .iter()
                    .find(|o| o.semantic.eq_ignore_ascii_case(name) && o.index == d.index)
                    .ok_or_else(|| format!("stream output of {name}{}, which the shader doesn't output", d.index))?;
                if d.start + d.count > from.components {
                    return Err(format!("stream output of components {name}{} doesn't have", d.index));
                }
                copies.push(Copy { from: from.offset + 4 * d.start, slot: d.slot, to: *to, words: d.count });
            }
            *to += 4 * d.count;
        }
        Ok(copies)
    }

    /// Bytes per vertex in each buffer; 0 for those `stream` doesn't write.
    pub(crate) fn strides(&self, stream: u32) -> [u32; SLOTS] {
        std::array::from_fn(|slot| {
            let mut used = self.declarations.iter().filter(|d| d.slot as usize == slot).peekable();
            if !used.peek().is_some_and(|d| d.stream == stream) {
                return 0;
            }
            // 0, or no stride given: vertices follow each other.
            let packed = used.map(|d| 4 * d.count).sum();
            self.strides.get(slot).copied().filter(|s| *s != 0).unwrap_or(packed)
        })
    }
}

/// What the functions below read, in MSL.
const COMMON: &str = r"#include <metal_stdlib>
using namespace metal;
struct Targets { ulong address[4]; ulong size[4]; ulong filled[4]; uint stride[4]; ulong statistics; uint primitives; uint vertices; };
// How many of `n` primitives fit: whole ones, in every buffer.
static uint fitting(constant Targets &t, uint n, uint vertices)
{
    ulong fit = n;
    for (uint i = 0; i < 4; i++) {
        if (t.address[i] == 0 || t.stride[i] == 0) continue;
        ulong filled = t.filled[i] ? *reinterpret_cast<const device uint *>(t.filled[i]) : 0u;
        fit = min(fit, filled < t.size[i] ? (t.size[i] - filled) / (ulong(t.stride[i]) * vertices) : 0ul);
    }
    return uint(fit);
}
// Filled sizes and queries, after `written` primitives of `needed`.
static void advance(constant Targets &t, uint written, uint needed, uint vertices)
{
    for (uint i = 0; i < 4; i++)
        if (t.filled[i] && t.address[i] && t.stride[i]) *reinterpret_cast<device uint *>(t.filled[i]) += written * vertices * t.stride[i];
    if (t.statistics) {
        device ulong *counts = reinterpret_cast<device ulong *>(t.statistics);
        counts[0] += written;
        counts[1] += needed;
    }
}
";

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Targets {
    address: [u64; SLOTS],
    size: [u64; SLOTS],
    filled: [u64; SLOTS],
    stride: [u32; SLOTS],
    statistics: u64,
    primitives: u32,
    vertices: u32,
}

/// The mesh function that writes a draw's vertices out, of `size` bytes each, and the kernel
/// that runs after it.
pub(crate) fn vertices_source(copies: &[Copy], size: u32, vertices: u32) -> String {
    let mut s = COMMON.to_owned();
    let _ = write!(
        s,
        r"
struct Payload {{ uint count, first, tessellated, instance, threads; uchar data[16236]; }};
struct Uniforms {{ ushort index_type; uchar topology; uchar rest[21]; }};
struct Nothing {{ float4 position [[position]]; }};
[[mesh]] void doors_stream_out(object_data const Payload &in [[payload]], constant Uniforms &u [[buffer(5)]], constant Targets &t [[buffer({TARGETS_SLOT})]],
    mesh<Nothing, void, 3, 1, topology::triangle> out, uint3 grid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{{
    uint primitive = grid.x;
    if (lane == 0) out.set_primitive_count(0);
    if (primitive >= in.count) return;
    uint n = in.instance * t.primitives + in.first + primitive;
    if (n >= fitting(t, n + 1, {vertices})) return;
    bool odd = (in.first + primitive) & 1;
    for (uint v = 0; v < {vertices}; v++) {{
        uint from;
        switch (u.topology) {{
        case 2: from = primitive + v; break;
        case 4: from = primitive + (odd && v ? 3 - v : v); break;
        case 5: from = primitive * 4 + 1 + v; break;
        case 6: from = primitive * 6 + 2 * v; break;
        case 7: from = primitive + 1 + v; break;
        default: from = primitive * {vertices} + v;
        }}
        object_data const uchar *vertex_in = in.data + from * {size};
"
    );
    for c in copies {
        let Copy { from, slot, to, words } = c;
        let _ = write!(
            s,
            r"        if (t.address[{slot}]) {{
            device uint *to = reinterpret_cast<device uint *>(t.address[{slot}] + (t.filled[{slot}] ? *reinterpret_cast<const device uint *>(t.filled[{slot}]) : 0u) + ulong(n * {vertices} + v) * t.stride[{slot}] + {to});
            for (uint i = 0; i < {words}; i++) to[i] = *reinterpret_cast<object_data const uint *>(vertex_in + {from} + 4 * i);
        }}
"
        );
    }
    s.push_str(
        r"    }
}
kernel void doors_stream_out_advance(constant Targets &t [[buffer(24)]], constant uint &n [[buffer(25)]])
{
    advance(t, fitting(t, n, t.vertices), n, t.vertices);
}
",
    );
    s
}

/// How a geometry shader records what it emits ([`crate::dxil_stream`]).
pub struct Recording {
    pub(crate) layout: Layout,
    /// Where in the root arguments the scratch memory's address goes.
    pub(crate) scratch: u32,
}

impl Recording {
    /// Whether anything of a stream is written.
    pub(crate) fn streams(&self, stream: usize) -> bool {
        self.layout.records.get(stream).is_some_and(|r| !r.words.is_empty())
    }
}

/// Where the kernels find what a geometry shader recorded, as the MSL below has it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Recorded {
    counts: u64,
    vertices: u64,
    /// Primitives before each block of [`BLOCK`] slots, then all of them.
    blocks: u64,
    slots: u32,
    slot_size: u32,
    at: u32,
    size: u32,
    most: u32,
    stream: u32,
}

/// Slots counted together.
const BLOCK: u32 = 64;

/// The kernels that put what a geometry shader recorded in the app's buffers.
///
/// A primitive ends at every vertex that comes late enough in its strip. The first kernel counts
/// those of each slot, and adds up the slots before it in its block; the second adds up blocks;
/// then every slot knows where its primitives go.
pub(crate) fn geometry_source(recording: &Recording) -> String {
    let per = recording.layout.emits.vertices;
    let mut s = COMMON.to_owned();
    let _ = write!(
        s,
        r"
struct Recorded {{ ulong counts; ulong vertices; ulong blocks; uint slots; uint slot_size; uint at; uint size; uint most; uint stream; }};
static device uint *counts(constant Recorded &r, uint slot) {{ return reinterpret_cast<device uint *>(r.counts) + slot * 8 + r.stream * 2; }}
static const device uint *vertex_at(constant Recorded &r, uint slot, uint v)
{{
    return reinterpret_cast<const device uint *>(r.vertices + ulong(slot) * r.slot_size + r.at + v * r.size);
}}
kernel void doors_stream_count(constant Recorded &r [[buffer(25)]], uint slot [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]], uint block [[threadgroup_position_in_grid]])
{{
    threadgroup uint primitives[{BLOCK}];
    uint n = min(counts(r, slot)[0], r.most), found = 0;
    for (uint v = 0; v < n; v++) found += *vertex_at(r, slot, v) + 1 >= {per}u;
    primitives[lane] = found;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0;
    for (uint i = 0; i < lane; i++) before += primitives[i];
    counts(r, slot)[1] = before;
    if (lane == lanes - 1) reinterpret_cast<device uint *>(r.blocks)[block] = before + found;
}}
kernel void doors_stream_scan(constant Recorded &r [[buffer(25)]])
{{
    device uint *blocks = reinterpret_cast<device uint *>(r.blocks);
    uint n = (r.slots + {BLOCK} - 1) / {BLOCK}, sum = 0;
    for (uint i = 0; i < n; i++) {{
        uint in_block = blocks[i];
        blocks[i] = sum;
        sum += in_block;
    }}
    blocks[n] = sum;
}}
kernel void doors_stream_advance(constant Targets &t [[buffer(24)]], constant Recorded &r [[buffer(25)]])
{{
    uint n = reinterpret_cast<const device uint *>(r.blocks)[(r.slots + {BLOCK} - 1) / {BLOCK}];
    advance(t, fitting(t, n, {per}), n, {per});
}}
"
    );
    for (stream, record) in recording.layout.records.iter().enumerate().filter(|(i, _)| recording.streams(*i)) {
        let _ = write!(
            s,
            r"kernel void doors_stream_copy{stream}(constant Targets &t [[buffer(24)]], constant Recorded &r [[buffer(25)]], uint slot [[thread_position_in_grid]])
{{
    uint count = min(counts(r, slot)[0], r.most);
    uint n = reinterpret_cast<const device uint *>(r.blocks)[slot / {BLOCK}] + counts(r, slot)[1];
    for (uint last = 0; last < count; last++) {{
        uint position = *vertex_at(r, slot, last);
        if (position + 1 < {per}u) continue;
        if (n >= fitting(t, n + 1, {per})) return;
        for (uint i = 0; i < {per}u; i++) {{
            // Every other triangle of a strip has its last two vertices the other way round.
            uint v = last + 1 - {per}u + ({per}u == 3u && i && (position & 1u) ? 3u - i : i);
            const device uint *from = vertex_at(r, slot, v) + 1;
"
        );
        for Copy { from, slot, to, words } in &record.copies {
            let _ = write!(
                s,
                r"            if (t.address[{slot}]) {{
                device uint *to = reinterpret_cast<device uint *>(t.address[{slot}] + (t.filled[{slot}] ? *reinterpret_cast<const device uint *>(t.filled[{slot}]) : 0u) + ulong(n * {per} + i) * t.stride[{slot}] + {to});
                for (uint w = 0; w < {words}; w++) to[w] = from[{from} / 4 + w];
            }}
"
            );
        }
        s.push_str("        }\n        n++;\n    }\n}\n");
    }
    s
}

/// What a pipeline with stream output does beside rasterizing.
#[expect(clippy::large_enum_variant, reason = "one per pipeline, shared")]
pub(crate) enum Capture {
    Vertices {
        state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
        advance: Pipeline,
        draw: GeometryDraw,
        strides: [u32; SLOTS],
        /// Per primitive.
        vertices: u32,
        rasterizes: bool,
    },
    /// The pipeline's own shaders record what they emit as they run.
    Geometry {
        draw: GeometryDraw,
        count: Pipeline,
        scan: Pipeline,
        advance: Pipeline,
        /// For each stream written: its kernel, and the buffers' strides.
        copies: Vec<(usize, Pipeline, [u32; SLOTS])>,
        recording: Recording,
    },
    /// Not stream output: what the shaders record is drawn, by [`crate::conservative`].
    Conservative { state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>, draw: GeometryDraw, recording: Recording },
}

// SAFETY: Metal pipeline states are immutable.
unsafe impl Send for Capture {}
unsafe impl Sync for Capture {}

pub(crate) type SharedCapture = Arc<Capture>;

impl Capture {
    /// The kernel in `library` that runs after a draw.
    pub(crate) fn kernel(device: &ProtocolObject<dyn MTLDevice>, library: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Result<Pipeline, String> {
        let function = library.newFunctionWithName(&NSString::from_str(name)).ok_or("no stream output kernel")?;
        let state = device.newComputePipelineStateWithFunction_error(&function).map_err(|e| e.localizedDescription().to_string())?;
        Ok(Pipeline::from_state(state, None))
    }
}

/// `SOSetTargets` and the queries counting what's written.
#[derive(Debug, Default)]
pub(crate) struct StreamState {
    pub targets: [Target; SLOTS],
    /// Where each stream's running query counts.
    pub queries: [u64; SLOTS],
}

impl CommandList {
    /// `SOSetTargets`.
    pub fn set_stream_output(&mut self, start: usize, targets: &[Target]) {
        for (slot, t) in targets.iter().enumerate() {
            match self.stream.targets.get_mut(start + slot) {
                Some(to) => *to = *t,
                None => crate::invalid!("SOSetTargets past slot 3"),
            }
        }
    }

    /// Writes out what a draw's vertex shader outputs. `args` and `indexed` as in
    /// `draw_geometry`.
    pub(crate) fn stream_vertices(&mut self, capture: &Capture, args: &[u32; 5], indexed: Option<(u64, MTLIndexType)>) {
        let Capture::Vertices { state, advance, draw, strides, vertices, .. } = capture else { return };
        if self.predicate.is_some() {
            crate::unsupported!("predicated draw with stream output: drawn regardless");
        }
        let statistics = self.stream.queries[0];
        if statistics == 0 && self.stream.targets.iter().all(|t| t.address == 0) {
            return;
        }
        let Some(primitives) = self.input_primitives(args[0]) else { return };
        let total = primitives.saturating_mul(args[1]);
        if total == 0 {
            return;
        }
        let at = self.push_targets(0, *strides, primitives, *vertices);
        let n = crate::metal4::ring(&mut self.ring).push(&total.to_le_bytes(), 16);

        // Draws before this one, in this pass, may be reading what it writes.
        self.end_render_pass();
        self.graphics.pass_dirty = true;
        const WRITES: MTLStages = MTLStages(MTLStages::Object.0 | MTLStages::Mesh.0);
        self.barrier.add(MTLStages::Dispatch | WRITES, WRITES);
        if !self.ensure_pass() {
            return;
        }
        // SAFETY: the resident ring.
        unsafe { self.render_table.setAddress_atIndex(at, TARGETS_SLOT) };
        self.graphics.slot1_replaced = true;
        self.render().setRenderPipelineState(state);
        self.draw_geometry(*draw, args, indexed, None);
        self.end_render_pass();
        self.graphics.pass_dirty = true;

        self.barrier.add(WRITES, MTLStages::Dispatch);
        self.set_root_address(PARAMS_SLOT, at);
        self.set_root_address(PARAMS_SLOT + 1, n);
        self.stream_kernels(&[(advance, 1)]);
    }

    /// Primitives in `count` vertices of the bound topology.
    fn input_primitives(&self, count: u32) -> Option<u32> {
        let Some((_, per_primitive, overlap)) = self.ir_topology() else {
            crate::unsupported!("stream output of this primitive topology: skipped");
            return None;
        };
        Some(if overlap != 0 { count.saturating_sub(overlap) } else { count / per_primitive })
    }

    /// The app's buffers, as the kernels read them for a stream.
    fn push_targets(&mut self, stream: usize, stride: [u32; SLOTS], primitives: u32, vertices: u32) -> u64 {
        let of = |f: fn(&Target) -> u64| std::array::from_fn(|i| f(&self.stream.targets[i]));
        let targets = Targets {
            address: of(|t| t.address),
            size: of(|t| t.size),
            filled: of(|t| t.filled),
            stride,
            statistics: self.stream.queries[stream],
            primitives,
            vertices,
        };
        // SAFETY: plain integers with no padding.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const targets).cast::<u8>(), size_of::<Targets>()) };
        crate::metal4::ring(&mut self.ring).push(bytes, 16)
    }

    fn push_recorded(&mut self, recorded: &Recorded) -> u64 {
        // SAFETY: plain integers with no padding.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const *recorded).cast::<u8>(), size_of::<Recorded>()) };
        crate::metal4::ring(&mut self.ring).push(bytes, 16)
    }

    /// Runs kernels over that many threads each, one after another.
    fn stream_kernels(&mut self, kernels: &[(&Pipeline, u32)]) {
        let app = self.pipeline.as_ref().map(|p| p.state.clone());
        let enc = self.compute();
        for (kernel, threads) in kernels {
            enc.setComputePipelineState(&kernel.state);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: *threads as usize, height: 1, depth: 1 },
                MTLSize { width: BLOCK as usize, height: 1, depth: 1 },
            );
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Dispatch, MTLStages::Dispatch, MTL4VisibilityOptions::Device);
        }
        if let Some(app) = app {
            enc.setComputePipelineState(&app);
        }
        self.crumb(|| "stream output".to_owned());
        self.barrier.add(MTLStages::Dispatch, MTLStages::All);
    }

    /// Draws with a geometry shader that records what it emits, and writes that out.
    pub(crate) fn stream_geometry(&mut self, capture: &Capture, args: &[u32; 5], indexed: Option<(u64, MTLIndexType)>) {
        let (draw, recording) = match capture {
            Capture::Geometry { draw, recording, .. } | Capture::Conservative { draw, recording, .. } => (draw, recording),
            Capture::Vertices { .. } => return,
        };
        if self.predicate.is_some() {
            crate::unsupported!("predicated draw with stream output: drawn regardless");
        }
        let Some(primitives) = self.input_primitives(args[0]) else { return };
        let (layout, instances) = (&recording.layout, args[1]);
        // Each primitive of each instance, and each of the shader's own, has a slot.
        let slots_each = u64::from(primitives) * u64::from(layout.emits.instances);
        let slots = slots_each * u64::from(instances);
        if slots == 0 {
            return;
        }
        let counts_size = u64::from(COUNTS) * SLOTS as u64;
        let headers = u64::from(HEADER) * u64::from(instances);
        let vertices = headers + slots * counts_size;
        let blocks = vertices + slots * u64::from(layout.size);
        let size = blocks + (slots.div_ceil(BLOCK.into()) + 1) * 4;
        if size > 1 << 28 {
            crate::unsupported!("stream output of a draw whose geometry shader may emit {} MB: skipped", size >> 20);
            return;
        }
        // The app's root arguments, with the scratch memory's address where the shaders look for it.
        let mut roots = self.root_bytes(Bind::Graphics).to_vec();
        let scratch = recording.scratch as usize;
        if roots.len().next_multiple_of(8) < scratch {
            crate::invalid!("a draw with stream output with another root signature: skipped");
            return;
        }
        // The address is aligned, which the app's arguments needn't end up being.
        roots.resize(roots.len().max(scratch), 0);
        roots.splice(scratch..scratch, [0; 8]);
        let (buffer, offset, at) = crate::metal4::ring(&mut self.ring).alloc_buffer(size as usize, 256);
        for i in 0..u64::from(instances) {
            let own = u64::from(HEADER) * i;
            let header = [i, headers + i * slots_each * counts_size - own, vertices + i * slots_each * u64::from(layout.size) - own, 0].map(|v| v as u32);
            // SAFETY: shared memory; the headers are at the start of what was just allocated.
            unsafe { buffer.contents().cast::<u8>().add(offset + own as usize).cast::<[u32; 4]>().write_unaligned(header) };
        }

        const WRITES: MTLStages = MTLStages(MTLStages::Object.0 | MTLStages::Mesh.0);
        self.end_render_pass();
        self.graphics.pass_dirty = true;
        self.end_compute();
        self.barrier.add(MTLStages::Dispatch, MTLStages::Blit);
        let range = NSRange { location: offset + headers as usize, length: (slots * counts_size) as usize };
        // SAFETY: the counts are inside what was allocated.
        unsafe { self.compute().fillBuffer_range_value(&buffer, range, 0) };
        self.barrier.add(MTLStages::Blit | MTLStages::Dispatch | WRITES, WRITES);
        if !self.ensure_pass() {
            return;
        }
        for i in 0..instances {
            roots[scratch..scratch + 8].copy_from_slice(&(at + u64::from(HEADER * i)).to_le_bytes());
            let own = crate::metal4::ring(&mut self.ring).push(&roots, 64);
            let mut args = *args;
            args[1] = 1;
            let first = if indexed.is_some() { 4 } else { 3 };
            args[first] = args[first].wrapping_add(i);
            self.draw_geometry(*draw, &args, indexed, Some(own));
        }
        if let Some((address, _)) = self.current_root_arguments(Bind::Graphics) {
            self.bind_graphics_roots(address);
        }
        self.end_render_pass();
        self.graphics.pass_dirty = true;
        let place = Recorded {
            counts: at + headers,
            vertices: at + vertices,
            blocks: at + blocks,
            slots: slots as u32,
            slot_size: layout.size,
            at: 0,
            size: 0,
            most: layout.emits.max_vertices,
            stream: 0,
        };
        let (count, scan, advance, copies) = match capture {
            Capture::Geometry { count, scan, advance, copies, .. } => (count, scan, advance, copies),
            Capture::Conservative { state, .. } => {
                self.barrier.add(WRITES, WRITES);
                if self.ensure_pass() {
                    let recorded = self.push_recorded(&place);
                    self.bind_viewport_sizes();
                    // SAFETY: the resident ring.
                    unsafe { self.render_table.setAddress_atIndex(recorded, crate::graphics::DRAW_UNIFORMS_SLOT) };
                    let one = MTLSize { width: 1, height: 1, depth: 1 };
                    let groups = MTLSize { width: slots as usize * From::groups_per_slot(recording) as usize, ..one };
                    let threads = MTLSize { width: TRIANGLES as usize, ..one };
                    let enc = self.render();
                    enc.setRenderPipelineState(state);
                    enc.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(groups, one, threads);
                    self.crumb_draw("conservative geometry", args);
                    self.end_render_pass();
                    self.graphics.pass_dirty = true;
                }
                return;
            }
            Capture::Vertices { .. } => return,
        };
        self.barrier.add(WRITES, MTLStages::Dispatch);
        for (stream, copy, strides) in copies {
            let record = &layout.records[*stream];
            let recorded = self.push_recorded(&Recorded { at: record.at, size: record.size, stream: *stream as u32, ..place });
            let targets = self.push_targets(*stream, *strides, 0, layout.emits.vertices);
            self.set_root_address(PARAMS_SLOT, targets);
            self.set_root_address(PARAMS_SLOT + 1, recorded);
            self.stream_kernels(&[(count, slots as u32), (scan, 1), (copy, slots as u32), (advance, 1)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarations_become_copies() {
        let d = |stream, semantic: Option<&str>, start, count, slot| Declaration { stream, semantic: semantic.map(str::to_owned), index: 0, start, count, slot };
        let so = StreamOutput {
            declarations: vec![d(0, Some("sv_position"), 0, 3, 0), d(0, None, 0, 2, 0), d(0, Some("UV"), 1, 1, 0), d(1, Some("UV"), 0, 2, 1)],
            strides: vec![32, 0],
            rasterized: None,
        };
        let o = |name: &str, components, offset| Output { semantic: name.to_owned(), index: 0, components, offset };
        let outputs = [o("SV_Position", 4, 0), o("UV", 2, 16)];
        assert_eq!(
            so.copies(0, &outputs).unwrap(),
            [Copy { from: 0, slot: 0, to: 0, words: 3 }, Copy { from: 20, slot: 0, to: 20, words: 1 }]
        );
        assert_eq!(so.copies(1, &outputs).unwrap(), [Copy { from: 16, slot: 1, to: 0, words: 2 }]);
        assert_eq!((so.strides(0), so.strides(1)), ([32, 0, 0, 0], [0, 8, 0, 0]));
        assert!(so.copies(0, &outputs[..1]).is_err());
    }
}
