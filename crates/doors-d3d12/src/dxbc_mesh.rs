//! Shader model 5 pipelines with geometry or tessellation stages, as Metal mesh pipelines.
//!
//! Metal Shader Converter builds these from DXIL only. Here [`crate::dxbc`] makes a function of
//! each stage, and this puts them together:
//! - the object function fetches vertices, runs the vertex shader and, with tessellation, the
//!   hull shader;
//! - the mesh function runs the geometry shader, or the tessellator and the domain shader, with
//!   the geometry shader after it if there is one.
//!
//! The object function of pipelines without tessellation hands on what the converter's does, so
//! [`crate::stream_out`] and [`crate::conservative`] work with either.
//!
//! The tessellator puts points where Direct3D's does, to the last bit. A patch is rings of
//! points, each with a point less at both ends of every side than the one around it, and is cut
//! into strips: one side of a ring, and the side of the next ring that faces it.

use std::fmt::Write;

use crate::dxbc::{Element, Shape, StageFunctions, prelude, translate_stage};
use crate::graphics::InputElement;
use crate::root_signature::RootSignature;

/// Threads in a mesh threadgroup.
pub(crate) const LANES: u32 = 32;

type Result<T> = std::result::Result<T, String>;

/// Where a pipeline's stages find their resources.
pub(crate) struct Bindings<'a> {
    pub rs: &'a RootSignature,
    pub offsets: &'a [u32],
    pub static_samplers: Option<u32>,
}

/// Functions `doors_object` and `doors_mesh`.
#[derive(Debug, Clone)]
pub(crate) struct Sources {
    pub object: String,
    pub mesh: String,
    /// Bytes of a vertex between them.
    pub vertex_size: u32,
    /// Primitives a mesh threadgroup takes (without tessellation).
    pub primitives: u32,
    /// The geometry shader's instances.
    pub instances: u32,
    pub shape: Shape,
}

fn registers(e: &[Element]) -> u32 {
    e.iter().filter(|e| e.register < 64).map(|e| e.register + 1).max().unwrap_or(0).max(1)
}

const SHARED: &str = r"
struct VertexBuffer { ulong address; uint length; uint stride; };
struct Uniforms { ushort index_type; uchar topology; uchar threads; ushort most; ushort stride; ushort mesh_stride; ushort instances; ushort patches; ushort points; ulong indices; };
struct Payload { uint count, first, tessellated, instance, threads; uchar data[16236]; };
";

/// A function that reads a vertex's inputs (`doors_fetch`).
fn fetch(layout: &[InputElement], inputs: &[Element]) -> Result<String> {
    let mut s = String::from(
        "static void doors_fetch(constant VertexBuffer *buffers, uint id, uint vertex_at, uint instance, uint first_instance, thread uint4 *v)\n{\n    (void)buffers; (void)id; (void)vertex_at; (void)instance; (void)first_instance;\n",
    );
    for e in inputs {
        let of = e.comps().first().map_or('x', |c| ['x', 'y', 'z', 'w'][*c]);
        if e.is("SV_VertexID") {
            let _ = writeln!(s, "    v[{}].{of} = id;", e.register);
        } else if e.is("SV_InstanceID") {
            let _ = writeln!(s, "    v[{}].{of} = instance;", e.register);
        }
    }
    let mut next = [0u32; 32];
    for l in layout {
        let at = next.get_mut(l.slot as usize).ok_or("an input slot past 31")?;
        let format = Format::of(l.format).ok_or_else(|| format!("vertex format DXGI {} ({}{})", l.format, l.semantic, l.semantic_index))?;
        let offset = if l.offset == u32::MAX { at.next_multiple_of(4) } else { l.offset };
        *at = offset + format.bytes;
        let of = inputs.iter().filter(|e| e.name.eq_ignore_ascii_case(&l.semantic) && e.index == l.semantic_index);
        for e in of {
            let index = match (l.per_instance, l.step_rate) {
                (false, _) => "vertex_at".to_owned(),
                (true, 0) => "first_instance".to_owned(),
                (true, step) => format!("first_instance + instance / {step}u"),
            };
            let mask: String = e.comps().iter().map(|&c| ['x', 'y', 'z', 'w'][c]).collect();
            let _ = writeln!(
                s,
                "    {{\n        constant VertexBuffer &b = buffers[{}];\n        const ulong at = ulong({index}) * b.stride + {offset}u;\n        uint4 x = 0;\n        if (at + {}u <= b.length) {{\n            const ulong p = b.address + at;\n            {}\n        }}\n        v[{}].{mask} = x.{mask};\n    }}",
                l.slot, format.bytes, format.read, e.register
            );
        }
    }
    s.push_str("}\n");
    Ok(s)
}

/// How to read a vertex format's bits to a `uint4`.
struct Format {
    bytes: u32,
    read: String,
}

impl Format {
    fn of(dxgi: u32) -> Option<Self> {
        let raw = |n: u32, one: &str| {
            let parts: Vec<String> = (0..4).map(|i| if i < n { format!("q[{i}]") } else if i == 3 { one.to_owned() } else { "0u".to_owned() }).collect();
            Self { bytes: 4 * n, read: format!("const device uint *q = reinterpret_cast<const device uint *>(p); x = uint4({});", parts.join(", ")) }
        };
        let small = |n: u32, ty: &str, bytes: u32, float: bool, value: &str| {
            let zero = if float { "0.0f" } else { "0" };
            let parts: Vec<String> = (0..4)
                .map(|i| if i < n { value.replace('#', &format!("q[{i}]")) } else if i == 3 && float { "1.0f".to_owned() } else if i == 3 { "1".to_owned() } else { zero.to_owned() })
                .collect();
            let to = if float { "float4" } else { "int4" };
            Self { bytes: n * bytes, read: format!("const device {ty} *q = reinterpret_cast<const device {ty} *>(p); x = as_type<uint4>({to}({}));", parts.join(", ")) }
        };
        const ONE: &str = "0x3f800000u";
        let half = |n| small(n, "half", 2, true, "float(#)");
        let unorm16 = |n| small(n, "ushort", 2, true, "float(#) / 65535.0f");
        let snorm16 = |n| small(n, "short", 2, true, "max(float(#) / 32767.0f, -1.0f)");
        let uint16 = |n| small(n, "ushort", 2, false, "int(#)");
        let sint16 = |n| small(n, "short", 2, false, "int(#)");
        let unorm8 = |n| small(n, "uchar", 1, true, "float(#) / 255.0f");
        let snorm8 = |n| small(n, "char", 1, true, "max(float(#) / 127.0f, -1.0f)");
        let uint8 = |n| small(n, "uchar", 1, false, "int(#)");
        let sint8 = |n| small(n, "char", 1, false, "int(#)");
        let ten = "const uint q = *reinterpret_cast<const device uint *>(p); const uint4 f(q & 1023u, q >> 10 & 1023u, q >> 20 & 1023u, q >> 30);";
        Some(match dxgi {
            2 => raw(4, ONE),
            3 | 4 => raw(4, "1u"),
            6 => raw(3, ONE),
            7 | 8 => raw(3, "1u"),
            16 => raw(2, ONE),
            17 | 18 => raw(2, "1u"),
            41 => raw(1, ONE),
            42 | 43 => raw(1, "1u"),
            10 => half(4),
            11 => unorm16(4),
            12 => uint16(4),
            13 => snorm16(4),
            14 => sint16(4),
            24 => Self { bytes: 4, read: format!("{ten} x = as_type<uint4>(float4(f) / float4(1023, 1023, 1023, 3));") },
            25 => Self { bytes: 4, read: format!("{ten} x = f;") },
            28 => unorm8(4),
            30 => uint8(4),
            31 => snorm8(4),
            32 => sint8(4),
            34 => half(2),
            35 => unorm16(2),
            36 => uint16(2),
            37 => snorm16(2),
            38 => sint16(2),
            49 => unorm8(2),
            50 => uint8(2),
            51 => snorm8(2),
            52 => sint8(2),
            54 => half(1),
            56 => unorm16(1),
            57 => uint16(1),
            58 => snorm16(1),
            59 => sint16(1),
            61 => unorm8(1),
            62 => uint8(1),
            63 => snorm8(1),
            64 => sint8(1),
            87 => Self {
                bytes: 4,
                read: "const device uchar *q = reinterpret_cast<const device uchar *>(p); x = as_type<uint4>(float4(q[2], q[1], q[0], q[3]) / 255.0f);".to_owned(),
            },
            _ => return None,
        })
    }
}

/// Runs the vertex shader for vertex `at` of the draw (`doors_vertex`).
fn vertex(vs: &StageFunctions, outputs: u32) -> String {
    format!(
        r"
static void doors_vertex(constant uchar *top, constant uint *draw, constant Uniforms &u, constant VertexBuffer *buffers, uint at, uint instance, thread uint4 *o)
{{
    uint id = at, base = draw[2], first_instance = draw[3];
    if (u.index_type) {{
        id = u.index_type == 1 ? uint(reinterpret_cast<const device ushort *>(u.indices)[draw[2] + at]) : reinterpret_cast<const device uint *>(u.indices)[draw[2] + at];
        base = draw[3];
        first_instance = draw[4];
    }}
    uint4 v[{}] = {{}};
    doors_fetch(buffers, id, id + base, instance, first_instance, v);
    for (uint i = 0; i < {outputs}u; i++) o[i] = 0;
    vs::main_(top, v, o);
}}
",
        registers(&vs.inputs)
    )
}

const OBJECT_ARGS: &str = r"mesh_grid_properties grid, constant uchar *top [[buffer(2)]], constant uint *draw [[buffer(4)]], constant Uniforms &u [[buffer(5)]],
    constant VertexBuffer *buffers [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]";

/// The object function of a pipeline without tessellation, and the bytes of each vertex, which
/// has at least `least` registers.
pub(crate) fn object(vs: &[u8], layout: &[InputElement], b: &Bindings, filters: &crate::dxil_filter::Filters, least: u32) -> Result<(String, u32)> {
    let vs = translate_stage(vs, "vs", b.rs, b.offsets, b.static_samplers, filters)?;
    let n = registers(&vs.outputs).max(least);
    let size = 16 * n;
    let mut s = format!("{}{SHARED}{}{}{}", prelude(), vs.source, fetch(layout, &vs.inputs)?, vertex(&vs, n));
    let _ = write!(
        s,
        r"
[[object, max_total_threadgroups_per_mesh_grid(1024)]] void doors_object(object_data Payload &out [[payload]], {OBJECT_ARGS})
{{
    const uint t = u.topology, per = t == 0 ? 1 : t <= 2 ? 2 : t <= 4 ? 3 : t == 6 ? 6 : 4;
    const uint overlap = t == 2 ? 1 : t == 4 ? 2 : t == 7 ? 3 : 0;
    const uint start = group.x * u.stride, at = start + lane;
    if (at < draw[0] && (lane + 1) * {size}u <= sizeof(out.data)) {{
        uint4 o[{n}];
        doors_vertex(top, draw, u, buffers, at, group.y, o);
        object_data uint *to = reinterpret_cast<object_data uint *>(out.data + lane * {size}u);
        for (uint i = 0; i < {n}u; i++) {{ to[4 * i] = o[i].x; to[4 * i + 1] = o[i].y; to[4 * i + 2] = o[i].z; to[4 * i + 3] = o[i].w; }}
    }}
    if (lane == 0) {{
        const uint left = draw[0] > start + overlap ? draw[0] - start - overlap : 0;
        out.count = overlap ? min(left, uint(u.stride)) : min(left, uint(u.stride)) / per;
        out.first = overlap ? start : start / per;
        out.tessellated = 0;
        out.instance = group.y;
        out.threads = 0;
        grid.set_threadgroups_per_grid(uint3((out.count + u.most - 1) / u.most, max(uint(u.instances), 1u), 1));
    }}
}}
"
    );
    Ok((s, size))
}

/// What the last stage before the rasterizer outputs: `VertexOut`, `PrimitiveOut`, and
/// functions that make them from its registers.
fn rasterized(outputs: &[Element], points: bool) -> Result<String> {
    let outputs: Vec<&Element> = outputs.iter().filter(|e| e.stream == 0 && e.register < 64).collect();
    let (mut v, mut give, mut clips) = (String::new(), String::new(), Vec::new());
    let (mut p, mut primitive) = (String::new(), String::from("    p.id = id;\n"));
    if !outputs.iter().any(|e| e.is("SV_Position")) {
        // Metal wants one; nothing's drawn.
        v.push_str("    float4 sv_position [[position]];\n");
        give.push_str("    out.sv_position = NAN;\n");
    }
    for e in outputs {
        let comps = e.comps();
        let Some(&first) = comps.first() else { continue };
        let of: String = comps.iter().map(|&c| ['x', 'y', 'z', 'w'][c]).collect();
        let ty = if comps.len() == 1 { e.scalar().to_owned() } else { format!("{}{}", e.scalar(), comps.len()) };
        let one = ['x', 'y', 'z', 'w'][first];
        if e.is("SV_Position") {
            v.push_str("    float4 sv_position [[position, invariant]];\n");
            let _ = writeln!(give, "    out.sv_position = as_type<float4>(o[{}]);", e.register);
        } else if e.is("SV_ClipDistance") {
            clips.extend(comps.iter().map(|&c| format!("as_type<float>(o[{}].{})", e.register, ['x', 'y', 'z', 'w'][c])));
        } else if e.is("SV_CullDistance") {
            // As for vertex shaders.
        } else if e.is("SV_RenderTargetArrayIndex") {
            p.push_str("    uint layer [[render_target_array_index]];\n");
            let _ = writeln!(primitive, "    p.layer = o[{}].{one};", e.register);
        } else if e.is("SV_ViewportArrayIndex") {
            p.push_str("    uint viewport [[viewport_array_index]];\n");
            let _ = writeln!(primitive, "    p.viewport = o[{}].{one};", e.register);
        } else if e.is("SV_PrimitiveID") {
            let _ = writeln!(primitive, "    p.id = o[{}].{one};", e.register);
        } else {
            let _ = writeln!(v, "    {ty} {} [[user({})]];", e.ident(), e.key());
            let _ = writeln!(give, "    out.{} = as_type<{ty}>(o[{}].{of});", e.ident(), e.register);
        }
    }
    if !clips.is_empty() {
        let _ = writeln!(v, "    float clip [[clip_distance]] [{}];", clips.len());
        for (i, c) in clips.iter().enumerate() {
            let _ = writeln!(give, "    out.clip[{i}] = {c};");
        }
    }
    if points {
        v.push_str("    float size [[point_size]];\n");
        give.push_str("    out.size = 1;\n");
    }
    Ok(format!(
        "struct VertexOut {{\n{v}}};\nstruct PrimitiveOut {{\n    uint id [[primitive_id]];\n{p}}};\nstatic VertexOut vertex_of(thread const uint4 *o)\n{{\n    VertexOut out;\n{give}    return out;\n}}\nstatic PrimitiveOut primitive_of(thread const uint4 *o, uint id)\n{{\n    PrimitiveOut p;\n    (void)o;\n{primitive}    return p;\n}}\n"
    ))
}

/// How a geometry shader's output goes in a mesh.
struct Emitted {
    /// Vertices and primitives each run may emit, and vertices per primitive.
    vertices: u32,
    primitives: u32,
    per: u32,
    /// Runs a mesh has room for.
    runs: u32,
}

impl Emitted {
    fn of(gs: &StageFunctions) -> Result<Self> {
        let per = match gs.shape.topology {
            1 => 1,
            3 => 2,
            5 => 3,
            t => return Err(format!("a geometry shader that emits topology {t}")),
        };
        let vertices = gs.shape.max_vertices.max(1);
        if vertices > 256 {
            return Err(format!("a geometry shader that emits {vertices} vertices: a mesh has 256"));
        }
        let primitives = (vertices + 1).saturating_sub(per).max(1);
        Ok(Self { vertices, primitives, per, runs: (256 / vertices).min(512 / primitives).clamp(1, LANES) })
    }

    fn topology(per: u32) -> &'static str {
        ["point", "line", "triangle"][per as usize - 1]
    }

    /// The mesh's type, and what the shader's `emit`s call.
    fn source(&self, gs: &StageFunctions) -> Result<String> {
        let Self { vertices, primitives, per, runs } = *self;
        Ok(format!(
            r"{}
using Out = mesh<VertexOut, PrimitiveOut, {}, {}, topology::{}>;
struct Emitter {{ uint first_vertex, first_primitive, vertices, start, primitives, id; PrimitiveOut last[3]; }};
static void emit(thread Out &out, thread Emitter &g, thread const uint4 *o)
{{
    if (g.vertices >= {vertices}u) return;
    const uint n = g.vertices++;
    out.set_vertex(g.first_vertex + n, vertex_of(o));
    g.last[n % 3] = primitive_of(o, g.id);
    if (n + 1 < g.start + {per}u) return;
    // A primitive's layer and the like are its first vertex's. Every other triangle of a strip
    // has its last two vertices the other way round.
    const uint first = n + 1 - {per}u, p = g.first_primitive + g.primitives++;
    const bool odd = {per}u == 3 && ((first - g.start) & 1);
    out.set_primitive(p, g.last[first % 3]);
    for (uint i = 0; i < {per}u; i++) out.set_index({per}u * p + i, g.first_vertex + first + (odd && i ? 3 - i : i));
}}
struct GsInputs {{ uint4 at[{}][{}]; thread const uint4 *operator[](uint i) const thread {{ return at[min(i, {}u)]; }} }};
#define GS_INPUTS thread const GsInputs &
",
            rasterized(&gs.outputs, per == 1)?,
            runs * vertices,
            runs * primitives,
            Self::topology(per),
            gs.points(),
            registers(&gs.inputs),
            gs.points() - 1,
        ))
    }

    /// Runs the shader on `in`, as run `lane` of the mesh.
    fn run(&self, gs: &StageFunctions) -> String {
        let Self { vertices, primitives, per, .. } = *self;
        let points = if per == 1 { "VertexOut none; none.sv_position = NAN; none.size = 1; out.set_vertex(g.first_vertex, none);" } else { "" };
        format!(
            r"        Emitter g;
        g.first_vertex = lane * {vertices}u; g.first_primitive = lane * {primitives}u;
        g.vertices = g.start = g.primitives = 0; g.id = id;
        // Primitives that aren't emitted have no size.
        {points}
        for (uint i = 0; i < {primitives}u * {per}u; i++) out.set_index(g.first_primitive * {per}u + i, g.first_vertex);
        uint4 o[{}] = {{}};
        gs::main_(top, in, o, out, g, id, group.y);
",
            registers(&gs.outputs)
        )
    }
}

impl StageFunctions {
    /// Vertices of a geometry shader's input primitive.
    fn points(&self) -> u32 {
        match self.shape.input_primitive {
            1 => 1,
            2 => 2,
            6 => 4,
            7 => 6,
            p if p >= 8 => p - 7,
            _ => 3,
        }
    }
}

/// A pipeline of vertex and geometry shaders.
pub(crate) fn geometry(vs: &[u8], gs: &[u8], layout: &[InputElement], b: &Bindings, filters: [&crate::dxil_filter::Filters; 2]) -> Result<Sources> {
    let gs = translate_stage(gs, "gs", b.rs, b.offsets, b.static_samplers, filters[1])?;
    let (object, vertex_size) = object(vs, layout, b, filters[0], registers(&gs.inputs))?;
    let emitted = Emitted::of(&gs)?;
    let mut mesh = format!("{}{SHARED}{}{}", prelude(), emitted.source(&gs)?, gs.source);
    let (runs, points) = (emitted.runs, gs.points());
    let _ = write!(
        mesh,
        r"
[[mesh]] void doors_mesh(object_data const Payload &from [[payload]], constant uchar *top [[buffer(2)]], constant Uniforms &u [[buffer(5)]], Out out,
    uint3 at [[thread_position_in_grid]], uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{{
    const uint first = group.x * {runs}u, left = from.count > first ? from.count - first : 0;
    if (lane == 0) out.set_primitive_count(min(left, {runs}u) * {}u);
    if (lane < left && lane < {runs}u) {{
        const uint id = from.first + at.x, t = u.topology;
        const bool strip = t == 2 || t == 4 || t == 7, odd = t == 4 && (id & 1);
        GsInputs in;
        for (uint i = 0; i < {points}u; i++) {{
            const uint v = (strip ? at.x : at.x * {points}u) + (odd && i ? 3 - i : i);
            object_data const uint *words = reinterpret_cast<object_data const uint *>(from.data + v * {vertex_size}u);
            for (uint r = 0; r < {}u; r++) in.at[i][r] = uint4(words[4 * r], words[4 * r + 1], words[4 * r + 2], words[4 * r + 3]);
        }}
{}    }}
}}
",
        emitted.primitives,
        registers(&gs.inputs),
        emitted.run(&gs)
    );
    Ok(Sources { object, mesh, vertex_size, primitives: runs, instances: gs.shape.instances, shape: gs.shape })
}

/// The tessellator: where a patch's points are, and its strips.
const TESSELLATOR: &str = r"
// A side cut in segments, as Direct3D's reference has it, in 16.16 fixed point.
struct Side { uint half_points, split, inverse_floor, inverse_ceil, fraction, segments; bool odd; };
static uint reciprocal(uint n) { return n == 0 ? 0 : (65536u + n / 2) / n; }
static uint without_top_bit(uint v) { return v == 0 ? 0 : v & ~(0x80000000u >> clz(v)); }
static float limited(float f)
{
    if (PARTITIONING == 4) return clamp(f, 2.0f, 64.0f);
    return clamp(PARTITIONING <= 2 ? ceil(f) : f, 1.0f, PARTITIONING == 3 ? 63.0f : 64.0f);
}
static Side side_of(float factor, bool whole = PARTITIONING <= 2)
{
    Side s;
    // A little over 1 has points where 3 segments do.
    s.odd = (PARTITIONING == 3 && !whole) || (whole && (factor < 2.0f || (uint(factor) & 1u)));
    uint h = (uint(rint(factor * 65536.0f)) + 1) / 2;
    if (s.odd || h == 32768u) h += 32768u;
    const uint low = h & ~65535u, high = (h + 65535u) & ~65535u;
    s.fraction = h - low;
    s.half_points = high >> 16;
    if (low == high) s.split = s.half_points + 1;
    else if (s.odd) s.split = low == 65536u ? 0 : (without_top_bit((low >> 16) - 1) << 1) + 1;
    else s.split = (without_top_bit(low >> 16) << 1) + 1;
    const uint less = s.odd ? 1 : 0;
    s.inverse_floor = reciprocal((low * 2 >> 16) - less);
    s.inverse_ceil = reciprocal((high * 2 >> 16) - less);
    s.segments = 2 * s.half_points - less;
    return s;
}
static uint place(Side s, uint point)
{
    const bool flip = point >= s.half_points;
    if (flip) point = 2 * s.half_points - point - (s.odd ? 1 : 0);
    if (point == s.half_points) return 32768u;
    const uint low = (point > s.split ? point - 1 : point) * s.inverse_floor, high = point * s.inverse_ceil;
    const uint at = (low * (65536u - s.fraction) + high * s.fraction + 32768u) >> 16;
    return flip ? 65536u - at : at;
}
struct Factors { float edge[4]; float inside[2]; };
// How a patch is cut: into strips, each of at most so many vertices and primitives.
struct Cut { uint strips, vertices, primitives; };
static float bumped(float f, bool others) { return f > 1.0f || !others ? f : PARTITIONING <= 2 ? 2.0f : 1.0f + 1.0f / 65536.0f; }
// Clamps the factors as the partitioning has it. False if the patch is culled.
static bool prepare(thread Factors &f)
{
    const uint edges = DOMAIN == 1 ? 2 : DOMAIN + 1;
    for (uint i = 0; i < edges; i++) if (!(f.edge[i] > 0)) return false;
    if (DOMAIN == 1) {
        f.edge[0] = clamp(ceil(f.edge[0]), 1.0f, 64.0f);
        f.edge[1] = limited(f.edge[1]);
        return true;
    }
    bool more = false;
    for (uint i = 0; i < edges; i++) { f.edge[i] = limited(f.edge[i]); more = more || f.edge[i] > 1.0f; }
    for (uint i = 0; i < DOMAIN - 1; i++) f.inside[i] = isnan(f.inside[i]) ? limited(1) : limited(f.inside[i]);
    if (DOMAIN == 2) f.inside[1] = f.inside[0];
    // With a ring around the middle, unless nothing's divided.
    more = more || f.inside[0] > 1.0f || f.inside[1] > 1.0f;
    for (uint i = 0; i < 2; i++) f.inside[i] = bumped(f.inside[i], more);
    return true;
}
static Cut cut(thread const Factors &f)
{
    Cut c;
    if (DOMAIN == 1) {
        const uint n = side_of(f.edge[1]).segments;
        c.strips = uint(f.edge[0]); c.vertices = n + 1; c.primitives = POINTS ? n + 1 : n;
        return c;
    }
    const uint u = side_of(f.inside[0]).segments, v = side_of(f.inside[1]).segments, sides = DOMAIN + 1;
    uint outer = max(u, v);
    c.strips = min(u, v) / 2 * sides + (POINTS || (min(u, v) & 1) ? 1 : 0);
    const uint inner = outer > 1 ? outer - 2 : 0;
    for (uint i = 0; i < sides; i++) outer = max(outer, side_of(f.edge[i]).segments);
    c.vertices = outer + 1 + max(inner + 1, (min(u, v) & 1) ? max(u, v) - (min(u, v) - 1) + 1 : 0);
    c.primitives = POINTS ? c.vertices : outer + max(inner, 1u);
    return c;
}
// A strip: a side of a ring, and what faces it; or what's left in the middle.
struct Strip {
    Side u, v, edge;
    uint ring, side, outer, inner;
    bool middle, swap;
};
static Strip strip_of(thread const Factors &f, uint index)
{
    Strip s;
    if (DOMAIN == 1) {
        s.u = side_of(f.edge[1]); s.v = s.u; s.edge = s.u;
        s.ring = index; s.side = 0; s.outer = s.u.segments; s.inner = 0; s.middle = false; s.swap = false;
        return s;
    }
    s.u = side_of(f.inside[0]); s.v = side_of(f.inside[1]);
    const uint sides = DOMAIN + 1, rings = min(s.u.segments, s.v.segments) / 2;
    s.middle = index >= rings * sides;
    s.ring = s.middle ? rings : index / sides;
    s.side = s.middle ? (DOMAIN == 3 && s.u.segments >= s.v.segments ? 1 : 0) : index % sides;
    s.edge = side_of(f.edge[s.side]);
    const uint along = (DOMAIN == 3 && (s.side & 1) ? s.u.segments : s.v.segments) - 2 * s.ring;
    s.outer = s.ring == 0 ? s.edge.segments : along;
    s.inner = s.middle ? along : along - 2;
    // Positive in U and V is clockwise as Direct3D sees them.
    s.swap = DOMAIN == 2 || s.side == 0 || s.side == 3;
    if (DOMAIN == 2 && s.middle) s.inner = 0;
    return s;
}
// Point `k` of a ring's side, along it.
static uint2 ring_point(thread const Strip &s, uint ring, uint side, uint k)
{
    if (DOMAIN == 3) {
        const bool along_u = side & 1;
        const Side along = along_u ? s.u : s.v, across = along_u ? s.v : s.u;
        uint a, b = place(across, ring);
        if (ring == 0) { a = place(s.edge, k); b = 0; }
        else a = place(along, ring + k);
        if (side >= 2) b = 65536u - b;
        return along_u ? uint2(a, b) : uint2(b, a);
    }
    const uint segments = s.u.segments - 2 * ring;
    uint across = 0, a;
    if (ring == 0) a = place(s.edge, k);
    else if (segments == 0) return uint2(21845u);
    else {
        across = (place(s.u, ring) * 43691u + 32768u) >> 16;
        // Corners come out the same from both of their sides.
        a = k == 0 ? across : k == segments ? 65536u - 2 * across : place(s.u, ring + k) - (across + 1) / 2;
    }
    const uint rest = 65536u - across - a;
    return side == 0 ? uint2(across, a) : side == 1 ? uint2(rest, across) : uint2(a, rest);
}
static float3 domain_of(uint2 p) { return float3(p.x, p.y, DOMAIN == 2 ? 65536u - p.x - p.y : 0u) / 65536.0f; }
static uint vertices_of(thread const Strip &s)
{
    if (DOMAIN == 1) return s.outer + 1;
    if (DOMAIN == 2 && s.middle) return s.u.segments & 1 ? 3 : 1;
    return s.outer + s.inner + 2;
}
// Vertex `i` of a strip: the outer side's, then the inner's.
static float3 strip_vertex(thread const Strip &s, uint lines, uint i)
{
    if (DOMAIN == 1) return float3(place(s.u, i), place(side_of(lines, true), s.ring), 0) / 65536.0f;
    if (DOMAIN == 2 && s.middle) {
        // Clockwise: where U, V and W are most.
        const uint3 side(1, 0, 0), k(0, 1, 0);
        if (!(s.u.segments & 1)) return domain_of(ring_point(s, s.ring, 0, 0));
        if (s.ring == 0) return float3(i == 0, i == 1, i == 2);
        return domain_of(ring_point(s, s.ring, side[i], k[i] * (s.u.segments - 2 * s.ring)));
    }
    if (i <= s.outer) return domain_of(ring_point(s, s.ring, s.side, i));
    i -= s.outer + 1;
    if (!s.middle) return domain_of(ring_point(s, s.ring + 1, s.side, i));
    Strip across = s;
    if (s.ring == 0) return float3(s.side == 1 ? float(i) : 1.0f, s.side == 1 ? 1.0f : float(i), 0);
    return domain_of(ring_point(across, s.ring, s.side + 2, i));
}
static uint primitives_of(thread const Strip &s)
{
    if (DOMAIN == 1) return POINTS ? s.outer + 1 : s.outer;
    if (POINTS && !s.middle) return s.outer; // the next side has its last
    // An even patch's middle row is a line, not two.
    if (POINTS) return DOMAIN == 2 || (min(s.u.segments, s.v.segments) & 1) ? vertices_of(s) : s.outer + 1;
    if (DOMAIN == 2 && s.middle) return 1;
    return s.outer + s.inner;
}
// The vertices of primitive `t` of a strip.
static uint3 strip_primitive(thread const Strip &s, uint t)
{
    // Each corner of a quad once: two of the sides that meet in one go the other way.
    if (POINTS) return uint3(t + (DOMAIN == 3 && !s.middle && (s.side == 1 || s.side == 2) ? 1 : 0));
    if (DOMAIN == 1) return uint3(t, t + 1, 0);
    if (DOMAIN == 2 && s.middle) return COUNTERCLOCKWISE ? uint3(0, 2, 1) : uint3(0, 1, 2);
    // Along both sides at once, each at its own rate.
    const uint n = s.outer + s.inner;
    const uint i = (2 * t * s.outer + n) / (2 * n), next = (2 * (t + 1) * s.outer + n) / (2 * n), j = t - i;
    const uint inner = s.outer + 1;
    const uint3 p = next != i ? uint3(i, i + 1, inner + j) : uint3(i, inner + j + 1, inner + j);
    return s.swap != COUNTERCLOCKWISE ? p.xzy : p;
}
";

/// A pipeline of vertex, hull and domain shaders, and maybe a geometry shader.
pub(crate) fn tessellation(
    [vs, hs, ds]: [&[u8]; 3],
    gs: Option<&[u8]>,
    layout: &[InputElement],
    b: &Bindings,
    filters: [&crate::dxil_filter::Filters; 4],
) -> Result<Sources> {
    let stage = |bytes: &[u8], name: &str, filters| translate_stage(bytes, name, b.rs, b.offsets, b.static_samplers, filters);
    let (vs, hs, ds) = (stage(vs, "vs", filters[0])?, stage(hs, "hs", filters[1])?, stage(ds, "ds", filters[2])?);
    let gs = gs.map(|gs| stage(gs, "gs", filters[3])).transpose()?;
    let shape = hs.shape;
    let (points_in, points_out) = (shape.input_points.max(1), shape.output_points.max(1));
    let has_points = hs.phases.iter().any(|p| p.control_points);
    let ins = registers(&vs.outputs).max(registers(&hs.inputs));
    let outs = if has_points { registers(&hs.outputs) } else { ins }.max(registers(&ds.inputs));
    let constants = registers(&hs.patch).max(registers(&ds.patch));
    let vertex_size = 16 * outs;
    if points_out * vertex_size + 16 * constants + 64 > 16384 {
        return Err(format!("patches of {points_out} control points of {vertex_size} bytes: more than a mesh pipeline passes on"));
    }
    let points = shape.output_primitive == 1;
    let emitted = gs.as_ref().map(Emitted::of).transpose()?;
    let wants = if points { 1 } else if shape.domain == 1 { 2 } else { 3 };
    if let Some(gs) = gs.as_ref().filter(|gs| gs.points() != wants) {
        return Err(format!("a geometry shader of {} vertices after a tessellator of {wants}", gs.points()));
    }
    // A mesh holds as many strips as there's room for; or, with a geometry shader, runs of it.
    let (vertices, primitives) = (132, 132);
    let runs = emitted.as_ref().map_or(0, |e| e.runs);
    let common = format!(
        r"{}{SHARED}
#define PARTITIONING {}
#define DOMAIN {}u
#define POINTS {points}
#define COUNTERCLOCKWISE {}
{TESSELLATOR}
struct Patch {{ Factors factors; Cut cut; uint together, id; uint4 points[{points_out}][{outs}]; uint4 constants[{constants}]; }};
",
        prelude(),
        shape.partitioning.max(1),
        shape.domain,
        shape.output_primitive == 4,
    );

    let mut object = format!(
        r"{common}
struct HsInputs {{ threadgroup const uint4 (*at)[{ins}]; threadgroup const uint4 *operator[](uint i) const thread {{ return at[min(i, {}u)]; }} }};
struct HsPoints {{ object_data const uint4 (*at)[{outs}]; object_data const uint4 *operator[](uint i) const thread {{ return at[min(i, {}u)]; }} }};
#define HS_INPUTS HsInputs
#define HS_POINTS HsPoints
{}{}{}{}",
        points_in - 1,
        points_out - 1,
        vs.source,
        hs.source,
        fetch(layout, &vs.inputs)?,
        vertex(&vs, ins),
    );
    let run_points = if has_points {
        format!("uint4 o[{outs}] = {{}};\n        hs::points(top, in, o, lane, id);\n        for (uint i = 0; i < {outs}u; i++) out.points[lane][i] = o[i];")
    } else {
        format!("for (uint i = 0; i < {outs}u; i++) out.points[lane][i] = lane < {points_in}u && i < {ins}u ? vertices[lane][i] : 0;")
    };
    let mut phases = String::new();
    for p in hs.phases.iter().filter(|p| !p.control_points) {
        let _ = writeln!(phases, "        for (uint i = 0; i < {}u; i++) hs::{}(top, in, points, c, c, i, id);", p.instances.max(1), p.name);
    }
    for e in &hs.patch {
        let Some(&c) = e.comps().first() else { continue };
        let what = if e.is("SV_TessFactor") {
            "edge"
        } else if e.is("SV_InsideTessFactor") {
            "inside"
        } else {
            continue;
        };
        if e.index < if what == "edge" { 4 } else { 2 } {
            let _ = writeln!(phases, "        f.{what}[{}] = as_type<float>(c[{}][{c}]);", e.index, e.register);
        }
    }
    let groups = if runs != 0 {
        format!("f_cut.strips * ((f_cut.primitives + {runs}u - 1) / {runs}u)")
    } else {
        "(f_cut.strips + out.together - 1) / out.together".to_owned()
    };
    let _ = write!(
        object,
        r"
[[object, max_total_threadgroups_per_mesh_grid(1024)]] void doors_object(object_data Patch &out [[payload]], {OBJECT_ARGS})
{{
    threadgroup uint4 vertices[{points_in}][{ins}];
    const uint start = group.x * {points_in}u, id = group.x;
    if (start + {points_in}u > draw[0]) {{
        if (lane == 0) grid.set_threadgroups_per_grid(uint3(0));
        return;
    }}
    if (lane < {points_in}u) {{
        uint4 o[{ins}];
        doors_vertex(top, draw, u, buffers, start + lane, group.y, o);
        for (uint i = 0; i < {ins}u; i++) vertices[lane][i] = o[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    HsInputs in; in.at = vertices;
    if (lane < {points_out}u) {{
        {run_points}
    }}
    threadgroup_barrier(mem_flags::mem_object_data);
    if (lane == 0) {{
        HsPoints points; points.at = out.points;
        (void)points; (void)in;
        uint4 c[{constants}] = {{}};
        Factors f = {{}};
{phases}        const float most = {:?}f;
        for (uint i = 0; i < 4; i++) f.edge[i] = min(f.edge[i], most);
        for (uint i = 0; i < 2; i++) f.inside[i] = min(f.inside[i], most);
        for (uint i = 0; i < {constants}u; i++) out.constants[i] = c[i];
        const bool drawn = prepare(f);
        const Cut f_cut = cut(f);
        out.factors = f;
        out.cut = f_cut;
        out.id = id;
        out.together = max(1u, min({vertices}u / f_cut.vertices, {primitives}u / f_cut.primitives));
        const uint groups = {groups};
        grid.set_threadgroups_per_grid(drawn ? uint3(min(groups, 1024u / {instances}u), {instances}u, 1) : uint3(0));
    }}
}}
",
        if shape.max_factor >= 1.0 { shape.max_factor } else { 64.0 },
        instances = gs.as_ref().map_or(1, |g| g.shape.instances),
    );

    let ds_inputs = format!(
        r"
struct DsPoints {{ object_data const uint4 (*at)[{outs}]; object_data const uint4 *operator[](uint i) const thread {{ return at[min(i, {}u)]; }} }};
#define DS_POINTS DsPoints
#define DS_CONSTANTS object_data const uint4 *
",
        points_out - 1
    );
    let domain_outputs = registers(&ds.outputs).max(gs.as_ref().map_or(0, |g| registers(&g.inputs)));
    let args = "object_data const Patch &from [[payload]], constant uchar *top [[buffer(2)]], Out out, uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]";
    let mesh = if let (Some(gs), Some(emitted)) = (&gs, &emitted) {
        format!(
            r"{common}{ds_inputs}{}{}{}
[[mesh]] void doors_mesh({args})
{{
    const Factors f = from.factors;
    const uint per_strip = (from.cut.primitives + {runs}u - 1) / {runs}u, id = from.id;
    const Strip s = strip_of(f, group.x / per_strip);
    const uint first = group.x % per_strip * {runs}u, all = primitives_of(s), left = all > first ? all - first : 0;
    if (lane == 0) out.set_primitive_count(min(left, {runs}u) * {}u);
    if (lane < left && lane < {runs}u) {{
        const uint3 corners = strip_primitive(s, first + lane);
        DsPoints points; points.at = from.points;
        GsInputs in;
        for (uint i = 0; i < {wants}u; i++) {{
            uint4 o[{domain_outputs}] = {{}};
            ds::main_(top, points, from.constants, strip_vertex(s, uint(f.edge[0]), corners[i]), o, id);
            for (uint r = 0; r < {}u; r++) in.at[i][r] = o[r];
        }}
{}    }}
}}
",
            ds.source,
            emitted.source(gs)?,
            gs.source,
            emitted.primitives,
            registers(&gs.inputs),
            emitted.run(gs),
        )
    } else {
        format!(
            r"{common}{ds_inputs}{}{}
using Out = mesh<VertexOut, PrimitiveOut, {vertices}, {primitives}, topology::{}>;
[[mesh]] void doors_mesh({args})
{{
    const Factors f = from.factors;
    const Cut c = from.cut;
    const uint first = group.x * from.together, strips = min(from.together, c.strips - first), id = from.id;
    if (lane == 0) out.set_primitive_count(strips * c.primitives);
    DsPoints points; points.at = from.points;
    for (uint n = lane; n < strips * max(c.vertices, c.primitives); n += {LANES}u) {{
        // Each strip has as much room as the largest.
        const uint v = n % c.vertices, p = n % c.primitives;
        if (n < strips * c.vertices) {{
            const Strip s = strip_of(f, first + n / c.vertices);
            if (v < vertices_of(s)) {{
                uint4 o[{domain_outputs}] = {{}};
                ds::main_(top, points, from.constants, strip_vertex(s, uint(f.edge[0]), v), o, id);
                out.set_vertex(n, vertex_of(o));
            }}{unused}
        }}
        if (n < strips * c.primitives) {{
            const uint strip = n / c.primitives;
            const Strip s = strip_of(f, first + strip);
            uint3 corners = p < primitives_of(s) ? strip_primitive(s, p) : uint3({none});
            corners += strip * c.vertices;
            for (uint i = 0; i < {wants}u; i++) out.set_index({wants}u * n + i, corners[i]);
            uint4 o[{domain_outputs}] = {{}};
            {primitive}
            out.set_primitive(n, primitive_of(o, id));
        }}
    }}
}}
",
            ds.source,
            rasterized(&ds.outputs, points)?,
            Emitted::topology(wants),
            // Points that aren't there have to be nowhere.
            unused = if points { " else { VertexOut none; none.sv_position = NAN; none.size = 1; out.set_vertex(n, none); }" } else { "" },
            none = if points { "c.vertices - 1" } else { "0" },
            // A primitive's layer or viewport is its first vertex's, run again.
            primitive = if ds.outputs.iter().any(|e| e.is("SV_RenderTargetArrayIndex") || e.is("SV_ViewportArrayIndex")) {
                "if (p < primitives_of(s)) ds::main_(top, points, from.constants, strip_vertex(s, uint(f.edge[0]), strip_primitive(s, p).x), o, id);"
            } else {
                ""
            },
        )
    };
    let instances = gs.as_ref().map_or(1, |g| g.shape.instances);
    Ok(Sources { object, mesh, vertex_size, primitives: LANES, instances, shape })
}
