//! Conservative rasterization (`D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON`), which Metal doesn't
//! have: a mesh function draws each triangle as the outline of a pixel swept over it, whose
//! pixel centres are those of the pixels the triangle touches.
//!
//! The outline of a convex polygon and a square is the polygon with each edge moved to the
//! square's corner on its outer side, and the corners passed on the way from one edge to the
//! next. Attributes carry on past the triangle's edges as they do inside, as D3D12 says.

use std::fmt::Write;

use crate::dxil_edit::Module;
use crate::stream_out::Output;

/// Where the mesh function finds the viewports' sizes: input slot 1's buffer, for other pipelines.
pub(crate) const VIEWPORTS_SLOT: usize = 7;
/// Triangles per mesh threadgroup: Metal allows 256 vertices, and each may become ten.
pub(crate) const TRIANGLES: u32 = 16;

/// How a pixel shader takes an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interpolation {
    Flat,
    Perspective,
    Screen,
}

/// A register of a pixel shader's inputs.
#[derive(Debug, Clone)]
pub(crate) struct Input {
    pub semantic: String,
    pub index: u32,
    pub scalar: &'static str,
    pub components: u32,
    interpolation: Interpolation,
}

/// What a pixel shader reads of its vertices.
pub(crate) fn inputs(container: &[u8]) -> Result<Vec<Input>, String> {
    if crate::dxbc::is_dxbc(container) {
        let read = |(e, mode): (crate::dxbc::Element, u32)| {
            let system = e.name.get(..3).is_some_and(|n| n.eq_ignore_ascii_case("SV_"));
            if e.mask == 0 || (system && !e.is("SV_ClipDistance") && !e.is("SV_CullDistance")) {
                return None;
            }
            let interpolation = match mode {
                _ if e.scalar() != "float" => Interpolation::Flat,
                1 => Interpolation::Flat,
                4 | 5 | 7 => Interpolation::Screen,
                _ => Interpolation::Perspective,
            };
            Some(Input { scalar: e.scalar(), components: e.mask.count_ones(), semantic: e.name, index: e.index, interpolation })
        };
        return Ok(crate::dxbc::pixel_inputs(container)?.into_iter().filter_map(read).collect());
    }
    dxil_inputs(container, None)
}

/// Some of the inputs of a DXIL pixel shader, by their numbers.
pub(crate) fn inputs_of(container: &[u8], ids: &[i64]) -> Result<Vec<Input>, String> {
    dxil_inputs(container, Some(ids))
}

fn dxil_inputs(container: &[u8], ids: Option<&[i64]>) -> Result<Vec<Input>, String> {
    let registers = crate::dxbc::input_registers(container)?;
    let m = Module::parse(crate::dxil_patch::bitcode(container).ok_or("no DXIL")?)?;
    let mut inputs = Vec::new();
    for element in m.inputs() {
        let field = |i| m.md_int(element, i).ok_or("an input that's not described");
        if let (Some(ids), id) = (ids, field(0)?)
            && !ids.contains(&id)
        {
            continue;
        }
        // System values don't come from the vertices, but for clip distances.
        let kind = field(3)?;
        if !matches!(kind, 0 | 6 | 7) {
            continue;
        }
        let (scalar, int) = match field(2)? {
            1 | 4 => ("int", true),
            5 => ("uint", true),
            9 => ("float", false),
            _ => return Err("conservative rasterization with pixel shader inputs that aren't 32-bit".to_owned()),
        };
        let interpolation = match field(5)? {
            _ if int => Interpolation::Flat,
            1 => Interpolation::Flat,
            4 | 5 | 7 => Interpolation::Screen,
            _ => Interpolation::Perspective,
        };
        let (rows, components, row, column) = (field(6)?, field(7)? as u32, field(8)?, field(9)?);
        for row in row..row + rows {
            let (semantic, index, ..) = registers
                .iter()
                .find(|(_, _, register, mask)| i64::from(*register) == row && i64::from(mask.trailing_zeros()) == column)
                .ok_or("an input the signature doesn't list")?;
            inputs.push(Input { semantic: semantic.clone(), index: *index, scalar, components, interpolation });
        }
    }
    Ok(inputs)
}

/// Where the mesh function's triangles come from.
pub(crate) enum From<'a> {
    /// The object function, `size` bytes per vertex.
    Payload { size: u32 },
    /// What a geometry shader recorded.
    Recording(&'a crate::stream_out::Recording),
}

impl From<'_> {
    /// Mesh threadgroups for each slot of a recording.
    pub(crate) fn groups_per_slot(recording: &crate::stream_out::Recording) -> u32 {
        recording.layout.emits.max_vertices.saturating_sub(2).div_ceil(TRIANGLES).max(1)
    }
}

fn vector(scalar: &str, n: u32) -> String {
    if n == 1 { scalar.to_owned() } else { format!("{scalar}{n}") }
}

/// The mesh function `doors_conservative`, for vertices of `outputs` drawn with a pixel shader
/// of `inputs`, and of attributes at `corners`. Without `grow`, triangles stay as they are.
pub(crate) fn source(
    outputs: &[Output],
    (inputs, corners): (&[Input], &[crate::dxil_corners::Corner]),
    from: &From,
    depth_clip: bool,
    samples: u32,
    grow: bool,
) -> Result<String, String> {
    let output = |name: &str, index: u32| outputs.iter().find(|o| o.semantic.eq_ignore_ascii_case(name) && o.index == index);
    let position = output("SV_Position", 0).ok_or("conservative rasterization of vertices without positions")?;
    let clips: Vec<&Output> = outputs.iter().filter(|o| o.semantic.eq_ignore_ascii_case("SV_ClipDistance")).collect();
    let clip_count: u32 = clips.iter().map(|c| c.components).sum();
    let layer = output("SV_RenderTargetArrayIndex", 0);
    let viewport = output("SV_ViewportArrayIndex", 0);
    let id = output("SV_PrimitiveID", 0);

    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\nstruct VertexOut {\n    float4 position [[position]];\n");
    let mut load = String::new();
    let mut give = String::new();
    for (i, input) in inputs.iter().enumerate() {
        let Input { semantic, index, scalar, components, interpolation } = input;
        let ty = vector(scalar, *components);
        let _ = writeln!(s, "    {ty} a{i} [[user({}{index})]];", semantic.to_lowercase());
        let Some(o) = output(semantic, *index) else {
            let _ = writeln!(give, "        o.a{i} = {ty}(0);");
            continue;
        };
        let read = |v: u32| {
            let parts: Vec<String> = (0..*components)
                .map(|c| if c < o.components { format!("as_type<{scalar}>(READ({v}, {}))", o.offset + 4 * c) } else { format!("{scalar}(0)") })
                .collect();
            format!("{ty}({})", parts.join(", "))
        };
        let _ = writeln!(load, "    const {ty} a{i}[3] = {{ {}, {}, {} }};", read(0), read(1), read(2));
        let weights = match interpolation {
            Interpolation::Flat => {
                let _ = writeln!(give, "        o.a{i} = a{i}[0];");
                continue;
            }
            Interpolation::Perspective => "b",
            Interpolation::Screen => "screen",
        };
        let _ = writeln!(give, "        o.a{i} = {weights}.x * a{i}[0] + {weights}.y * a{i}[1] + {weights}.z * a{i}[2];");
    }
    for (i, c) in corners.iter().enumerate() {
        let ty = vector(c.scalar, c.components);
        let _ = writeln!(s, "    {ty} c{i} [[user({}{})]];", c.semantic.to_lowercase(), c.given);
        let parts: Vec<String> = (0..c.components)
            .map(|n| match output(&c.semantic, c.index).filter(|o| n < o.components) {
                Some(o) => format!("as_type<{}>(READ({}, {}))", c.scalar, c.vertex, o.offset + 4 * n),
                None => format!("{}(0)", c.scalar),
            })
            .collect();
        let _ = writeln!(give, "        o.c{i} = {ty}({});", parts.join(", "));
    }
    if clip_count > 0 {
        let _ = writeln!(s, "    float clip [[clip_distance]] [{clip_count}];");
        for (n, (at, c)) in clips.iter().flat_map(|o| (0..o.components).map(|c| (o.offset, c))).enumerate() {
            let read = |v: u32| format!("as_type<float>(READ({v}, {}))", at + 4 * c);
            let _ = writeln!(give, "        o.clip[{n}] = dot(b, float3({}, {}, {}));", read(0), read(1), read(2));
        }
    }
    s.push_str("};\nstruct PrimitiveOut {\n    uint id [[primitive_id]];\n");
    if layer.is_some() {
        s.push_str("    uint layer [[render_target_array_index]];\n");
    }
    if viewport.is_some() {
        s.push_str("    uint viewport [[viewport_array_index]];\n");
    }
    let _ = write!(
        s,
        r"}};
using Out = mesh<VertexOut, PrimitiveOut, 160, 128, topology::triangle>;
// Keeps the part of a polygon where `d` isn't negative.
static uint clip(thread float3 *b, thread float *d, uint n)
{{
    float3 from[10];
    float at[10];
    for (uint i = 0; i < n; i++) {{ from[i] = b[i]; at[i] = d[i]; }}
    uint kept = 0;
    for (uint i = 0; i < n; i++) {{
        uint j = i + 1 == n ? 0 : i + 1;
        if (at[i] >= 0) b[kept++] = from[i];
        if ((at[i] >= 0) != (at[j] >= 0)) b[kept++] = mix(from[i], from[j], at[i] / (at[i] - at[j]));
    }}
    return kept;
}}
"
    );
    let set = |what: &str, o: Option<&Output>| o.map_or(String::new(), |o| format!("p.{what} = READ(0, {}); ", o.offset));
    let number = id.map_or("number".to_owned(), |o| format!("READ(0, {})", o.offset));
    let which = viewport.map_or("0".to_owned(), |o| format!("min(READ(0, {}), 15u)", o.offset));
    let (args, find) = match from {
        From::Payload { size } => (
            "object_data const Payload &in [[payload]], constant Uniforms &u [[buffer(5)]]".to_owned(),
            format!(
                r"    uint primitive = grid.x, number = in.first + primitive;
    if (primitive >= in.count) return;
    bool strip = u.topology == 4, odd = strip && (number & 1u);
    uint first = strip ? primitive : u.topology == 6 ? primitive * 6 : primitive * 3, step = u.topology == 6 ? 2 : 1;
    object_data const uchar *v[3] = {{ in.data + first * {size}, in.data + (first + (odd ? 2 : step)) * {size}, in.data + (first + (odd ? 1 : 2 * step)) * {size} }};
#define READ(V, AT) (*reinterpret_cast<object_data const uint *>(v[V] + AT))
"
            ),
        ),
        From::Recording(r) => {
            let record = &r.layout.records[0];
            (
                "constant Recorded &r [[buffer(5)]]".to_owned(),
                format!(
                    r"    uint slot = group.x / {groups}, skip = group.x % {groups} * {TRIANGLES} + lane, number = slot;
    if (slot >= r.slots) return;
    uint count = min(reinterpret_cast<const device uint *>(r.counts)[slot * 8], {most}u), last = 0;
    const device uchar *vertices = reinterpret_cast<const device uchar *>(r.vertices + ulong(slot) * {slot_size});
#define POSITION(V) (*reinterpret_cast<const device uint *>(vertices + (V) * {size}))
    for (;; last++) {{
        if (last >= count) return;
        if (POSITION(last) >= 2u && skip-- == 0u) break;
    }}
    bool odd = POSITION(last) & 1u;
    const device uchar *v[3] = {{ vertices + (last - 2) * {size}, vertices + (last - (odd ? 0 : 1)) * {size}, vertices + (last - (odd ? 1 : 0)) * {size} }};
#define READ(V, AT) (*reinterpret_cast<const device uint *>(v[V] + AT))
",
                    groups = From::groups_per_slot(r),
                    most = r.layout.emits.max_vertices,
                    slot_size = r.layout.size,
                    size = record.size,
                ),
            )
        }
    };
    let read = |v: u32| {
        let at = position.offset;
        format!("as_type<float4>(uint4(READ({v}, {at}), READ({v}, {}), READ({v}, {}), READ({v}, {})))", at + 4, at + 8, at + 12)
    };
    let planes = if depth_clip { "for (uint i = 0; i < n; i++) d[i] = dot(b_in[i], z);\n    n = clip(b_in, d, n);\n    for (uint i = 0; i < n; i++) d[i] = dot(b_in[i], w - z);\n    n = clip(b_in, d, n);" } else { "" };
    // Every sample counts as covered, so with several the furthest has to be.
    let half = if samples > 1 { 2.0 } else { 1.0 };
    let (vertices, triangles) = if grow { (10, 8) } else { (3, 1) };
    let shape = if grow {
        format!(
            r"    const float3 z(at[0].z, at[1].z, at[2].z), w(at[0].w, at[1].w, at[2].w);
    // The part in front of the viewer and between the depth planes, as weights of the corners.
    float3 b_in[10] = {{ float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1) }};
    float d[10];
    uint n = 3;
    float least = 1e-6f * max3(abs(w.x), abs(w.y), abs(w.z));
    for (uint i = 0; i < n; i++) d[i] = dot(b_in[i], w) - least;
    n = clip(b_in, d, n);
    {planes}
    if (n < 3) return;
    float2 q[10];
    float nearest = INFINITY, area = 0;
    for (uint i = 0; i < n; i++) {{
        float w_here = dot(b_in[i], w);
        q[i] = (b_in[i].x * at[0].xy + b_in[i].y * at[1].xy + b_in[i].z * at[2].xy) / w_here;
        nearest = min(nearest, 1 / w_here);
    }}
    for (uint i = 1; i + 1 < n; i++) {{
        float2 e = q[i] - q[0], f = q[i + 1] - q[0];
        area += e.x * f.y - e.y * f.x;
    }}
    if (area == 0 || !isfinite(area)) return;
    bool turned = area < 0;
    if (turned) for (uint i = 0; i < n / 2; i++) {{ float2 t = q[i]; q[i] = q[n - 1 - i]; q[n - 1 - i] = t; }}
    // Without edges of no length.
    uint kept = 0;
    for (uint i = 0; i < n; i++) if (any(q[i] != q[i + 1 == n ? 0 : i + 1])) q[kept++] = q[i];
    n = kept;
    if (n < 3) return;

    const float2 half_pixel = {half:?}f / viewports[{which}];
    // Which corner of the pixel is on an edge's outer side: quadrants, counterclockwise.
    auto quadrant = [&](uint i) {{
        float2 e = q[i + 1 == n ? 0 : i + 1] - q[i], o(e.y, -e.x);
        return o.x > 0 ? (o.y >= 0 ? 0u : 3u) : (o.y > 0 ? 1u : o.x < 0 ? 2u : 3u);
    }};
    const float2 corners[4] = {{ float2(1, 1), float2(-1, 1), float2(-1, -1), float2(1, -1) }};
    float2 hull[10];
    uint m = 0, before = quadrant(n - 1);
    for (uint i = 0; i < n; i++) {{
        uint after = quadrant(i);
        for (uint c = before;; c = (c + 1) % 4) {{
            if (m < 10) hull[m++] = q[i] + corners[c] * half_pixel;
            if (c == after) break;
        }}
        before = after;
    }}
"
        )
    } else {
        "    const bool turned = false;\n    const uint m = 3;".to_owned()
    };
    let place = if grow {
        format!(
            r"    // Solves for the corners' weights at a point of the screen.
    const float3 h[3] = {{ at[0].xyw, at[1].xyw, at[2].xyw }};
    const float3 c0 = cross(h[1], h[2]), c1 = cross(h[2], h[0]), c2 = cross(h[0], h[1]);
    const float det = dot(h[0], c0);
    if (det == 0) return;
    for (uint i = 0; i < m; i++) {{
        const float3 p(hull[i], 1), over = float3(dot(c0, p), dot(c1, p), dot(c2, p)) / det;
        const float3 screen = over * w;
        // 1/w, which mustn't pass the horizon however steep the triangle is.
        const float far = max(over.x + over.y + over.z, nearest * 0.5f);
        const float3 b = over / far;
        VertexOut o;
        o.position = float4(hull[i] / far, dot(b, z), 1 / far);
{give}
        out.set_vertex(first_vertex + i, o);
    }}
"
        )
    } else {
        format!(
            r"    for (uint i = 0; i < 3; i++) {{
        const float3 b(i == 0, i == 1, i == 2), screen = b;
        (void)b; (void)screen;
        VertexOut o;
        o.position = at[i];
{give}
        out.set_vertex(first_vertex + i, o);
    }}
"
        )
    };
    let _ = write!(
        s,
        r"
struct Payload {{ uint count, first, tessellated, instance, threads; uchar data[16236]; }};
struct Uniforms {{ ushort index_type; uchar topology; uchar rest[21]; }};
struct Recorded {{ ulong counts; ulong vertices; ulong blocks; uint slots; }};
static void triangle_out({args}, constant float2 *viewports, thread Out &out, uint3 grid, uint3 group, uint lane)
{{
{find}
    const float4 at[3] = {{ {}, {}, {} }};
{shape}
{load}
    const uint first_vertex = lane * {vertices}, first_triangle = lane * {triangles};
{place}    PrimitiveOut p;
    p.id = {number};
    {}{}
    for (uint i = 0; i + 2 < m; i++) {{
        const uint t = first_triangle + i;
        out.set_primitive(t, p);
        out.set_index(3 * t, first_vertex);
        out.set_index(3 * t + 1, first_vertex + i + (turned ? 2 : 1));
        out.set_index(3 * t + 2, first_vertex + i + (turned ? 1 : 2));
    }}
}}
[[mesh]] void doors_conservative({args}, constant float2 *viewports [[buffer({VIEWPORTS_SLOT})]], Out out,
    uint3 grid [[thread_position_in_grid]], uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{{
    if (lane == 0) out.set_primitive_count({});
    // Triangles that aren't there have no area.
    for (uint i = 0; i < 3 * {triangles}; i++) out.set_index(lane * 3 * {triangles} + i, lane * {vertices});
    triangle_out({}, viewports, out, grid, group, lane);
}}
",
        read(0),
        read(1),
        read(2),
        set("layer", layer),
        set("viewport", viewport),
        TRIANGLES * triangles,
        if matches!(from, From::Payload { .. }) { "in, u" } else { "r" },
    );
    // The attributes are the entry point's.
    let call = s.find("static void triangle_out(").ok_or("no function")?;
    let entry = s.find("[[mesh]] void").ok_or("no function")?;
    let helper = s[call..entry].replace(" [[payload]]", "").replace(" [[buffer(5)]]", "");
    s.replace_range(call..entry, &helper);
    Ok(s)
}
