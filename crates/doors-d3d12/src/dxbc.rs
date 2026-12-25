//! Shader model 5 bytecode (DXBC, `SHEX`/`SHDR`) to Metal source.
//!
//! Metal Shader Converter takes only DXIL, and D3D12 games of the shader model 5.1 era (and the
//! built-in shaders of some later ones) ship DXBC. This translates vertex, pixel and compute
//! shaders to Metal source that binds exactly as converted DXIL does, so the rest of Doors, and
//! the other stages of a pipeline, can't tell the difference:
//! - the top-level argument buffer at buffer 2, laid out by the root signature, with 24-byte
//!   descriptors ([`crate::resource::Descriptor`]) behind each table;
//! - vertex inputs as attributes from 11, named after their semantics (`position0`);
//! - values between stages as `[[user(texcoord0)]]`, semantic and index in lowercase.
//!
//! Every register is a `uint4` holding bits, as in DXBC itself; each operation reinterprets its
//! operands. Metal's optimizer sees through that. Pure data, no Metal.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::root_signature::{ParameterKind, RootSignature, View};

/// Where vertex attributes start (`kIRStageInAttributeStartIndex`).
const FIRST_ATTRIBUTE: u32 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Pixel,
    Vertex,
    Compute,
    /// These become functions of a mesh pipeline's: [`translate_stage`].
    Geometry,
    Hull,
    Domain,
}

/// A translated shader.
#[derive(Debug, Clone)]
pub struct Translated {
    pub source: String,
    pub kind: Kind,
    pub threadgroup: Option<[u32; 3]>,
    /// Vertex shaders: each input's semantic and the attribute it reads.
    pub vertex_inputs: Vec<(String, u32)>,
}

type Result<T> = std::result::Result<T, String>;

/// Whether `bytes` is a container whose code is DXBC, not DXIL.
pub fn is_dxbc(bytes: &[u8]) -> bool {
    bytes.get(..4) == Some(b"DXBC") && part(bytes, b"DXIL").is_none() && code_part(bytes).is_some()
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

/// The contents of a container part.
fn part<'a>(bytes: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let parts = u32_at(bytes, 28)? as usize;
    (0..parts.min(64)).find_map(|i| {
        let at = u32_at(bytes, 32 + 4 * i)? as usize;
        if bytes.get(at..at + 4)? != name {
            return None;
        }
        bytes.get(at + 8..(at + 8).checked_add(u32_at(bytes, at + 4)? as usize)?)
    })
}

fn code_part(bytes: &[u8]) -> Option<&[u8]> {
    part(bytes, b"SHEX").or_else(|| part(bytes, b"SHDR"))
}

/// One element of an input or output signature.
#[derive(Debug, Clone)]
pub(crate) struct Element {
    pub name: String,
    pub index: u32,
    /// The stream a geometry shader emits it to.
    pub stream: u32,
    /// `D3D_REGISTER_COMPONENT_TYPE`: 1 uint, 2 sint, 3 float.
    pub ty: u32,
    pub register: u32,
    pub mask: u8,
}

impl Element {
    /// The semantic as the converter names it: lowercase, index appended.
    pub(crate) fn key(&self) -> String {
        format!("{}{}", self.name.to_lowercase(), self.index)
    }
    pub(crate) fn ident(&self) -> String {
        let k: String = self.key().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        if k.starts_with(|c: char| c.is_ascii_digit()) { format!("s_{k}") } else { k }
    }
    pub(crate) fn is(&self, sv: &str) -> bool {
        self.name.eq_ignore_ascii_case(sv)
    }
    pub(crate) fn scalar(&self) -> &'static str {
        match self.ty {
            1 => "uint",
            2 => "int",
            _ => "float",
        }
    }
    pub(crate) fn comps(&self) -> Vec<usize> {
        (0..4).filter(|c| self.mask >> c & 1 != 0).collect()
    }
}

/// A line of a signature: semantic, index, register and mask.
pub(crate) type Register = (String, u32, u32, u8);

pub(crate) fn output_registers(container: &[u8]) -> Result<Vec<Register>> {
    registers(signature(container, &[(b"OSG1", 32, 4), (b"OSG5", 28, 4), (b"OSGN", 24, 0)])?)
}

pub(crate) fn input_registers(container: &[u8]) -> Result<Vec<Register>> {
    registers(signature(container, &[(b"ISG1", 32, 4), (b"ISGN", 24, 0)])?)
}

fn registers(elements: Vec<Element>) -> Result<Vec<Register>> {
    Ok(elements.into_iter().map(|e| (e.name, e.index, e.register, e.mask)).collect())
}

fn signature(bytes: &[u8], names: &[(&[u8; 4], usize, usize)]) -> Result<Vec<Element>> {
    for (name, stride, skip) in names {
        let Some(p) = part(bytes, name) else { continue };
        let bad = || format!("bad {} part", String::from_utf8_lossy(*name));
        let count = u32_at(p, 0).ok_or_else(bad)? as usize;
        return (0..count.min(64))
            .map(|i| {
                let at = 8 + i * stride + skip;
                let f = |k: usize| u32_at(p, at + 4 * k).ok_or_else(bad);
                let text = p.get(f(0)? as usize..).ok_or_else(bad)?;
                let name = text.iter().take_while(|&&c| c != 0).map(|&c| c as char).collect();
                let stream = if *skip == 0 { 0 } else { u32_at(p, at - skip).ok_or_else(bad)? };
                Ok(Element { name, stream, index: f(1)?, ty: f(3)?, register: f(4)?, mask: (f(5)? & 0xf) as u8 })
            })
            .collect();
    }
    Ok(Vec::new())
}

/// `D3D10_SB_OPERAND_TYPE` values this reads.
mod op_type {
    pub const TEMP: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const OUTPUT: u32 = 2;
    pub const INDEXABLE_TEMP: u32 = 3;
    pub const IMMEDIATE32: u32 = 4;
    pub const SAMPLER: u32 = 6;
    pub const RESOURCE: u32 = 7;
    pub const CONSTANT_BUFFER: u32 = 8;
    pub const IMMEDIATE_CONSTANT_BUFFER: u32 = 9;
    pub const OUTPUT_DEPTH: u32 = 12;
    pub const NULL: u32 = 13;
    pub const INPUT_PRIMITIVE_ID: u32 = 11;
    pub const RASTERIZER: u32 = 14;
    pub const OUTPUT_COVERAGE: u32 = 15;
    pub const OUTPUT_CONTROL_POINT_ID: u32 = 22;
    pub const FORK_INSTANCE_ID: u32 = 23;
    pub const JOIN_INSTANCE_ID: u32 = 24;
    pub const INPUT_CONTROL_POINT: u32 = 25;
    pub const OUTPUT_CONTROL_POINT: u32 = 26;
    pub const PATCH_CONSTANT: u32 = 27;
    pub const DOMAIN_POINT: u32 = 28;
    pub const UAV: u32 = 30;
    pub const TGSM: u32 = 31;
    pub const THREAD_ID: u32 = 32;
    pub const THREAD_GROUP_ID: u32 = 33;
    pub const THREAD_ID_IN_GROUP: u32 = 34;
    pub const INPUT_COVERAGE: u32 = 35;
    pub const THREAD_ID_IN_GROUP_FLATTENED: u32 = 36;
    pub const GS_INSTANCE_ID: u32 = 37;
    pub const OUTPUT_DEPTH_GE: u32 = 38;
    pub const OUTPUT_DEPTH_LE: u32 = 39;
}

#[derive(Debug, Clone)]
struct Index {
    imm: u32,
    rel: Option<Box<Operand>>,
}

#[derive(Debug, Clone)]
struct Operand {
    ty: u32,
    /// 1, 4, or 0 components.
    comps: u32,
    /// 0 mask, 1 swizzle, 2 one component.
    mode: u32,
    sel: u32,
    neg: bool,
    abs: bool,
    index: Vec<Index>,
    imm: [u32; 4],
}

impl Operand {
    fn mask(&self) -> Vec<usize> {
        match (self.comps, self.mode) {
            (4, 0) => (0..4).filter(|c| self.sel >> c & 1 != 0).collect(),
            (1, _) => vec![0],
            _ => Vec::new(),
        }
    }
    /// Which source component feeds component `c`.
    fn swizzle(&self, c: usize) -> usize {
        match (self.comps, self.mode) {
            (4, 1) => (self.sel >> (2 * c) & 3) as usize,
            (4, 2) => (self.sel & 3) as usize,
            (4, 0) => c,
            _ => 0,
        }
    }
    fn imm_index(&self, i: usize) -> u32 {
        self.index.get(i).map_or(0, |x| x.imm)
    }
}

struct Cursor<'a> {
    t: &'a [u32],
    at: usize,
}

impl Cursor<'_> {
    fn next(&mut self) -> Result<u32> {
        let v = *self.t.get(self.at).ok_or("bytecode ends mid-instruction")?;
        self.at += 1;
        Ok(v)
    }

    fn operand(&mut self) -> Result<Operand> {
        let tok = self.next()?;
        let comps = match tok & 3 {
            0 => 0,
            1 => 1,
            2 => 4,
            _ => return Err("N-component operand".into()),
        };
        let mut o = Operand {
            ty: tok >> 12 & 0xff,
            comps,
            mode: tok >> 2 & 3,
            sel: tok >> 4 & 0xff,
            neg: false,
            abs: false,
            index: Vec::new(),
            imm: [0; 4],
        };
        let mut more = tok >> 31 != 0;
        while more {
            let e = self.next()?;
            more = e >> 31 != 0;
            if e & 0x3f == 1 {
                let m = e >> 6 & 0xff;
                o.neg = m & 1 != 0;
                o.abs = m & 2 != 0;
            }
        }
        if o.ty == op_type::IMMEDIATE32 {
            for v in o.imm.iter_mut().take(comps as usize) {
                *v = self.next()?;
            }
            return Ok(o);
        }
        for d in 0..(tok >> 20 & 3) {
            let rep = tok >> (22 + 3 * d) & 7;
            let imm = match rep {
                0 | 3 => self.next()?,
                1 | 4 => {
                    self.next()?;
                    self.next()?
                }
                _ => 0,
            };
            let rel = if rep >= 2 { Some(Box::new(self.operand()?)) } else { None };
            o.index.push(Index { imm, rel });
        }
        Ok(o)
    }
}

/// A resource, sampler, UAV or constant buffer declaration.
#[derive(Debug, Clone)]
struct Binding {
    lower: u32,
    upper: u32,
    space: u32,
    /// `D3D10_SB_RESOURCE_DIMENSION`; 0 for raw and structured buffers.
    dim: u32,
    /// `float`, `int` or `uint`.
    ty: &'static str,
    stride: u32,
    /// `globallycoherent` UAVs: writes reach other threadgroups at barriers.
    coherent: bool,
}

#[derive(Debug, Clone, Copy)]
struct Shared {
    bytes: u32,
    stride: u32,
}

/// How a binding is reached from the root arguments.
enum Place {
    /// The descriptor table whose address is at this offset, and the first register's index.
    Table { offset: u32, first: u32 },
    /// A GPU address at this offset.
    Root { offset: u32 },
    /// Root constants at this offset.
    Constants { offset: u32 },
}

/// What a geometry, hull or domain shader declares of itself.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Shape {
    /// `D3D_PRIMITIVE`: 1 point, 2 line, 3 triangle, 6 and 7 with adjacency.
    pub input_primitive: u32,
    /// `D3D_PRIMITIVE_TOPOLOGY`: 1 points, 3 a line strip, 5 a triangle strip.
    pub topology: u32,
    pub max_vertices: u32,
    pub instances: u32,
    pub input_points: u32,
    pub output_points: u32,
    /// `D3D_TESSELLATOR_DOMAIN`: 1 isoline, 2 triangle, 3 quad.
    pub domain: u32,
    /// `D3D_TESSELLATOR_PARTITIONING`: 1 integer, 2 powers of two, 3 fractional odd, 4 even.
    pub partitioning: u32,
    /// `D3D_TESSELLATOR_OUTPUT_PRIMITIVE`: 1 point, 2 line, 3 clockwise triangles, 4 the others.
    pub output_primitive: u32,
    pub max_factor: f32,
    phase_instances: u32,
}

/// A phase of a hull shader, as a function.
#[derive(Debug, Clone)]
pub(crate) struct Phase {
    pub name: String,
    pub control_points: bool,
    pub instances: u32,
}

/// A shader as functions for [`crate::dxbc_mesh`] to call: `main_`, or a hull shader's phases.
#[derive(Debug, Clone)]
pub(crate) struct StageFunctions {
    pub source: String,
    pub inputs: Vec<Element>,
    pub outputs: Vec<Element>,
    /// A hull or domain shader's patch constants.
    pub patch: Vec<Element>,
    pub shape: Shape,
    pub phases: Vec<Phase>,
}

struct Translator<'a> {
    kind: Kind,
    sm51: bool,
    rs: &'a RootSignature,
    offsets: &'a [u32],
    static_samplers: Option<u32>,
    /// Min/max samplers to work out here.
    filters: &'a crate::dxil_filter::Filters,
    inputs: Vec<Element>,
    outputs: Vec<Element>,
    cbvs: BTreeMap<u32, Binding>,
    srvs: BTreeMap<u32, Binding>,
    uavs: BTreeMap<u32, Binding>,
    samplers: BTreeMap<u32, Binding>,
    shared: BTreeMap<u32, Shared>,
    /// UAVs the code reads or does atomics on.
    uav_reads: BTreeSet<u32>,
    interpolation: BTreeMap<u32, u32>,
    input_regs: BTreeSet<u32>,
    temps: u32,
    indexable: Vec<(u32, u32)>,
    icb: Vec<u32>,
    threadgroup: Option<[u32; 3]>,
    shape: Shape,
    early_depth: bool,
    used: BTreeSet<u32>,
    outputs_to: &'a crate::logic::Outputs,
    body: String,
    depth: usize,
    /// Locals named so far.
    tmp: u32,
}

const XYZW: [char; 4] = ['x', 'y', 'z', 'w'];

fn vec_ty(scalar: &str, n: usize) -> String {
    if n == 1 { scalar.to_owned() } else { format!("{scalar}{n}") }
}

fn comps_text(c: &[usize]) -> String {
    c.iter().map(|&i| XYZW[i]).collect()
}

/// Translates `bytes` (a DXBC container). `offsets` are the root parameters' offsets in the
/// top-level argument buffer and `static_samplers` its static-sampler table's, as
/// [`crate::shader::RootLayout`] has them.
pub fn translate(
    bytes: &[u8],
    entry: &str,
    rs: &RootSignature,
    offsets: &[u32],
    static_samplers: Option<u32>,
    filters: &crate::dxil_filter::Filters,
    outputs_to: &crate::logic::Outputs,
) -> Result<Translated> {
    let (mut t, tokens) = Translator::new(bytes, rs, offsets, static_samplers, filters, outputs_to)?;
    let (kind, tokens) = (t.kind, tokens.as_slice());
    if matches!(kind, Kind::Geometry | Kind::Hull | Kind::Domain) {
        return Err(format!("a DXBC {kind:?} shader outside a pipeline of them"));
    }
    // Two passes: the first learns which UAVs are read, which decides their access mode.
    t.program(tokens)?;
    t.body.clear();
    t.depth = 1;
    t.tmp = 0;
    t.program(tokens)?;
    let source = t.finish(entry)?;
    let vertex_inputs = if kind == Kind::Vertex {
        t.stage_inputs().iter().enumerate().map(|(i, e)| (e.key(), FIRST_ATTRIBUTE + i as u32)).collect()
    } else {
        Vec::new()
    };
    Ok(Translated { source, kind, threadgroup: t.threadgroup, vertex_inputs })
}

/// An expression's element type.
#[derive(Clone, Copy, PartialEq)]
enum Ty {
    F,
    I,
    U,
}

impl Ty {
    fn name(self) -> &'static str {
        match self {
            Ty::F => "float",
            Ty::I => "int",
            Ty::U => "uint",
        }
    }
}

/// Translates a vertex, geometry, hull or domain shader to functions in a namespace.
pub(crate) fn translate_stage(
    bytes: &[u8],
    namespace: &str,
    rs: &RootSignature,
    offsets: &[u32],
    static_samplers: Option<u32>,
    filters: &crate::dxil_filter::Filters,
) -> Result<StageFunctions> {
    let outputs_to = crate::logic::Outputs::default();
    let (mut t, tokens) = Translator::new(bytes, rs, offsets, static_samplers, filters, &outputs_to)?;
    // A hull shader's declarations, then its phases; or the whole shader.
    let mut parts = vec![0];
    if t.kind == Kind::Hull {
        let mut at = 0;
        while at < tokens.len() {
            if matches!(tokens[at] & 0x7ff, 114..=116) {
                parts.push(at);
            }
            let len = if tokens[at] & 0x7ff == 53 { *tokens.get(at + 1).unwrap_or(&2) } else { tokens[at] >> 24 & 0x7f };
            at += len.max(1) as usize;
        }
    }
    let end = |i: usize| parts.get(i + 1).copied().unwrap_or(tokens.len());
    let (mut functions, mut phases) = (String::new(), Vec::new());
    // Twice, as `translate` does.
    for _ in 0..2 {
        functions.clear();
        phases.clear();
        t.tmp = 0;
        for (i, &from) in parts.iter().enumerate() {
            t.body.clear();
            t.depth = 1;
            t.temps = 0;
            t.indexable.clear();
            t.shape.phase_instances = 1;
            t.program(&tokens[from..end(i)])?;
            let is = tokens.get(from).map_or(0, |t| t & 0x7ff);
            let (name, params) = match t.kind {
                Kind::Vertex => ("main_".to_owned(), "thread uint4 *v, thread uint4 *o"),
                Kind::Geometry => ("main_".to_owned(), "GS_INPUTS v, thread uint4 *o, thread Out &out, thread Emitter &g, uint primitive_id, uint gs_instance"),
                Kind::Domain => ("main_".to_owned(), "DS_POINTS vicp, DS_CONSTANTS vpc, float3 domain, thread uint4 *o, uint primitive_id"),
                Kind::Hull if i == 0 => continue,
                Kind::Hull if is == 114 => ("points".to_owned(), "HS_INPUTS vicp, thread uint4 *o, uint point_id, uint primitive_id"),
                Kind::Hull => (format!("phase{i}"), "HS_INPUTS vicp, HS_POINTS vocp, thread uint4 *vpc, thread uint4 *o, uint phase_id, uint primitive_id"),
                k => return Err(format!("a {k:?} shader before the rasterizer")),
            };
            phases.push(Phase { name: name.clone(), control_points: is == 114, instances: t.shape.phase_instances });
            let _ = writeln!(functions, "static void {name}(constant uchar *top, {params})\n{{\n    (void)top;");
            for i in 0..t.temps {
                let _ = writeln!(functions, "    uint4 r{i} = 0;");
            }
            for (id, n) in &t.indexable {
                let _ = writeln!(functions, "    uint4 x{id}[{n}] = {{}};");
            }
            functions.push_str(&t.body.replace("return RETURN_VALUE;", "return;"));
            functions.push_str("}\n");
        }
    }
    let source = format!("namespace {namespace} {{\n{}{functions}}}\n", t.constants());
    let mut shape = t.shape;
    shape.instances = shape.instances.max(1);
    let mut inputs = t.inputs.clone();
    inputs.retain(|e| t.kind != Kind::Vertex || t.input_regs.contains(&e.register));
    let patch = signature(bytes, &[(b"PSG1", 32, 4), (b"PCSG", 24, 0)])?;
    Ok(StageFunctions { source, inputs, outputs: t.outputs.clone(), patch, shape, phases })
}

/// What the source of [`translate_stage`]'s functions goes after.
pub(crate) fn prelude() -> &'static str {
    use crate::dxil_samples::{PATTERNS, packed};
    static WITH_PATTERNS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let of = |p: &[(i32, i32)]| format!("uint2({}u, {}u)", packed(p, false), packed(p, true));
        let [one, two, four, eight] = PATTERNS.map(of);
        PRELUDE.replace("SAMPLE_PATTERNS", &format!("count == 2 ? {two} : count == 4 ? {four} : count == 8 ? {eight} : {one}"))
    });
    &WITH_PATTERNS
}

/// Each element a pixel shader reads, and its `D3D10_SB_INTERPOLATION_MODE`.
pub(crate) fn pixel_inputs(bytes: &[u8]) -> Result<Vec<(Element, u32)>> {
    let code = code_part(bytes).ok_or("no SHEX or SHDR part")?;
    let tokens: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
    let mut modes = BTreeMap::new();
    let mut at = 2;
    while let Some(&tok) = tokens.get(at) {
        let len = if tok & 0x7ff == 53 { *tokens.get(at + 1).unwrap_or(&2) } else { tok >> 24 & 0x7f }.max(1) as usize;
        if tok & 0x7ff == 98 {
            let o = Cursor { t: tokens.get(at..at + len).ok_or("bytecode ends mid-instruction")?, at: 1 }.operand()?;
            modes.insert(o.imm_index(0), tok >> 11 & 0xf);
        }
        at += len;
    }
    let inputs = signature(bytes, &[(b"ISG1", 32, 4), (b"ISGN", 24, 0)])?;
    Ok(inputs.into_iter().filter_map(|e| modes.get(&e.register).map(|m| (e.clone(), *m))).collect())
}

impl<'a> Translator<'a> {
    /// A translator for a container, and its code.
    fn new(
        bytes: &[u8],
        rs: &'a RootSignature,
        offsets: &'a [u32],
        static_samplers: Option<u32>,
        filters: &'a crate::dxil_filter::Filters,
        outputs_to: &'a crate::logic::Outputs,
    ) -> Result<(Self, Vec<u32>)> {
        let code = code_part(bytes).ok_or("no SHEX or SHDR part")?;
        let tokens: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
        let (&version, &len) = tokens.first().zip(tokens.get(1)).ok_or("empty shader")?;
        let kind = match version >> 16 {
            0 => Kind::Pixel,
            1 => Kind::Vertex,
            5 => Kind::Compute,
            2 => Kind::Geometry,
            3 => Kind::Hull,
            4 => Kind::Domain,
            v => return Err(format!("DXBC program type {v}")),
        };
        let tokens = tokens.get(2..len as usize).ok_or("bytecode shorter than it says")?.to_vec();
        let t = Translator {
            kind,
            sm51: version & 0xff == 0x51,
            rs,
            offsets,
            static_samplers,
            filters,
            inputs: signature(bytes, &[(b"ISG1", 32, 4), (b"ISGN", 24, 0)])?,
            outputs: signature(bytes, &[(b"OSG1", 32, 4), (b"OSG5", 28, 4), (b"OSGN", 24, 0)])?,
            cbvs: BTreeMap::new(),
            srvs: BTreeMap::new(),
            uavs: BTreeMap::new(),
            samplers: BTreeMap::new(),
            shared: BTreeMap::new(),
            uav_reads: BTreeSet::new(),
            interpolation: BTreeMap::new(),
            input_regs: BTreeSet::new(),
            temps: 0,
            indexable: Vec::new(),
            icb: Vec::new(),
            threadgroup: None,
            shape: Shape::default(),
            early_depth: false,
            used: BTreeSet::new(),
            outputs_to,
            body: String::new(),
            depth: 1,
            tmp: 0,
        };
        Ok((t, tokens))
    }
}

impl Translator<'_> {
    /// The immediate constant buffer.
    fn constants(&self) -> String {
        let mut s = String::new();
        if !self.icb.is_empty() {
            let _ = writeln!(s, "constant uint4 icb[] = {{");
            for v in self.icb.chunks(4) {
                let _ = writeln!(s, "    uint4({}),", v.iter().map(|x| format!("0x{x:08x}u")).collect::<Vec<_>>().join(", "));
            }
            s.push_str("};\n\n");
        }
        s
    }

    fn line(&mut self, s: &str) {
        let indent = "    ".repeat(self.depth.max(1));
        let _ = writeln!(self.body, "{indent}{s}");
    }

    fn program(&mut self, tokens: &[u32]) -> Result<()> {
        let mut at = 0;
        while at < tokens.len() {
            let tok = tokens[at];
            let op = tok & 0x7ff;
            if op == 53 {
                // Custom data: its own length, in the next token.
                let len = *tokens.get(at + 1).ok_or("custom data ends early")? as usize;
                let data = tokens.get(at + 2..at + len).ok_or("custom data ends early")?;
                if tok >> 11 == 3 {
                    self.icb = data.to_vec();
                }
                at += len.max(2);
                continue;
            }
            let len = (tok >> 24 & 0x7f) as usize;
            if len == 0 {
                return Err(format!("instruction {op} of no length"));
            }
            let inst = tokens.get(at..at + len).ok_or("instruction past the end")?;
            let (start, locals) = (self.body.len(), self.tmp);
            self.instruction(tok, inst).map_err(|e| format!("opcode {op}: {e}"))?;
            if self.tmp != locals {
                // Locals get their own scope, so `case` labels don't jump over them.
                self.body.insert_str(start, "{\n");
                self.line("}");
            }
            at += len;
        }
        Ok(())
    }

    // Reading operands.

    /// Component `c`'s bits of a register-like operand, as a `uint` expression, or a whole
    /// register when `c` is `None`.
    fn register(&mut self, o: &Operand) -> Result<String> {
        use op_type::*;
        let index = |t: &mut Self, i: usize| -> Result<String> {
            let x = o.index.get(i).ok_or("operand without an index")?.clone();
            t.index_text(&x)
        };
        Ok(match o.ty {
            TEMP => format!("r{}", o.imm_index(0)),
            INPUT => {
                match o.index.len() {
                    1 => format!("v[{}]", index(self, 0)?),
                    // By vertex, then register.
                    2 => format!("{}[{}][{}]", if self.kind == Kind::Hull { "vicp" } else { "v" }, index(self, 0)?, index(self, 1)?),
                    _ => return Err("input operand with several indices".into()),
                }
            }
            OUTPUT => format!("o[{}]", index(self, 0)?),
            INDEXABLE_TEMP => format!("x{}[{}]", o.imm_index(0), index(self, 1)?),
            IMMEDIATE_CONSTANT_BUFFER => format!("icb[{}]", index(self, 0)?),
            CONSTANT_BUFFER => {
                let id = o.imm_index(0);
                let (reg, vec) = if self.sm51 { (Some(index(self, 1)?), index(self, 2)?) } else { (None, index(self, 1)?) };
                let cb = self.cbv(id, reg)?;
                format!("uint4({cb}[{vec}])")
            }
            INPUT_CONTROL_POINT => format!("vicp[{}][{}]", index(self, 0)?, index(self, 1)?),
            OUTPUT_CONTROL_POINT => format!("vocp[{}][{}]", index(self, 0)?, index(self, 1)?),
            PATCH_CONSTANT => format!("vpc[{}]", index(self, 0)?),
            DOMAIN_POINT => "as_type<uint4>(float4(domain, 0))".to_owned(),
            OUTPUT_CONTROL_POINT_ID => "uint4(point_id)".to_owned(),
            FORK_INSTANCE_ID | JOIN_INSTANCE_ID => "uint4(phase_id)".to_owned(),
            GS_INSTANCE_ID => "uint4(gs_instance)".to_owned(),
            THREAD_ID => self.system(o.ty, "uint4(thread_id, 0)"),
            THREAD_GROUP_ID => self.system(o.ty, "uint4(group_id, 0)"),
            THREAD_ID_IN_GROUP => self.system(o.ty, "uint4(local_id, 0)"),
            THREAD_ID_IN_GROUP_FLATTENED => self.system(o.ty, "uint4(local_index)"),
            INPUT_COVERAGE => self.system(o.ty, "uint4(coverage_in)"),
            INPUT_PRIMITIVE_ID => self.system(o.ty, "uint4(primitive_id)"),
            OUTPUT_DEPTH | OUTPUT_DEPTH_GE | OUTPUT_DEPTH_LE => self.system(o.ty, "odepth"),
            OUTPUT_COVERAGE => self.system(o.ty, "omask"),
            other => return Err(format!("operand type {other}")),
        })
    }

    fn system(&mut self, ty: u32, text: &str) -> String {
        self.used.insert(ty);
        text.to_owned()
    }

    fn index_text(&mut self, x: &Index) -> Result<String> {
        Ok(match &x.rel {
            None => x.imm.to_string(),
            Some(r) => {
                let e = self.read(r, &[0], Ty::U)?;
                if x.imm == 0 { e } else { format!("({e} + {}u)", x.imm) }
            }
        })
    }

    /// `o` as a vector of `ty`, one element per destination component in `comps`.
    fn read(&mut self, o: &Operand, comps: &[usize], ty: Ty) -> Result<String> {
        let n = comps.len();
        let mut e = if o.ty == op_type::IMMEDIATE32 {
            let vals: Vec<String> =
                comps.iter().map(|&c| format!("0x{:08x}u", o.imm[if o.comps == 1 { 0 } else { c }])).collect();
            let raw = if n == 1 { vals[0].clone() } else { format!("uint{n}({})", vals.join(", ")) };
            if ty == Ty::U { raw } else { format!("as_type<{}>({raw})", vec_ty(ty.name(), n)) }
        } else {
            let reg = self.register(o)?;
            let sw: Vec<usize> = comps.iter().map(|&c| o.swizzle(c)).collect();
            let raw = format!("{reg}.{}", comps_text(&sw));
            if ty == Ty::U { raw } else { format!("as_type<{}>({raw})", vec_ty(ty.name(), n)) }
        };
        if o.abs {
            e = format!("abs({e})");
        }
        if o.neg {
            e = format!("(-{e})");
        }
        Ok(e)
    }

    /// `o`'s bits where the instruction gives them no type: modifiers mean float ones.
    fn read_bits(&mut self, o: &Operand, comps: &[usize]) -> Result<String> {
        if !o.neg && !o.abs {
            return self.read(o, comps, Ty::U);
        }
        Ok(format!("as_type<{}>({})", vec_ty("uint", comps.len()), self.read(o, comps, Ty::F)?))
    }

    /// The components of `o` as they stand, for scalars and fixed-width vectors.
    fn read_n(&mut self, o: &Operand, n: usize, ty: Ty) -> Result<String> {
        self.read(o, &(0..n).collect::<Vec<_>>(), ty)
    }

    // Writing.

    /// Stores `value` (a vector of `ty`, as wide as the mask) to `dst`.
    fn write(&mut self, dst: &Operand, value: &str, ty: Ty, saturate: bool) -> Result<()> {
        if dst.ty == op_type::NULL {
            return Ok(());
        }
        let mask = if dst.comps == 4 { dst.mask() } else { vec![0] };
        if mask.is_empty() {
            return Ok(());
        }
        let n = mask.len();
        let v = if saturate && ty == Ty::F { format!("saturate({value})") } else { value.to_owned() };
        let bits = if ty == Ty::U { v } else { format!("as_type<{}>({v})", vec_ty("uint", n)) };
        let reg = self.register(dst)?;
        let scalar_target = dst.comps != 4 && !matches!(dst.ty, op_type::OUTPUT | op_type::TEMP);
        if scalar_target {
            self.line(&format!("{reg} = {bits};"));
        } else {
            self.line(&format!("{reg}.{} = {bits};", comps_text(&mask)));
        }
        Ok(())
    }

    fn dst_comps(dst: &Operand) -> Vec<usize> {
        if dst.comps == 4 { dst.mask() } else { vec![0] }
    }

    // Bindings.

    fn visible(&self, v: u32) -> bool {
        // D3D12_SHADER_VISIBILITY: 0 all, 1 vertex, 5 pixel. Compute signatures use 0.
        v == 0 || v == match self.kind {
            Kind::Vertex => 1,
            Kind::Pixel => 5,
            Kind::Compute => 0,
            Kind::Hull => 2,
            Kind::Domain => 3,
            Kind::Geometry => 4,
        }
    }

    fn place(&self, view: View, register: u32, space: u32) -> Result<Place> {
        for (p, &offset) in self.rs.parameters.iter().zip(self.offsets) {
            if !self.visible(p.visibility) {
                continue;
            }
            match &p.kind {
                ParameterKind::Constants { register: r, space: s, .. } if view == View::Cbv && (*r, *s) == (register, space) => {
                    return Ok(Place::Constants { offset });
                }
                ParameterKind::Descriptor { view: v, register: r, space: s, .. } if *v == view && (*r, *s) == (register, space) => {
                    return Ok(Place::Root { offset });
                }
                ParameterKind::Table(ranges) => {
                    let mut next = 0u32;
                    for r in ranges {
                        let start = if r.offset == u32::MAX { next } else { r.offset };
                        next = start.saturating_add(r.count);
                        let inside = register >= r.base_register && (r.count == u32::MAX || register - r.base_register < r.count);
                        if r.view == view && r.space == space && inside {
                            return Ok(Place::Table { offset, first: start + (register - r.base_register) });
                        }
                    }
                }
                _ => {}
            }
        }
        if view == View::Sampler
            && let Some(i) =
                self.rs.static_samplers.iter().position(|s| self.visible(s.visibility) && (s.register, s.space) == (register, space))
        {
            let offset = self.static_samplers.ok_or("static samplers without a table")?;
            return Ok(Place::Table { offset, first: i as u32 });
        }
        Err(format!("the root signature has no {view:?} register {register} space {space}"))
    }

    /// A descriptor's address expression (`const device T *`), for a table place.
    fn descriptor(offset: u32, first: u32, rel: &str, entry: &str) -> String {
        let at = if rel.is_empty() { format!("{first}u") } else { format!("({first}u + {rel})") };
        format!("table<{entry}>(top, {offset}u)[{at}]")
    }

    /// Where a register operand's binding is, with the index into its range when it's dynamic.
    fn locate(&mut self, b: &Binding, view: View, reg: Option<String>) -> Result<(Place, String)> {
        let place = self.place(view, b.lower, b.space)?;
        // A shader model 5.1 index is an absolute register number.
        let rel = match reg {
            Some(r) if b.lower != b.upper => {
                if let Ok(n) = r.parse::<u32>() {
                    let n = n.saturating_sub(b.lower);
                    if n == 0 { String::new() } else { format!("{n}u") }
                } else if b.lower == 0 {
                    r
                } else {
                    format!("({r} - {}u)", b.lower)
                }
            }
            _ => String::new(),
        };
        Ok((place, rel))
    }

    fn cbv(&mut self, id: u32, reg: Option<String>) -> Result<String> {
        let b = self.cbvs.get(&id).cloned().ok_or(format!("constant buffer {id} isn't declared"))?;
        let (place, rel) = self.locate(&b, View::Cbv, reg)?;
        Ok(match place {
            Place::Constants { offset } => format!("((constant packed_uint4 *)(top + {offset}u))"),
            Place::Root { offset } => format!("buffer_at(root_address(top, {offset}u))"),
            Place::Table { offset, first } => {
                format!("buffer_at({}.va)", Self::descriptor(offset, first, &rel, "View"))
            }
        })
    }

    /// The binding an SRV or UAV operand names, with its place.
    fn bound(&mut self, o: &Operand) -> Result<(Binding, Place, String)> {
        let id = o.imm_index(0);
        let (view, b) = match o.ty {
            op_type::RESOURCE => (View::Srv, self.srvs.get(&id)),
            op_type::UAV => (View::Uav, self.uavs.get(&id)),
            op_type::SAMPLER => (View::Sampler, self.samplers.get(&id)),
            t => return Err(format!("operand type {t} as a resource")),
        };
        let b = b.cloned().ok_or(format!("resource {id} isn't declared"))?;
        let reg = match (self.sm51, o.index.get(1)) {
            (true, Some(x)) => Some(self.index_text(&x.clone())?),
            _ => None,
        };
        let (place, rel) = self.locate(&b, view, reg)?;
        Ok((b, place, rel))
    }

    /// A texture handle: Metal type `ty`, e.g. `texture2d<float>`, or `depth2d<float>`.
    fn texture(&mut self, o: &Operand, depth: bool) -> Result<(Binding, String)> {
        let (b, place, rel) = self.bound(o)?;
        let ty = self.texture_type(o, &b, depth)?;
        let Place::Table { offset, first } = place else { return Err("a texture outside a descriptor table".into()) };
        let e = format!("{}.t", Self::descriptor(offset, first, &rel, &format!("Texture<{ty}>")));
        Ok((b, e))
    }

    fn texture_type(&self, o: &Operand, b: &Binding, depth: bool) -> Result<String> {
        if o.ty == op_type::UAV {
            let access = match self.uav_reads.contains(&o.imm_index(0)) {
                true if b.coherent => "read_write, memory_coherence_device",
                true => "read_write",
                false if b.coherent => "write, memory_coherence_device",
                false => "write",
            };
            let shape = match b.dim {
                1 => "texture_buffer",
                2 | 3 => "texture2d",
                5 => "texture3d",
                7 | 8 => "texture2d_array",
                d => return Err(format!("UAV dimension {d}")),
            };
            return Ok(format!("{shape}<{}, access::{access}>", b.ty));
        }
        if depth {
            return Ok(match b.dim {
                2 | 3 => "depth2d<float>",
                6 => "depthcube<float>",
                7 | 8 => "depth2d_array<float>",
                10 => "depthcube_array<float>",
                d => return Err(format!("comparison sampling of dimension {d}")),
            }
            .into());
        }
        let shape = match b.dim {
            1 => return Ok(format!("texture_buffer<{}, access::read>", b.ty)),
            2 | 3 => "texture2d",
            4 => "texture2d_ms",
            5 => "texture3d",
            6 => "texturecube",
            7 | 8 => "texture2d_array",
            9 => "texture2d_ms_array",
            10 => "texturecube_array",
            d => return Err(format!("resource dimension {d}")),
        };
        Ok(match b.dim {
            4 | 9 => format!("{shape}<{}, access::read>", b.ty),
            _ => format!("{shape}<{}>", b.ty),
        })
    }

    /// A sampler handle, and its LOD bias expression.
    fn sampler(&mut self, o: &Operand) -> Result<(String, String)> {
        let (_, place, rel) = self.bound(o)?;
        let Place::Table { offset, first } = place else { return Err("a sampler outside a descriptor table".into()) };
        let d = Self::descriptor(offset, first, &rel, "Sampler");
        Ok((format!("{d}.s"), format!("{d}.bias")))
    }

    /// A raw or structured buffer: its address (a `ulong`) and its length in bytes.
    fn buffer(&mut self, o: &Operand) -> Result<(Binding, String, String)> {
        let (b, place, rel) = self.bound(o)?;
        Ok(match place {
            Place::Root { offset } => (b, format!("root_address(top, {offset}u)"), "0xffffffffu".into()),
            Place::Table { offset, first } => {
                let d = Self::descriptor(offset, first, &rel, "View");
                (b, format!("{d}.va"), format!("uint({d}.meta)"))
            }
            Place::Constants { .. } => return Err("a buffer view over root constants".into()),
        })
    }

    // Sampling.

    /// Where an operation on a texture of dimension `dim` reads: filtered (`ty` float) in Metal's
    /// argument form, or texels (moved by `off`) otherwise.
    fn coords(&mut self, o: &Operand, dim: u32, ty: Ty, off: [i32; 3]) -> Result<String> {
        let int = ty != Ty::F;
        // Metal has no 1D mips: 1D textures are 2D ones a texel high.
        let (n, layered) = match dim {
            1 | 2 => (1, false),
            3 | 4 => (2, false),
            5 | 6 => (3, false),
            7 => (1, true),
            8 | 9 => (2, true),
            10 => (3, true),
            d => return Err(format!("coordinates for dimension {d}")),
        };
        let v = self.read_n(o, n, ty)?;
        let mut at = match (dim, int) {
            (1, _) => format!("uint({v})"),
            (2 | 7, true) => format!("uint2(uint({v}), 0u)"),
            (2 | 7, false) => format!("float2({v}, 0.5f)"),
            (_, true) => format!("uint{n}({v})"),
            _ => v,
        };
        if int && off != [0; 3] {
            at = match (dim, n) {
                (1, _) => format!("({at} + uint({}))", off[0]),
                (2 | 7, _) => format!("({at} + uint2(int2({}, 0)))", off[0]),
                (_, 3) => format!("({at} + uint3(int3({}, {}, {})))", off[0], off[1], off[2]),
                _ => format!("({at} + uint2(int2({}, {})))", off[0], off[1]),
            };
        }
        if layered {
            let slice = self.read(o, &[n], ty)?;
            let slice = if int { format!("uint({slice})") } else { format!("uint(rint(max({slice}, 0.0f)))") };
            at = format!("{at}, {slice}");
        }
        Ok(at)
    }

    fn offset_arg(dim: u32, off: [i32; 3]) -> String {
        match dim {
            _ if off == [0; 3] => String::new(),
            2 | 7 => format!(", int2({}, 0)", off[0]),
            5 => format!(", int3({}, {}, {})", off[0], off[1], off[2]),
            _ => format!(", int2({}, {})", off[0], off[1]),
        }
    }

    /// Writes a four-component texture result through the resource operand's swizzle.
    fn write_texel(&mut self, dst: &Operand, res: &Operand, value: &str, ty: &str, saturate: bool) -> Result<()> {
        let comps = Self::dst_comps(dst);
        if dst.ty == op_type::NULL || comps.is_empty() {
            return Ok(());
        }
        let sw: Vec<usize> = comps.iter().map(|&c| res.swizzle(c)).collect();
        let t = match ty {
            "int" => Ty::I,
            "uint" => Ty::U,
            _ => Ty::F,
        };
        self.tmp += 1;
        let n = self.tmp;
        self.line(&format!("{ty}4 t{n} = {value};"));
        self.write(dst, &format!("t{n}.{}", comps_text(&sw)), t, saturate)
    }

    // Instructions.

    fn instruction(&mut self, tok: u32, inst: &[u32]) -> Result<()> {
        let op = tok & 0x7ff;
        let sat = tok >> 13 & 1 != 0;
        let nonzero = tok >> 18 & 1 != 0;
        let mut c = Cursor { t: inst, at: 1 };
        let mut off = [0i32; 3];
        let mut more = tok >> 31 != 0;
        while more {
            let e = c.next()?;
            more = e >> 31 != 0;
            if e & 0x3f == 1 {
                let s4 = |v: u32| ((v & 0xf) as i32) << 28 >> 28;
                off = [s4(e >> 9), s4(e >> 13), s4(e >> 17)];
            }
        }
        match op {
            // Component-wise arithmetic, one line each: (operand type, result type, expression).
            0 => self.bin(&mut c, Ty::F, Ty::F, sat, |a, b| format!("({a} + {b})")),
            1 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("({a} & {b})")),
            14 => self.bin(&mut c, Ty::F, Ty::F, sat, |a, b| format!("({a} / {b})")),
            24 => self.cmp(&mut c, Ty::F, "=="),
            29 => self.cmp(&mut c, Ty::F, ">="),
            49 => self.cmp(&mut c, Ty::F, "<"),
            57 => self.cmp(&mut c, Ty::F, "!="),
            32 => self.cmp(&mut c, Ty::U, "=="),
            33 => self.cmp(&mut c, Ty::I, ">="),
            34 => self.cmp(&mut c, Ty::I, "<"),
            39 => self.cmp(&mut c, Ty::U, "!="),
            79 => self.cmp(&mut c, Ty::U, "<"),
            80 => self.cmp(&mut c, Ty::U, ">="),
            25 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("exp2({a})")),
            47 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("log2({a})")),
            26 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("fract({a})")),
            27 => self.un(&mut c, Ty::F, Ty::I, false, |a| format!("to_int({a})")),
            28 => self.un(&mut c, Ty::F, Ty::U, false, |a| format!("to_uint({a})")),
            43 => self.un(&mut c, Ty::I, Ty::F, sat, |a| format!("to_float({a})")),
            86 => self.un(&mut c, Ty::U, Ty::F, sat, |a| format!("to_float({a})")),
            30 => self.bin(&mut c, Ty::I, Ty::I, false, |a, b| format!("({a} + {b})")),
            36 => self.bin(&mut c, Ty::I, Ty::I, false, |a, b| format!("max({a}, {b})")),
            37 => self.bin(&mut c, Ty::I, Ty::I, false, |a, b| format!("min({a}, {b})")),
            40 => self.un(&mut c, Ty::I, Ty::I, false, |a| format!("(-{a})")),
            41 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("({a} << ({b} & 31u))")),
            42 => self.shift_right_signed(&mut c),
            85 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("({a} >> ({b} & 31u))")),
            50 => self.tri(&mut c, Ty::F, Ty::F, sat, |a, b, d| format!("({a} * {b} + {d})")),
            35 => self.tri(&mut c, Ty::I, Ty::I, false, |a, b, d| format!("({a} * {b} + {d})")),
            82 => self.tri(&mut c, Ty::U, Ty::U, false, |a, b, d| format!("({a} * {b} + {d})")),
            51 => self.bin(&mut c, Ty::F, Ty::F, sat, |a, b| format!("fmin({a}, {b})")),
            52 => self.bin(&mut c, Ty::F, Ty::F, sat, |a, b| format!("fmax({a}, {b})")),
            83 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("max({a}, {b})")),
            84 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("min({a}, {b})")),
            54 => self.mov(&mut c, sat),
            55 => self.movc(&mut c, sat),
            56 => self.bin(&mut c, Ty::F, Ty::F, sat, |a, b| format!("({a} * {b})")),
            59 => self.un(&mut c, Ty::U, Ty::U, false, |a| format!("(~{a})")),
            60 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("({a} | {b})")),
            87 => self.bin(&mut c, Ty::U, Ty::U, false, |a, b| format!("({a} ^ {b})")),
            64 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("rint({a})")),
            65 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("floor({a})")),
            66 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("ceil({a})")),
            67 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("trunc({a})")),
            68 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("rsqrt({a})")),
            75 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("sqrt({a})")),
            129 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("(1.0f / {a})")),
            11 | 122 | 123 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("dfdx({a})")),
            12 | 124 | 125 => self.un(&mut c, Ty::F, Ty::F, sat, |a| format!("dfdy({a})")),
            130 => self.un(&mut c, Ty::F, Ty::U, false, |a| format!("to_half({a})")),
            131 => self.un(&mut c, Ty::U, Ty::F, sat, |a| format!("from_half({a})")),
            134 => self.un(&mut c, Ty::U, Ty::U, false, |a| format!("popcount({a})")),
            135 => self.un(&mut c, Ty::U, Ty::U, false, |a| format!("first_hi({a})")),
            136 => self.un(&mut c, Ty::U, Ty::U, false, |a| format!("first_lo({a})")),
            137 => self.un(&mut c, Ty::U, Ty::U, false, |a| format!("first_shi({a})")),
            141 => self.un(&mut c, Ty::U, Ty::U, false, |a| format!("reverse_bits({a})")),
            138 => self.tri(&mut c, Ty::U, Ty::U, false, |w, o, v| format!("ubfe({w}, {o}, {v})")),
            139 => self.tri(&mut c, Ty::U, Ty::U, false, |w, o, v| format!("ibfe({w}, {o}, {v})")),
            140 => self.bfi(&mut c),
            15..=17 => self.dot(&mut c, op as usize - 13, sat),
            38 => self.mul_wide(&mut c, Ty::I),
            81 => self.mul_wide(&mut c, Ty::U),
            78 => self.udiv(&mut c),
            77 => self.sincos(&mut c, sat),
            142 => self.swapc(&mut c),
            132 | 133 => self.carry(&mut c, op == 133),

            // Control flow.
            31 => {
                let o = c.operand()?;
                let e = self.read_n(&o, 1, Ty::U)?;
                self.line(&format!("if ({e} {} 0u) {{", if nonzero { "!=" } else { "==" }));
                self.depth += 1;
                Ok(())
            }
            18 => {
                self.depth -= 1;
                self.line("} else {");
                self.depth += 1;
                Ok(())
            }
            21..=23 => {
                // endif, endloop, endswitch
                self.depth = self.depth.saturating_sub(1).max(1);
                self.line("}");
                Ok(())
            }
            48 => {
                self.line("while (true) {");
                self.depth += 1;
                Ok(())
            }
            2 => {
                self.line("break;");
                Ok(())
            }
            7 => {
                self.line("continue;");
                Ok(())
            }
            3 | 8 | 63 | 13 => {
                let o = c.operand()?;
                let e = self.read_n(&o, 1, Ty::U)?;
                let test = format!("{e} {} 0u", if nonzero { "!=" } else { "==" });
                let what = match op {
                    3 => "break;".to_owned(),
                    8 => "continue;".to_owned(),
                    13 => "discard_fragment();".to_owned(),
                    _ => "return RETURN_VALUE;".to_owned(),
                };
                self.line(&format!("if ({test}) {{ {what} }}"));
                Ok(())
            }
            76 => {
                let o = c.operand()?;
                let e = self.read_n(&o, 1, Ty::U)?;
                self.line(&format!("switch ({e}) {{"));
                self.depth += 1;
                Ok(())
            }
            6 => {
                let o = c.operand()?;
                self.line(&format!("case 0x{:08x}u:", o.imm[0]));
                Ok(())
            }
            10 => {
                self.line("default:");
                Ok(())
            }
            62 => {
                self.line("return RETURN_VALUE;");
                Ok(())
            }
            58 | 113..=116 => Ok(()),
            // Emit, cut, and both, to the first stream or a given one.
            19 | 9 | 20 | 117..=119 => {
                let stream = if op > 100 { c.operand()?.imm_index(0) } else { 0 };
                if stream == 0 {
                    if !matches!(op, 9 | 118) {
                        self.line("emit(out, g, o);");
                    }
                    if !matches!(op, 19 | 117) {
                        self.line("g.start = g.vertices;");
                    }
                }
                Ok(())
            }
            4 | 5 | 44 => Err("subroutines".into()),

            // Resources.
            69..=74 => self.sample(&mut c, op, off, sat),
            109 | 126 | 127 | 128 => self.gather(&mut c, op, off),
            45 => self.load(&mut c, off, false),
            46 => self.load(&mut c, off, true),
            108 => self.query_lod(&mut c, sat),
            61 => self.resinfo(&mut c, tok >> 11 & 3),
            121 => self.bufinfo(&mut c),
            110 => self.sample_pos(&mut c),
            111 => self.sample_info(&mut c, tok >> 11 & 1 != 0),
            163 => self.load_uav(&mut c),
            164 => self.store_uav(&mut c),
            165 => self.load_bytes(&mut c, false),
            167 => self.load_bytes(&mut c, true),
            166 => self.store_bytes(&mut c, false),
            168 => self.store_bytes(&mut c, true),
            169..=177 => self.atomic(&mut c, op, false),
            180..=189 => self.atomic(&mut c, op, true),
            178 | 179 => self.count(&mut c, op == 178),
            190 => {
                let f = tok >> 11 & 0xf;
                let mut flags = Vec::new();
                if f & 2 != 0 {
                    flags.push("mem_flags::mem_threadgroup");
                }
                if f & 12 != 0 {
                    flags.push("mem_flags::mem_device");
                    flags.push("mem_flags::mem_texture");
                }
                let flags = if flags.is_empty() { "mem_flags::mem_none".to_owned() } else { flags.join(" | ") };
                if f & 1 != 0 {
                    self.line(&format!("threadgroup_barrier({flags});"));
                } else {
                    self.line(&format!("atomic_thread_fence({flags}, memory_order_seq_cst, thread_scope_device);"));
                }
                Ok(())
            }

            88..=106 | 143..=162 | 206 => self.declaration(tok, op, &mut c),
            other => Err(format!("unsupported opcode {other}")),
        }
    }

    fn un(&mut self, c: &mut Cursor, from: Ty, to: Ty, sat: bool, f: impl Fn(&str) -> String) -> Result<()> {
        let (d, a) = (c.operand()?, c.operand()?);
        if c.at < c.t.len() {
            return Err("extra operands".into());
        }
        let m = Self::dst_comps(&d);
        if d.ty == op_type::NULL {
            return Ok(());
        }
        let a = self.read(&a, &m, from)?;
        self.write(&d, &f(&a), to, sat)
    }

    fn bin(&mut self, c: &mut Cursor, from: Ty, to: Ty, sat: bool, f: impl Fn(&str, &str) -> String) -> Result<()> {
        let (d, a, b) = (c.operand()?, c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        if d.ty == op_type::NULL {
            return Ok(());
        }
        let (a, b) = (self.read(&a, &m, from)?, self.read(&b, &m, from)?);
        self.write(&d, &f(&a, &b), to, sat)
    }

    fn tri(&mut self, c: &mut Cursor, from: Ty, to: Ty, sat: bool, f: impl Fn(&str, &str, &str) -> String) -> Result<()> {
        let (d, a, b, e) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        if d.ty == op_type::NULL {
            return Ok(());
        }
        let (a, b, e) = (self.read(&a, &m, from)?, self.read(&b, &m, from)?, self.read(&e, &m, from)?);
        self.write(&d, &f(&a, &b, &e), to, sat)
    }

    fn cmp(&mut self, c: &mut Cursor, from: Ty, sign: &str) -> Result<()> {
        let (d, a, b) = (c.operand()?, c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        if d.ty == op_type::NULL {
            return Ok(());
        }
        let (a, b) = (self.read(&a, &m, from)?, self.read(&b, &m, from)?);
        let t = vec_ty("uint", m.len());
        self.write(&d, &format!("select({t}(0u), {t}(0xffffffffu), {a} {sign} {b})"), Ty::U, false)
    }

    fn shift_right_signed(&mut self, c: &mut Cursor) -> Result<()> {
        let (d, a, b) = (c.operand()?, c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        let (a, b) = (self.read(&a, &m, Ty::I)?, self.read(&b, &m, Ty::U)?);
        let t = vec_ty("int", m.len());
        self.write(&d, &format!("({a} >> {t}({b} & 31u))"), Ty::I, false)
    }

    fn mov(&mut self, c: &mut Cursor, sat: bool) -> Result<()> {
        let (d, a) = (c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        // Bits, unless a modifier makes it a float move.
        let ty = if sat || a.neg || a.abs { Ty::F } else { Ty::U };
        let a = self.read(&a, &m, ty)?;
        self.write(&d, &a, ty, sat)
    }

    fn movc(&mut self, c: &mut Cursor, sat: bool) -> Result<()> {
        let (d, t, a, b) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        let ty = if sat || a.neg || a.abs || b.neg || b.abs { Ty::F } else { Ty::U };
        let (t, a, b) = (self.read(&t, &m, Ty::U)?, self.read(&a, &m, ty)?, self.read(&b, &m, ty)?);
        self.write(&d, &format!("select({b}, {a}, {t} != 0u)"), ty, sat)
    }

    fn dot(&mut self, c: &mut Cursor, n: usize, sat: bool) -> Result<()> {
        let (d, a, b) = (c.operand()?, c.operand()?, c.operand()?);
        let (a, b) = (self.read_n(&a, n, Ty::F)?, self.read_n(&b, n, Ty::F)?);
        self.splat(&d, &format!("dot({a}, {b})"), Ty::F, sat)
    }

    /// Writes one value to every masked component.
    fn splat(&mut self, d: &Operand, value: &str, ty: Ty, sat: bool) -> Result<()> {
        let n = Self::dst_comps(d).len();
        self.write(d, &format!("{}({value})", vec_ty(ty.name(), n)), ty, sat)
    }

    fn bfi(&mut self, c: &mut Cursor) -> Result<()> {
        let (d, w, o, a, b) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let m = Self::dst_comps(&d);
        let r: Result<Vec<String>> = [w, o, a, b].iter().map(|x| self.read(x, &m, Ty::U)).collect();
        self.write(&d, &format!("bfi({})", r?.join(", ")), Ty::U, false)
    }

    /// Two destinations computed before either is written, as they may overlap the sources.
    fn two(&mut self, first: (&Operand, String), second: (&Operand, String), ty: Ty) {
        self.tmp += 1;
        let n = self.tmp;
        for (k, (d, e)) in [first, second].into_iter().enumerate() {
            if d.ty == op_type::NULL {
                continue;
            }
            let t = vec_ty(ty.name(), Self::dst_comps(d).len());
            self.line(&format!("{t} t{n}_{k} = {e};"));
        }
    }

    fn write_two(&mut self, a: &Operand, b: &Operand, ty: Ty, sat: bool) -> Result<()> {
        let n = self.tmp;
        self.write(a, &format!("t{n}_0"), ty, sat)?;
        self.write(b, &format!("t{n}_1"), ty, sat)
    }

    fn mul_wide(&mut self, c: &mut Cursor, ty: Ty) -> Result<()> {
        let (hi, lo, a, b) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let (mh, ml) = (Self::dst_comps(&hi), Self::dst_comps(&lo));
        let eh = if hi.ty == op_type::NULL { String::new() } else { format!("mulhi({}, {})", self.read(&a, &mh, ty)?, self.read(&b, &mh, ty)?) };
        let el = if lo.ty == op_type::NULL { String::new() } else { format!("({} * {})", self.read(&a, &ml, ty)?, self.read(&b, &ml, ty)?) };
        self.two((&hi, eh), (&lo, el), ty);
        self.write_two(&hi, &lo, ty, false)
    }

    fn udiv(&mut self, c: &mut Cursor) -> Result<()> {
        let (q, r, a, b) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let (mq, mr) = (Self::dst_comps(&q), Self::dst_comps(&r));
        let eq = if q.ty == op_type::NULL { String::new() } else { format!("udiv({}, {})", self.read(&a, &mq, Ty::U)?, self.read(&b, &mq, Ty::U)?) };
        let er = if r.ty == op_type::NULL { String::new() } else { format!("umod({}, {})", self.read(&a, &mr, Ty::U)?, self.read(&b, &mr, Ty::U)?) };
        self.two((&q, eq), (&r, er), Ty::U);
        self.write_two(&q, &r, Ty::U, false)
    }

    fn sincos(&mut self, c: &mut Cursor, sat: bool) -> Result<()> {
        let (s, k, a) = (c.operand()?, c.operand()?, c.operand()?);
        let (ms, mk) = (Self::dst_comps(&s), Self::dst_comps(&k));
        let es = if s.ty == op_type::NULL { String::new() } else { format!("sin({})", self.read(&a, &ms, Ty::F)?) };
        let ek = if k.ty == op_type::NULL { String::new() } else { format!("cos({})", self.read(&a, &mk, Ty::F)?) };
        self.two((&s, es), (&k, ek), Ty::F);
        self.write_two(&s, &k, Ty::F, sat)
    }

    fn swapc(&mut self, c: &mut Cursor) -> Result<()> {
        let (d0, d1, t, a, b) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let (m0, m1) = (Self::dst_comps(&d0), Self::dst_comps(&d1));
        let e0 = format!("select({}, {}, {} != 0u)", self.read_bits(&a, &m0)?, self.read_bits(&b, &m0)?, self.read(&t, &m0, Ty::U)?);
        let e1 = format!("select({}, {}, {} != 0u)", self.read_bits(&b, &m1)?, self.read_bits(&a, &m1)?, self.read(&t, &m1, Ty::U)?);
        self.two((&d0, e0), (&d1, e1), Ty::U);
        self.write_two(&d0, &d1, Ty::U, false)
    }

    fn carry(&mut self, c: &mut Cursor, sub: bool) -> Result<()> {
        let (d, k, a, b) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let (md, mk) = (Self::dst_comps(&d), Self::dst_comps(&k));
        let (ad, bd) = (self.read(&a, &md, Ty::U)?, self.read(&b, &md, Ty::U)?);
        let sign = if sub { "-" } else { "+" };
        let ek = if k.ty == op_type::NULL {
            String::new()
        } else {
            let (ak, bk) = (self.read(&a, &mk, Ty::U)?, self.read(&b, &mk, Ty::U)?);
            let t = vec_ty("uint", mk.len());
            let test = if sub { format!("{ak} < {bk}") } else { format!("({ak} + {bk}) < {ak}") };
            format!("select({t}(0u), {t}(1u), {test})")
        };
        self.two((&d, format!("({ad} {sign} {bd})")), (&k, ek), Ty::U);
        self.write_two(&d, &k, Ty::U, false)
    }

    /// `sample` 69, `sample_c` 70, `sample_c_lz` 71, `sample_l` 72, `sample_d` 73, `sample_b` 74.
    fn sample(&mut self, c: &mut Cursor, op: u32, off: [i32; 3], sat: bool) -> Result<()> {
        let (d, pos, res, smp) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let compare = matches!(op, 70 | 71);
        let (b, tex) = self.texture(&res, compare)?;
        let (s, bias) = self.sampler(&smp)?;
        let at = self.coords(&pos, b.dim, Ty::F, [0; 3])?;
        let o = Self::offset_arg(b.dim, off);
        let implicit = self.kind == Kind::Pixel;
        let view = tex.strip_suffix(".t").unwrap_or(&tex).to_owned();
        let clamp = format!("min_lod_clamp({view}.min_lod)");
        let mut lod = String::new(); // the level, for a min/max filter
        // A level-of-detail argument only where the texture has one to choose.
        let value = match op {
            69 if implicit => format!("{tex}.sample({s}, {at}, bias({bias}), {clamp}{o})"),
            69 => format!("{tex}.sample({s}, {at}, level(0.0f){o})"),
            72 => {
                let l = c.operand()?;
                let l = self.read_n(&l, 1, Ty::F)?;
                lod = l.clone();
                format!("{tex}.sample({s}, {at}, level({l}){o})")
            }
            74 => {
                let x = c.operand()?;
                let x = self.read_n(&x, 1, Ty::F)?;
                lod = format!("{x} + {tex}.calculate_clamped_lod({s}, {})", if matches!(b.dim, 5) { "AT" } else { "AT.xy" });
                format!("{tex}.sample({s}, {at}, bias({x} + {bias}), {clamp}{o})")
            }
            73 => {
                let (gx, gy) = (c.operand()?, c.operand()?);
                let (g, n) = match b.dim {
                    5 => ("gradient3d", 3),
                    6 | 10 => ("gradientcube", 3),
                    2 | 7 => ("gradient2d", 1),
                    _ => ("gradient2d", 2),
                };
                let (mut x, mut y) = (self.read_n(&gx, n, Ty::F)?, self.read_n(&gy, n, Ty::F)?);
                if n == 1 {
                    (x, y) = (format!("float2({x}, 0.0f)"), format!("float2({y}, 0.0f)"));
                }
                lod = format!("gradient_lod({tex}, {x}, {y})");
                format!("{tex}.sample({s}, {at}, {g}({x}, {y}), {clamp}{o})")
            }
            _ => {
                let r = c.operand()?;
                let r = self.read_n(&r, 1, Ty::F)?;
                let level = if op == 70 && implicit { "" } else { ", level(0)" };
                format!("float4({tex}.sample_compare({s}, {at}, {r}{level}{o}))")
            }
        };
        let value = if !compare && b.ty == "float" && matches!(b.dim, 2 | 3 | 5 | 7 | 8) && self.may_be_min_max(&smp)? {
            // The coordinates are written out again, as calls take them apart.
            let first = if self.coords_layered(b.dim) { at.rsplit_once(", ").map_or(at.as_str(), |(a, _)| a) } else { at.as_str() };
            let lod = match op {
                69 if implicit => format!("{tex}.calculate_clamped_lod({s}, {first})"),
                69 => "0.0f".into(),
                _ => lod.replace("AT.xy", first).replace("AT", first),
            };
            let off = format!("float3({}, {}, {})", off[0], off[1], off[2]);
            format!("(min_max_word({bias}) ? min_max({tex}, {s}, as_type<uint>({bias}), max({lod}, {view}.min_lod), {off}, {at}) : {value})")
        } else {
            value
        };
        self.write_texel(&d, &res, &value, if compare { "float" } else { b.ty }, sat)
    }

    fn coords_layered(&self, dim: u32) -> bool {
        matches!(dim, 7 | 8)
    }

    /// Whether a sampler operand may be a min/max one that the shader has to work out.
    fn may_be_min_max(&mut self, smp: &Operand) -> Result<bool> {
        if self.filters.is_empty() {
            return Ok(false);
        }
        let b = self.samplers.get(&smp.imm_index(0)).cloned().ok_or("an undeclared sampler")?;
        Ok(match self.filters.statics.iter().find(|s| (s.0, s.1) == (b.lower, b.space)) {
            Some(s) => s.2 != 0,
            None => self.filters.heaps,
        })
    }

    /// `gather4` 109, `gather4_c` 126, `gather4_po` 127, `gather4_po_c` 128.
    fn gather(&mut self, c: &mut Cursor, op: u32, off: [i32; 3]) -> Result<()> {
        let (d, pos) = (c.operand()?, c.operand()?);
        let po = if matches!(op, 127 | 128) { Some(c.operand()?) } else { None };
        let (res, smp) = (c.operand()?, c.operand()?);
        let compare = matches!(op, 126 | 128);
        let (b, tex) = self.texture(&res, compare)?;
        let (s, _) = self.sampler(&smp)?;
        let at = self.coords(&pos, b.dim, Ty::F, [0; 3])?;
        let o = match po {
            Some(p) => format!(", {}", self.read_n(&p, 2, Ty::I)?),
            None if off != [0; 3] => Self::offset_arg(b.dim, off),
            // The component comes after the offset, so it has to be spelled out.
            None if matches!(b.dim, 6 | 10) => String::new(),
            None => ", int2(0)".into(),
        };
        let value = if compare {
            let r = c.operand()?;
            let r = self.read_n(&r, 1, Ty::F)?;
            let o = if o == ", int2(0)" { String::new() } else { o };
            format!("{tex}.gather_compare({s}, {at}, {r}{o})")
        } else {
            // The sampler operand selects the component gathered.
            let comp = XYZW[smp.swizzle(0)];
            format!("{tex}.gather({s}, {at}{o}, component::{comp})")
        };
        self.write_texel(&d, &res, &value, if compare { "float" } else { b.ty }, false)
    }

    /// `ld` and `ld_ms`.
    fn load(&mut self, c: &mut Cursor, off: [i32; 3], ms: bool) -> Result<()> {
        let (d, pos, res) = (c.operand()?, c.operand()?, c.operand()?);
        let (b, tex) = self.texture(&res, false)?;
        if b.dim == 1 {
            let (_, place, rel) = self.bound(&res)?;
            let Place::Table { offset, first } = place else { return Err("a typed buffer outside a table".into()) };
            let view = Self::descriptor(offset, first, &rel, "View");
            let i = self.coords(&pos, 1, Ty::U, off)?;
            return self.write_texel(&d, &res, &format!("{tex}.read({i} + typed_offset({view}.meta))"), b.ty, false);
        }
        let at = self.coords(&pos, b.dim, Ty::I, off)?;
        let value = if ms {
            let s = c.operand()?;
            let s = self.read_n(&s, 1, Ty::U)?;
            format!("{tex}.read({at}, {s})")
        } else {
            // The mip is always the last coordinate.
            let lod = self.read(&pos, &[3], Ty::U)?;
            format!("{tex}.read({at}, {lod})")
        };
        self.write_texel(&d, &res, &value, b.ty, false)
    }

    fn query_lod(&mut self, c: &mut Cursor, sat: bool) -> Result<()> {
        let (d, pos, res, smp) = (c.operand()?, c.operand()?, c.operand()?, c.operand()?);
        let (b, tex) = self.texture(&res, false)?;
        let (s, _) = self.sampler(&smp)?;
        let at = match b.dim {
            5 | 6 | 10 => self.read_n(&pos, 3, Ty::F)?,
            _ => self.read_n(&pos, 2, Ty::F)?,
        };
        self.write_texel(&d, &res, &format!("float4({tex}.calculate_clamped_lod({s}, {at}), {tex}.calculate_unclamped_lod({s}, {at}), 0, 0)"), "float", sat)
    }

    /// `resinfo`: `how` is 0 float, 1 reciprocal float, 2 uint.
    fn resinfo(&mut self, c: &mut Cursor, how: u32) -> Result<()> {
        let (d, mip, res) = (c.operand()?, c.operand()?, c.operand()?);
        let (b, tex) = self.texture(&res, false)?;
        let m = self.read_n(&mip, 1, Ty::U)?;
        let ms = matches!(b.dim, 4 | 9) || res.ty == op_type::UAV;
        let m = if ms { String::new() } else { m };
        let (w, h) = (format!("{tex}.get_width({m})"), format!("{tex}.get_height({m})"));
        let mips = if ms { "1u".to_owned() } else { format!("{tex}.get_num_mip_levels()") };
        let size = match b.dim {
            2 => format!("{w}, 0u, 0u"),
            5 => format!("{w}, {h}, {tex}.get_depth({m})"),
            7 => format!("{w}, {tex}.get_array_size(), 0u"),
            8..=10 => format!("{w}, {h}, {tex}.get_array_size()"),
            _ => format!("{w}, {h}, 0u"),
        };
        match how {
            2 => self.write_texel(&d, &res, &format!("uint4({size}, {mips})"), "uint", false),
            1 => self.write_texel(&d, &res, &format!("float4(1.0f / float3(uint3({size})), float({mips}))"), "float", false),
            _ => self.write_texel(&d, &res, &format!("float4(uint4({size}, {mips}))"), "float", false),
        }
    }

    fn bufinfo(&mut self, c: &mut Cursor) -> Result<()> {
        let (d, res) = (c.operand()?, c.operand()?);
        let id = res.imm_index(0);
        let dim = if res.ty == op_type::UAV { self.uavs.get(&id) } else { self.srvs.get(&id) }.map_or(0, |b| b.dim);
        let value = if dim == 1 {
            let (_, tex) = self.texture(&res, false)?;
            let (_, place, rel) = self.bound(&res)?;
            let Place::Table { offset, first } = place else { return Err("a typed buffer outside a table".into()) };
            let view = Self::descriptor(offset, first, &rel, "View");
            format!("uint4({tex}.get_width() - typed_offset({view}.meta), 0u, 0u, 0u)")
        } else {
            let (b, _, len) = self.buffer(&res)?;
            format!("uint4({len} / {}u, {}u, 0u, 0u)", b.stride.max(1), b.stride)
        };
        self.write_texel(&d, &res, &value, "uint", false)
    }

    fn sample_pos(&mut self, c: &mut Cursor) -> Result<()> {
        let (d, res, index) = (c.operand()?, c.operand()?, c.operand()?);
        let i = self.read(&index, &[0], Ty::U)?;
        let at = if res.ty == op_type::RASTERIZER {
            format!("metal::get_sample_position({i}) - 0.5f")
        } else {
            let (_, tex) = self.texture(&res, false)?;
            format!("sample_position({tex}.get_num_samples(), {i})")
        };
        self.write_texel(&d, &res, &format!("float4({at}, 0, 0)"), "float", false)
    }

    fn sample_info(&mut self, c: &mut Cursor, uint: bool) -> Result<()> {
        let (d, res) = (c.operand()?, c.operand()?);
        let n = if res.ty == op_type::RASTERIZER {
            "metal::get_num_samples()".to_owned()
        } else {
            let (_, tex) = self.texture(&res, false)?;
            format!("{tex}.get_num_samples()")
        };
        if uint {
            self.write_texel(&d, &res, &format!("uint4({n}, 0u, 0u, 0u)"), "uint", false)
        } else {
            self.write_texel(&d, &res, &format!("float4(float({n}), 0, 0, 0)"), "float", false)
        }
    }

    fn load_uav(&mut self, c: &mut Cursor) -> Result<()> {
        let (d, pos, res) = (c.operand()?, c.operand()?, c.operand()?);
        self.uav_reads.insert(res.imm_index(0));
        let (b, tex) = self.texture(&res, false)?;
        let at = self.uav_coords(&pos, &res, &b)?;
        self.write_texel(&d, &res, &format!("{tex}.read({at})"), b.ty, false)
    }

    fn uav_coords(&mut self, pos: &Operand, res: &Operand, b: &Binding) -> Result<String> {
        let at = self.coords(pos, b.dim, Ty::U, [0; 3])?;
        if b.dim != 1 {
            return Ok(at);
        }
        let (_, place, rel) = self.bound(res)?;
        let Place::Table { offset, first } = place else { return Err("a typed buffer outside a table".into()) };
        Ok(format!("{at} + typed_offset({}.meta)", Self::descriptor(offset, first, &rel, "View")))
    }

    fn store_uav(&mut self, c: &mut Cursor) -> Result<()> {
        let (res, pos, v) = (c.operand()?, c.operand()?, c.operand()?);
        let (b, tex) = self.texture(&res, false)?;
        let ty = match b.ty {
            "int" => Ty::I,
            "uint" => Ty::U,
            _ => Ty::F,
        };
        let v = self.read_n(&v, 4, ty)?;
        let at = self.uav_coords(&pos, &res, &b)?;
        if self.uav_reads.contains(&res.imm_index(0)) {
            // A thread sees its own texture writes only past a fence.
            self.tmp += 1;
            let n = self.tmp;
            self.line(&format!("auto u{n} = {tex};"));
            self.line(&format!("u{n}.write({v}, {at});"));
            self.line(&format!("u{n}.fence();"));
        } else {
            self.line(&format!("{tex}.write({v}, {at});"));
        }
        Ok(())
    }

    /// The byte address a raw (`structured` false) or structured access names.
    fn byte_address(&mut self, c: &mut Cursor, structured: bool) -> Result<(Option<String>, String)> {
        let a = c.operand()?;
        let a = self.read_n(&a, 1, Ty::U)?;
        if !structured {
            return Ok((None, a));
        }
        let o = c.operand()?;
        let o = self.read_n(&o, 1, Ty::U)?;
        Ok((Some(a), o))
    }

    fn load_bytes(&mut self, c: &mut Cursor, structured: bool) -> Result<()> {
        let d = c.operand()?;
        let (element, at) = self.byte_address(c, structured)?;
        let res = c.operand()?;
        let comps = Self::dst_comps(&d);
        if d.ty == op_type::NULL {
            return Ok(());
        }
        self.tmp += 1;
        let n = self.tmp;
        let read = if res.ty == op_type::TGSM {
            let (g, word) = self.shared_word(&res, element, &at)?;
            self.line(&format!("uint a{n} = {word};"));
            comps.iter().map(|&k| format!("{g}[a{n} + {}u]", res.swizzle(k))).collect::<Vec<_>>()
        } else {
            let (b, va, len) = self.buffer(&res)?;
            let byte = element.map_or(at.clone(), |e| format!("({e} * {}u + {at})", b.stride));
            self.line(&format!("uint a{n} = {byte};"));
            let fetch = if b.coherent { "fetch_coherent" } else { "fetch" };
            comps.iter().map(|&k| format!("{fetch}({va}, {len}, a{n} + {}u)", 4 * res.swizzle(k))).collect()
        };
        let value = if read.len() == 1 { read[0].clone() } else { format!("uint{}({})", read.len(), read.join(", ")) };
        self.write(&d, &value, Ty::U, false)
    }

    fn store_bytes(&mut self, c: &mut Cursor, structured: bool) -> Result<()> {
        let res = c.operand()?;
        let (element, at) = self.byte_address(c, structured)?;
        let v = c.operand()?;
        let comps = Self::dst_comps(&res);
        self.tmp += 1;
        let n = self.tmp;
        if res.ty == op_type::TGSM {
            let (g, word) = self.shared_word(&res, element, &at)?;
            self.line(&format!("uint a{n} = {word};"));
            for (i, &k) in comps.iter().enumerate() {
                let x = self.read_bits(&v, &[k])?;
                self.line(&format!("{g}[a{n} + {i}u] = {x};"));
            }
        } else {
            let (b, va, len) = self.buffer(&res)?;
            let byte = element.map_or(at.clone(), |e| format!("({e} * {}u + {at})", b.stride));
            self.line(&format!("uint a{n} = {byte};"));
            let put = if b.coherent { "put_coherent" } else { "put" };
            for (i, &k) in comps.iter().enumerate() {
                let x = self.read_bits(&v, &[k])?;
                self.line(&format!("{put}({va}, {len}, a{n} + {}u, {x});", 4 * i));
            }
        }
        Ok(())
    }

    /// A groupshared array's name and the word index an address names in it.
    fn shared_word(&mut self, o: &Operand, element: Option<String>, at: &str) -> Result<(String, String)> {
        let id = o.imm_index(0);
        let g = *self.shared.get(&id).ok_or(format!("groupshared {id} isn't declared"))?;
        let word = match element {
            Some(e) => format!("({e} * {}u + {at}) / 4u", g.stride),
            None => format!("{at} / 4u"),
        };
        Ok((format!("g{id}"), word))
    }

    /// `atomic_*` (169-177) and `imm_atomic_*` (180-189).
    /// `imm_atomic_alloc` and `imm_atomic_consume`: a buffer's counter, which is the texel its
    /// descriptor's texture view and metadata name, as the converter's shaders have it.
    fn count(&mut self, c: &mut Cursor, up: bool) -> Result<()> {
        let (dst, res) = (c.operand()?, c.operand()?);
        let (_, place, rel) = self.bound(&res)?;
        let Place::Table { offset, first } = place else { return Err("a counter outside a descriptor table".into()) };
        let counter = Self::descriptor(offset, first, &rel, "Texture<texture_buffer<uint, access::read_write>>");
        let meta = Self::descriptor(offset, first, &rel, "View");
        let at = format!("uint({meta}.meta >> 32) & 0xffu");
        // Up gives the count before, down the count after.
        let value = if up {
            format!("{counter}.t.atomic_fetch_add({at}, uint4(1u)).x")
        } else {
            format!("({counter}.t.atomic_fetch_sub({at}, uint4(1u)).x - 1u)")
        };
        self.write(&dst, &value, Ty::U, false)
    }

    fn atomic(&mut self, c: &mut Cursor, op: u32, returns: bool) -> Result<()> {
        let dst = if returns { Some(c.operand()?) } else { None };
        let (res, addr) = (c.operand()?, c.operand()?);
        let first = c.operand()?;
        let (name, compare) = match op {
            169 | 181 => ("and", false),
            170 | 182 => ("or", false),
            171 | 183 => ("xor", false),
            172 | 185 => ("cas", true),
            173 | 180 => ("add", false),
            174 | 186 => ("max", false),
            175 | 187 => ("min", false),
            176 | 188 => ("umax", false),
            177 | 189 => ("umin", false),
            184 => ("exchange", false),
            _ => return Err(format!("atomic {op}")),
        };
        let signed = matches!(op, 174 | 175 | 186 | 187);
        let ty = if signed { Ty::I } else { Ty::U };
        let a = self.read_n(&first, 1, ty)?;
        let second = if compare {
            let s = c.operand()?;
            Some(self.read_n(&s, 1, Ty::U)?)
        } else {
            None
        };
        let fname = match name {
            "umax" => "max",
            "umin" => "min",
            n => n,
        };
        let old = {
            let id = res.imm_index(0);
            let typed = res.ty == op_type::UAV && self.uavs.get(&id).is_some_and(|b| b.dim != 0);
            if typed {
                self.uav_reads.insert(id);
                let (b, tex) = self.texture(&res, false)?;
                let at = self.uav_coords(&addr, &res, &b)?;
                let a = if b.ty == ty.name() { a } else { format!("{}({a})", b.ty) };
                match second {
                    Some(s) => {
                        self.tmp += 1;
                        let n = self.tmp;
                        self.line(&format!("{0}4 e{n} = {0}4({a});", b.ty));
                        self.line(&format!("(void){tex}.atomic_compare_exchange_weak({at}, &e{n}, {0}4({s}));", b.ty));
                        format!("uint(e{n}.x)")
                    }
                    None if fname == "exchange" => format!("uint({tex}.atomic_exchange({at}, {0}4({a})).x)", b.ty),
                    None => format!("uint({tex}.atomic_fetch_{fname}({at}, {0}4({a})).x)", b.ty),
                }
            } else {
                // The address: bytes for raw, (element, byte) for structured.
                let x = self.read(&addr, &[0], Ty::U)?;
                let (space, pointer) = if res.ty == op_type::TGSM {
                    let g = *self.shared.get(&id).ok_or("groupshared isn't declared")?;
                    let element = if g.stride != 0 { Some(x.clone()) } else { None };
                    let at = if g.stride != 0 { self.read(&addr, &[1], Ty::U)? } else { x };
                    let (name, word) = self.shared_word(&res, element, &at)?;
                    ("threadgroup", format!("&{name}[{word}]"))
                } else {
                    let (b, va, _) = self.buffer(&res)?;
                    let byte = if b.stride != 0 {
                        let o = self.read(&addr, &[1], Ty::U)?;
                        format!("({x} * {}u + {o})", b.stride)
                    } else {
                        x
                    };
                    ("device", format!("reinterpret_cast<device uint *>({va} + {byte})"))
                };
                let at = if signed { "atomic_int" } else { "atomic_uint" };
                let p = format!("({space} {at} *)({pointer})");
                match second {
                    Some(s) => {
                        self.tmp += 1;
                        let n = self.tmp;
                        // Weak exchanges may fail spuriously: again while the value still matches.
                        self.line(&format!("uint w{n} = {a}; uint e{n} = w{n};"));
                        self.line(&format!(
                            "while (!atomic_compare_exchange_weak_explicit({p}, &e{n}, {s}, memory_order_relaxed, memory_order_relaxed) && e{n} == w{n}) {{}}"
                        ));
                        format!("e{n}")
                    }
                    None if fname == "exchange" => format!("atomic_exchange_explicit({p}, {a}, memory_order_relaxed)"),
                    None => format!("uint(atomic_fetch_{fname}_explicit({p}, {a}, memory_order_relaxed))"),
                }
            }
        };
        match dst {
            Some(d) if d.ty != op_type::NULL => self.splat(&d, &old, Ty::U, false),
            _ => {
                self.line(&format!("(void){old};"));
                Ok(())
            }
        }
    }

    // Declarations.

    fn declaration(&mut self, tok: u32, op: u32, c: &mut Cursor) -> Result<()> {
        let ret_ty = |t: u32| match t & 0xf {
            3 => "int",
            4 => "uint",
            _ => "float",
        };
        // Shader model 5.1 declares ranges: (id, first register, last register), then the space.
        let range = |t: &Self, o: &Operand| if t.sm51 { (o.imm_index(1), o.imm_index(2)) } else { (o.imm_index(0), o.imm_index(0)) };
        let coherent = matches!(op, 156..=158) && tok >> 16 & 1 != 0;
        match op {
            89 => {
                let o = c.operand()?;
                let (lower, upper) = range(self, &o);
                let space = if self.sm51 {
                    c.next()?; // size in vectors
                    c.next()?
                } else {
                    0
                };
                self.cbvs.insert(o.imm_index(0), Binding { lower, upper, space, dim: 0, ty: "uint", stride: 0, coherent: false });
            }
            90 => {
                let o = c.operand()?;
                let (lower, upper) = range(self, &o);
                let space = if self.sm51 { c.next()? } else { 0 };
                self.samplers.insert(o.imm_index(0), Binding { lower, upper, space, dim: 0, ty: "float", stride: 0, coherent: false });
            }
            88 | 156 => {
                let o = c.operand()?;
                let (lower, upper) = range(self, &o);
                let ty = ret_ty(c.next()?);
                let space = if self.sm51 { c.next()? } else { 0 };
                let b = Binding { lower, upper, space, dim: tok >> 11 & 0x1f, ty, stride: 0, coherent };
                if op == 88 { &mut self.srvs } else { &mut self.uavs }.insert(o.imm_index(0), b);
            }
            157 | 158 | 161 | 162 => {
                let o = c.operand()?;
                let (lower, upper) = range(self, &o);
                let stride = if matches!(op, 158 | 162) { c.next()? } else { 0 };
                let space = if self.sm51 { c.next()? } else { 0 };
                let b = Binding { lower, upper, space, dim: 0, ty: "uint", stride, coherent };
                if op >= 161 { &mut self.srvs } else { &mut self.uavs }.insert(o.imm_index(0), b);
            }
            159 => {
                let o = c.operand()?;
                let bytes = c.next()?;
                self.shared.insert(o.imm_index(0), Shared { bytes, stride: 0 });
            }
            160 => {
                let o = c.operand()?;
                let (stride, count) = (c.next()?, c.next()?);
                self.shared.insert(o.imm_index(0), Shared { bytes: stride.saturating_mul(count), stride });
            }
            155 => self.threadgroup = Some([c.next()?, c.next()?, c.next()?]),
            104 => self.temps = c.next()?,
            105 => {
                let (id, count) = (c.next()?, c.next()?);
                if !self.indexable.iter().any(|x| x.0 == id) {
                    self.indexable.push((id, count));
                }
            }
            106 => self.early_depth |= tok >> 13 & 1 != 0,
            95..=97 | 98..=100 => {
                // dcl_input, _sgv, _siv, and the pixel shader's.
                let o = c.operand()?;
                if o.ty == op_type::INPUT {
                    let reg = o.imm_index(o.index.len().saturating_sub(1));
                    self.input_regs.insert(reg);
                    if op == 98 || op == 100 {
                        self.interpolation.entry(reg).or_insert(tok >> 11 & 0xf);
                    } else if op == 99 {
                        self.interpolation.entry(reg).or_insert(1);
                    }
                } else {
                    self.used.insert(o.ty);
                }
            }
            101..=103 => {
                let o = c.operand()?;
                if o.ty != op_type::OUTPUT {
                    self.used.insert(o.ty);
                }
            }
            92 => self.shape.topology = tok >> 11 & 0x7f,
            93 => self.shape.input_primitive = tok >> 11 & 0x3f,
            94 => self.shape.max_vertices = c.next()?,
            143 => {}
            147 => self.shape.input_points = tok >> 11 & 0x3f,
            148 => self.shape.output_points = tok >> 11 & 0x3f,
            149 => self.shape.domain = tok >> 11 & 3,
            150 => self.shape.partitioning = tok >> 11 & 7,
            151 => self.shape.output_primitive = tok >> 11 & 7,
            152 => self.shape.max_factor = f32::from_bits(c.next()?),
            153 | 154 => self.shape.phase_instances = c.next()?,
            206 => self.shape.instances = c.next()?,
            91 => {} // dcl_indexRange: every register is indexable here
            _ => return Err(format!("declaration {op}")),
        }
        Ok(())
    }

    // Putting it together.

    /// Inputs that arrive through stage-in: all but the system values Metal passes separately.
    fn stage_inputs(&self) -> Vec<Element> {
        let generated = ["SV_VertexID", "SV_InstanceID", "SV_PrimitiveID", "SV_IsFrontFace", "SV_SampleIndex", "SV_Coverage"];
        self.inputs
            .iter()
            .filter(|e| self.input_regs.contains(&e.register) && !generated.iter().any(|g| e.is(g)))
            .filter(|e| {
                let passed = ["SV_Position", "SV_RenderTargetArrayIndex", "SV_ViewportArrayIndex"];
                !(self.kind == Kind::Pixel && passed.iter().any(|p| e.is(p)))
            })
            .cloned()
            .collect()
    }

    fn has_input(&self, sv: &str) -> Option<Element> {
        self.inputs.iter().find(|e| e.is(sv) && self.input_regs.contains(&e.register)).cloned()
    }

    /// Statements that put `value` (a scalar or vector of the element's type) in its register.
    fn unpack(e: &Element, reg: &str, value: &str) -> String {
        let comps = e.comps();
        let n = comps.len();
        let sw = if n == 4 { String::new() } else { format!(".{}", comps_text(&(0..n).collect::<Vec<_>>())) };
        format!("    {reg}[{}].{} = as_type<{}>({value}{sw});\n", e.register, comps_text(&comps), vec_ty("uint", n))
    }

    fn finish(&mut self, entry: &str) -> Result<String> {
        let mut s = prelude().to_owned();
        s.push_str(&self.constants());
        let inputs = self.stage_inputs();
        let max_reg = |e: &[Element]| e.iter().filter(|e| e.register < 64).map(|e| e.register + 1).max().unwrap_or(0);
        let mut args = vec!["constant uchar *top [[buffer(2)]]".to_owned()];
        let mut prologue = String::new();
        let mut epilogue = String::new();
        let (qualifier, ret);

        // Inputs.
        if !inputs.is_empty() && self.kind != Kind::Compute {
            s.push_str("struct In {\n");
            for (i, e) in inputs.iter().enumerate() {
                if self.kind == Kind::Vertex {
                    // Wider than the format is fine: Metal fills in (0, 0, 0, 1) as D3D12 does.
                    let _ = writeln!(s, "    {}4 {} [[attribute({})]];", e.scalar(), e.ident(), FIRST_ATTRIBUTE + i as u32);
                    // Elements may share a register; each brings its own components.
                    prologue.push_str(&Self::unpack(e, "v", &format!("in.{}", e.ident())));
                } else {
                    let flat = e.ty != 3;
                    let mode = match self.interpolation.get(&e.register).copied().unwrap_or(2) {
                        _ if flat => ", flat",
                        1 => ", flat",
                        3 => ", centroid_perspective",
                        4 => ", center_no_perspective",
                        5 => ", centroid_no_perspective",
                        6 => ", sample_perspective",
                        7 => ", sample_no_perspective",
                        _ => "",
                    };
                    let n = e.comps().len();
                    let _ = writeln!(s, "    {} {} [[user({}){mode}]];", vec_ty(e.scalar(), n), e.ident(), e.key());
                    prologue.push_str(&format!(
                        "    v[{}].{} = as_type<{}>(in.{});\n",
                        e.register,
                        comps_text(&e.comps()),
                        vec_ty("uint", n),
                        e.ident()
                    ));
                }
            }
            s.push_str("};\n\n");
            args.push("In in [[stage_in]]".into());
        }
        let scalar_input = |args: &mut Vec<String>, prologue: &mut String, e: &Element, arg: &str, value: &str| {
            args.push(arg.to_owned());
            prologue.push_str(&format!("    v[{}].{} = {value};\n", e.register, XYZW[e.comps().first().copied().unwrap_or(0)]));
        };
        // D3D12's IDs leave the draw's base out; Metal's include it.
        if let Some(e) = self.has_input("SV_VertexID") {
            args.push("uint base_vertex [[base_vertex]]".into());
            scalar_input(&mut args, &mut prologue, &e, "uint vertex_id [[vertex_id]]", "vertex_id - base_vertex");
        }
        if let Some(e) = self.has_input("SV_InstanceID") {
            args.push("uint base_instance [[base_instance]]".into());
            scalar_input(&mut args, &mut prologue, &e, "uint instance_id [[instance_id]]", "instance_id - base_instance");
        }
        if self.kind == Kind::Pixel {
            if let Some(e) = self.has_input("SV_Position") {
                args.push("float4 position [[position]]".into());
                // Metal's w is the reciprocal of D3D's.
                prologue.push_str("    float4 d3d_position = float4(position.xyz, 1.0f / position.w);\n");
                prologue.push_str(&format!("    v[{}] = as_type<uint4>(d3d_position);\n", e.register));
            }
            if let Some(e) = self.has_input("SV_IsFrontFace") {
                scalar_input(&mut args, &mut prologue, &e, "bool front_facing [[front_facing]]", "front_facing ? 0xffffffffu : 0u");
            }
            if let Some(e) = self.has_input("SV_RenderTargetArrayIndex") {
                scalar_input(&mut args, &mut prologue, &e, "uint layer [[render_target_array_index]]", "layer");
            }
            if let Some(e) = self.has_input("SV_ViewportArrayIndex") {
                scalar_input(&mut args, &mut prologue, &e, "uint viewport [[viewport_array_index]]", "viewport");
            }
            if let Some(e) = self.has_input("SV_SampleIndex") {
                scalar_input(&mut args, &mut prologue, &e, "uint sample_index [[sample_id]]", "sample_index");
            }
            let primitive = self.has_input("SV_PrimitiveID");
            if primitive.is_some() || self.used.contains(&op_type::INPUT_PRIMITIVE_ID) {
                args.push("uint primitive_id [[primitive_id]]".into());
                if let Some(e) = primitive {
                    prologue.push_str(&format!("    v[{}].{} = primitive_id;\n", e.register, XYZW[e.comps().first().copied().unwrap_or(0)]));
                }
            }
            if self.used.contains(&op_type::INPUT_COVERAGE) {
                args.push("uint coverage_in [[sample_mask]]".into());
            }
        }

        // Outputs.
        let outputs = self.outputs.clone();
        match self.kind {
            Kind::Geometry | Kind::Hull | Kind::Domain => return Err("not a function of its own".into()),
            Kind::Compute => {
                qualifier = "kernel";
                ret = "void";
                for (ty, arg) in [
                    (op_type::THREAD_ID, "uint3 thread_id [[thread_position_in_grid]]"),
                    (op_type::THREAD_GROUP_ID, "uint3 group_id [[threadgroup_position_in_grid]]"),
                    (op_type::THREAD_ID_IN_GROUP, "uint3 local_id [[thread_position_in_threadgroup]]"),
                    (op_type::THREAD_ID_IN_GROUP_FLATTENED, "uint local_index [[thread_index_in_threadgroup]]"),
                ] {
                    if self.used.contains(&ty) {
                        args.push(arg.to_owned());
                    }
                }
                for (id, g) in &self.shared {
                    let _ = writeln!(prologue, "    threadgroup uint g{id}[{}];", g.bytes.div_ceil(4).max(1));
                }
            }
            Kind::Vertex => {
                qualifier = "vertex";
                ret = "Out";
                s.push_str("struct Out {\n");
                let mut clips = Vec::new();
                for e in &outputs {
                    let comps = e.comps();
                    let n = comps.len();
                    let value = format!("as_type<{}>(o[{}].{})", vec_ty(e.scalar(), n), e.register, comps_text(&comps));
                    if e.is("SV_Position") {
                        s.push_str("    float4 sv_position [[position, invariant]];\n");
                        epilogue.push_str(&format!("out.sv_position = as_type<float4>(o[{}]); ", e.register));
                    } else if e.is("SV_ClipDistance") {
                        for &c in &comps {
                            clips.push(format!("as_type<float>(o[{}].{})", e.register, XYZW[c]));
                        }
                    } else if e.is("SV_CullDistance") {
                        // Metal has no cull distances; the clip volume hides the same triangles.
                    } else if n == 0 {
                        // Declared, never written.
                    } else if e.is("SV_RenderTargetArrayIndex") || e.is("SV_ViewportArrayIndex") {
                        let a = if e.is("SV_RenderTargetArrayIndex") { "render_target_array_index" } else { "viewport_array_index" };
                        let _ = writeln!(s, "    uint {} [[{a}]];", e.ident());
                        epilogue.push_str(&format!("out.{} = o[{}].{}; ", e.ident(), e.register, XYZW[comps[0]]));
                    } else {
                        let _ = writeln!(s, "    {} {} [[user({})]];", vec_ty(e.scalar(), n), e.ident(), e.key());
                        epilogue.push_str(&format!("out.{} = {value}; ", e.ident()));
                    }
                }
                if !clips.is_empty() {
                    let _ = writeln!(s, "    float clip [[clip_distance]] [{}];", clips.len());
                    for (i, v) in clips.iter().enumerate() {
                        epilogue.push_str(&format!("out.clip[{i}] = {v}; "));
                    }
                }
                s.push_str("};\n\n");
            }
            Kind::Pixel => {
                qualifier = if self.early_depth { "[[early_fragment_tests]] fragment" } else { "fragment" };
                s.push_str("struct Out {\n");
                let mut any = false;
                for e in outputs.iter().filter(|e| e.is("SV_Target")) {
                    let at = match (self.outputs_to.dual_source, e.index) {
                        (true, 1) => "color(0), index(1)".to_owned(),
                        (true, i) => format!("color({i}), index(0)"),
                        (false, i) => format!("color({i})"),
                    };
                    let _ = writeln!(s, "    {}4 {} [[{at}]];", e.scalar(), e.ident());
                    let mut value = format!("o[{}]", e.register);
                    if let Some(logic) = self.outputs_to.logic.as_ref().filter(|l| l.applies(e.index) && e.scalar() == "uint") {
                        args.push(format!("uint4 there{0} [[color({0})]]", e.index));
                        value = logic.msl(e.index, &value, &format!("there{}", e.index));
                    }
                    epilogue.push_str(&format!("out.{} = as_type<{}4>({value}); ", e.ident(), e.scalar()));
                    any = true;
                }
                for (ty, mode) in [(op_type::OUTPUT_DEPTH, "any"), (op_type::OUTPUT_DEPTH_GE, "greater"), (op_type::OUTPUT_DEPTH_LE, "less")] {
                    if self.used.contains(&ty) {
                        let _ = writeln!(s, "    float depth [[depth({mode})]];");
                        epilogue.push_str("out.depth = as_type<float>(odepth); ");
                        any = true;
                    }
                }
                if self.used.contains(&op_type::OUTPUT_COVERAGE) {
                    s.push_str("    uint mask [[sample_mask]];\n");
                    epilogue.push_str("out.mask = omask; ");
                    any = true;
                }
                s.push_str("};\n\n");
                ret = if any { "Out" } else { "void" };
            }
        }

        let _ = writeln!(s, "{qualifier} {ret} {entry}(\n    {})\n{{", args.join(",\n    "));
        let inputs_n = max_reg(&self.inputs).max(self.input_regs.iter().next_back().map_or(0, |r| r + 1));
        if inputs_n > 0 {
            let _ = writeln!(s, "    uint4 v[{inputs_n}] = {{}};");
        }
        if max_reg(&outputs) > 0 {
            let _ = writeln!(s, "    uint4 o[{}] = {{}};", max_reg(&outputs));
        }
        s.push_str("    uint odepth = 0, omask = 0xffffffffu;\n");
        for i in 0..self.temps {
            let _ = writeln!(s, "    uint4 r{i} = 0;");
        }
        for (id, n) in &self.indexable {
            let _ = writeln!(s, "    uint4 x{id}[{n}] = {{}};");
        }
        s.push_str("    (void)top; (void)odepth; (void)omask;\n");
        s.push_str(&prologue);
        let done = if ret == "void" { "return;".to_owned() } else { format!("{{ Out out; {epilogue}return out; }}") };
        s.push_str(&self.body.replace("return RETURN_VALUE;", &done));
        let _ = writeln!(s, "    {done}\n}}");
        Ok(s)
    }
}

/// What every shader starts with: descriptors as Doors writes them, and D3D's integer rules
/// where Metal's differ.
const PRELUDE: &str = r"#include <metal_stdlib>
using namespace metal;

struct View { ulong va; ulong id; ulong meta; };
template <typename T> struct Texture { ulong va; T t; float min_lod; uint pad; };
struct Sampler { sampler s; ulong id; float bias; float pad; };

static inline ulong root_address(constant uchar *top, uint offset) { return *(constant ulong *)(top + offset); }
template <typename T> static inline const device T *table(constant uchar *top, uint offset)
{
    return reinterpret_cast<const device T *>(root_address(top, offset));
}
// Direct3D's standard sample positions: `dxil_samples::PATTERNS`, packed as there.
static inline float2 sample_position(uint count, uint i)
{
    uint2 all = SAMPLE_PATTERNS;
    return (float2(all >> (4 * (i & 7)) & 15) - 8) / 16;
}
static inline constant uint4 *buffer_at(ulong va) { return reinterpret_cast<constant uint4 *>(va); }
// A typed buffer's first element within its 16-byte-aligned texture view.
static inline uint typed_offset(ulong meta) { return uint(meta >> 32) & 0xffu; }
// Min/max filters, as crate::dxil_filter does them.
static inline bool min_max_word(float bias) { return as_type<uint>(bias) - 1u < 0x7fffffu; }
static inline float4 texel(texture2d<float> t, sampler s, float3 at, uint, float l) { return t.sample(s, at.xy, level(l)); }
static inline float4 texel(texture2d_array<float> t, sampler s, float3 at, uint i, float l) { return t.sample(s, at.xy, i, level(l)); }
static inline float4 texel(texture3d<float> t, sampler s, float3 at, uint, float l) { return t.sample(s, at, level(l)); }
static inline float3 extent(texture2d<float> t, uint l) { return float3(t.get_width(l), t.get_height(l), 1); }
static inline float3 extent(texture2d_array<float> t, uint l) { return float3(t.get_width(l), t.get_height(l), 1); }
static inline float3 extent(texture3d<float> t, uint l) { return float3(t.get_width(l), t.get_height(l), t.get_depth(l)); }
template <typename T> static float4 min_max_at(T t, sampler s, uint word, float lod, float3 offset, float3 at, uint slice)
{
    lod = clamp(lod + float(as_type<int>(word << 9) >> 17) / 256.0f, 0.0f, float(t.get_num_mip_levels() - 1u));
    bool linear = (word & (lod > 0.0f ? 4u : 8u)) != 0u, between = (word & 16u) != 0u, most = (word & 3u) == 3u;
    float near = floor(between ? lod : lod + 0.5f);
    uint mips = between && lod - near >= 1.0f / 256.0f ? 2u : 1u;
    float4 best = most ? float4(-INFINITY) : float4(INFINITY);
    for (uint m = 0u; m < mips; m++) {
        float l = near + float(m);
        float3 size = extent(t, uint(l)), p = at * size + offset, q = rint((p - 0.5f) * 256.0f) / 256.0f;
        float3 low = linear ? floor(q) : floor(p), high = linear ? ceil(q) : low;
        for (uint c = 0u; c < 8u; c++) {
            bool3 far = bool3(c & 1u, c & 2u, c & 4u);
            if (any(far && low == high)) continue;
            float4 v = texel(t, s, (select(low, high, far) + 0.5f) / size, slice, l);
            best = most ? max(best, v) : min(best, v);
        }
    }
    return best;
}
static inline float4 min_max(texture2d<float> t, sampler s, uint w, float l, float3 o, float2 at) { return min_max_at(t, s, w, l, o, float3(at, 0.5f), 0u); }
static inline float4 min_max(texture2d_array<float> t, sampler s, uint w, float l, float3 o, float2 at, uint i) { return min_max_at(t, s, w, l, o, float3(at, 0.5f), i); }
static inline float4 min_max(texture3d<float> t, sampler s, uint w, float l, float3 o, float3 at) { return min_max_at(t, s, w, l, o, at, 0u); }
template <typename T> static float gradient_lod(T t, float3 x, float3 y)
{
    float3 size = extent(t, 0u);
    x *= size; y *= size;
    return 0.5f * log2(max(dot(x, x), dot(y, y)));
}
template <typename T> static float gradient_lod(T t, float2 x, float2 y) { return gradient_lod(t, float3(x, 0.0f), float3(y, 0.0f)); }
// Raw and structured buffers: reads past the end are zero, writes past it are dropped.
#define BUFFER(NAME, SPACE) \
    static inline uint fetch##NAME(ulong va, uint len, uint byte) \
    { \
        return byte < len && len - byte >= 4u ? *reinterpret_cast<const SPACE uint *>(va + byte) : 0u; \
    } \
    static inline void put##NAME(ulong va, uint len, uint byte, uint v) \
    { \
        if (byte < len && len - byte >= 4u) *reinterpret_cast<SPACE uint *>(va + byte) = v; \
    }
BUFFER(, device)
BUFFER(_coherent, coherent(device) device)

#define VECTORS(M) M() M(2) M(3) M(4)
#define CONVERSIONS(N) \
    static inline int##N to_int(float##N x) { return int##N(select(x, float##N(0), isnan(x))); } \
    static inline uint##N to_uint(float##N x) { return uint##N(select(max(x, float##N(0)), float##N(0), isnan(x))); } \
    static inline float##N to_float(int##N x) { return float##N(x); } \
    static inline float##N to_float(uint##N x) { return float##N(x); } \
    static inline uint##N first_hi(uint##N x) { return select(clz(x), uint##N(0xffffffffu), x == 0u); } \
    static inline uint##N first_lo(uint##N x) { return select(ctz(x), uint##N(0xffffffffu), x == 0u); } \
    static inline uint##N first_shi(uint##N x) { return first_hi(select(x, ~x, as_type<int##N>(x) < 0)); } \
    static inline uint##N udiv(uint##N a, uint##N b) { return select(a / max(b, uint##N(1u)), uint##N(0xffffffffu), b == 0u); } \
    static inline uint##N umod(uint##N a, uint##N b) { return select(a % max(b, uint##N(1u)), uint##N(0xffffffffu), b == 0u); } \
    static inline uint##N ubfe(uint##N w, uint##N o, uint##N v) \
    { \
        w &= 31u; o &= 31u; \
        uint##N low = (v << ((32u - w - o) & 31u)) >> ((32u - w) & 31u); \
        return select(select(v >> o, low, w + o < 32u), uint##N(0u), w == 0u); \
    } \
    static inline uint##N ibfe(uint##N w, uint##N o, uint##N v) \
    { \
        w &= 31u; o &= 31u; \
        int##N s = as_type<int##N>(v); \
        int##N low = as_type<int##N>(v << ((32u - w - o) & 31u)) >> int##N((32u - w) & 31u); \
        return as_type<uint##N>(select(select(s >> int##N(o), low, w + o < 32u), int##N(0), w == 0u)); \
    } \
    static inline uint##N bfi(uint##N w, uint##N o, uint##N a, uint##N b) \
    { \
        w &= 31u; o &= 31u; \
        uint##N mask = ((uint##N(1u) << w) - 1u) << o; \
        return ((a << o) & mask) | (b & ~mask); \
    }
VECTORS(CONVERSIONS)

static inline uint to_half(float x) { return as_type<uint>(half2(half(x), 0.0h)); }
static inline float from_half(uint x) { return float(as_type<half2>(x).x); }
static inline uint2 to_half(float2 x) { return uint2(to_half(x.x), to_half(x.y)); }
static inline uint3 to_half(float3 x) { return uint3(to_half(x.x), to_half(x.y), to_half(x.z)); }
static inline uint4 to_half(float4 x) { return uint4(to_half(x.xy), to_half(x.zw)); }
static inline float2 from_half(uint2 x) { return float2(from_half(x.x), from_half(x.y)); }
static inline float3 from_half(uint3 x) { return float3(from_half(x.x), from_half(x.y), from_half(x.z)); }
static inline float4 from_half(uint4 x) { return float4(from_half(x.xy), from_half(x.zw)); }

";

#[cfg(test)]
mod tests {
    use super::*;

    const SHADER: &[u8] = include_bytes!("../tests/shaders/sm5.dxbc");

    fn translate_it(bytes: &[u8]) -> Result<Translated> {
        let rs = RootSignature::parse(include_bytes!("../tests/shaders/sm5.rs.bin")).unwrap();
        let offsets: Vec<u32> = (0..rs.parameters.len() as u32).map(|i| 64 * i).collect();
        translate(bytes, "main", &rs, &offsets, Some(512), &Default::default(), &Default::default())
    }

    #[test]
    fn tells_dxbc_from_dxil() {
        assert!(is_dxbc(SHADER));
        assert!(!is_dxbc(include_bytes!("../tests/shaders/sm5.dxil")));
        assert!(!is_dxbc(b"DXBC"));
    }

    #[test]
    fn translates_a_compute_shader() {
        let t = translate_it(SHADER).unwrap();
        assert_eq!((t.kind, t.threadgroup), (Kind::Compute, Some([8, 8, 1])));
        assert!(t.source.contains("kernel void main("));
    }

    #[test]
    fn missing_bindings_are_errors() {
        let rs = RootSignature { version: 2, parameters: Vec::new(), static_samplers: Vec::new(), flags: 0 };
        let e = translate(SHADER, "main", &rs, &[], None, &Default::default(), &Default::default()).unwrap_err();
        assert!(e.contains("root signature has no"), "{e}");
    }

    #[test]
    fn damaged_bytecode_never_panics() {
        for len in (0..SHADER.len()).step_by(301) {
            let _ = translate_it(&SHADER[..len]);
        }
        let mut seed = 1u32;
        for _ in 0..200 {
            let mut bytes = SHADER.to_vec();
            for _ in 0..3 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let at = (seed >> 8) as usize % bytes.len();
                bytes[at] = seed as u8 ^ (seed >> 24) as u8;
            }
            let _ = translate_it(&bytes);
        }
    }
}
