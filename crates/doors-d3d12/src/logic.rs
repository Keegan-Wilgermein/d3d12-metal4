//! Logic ops (`D3D12_LOGIC_OP`), which Metal has no blend state for: the pixel shader reads the
//! render target and combines its output with it, as Apple's GPUs let it.

use std::fmt::Write;

use crate::dxil_edit::{Additions, Body, Edit, Edits, Function, Item, Module, Res, Type, V, bin, cmp};
use crate::dxil_patch::CREATE_HANDLE;

/// Part of the shader cache's key.
pub const VERSION: u32 = 1;

/// The register space where shaders find the render targets, by number.
pub const TARGET_SPACE: u32 = 0x5c00_0000;

const STORE_OUTPUT: i64 = 5;
const TEXTURE_LOAD: i64 = 66;
/// `DXIL::SemanticKind::Target`.
const TARGET: i64 = 16;
/// `DXIL::ResourceKind::Texture2D`, and an unsigned element's tag and type.
const TEXTURE_2D: i64 = 2;
const U32: i64 = 5;

/// What a pipeline does with its pixel shader's outputs that the shader has to know.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Outputs {
    /// The second output feeds dual-source blending.
    pub dual_source: bool,
    pub logic: Option<LogicOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LogicOp {
    /// `D3D12_LOGIC_OP`.
    pub op: u32,
    /// The largest value of each channel of each target; zeros where the op doesn't apply.
    pub limits: [[u32; 4]; 8],
}

/// How an op combines a source and a destination.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Combine {
    Zeros,
    Ones,
    /// Whether it's inverted.
    Source(bool),
    Target(bool),
    /// LLVM's operator, and what to invert: source, destination, result.
    Both(u64, [bool; 3]),
}

fn combine(op: u32) -> Option<Combine> {
    use Combine::*;
    Some(match op {
        0 => Zeros,
        1 => Ones,
        2 => Source(false),
        3 => Source(true),
        4 => Target(false),
        5 => Target(true),
        6 => Both(bin::AND, [false, false, false]),
        7 => Both(bin::AND, [false, false, true]),
        8 => Both(bin::OR, [false, false, false]),
        9 => Both(bin::OR, [false, false, true]),
        10 => Both(bin::XOR, [false, false, false]),
        11 => Both(bin::XOR, [false, false, true]),
        12 => Both(bin::AND, [false, true, false]),
        13 => Both(bin::AND, [true, false, false]),
        14 => Both(bin::OR, [false, true, false]),
        15 => Both(bin::OR, [true, false, false]),
        _ => return None,
    })
}

/// The largest value of each channel of a target that takes logic ops: `R…_UINT` formats.
pub fn limits(dxgi: u32) -> Option<[u32; 4]> {
    let bits = |b: [u32; 4]| b.map(|b| if b == 32 { u32::MAX } else { (1 << b) - 1 });
    Some(bits(match dxgi {
        3 => [32; 4],
        12 => [16; 4],
        17 => [32, 32, 0, 0],
        25 => [10, 10, 10, 2],
        30 => [8; 4],
        36 => [16, 16, 0, 0],
        42 => [32, 0, 0, 0],
        50 => [8, 8, 0, 0],
        57 => [16, 0, 0, 0],
        62 => [8, 0, 0, 0],
        _ => return None,
    }))
}

impl LogicOp {
    pub fn new(op: u32, formats: &[u32]) -> Self {
        let mut all = [[0; 4]; 8];
        for (to, format) in all.iter_mut().zip(formats) {
            if *format != 0 {
                *to = limits(*format).unwrap_or_else(|| {
                    crate::invalid!("a logic op on a render target of DXGI format {format}: written as it is");
                    [0; 4]
                });
            }
        }
        Self { op, limits: all }
    }

    /// Whether it changes what's written to a target.
    pub fn applies(&self, target: u32) -> bool {
        self.limits.get(target as usize).is_some_and(|l| l[0] != 0)
    }

    /// In MSL: the value to write to `target`, from the shader's and the one there, `uint4`s.
    pub fn msl(&self, target: u32, source: &str, there: &str) -> String {
        let [r, g, b, a] = self.limits[target as usize];
        let limit = format!("uint4({r}u, {g}u, {b}u, {a}u)");
        let source = format!("min({source}, {limit})");
        let invert = |v: String, by: bool| if by { format!("({v} ^ {limit})") } else { v };
        let mut out = String::new();
        let _ = match combine(self.op) {
            Some(Combine::Zeros) => write!(out, "uint4(0u)"),
            Some(Combine::Ones) => write!(out, "{limit}"),
            Some(Combine::Target(by)) => write!(out, "{}", invert(there.to_owned(), by)),
            Some(Combine::Both(op, [s, d, r])) => {
                let op = match op {
                    bin::AND => '&',
                    bin::OR => '|',
                    _ => '^',
                };
                write!(out, "{}", invert(format!("({} {op} {})", invert(source, s), invert(there.to_owned(), d)), r))
            }
            Some(Combine::Source(true)) => write!(out, "{}", invert(source, true)),
            Some(Combine::Source(false)) | None => write!(out, "{source}"),
        };
        out
    }
}

/// The module with every write to a target combined with what's there; `None` if there's no
/// such write.
pub fn rewrite(bitcode: &[u8], logic: &LogicOp) -> Res<Option<Vec<u8>>> {
    let how = combine(logic.op).ok_or("an unknown logic op")?;
    let m = Module::parse(bitcode)?;
    // The first target of each output that is one, by its ID.
    let mut outputs = std::collections::HashMap::new();
    for output in m.outputs() {
        if m.md_int(output, 3) == Some(TARGET) {
            outputs.insert(m.md_int(output, 0).ok_or("an output of no ID")?, m.md_int(output, 8).ok_or("a target of no number")?);
        }
    }
    let mut add = Additions::new(&m);
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let i8_type = add.ty(Type::Int(8))?;
    let i1_type = add.ty(Type::Int(1))?;
    let bytes = add.ty(Type::Pointer(i8_type))?;
    let handle = add.named("dx.types.Handle", &[bytes]);
    let loaded = add.named("dx.types.ResRet.i32", &[i32_type; 5]);
    let create = add.declare("dx.op.createHandle", handle, &[i32_type, i8_type, i32_type, i32_type, i1_type])?;
    let load = add.declare("dx.op.textureLoad.i32", loaded, &[i32_type, handle, i32_type, i32_type, i32_type, i32_type, i32_type, i32_type, i32_type])?;
    let (create_op, load_op, zero) = (add.int(32, CREATE_HANDLE)?, add.int(32, TEXTURE_LOAD)?, add.int(32, 0)?);
    let (srv, constant, nothing) = (add.int(8, 0)?, add.int(1, 0)?, add.undef(i32_type));

    let first_id = m.ranges(0)?.iter().map(|r| r.id + 1).max().unwrap_or(0);
    let mut ranges: Vec<(i64, V)> = Vec::new();
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            // storeOutput: output, row, column, value
            if let Some(call) = f.dx_op(r, next)?
                && call.op == STORE_OUTPUT
            {
                let int = |i: usize| call.args.get(i).and_then(|v| f.int(*v)).ok_or("an output chosen at run time");
                if let Some(first) = outputs.get(&int(1)?) {
                    let (target, column) = (first + int(2)?, int(3)?);
                    let limit = *logic.limits.get(target as usize).and_then(|l| l.get(column as usize)).ok_or("a target out of range")?;
                    if limit != 0 {
                        if !call.name.ends_with(".i32") {
                            return Err("a target of 16-bit integers");
                        }
                        let id = match ranges.iter().find(|(t, _)| *t == target) {
                            Some((_, id)) => *id,
                            None => {
                                let id = add.int(32, first_id + ranges.len() as i64)?;
                                ranges.push((target, id));
                                id
                            }
                        };
                        let limit = add.int(32, i64::from(limit as i32))?;
                        let mut b = Body::starting_at(local);
                        let register = add.int(32, target)?;
                        let there = |b: &mut Body| {
                            let h = b.call(create, &[create_op, srv, id, register, constant]);
                            let v = b.call(load, &[load_op, h, zero, zero, zero, nothing, nothing, nothing, nothing]);
                            b.extract(v, column as u64)
                        };
                        let source = |b: &mut Body| {
                            let v = V::Old(call.args[4]);
                            let fits = b.cmp(cmp::U_LT, v, limit);
                            b.select(fits, v, limit)
                        };
                        let invert = |b: &mut Body, v: V, by: bool| if by { b.bin(bin::XOR, v, limit) } else { v };
                        let v = match how {
                            Combine::Zeros => zero,
                            Combine::Ones => limit,
                            Combine::Source(by) => {
                                let s = source(&mut b);
                                invert(&mut b, s, by)
                            }
                            Combine::Target(by) => {
                                let d = there(&mut b);
                                invert(&mut b, d, by)
                            }
                            Combine::Both(op, [by_s, by_d, by_r]) => {
                                let s = source(&mut b);
                                let s = invert(&mut b, s, by_s);
                                let d = there(&mut b);
                                let d = invert(&mut b, d, by_d);
                                let both = b.bin(op, s, d);
                                invert(&mut b, both, by_r)
                            }
                        };
                        local = b.next();
                        here.insert(i, Edit { before: b.insts, operands: vec![(call.first + 4, v)], ..Edit::default() });
                    }
                }
            }
            next += u64::from(defines);
        }
        edits.push(here);
    }
    if edits.iter().all(Edits::is_empty) {
        return Ok(None);
    }
    // The targets, as textures: ID, variable, name, space, register, count, kind, samples, tags.
    let class = add.named("class.Texture2D<vector<unsigned int, 4> >", &[i32_type]);
    let class = add.ty(Type::Pointer(class))?;
    let name = m.metadata_string().unwrap_or(0);
    for (target, id) in ranges {
        let mut int = |v: i64| -> Res<u64> {
            let v = add.int(32, v)?;
            Ok(add.md_value(i32_type, v))
        };
        let (tag, element) = (int(0)?, int(U32)?);
        let rest = [int(i64::from(TARGET_SPACE as i32))?, int(target)?, int(1)?, int(TEXTURE_2D)?, int(0)?];
        let tags = add.md_node(vec![tag, element]);
        let id = add.md_value(i32_type, id);
        let variable = add.undef(class);
        let variable = add.md_value(class, variable);
        add.md_srv([&[id, variable, name], rest.as_slice(), &[tags]].concat())?;
    }
    m.write(add, &edits).map(Some)
}
