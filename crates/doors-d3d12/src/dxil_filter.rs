//! D3D12's MINIMUM and MAXIMUM sampler filters in DXIL, for GPUs without them (Metal has them
//! from GPU family Apple10).
//!
//! Such a filter gives, per channel, the smallest or largest of the texels a linear filter would
//! touch with a weight above zero. Every `Sample*` call that may use one goes to a function
//! added to the shader instead, which finds the mip level and those texels itself and reads each
//! through the same sampler, at its centre, where filtering changes nothing and the sampler's
//! address modes still apply.
//!
//! What a sampler is comes as a word ([`word`]). A static sampler's is known here, so shaders
//! that use ordinary ones aren't touched. One from a heap has it where its descriptor's LOD bias
//! goes, as a denormal number: too small to be a bias. The shader reads it as the size of a raw
//! buffer, through a second binding of the sampler's table ([`twin_space`]), and calls the
//! function if it's there. That costs every use of a heap's sampler a comparison, so it's only
//! done once a game has made such a sampler ([`crate::resource::min_max_in_heaps`]).
//!
//! Cube maps aren't done, and average.

use std::collections::{HashMap, HashSet};

use crate::dxil_edit::{Additions, Body, Const, Edit, Edits, Function, Inst, Item, Module, O, Range, Res, Type, V, bin, cast, cmp};
use crate::dxil_patch::{ANNOTATE_HANDLE, CREATE_HANDLE, GET_DIMENSIONS, RAW_BUFFER, get_dimensions};

/// Part of the shader cache's key.
pub const VERSION: u32 = 1;

const HANDLE_FROM_BINDING: i64 = 217;
const HANDLE_FROM_HEAP: i64 = 218;
const SAMPLE: i64 = 60;
const SAMPLE_BIAS: i64 = 61;
const SAMPLE_LEVEL: i64 = 62;
const SAMPLE_GRAD: i64 = 63;
const CALCULATE_LOD: i64 = 81;
const LOG2: i64 = 23;
const ROUND_EVEN: i64 = 26;
const FLOOR: i64 = 27;
const CEIL: i64 = 28;

/// Where a sampler's word has what.
const MAXIMUM: i64 = 3;
const MIN_LINEAR: i64 = 1 << 2;
const MAG_LINEAR: i64 = 1 << 3;
const MIP_LINEAR: i64 = 1 << 4;
/// The LOD bias, in 256ths, from this bit to the 22nd.
const BIAS: u32 = 8;
/// Words are below this, where a number stops being denormal.
const END: i64 = 1 << 23;

/// The word for a sampler with this `D3D12_FILTER` and LOD bias; `None` for one that isn't a
/// MINIMUM or MAXIMUM filter, or touches only one texel.
pub fn word(filter: u32, lod_bias: f32) -> Option<u32> {
    let reduction = (filter >> 7) & 3;
    let linear = |bit: u32| filter & (0x40 | 1 << bit) != 0;
    if reduction < 2 || !(linear(0) || linear(2) || linear(4)) {
        return None;
    }
    let bias = ((lod_bias.clamp(-16.0, 15.99) * 256.0).round() as i32 as u32) & 0x7fff;
    let bits = u32::from(linear(4)) << 2 | u32::from(linear(2)) << 3 | u32::from(linear(0)) << 4;
    Some(reduction | bits | bias << BIAS)
}

/// The register space of the second binding of samplers in `space`.
pub fn twin_space(space: u32) -> u32 {
    space.wrapping_add(0x5a00_0000)
}

/// The space where the whole sampler heap is bound, for shaders that index it.
pub const HEAP_SPACE: u32 = 0x5b00_0000;

/// What a shader's samplers may be.
#[derive(Debug, Clone, Default)]
pub struct Filters {
    /// Static samplers: register, space, and word (0 for ordinary ones).
    pub statics: Vec<(u32, u32, u32)>,
    /// Others may be min/max samplers, and have their second binding.
    pub heaps: bool,
}

impl Filters {
    pub fn is_empty(&self) -> bool {
        !self.heaps && self.statics.iter().all(|s| s.2 == 0)
    }
}

/// Texture coordinates of a `DXIL::ResourceKind`: how many are filtered, and whether an array
/// index follows.
fn coordinates(kind: i64) -> Option<(usize, bool)> {
    match kind {
        1 => Some((1, false)),
        2 => Some((2, false)),
        4 => Some((3, false)),
        6 => Some((1, true)),
        7 => Some((2, true)),
        _ => None,
    }
}

/// A sampler's handle, as made.
#[derive(Clone, Copy)]
enum Source {
    /// A static sampler's word.
    Static(u32),
    /// By the instruction that made it (its item, its value).
    Made(usize, u64),
}

/// The second bindings of samplers in the shader's list of resources, where the converter looks
/// up what a handle names.
struct Twins<'a> {
    /// Another range of the shader's, to make them like.
    like: Option<&'a Range<'a>>,
    next: i64,
    /// (space, first register, how many) -> range ID.
    made: HashMap<(u32, i64, i64), V>,
}

impl Twins<'_> {
    fn get(&mut self, add: &mut Additions<'_>, m: &Module, at: (u32, i64, i64)) -> Res<V> {
        if let Some(id) = self.made.get(&at) {
            return Ok(*id);
        }
        let like = self.like.ok_or("a shader that lists no resources")?;
        let i32_type = m.type_of_int(32).ok_or("no i32")?;
        let id = add.int(32, self.next)?;
        self.next += 1;
        let values = [i64::from(at.0 as i32), at.1, at.2, RAW_BUFFER, 0];
        let mut operands = Vec::new();
        for v in values {
            let v = add.int(32, v)?;
            operands.push(add.md_value(i32_type, v));
        }
        // ID, symbol, name, space, first register, count, kind, samples, tags.
        let id_operand = add.md_value(i32_type, id);
        let record = [&[id_operand, like.record[1], like.record[2]], operands.as_slice(), &[0]].concat();
        add.md_srv(record)?;
        self.made.insert(at, id);
        Ok(id)
    }
}

/// The module with every use of a min/max sampler replaced, or `None` if it has none.
pub fn rewrite(bitcode: &[u8], filters: &Filters) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    if !m.symbols.values().any(|n| n.starts_with("dx.op.sample")) {
        return Ok(None);
    }
    let mut add = Additions::new(&m);
    let samplers = m.ranges(3)?;
    let textures = m.ranges(0)?;
    let others = [m.ranges(1)?, m.ranges(2)?];
    let like = textures.iter().chain(&samplers).chain(others.iter().flatten()).next();
    let mut twins = Twins { like, next: textures.iter().map(|r| r.id + 1).max().unwrap_or(0), made: HashMap::new() };
    let mut edits = Vec::new();
    let mut found = false;
    for (items, params) in m.bodies()? {
        let (f, first) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let statics = |register: i64, space: i64| {
            filters.statics.iter().find(|s| (i64::from(s.0), i64::from(s.1)) == (register, space)).map(|s| s.2)
        };

        // First: which samplers and textures each call uses.
        let mut sources: HashMap<u64, Source> = HashMap::new();
        let mut kinds: HashMap<u64, i64> = HashMap::new();
        let mut uses = Vec::new(); // (item, value, source, coordinates)
        let mut next = first;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            if let Some(call) = f.dx_op(r, next)? {
                let int = |i: usize| call.args.get(i).and_then(|v| f.int(*v));
                match call.op {
                    CREATE_HANDLE if int(1) == Some(3) => {
                        let id = int(2).ok_or("a handle of no range")?;
                        let range = samplers.iter().find(|r| r.id == id).ok_or("a sampler of no range")?;
                        let of = |i: usize| m.md_int(range.record, i).ok_or("a sampler of no register");
                        let fixed = statics(int(3).unwrap_or(of(4)?), of(3)?);
                        sources.insert(next, fixed.map_or(Source::Made(i, next), Source::Static));
                    }
                    CREATE_HANDLE if int(1) == Some(0) => {
                        let id = int(2).ok_or("a handle of no range")?;
                        if let Some(kind) = textures.iter().find(|r| r.id == id).and_then(|r| m.md_int(r.record, 6)) {
                            kinds.insert(next, kind);
                        }
                    }
                    HANDLE_FROM_BINDING => {
                        if let Some(Const::Binding([lower, _, space, 3])) = call.args.get(1).and_then(|v| f.constant(*v)) {
                            let fixed = statics(int(2).unwrap_or(lower), space);
                            sources.insert(next, fixed.map_or(Source::Made(i, next), Source::Static));
                        }
                    }
                    HANDLE_FROM_HEAP if int(2).is_some_and(|v| v != 0) => {
                        sources.insert(next, Source::Made(i, next));
                    }
                    ANNOTATE_HANDLE => {
                        if let Some(s) = sources.get(&call.args[1]).copied() {
                            sources.insert(next, s);
                        } else if let Some(Const::Properties(p)) = call.args.get(2).and_then(|v| f.constant(*v)) {
                            kinds.insert(next, p & 0xff);
                        }
                    }
                    SAMPLE..=SAMPLE_GRAD => match (sources.get(&call.args[2]), kinds.get(&call.args[1])) {
                        (Some(Source::Static(0)), _) => {}
                        (Some(Source::Made(..)), _) if !filters.heaps => {}
                        (Some(source), Some(kind)) => match coordinates(*kind) {
                            Some(c) => uses.push((i, next, *source, c)),
                            None if matches!(source, Source::Static(_)) => {
                                crate::unsupported!("a min/max sampler filter on a cube map: averaged instead");
                            }
                            None => {}
                        },
                        _ => crate::unsupported!("a shader that chooses between samplers: a min/max filter would average"),
                    },
                    _ => {}
                }
            }
            next += u64::from(defines);
        }

        // Then: a heap's sampler's word, right after its handle.
        let made: HashSet<(usize, u64)> = uses.iter().filter_map(|u| match u.2 { Source::Made(i, v) => Some((i, v)), _ => None }).collect();
        let mut made: Vec<_> = made.into_iter().collect();
        made.sort_unstable();
        let mut words: HashMap<u64, V> = HashMap::new();
        let mut local = 0;
        for (i, value) in made {
            let Item::Record(r) = &items[i] else { continue };
            let call = f.dx_op(r, value)?.ok_or("a handle made by no call")?;
            let mut args: Vec<V> = call.args.iter().map(|v| V::Old(*v)).collect();
            let i32_type = add.ty(Type::Int(32))?;
            let mut body = Body::starting_at(local);
            let raw = match call.op {
                CREATE_HANDLE => {
                    let id = f.int(call.args[2]).ok_or("a handle of no range")?;
                    let range = samplers.iter().find(|r| r.id == id).ok_or("a sampler of no range")?;
                    let of = |i: usize| m.md_int(range.record, i).ok_or("a sampler of no register");
                    let twin = twins.get(&mut add, &m, (twin_space(of(3)? as u32), of(4)?, of(5)?))?;
                    args[1] = add.int(8, 0)?;
                    args[2] = twin;
                    body.call_like(&call, r, &args)
                }
                op => {
                    let bounds = |add: &mut Additions<'_>, lower: i64, upper: i64, space: u32| -> Res<V> {
                        let ty = *m.names.get("dx.types.ResBind").ok_or("no binding type")?;
                        let members = [add.int(32, lower)?, add.int(32, upper)?, add.int(32, i64::from(space as i32))?, add.int(8, 0)?];
                        Ok(add.aggregate(ty, &members))
                    };
                    let unannotated = if op == HANDLE_FROM_BINDING {
                        let Some(Const::Binding([lower, upper, space, _])) = f.constant(call.args[1]) else { return Err("a sampler of no register") };
                        let space = twin_space(space as u32);
                        let count = if upper == -1 { -1 } else { upper - lower + 1 };
                        twins.get(&mut add, &m, (space, lower, count))?;
                        args[1] = bounds(&mut add, lower, upper, space)?;
                        body.call_like(&call, r, &args)
                    } else {
                        // (op, index, is the sampler heap, non-uniform) -> (op, binding, index, non-uniform)
                        let (i32_type, i1) = (add.ty(Type::Int(32))?, add.ty(Type::Int(1))?);
                        let handle = *m.names.get("dx.types.Handle").ok_or("no handle type")?;
                        let i8 = add.ty(Type::Int(8))?;
                        twins.get(&mut add, &m, (HEAP_SPACE, 0, -1))?;
                        let bind = add.named("dx.types.ResBind", &[i32_type, i32_type, i32_type, i8]);
                        let make = add.declare("dx.op.createHandleFromBinding", handle, &[i32_type, bind, i32_type, i1])?;
                        let members = [add.int(32, 0)?, add.int(32, -1)?, add.int(32, i64::from(HEAP_SPACE))?, add.int(8, 0)?];
                        let whole = add.aggregate(bind, &members);
                        let op = add.int(32, HANDLE_FROM_BINDING)?;
                        body.call(make, &[op, whole, args[1], args[3]])
                    };
                    let annotate = m.function("dx.op.annotateHandle").ok_or("no annotateHandle")?;
                    let ty = *m.functions.get(&annotate).ok_or("annotateHandle isn't a function")?;
                    let properties = *m.names.get("dx.types.ResourceProperties").ok_or("no properties type")?;
                    let (kind, zero) = (add.int(32, RAW_BUFFER)?, add.int(32, 0)?);
                    let properties = add.aggregate(properties, &[kind, zero]);
                    let op = add.int(32, ANNOTATE_HANDLE)?;
                    body.call((V::Old(annotate), ty), &[op, unannotated, properties])
                }
            };
            let (op, undef) = (add.int(32, GET_DIMENSIONS)?, add.undef(i32_type));
            let dimensions = get_dimensions(&mut add, &m)?;
            let size = body.call(dimensions, &[op, raw, undef]);
            words.insert(value, body.extract(size, 0));
            local = body.next();
            here.insert(i, Edit { after: body.insts, ..Edit::default() });
        }

        // And the calls.
        for (i, value, source, (dims, array)) in uses {
            let Item::Record(r) = &items[i] else { continue };
            let call = f.dx_op(r, value)?.ok_or("a sample that isn't a call")?;
            let given = |n: usize| call.args.get(n).is_some_and(|v| f.constant(*v) != Some(Const::Undef));
            let shape = Shape {
                op: call.op,
                dims,
                array,
                offsets: given(7),
                clamp: match call.op {
                    SAMPLE => given(10),
                    SAMPLE_BIAS => given(11),
                    SAMPLE_GRAD => given(16),
                    _ => false,
                },
            };
            let ty = *m.functions.get(&call.call.callee).ok_or("a sample that isn't a function")?;
            let sampler = shape.function(&mut add, &m, call.name, (V::Old(call.call.callee), ty), &call.call.params, call.call.ret)?;
            let word = match source {
                Source::Static(w) => add.int(32, i64::from(w))?,
                Source::Made(_, v) => words[&v],
            };
            let args = call.args.iter().map(|v| V::Old(*v)).chain([word]).map(O::Value);
            let head = [O::Raw(0), O::Raw(1 << 15), O::Raw(u64::from(sampler.1)), O::Value(sampler.0)];
            let replace = Some(Inst { code: 34, ops: head.into_iter().chain(args).collect(), defines: None });
            here.insert(i, Edit { replace, ..Edit::default() });
            found = true;
        }
        edits.push(here);
    }
    if !found {
        return Ok(None);
    }
    m.write(add, &edits).map(Some)
}

/// A kind of `Sample*` call: each gets one function.
struct Shape {
    op: i64,
    /// Coordinates filtered.
    dims: usize,
    /// An array index after them.
    array: bool,
    offsets: bool,
    clamp: bool,
}

/// What the function's body is made with.
struct Kit {
    float: u32,
    i32_type: u32,
    unary: (V, u32),
    dimensions: (V, u32),
    /// `dx.op.sampleLevel`, of the call's own type.
    level: (V, u32),
}

impl Shape {
    /// The function for calls like this of `original` (`name`), whose parameters it takes, then
    /// the sampler's word.
    fn function(&self, add: &mut Additions<'_>, m: &Module, name: &str, original: (V, u32), params: &[u32], ret: u32) -> Res<(V, u32)> {
        let overload = name.rsplit('.').next().unwrap_or("f32");
        let mine = format!(
            "doors.{}{}{}{}{}.{overload}",
            ["sample", "sampleBias", "sampleLevel", "sampleGrad"][(self.op - SAMPLE) as usize],
            self.dims,
            if self.array { "a" } else { "" },
            if self.offsets { "o" } else { "" },
            if self.clamp { "c" } else { "" },
        );
        let (float, i32_type, i1) = (add.ty(Type::Float)?, add.ty(Type::Int(32))?, add.ty(Type::Int(1))?);
        let handle = *m.names.get("dx.types.Handle").ok_or("no handle type")?;
        let kit = Kit {
            float,
            i32_type,
            unary: add.declare("dx.op.unary.f32", float, &[i32_type, float])?,
            dimensions: get_dimensions(add, m)?,
            level: add.declare(
                &format!("dx.op.sampleLevel.{overload}"),
                ret,
                &[i32_type, handle, handle, float, float, float, float, i32_type, i32_type, i32_type, float],
            )?,
        };
        let lod = add.declare("dx.op.calculateLOD.f32", float, &[i32_type, handle, handle, float, float, float, i1])?;
        let takes: Vec<u32> = params.iter().copied().chain([i32_type]).collect();
        add.define(&mine, ret, &takes, |add| self.body(add, &kit, original, lod, params.len() as u32, ret, overload == "f16"))
    }

    fn body(&self, add: &mut Additions<'_>, kit: &Kit, original: (V, u32), calculate_lod: (V, u32), params: u32, ret: u32, half_floats: bool) -> Res<Body> {
        let mut b = Body::default();
        let word = V::Param(params);
        let (one, zero) = (add.int(32, 1)?, add.int(32, 0)?);
        let (texture, sampler) = (V::Param(1), V::Param(2));
        let (zero_f, half) = (add.float(0.0)?, add.float(0.5)?);

        // Blocks: 0 this; 1 the call as it was; 2 the nearer mip; 3 the farther; 4 the end.
        let less = b.bin(bin::SUB, word, one);
        let end = add.int(32, END - 1)?;
        let special = b.cmp(cmp::U_LT, less, end);
        b.branch_if(special, 2, 1);
        b.block();
        let args: Vec<V> = (0..params).map(V::Param).collect();
        let plain = b.call(original, &args);
        b.ret(plain);

        b.block();
        let get = add.int(32, GET_DIMENSIONS)?;
        let base = b.call(kit.dimensions, &[get, texture, zero]);
        let levels = b.extract(base, 3);
        let last = b.bin(bin::SUB, levels, one);
        let last = b.cast(cast::SI_TO_FP, last, kit.float);
        // The mip level, as the original call would have it.
        let mut lod = match self.op {
            SAMPLE_LEVEL => V::Param(10),
            SAMPLE_GRAD => {
                // log2 of the longer of the two gradients, in texels.
                let mut longest = None;
                for first in [10, 13] {
                    let mut sum = None;
                    for d in 0..self.dims {
                        let size = b.extract(base, d as u64);
                        let size = b.cast(cast::SI_TO_FP, size, kit.float);
                        let v = b.bin(bin::MUL, V::Param(first + d as u32), size);
                        let v = b.bin(bin::MUL, v, v);
                        sum = Some(match sum {
                            Some(s) => b.bin(bin::ADD, s, v),
                            None => v,
                        });
                    }
                    let sum = sum.ok_or("no coordinates")?;
                    longest = Some(match longest {
                        Some(l) => {
                            let more = b.cmp(cmp::F_GT, sum, l);
                            b.select(more, sum, l)
                        }
                        None => sum,
                    });
                }
                let op = add.int(32, LOG2)?;
                let log = b.call(kit.unary, &[op, longest.ok_or("no gradients")?]);
                b.bin(bin::MUL, log, half)
            }
            _ => {
                let (op, clamped) = (add.int(32, CALCULATE_LOD)?, add.int(1, -1)?);
                b.call(calculate_lod, &[op, texture, sampler, V::Param(3), V::Param(4), V::Param(5), clamped])
            }
        };
        if self.op == SAMPLE_BIAS {
            lod = b.bin(bin::ADD, lod, V::Param(10));
        }
        let (up, down) = (add.int(32, i64::from(32 - 23))?, add.int(32, i64::from(32 - 23 + BIAS))?);
        let bias = b.bin(bin::SHL, word, up);
        let bias = b.bin(bin::ASHR, bias, down);
        let bias = b.cast(cast::SI_TO_FP, bias, kit.float);
        let step = add.float(1.0 / 256.0)?;
        let bias = b.bin(bin::MUL, bias, step);
        lod = b.bin(bin::ADD, lod, bias);
        let at_least = |b: &mut Body, v: V, low: V| {
            let more = b.cmp(cmp::F_GT, v, low);
            b.select(more, v, low)
        };
        if self.clamp {
            lod = at_least(&mut b, lod, V::Param(params - 1));
        }
        lod = at_least(&mut b, lod, zero_f);
        let fewer = b.cmp(cmp::F_LT, lod, last);
        lod = b.select(fewer, lod, last);
        // The filters for it.
        let (min, mag, mip) = (add.int(32, MIN_LINEAR)?, add.int(32, MAG_LINEAR)?, add.int(32, MIP_LINEAR)?);
        let minified = b.cmp(cmp::F_GT, lod, zero_f);
        let which = b.select(minified, min, mag);
        let linear = b.bin(bin::AND, word, which);
        let linear = b.cmp(cmp::NE, linear, zero);
        let between = b.bin(bin::AND, word, mip);
        let between = b.cmp(cmp::NE, between, zero);
        let (three, max) = (add.int(32, 3)?, add.int(32, MAXIMUM)?);
        let maximum = b.bin(bin::AND, word, three);
        let maximum = b.cmp(cmp::EQ, maximum, max);
        let rounded = b.bin(bin::ADD, lod, half);
        let near = b.select(between, lod, rounded);
        let floor = add.int(32, FLOOR)?;
        let near = b.call(kit.unary, &[floor, near]);
        let (first, status) = self.footprint(add, &mut b, kit, near, linear, maximum)?;
        // The next mip has a weight if the level is far enough between them to count.
        let fraction = b.bin(bin::SUB, lod, near);
        let counts = b.cmp(cmp::F_GE, fraction, step);
        let i1_false = add.int(1, 0)?;
        let counts = b.select(between, counts, i1_false);
        b.branch_if(counts, 3, 4);

        b.block();
        let one_f = add.float(1.0)?;
        let far = b.bin(bin::ADD, near, one_f);
        let (second, _) = self.footprint(add, &mut b, kit, far, linear, maximum)?;
        let both: Vec<V> = first.iter().zip(&second).map(|(a, c)| extreme(&mut b, maximum, *a, *c)).collect();
        b.branch(4);

        b.block();
        // The channels' type is what the results' first member is.
        let channel = if half_floats { add.ty(Type::Half)? } else { kit.float };
        let merged: Vec<V> = first.iter().zip(&both).map(|(a, c)| b.phi(channel, &[(*a, 2), (*c, 3)])).collect();
        let mut result = add.undef(ret);
        for (i, v) in merged.into_iter().enumerate() {
            result = b.insert(result, v, i as u64);
        }
        let result = b.insert(result, status, 4);
        b.ret(result);
        Ok(b)
    }

    /// The extreme texel around the coordinates in mip `lod`, per channel, and the status of the
    /// first one read.
    fn footprint(&self, add: &mut Additions<'_>, b: &mut Body, kit: &Kit, lod: V, linear: V, maximum: V) -> Res<([V; 4], V)> {
        let level = b.cast(cast::FP_TO_SI, lod, kit.i32_type);
        let get = add.int(32, GET_DIMENSIONS)?;
        let dims = b.call(kit.dimensions, &[get, V::Param(1), level]);
        let (half, fine, step) = (add.float(0.5)?, add.float(256.0)?, add.float(1.0 / 256.0)?);
        let (floor, ceil, even) = (add.int(32, FLOOR)?, add.int(32, CEIL)?, add.int(32, ROUND_EVEN)?);
        let mut centres = Vec::new();
        for d in 0..self.dims {
            let size = b.extract(dims, d as u64);
            let size = b.cast(cast::SI_TO_FP, size, kit.float);
            let mut at = b.bin(bin::MUL, V::Param(3 + d as u32), size);
            if self.offsets {
                let offset = b.cast(cast::SI_TO_FP, V::Param(7 + d as u32), kit.float);
                at = b.bin(bin::ADD, at, offset);
            }
            // Between texel centres in 256ths, as the hardware weighs them: a texel whose weight
            // rounds to nothing isn't touched.
            let p = b.bin(bin::SUB, at, half);
            let p = b.bin(bin::MUL, p, fine);
            let p = b.call(kit.unary, &[even, p]);
            let p = b.bin(bin::MUL, p, step);
            let low = b.call(kit.unary, &[floor, p]);
            let high = b.call(kit.unary, &[ceil, p]);
            let only = b.call(kit.unary, &[floor, at]);
            centres.push([low, high].map(|v| {
                let v = b.select(linear, v, only);
                let v = b.bin(bin::ADD, v, half);
                b.bin(bin::DIV, v, size)
            }));
        }
        let (op, none, none_f) = (add.int(32, SAMPLE_LEVEL)?, add.undef(kit.i32_type), add.undef(kit.float));
        let mut best: Option<([V; 4], V)> = None;
        for corner in 0..1usize << self.dims {
            let mut args = vec![op, V::Param(1), V::Param(2)];
            args.extend(centres.iter().enumerate().map(|(d, c)| c[corner >> d & 1]));
            if self.array {
                args.push(V::Param(3 + self.dims as u32));
            }
            args.resize(7, none_f);
            args.extend([none, none, none, lod]);
            let texel = b.call(kit.level, &args);
            let channels: [V; 4] = std::array::from_fn(|c| b.extract(texel, c as u64));
            best = Some(match best {
                Some((so_far, status)) => (std::array::from_fn(|c| extreme(b, maximum, so_far[c], channels[c])), status),
                None => (channels, b.extract(texel, 4)),
            });
        }
        best.ok_or("no texels")
    }
}

/// The larger of two values if `maximum`, else the smaller.
fn extreme(b: &mut Body, maximum: V, a: V, c: V) -> V {
    let greater = b.cmp(cmp::F_GT, c, a);
    let less = b.cmp(cmp::F_LT, c, a);
    let take = b.select(maximum, greater, less);
    b.select(take, c, a)
}

#[cfg(test)]
mod tests {
    use crate::root_signature::RootSignature;
    use crate::shader::{ConverterRootSignature, Stage, convert_with};

    /// Converts the compute shader `DOORS_DXIL` against the root signature `DOORS_RS`.
    #[test]
    #[ignore = "needs DOORS_DXIL and DOORS_RS"]
    fn converts_a_dump() {
        crate::log::set_level(crate::log::Level::Trace);
        crate::shader_cache::set_dir(Some(None));
        crate::resource::expect_min_max_in_heaps();
        let read = |v: &str| std::fs::read(std::env::var(v).unwrap()).unwrap();
        let rs = ConverterRootSignature::new(&RootSignature::parse(&read("DOORS_RS")).unwrap()).unwrap();
        println!("{:?}", rs.layout);
        let c = convert_with(&read("DOORS_DXIL"), "main", Stage::Compute, Some(&rs)).unwrap();
        println!("{} bytes", c.metallib.len());
    }

    /// Converts a tessellation pipeline: `DOORS_VS`, `DOORS_HS` and `DOORS_DS`, to `DOORS_OUT`.
    #[test]
    #[ignore = "needs DOORS_VS, DOORS_HS, DOORS_DS, DOORS_RS and DOORS_OUT"]
    fn converts_a_tessellation_pipeline() {
        crate::shader_cache::set_dir(Some(None));
        let read = |v: &str| std::fs::read(std::env::var(v).unwrap()).unwrap();
        let rs = ConverterRootSignature::new(&RootSignature::parse(&read("DOORS_RS")).unwrap()).unwrap();
        println!("{:?}", rs.layout);
        let t = crate::shader::convert_tessellation(&read("DOORS_VS"), &read("DOORS_HS"), &read("DOORS_DS"), None, &[], Some(&rs)).unwrap();
        let out = std::env::var("DOORS_OUT").unwrap();
        for (name, c) in [("vs", &t.vertex.metallib), ("hs", &t.hull), ("ds", &t.domain)] {
            std::fs::write(format!("{out}.{name}.metallib"), c).unwrap();
        }
    }
}
