//! Makes a geometry shader record what it emits, for [`crate::stream_out`] to put in the app's
//! buffers: every vertex goes to a slot of the primitive it came from, in scratch memory the
//! shader finds through a root UAV of its own.

use crate::dxil_edit::{Additions, Body, DxOp, Edit, Edits, Function, Item, Module, Res, Type, V, bin, cast, cmp};
use crate::dxil_patch::CREATE_HANDLE;
use crate::stream_out::{Copy, Declaration, Output, SLOTS, StreamOutput};

/// The register space of the scratch memory (`u0`).
pub(crate) const SCRATCH_SPACE: u32 = 0x5c00_0001;

/// The scratch starts with where things are, in bytes from its start: the draw instance's
/// number, the counts and the vertices.
pub(crate) const HEADER: u32 = 16;
/// What each primitive counts for each stream: its vertices, and where its last strip starts.
pub(crate) const COUNTS: u32 = 8;

const LOAD_INPUT: i64 = 4;
const STORE_OUTPUT: i64 = 5;
const BUFFER_LOAD: i64 = 68;
const BUFFER_STORE: i64 = 69;
const EMIT: i64 = 97;
const CUT: i64 = 98;
const EMIT_THEN_CUT: i64 = 99;
const GS_INSTANCE_ID: i64 = 100;
const PRIMITIVE_ID: i64 = 108;

/// `DXIL::ResourceKind::RawBuffer`.
const RAW_BUFFER: i64 = 11;
/// `DXIL::SemanticKind::InstanceID`.
const INSTANCE: i64 = 2;

/// What a geometry shader says of itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Emits {
    pub max_vertices: u32,
    /// A bit for each stream.
    pub streams: u32,
    /// Vertices per primitive of its topology.
    pub vertices: u32,
    pub instances: u32,
}

/// One stream's vertices in the scratch memory.
#[derive(Debug, Clone, Default)]
pub(crate) struct Record {
    /// From an output (ID, row, column) to a word of the vertex.
    pub words: Vec<((i64, i64, i64), u32)>,
    /// From those words to the app's buffers.
    pub copies: Vec<Copy>,
    /// In bytes, among a primitive's; and the size of each, position in its strip included.
    pub at: u32,
    pub size: u32,
}

/// How a shader's vertices are laid out in the scratch memory.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub emits: Emits,
    pub records: [Record; SLOTS],
    /// Bytes of vertices per primitive.
    pub size: u32,
}

/// Reads a geometry shader's properties and works out what to record of each vertex.
pub(crate) fn layout(container: &[u8], so: &StreamOutput) -> Result<Layout, String> {
    let m = Module::parse(crate::dxil_patch::bitcode(container).ok_or("no DXIL")?)?;
    // Input primitive, most vertices, streams, output topology, instances.
    let state = m.property(1).ok_or("a geometry shader that doesn't describe itself")?;
    let field = |i| m.md_int(state, i).ok_or("a geometry shader that doesn't describe itself");
    let vertices = match field(3)? {
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    };
    let emits = Emits { max_vertices: field(1)? as u32, streams: field(2)? as u32, vertices, instances: field(4)?.max(1) as u32 };
    let registers = crate::dxbc::output_registers(container)?;
    let mut records: [Record; SLOTS] = Default::default();
    let mut to = [0; SLOTS];
    for d in &so.declarations {
        let slot = to.get_mut(d.slot as usize).ok_or("stream output to a slot past 3")?;
        if let Some(name) = &d.semantic {
            let record = records.get_mut(d.stream as usize).ok_or("stream output of a stream past 3")?;
            let missing = || format!("stream output of {name}{} of stream {}, which the shader doesn't output", d.index, d.stream);
            // Streams share registers, so the semantic says which element it is.
            let (id, row) = m
                .outputs()
                .iter()
                .find_map(|e| {
                    let stream = m.md_field(m.md_operand(e, 10), 0).unwrap_or(0);
                    if stream != i64::from(d.stream) {
                        return None;
                    }
                    let (id, rows, column, first) = (m.md_int(e, 0)?, m.md_int(e, 6)?, m.md_int(e, 9)?, m.md_int(e, 8)?);
                    let row = (0..rows).find(|row| {
                        registers.iter().any(|(semantic, index, register, mask)| {
                            i64::from(*register) == first + row
                                && i64::from(mask.trailing_zeros()) == column
                                && *index == d.index
                                && semantic.eq_ignore_ascii_case(name)
                        })
                    })?;
                    Some((id, row))
                })
                .ok_or_else(missing)?;
            let from = 4 * record.words.len() as u32;
            for i in 0..d.count {
                record.words.push(((id, row, i64::from(d.start + i)), record.words.len() as u32));
            }
            record.copies.push(Copy { from, slot: d.slot, to: *slot, words: d.count });
        }
        *slot += 4 * d.count;
    }
    let mut size = 0;
    for r in &mut records {
        r.at = size;
        r.size = 4 + 4 * r.words.len() as u32;
        if !r.words.is_empty() {
            // One more, for what's emitted past the most there may be.
            size += r.size * (emits.max_vertices + 1);
        }
    }
    Ok(Layout { emits, records, size })
}

/// Stream output of all a geometry shader emits to its first stream, for nothing to rasterize.
pub(crate) fn everything(container: &[u8]) -> Result<StreamOutput, String> {
    let m = Module::parse(crate::dxil_patch::bitcode(container).ok_or("no DXIL")?)?;
    let registers = crate::dxbc::output_registers(container)?;
    let mut declarations = Vec::new();
    for e in m.outputs() {
        let field = |i| m.md_int(e, i).ok_or("an output that's not described");
        if m.md_field(m.md_operand(e, 10), 0).unwrap_or(0) != 0 {
            continue;
        }
        let (rows, count, first, column) = (field(6)?, field(7)? as u32, field(8)?, field(9)?);
        for row in first..first + rows {
            let (semantic, index, ..) = registers
                .iter()
                .find(|(_, _, register, mask)| i64::from(*register) == row && i64::from(mask.trailing_zeros()) == column)
                .ok_or("an output the signature doesn't list")?;
            declarations.push(Declaration { stream: 0, semantic: Some(semantic.clone()), index: *index, start: 0, count, slot: 0 });
        }
    }
    Ok(StreamOutput { declarations, strides: Vec::new(), rasterized: None })
}

/// The outputs of [`everything`] in a recorded vertex, after its position in its strip.
pub(crate) fn recorded_outputs(everything: &StreamOutput) -> Vec<Output> {
    let mut at = 4;
    let place = |d: &Declaration| {
        let offset = at;
        at += 4 * d.count;
        Some(Output { semantic: d.semantic.clone()?, index: d.index, components: d.count, offset })
    };
    everything.declarations.iter().filter_map(place).collect()
}

/// The scratch memory and what reaches it, declared in a module.
struct Scratch {
    create: (V, u32),
    load: (V, u32),
    store: (V, u32),
    create_args: [V; 5],
    load_op: V,
    store_op: V,
    one_word: V,
    nothing: V,
}

impl Scratch {
    fn new(m: &Module, add: &mut Additions) -> Res<Self> {
        let i32_type = m.type_of_int(32).ok_or("no i32")?;
        let i8_type = add.ty(Type::Int(8))?;
        let i1_type = add.ty(Type::Int(1))?;
        let void = add.ty(Type::Void)?;
        let bytes = add.ty(Type::Pointer(i8_type))?;
        let handle = add.named("dx.types.Handle", &[bytes]);
        let loaded = add.named("dx.types.ResRet.i32", &[i32_type; 5]);
        let id = m.ranges(1)?.iter().map(|r| r.id + 1).max().unwrap_or(0);

        // ID, variable, name, space, register, count, kind, coherent, counter, ordered, tags.
        let class = add.named("struct.RWByteAddressBuffer", &[i32_type]);
        let class = add.ty(Type::Pointer(class))?;
        let variable = add.undef(class);
        let variable = add.md_value(class, variable);
        let no = add.int(1, 0)?;
        let no = add.md_value(i1_type, no);
        let mut int = |v: i64| -> Res<u64> {
            let v = add.int(32, v)?;
            Ok(add.md_value(i32_type, v))
        };
        let (id_md, space, zero, one, kind) = (int(id)?, int(i64::from(SCRATCH_SPACE as i32))?, int(0)?, int(1)?, int(RAW_BUFFER)?);
        let name = m.metadata_string().ok_or("no names")?;
        add.md_uav(vec![id_md, variable, name, space, zero, one, kind, no, no, no, 0])?;

        Ok(Self {
            create: add.declare("dx.op.createHandle", handle, &[i32_type, i8_type, i32_type, i32_type, i1_type])?,
            load: add.declare("dx.op.bufferLoad.i32", loaded, &[i32_type, handle, i32_type, i32_type])?,
            store: add.declare("dx.op.bufferStore.i32", void, &[i32_type, handle, i32_type, i32_type, i32_type, i32_type, i32_type, i32_type, i8_type])?,
            create_args: [add.int(32, CREATE_HANDLE)?, add.int(8, 1)?, add.int(32, id)?, add.int(32, 0)?, add.int(1, 0)?],
            load_op: add.int(32, BUFFER_LOAD)?,
            store_op: add.int(32, BUFFER_STORE)?,
            one_word: add.int(8, 1)?,
            nothing: add.undef(i32_type),
        })
    }

    fn handle(&self, b: &mut Body) -> V {
        b.call(self.create, &self.create_args)
    }

    fn load(&self, b: &mut Body, handle: V, at: V) -> V {
        let v = b.call(self.load, &[self.load_op, handle, at, self.nothing]);
        b.extract(v, 0)
    }

    fn store(&self, b: &mut Body, handle: V, at: V, v: V) {
        b.effect(self.store, &[self.store_op, handle, at, self.nothing, v, self.nothing, self.nothing, self.nothing, self.one_word]);
    }
}

/// The index of a body's first instruction.
fn first_instruction(items: &[Item]) -> Res<usize> {
    // Past the count of basic blocks.
    items.iter().position(|i| matches!(i, Item::Record(r) if r.code != 1)).ok_or("an empty function")
}

/// A geometry shader that records what it emits. What it emits to streams other than
/// `rasterized` (all of them, if there's none) goes no further.
pub(crate) fn record(bitcode: &[u8], layout: &Layout, rasterized: Option<u32>) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    let mut add = Additions::new(&m);
    let scratch = Scratch::new(&m, &mut add)?;
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let primitive = add.declare("dx.op.primitiveID.i32", i32_type, &[i32_type])?;
    let instance = add.declare("dx.op.gsInstanceID.i32", i32_type, &[i32_type])?;
    let (primitive_op, instance_op) = (add.int(32, PRIMITIVE_ID)?, add.int(32, GS_INSTANCE_ID)?);
    let emits = layout.emits;
    let (instances, counts_size, size) =
        (add.int(32, emits.instances.into())?, add.int(32, (COUNTS * SLOTS as u32).into())?, add.int(32, layout.size.into())?);
    let (four, eight, zero, one) = (add.int(32, 4)?, add.int(32, 8)?, add.int(32, 0)?, add.int(32, 1)?);
    let most = add.int(32, emits.max_vertices.into())?;

    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let start = first_instruction(items)?;
        let mut b = Body::starting_at(0);
        let handle = scratch.handle(&mut b);
        let n = b.call(primitive, &[primitive_op]);
        let n = b.bin(bin::MUL, n, instances);
        let which = b.call(instance, &[instance_op]);
        let n = b.bin(bin::ADD, n, which);
        let counts = scratch.load(&mut b, handle, four);
        let offset = b.bin(bin::MUL, n, counts_size);
        let counts = b.bin(bin::ADD, counts, offset);
        let vertices = scratch.load(&mut b, handle, eight);
        let offset = b.bin(bin::MUL, n, size);
        let vertices = b.bin(bin::ADD, vertices, offset);
        let mut local = b.next();
        here.insert(start, Edit { before: b.insts, ..Edit::default() });

        // Where a stream's count and strip start are, how many vertices it has, and the next's slot.
        let slot = |add: &mut Additions, b: &mut Body, stream: usize| -> Res<(V, V, V)> {
            let at = add.int(32, (COUNTS as usize * stream) as i64)?;
            let at = b.bin(bin::ADD, counts, at);
            let count = scratch.load(b, handle, at);
            let fits = b.cmp(cmp::U_LT, count, most);
            let i = b.select(fits, count, most);
            let r = &layout.records[stream];
            let (size, first) = (add.int(32, r.size.into())?, add.int(32, r.at.into())?);
            let offset = b.bin(bin::MUL, i, size);
            let to = b.bin(bin::ADD, vertices, offset);
            Ok((at, count, b.bin(bin::ADD, to, first)))
        };
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            let mut b = Body::starting_at(local);
            let mut edit = Edit::default();
            if let Some(call) = f.dx_op(r, next)? {
                let int = |i: usize| call.args.get(i).and_then(|v| f.int(*v));
                match call.op {
                    STORE_OUTPUT => store(&f, &call, layout, |stream, word| {
                        let (_, _, to) = slot(&mut add, &mut b, stream)?;
                        let word = add.int(32, (4 + 4 * word).into())?;
                        let at = b.bin(bin::ADD, to, word);
                        let mut v = V::Old(call.args[4]);
                        if call.name.ends_with(".f32") {
                            v = b.cast(cast::BIT, v, i32_type);
                        } else if !call.name.ends_with(".i32") {
                            return Err("stream output of 16-bit values");
                        }
                        scratch.store(&mut b, handle, at, v);
                        Ok(())
                    })?,
                    EMIT | CUT | EMIT_THEN_CUT => {
                        let stream = int(1).ok_or("a stream chosen at run time")? as usize;
                        if layout.records.get(stream).is_some_and(|r| !r.words.is_empty()) {
                            let (at, count, to) = slot(&mut add, &mut b, stream)?;
                            let strip = b.bin(bin::ADD, at, four);
                            let mut count = count;
                            if call.op != CUT {
                                let first = scratch.load(&mut b, handle, strip);
                                let position = b.bin(bin::SUB, count, first);
                                scratch.store(&mut b, handle, to, position);
                                count = b.bin(bin::ADD, count, one);
                                scratch.store(&mut b, handle, at, count);
                            }
                            if call.op != EMIT {
                                scratch.store(&mut b, handle, strip, count);
                            }
                        }
                        if emits.streams != 1 && rasterized != Some(stream as u32) {
                            // Something without effect in its place.
                            let same = scratch.load(&mut b, handle, zero);
                            let mut instead = Body::starting_at(b.next());
                            scratch.store(&mut instead, handle, zero, same);
                            edit.replace = instead.insts.pop();
                        }
                    }
                    _ => {}
                }
            }
            local = b.next();
            if !b.insts.is_empty() || edit.replace.is_some() {
                let at = here.entry(i).or_default();
                at.before.extend(b.insts);
                at.replace = edit.replace;
            }
            next += u64::from(defines);
        }
        edits.push(here);
    }
    m.write(add, &edits).map(Some)
}

/// Calls `each` with the stream and word an output's component is recorded as, if it is.
fn store(f: &Function, call: &DxOp, layout: &Layout, mut each: impl FnMut(usize, u32) -> Res<()>) -> Res<()> {
    let int = |i: usize| call.args.get(i).and_then(|v| f.int(*v));
    let id = int(1).ok_or("an output chosen at run time")?;
    for (stream, r) in layout.records.iter().enumerate() {
        for ((output, row, column), word) in &r.words {
            if *output != id {
                continue;
            }
            let (Some(at_row), Some(at_column)) = (int(2), int(3)) else { return Err("stream output of an output indexed at run time") };
            if (at_row, at_column) == (*row, *column) {
                each(stream, *word)?;
            }
        }
    }
    Ok(())
}

/// A vertex shader whose instance numbers start at the scratch memory's: each instance of a
/// draw is drawn on its own. `None` if it doesn't use them.
pub(crate) fn number_instances(bitcode: &[u8]) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    let instance: Vec<i64> = m.inputs().iter().filter(|e| m.md_int(e, 3) == Some(INSTANCE)).filter_map(|e| m.md_int(e, 0)).collect();
    if instance.is_empty() {
        return Ok(None);
    }
    let mut add = Additions::new(&m);
    let scratch = Scratch::new(&m, &mut add)?;
    let zero = add.int(32, 0)?;
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            if let Some(call) = f.dx_op(r, next)?
                && call.op == LOAD_INPUT
                && call.args.get(1).and_then(|v| f.int(*v)).is_some_and(|id| instance.contains(&id))
            {
                let mut b = Body::starting_at(local);
                let handle = scratch.handle(&mut b);
                let first = scratch.load(&mut b, handle, zero);
                let V::Local(sum) = b.bin(bin::ADD, V::Itself, first) else { unreachable!("an instruction") };
                local = b.next();
                here.insert(i, Edit { after: b.insts, redirect: Some(sum), ..Edit::default() });
            }
            next += u64::from(defines);
        }
        edits.push(here);
    }
    m.write(add, &edits).map(Some)
}
