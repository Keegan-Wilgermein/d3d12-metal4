//! Typed buffers that don't start on a 16-byte boundary, in DXIL.
//!
//! A Metal texture-buffer view starts on a 16-byte boundary, a D3D12 typed buffer view on any
//! element. The converter has a descriptor field for the elements in between, and ignores it
//! (its output has no trace of it). So before conversion, this rewrites the shader: every load,
//! store and atomic on a typed buffer adds the view's skip. The shader gets it by asking for the
//! size of a raw buffer bound to the same register, which the converter reads from the
//! descriptor's length ([`crate::resource::Descriptor::typed_buffer`] puts the skip there; a
//! typed buffer's own size comes from its texture).
//!
//! DXIL is LLVM 3.7 bitcode, whose instructions name values by how far back they were defined.
//! Adding instructions renumbers everything after them, so the module is read whole, changed
//! and written again (without abbreviations, which are only compression). Anything here that
//! isn't understood leaves the shader as it was.

use std::collections::{HashMap, HashSet};

/// Part of the shader cache's key: changes whenever what this makes does.
pub const VERSION: u32 = 1;

type Res<T> = Result<T, &'static str>;

// ---- Bitstream ----

#[derive(Debug, Clone)]
enum Item {
    Block { id: u32, items: Vec<Item> },
    Record(Record),
}

#[derive(Debug, Clone)]
struct Record {
    code: u32,
    ops: Vec<u64>,
}

#[derive(Debug, Clone)]
enum Op {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Char6,
    Blob,
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
    /// Abbreviations by block ID, from BLOCKINFO.
    info: HashMap<u32, Vec<Vec<Op>>>,
}

impl Reader<'_> {
    fn bits(&mut self, n: u32) -> Res<u64> {
        let mut v = 0u64;
        if n > 64 || self.at + n as usize > self.data.len() * 8 {
            return Err("bitcode ends early");
        }
        let mut got = 0;
        while got < n {
            let (byte, bit) = (self.at / 8, (self.at % 8) as u32);
            let take = (8 - bit).min(n - got);
            let part = (u64::from(self.data[byte]) >> bit) & ((1 << take) - 1);
            v |= part << got;
            got += take;
            self.at += take as usize;
        }
        Ok(v)
    }

    fn vbr(&mut self, n: u32) -> Res<u64> {
        if !(2..=32).contains(&n) {
            return Err("odd VBR width");
        }
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let part = self.bits(n)?;
            v |= (part & ((1 << (n - 1)) - 1)).checked_shl(shift).unwrap_or(0);
            if part >> (n - 1) == 0 {
                return Ok(v);
            }
            shift += n - 1;
            if shift > 70 {
                return Err("runaway VBR");
            }
        }
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(32);
    }

    fn abbrev(&mut self) -> Res<Vec<Op>> {
        let n = self.vbr(5)?;
        let mut ops = Vec::new();
        for _ in 0..n {
            ops.push(if self.bits(1)? == 1 {
                Op::Literal(self.vbr(8)?)
            } else {
                match self.bits(3)? {
                    1 => match self.vbr(5)? {
                        0 => Op::Literal(0),
                        w => Op::Fixed(w as u32),
                    },
                    2 => match self.vbr(5)? {
                        0 => Op::Literal(0),
                        w => Op::Vbr(w as u32),
                    },
                    3 => Op::Array,
                    4 => Op::Char6,
                    5 => Op::Blob,
                    _ => return Err("unknown abbreviation encoding"),
                }
            });
        }
        Ok(ops)
    }

    fn scalar(&mut self, op: &Op) -> Res<u64> {
        Ok(match *op {
            Op::Literal(v) => v,
            Op::Fixed(w) => self.bits(w)?,
            Op::Vbr(w) => self.vbr(w)?,
            Op::Char6 => {
                u64::from(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._"[self.bits(6)? as usize])
            }
            Op::Array | Op::Blob => return Err("nested abbreviation operand"),
        })
    }

    fn abbreviated(&mut self, abbrev: &[Op]) -> Res<Record> {
        let mut values = Vec::new();
        let mut i = 0;
        while i < abbrev.len() {
            match &abbrev[i] {
                Op::Array => {
                    let n = self.vbr(6)?;
                    let element = abbrev.get(i + 1).ok_or("array abbreviation without an element")?.clone();
                    for _ in 0..n {
                        values.push(self.scalar(&element)?);
                    }
                    i += 1;
                }
                Op::Blob => return Err("blob record"),
                op => values.push(self.scalar(op)?),
            }
            i += 1;
        }
        if values.is_empty() {
            return Err("empty record");
        }
        let code = values.remove(0) as u32;
        Ok(Record { code, ops: values })
    }

    /// A block's contents, up to its END_BLOCK (or the end of the data, at the top).
    fn block(&mut self, id: u32, width: u32, top: bool) -> Res<Vec<Item>> {
        let mut abbrevs = self.info.get(&id).cloned().unwrap_or_default();
        let mut items = Vec::new();
        let mut described = None;
        loop {
            if top && (self.at + 32 > self.data.len() * 8 || !items.is_empty()) {
                return Ok(items); // one module; what follows is padding
            }
            match self.bits(width)? {
                0 => {
                    self.align();
                    return Ok(items);
                }
                1 => {
                    let sub = self.vbr(8)? as u32;
                    let sub_width = self.vbr(4)? as u32;
                    self.align();
                    self.bits(32)?;
                    let sub_items = self.block(sub, sub_width, false)?;
                    if sub != 0 {
                        items.push(Item::Block { id: sub, items: sub_items });
                    }
                }
                2 => {
                    let a = self.abbrev()?;
                    if id == 0 {
                        self.info.entry(described.ok_or("BLOCKINFO abbreviation for no block")?).or_default().push(a);
                    } else {
                        abbrevs.push(a);
                    }
                }
                3 => {
                    let code = self.vbr(6)? as u32;
                    let n = self.vbr(6)?;
                    let mut ops = Vec::new();
                    for _ in 0..n {
                        ops.push(self.vbr(6)?);
                    }
                    if id == 0 {
                        if code == 1 {
                            described = ops.first().map(|v| *v as u32);
                        }
                    } else {
                        items.push(Item::Record(Record { code, ops }));
                    }
                }
                n => {
                    let a = abbrevs.get(n as usize - 4).ok_or("unknown abbreviation")?.clone();
                    items.push(Item::Record(self.abbreviated(&a)?));
                }
            }
        }
    }
}

#[derive(Default)]
struct Writer {
    out: Vec<u8>,
    word: u64,
    used: u32,
}

/// Abbreviation ID width of the blocks written.
const WIDTH: u32 = 2;

impl Writer {
    fn bits(&mut self, v: u64, n: u32) {
        self.word |= v << self.used;
        self.used += n;
        while self.used >= 8 {
            self.out.push(self.word as u8);
            self.word >>= 8;
            self.used -= 8;
        }
    }

    fn vbr(&mut self, mut v: u64, n: u32) {
        let top = 1u64 << (n - 1);
        while v >= top {
            self.bits((v & (top - 1)) | top, n);
            v >>= n - 1;
        }
        self.bits(v, n);
    }

    fn align(&mut self) {
        if self.used > 0 {
            self.bits(0, 8 - self.used);
        }
        while !self.out.len().is_multiple_of(4) {
            self.out.push(0);
        }
    }

    fn block(&mut self, id: u32, items: &[Item], width: u32) {
        self.bits(1, width);
        self.vbr(u64::from(id), 8);
        self.vbr(u64::from(WIDTH), 4);
        self.align();
        let len_at = self.out.len();
        self.out.extend([0; 4]);
        for item in items {
            match item {
                Item::Block { id, items } => self.block(*id, items, WIDTH),
                Item::Record(r) => {
                    self.bits(3, WIDTH);
                    self.vbr(u64::from(r.code), 6);
                    self.vbr(r.ops.len() as u64, 6);
                    for op in &r.ops {
                        self.vbr(*op, 6);
                    }
                }
            }
        }
        self.bits(0, WIDTH);
        self.align();
        let words = ((self.out.len() - len_at - 4) / 4) as u32;
        self.out[len_at..len_at + 4].copy_from_slice(&words.to_le_bytes());
    }
}

// ---- The module ----

mod block {
    pub const MODULE: u32 = 8;
    pub const CONSTANTS: u32 = 11;
    pub const FUNCTION: u32 = 12;
    pub const SYMTAB: u32 = 14;
    pub const METADATA: u32 = 15;
    pub const ATTACHMENT: u32 = 16;
    pub const TYPES: u32 = 17;
    pub const USELIST: u32 = 18;
}

#[derive(Debug, Clone)]
enum Type {
    Void,
    Int(u32),
    Pointer(u32),
    Function { ret: u32, params: Vec<u32> },
    Struct,
    Label,
    Metadata,
    Other,
}

/// What a constant is, as far as needed here.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Const {
    Int(i64),
    /// `%dx.types.ResourceProperties`: its first word.
    Properties(i64),
    Other,
}

/// `(old value number) -> new`: globals stay, what's after the globals moves past the added
/// function, what's after the module's constants past the added constants too.
#[derive(Clone, Copy)]
struct Shift {
    globals: u64,
    module: u64,
    functions: u64,
    constants: u64,
}

impl Shift {
    fn map(&self, v: u64) -> u64 {
        if v < self.globals {
            v
        } else if v < self.module {
            v + self.functions
        } else {
            v + self.functions + self.constants
        }
    }
}

/// `DXIL::ResourceKind`.
const TYPED_BUFFER: i64 = 10;
const RAW_BUFFER: i64 = 11;
/// The UAV bit of `%dx.types.ResourceProperties`.
const UAV_PROPERTY: i64 = 1 << 12;

fn unsign(v: u64) -> i64 {
    if v & 1 == 0 { (v >> 1) as i64 } else { -((v >> 1) as i64) }
}

fn sign(v: i64) -> u64 {
    if v >= 0 { (v as u64) << 1 } else { ((v.unsigned_abs()) << 1) | 1 }
}

fn text(ops: &[u64]) -> String {
    ops.iter().map(|c| *c as u8 as char).collect()
}

fn records(items: &[Item], id: u32) -> impl Iterator<Item = &Vec<Item>> {
    items.iter().filter_map(move |i| match i {
        Item::Block { id: b, items } if *b == id => Some(items),
        _ => None,
    })
}

struct Module {
    items: Vec<Item>,
    types: Vec<Type>,
    names: HashMap<String, u32>,
    /// Function type of each global value that's a function.
    functions: HashMap<u64, u32>,
    globals: u64,
    /// Module-level constants by value number.
    constants: HashMap<u64, Const>,
    /// Values numbered at module level (globals and constants).
    module_values: u64,
    symbols: HashMap<u64, String>,
    /// The ranges that are typed buffers (below shader model 6.6).
    typed: Vec<Typed>,
    /// How many metadata nodes there are.
    metadata: u64,
}

/// A typed buffer range in `!dx.resources`.
struct Typed {
    /// 0 for SRVs, 1 for UAVs.
    class: i64,
    id: i64,
    /// The ID of the raw buffer range added over it.
    raw: i64,
    /// The metadata node listing its class's ranges.
    list: u64,
    /// Its own record's operands.
    record: Vec<u64>,
}

fn parse_types(items: &[Item]) -> (Vec<Type>, HashMap<String, u32>) {
    let (mut types, mut names) = (Vec::new(), HashMap::new());
    let mut name = None;
    for item in items {
        let Item::Record(r) = item else { continue };
        let t = match r.code {
            1 => continue, // NUMENTRY
            19 => {
                name = Some(text(&r.ops));
                continue;
            }
            2 => Type::Void,
            5 => Type::Label,
            7 => Type::Int(r.ops.first().copied().unwrap_or(0) as u32),
            8 => Type::Pointer(r.ops.first().copied().unwrap_or(0) as u32),
            16 => Type::Metadata,
            18 | 20 => {
                if r.code == 20
                    && let Some(n) = name.take()
                {
                    names.insert(n, types.len() as u32);
                }
                Type::Struct
            }
            21 if r.ops.len() >= 2 => {
                Type::Function { ret: r.ops[1] as u32, params: r.ops[2..].iter().map(|v| *v as u32).collect() }
            }
            _ => Type::Other,
        };
        types.push(t);
    }
    (types, names)
}

/// The constants of a CONSTANTS block, numbered from `first`; returns the next number.
fn parse_constants(items: &[Item], types: &[Type], first: u64, out: &mut HashMap<u64, Const>) -> u64 {
    let mut n = first;
    let mut ty = 0u32;
    for item in items {
        let Item::Record(r) = item else { continue };
        if r.code == 1 {
            ty = r.ops.first().copied().unwrap_or(0) as u32;
            continue;
        }
        let int = matches!(types.get(ty as usize), Some(Type::Int(_)));
        let c = match r.code {
            2 if int => Const::Int(0),
            4 if int => Const::Int(unsign(r.ops.first().copied().unwrap_or(0))),
            // Only constants before it are known, which is how they come.
            7 if r.ops.len() == 2 => match out.get(&r.ops[0]) {
                Some(Const::Int(v)) => Const::Properties(*v),
                _ => Const::Other,
            },
            _ => Const::Other,
        };
        out.insert(n, c);
        n += 1;
    }
    n
}

impl Module {
    fn parse(bitcode: &[u8]) -> Res<Self> {
        if bitcode.get(..4) != Some(b"BC\xc0\xde") {
            return Err("not bitcode");
        }
        let mut reader = Reader { data: bitcode, at: 32, info: HashMap::new() };
        let top = reader.block(u32::MAX, 2, true)?;
        let Some(Item::Block { id: block::MODULE, items }) = top.into_iter().next() else { return Err("no module") };
        let mut m = Module {
            items,
            types: Vec::new(),
            names: HashMap::new(),
            functions: HashMap::new(),
            globals: 0,
            constants: HashMap::new(),
            module_values: 0,
            symbols: HashMap::new(),
            typed: Vec::new(),
            metadata: 0,
        };
        let mut relative = false;
        let mut seen_constants = false;
        for item in &m.items {
            match item {
                Item::Record(r) => match r.code {
                    1 => relative = r.ops.first() == Some(&1),
                    7 | 8 | 9 | 14 => {
                        if seen_constants {
                            return Err("a global after the constants");
                        }
                        if r.code == 8 {
                            let mut ty = *r.ops.first().ok_or("short function record")? as u32;
                            if let Some(Type::Pointer(p)) = m.types.get(ty as usize) {
                                ty = *p;
                            }
                            m.functions.insert(m.globals, ty);
                        }
                        m.globals += 1;
                        m.module_values = m.globals;
                    }
                    _ => {}
                },
                Item::Block { id: block::TYPES, items } => (m.types, m.names) = parse_types(items),
                Item::Block { id: block::CONSTANTS, items } => {
                    seen_constants = true;
                    m.module_values = parse_constants(items, &m.types, m.module_values, &mut m.constants);
                }
                Item::Block { id: block::SYMTAB, items } => {
                    for i in items {
                        if let Item::Record(Record { code: 1, ops }) = i
                            && let Some((v, name)) = ops.split_first()
                        {
                            m.symbols.insert(*v, text(name));
                        }
                    }
                }
                Item::Block { .. } => {}
            }
        }
        if !relative {
            return Err("absolute value numbers");
        }
        m.find_typed()?;
        Ok(m)
    }

    /// Reads `!dx.resources` for the SRV and UAV ranges that are typed buffers.
    fn find_typed(&mut self) -> Res<()> {
        // Metadata numbers: every record but names, kinds and named nodes defines one.
        enum Md {
            Value(u64),
            Node(Vec<u64>),
            Other,
        }
        let mut nodes = Vec::new();
        let mut name = String::new();
        let mut resources = None;
        for md in records(&self.items, block::METADATA) {
            for item in md {
                let Item::Record(r) = item else { continue };
                match r.code {
                    4 => name = text(&r.ops),
                    6 => {}
                    10 => {
                        if name == "dx.resources" {
                            resources = r.ops.first().copied();
                        }
                    }
                    2 => nodes.push(Md::Value(r.ops.get(1).copied().unwrap_or(0))),
                    // Operands are numbers plus one; 0 is null.
                    3 | 5 => nodes.push(Md::Node(r.ops.clone())),
                    _ => nodes.push(Md::Other),
                }
            }
        }
        self.metadata = nodes.len() as u64;
        let node = |n: Option<u64>| match n.and_then(|n| nodes.get(n as usize)) {
            Some(Md::Node(ops)) => ops.as_slice(),
            _ => &[],
        };
        let operand = |ops: &[u64], i: usize| ops.get(i).copied().and_then(|v| v.checked_sub(1));
        let int = |n: Option<u64>| match n.and_then(|n| nodes.get(n as usize)) {
            Some(Md::Value(v)) => match self.constants.get(v) {
                Some(Const::Int(i)) => Some(*i),
                _ => None,
            },
            _ => None,
        };
        let lists = node(resources);
        let mut typed = Vec::new();
        for class in 0..2 {
            let Some(list) = operand(lists, class) else { continue };
            let mut ids = 0;
            let mut found = Vec::new();
            for i in 0..node(Some(list)).len() {
                let record = node(operand(node(Some(list)), i));
                let id = int(operand(record, 0)).ok_or("a resource of no ID")?;
                ids = ids.max(id + 1);
                // (ID, symbol, name, space, base, count, kind, …)
                if int(operand(record, 6)) == Some(TYPED_BUFFER) {
                    found.push((id, record.to_vec()));
                }
            }
            for (id, record) in found {
                typed.push(Typed { class: class as i64, id, raw: ids, list, record });
                ids += 1;
            }
        }
        self.typed = typed;
        Ok(())
    }

    fn type_of_int(&self, bits: u32) -> Option<u32> {
        self.types.iter().position(|t| matches!(t, Type::Int(b) if *b == bits)).map(|i| i as u32)
    }
}

// ---- Functions ----

/// An operand of an instruction record: which of its numbers are values, and how.
enum Slot {
    /// A value, relative; followed by its type if it's a forward reference.
    ValueType,
    /// A value, relative.
    Value,
    /// A value, relative and signed (phi).
    Signed,
    /// A value's absolute number.
    Absolute,
    /// Anything else: kept.
    Raw,
}

/// `DX.op` codes: the index operand of typed buffer accesses.
const OPS: [i64; 4] = [68, 69, 78, 79]; // bufferLoad, bufferStore, atomicBinOp, atomicCompareExchange
const CREATE_HANDLE: i64 = 57;
const ANNOTATE_HANDLE: i64 = 216;
const GET_DIMENSIONS: i64 = 72;


struct Function<'a> {
    module: &'a Module,
    /// Constants by value number, module's and function's.
    constants: HashMap<u64, Const>,
}

impl Function<'_> {
    /// An instruction's operand slots, and the type of value it defines (`None`: void).
    fn slots(&self, r: &Record, next: u64) -> Res<(Vec<Slot>, bool)> {
        use Slot::*;
        let n = r.ops.len();
        let mut s = Vec::new();
        // A value with a type when it's a forward reference.
        let vt = |s: &mut Vec<Slot>, at: &mut usize| -> Res<()> {
            let rel = *r.ops.get(*at).ok_or("short instruction")?;
            s.push(ValueType);
            *at += 1;
            if next.wrapping_sub(rel) & 0xffff_ffff >= next {
                s.push(Raw);
                *at += 1;
            }
            Ok(())
        };
        let mut at = 0;
        let defines = match r.code {
            1 | 15 | 33 | 35 => false,
            36 => false, // fence
            2 => {
                vt(&mut s, &mut at)?;
                s.push(Value);
                true
            }
            3 => {
                vt(&mut s, &mut at)?;
                true
            }
            43 => {
                s.extend([Raw, Raw]);
                at = 2;
                while at < n {
                    vt(&mut s, &mut at)?;
                }
                true
            }
            29 => {
                vt(&mut s, &mut at)?;
                s.push(Value);
                at += 1;
                vt(&mut s, &mut at)?;
                true
            }
            6 => {
                vt(&mut s, &mut at)?;
                vt(&mut s, &mut at)?;
                true
            }
            7 | 8 => {
                vt(&mut s, &mut at)?;
                s.push(Value);
                at += 1;
                vt(&mut s, &mut at)?;
                true
            }
            9 | 28 => {
                vt(&mut s, &mut at)?;
                s.push(Value);
                true
            }
            10 => {
                if n > 0 {
                    vt(&mut s, &mut at)?;
                }
                false
            }
            11 => {
                if n == 3 {
                    s.extend([Raw, Raw, Value]);
                }
                false
            }
            12 => {
                s.extend([Raw, Value, Raw]);
                for i in 3..n {
                    s.push(if i % 2 == 1 { Absolute } else { Raw });
                }
                false
            }
            16 => {
                s.push(Raw);
                for i in 1..n {
                    s.push(if i % 2 == 1 { Signed } else { Raw });
                }
                true
            }
            19 => {
                s.extend([Raw, Raw, Absolute]);
                true
            }
            20 | 41 => {
                vt(&mut s, &mut at)?;
                true
            }
            44 | 45 => {
                vt(&mut s, &mut at)?;
                vt(&mut s, &mut at)?;
                false
            }
            38 => {
                vt(&mut s, &mut at)?;
                s.push(Value);
                true
            }
            46 => {
                vt(&mut s, &mut at)?;
                vt(&mut s, &mut at)?;
                s.push(Value);
                true
            }
            26 => {
                vt(&mut s, &mut at)?;
                true
            }
            27 => {
                vt(&mut s, &mut at)?;
                vt(&mut s, &mut at)?;
                true
            }
            34 => {
                let call = self.call(r, next)?;
                for _ in 0..call.callee_at {
                    s.push(Raw);
                }
                s.push(Value);
                for p in &call.params {
                    s.push(match self.module.types.get(*p as usize) {
                        Some(Type::Label) => Raw,
                        Some(Type::Metadata) => return Err("a call with metadata"),
                        _ => Value,
                    });
                }
                if s.len() != n {
                    return Err("a call with extra operands");
                }
                !matches!(self.module.types.get(call.ret as usize), Some(Type::Void))
            }
            _ => return Err("an unknown instruction"),
        };
        s.resize_with(n.max(s.len()), || Raw);
        Ok((s, defines))
    }

    fn call(&self, r: &Record, next: u64) -> Res<Call> {
        let cc = *r.ops.get(1).ok_or("short call")?;
        let mut at = 2;
        let mut ty = None;
        if cc >> 15 & 1 == 1 {
            ty = Some(*r.ops.get(at).ok_or("short call")? as u32);
            at += 1;
        }
        let rel = *r.ops.get(at).ok_or("short call")?;
        let callee = next.wrapping_sub(rel) & 0xffff_ffff;
        if callee >= next {
            return Err("a call through a forward reference");
        }
        let ty = ty.or_else(|| self.module.functions.get(&callee).copied()).ok_or("a call of no function")?;
        match self.module.types.get(ty as usize) {
            Some(Type::Function { ret, params }) => Ok(Call { callee, callee_at: at, ret: *ret, params: params.clone() }),
            _ => Err("a call of no function type"),
        }
    }
}

struct Call {
    callee: u64,
    callee_at: usize,
    ret: u32,
    params: Vec<u32>,
}

/// What the patch adds at module level, by new value and type numbers.
struct Added {
    /// `dx.op.getDimensions`, and its function type.
    dimensions: u64,
    dimensions_type: u32,
    /// `i32 72` and `i32 undef`.
    op: u64,
    undef: u64,
    /// The raw range's ID for each typed range ((class, id)).
    raw: HashMap<(i64, i64), u64>,
    /// The raw buffer properties for an SRV and a UAV.
    properties: [u64; 2],
}

/// LLVM's binary operators.
const ADD: u64 = 0;
const SUB: u64 = 1;

/// What happens at one instruction.
enum Patch {
    /// The handle of a typed buffer: the raw one and its size come after it. The call's operand
    /// to change, and what to (a new value).
    Handle { operand: usize, to: u64 },
    /// A typed buffer access: its index, at this operand, gains the skip of the handle at this
    /// value.
    Access { handle: u64, operand: usize },
    /// The first result of the shader's own GetDimensions loses the skip of the handle.
    Length { handle: u64 },
}

/// A function body, rewritten, and how many accesses were patched. Every body changes, as the
/// values it refers to have moved.
fn rewrite_function(m: &Module, shift: Shift, added: &Added, items: &[Item], params: u64) -> Res<(Vec<Item>, usize)> {
    let mut f = Function { module: m, constants: m.constants.clone() };
    // Values: the module's, the parameters, the function's constants, its instructions.
    let mut first = m.module_values + params;
    for c in records(items, block::CONSTANTS) {
        first = parse_constants(c, &m.types, first, &mut f.constants);
    }

    // First: the patches, and each instruction's new value.
    let mut handles: HashSet<u64> = HashSet::new();
    let mut dimensions: HashMap<u64, u64> = HashMap::new(); // GetDimensions -> handle
    let mut patches: HashMap<usize, Patch> = HashMap::new(); // by item
    let mut moved: HashMap<u64, u64> = HashMap::new(); // value -> how far instructions added move it
    let (mut next, mut extra, mut accesses) = (first, 0u64, 0);
    for (i, item) in items.iter().enumerate() {
        let Item::Record(r) = item else { continue };
        let (_, defines) = f.slots(r, next)?;
        let value = |rel: u64| next.wrapping_sub(rel) & 0xffff_ffff;
        // What an instruction adds after itself counts from the next value on.
        let mut after = 0;
        if r.code == 34 {
            let call = f.call(r, next)?;
            if m.symbols.get(&call.callee).is_some_and(|n| n.starts_with("dx.op.")) {
                let args: Vec<u64> = r.ops[call.callee_at + 1..].iter().map(|rel| value(*rel)).collect();
                let constant = |i: usize| args.get(i).and_then(|v| f.constants.get(v)).copied();
                let int = |i: usize| match constant(i) {
                    Some(Const::Int(v)) => Some(v),
                    _ => None,
                };
                let typed = args.get(1).is_some_and(|h| handles.contains(h));
                match int(0) {
                    Some(CREATE_HANDLE) => {
                        let class = int(1).ok_or("a handle of no class")?;
                        let id = int(2).ok_or("a handle of no range")?;
                        if let Some(raw) = added.raw.get(&(class, id)) {
                            handles.insert(next);
                            patches.insert(i, Patch::Handle { operand: call.callee_at + 3, to: *raw });
                            after = 3;
                        }
                    }
                    Some(ANNOTATE_HANDLE) => {
                        let Some(Const::Properties(p)) = constant(2) else { return Err("a handle of unknown properties") };
                        if p & 0xff == TYPED_BUFFER {
                            handles.insert(next);
                            let to = added.properties[usize::from(p & UAV_PROPERTY != 0)];
                            patches.insert(i, Patch::Handle { operand: call.callee_at + 3, to });
                            after = 3;
                        }
                    }
                    Some(op) if OPS.contains(&op) && typed => {
                        // (op, handle, index, …), but atomicBinOp has its operation first.
                        let index = if op == 78 { 3 } else { 2 };
                        let operand = call.callee_at + 1 + index;
                        if args[index] >= next {
                            return Err("an index defined later");
                        }
                        patches.insert(i, Patch::Access { handle: args[1], operand });
                        extra += 1;
                        accesses += 1;
                    }
                    Some(GET_DIMENSIONS) if typed => {
                        dimensions.insert(next, args[1]);
                    }
                    _ => {}
                }
            }
        }
        if defines {
            if r.code == 26
                && r.ops.len() == 2
                && r.ops[1] == 0
                && let Some(handle) = dimensions.get(&value(r.ops[0]))
            {
                // What used the length uses the corrected one, right after it.
                patches.insert(i, Patch::Length { handle: *handle });
                extra += 1;
                accesses += 1;
            }
            moved.insert(next, extra);
            next += 1;
        }
        extra += after;
    }

    let base = m.module_values;
    let locals = shift.map(base) - base; // how far every local moves
    let map = |v: u64| -> u64 {
        if v < base {
            shift.map(v)
        } else {
            v + locals + moved.get(&v).copied().unwrap_or(0)
        }
    };
    // The skip of a handle: the third value after it.
    let skip_of = |handle: u64| map(handle) + 3;

    // Then: the body again.
    let mut out = Vec::with_capacity(items.len() + 2 * patches.len());
    let (mut old, mut new) = (first, first + locals);
    let mut instructions = Vec::new(); // instruction -> its new position
    let mut position = 0u64;
    for (i, item) in items.iter().enumerate() {
        let r = match item {
            Item::Record(r) => r,
            Item::Block { id: block::USELIST, .. } => continue,
            Item::Block { id, items } => {
                let fixed = match *id {
                    block::ATTACHMENT => items
                        .iter()
                        .map(|i| match i {
                            Item::Record(r) if r.ops.len() % 2 == 1 => {
                                let mut r = r.clone();
                                r.ops[0] = *instructions.get(r.ops[0] as usize).ok_or("metadata on no instruction")?;
                                Ok(Item::Record(r))
                            }
                            other => Ok(other.clone()),
                        })
                        .collect::<Res<_>>()?,
                    // Its nodes would be renumbered by the module's new ones.
                    block::METADATA => return Err("metadata in a function"),
                    _ => remap_items(*id, items, &map)?,
                };
                out.push(Item::Block { id: *id, items: fixed });
                continue;
            }
        };
        let (slots, defines) = f.slots(r, old)?;
        let patch = patches.get(&i);
        let mut emit = |new: &mut u64, code: u32, ops: Vec<u64>| {
            out.push(Item::Record(Record { code, ops }));
            *new += 1;
            *new - 1
        };
        let mut index = None;
        if let Some(Patch::Access { handle, operand }) = patch {
            let was = map(old.wrapping_sub(r.ops[*operand]) & 0xffff_ffff);
            let ops = vec![new - was, new - skip_of(*handle), ADD];
            index = Some((*operand, emit(&mut new, 2, ops)));
            position += 1;
        }
        let place = |r: &Record, new: u64| -> Record {
            let mut fixed = r.clone();
            for (slot, op) in slots.iter().zip(&mut fixed.ops) {
                match slot {
                    Slot::Raw => {}
                    Slot::Absolute => *op = map(*op),
                    Slot::Value | Slot::ValueType => *op = new.wrapping_sub(map(old.wrapping_sub(*op) & 0xffff_ffff)) & 0xffff_ffff,
                    Slot::Signed => *op = sign(new as i64 - map((old as i64 - unsign(*op)) as u64) as i64),
                }
            }
            fixed
        };
        let mut fixed = place(r, new);
        if let Some((operand, value)) = index {
            fixed.ops[operand] = new - value;
        }
        let code = r.code;
        out.push(Item::Record(fixed));
        if !matches!(code, 1 | 33 | 35) {
            instructions.push(position);
            position += 1;
        }
        let own = new;
        if defines {
            new += 1;
        }
        let mut emit = |new: &mut u64, code: u32, ops: Vec<u64>| {
            out.push(Item::Record(Record { code, ops }));
            *new += 1;
            *new - 1
        };
        match patch {
            Some(Patch::Handle { operand, to }) => {
                let mut again = place(r, new);
                again.ops[*operand] = new - to;
                let raw = emit(&mut new, code, again.ops);
                // call getDimensions(72, raw, undef): no attributes, an explicit type.
                let ops = vec![0, 1 << 15, u64::from(added.dimensions_type), new - added.dimensions, new - added.op, new - raw, new - added.undef];
                let dims = emit(&mut new, 34, ops);
                let ops = vec![new - dims, 0];
                emit(&mut new, 26, ops);
                position += 3;
            }
            Some(Patch::Length { handle }) => {
                let ops = vec![new - own, new - skip_of(*handle), SUB];
                emit(&mut new, 2, ops);
                position += 1;
            }
            _ => {}
        }
        if defines {
            old += 1;
        }
    }
    Ok((out, accesses))
}

/// A block's records with their absolute value numbers moved.
fn remap_items(id: u32, items: &[Item], map: &dyn Fn(u64) -> u64) -> Res<Vec<Item>> {
    items
        .iter()
        .map(|item| {
            let Item::Record(r) = item else { return Err("a nested block") };
            let mut r = r.clone();
            match id {
                block::SYMTAB => {
                    if r.code == 1 && !r.ops.is_empty() {
                        r.ops[0] = map(r.ops[0]);
                    }
                }
                block::METADATA => {
                    if r.code == 2 && r.ops.len() >= 2 {
                        r.ops[1] = map(r.ops[1]);
                    }
                }
                block::CONSTANTS => match r.code {
                    1..=6 | 8 | 9 | 22 => {}
                    7 => r.ops.iter_mut().for_each(|v| *v = map(*v)),
                    11 if r.ops.len() == 3 => r.ops[2] = map(r.ops[2]),
                    12 | 20 => {
                        // [pointee type if odd] then (type, value) pairs.
                        let start = r.ops.len() % 2;
                        for k in (start + 1..r.ops.len()).step_by(2) {
                            r.ops[k] = map(r.ops[k]);
                        }
                    }
                    _ => return Err("an unknown constant"),
                },
                _ => return Err("an unknown block in a function"),
            }
            Ok(Item::Record(r))
        })
        .collect()
}

/// The module with every typed buffer access patched, or `None` if it has none.
fn rewrite(bitcode: &[u8]) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    let annotated = m.symbols.values().any(|n| n == "dx.op.annotateHandle");
    if m.typed.is_empty() && !annotated {
        return Ok(None);
    }
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let handle_type = *m.names.get("dx.types.Handle").ok_or("no handle type")?;
    let existing = m.symbols.iter().find(|(_, n)| n.as_str() == "dx.op.getDimensions").map(|(v, _)| *v);

    // Types: the result struct and the function type, at the end of the table.
    let mut new_types = Vec::new();
    let mut type_count = m.types.len() as u32;
    let dimensions_type = match existing {
        Some(v) => *m.functions.get(&v).ok_or("getDimensions isn't a function")?,
        None => {
            let result = match m.names.get("dx.types.Dimensions") {
                Some(t) => *t,
                None => {
                    let name = "dx.types.Dimensions".bytes().map(u64::from).collect();
                    new_types.push(Item::Record(Record { code: 19, ops: name }));
                    new_types.push(Item::Record(Record { code: 20, ops: [vec![0], vec![u64::from(i32_type); 4]].concat() }));
                    type_count += 1;
                    type_count - 1
                }
            };
            let i = u64::from(i32_type);
            new_types.push(Item::Record(Record { code: 21, ops: vec![0, u64::from(result), i, u64::from(handle_type), i] }));
            type_count += 1;
            type_count - 1
        }
    };
    let new_functions = u64::from(existing.is_none());
    // Constants, after the module's: 72, undef, the raw kind, the raw ranges' IDs, and for
    // shader model 6.6 the raw properties.
    let first_constant = m.module_values + new_functions;
    let int = |v: i64| Record { code: 4, ops: vec![sign(v)] };
    let mut constants = vec![Record { code: 1, ops: vec![u64::from(i32_type)] }, int(GET_DIMENSIONS), Record { code: 3, ops: vec![] }, int(RAW_BUFFER)];
    let kind = first_constant + 2;
    let mut raw = HashMap::new();
    for t in &m.typed {
        raw.insert((t.class, t.id), first_constant + constants.len() as u64 - 1);
        constants.push(int(t.raw));
    }
    let mut properties = [0; 2];
    let mut count = constants.len() as u64 - 1;
    if annotated {
        let ty = *m.names.get("dx.types.ResourceProperties").ok_or("no properties type")?;
        let words = first_constant + count;
        constants.extend([int(RAW_BUFFER | UAV_PROPERTY), int(0)]);
        constants.push(Record { code: 1, ops: vec![u64::from(ty)] });
        constants.push(Record { code: 7, ops: vec![kind, words + 1] });
        constants.push(Record { code: 7, ops: vec![words, words + 1] });
        properties = [words + 2, words + 3];
        count += 4;
    }
    let shift = Shift { globals: m.globals, module: m.module_values, functions: new_functions, constants: count };
    let added = Added { dimensions: existing.unwrap_or(m.globals), dimensions_type, op: first_constant, undef: first_constant + 1, raw, properties };
    // Metadata: the raw kind's and each raw ID's value, then each raw range's record.
    let mut metadata = Vec::new();
    let mut lists: HashMap<u64, Vec<u64>> = HashMap::new(); // list node -> operands to add
    if !m.typed.is_empty() {
        let md_value = |v: u64| Item::Record(Record { code: 2, ops: vec![u64::from(i32_type), v] });
        metadata.push(md_value(kind));
        for t in &m.typed {
            metadata.push(md_value(added.raw[&(t.class, t.id)]));
        }
        for (i, t) in m.typed.iter().enumerate() {
            let mut record = t.record.clone();
            // Operands are numbers plus one.
            record[0] = m.metadata + 1 + i as u64 + 1;
            record[6] = m.metadata + 1;
            if let Some(tags) = record.last_mut() {
                *tags = 0; // the element type, which a raw buffer has none of
            }
            lists.entry(t.list).or_default().push(m.metadata + metadata.len() as u64 + 1);
            metadata.push(Item::Record(Record { code: 3, ops: record }));
        }
    }
    // The last block with nodes (one of kinds alone comes after it): the new ones must be in
    // the same block as what refers to them.
    let last_metadata = m.items.iter().rposition(|i| {
        matches!(i, Item::Block { id: block::METADATA, items }
            if items.iter().any(|i| matches!(i, Item::Record(r) if !matches!(r.code, 4 | 6 | 10))))
    });
    let mut md_number = 0u64;
    let map = |v: u64| shift.map(v);
    let last_global = m.items.iter().rposition(|i| matches!(i, Item::Record(r) if matches!(r.code, 7 | 8 | 9 | 14))).ok_or("no globals")?;
    let last_constants = m.items.iter().rposition(|i| matches!(i, Item::Block { id: block::CONSTANTS, .. })).ok_or("no constants")?;
    // Bodies come in the order of the functions that have one.
    let mut bodies = m.items.iter().filter_map(|i| match i {
        Item::Record(r) if r.code == 8 && r.ops.get(2) == Some(&0) => {
            let mut ty = r.ops[0] as u32;
            if let Some(Type::Pointer(p)) = m.types.get(ty as usize) {
                ty = *p;
            }
            match m.types.get(ty as usize) {
                Some(Type::Function { params, .. }) => Some(params.len() as u64),
                _ => Some(0),
            }
        }
        _ => None,
    });
    let mut patched = 0;
    let mut out = Vec::with_capacity(m.items.len() + 1);
    for (i, item) in m.items.iter().enumerate() {
        out.push(match item {
            Item::Record(r) if r.code == 7 => {
                let mut r = r.clone();
                // Its initializer's number plus one.
                if let Some(v) = r.ops.get_mut(2)
                    && *v != 0
                {
                    *v = map(*v - 1) + 1;
                }
                Item::Record(r)
            }
            Item::Record(r) => Item::Record(r.clone()),
            Item::Block { id: block::TYPES, items } => {
                let mut items = items.clone();
                items.extend(new_types.iter().cloned());
                for item in &mut items {
                    if let Item::Record(Record { code: 1, ops }) = item
                        && let Some(n) = ops.first_mut()
                    {
                        *n = u64::from(type_count);
                    }
                }
                Item::Block { id: block::TYPES, items }
            }
            Item::Block { id: block::CONSTANTS, items } => {
                let mut items = remap_items(block::CONSTANTS, items, &map)?;
                if i == last_constants {
                    items.extend(constants.iter().cloned().map(Item::Record));
                }
                Item::Block { id: block::CONSTANTS, items }
            }
            Item::Block { id: block::SYMTAB, items } => {
                let mut items = remap_items(block::SYMTAB, items, &map)?;
                if existing.is_none() {
                    let name = [vec![added.dimensions], "dx.op.getDimensions".bytes().map(u64::from).collect()].concat();
                    items.push(Item::Record(Record { code: 1, ops: name }));
                }
                Item::Block { id: block::SYMTAB, items }
            }
            Item::Block { id: block::METADATA, items } => {
                let mut items = remap_items(block::METADATA, items, &map)?;
                for item in &mut items {
                    let Item::Record(r) = item else { continue };
                    if matches!(r.code, 4 | 6 | 10) {
                        continue;
                    }
                    if let Some(more) = lists.get(&md_number) {
                        r.ops.extend(more);
                    }
                    md_number += 1;
                }
                if Some(i) == last_metadata {
                    items.append(&mut metadata);
                }
                Item::Block { id: block::METADATA, items }
            }
            Item::Block { id: block::FUNCTION, items } => {
                let params = bodies.next().ok_or("a body of no function")?;
                let (items, n) = rewrite_function(&m, shift, &added, items, params)?;
                patched += n;
                Item::Block { id: block::FUNCTION, items }
            }
            other => other.clone(),
        });
        if i == last_global && existing.is_none() {
            // Declared as another dx.op function is (linkage, no attributes).
            let like = m
                .items
                .iter()
                .find_map(|i| match i {
                    Item::Record(r) if r.code == 8 && r.ops.get(2) == Some(&1) => Some(r),
                    _ => None,
                })
                .ok_or("no declarations")?;
            let mut r = like.clone();
            r.ops[0] = u64::from(dimensions_type);
            if let Some(a) = r.ops.get_mut(4) {
                *a = 0;
            }
            out.push(Item::Record(r));
        }
    }
    if patched == 0 {
        return Ok(None);
    }
    let mut w = Writer::default();
    w.out.extend(b"BC\xc0\xde");
    w.block(block::MODULE, &out, 2);
    Ok(Some(w.out))
}

/// `dxil` (a container) with its typed buffer accesses patched, or `None` if it has none, or
/// can't be patched (logged).
pub fn patch(dxil: &[u8]) -> Option<Vec<u8>> {
    let u32_at = |at: usize| dxil.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")));
    let parts = u32_at(28)? as usize;
    for i in 0..parts {
        let at = u32_at(32 + 4 * i)? as usize;
        if dxil.get(at..at + 4) != Some(b"DXIL") {
            continue;
        }
        // Part: fourcc, size; then version, words, "DXIL", version, offset, size.
        let (program, size) = (at + 8, u32_at(at + 4)? as usize);
        let (offset, len) = (u32_at(program + 16)? as usize, u32_at(program + 20)? as usize);
        let start = program + 8 + offset;
        let bitcode = dxil.get(start..start + len)?;
        let new = match rewrite(bitcode) {
            Ok(new) => new?,
            Err(why) => {
                crate::unsupported!("typed buffers in a shader not patched for unaligned views: {why}");
                return None;
            }
        };
        let mut out = dxil[..start].to_vec();
        out.extend(&new);
        let end = program + size;
        let grown = out.len() as i64 - end as i64;
        out.extend(dxil.get(end..)?);
        let mut put = |at: usize, v: u32| out[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let total = dxil.len() as i64 + grown;
        let part = size as i64 + grown;
        put(24, total as u32);
        put(at + 4, part as u32);
        put(program + 4, (part / 4) as u32);
        put(program + 20, new.len() as u32);
        for j in 0..parts {
            let other = u32_at(32 + 4 * j)?;
            if other as usize > at {
                put(32 + 4 * j, (i64::from(other) + grown) as u32);
            }
        }
        // The hash covers what changed: zero means unsigned.
        out[4..20].fill(0);
        return Some(out);
    }
    None
}

#[cfg(test)]
mod tests {
    /// Patches every file in `DOORS_DXIL_DIR` into `DOORS_DXIL_OUT`.
    #[test]
    #[ignore = "needs DOORS_DXIL_DIR and DOORS_DXIL_OUT"]
    fn patches_a_dump() {
        let (dir, out) = (std::env::var("DOORS_DXIL_DIR").unwrap(), std::env::var("DOORS_DXIL_OUT").unwrap());
        crate::log::set_level(crate::log::Level::Warn);
        for f in std::fs::read_dir(dir).unwrap() {
            let f = f.unwrap().path();
            if f.extension().is_some_and(|e| e == "dxil")
                && let Some(p) = super::patch(&std::fs::read(&f).unwrap())
            {
                std::fs::write(std::path::Path::new(&out).join(f.file_name().unwrap()), p).unwrap();
            }
        }
    }
}
