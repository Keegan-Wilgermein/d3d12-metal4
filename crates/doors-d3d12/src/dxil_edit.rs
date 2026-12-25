//! Editing DXIL: a module read whole, changed, and written again.
//!
//! DXIL is LLVM 3.7 bitcode, whose instructions name values by how far back they were defined.
//! Adding instructions renumbers everything after them, so passes don't touch numbers: they
//! describe what to add ([`Additions`]) and change ([`Edit`]) in terms of [`V`], and
//! [`Module::write`] numbers it all. It's written without abbreviations, which are only
//! compression. Anything not understood is an error, and the shader is left as it was.

use std::collections::HashMap;

pub type Res<T> = Result<T, &'static str>;

// ---- Bitstream ----

#[derive(Debug, Clone)]
pub enum Item {
    Block { id: u32, items: Vec<Item> },
    Record(Record),
}

#[derive(Debug, Clone)]
pub struct Record {
    pub code: u32,
    pub ops: Vec<u64>,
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
    /// Records with blobs, if those are wanted: DXIL has none.
    blobs: Option<Vec<Blob>>,
}

/// A record with a blob: its block, code and operands, and where the blob is in the bitcode.
pub type Blob = (u32, u32, Vec<u64>, std::ops::Range<usize>);

/// Every record of a bitcode file, of any version, that has a blob.
pub fn blobs(bitcode: &[u8]) -> Res<Vec<Blob>> {
    if bitcode.get(..4) != Some(b"BC\xc0\xde") {
        return Err("not bitcode");
    }
    let mut reader = Reader { data: bitcode, at: 32, info: HashMap::new(), blobs: Some(Vec::new()) };
    // Until the first module's end: the strings of its symbols follow.
    while !reader.block(u32::MAX, 2, true)?.iter().any(|i| matches!(i, Item::Block { id: block::MODULE, .. } )) {
        if reader.at + 32 > bitcode.len() * 8 {
            return Err("no module");
        }
    }
    Ok(reader.blobs.unwrap_or_default())
}

/// The first `n` numbers of `data`, of `width` bits at a time.
pub fn vbrs(data: &[u8], width: u32, n: usize) -> Res<Vec<u64>> {
    let mut reader = Reader { data, at: 0, info: HashMap::new(), blobs: None };
    (0..n).map(|_| reader.vbr(width)).collect()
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

    fn abbreviated(&mut self, block: u32, abbrev: &[Op]) -> Res<Record> {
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
                Op::Blob => {
                    if self.blobs.is_none() {
                        return Err("blob record");
                    }
                    let n = self.vbr(6)? as usize;
                    self.align();
                    let start = self.at / 8;
                    self.at += n * 8;
                    self.align();
                    if start + n > self.data.len() || values.is_empty() {
                        return Err("bitcode ends early");
                    }
                    let record = (block, values[0] as u32, values[1..].to_vec(), start..start + n);
                    self.blobs.get_or_insert_default().push(record);
                }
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
                    items.push(Item::Record(self.abbreviated(id, &a)?));
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Writer {
    pub(crate) out: Vec<u8>,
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

    pub(crate) fn vbr(&mut self, mut v: u64, n: u32) {
        let top = 1u64 << (n - 1);
        while v >= top {
            self.bits((v & (top - 1)) | top, n);
            v >>= n - 1;
        }
        self.bits(v, n);
    }

    pub(crate) fn align(&mut self) {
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

pub mod block {
    pub const MODULE: u32 = 8;
    pub const CONSTANTS: u32 = 11;
    pub const FUNCTION: u32 = 12;
    pub const SYMTAB: u32 = 14;
    pub const METADATA: u32 = 15;
    pub const ATTACHMENT: u32 = 16;
    pub const TYPES: u32 = 17;
    pub const USELIST: u32 = 18;
}

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Void,
    Half,
    Float,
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
pub enum Const {
    Int(i64),
    Undef,
    /// `%dx.types.ResourceProperties`: its first word.
    Properties(i64),
    /// `%dx.types.ResBind`: lower and upper bound, space, class.
    Binding([i64; 4]),
    /// The address of an array's element: the array's value number, and the index's.
    Element(u64, u64),
    Other,
}

fn unsign(v: u64) -> i64 {
    if v & 1 == 0 { (v >> 1) as i64 } else { -((v >> 1) as i64) }
}

fn sign(v: i64) -> u64 {
    if v >= 0 { (v as u64) << 1 } else { ((v.unsigned_abs()) << 1) | 1 }
}

fn text(ops: &[u64]) -> String {
    ops.iter().map(|c| *c as u8 as char).collect()
}

pub fn records(items: &[Item], id: u32) -> impl Iterator<Item = &Vec<Item>> {
    items.iter().filter_map(move |i| match i {
        Item::Block { id: b, items } if *b == id => Some(items),
        _ => None,
    })
}

/// A node or value of the module's metadata.
pub enum Md {
    /// A value's number.
    Value(u64),
    /// Operands: metadata numbers plus one, 0 for null.
    Node(Vec<u64>),
    Other,
}

pub struct Module {
    pub items: Vec<Item>,
    pub types: Vec<Type>,
    pub names: HashMap<String, u32>,
    /// Function type of each global value that's a function.
    pub functions: HashMap<u64, u32>,
    pub globals: u64,
    /// Module-level constants by value number.
    pub constants: HashMap<u64, Const>,
    /// Values numbered at module level (globals and constants).
    pub module_values: u64,
    pub symbols: HashMap<u64, String>,
    pub metadata: Vec<Md>,
    /// `!dx.resources`, by metadata number.
    resources: Option<u64>,
    /// The first of `!dx.entryPoints`.
    entry: Option<u64>,
}

/// A resource range in `!dx.resources`.
pub struct Range<'a> {
    pub id: i64,
    /// The metadata node listing its class's ranges.
    pub list: u64,
    /// Its record's operands: ID, symbol, name, space, base, count, then the class's own.
    pub record: &'a [u64],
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
            3 => Type::Float,
            10 => Type::Half,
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
pub fn parse_constants(items: &[Item], types: &[Type], first: u64, out: &mut HashMap<u64, Const>) -> u64 {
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
            7 if r.ops.len() == 4 => {
                let ints = r.ops.iter().map(|v| match out.get(v) {
                    Some(Const::Int(v)) => Some(*v),
                    _ => None,
                });
                match ints.collect::<Option<Vec<_>>>().as_deref() {
                    Some([a, b, c, d]) => Const::Binding([*a, *b, *c, *d]),
                    _ => Const::Other,
                }
            }
            3 => Const::Undef,
            // Constant getelementptr: the pointee's type, then (type, value) for the pointer,
            // zero and the index.
            12 | 20 if r.ops.len() == 7 => Const::Element(r.ops[2], r.ops[6]),
            _ => Const::Other,
        };
        out.insert(n, c);
        n += 1;
    }
    n
}

impl Module {
    pub fn parse(bitcode: &[u8]) -> Res<Self> {
        if bitcode.get(..4) != Some(b"BC\xc0\xde") {
            return Err("not bitcode");
        }
        let mut reader = Reader { data: bitcode, at: 32, info: HashMap::new(), blobs: None };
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
            metadata: Vec::new(),
            resources: None,
            entry: None,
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
        m.read_metadata();
        Ok(m)
    }

    /// Numbers the metadata: every record but names, kinds and named nodes defines one.
    fn read_metadata(&mut self) {
        let mut nodes = Vec::new();
        let mut name = String::new();
        for md in records(&self.items, block::METADATA) {
            for item in md {
                let Item::Record(r) = item else { continue };
                match r.code {
                    4 => name = text(&r.ops),
                    6 => {}
                    10 => {
                        if name == "dx.resources" {
                            self.resources = r.ops.first().copied();
                        }
                        if name == "dx.entryPoints" {
                            self.entry = r.ops.first().copied();
                        }
                    }
                    2 => nodes.push(Md::Value(r.ops.get(1).copied().unwrap_or(0))),
                    3 | 5 => nodes.push(Md::Node(r.ops.clone())),
                    _ => nodes.push(Md::Other),
                }
            }
        }
        self.metadata = nodes;
    }

    pub fn node(&self, n: Option<u64>) -> &[u64] {
        match n.and_then(|n| self.metadata.get(n as usize)) {
            Some(Md::Node(ops)) => ops,
            _ => &[],
        }
    }

    /// The integer that operand `i` of a node is.
    pub fn md_int(&self, node: &[u64], i: usize) -> Option<i64> {
        match self.metadata.get(node.get(i)?.checked_sub(1)? as usize) {
            Some(Md::Value(v)) => match self.constants.get(v) {
                Some(Const::Int(i)) => Some(*i),
                _ => None,
            },
            _ => None,
        }
    }

    /// The ranges of a class (0 SRVs, 1 UAVs, 2 CBVs, 3 samplers) in `!dx.resources`.
    pub fn ranges(&self, class: usize) -> Res<Vec<Range<'_>>> {
        let operand = |ops: &[u64], i: usize| ops.get(i).copied().and_then(|v| v.checked_sub(1));
        let Some(list) = operand(self.node(self.resources), class) else { return Ok(Vec::new()) };
        let ranges = self.node(Some(list));
        (0..ranges.len())
            .map(|i| {
                let record = self.node(operand(ranges, i));
                Ok(Range { id: self.md_int(record, 0).ok_or("a resource of no ID")?, list, record })
            })
            .collect()
    }

    /// The entry point's outputs: ID, name, type, kind, indices, interpolation, rows, columns,
    /// first row and column, and more.
    pub fn outputs(&self) -> Vec<&[u64]> {
        self.signature(1)
    }

    /// The entry point's inputs, likewise.
    pub fn inputs(&self) -> Vec<&[u64]> {
        self.signature(0)
    }

    fn signature(&self, which: usize) -> Vec<&[u64]> {
        let elements = self.md_operand(self.md_operand(self.node(self.entry), 2), which);
        (0..elements.len()).map(|i| self.md_operand(elements, i)).collect()
    }

    /// The number of the list of the inputs (0) or outputs (1).
    pub fn signature_list(&self, which: usize) -> Option<u64> {
        self.md_operand(self.node(self.entry), 2).get(which)?.checked_sub(1)
    }

    /// The numbers of the nodes of the inputs (0) or outputs (1).
    pub fn signature_nodes(&self, which: usize) -> Vec<u64> {
        let elements = self.md_operand(self.md_operand(self.node(self.entry), 2), which);
        elements.iter().filter_map(|e| e.checked_sub(1)).collect()
    }

    /// The node that operand `i` of a node is; empty if it isn't one.
    pub fn md_operand(&self, node: &[u64], i: usize) -> &[u64] {
        self.node(node.get(i).and_then(|v| v.checked_sub(1)))
    }

    /// What follows the integer `tag` in a list of tags and values, if that's an integer.
    pub fn md_field(&self, list: &[u64], tag: i64) -> Option<i64> {
        (0..list.len() / 2).find(|i| self.md_int(list, 2 * i) == Some(tag)).and_then(|i| self.md_int(list, 2 * i + 1))
    }

    /// The entry point's property `tag`, a node.
    pub fn property(&self, tag: i64) -> Option<&[u64]> {
        let list = self.md_operand(self.node(self.entry), 4);
        (0..list.len() / 2).find(|i| self.md_int(list, 2 * i) == Some(tag)).map(|i| self.md_operand(list, 2 * i + 1))
    }

    /// An operand naming some string.
    pub fn metadata_string(&self) -> Option<u64> {
        self.metadata.iter().position(|md| matches!(md, Md::Other)).map(|i| i as u64 + 1)
    }

    pub fn type_of_int(&self, bits: u32) -> Option<u32> {
        self.type_like(&Type::Int(bits))
    }

    pub fn type_like(&self, ty: &Type) -> Option<u32> {
        self.types.iter().position(|t| t == ty).map(|i| i as u32)
    }

    /// The function declared as `name`.
    pub fn function(&self, name: &str) -> Option<u64> {
        self.symbols.iter().find(|(_, n)| n.as_str() == name).map(|(v, _)| *v)
    }
}

// ---- Functions ----

/// An operand of an instruction record: which of its numbers are values, and how.
pub enum Slot {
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

pub struct Function<'a> {
    pub module: &'a Module,
    /// Constants by value number, module's and function's.
    pub constants: HashMap<u64, Const>,
}

impl Function<'_> {
    /// An instruction's operand slots, and the type of value it defines (`None`: void).
    pub fn slots(&self, r: &Record, next: u64) -> Res<(Vec<Slot>, bool)> {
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

    pub fn call(&self, r: &Record, next: u64) -> Res<Call> {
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

pub struct Call {
    pub callee: u64,
    pub callee_at: usize,
    pub ret: u32,
    pub params: Vec<u32>,
}

impl<'a> Function<'a> {
    /// The body in `items` of a function of `params` parameters, and the number of its first
    /// instruction's value.
    pub fn new(module: &'a Module, items: &[Item], params: u64) -> (Self, u64) {
        let mut f = Self { module, constants: module.constants.clone() };
        // Values: the module's, the parameters, the function's constants, its instructions.
        let mut first = module.module_values + params;
        for c in records(items, block::CONSTANTS) {
            first = parse_constants(c, &module.types, first, &mut f.constants);
        }
        (f, first)
    }

    /// The `dx.op` call that `r` is, if it is one: its name, the operand its arguments start at,
    /// and their values.
    pub fn dx_op(&self, r: &Record, next: u64) -> Res<Option<DxOp<'a>>> {
        if r.code != 34 {
            return Ok(None);
        }
        let call = self.call(r, next)?;
        let Some(name) = self.module.symbols.get(&call.callee).filter(|n| n.starts_with("dx.op.")) else { return Ok(None) };
        let args: Vec<u64> = r.ops[call.callee_at + 1..].iter().map(|rel| next.wrapping_sub(*rel) & 0xffff_ffff).collect();
        let Some(Const::Int(op)) = args.first().and_then(|v| self.constants.get(v)).copied() else { return Ok(None) };
        Ok(Some(DxOp { name, op, first: call.callee_at + 1, args, call }))
    }

    pub fn constant(&self, v: u64) -> Option<Const> {
        self.constants.get(&v).copied()
    }

    pub fn int(&self, v: u64) -> Option<i64> {
        match self.constants.get(&v) {
            Some(Const::Int(i)) => Some(*i),
            _ => None,
        }
    }
}

/// A call of a `dx.op` function.
pub struct DxOp<'a> {
    pub name: &'a str,
    pub op: i64,
    /// The record's operand that's the first argument.
    pub first: usize,
    pub args: Vec<u64>,
    pub call: Call,
}

// ---- Changes ----

/// A value, before anything has its new number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum V {
    /// By its number in the module as read.
    Old(u64),
    /// An added function.
    Function(u32),
    /// An added constant.
    Const(u32),
    /// A parameter of the added function this is in.
    Param(u32),
    /// What an added instruction in the same function defines.
    Local(u32),
    /// What the instruction being edited defines, whatever its uses are redirected to.
    Itself,
}

/// An operand of an added instruction.
#[derive(Debug, Clone, Copy)]
pub enum O {
    Raw(u64),
    Value(V),
    /// As phis name values.
    Signed(V),
}

/// An instruction to add.
#[derive(Debug, Clone)]
pub struct Inst {
    pub code: u32,
    pub ops: Vec<O>,
    /// The [`V::Local`] it defines, if any.
    pub defines: Option<u32>,
}

/// What happens at one instruction.
#[derive(Debug, Default)]
pub struct Edit {
    pub before: Vec<Inst>,
    pub after: Vec<Inst>,
    /// Operands to change.
    pub operands: Vec<(usize, V)>,
    /// Another instruction in its place, defining a value if it does.
    pub replace: Option<Inst>,
    /// What to use wherever its value was used (a local of `after`).
    pub redirect: Option<u32>,
}

/// The edits to a function's body, by the index of the item they're at.
pub type Edits = HashMap<usize, Edit>;

/// A function to add.
struct NewFunction {
    name: String,
    ty: u32,
    /// None: only declared.
    body: Option<(u32, Vec<Inst>)>,
}

/// What a pass adds at module level.
pub struct Additions<'m> {
    m: &'m Module,
    types: Vec<Item>,
    type_count: u32,
    /// The types added, to find again.
    known: Vec<(Type, u32)>,
    functions: Vec<NewFunction>,
    constants: Vec<(u32, u32, Vec<O>)>,
    metadata: Vec<MdItem>,
    /// Operands to add to a metadata list, by its number.
    lists: HashMap<u64, Vec<u64>>,
    /// Operands to change: the node's number, which operand, and to what.
    operands: Vec<(u64, usize, u64)>,
    /// Ranges of textures and buffers (SRVs, then UAVs) for a module that lists none.
    first_ranges: [Vec<u64>; 2],
}

enum MdItem {
    Value(u32, V),
    Node(Vec<u64>),
}

impl<'m> Additions<'m> {
    pub fn new(m: &'m Module) -> Self {
        Self {
            m,
            types: Vec::new(),
            type_count: m.types.len() as u32,
            known: Vec::new(),
            functions: Vec::new(),
            constants: Vec::new(),
            metadata: Vec::new(),
            lists: HashMap::new(),
            operands: Vec::new(),
            first_ranges: Default::default(),
        }
    }

    fn add_type(&mut self, code: u32, ops: Vec<u64>) -> u32 {
        self.types.push(Item::Record(Record { code, ops }));
        self.type_count += 1;
        self.type_count - 1
    }

    /// A type's number, added if the module lacks it.
    pub fn ty(&mut self, ty: Type) -> Res<u32> {
        if let Some(t) = self.m.type_like(&ty).or_else(|| self.known.iter().find(|(k, _)| *k == ty).map(|(_, n)| *n)) {
            return Ok(t);
        }
        let n = match &ty {
            Type::Float => self.add_type(3, vec![]),
            Type::Half => self.add_type(10, vec![]),
            Type::Int(bits) => self.add_type(7, vec![u64::from(*bits)]),
            Type::Pointer(to) => self.add_type(8, vec![u64::from(*to), 0]),
            Type::Function { ret, params } => {
                let ops = [0, *ret].iter().chain(params).map(|v| u64::from(*v)).collect();
                self.add_type(21, ops)
            }
            _ => return Err("a type that can't be added"),
        };
        self.known.push((ty, n));
        Ok(n)
    }

    /// The struct type `name`, added with these members if the module lacks it.
    pub fn named(&mut self, name: &str, members: &[u32]) -> u32 {
        if let Some(t) = self.m.names.get(name) {
            return *t;
        }
        // Found again by its members' and name's record.
        let named = Record { code: 19, ops: name.bytes().map(u64::from).collect() };
        let mut n = self.m.types.len() as u32;
        let mut last = false;
        for item in &self.types {
            let Item::Record(r) = item else { continue };
            if r.code == 19 {
                last = r.ops == named.ops;
                continue;
            }
            if last {
                return n;
            }
            n += 1;
        }
        self.types.push(Item::Record(named));
        self.add_type(20, [0].into_iter().chain(members.iter().map(|m| u64::from(*m))).collect())
    }

    /// The function `name`, declared if the module lacks it, and its type.
    pub fn declare(&mut self, name: &str, ret: u32, params: &[u32]) -> Res<(V, u32)> {
        if let Some(v) = self.m.function(name) {
            return Ok((V::Old(v), *self.m.functions.get(&v).ok_or("a dx.op that isn't a function")?));
        }
        if let Some(i) = self.functions.iter().position(|f| f.name == name) {
            return Ok((V::Function(i as u32), self.functions[i].ty));
        }
        let ty = self.ty(Type::Function { ret, params: params.to_vec() })?;
        self.functions.push(NewFunction { name: name.to_owned(), ty, body: None });
        Ok((V::Function(self.functions.len() as u32 - 1), ty))
    }

    /// Adds a function with a body, or finds the one of that name: made of `blocks` basic blocks.
    pub fn define(&mut self, name: &str, ret: u32, params: &[u32], body: impl FnOnce(&mut Self) -> Res<Body>) -> Res<(V, u32)> {
        if let Some(i) = self.functions.iter().position(|f| f.name == name) {
            return Ok((V::Function(i as u32), self.functions[i].ty));
        }
        let ty = self.ty(Type::Function { ret, params: params.to_vec() })?;
        let body = body(self)?;
        self.functions.push(NewFunction { name: name.to_owned(), ty, body: Some((body.blocks + 1, body.insts)) });
        Ok((V::Function(self.functions.len() as u32 - 1), ty))
    }

    fn constant(&mut self, ty: u32, code: u32, ops: Vec<O>) -> V {
        let same = |a: &[O], b: &[O]| {
            a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| match (a, b) {
                    (O::Raw(a), O::Raw(b)) => a == b,
                    (O::Value(a), O::Value(b)) => a == b,
                    _ => false,
                })
        };
        let i = self.constants.iter().position(|(t, c, o)| *t == ty && *c == code && same(o, &ops)).unwrap_or_else(|| {
            self.constants.push((ty, code, ops));
            self.constants.len() - 1
        });
        V::Const(i as u32)
    }

    pub fn int(&mut self, bits: u32, v: i64) -> Res<V> {
        let ty = self.ty(Type::Int(bits))?;
        Ok(self.constant(ty, 4, vec![O::Raw(sign(v))]))
    }

    pub fn float(&mut self, v: f32) -> Res<V> {
        let ty = self.ty(Type::Float)?;
        Ok(self.constant(ty, 6, vec![O::Raw(u64::from(v.to_bits()))]))
    }

    pub fn undef(&mut self, ty: u32) -> V {
        self.constant(ty, 3, vec![])
    }

    /// A struct constant.
    pub fn aggregate(&mut self, ty: u32, members: &[V]) -> V {
        self.constant(ty, 7, members.iter().map(|v| O::Value(*v)).collect())
    }

    /// A metadata node's operand that is a constant.
    pub fn md_value(&mut self, ty: u32, v: V) -> u64 {
        self.metadata.push(MdItem::Value(ty, v));
        (self.m.metadata.len() + self.metadata.len()) as u64
    }

    /// Adds a node, and returns an operand naming it.
    pub fn md_node(&mut self, operands: Vec<u64>) -> u64 {
        self.metadata.push(MdItem::Node(operands));
        (self.m.metadata.len() + self.metadata.len()) as u64
    }

    /// Makes an operand of a node, by its number, name another.
    pub fn md_operand(&mut self, node: u64, i: usize, operand: u64) {
        self.operands.push((node, i, operand));
    }

    /// Adds a node to the SRVs in `!dx.resources`, whether or not there's a list of them, or of
    /// any resources.
    pub fn md_srv(&mut self, record: Vec<u64>) -> Res<()> {
        self.md_resource(0, record)
    }

    /// Adds a node to the UAVs, likewise.
    pub fn md_uav(&mut self, record: Vec<u64>) -> Res<()> {
        self.md_resource(1, record)
    }

    fn md_resource(&mut self, class: usize, record: Vec<u64>) -> Res<()> {
        let list = self.m.node(self.m.resources).get(class);
        if let Some(list) = list.and_then(|l| l.checked_sub(1)) {
            self.md_range(list, record);
        } else {
            self.metadata.push(MdItem::Node(record));
            self.first_ranges[class].push((self.m.metadata.len() + self.metadata.len()) as u64);
        }
        Ok(())
    }

    /// Adds a node to a list of `!dx.resources`.
    pub fn md_range(&mut self, list: u64, record: Vec<u64>) {
        self.metadata.push(MdItem::Node(record));
        let operand = (self.m.metadata.len() + self.metadata.len()) as u64;
        self.lists.entry(list).or_default().push(operand);
    }
}

/// The body of an added function, or a run of instructions: what's called adds one.
#[derive(Default)]
pub struct Body {
    pub insts: Vec<Inst>,
    /// The basic block being added to.
    pub blocks: u32,
    next: u32,
}

/// LLVM's binary operators.
pub mod bin {
    pub const ADD: u64 = 0;
    pub const SUB: u64 = 1;
    pub const MUL: u64 = 2;
    /// Signed or floating-point division.
    pub const DIV: u64 = 4;
    pub const SHL: u64 = 7;
    pub const ASHR: u64 = 9;
    pub const AND: u64 = 10;
    pub const OR: u64 = 11;
    pub const XOR: u64 = 12;
}

/// LLVM's casts.
pub mod cast {
    pub const FP_TO_SI: u64 = 4;
    pub const SI_TO_FP: u64 = 6;
    pub const BIT: u64 = 11;
}

/// LLVM's comparisons.
pub mod cmp {
    pub const F_GT: u64 = 2;
    pub const F_GE: u64 = 3;
    pub const F_LT: u64 = 4;
    pub const NE: u64 = 33;
    pub const EQ: u64 = 32;
    pub const U_LT: u64 = 36;
}

impl Body {
    /// Instructions whose locals are numbered from `next` on.
    pub fn starting_at(next: u32) -> Self {
        Self { next, ..Self::default() }
    }

    /// The next local's number.
    pub fn next(&self) -> u32 {
        self.next
    }

    fn push(&mut self, code: u32, ops: Vec<O>) -> V {
        self.next += 1;
        self.insts.push(Inst { code, ops, defines: Some(self.next - 1) });
        V::Local(self.next - 1)
    }

    fn end(&mut self, code: u32, ops: Vec<O>) {
        self.insts.push(Inst { code, ops, defines: None });
    }

    /// Starts the next basic block; returns its number.
    pub fn block(&mut self) -> u32 {
        self.blocks += 1;
        self.blocks
    }

    pub fn bin(&mut self, op: u64, a: V, b: V) -> V {
        self.push(2, vec![O::Value(a), O::Value(b), O::Raw(op)])
    }

    pub fn cast(&mut self, op: u64, v: V, to: u32) -> V {
        self.push(3, vec![O::Value(v), O::Raw(u64::from(to)), O::Raw(op)])
    }

    pub fn cmp(&mut self, op: u64, a: V, b: V) -> V {
        self.push(28, vec![O::Value(a), O::Value(b), O::Raw(op)])
    }

    pub fn select(&mut self, when: V, a: V, b: V) -> V {
        self.push(29, vec![O::Value(a), O::Value(b), O::Value(when)])
    }

    pub fn extract(&mut self, v: V, i: u64) -> V {
        self.push(26, vec![O::Value(v), O::Raw(i)])
    }

    pub fn insert(&mut self, into: V, v: V, i: u64) -> V {
        self.push(27, vec![O::Value(into), O::Value(v), O::Raw(i)])
    }

    /// A call of a function that returns something: no attributes, an explicit type.
    pub fn call(&mut self, (function, ty): (V, u32), args: &[V]) -> V {
        let head = [O::Raw(0), O::Raw(1 << 15), O::Raw(u64::from(ty)), O::Value(function)];
        self.push(34, head.into_iter().chain(args.iter().map(|v| O::Value(*v))).collect())
    }

    /// A call of a function that returns nothing.
    pub fn effect(&mut self, (function, ty): (V, u32), args: &[V]) {
        let head = [O::Raw(0), O::Raw(1 << 15), O::Raw(u64::from(ty)), O::Value(function)];
        self.end(34, head.into_iter().chain(args.iter().map(|v| O::Value(*v))).collect());
    }

    /// The call `r` again, with other arguments.
    pub fn call_like(&mut self, op: &DxOp<'_>, r: &Record, args: &[V]) -> V {
        let head = r.ops[..op.call.callee_at].iter().map(|v| O::Raw(*v));
        let callee = O::Value(V::Old(op.call.callee));
        self.push(34, head.chain([callee]).chain(args.iter().map(|v| O::Value(*v))).collect())
    }

    pub fn phi(&mut self, ty: u32, from: &[(V, u32)]) -> V {
        let pairs = from.iter().flat_map(|(v, block)| [O::Signed(*v), O::Raw(u64::from(*block))]);
        self.push(16, [O::Raw(u64::from(ty))].into_iter().chain(pairs).collect())
    }

    pub fn branch(&mut self, to: u32) {
        self.end(11, vec![O::Raw(u64::from(to))]);
    }

    pub fn branch_if(&mut self, when: V, then: u32, other: u32) {
        self.end(11, vec![O::Raw(u64::from(then)), O::Raw(u64::from(other)), O::Value(when)]);
    }

    pub fn ret(&mut self, v: V) {
        self.end(10, vec![O::Value(v)]);
    }
}

// ---- Writing ----

/// Where the module's own values go: globals stay, what's after the globals moves past the
/// added functions, what's after the module's constants past the added constants too.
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

    /// A value that isn't local to a function.
    fn place(&self, v: V) -> Option<u64> {
        match v {
            V::Old(v) => Some(self.map(v)),
            V::Function(i) => Some(self.globals + u64::from(i)),
            V::Const(i) => Some(self.module + self.functions + u64::from(i)),
            _ => None,
        }
    }
}

/// An added instruction's record, for the place `at`.
fn encode(inst: &Inst, at: u64, value: &dyn Fn(V) -> Res<u64>) -> Res<Item> {
    let ops = inst.ops.iter().map(|o| {
        Ok(match o {
            O::Raw(v) => *v,
            O::Value(v) => at.wrapping_sub(value(*v)?) & 0xffff_ffff,
            O::Signed(v) => sign(at as i64 - value(*v)? as i64),
        })
    });
    Ok(Item::Record(Record { code: inst.code, ops: ops.collect::<Res<_>>()? }))
}

/// A function body with its edits. Every body changes, as the values it refers to have moved.
fn write_function(m: &Module, shift: Shift, edits: &Edits, items: &[Item], params: u64) -> Res<Vec<Item>> {
    let (f, first) = Function::new(m, items, params);
    let base = m.module_values;
    let start = first + shift.functions + shift.constants;

    // First: every value's new number. Parameters and constants all move as one.
    let mut moved: HashMap<u64, u64> = HashMap::new();
    let mut locals: HashMap<u32, u64> = HashMap::new();
    let (mut old, mut new) = (first, start);
    let none = Edit::default();
    let edit = |i: usize| edits.get(&i).unwrap_or(&none);
    for (i, item) in items.iter().enumerate() {
        let Item::Record(r) = item else { continue };
        let (_, defines) = f.slots(r, old)?;
        let e = edit(i);
        let mut count = |insts: &[Inst], new: &mut u64| {
            for l in insts.iter().filter_map(|i| i.defines) {
                locals.insert(l, *new);
                *new += 1;
            }
        };
        count(&e.before, &mut new);
        let own = new;
        new += u64::from(defines);
        count(&e.after, &mut new);
        if defines {
            moved.insert(old, match e.redirect {
                Some(l) => *locals.get(&l).ok_or("a redirect to nothing")?,
                None => own,
            });
            old += 1;
        }
    }
    let map = |v: u64| -> u64 {
        if v < base {
            shift.map(v)
        } else {
            moved.get(&v).copied().unwrap_or(v + shift.functions + shift.constants)
        }
    };
    let value = |own: u64| {
        let (locals, map) = (&locals, &map);
        move |v: V| match v {
            V::Old(v) => Ok(map(v)),
            V::Local(l) => locals.get(&l).copied().ok_or("an unknown local"),
            V::Itself => Ok(own),
            V::Param(_) => Err("a parameter outside an added function"),
            v => shift.place(v).ok_or("an unplaced value"),
        }
    };

    // Then: the body again.
    let mut out = Vec::with_capacity(items.len() + 2 * edits.len());
    let (mut old, mut new) = (first, start);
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
        let e = edit(i);
        let (slots, defines) = f.slots(r, old)?;
        let mut added = |insts: &[Inst], own: u64, new: &mut u64, position: &mut u64| -> Res<()> {
            for inst in insts {
                out.push(encode(inst, *new, &value(own))?);
                *new += u64::from(inst.defines.is_some());
                *position += 1;
            }
            Ok(())
        };
        added(&e.before, u64::MAX, &mut new, &mut position)?;
        let own = new;
        let record = match &e.replace {
            Some(inst) => encode(inst, new, &value(own))?,
            None => {
                let mut fixed = r.clone();
                for (slot, op) in slots.iter().zip(&mut fixed.ops) {
                    match slot {
                        Slot::Raw => {}
                        Slot::Absolute => *op = map(*op),
                        Slot::Value | Slot::ValueType => *op = new.wrapping_sub(map(old.wrapping_sub(*op) & 0xffff_ffff)) & 0xffff_ffff,
                        Slot::Signed => *op = sign(new as i64 - map((old as i64 - unsign(*op)) as u64) as i64),
                    }
                }
                for (operand, v) in &e.operands {
                    fixed.ops[*operand] = new.wrapping_sub(value(own)(*v)?) & 0xffff_ffff;
                }
                Item::Record(fixed)
            }
        };
        out.push(record);
        if !matches!(r.code, 1 | 33 | 35) {
            instructions.push(position);
            position += 1;
        }
        new += u64::from(defines);
        let mut added = |insts: &[Inst], own: u64, new: &mut u64, position: &mut u64| -> Res<()> {
            for inst in insts {
                out.push(encode(inst, *new, &value(own))?);
                *new += u64::from(inst.defines.is_some());
                *position += 1;
            }
            Ok(())
        };
        added(&e.after, own, &mut new, &mut position)?;
        old += u64::from(defines);
    }
    Ok(out)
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

impl Module {
    /// The bodies, as (item, number of parameters), in order.
    pub fn bodies(&self) -> Res<Vec<(&[Item], u64)>> {
        // They come in the order of the functions that have one.
        let mut params = self.items.iter().filter_map(|i| match i {
            Item::Record(r) if r.code == 8 && r.ops.get(2) == Some(&0) => {
                let mut ty = r.ops[0] as u32;
                if let Some(Type::Pointer(p)) = self.types.get(ty as usize) {
                    ty = *p;
                }
                match self.types.get(ty as usize) {
                    Some(Type::Function { params, .. }) => Some(params.len() as u64),
                    _ => Some(0),
                }
            }
            _ => None,
        });
        records(&self.items, block::FUNCTION).map(|items| Ok((items.as_slice(), params.next().ok_or("a body of no function")?))).collect()
    }

    /// The module's bitcode with `added` and, for each body, its `edits`.
    pub fn write(&self, added: Additions<'_>, edits: &[Edits]) -> Res<Vec<u8>> {
        let shift = Shift {
            globals: self.globals,
            module: self.module_values,
            functions: added.functions.len() as u64,
            constants: added.constants.len() as u64,
        };
        let place = |v: V| shift.place(v).ok_or("a constant made of what isn't one");
        let map = |v: u64| shift.map(v);
        let mut constants = Vec::new();
        let mut last_type = None;
        for (ty, code, ops) in &added.constants {
            if last_type.replace(*ty) != Some(*ty) {
                constants.push(Item::Record(Record { code: 1, ops: vec![u64::from(*ty)] }));
            }
            let ops = ops.iter().map(|o| match o {
                O::Raw(v) => Ok(*v),
                O::Value(v) | O::Signed(v) => place(*v),
            });
            constants.push(Item::Record(Record { code: *code, ops: ops.collect::<Res<_>>()? }));
        }
        let mut metadata = Vec::new();
        for md in &added.metadata {
            metadata.push(Item::Record(match md {
                MdItem::Value(ty, v) => Record { code: 2, ops: vec![u64::from(*ty), place(*v)?] },
                MdItem::Node(ops) => Record { code: 3, ops: ops.clone() },
            }));
        }
        let first_lists = added.first_ranges.each_ref().map(|ranges| {
            (!ranges.is_empty()).then(|| {
                metadata.push(Item::Record(Record { code: 3, ops: ranges.clone() }));
                (self.metadata.len() + metadata.len()) as u64
            })
        });
        // And a list of resources, if there's none.
        let all = (self.resources.is_none() && first_lists != [None; 2]).then(|| {
            let [srvs, uavs] = first_lists.map(|l| l.unwrap_or(0));
            metadata.push(Item::Record(Record { code: 3, ops: vec![srvs, uavs, 0, 0] }));
            let all = (self.metadata.len() + metadata.len()) as u64;
            metadata.push(Item::Record(Record { code: 4, ops: "dx.resources".bytes().map(u64::from).collect() }));
            metadata.push(Item::Record(Record { code: 10, ops: vec![all - 1] }));
            all
        });
        // Declared as another function without a body is (linkage and so on), no attributes.
        let mut functions = Vec::new();
        for f in &added.functions {
            let like = self.items.iter().find_map(|i| match i {
                Item::Record(r) if r.code == 8 && r.ops.get(2) == Some(&1) => Some(r),
                _ => None,
            });
            let mut r = like.ok_or("no declarations")?.clone();
            r.ops[0] = u64::from(f.ty);
            if let Some(a) = r.ops.get_mut(4) {
                *a = 0;
            }
            if f.body.is_some() {
                r.ops[2] = 0;
                r.ops[3] = 3; // internal
            }
            functions.push(Item::Record(r));
        }
        // The last block with nodes (one of kinds alone comes after it): the new ones must be in
        // the same block as what refers to them.
        let last_metadata = self.items.iter().rposition(|i| {
            matches!(i, Item::Block { id: block::METADATA, items }
                if items.iter().any(|i| matches!(i, Item::Record(r) if !matches!(r.code, 4 | 6 | 10))))
        });
        let last_global =
            self.items.iter().rposition(|i| matches!(i, Item::Record(r) if matches!(r.code, 7 | 8 | 9 | 14))).ok_or("no globals")?;
        let last_constants =
            self.items.iter().rposition(|i| matches!(i, Item::Block { id: block::CONSTANTS, .. })).ok_or("no constants")?;
        let last_body = self.items.iter().rposition(|i| matches!(i, Item::Block { id: block::FUNCTION, .. })).ok_or("no functions")?;
        let mut md_number = 0u64;
        let mut bodies = self.bodies()?.into_iter().zip(edits);
        let mut out = Vec::with_capacity(self.items.len() + 1);
        for (i, item) in self.items.iter().enumerate() {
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
                    items.extend(added.types.iter().cloned());
                    for item in &mut items {
                        if let Item::Record(Record { code: 1, ops }) = item
                            && let Some(n) = ops.first_mut()
                        {
                            *n = u64::from(added.type_count);
                        }
                    }
                    Item::Block { id: block::TYPES, items }
                }
                Item::Block { id: block::CONSTANTS, items } => {
                    let mut items = remap_items(block::CONSTANTS, items, &map)?;
                    if i == last_constants {
                        items.append(&mut constants);
                    }
                    Item::Block { id: block::CONSTANTS, items }
                }
                Item::Block { id: block::SYMTAB, items } => {
                    let mut items = remap_items(block::SYMTAB, items, &map)?;
                    for (n, f) in added.functions.iter().enumerate() {
                        let ops = [self.globals + n as u64].into_iter().chain(f.name.bytes().map(u64::from)).collect();
                        items.push(Item::Record(Record { code: 1, ops }));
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
                        for (_, i, operand) in added.operands.iter().filter(|o| o.0 == md_number) {
                            *r.ops.get_mut(*i).ok_or("a node without that operand")? = *operand;
                        }
                        if let Some(more) = added.lists.get(&md_number) {
                            r.ops.extend(more);
                        }
                        if self.resources == Some(md_number) {
                            for (to, list) in r.ops.iter_mut().zip(first_lists) {
                                *to = list.unwrap_or(*to);
                            }
                        }
                        if let Some(all) = all.filter(|_| self.entry == Some(md_number))
                            && let Some(resources) = r.ops.get_mut(3)
                        {
                            *resources = all;
                        }
                        md_number += 1;
                    }
                    if Some(i) == last_metadata {
                        items.append(&mut metadata);
                    }
                    Item::Block { id: block::METADATA, items }
                }
                Item::Block { id: block::FUNCTION, .. } => {
                    let ((items, params), edits) = bodies.next().ok_or("a body without edits")?;
                    Item::Block { id: block::FUNCTION, items: write_function(self, shift, edits, items, params)? }
                }
                other => other.clone(),
            });
            if i == last_global {
                out.append(&mut functions);
            }
            if i == last_body {
                for f in &added.functions {
                    let Some((blocks, insts)) = &f.body else { continue };
                    out.push(self.write_body(&added, shift, f.ty, *blocks, insts)?);
                }
            }
        }
        let mut w = Writer::default();
        w.out.extend(b"BC\xc0\xde");
        w.block(block::MODULE, &out, 2);
        Ok(w.out)
    }

    /// The body of an added function.
    fn write_body(&self, added: &Additions<'_>, shift: Shift, ty: u32, blocks: u32, insts: &[Inst]) -> Res<Item> {
        let first = self.module_values + shift.functions + shift.constants;
        let params = match self.types.get(ty as usize).or_else(|| added.known.iter().find(|(_, n)| *n == ty).map(|(t, _)| t)) {
            Some(Type::Function { params, .. }) => params.len() as u64,
            _ => return Err("an added function of no type"),
        };
        let mut locals = HashMap::new();
        let mut next = first + params;
        for l in insts.iter().filter_map(|i| i.defines) {
            locals.insert(l, next);
            next += 1;
        }
        let value = |v: V| match v {
            V::Param(i) => Ok(first + u64::from(i)),
            V::Local(l) => locals.get(&l).copied().ok_or("an unknown local"),
            v => shift.place(v).ok_or("an unplaced value"),
        };
        let mut items = vec![Item::Record(Record { code: 1, ops: vec![u64::from(blocks)] })];
        let mut at = first + params;
        for inst in insts {
            items.push(encode(inst, at, &value)?);
            at += u64::from(inst.defines.is_some());
        }
        Ok(Item::Block { id: block::FUNCTION, items })
    }
}
