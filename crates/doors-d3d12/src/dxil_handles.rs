//! Resource handles in DXIL libraries.
//!
//! An ordinary shader names a bound resource by its place in the module's resource list
//! (`dx.op.createHandle`). A library loads it from a global variable instead
//! (`dx.op.createHandleForLib`), for a linker to settle. The converter takes both, but the
//! passes that change how a shader uses its resources ([`crate::dxil_patch`],
//! [`crate::dxil_filter`]) follow the first. So this rewrites a library that needs them to name
//! its resources as shaders do.

use std::collections::HashMap;

use crate::dxil_edit::{Additions, Body, Const, Edit, Edits, Function, Item, Md, Module, Res, Type, V, bin};
use crate::dxil_patch::{CREATE_HANDLE, TYPED_BUFFER};

/// Part of the shader cache's key: changes whenever what this makes does.
pub const VERSION: u32 = 1;

const CREATE_HANDLE_FOR_LIB: i64 = 160;

/// Where a value points, or was loaded from: a resource, and which of an array.
#[derive(Clone, Copy)]
struct Place {
    class: i64,
    id: i64,
    /// Its first register.
    base: i64,
    /// Into the array, if it is one.
    index: Option<u64>,
}

/// The module with a library's handles rewritten, or `None` if it isn't one, or has no typed
/// buffers and no other pass wants it (`always`).
pub fn rewrite(bitcode: &[u8], always: bool) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    if !m.symbols.values().any(|n| n.starts_with("dx.op.createHandleForLib")) {
        return Ok(None);
    }
    let mut globals = HashMap::new();
    let mut typed = false;
    for class in 0..4 {
        for r in m.ranges(class)? {
            let symbol = r.record.get(1).and_then(|v| v.checked_sub(1)).and_then(|v| m.metadata.get(v as usize));
            let Some(Md::Value(global)) = symbol else { return Err("a resource of no variable") };
            let base = m.md_int(r.record, 4).ok_or("a resource of no register")?;
            typed |= class < 2 && m.md_int(r.record, 6) == Some(TYPED_BUFFER);
            globals.insert(*global, Place { class: class as i64, id: r.id, base, index: None });
        }
    }
    if !typed && !always {
        return Ok(None);
    }
    let mut add = Additions::new(&m);
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let i8_type = add.ty(Type::Int(8))?;
    let i1_type = add.ty(Type::Int(1))?;
    let handle = *m.names.get("dx.types.Handle").ok_or("no handle type")?;
    let create = add.declare("dx.op.createHandle", handle, &[i32_type, i8_type, i32_type, i32_type, i1_type])?;
    let op = add.int(32, CREATE_HANDLE)?;
    let zero = add.int(32, 0)?;
    let uniform = [add.int(1, 0)?, add.int(1, 1)?];

    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        // Pointers to resources and what's loaded from them, by value number.
        let mut pointers: HashMap<u64, Place> = HashMap::new();
        let mut loads: HashMap<u64, Place> = HashMap::new();
        let mut here = Edits::new();
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            let back = |i: usize| r.ops.get(i).map(|rel| next.wrapping_sub(*rel) & 0xffff_ffff);
            let place = |v: u64| {
                pointers.get(&v).or_else(|| globals.get(&v)).copied().or_else(|| match f.constant(v) {
                    Some(Const::Element(global, index)) => globals.get(&global).map(|p| Place { index: Some(index), ..*p }),
                    _ => None,
                })
            };
            let mut body = Body::starting_at(local);
            // What used only the variable is replaced by something that doesn't.
            let nothing = |body: &mut Body| {
                body.bin(bin::ADD, zero, zero);
                Edit { replace: body.insts.pop(), ..Edit::default() }
            };
            match r.code {
                // getelementptr: flags, type, pointer, 0, index
                43 if r.ops.len() == 5 => {
                    if let Some(p) = back(2).and_then(place) {
                        pointers.insert(next, Place { index: back(4), ..p });
                        here.insert(i, nothing(&mut body));
                    }
                }
                // load
                20 => {
                    if let Some(p) = back(0).and_then(place) {
                        loads.insert(next, p);
                        here.insert(i, nothing(&mut body));
                    }
                }
                _ => {
                    if let Some(call) = f.dx_op(r, next)?
                        && call.op == CREATE_HANDLE_FOR_LIB
                    {
                        let p = call.args.get(1).and_then(|v| loads.get(v)).ok_or("a handle of a resource chosen at run time")?;
                        let (class, id, base) = (add.int(8, p.class)?, add.int(32, p.id)?, add.int(32, p.base)?);
                        let (index, varies) = match p.index {
                            None => (base, 0),
                            Some(v) => match f.int(v) {
                                Some(n) => (add.int(32, p.base + n)?, 0),
                                None if p.base == 0 => (V::Old(v), 1),
                                None => (body.bin(bin::ADD, V::Old(v), base), 1),
                            },
                        };
                        body.call(create, &[op, class, id, index, uniform[varies]]);
                        let replace = body.insts.pop();
                        here.insert(i, Edit { before: std::mem::take(&mut body.insts), replace, ..Edit::default() });
                    }
                }
            }
            local = body.next();
            next += u64::from(defines);
        }
        edits.push(here);
    }
    m.write(add, &edits).map(Some)
}
