//! `GetAttributeAtVertex`, which the converter doesn't have. The pixel shader gets three more
//! inputs for each it reads so, one for each corner of the triangle and the same all over it.
//! [`crate::conservative`]'s mesh function gives them.

use std::collections::HashMap;

use crate::dxil_edit::{Additions, Edit, Edits, Function, Inst, Item, Module, O, Res, V};
use crate::dxil_patch::patch_with;

const LOAD_INPUT: i64 = 4;
const ATTRIBUTE_AT_VERTEX: i64 = 137;

/// An input that is a vertex's attribute.
#[derive(Debug, Clone)]
pub struct Corner {
    pub semantic: String,
    /// The attribute's semantic index, and the input's.
    pub index: u32,
    pub given: u32,
    pub scalar: &'static str,
    pub components: u32,
    pub vertex: u32,
}

/// The semantic index of what's vertex `vertex`'s `index`.
fn given(index: u32, vertex: u32) -> u32 {
    index + 100 * (vertex + 1)
}

fn rewrite(bitcode: &[u8], used: &mut Vec<i64>) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    // The inputs it reads at vertices.
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        for item in items {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            if let Some(call) = f.dx_op(r, next)?.filter(|c| c.op == ATTRIBUTE_AT_VERTEX) {
                let id = f.int(call.args[1]).ok_or("an attribute of no input")?;
                if !used.contains(&id) {
                    used.push(id);
                }
            }
            next += u64::from(defines);
        }
    }
    if used.is_empty() {
        return Ok(None);
    }
    let mut add = Additions::new(&m);
    let (i8_type, i32_type) = (m.type_of_int(8).ok_or("no i8")?, m.type_of_int(32).ok_or("no i32")?);
    let elements = m.inputs();
    let field = |e: &[u64], i| m.md_int(e, i).ok_or("an input that's not described");
    let mut id = elements.iter().filter_map(|e| m.md_int(e, 0)).max().unwrap_or(0) + 1;
    let mut row = elements.iter().filter_map(|e| Some(m.md_int(e, 8)? + m.md_int(e, 6)?)).max().unwrap_or(0).max(0);
    let list = m.signature_list(0).ok_or("a shader without inputs")?;
    let constant = add.int(8, 1)?;
    let constant = add.md_value(i8_type, constant);
    let mut given_as = HashMap::new();
    for of in used.iter() {
        let element = *elements.iter().find(|e| m.md_int(e, 0) == Some(*of)).ok_or("an attribute of an unknown input")?;
        let rows = field(element, 6)?;
        let indices = m.md_operand(element, 4);
        for vertex in 0..3 {
            let mut new = element.to_vec();
            let mut number = |v: i64| -> Res<u64> {
                let v = add.int(32, v)?;
                Ok(add.md_value(i32_type, v))
            };
            let named = (0..indices.len())
                .map(|i| number(i64::from(given(field(indices, i)? as u32, vertex))))
                .collect::<Res<Vec<_>>>()?;
            new[0] = number(id)?;
            new[8] = number(row)?;
            new[4] = add.md_node(named);
            new[5] = constant;
            if let Some(extra) = new.get_mut(10) {
                *extra = 0;
            }
            add.md_range(list, new);
            given_as.insert((*of, i64::from(vertex)), add.int(32, id)?);
            id += 1;
            row += rows;
        }
    }
    let op = add.int(32, LOAD_INPUT)?;
    let undef = add.undef(i32_type);
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            if let Some(call) = f.dx_op(r, next)?.filter(|c| c.op == ATTRIBUTE_AT_VERTEX) {
                let (of, vertex) = (f.int(call.args[1]), f.int(call.args[4]));
                let id = of.zip(vertex).and_then(|k| given_as.get(&k)).ok_or("an attribute of an unknown vertex")?;
                let name = call.name.replace("attributeAtVertex", "loadInput");
                let (function, ty) = add.declare(&name, call.call.ret, &[i32_type, i32_type, i32_type, i8_type, i32_type])?;
                let head = [O::Raw(0), O::Raw(1 << 15), O::Raw(u64::from(ty)), O::Value(function)];
                let args = [op, *id, V::Old(call.args[2]), V::Old(call.args[3]), undef];
                let ops = head.into_iter().chain(args.into_iter().map(O::Value)).collect();
                here.insert(i, Edit { replace: Some(Inst { code: 34, ops, defines: None }), ..Edit::default() });
            }
            next += u64::from(defines);
        }
        edits.push(here);
    }
    m.write(add, &edits).map(Some)
}

/// A pixel shader that takes the attributes it reads at vertices as inputs, and those inputs;
/// `None` if it reads none.
pub fn corners(ps: &[u8]) -> Option<(Vec<u8>, Vec<Corner>)> {
    let used = std::cell::RefCell::new(Vec::new());
    let what = "GetAttributeAtVertex";
    let new = patch_with(ps, what, |b| rewrite(b, &mut used.borrow_mut()))?;
    let find = || -> Result<Vec<Corner>, String> {
        let mut all = Vec::new();
        for input in crate::conservative::inputs_of(ps, &used.borrow())? {
            for vertex in 0..3 {
                all.push(Corner {
                    semantic: input.semantic.clone(),
                    index: input.index,
                    given: given(input.index, vertex),
                    scalar: input.scalar,
                    components: input.components,
                    vertex,
                });
            }
        }
        Ok(all)
    };
    match find() {
        Ok(all) => Some((new, all)),
        Err(e) => {
            crate::unsupported!("{what}: {e}");
            None
        }
    }
}
