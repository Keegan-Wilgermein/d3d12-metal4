//! `CheckAccessFullyMapped`: the converter gives every access's status as 0, so nothing of a
//! tiled resource would ever count as mapped, and a shader that looks for the first mip level
//! that is would look forever. Here everything counts as mapped instead; what isn't reads zero.

use crate::dxil_edit::{Additions, Edit, Edits, Function, Item, Module, Res};

const CHECK_ACCESS_FULLY_MAPPED: i64 = 71;

pub fn rewrite(bitcode: &[u8]) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    if m.function("dx.op.checkAccessFullyMapped.i32").is_none() {
        return Ok(None);
    }
    crate::unsupported!("CheckAccessFullyMapped: always mapped (unmapped tiles read zero)");
    let mut add = Additions::new(&m);
    let mapped = add.int(32, 1)?;
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            if let Some(call) = f.dx_op(r, next)?
                && call.op == CHECK_ACCESS_FULLY_MAPPED
            {
                here.insert(i, Edit { operands: vec![(call.first + 1, mapped)], ..Edit::default() });
            }
            next += u64::from(defines);
        }
        edits.push(here);
    }
    m.write(add, &edits).map(Some)
}
