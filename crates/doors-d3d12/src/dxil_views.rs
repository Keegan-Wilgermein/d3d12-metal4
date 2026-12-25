//! `SV_ViewID`, which the converter doesn't have: each view of a pipeline with view instancing
//! gets its own shaders, with its number written in.

use crate::dxil_edit::{Additions, Body, Edit, Edits, Function, Item, Module, Res, bin};

const VIEW_ID: i64 = 138;

/// Whether a shader's container says it reads `SV_ViewID`.
pub fn reads_view(dxil: &[u8]) -> bool {
    /// `D3D_SHADER_REQUIRES_VIEW_ID`.
    const VIEW: u64 = 0x1_0000;
    !crate::dxbc::is_dxbc(dxil) && crate::shader::features(dxil) & VIEW != 0
}

/// A shader told that it draws `view`; `None` if it doesn't ask.
pub fn of_view(dxil: &[u8], view: u32) -> Option<Vec<u8>> {
    reads_view(dxil).then(|| crate::dxil_patch::patch_with(dxil, "SV_ViewID", |b| edit(b, view))).flatten()
}

fn edit(bitcode: &[u8], view: u32) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    if m.function("dx.op.viewID.i32").is_none() {
        return Ok(None);
    }
    let mut add = Additions::new(&m);
    let (number, zero) = (add.int(32, i64::from(view))?, add.int(32, 0)?);
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            let mut body = Body::starting_at(local);
            if f.dx_op(r, next)?.is_some_and(|c| c.op == VIEW_ID) {
                body.bin(bin::ADD, number, zero);
                let replace = body.insts.pop();
                here.insert(i, Edit { before: std::mem::take(&mut body.insts), replace, ..Edit::default() });
            }
            local = body.next();
            next += u64::from(defines);
        }
        edits.push(here);
    }
    m.write(add, &edits).map(Some)
}
