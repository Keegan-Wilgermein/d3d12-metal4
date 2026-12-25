//! A geometry shader's `SV_PrimitiveID`: the converter declares it as an output of the mesh and
//! never sets it. Here it's an ordinary output of the shader, and an ordinary input of the pixel
//! shader, which gets the first vertex's as Direct3D has it.

use crate::dxil_edit::{Additions, Module, Res};
use crate::dxil_patch::patch_with;

/// `DXIL::SemanticKind`.
const ARBITRARY: i64 = 0;
const PRIMITIVE_ID: i64 = 10;

/// The shader with the primitive IDs among its inputs (0) or outputs (1) made ordinary.
fn rewrite(bitcode: &[u8], which: usize) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    let ids: Vec<u64> = m
        .signature_nodes(which)
        .into_iter()
        .filter(|n| m.md_int(m.node(Some(*n)), 3) == Some(PRIMITIVE_ID))
        .collect();
    if ids.is_empty() {
        return Ok(None);
    }
    let i8_type = m.type_of_int(8).ok_or("no i8")?;
    let mut add = Additions::new(&m);
    let kind = add.int(8, ARBITRARY)?;
    let kind = add.md_value(i8_type, kind);
    for id in ids {
        add.md_operand(id, 3, kind);
    }
    let edits: Vec<_> = m.bodies()?.iter().map(|_| crate::dxil_edit::Edits::new()).collect();
    m.write(add, &edits).map(Some)
}

/// A geometry shader and the pixel shader after it with an ordinary primitive ID between them,
/// or `None` if the geometry shader outputs none.
pub fn ordinary(gs: &[u8], ps: Option<&[u8]>) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    let what = "SV_PrimitiveID of a geometry shader";
    let gs = patch_with(gs, what, |b| rewrite(b, 1))?;
    Some((gs, ps.and_then(|ps| patch_with(ps, what, |b| rewrite(b, 0)))))
}
