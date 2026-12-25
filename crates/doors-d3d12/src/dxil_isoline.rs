//! Isolines: the converter takes the first `SV_TessFactor` for the segments of each line and the
//! second for the lines, and Direct3D has them the other way round (`LINEDEN`, then `LINEDET`).
//! This swaps them in hull shaders, and in domain shaders that read them back.

use crate::dxil_edit::{Additions, Body, Edit, Edits, Function, Item, Module, Res, V, bin};

const LOAD_PATCH_CONSTANT: i64 = 104;
const STORE_PATCH_CONSTANT: i64 = 106;
/// `DXIL::SemanticKind::TessFactor`.
const TESS_FACTOR: i64 = 25;
/// `DXIL::TessellatorDomain::IsoLine`.
const ISOLINE: i64 = 1;

pub fn rewrite(bitcode: &[u8]) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    // `kDxilDSStateTag` and `kDxilHSStateTag`, and where they say the domain.
    let domain = [(2, 0), (3, 3)].into_iter().find_map(|(tag, i)| m.md_int(m.property(tag)?, i));
    if domain != Some(ISOLINE) {
        return Ok(None);
    }
    // Patch constants are the third signature.
    let factors: Vec<i64> = m
        .signature_nodes(2)
        .into_iter()
        .map(|n| m.node(Some(n)))
        .filter(|e| m.md_int(e, 3) == Some(TESS_FACTOR))
        .filter_map(|e| m.md_int(e, 0))
        .collect();
    let mut add = Additions::new(&m);
    let rows = [add.int(32, 1)?, add.int(32, 0)?];
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            let mut body = Body::starting_at(local);
            if let Some(call) = f.dx_op(r, next)?
                && matches!(call.op, LOAD_PATCH_CONSTANT | STORE_PATCH_CONSTANT)
                && f.int(call.args[1]).is_some_and(|id| factors.contains(&id))
            {
                let row = match f.int(call.args[2]) {
                    Some(row) => rows[usize::from(row != 0)],
                    None => body.bin(bin::SUB, rows[0], V::Old(call.args[2])),
                };
                let before = std::mem::take(&mut body.insts);
                here.insert(i, Edit { before, operands: vec![(call.first + 2, row)], ..Edit::default() });
            }
            local = body.next();
            next += u64::from(defines);
        }
        edits.push(here);
    }
    if edits.iter().all(|e| e.is_empty()) {
        return Ok(None);
    }
    m.write(add, &edits).map(Some)
}
