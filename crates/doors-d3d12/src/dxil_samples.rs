//! `GetSamplePosition` of a texture or the render target, which the converter doesn't have:
//! Direct3D's standard patterns, which are Metal's too, from tables.

use crate::dxil_edit::{Additions, Body, Edit, Edits, Function, Item, Module, Res, Type, V, bin, cast, cmp};
use crate::dxil_patch::get_dimensions;

const TEXTURE_POSITION: i64 = 75;
const TARGET_POSITION: i64 = 76;
const TARGET_COUNT: i64 = 77;

/// The positions for 1, 2, 4 and 8 samples, in sixteenths of a pixel from its middle.
pub(crate) const PATTERNS: [&[(i32, i32)]; 4] = [
    &[(0, 0)],
    &[(4, 4), (-4, -4)],
    &[(-2, -6), (6, -2), (-6, 2), (2, 6)],
    &[(1, -3), (-1, 3), (5, 1), (-3, -5), (-5, 5), (-7, -1), (3, 7), (7, -7)],
];

/// A pattern's x or y, four bits a sample, each 8 more than it is.
pub(crate) fn packed(pattern: &[(i32, i32)], y: bool) -> u32 {
    (0..8).map(|i| pattern.get(i).map_or(8, |p| (if y { p.1 } else { p.0 } + 8) as u32) << (4 * i)).fold(0, |a, b| a | b)
}

/// Texture positions: patterns by the texture's own count.
pub(crate) fn rewrite(bitcode: &[u8]) -> Res<Option<Vec<u8>>> {
    edit(bitcode, None)
}

/// A pixel shader that asks for the render target's samples, told that there are `samples`;
/// `None` if it doesn't ask.
pub fn of_target(ps: &[u8], samples: u32) -> Option<Vec<u8>> {
    crate::dxil_patch::patch_with(ps, "the render target's samples", |b| edit(b, Some(samples)))
}

/// Replaces the target's operations if its samples are given, or else the textures'.
fn edit(bitcode: &[u8], target: Option<u32>) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    let ops: &[i64] = if target.is_some() { &[TARGET_POSITION, TARGET_COUNT] } else { &[TEXTURE_POSITION] };
    let names: &[&str] = match target {
        Some(_) => &["dx.op.renderTargetGetSamplePosition", "dx.op.renderTargetGetSampleCount"],
        None => &["dx.op.texture2DMSGetSamplePosition"],
    };
    if names.iter().all(|n| m.function(n).is_none()) {
        return Ok(None);
    }
    let mut add = Additions::new(&m);
    let float = add.ty(Type::Float)?;
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            let mut body = Body::starting_at(local);
            if let Some(call) = f.dx_op(r, next)?.filter(|c| ops.contains(&c.op)) {
                if call.op == TARGET_COUNT {
                    let (n, zero) = (add.int(32, i64::from(target.unwrap_or(1)))?, add.int(32, 0)?);
                    body.bin(bin::ADD, n, zero);
                } else {
                    let of_texture = if target.is_none() {
                        let of = get_dimensions(&mut add, &m)?;
                        let (op, level) = (add.int(32, crate::dxil_patch::GET_DIMENSIONS)?, add.undef(i32_type));
                        let size = body.call(of, &[op, V::Old(call.args[1]), level]);
                        Some(body.extract(size, 3))
                    } else {
                        None
                    };
                    let index = V::Old(call.args[if target.is_some() { 1 } else { 2 }]);
                    let (two, eight, fifteen) = (add.int(32, 2)?, add.int(32, 8)?, add.int(32, 15)?);
                    let shift = body.bin(bin::SHL, index, two);
                    let sixteenth = add.float(1.0 / 16.0)?;
                    let mut out = add.undef(call.call.ret);
                    for y in [false, true] {
                        let mut packed = |pattern| add.int(32, i64::from(packed(pattern, y) as i32));
                        let known = target.map_or(0, |n| if n.is_power_of_two() && n <= 8 { n.trailing_zeros() as usize } else { 0 });
                        let mut table = packed(PATTERNS[known])?;
                        if let Some(count) = of_texture {
                            for (n, pattern) in [(2, PATTERNS[1]), (4, PATTERNS[2]), (8, PATTERNS[3])] {
                                let theirs = add.int(32, i64::from(self::packed(pattern, y) as i32))?;
                                let n = add.int(32, n)?;
                                let same = body.cmp(cmp::EQ, count, n);
                                table = body.select(same, theirs, table);
                            }
                        }
                        let at = body.bin(bin::ASHR, table, shift);
                        let at = body.bin(bin::AND, at, fifteen);
                        let at = body.bin(bin::SUB, at, eight);
                        let at = body.cast(cast::SI_TO_FP, at, float);
                        let at = body.bin(bin::MUL, at, sixteenth);
                        out = body.insert(out, at, u64::from(y));
                    }
                }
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
