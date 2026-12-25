//! Changes to DXIL before the converter sees it: typed buffers that don't start on a 16-byte
//! boundary, and min/max sampler filters ([`crate::dxil_filter`]).
//!
//! A Metal texture-buffer view starts on a 16-byte boundary, a D3D12 typed buffer view on any
//! element. The converter has a descriptor field for the elements in between, and ignores it
//! (its output has no trace of it). So before conversion, this rewrites the shader: every load,
//! store and atomic on a typed buffer adds the view's skip. The shader gets it by asking for the
//! size of a raw buffer bound to the same register, which the converter reads from the
//! descriptor's length ([`crate::resource::Descriptor::typed_buffer`] puts the skip there; a
//! typed buffer's own size comes from its texture).

use std::collections::HashMap;

use crate::dxil_edit::{Additions, Body, Const, Edit, Edits, Function, Item, Module, Res, V, bin};
use crate::dxil_filter::Filters;

/// Part of the shader cache's key: changes whenever what this makes does.
pub const VERSION: u32 = 5;

/// `DXIL::ResourceKind`.
pub(crate) const TYPED_BUFFER: i64 = 10;
pub(crate) const RAW_BUFFER: i64 = 11;
/// The UAV bit of `%dx.types.ResourceProperties`.
const UAV_PROPERTY: i64 = 1 << 12;

/// `DX.op` codes: the index operand of typed buffer accesses.
const OPS: [i64; 4] = [68, 69, 78, 79]; // bufferLoad, bufferStore, atomicBinOp, atomicCompareExchange
pub(crate) const CREATE_HANDLE: i64 = 57;
pub(crate) const ANNOTATE_HANDLE: i64 = 216;
pub(crate) const GET_DIMENSIONS: i64 = 72;

/// `dx.op.getDimensions`.
pub(crate) fn get_dimensions(add: &mut Additions<'_>, m: &Module) -> Res<(V, u32)> {
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let handle = *m.names.get("dx.types.Handle").ok_or("no handle type")?;
    if m.function("dx.op.getDimensions").is_some() {
        return add.declare("dx.op.getDimensions", 0, &[]);
    }
    let result = add.named("dx.types.Dimensions", &[i32_type; 4]);
    add.declare("dx.op.getDimensions", result, &[i32_type, handle, i32_type])
}

/// The module with every typed buffer access patched, or `None` if it has none.
fn rewrite(bitcode: &[u8]) -> Res<Option<Vec<u8>>> {
    let m = Module::parse(bitcode)?;
    let annotated = m.function("dx.op.annotateHandle").is_some();
    // A raw range for each typed one ((class, id)).
    let mut typed = Vec::new();
    for class in 0..2 {
        let ranges = m.ranges(class)?;
        let mut raw = ranges.iter().map(|r| r.id + 1).max().unwrap_or(0);
        for r in ranges {
            if m.md_int(r.record, 6) == Some(TYPED_BUFFER) {
                typed.push((class as i64, r, raw));
                raw += 1;
            }
        }
    }
    if typed.is_empty() && !annotated {
        return Ok(None);
    }
    let i32_type = m.type_of_int(32).ok_or("no i32")?;
    let mut add = Additions::new(&m);
    let dimensions = get_dimensions(&mut add, &m)?;
    let op = add.int(32, GET_DIMENSIONS)?;
    let undef = add.undef(i32_type);
    let kind = add.int(32, RAW_BUFFER)?;
    let mut raw = HashMap::new();
    for (class, r, id) in &typed {
        raw.insert((*class, r.id), add.int(32, *id)?);
    }
    let mut properties = [kind; 2];
    if annotated {
        let ty = *m.names.get("dx.types.ResourceProperties").ok_or("no properties type")?;
        let (uav, zero) = (add.int(32, RAW_BUFFER | UAV_PROPERTY)?, add.int(32, 0)?);
        properties = [add.aggregate(ty, &[kind, zero]), add.aggregate(ty, &[uav, zero])];
    }
    if !typed.is_empty() {
        let kind = add.md_value(i32_type, kind);
        let ids: Vec<u64> = typed.iter().map(|(class, r, _)| add.md_value(i32_type, raw[&(*class, r.id)])).collect();
        for ((_, r, _), id) in typed.iter().zip(ids) {
            let mut record = r.record.to_vec();
            record[0] = id;
            record[6] = kind;
            if let Some(tags) = record.last_mut() {
                *tags = 0; // the element type, which a raw buffer has none of
            }
            add.md_range(r.list, record);
        }
    }

    let mut patched = 0;
    let mut edits = Vec::new();
    for (items, params) in m.bodies()? {
        let (f, mut next) = Function::new(&m, items, params);
        let mut here = Edits::new();
        // Handles of typed buffers, and the skip of each.
        let mut skips: HashMap<u64, V> = HashMap::new();
        let mut lengths: HashMap<u64, u64> = HashMap::new(); // GetDimensions -> handle
        let mut local = 0;
        for (i, item) in items.iter().enumerate() {
            let Item::Record(r) = item else { continue };
            let (_, defines) = f.slots(r, next)?;
            let mut body = Body::starting_at(local);
            if let Some(call) = f.dx_op(r, next)? {
                let int = |i: usize| call.args.get(i).and_then(|v| f.int(*v));
                let skip = call.args.get(1).and_then(|h| skips.get(h)).copied();
                // A typed buffer's handle: the raw one and its size come after it.
                let to = match call.op {
                    CREATE_HANDLE => {
                        let class = int(1).ok_or("a handle of no class")?;
                        let id = int(2).ok_or("a handle of no range")?;
                        raw.get(&(class, id)).copied()
                    }
                    ANNOTATE_HANDLE => {
                        let Some(Const::Properties(p)) = call.args.get(2).and_then(|v| f.constant(*v)) else {
                            return Err("a handle of unknown properties");
                        };
                        (p & 0xff == TYPED_BUFFER).then(|| properties[usize::from(p & UAV_PROPERTY != 0)])
                    }
                    _ => None,
                };
                if let Some(to) = to {
                    let mut args: Vec<V> = call.args.iter().map(|v| V::Old(*v)).collect();
                    args[2] = to;
                    let again = body.call_like(&call, r, &args);
                    let size = body.call(dimensions, &[op, again, undef]);
                    skips.insert(next, body.extract(size, 0));
                    here.insert(i, Edit { after: std::mem::take(&mut body.insts), ..Edit::default() });
                } else if let Some(skip) = skip {
                    if OPS.contains(&call.op) {
                        // (op, handle, index, …), but atomicBinOp has its operation first.
                        let index = if call.op == 78 { 3 } else { 2 };
                        if call.args[index] >= next {
                            return Err("an index defined later");
                        }
                        let v = body.bin(bin::ADD, V::Old(call.args[index]), skip);
                        let before = std::mem::take(&mut body.insts);
                        here.insert(i, Edit { before, operands: vec![(call.first + index, v)], ..Edit::default() });
                        patched += 1;
                    } else if call.op == GET_DIMENSIONS {
                        lengths.insert(next, call.args[1]);
                    }
                }
            } else if r.code == 26
                && r.ops.len() == 2
                && r.ops[1] == 0
                && let Some(handle) = lengths.get(&(next.wrapping_sub(r.ops[0]) & 0xffff_ffff))
            {
                // The shader's own GetDimensions loses the skip: what used the length uses the
                // corrected one, right after it.
                body.bin(bin::SUB, V::Itself, skips[handle]);
                let redirect = Some(local);
                here.insert(i, Edit { after: std::mem::take(&mut body.insts), redirect, ..Edit::default() });
                patched += 1;
            }
            local = body.next();
            next += u64::from(defines);
        }
        edits.push(here);
    }
    if patched == 0 {
        return Ok(None);
    }
    m.write(add, &edits).map(Some)
}

/// `dxil` (a container) with its typed buffer accesses patched, and the samplers in `filters`
/// that take the smallest or largest texel; `None` if it has neither, or can't be patched
/// (logged).
pub fn patch(dxil: &[u8], filters: &Filters) -> Option<Vec<u8>> {
    let plain = patch_with(dxil, "a library's resource handles", |b| crate::dxil_handles::rewrite(b, !filters.is_empty()));
    let plain = patch_with(plain.as_deref().unwrap_or(dxil), "the status of accesses", crate::dxil_status::rewrite).or(plain);
    let plain = patch_with(plain.as_deref().unwrap_or(dxil), "the factors of isolines", crate::dxil_isoline::rewrite).or(plain);
    let plain = patch_with(plain.as_deref().unwrap_or(dxil), "sample positions", crate::dxil_samples::rewrite).or(plain);
    let dxil = plain.as_deref().unwrap_or(dxil);
    let typed = patch_with(dxil, "typed buffers in a shader not patched for unaligned views", rewrite).or_else(|| plain.clone());
    if filters.is_empty() {
        return typed;
    }
    let what = "min/max sampler filters in a shader: averaged instead";
    patch_with(typed.as_deref().unwrap_or(dxil), what, |b| crate::dxil_filter::rewrite(b, filters)).or(typed)
}

/// The LLVM bitcode in a DXIL container.
pub(crate) fn bitcode(dxil: &[u8]) -> Option<&[u8]> {
    // Version, words, "DXIL", version, offset, size.
    let program = crate::dxil_library::part(dxil, b"DXIL")?;
    let word = |at: usize| program.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")) as usize);
    program.get(8 + word(16)?..)?.get(..word(20)?)
}

pub(crate) fn patch_with(dxil: &[u8], what: &str, rewrite: impl Fn(&[u8]) -> Res<Option<Vec<u8>>>) -> Option<Vec<u8>> {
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
                crate::unsupported!("{what}: {why}");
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
    /// Patches every file in `DOORS_DXIL_DIR` into `DOORS_DXIL_OUT`; with `DOORS_MIN_MAX=1`, as if
    /// any sampler in a heap may be a min/max one.
    #[test]
    #[ignore = "needs DOORS_DXIL_DIR and DOORS_DXIL_OUT"]
    fn patches_a_dump() {
        let (dir, out) = (std::env::var("DOORS_DXIL_DIR").unwrap(), std::env::var("DOORS_DXIL_OUT").unwrap());
        crate::log::set_level(crate::log::Level::Warn);
        let filters = super::Filters { heaps: std::env::var_os("DOORS_MIN_MAX").is_some(), ..Default::default() };
        for f in std::fs::read_dir(dir).unwrap() {
            let f = f.unwrap().path();
            if f.extension().is_some_and(|e| e == "dxil")
                && let Some(p) = super::patch(&std::fs::read(&f).unwrap(), &filters)
            {
                std::fs::write(std::path::Path::new(&out).join(f.file_name().unwrap()), p).unwrap();
            }
        }
    }
}
