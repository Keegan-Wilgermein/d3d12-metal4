//! Mending what the converter writes. It names a pixel shader's `SV_StencilRef` output
//! `air.StencilRef`, which Metal ignores: its own compiler says `air.stencil`.
//!
//! The name is one of the module's metadata strings, which lie end to end in one blob after
//! their lengths. What the name loses, the output's debug name gains, so nothing else moves.

use crate::dxil_edit::{Res, Writer, blobs, vbrs};

const METADATA_BLOCK: u32 = 15;
const METADATA_STRINGS: u32 = 35;

unsafe extern "C" {
    fn CC_SHA256(data: *const u8, len: u32, digest: *mut u8) -> *mut u8;
}

fn u64_at(b: &[u8], at: usize) -> Res<usize> {
    b.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().expect("eight bytes")) as usize).ok_or("a short metallib")
}

/// Makes `metallib`'s stencil output one that Metal knows.
pub(crate) fn mend_stencil(metallib: &mut [u8]) -> Res<()> {
    const WRONG: &[u8] = b"air.StencilRef";
    const RIGHT: &[u8] = b"air.stencil";
    if !metallib.windows(WRONG.len()).any(|w| w == WRONG) {
        return Ok(());
    }
    // The header's last section is the bitcode, in a wrapper that says where it starts.
    let (module, size) = (u64_at(metallib, 0x48)?, u64_at(metallib, 0x50)?);
    let whole = module..module.checked_add(size).ok_or("a short metallib")?;
    let wrapped = metallib.get(whole.clone()).ok_or("a short metallib")?;
    let start = if wrapped.starts_with(&[0xde, 0xc0, 0x17, 0x0b]) { u64_at(wrapped, 8)? & 0xffff_ffff } else { 0 };
    let bitcode = wrapped.get(start..).ok_or("a short metallib")?;
    let mut mended = None;
    for (block, code, ops, blob) in blobs(bitcode)? {
        if (block, code) != (METADATA_BLOCK, METADATA_STRINGS) {
            continue;
        }
        let [count, chars] = ops[..] else { return Err("odd metadata strings") };
        let bytes = &bitcode[blob.clone()];
        let mut at = chars as usize;
        let mut strings = Vec::new();
        for len in vbrs(bytes, 6, count as usize)? {
            strings.push(bytes.get(at..at + len as usize).ok_or("short metadata strings")?.to_vec());
            at += len as usize;
        }
        let Some(name) = strings.iter().position(|s| s == WRONG) else { continue };
        let spare = WRONG.len() - RIGHT.len();
        // Lengths under 32 take the same room.
        let debug = strings.iter().position(|s| s.starts_with(b"sv_stencilref") && s.len() + spare < 32).ok_or("no debug name to pad")?;
        strings[name] = RIGHT.to_vec();
        strings[debug].extend(std::iter::repeat_n(b'_', spare));
        let mut w = Writer::default();
        strings.iter().for_each(|s| w.vbr(s.len() as u64, 6));
        w.align();
        let mut new = w.out;
        if new.len() != chars as usize {
            return Err("metadata strings of another size");
        }
        new.extend(strings.concat());
        mended = Some((module + start + blob.start, new));
    }
    let (at, new) = mended.ok_or("no such metadata string")?;
    metallib[at..at + new.len()].copy_from_slice(&new);
    // The library names its function by the bitcode's hash.
    let mut hash = [0; 32];
    // SAFETY: the bytes of the module, and room for a SHA-256.
    unsafe { CC_SHA256(metallib[whole.clone()].as_ptr(), size as u32, hash.as_mut_ptr()) };
    let tag = metallib[..module].windows(6).position(|w| w == b"HASH\x20\0").ok_or("a function without a hash")? + 6;
    metallib[tag..tag + 32].copy_from_slice(&hash);
    Ok(())
}
