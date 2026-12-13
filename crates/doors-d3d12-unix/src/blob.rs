//! `ID3DBlob` (`ID3D10Blob`): bytes handed to the game, such as serialized root signatures.

use crate::Call;
use crate::com::{self, Guid, Kind, Object};
use crate::generated as g;

pub struct Blob {
    bytes: Vec<u8>,
}

static IIDS: [Guid; 1] = [g::IID_ID3D10BLOB];

/// A blob of `bytes` with one reference.
pub fn new(bytes: Vec<u8>) -> *mut Object<Blob> {
    com::create(g::VTBL_ID3D10BLOB, Kind::Blob, &IIDS, None, Blob { bytes })
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !matches!(index, g::ID3D10BLOB_GETBUFFERPOINTER | g::ID3D10BLOB_GETBUFFERSIZE) {
        return None;
    }
    // SAFETY: `This` of a blob method.
    let b = unsafe { com::get::<Blob>(c.args[0], Kind::Blob) }?;
    Some(match index {
        g::ID3D10BLOB_GETBUFFERPOINTER => b.inner.bytes.as_ptr() as u64,
        _ => b.inner.bytes.len() as u64,
    })
}
