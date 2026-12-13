//! `D3D12SerializeRootSignature` and `D3D12SerializeVersionedRootSignature`: a game's root
//! signature description to the blob `CreateRootSignature` takes.

use doors_d3d12::root_signature::{DescriptorRange, ParameterKind, RootParameter, RootSignature, StaticSampler, View};

use crate::Call;
use crate::com::{self, hr};

fn u32_at(p: u64, off: u64) -> u32 {
    // SAFETY: callers read inside structs the game passed, at offsets checked against the C
    // headers (pe/d3d12/layout_check.c).
    unsafe { ((p + off) as *const u32).read_unaligned() }
}

fn u64_at(p: u64, off: u64) -> u64 {
    // SAFETY: as above.
    unsafe { ((p + off) as *const u64).read_unaligned() }
}

fn view(range_type: u32) -> Option<View> {
    Some(match range_type {
        0 => View::Srv,
        1 => View::Uav,
        2 => View::Cbv,
        3 => View::Sampler,
        _ => return None,
    })
}

/// Reads a `D3D12_ROOT_SIGNATURE_DESC` (1.0), `_DESC1` (1.1) or `_DESC2` (1.2) at `d`.
fn read(d: u64, version: u32) -> Option<RootSignature> {
    let v11 = version >= 2;
    let (count, params) = (u32_at(d, 0), u64_at(d, 8));
    let (samplers, sampler_ptr, flags) = (u32_at(d, 16), u64_at(d, 24), u32_at(d, 32));
    let mut parameters = Vec::with_capacity(count as usize);
    for i in 0..u64::from(count) {
        // D3D12_ROOT_PARAMETER(1): type, a 16-byte union at 8, visibility at 24; 32 bytes.
        let p = params + 32 * i;
        let kind = match u32_at(p, 0) {
            0 => {
                let (n, ranges) = (u32_at(p, 8), u64_at(p, 16));
                let stride = if v11 { 24 } else { 20 };
                let list = (0..u64::from(n))
                    .map(|j| {
                        let r = ranges + stride * j;
                        let (flags, offset) = if v11 { (u32_at(r, 16), u32_at(r, 20)) } else { (0, u32_at(r, 16)) };
                        Some(DescriptorRange {
                            view: view(u32_at(r, 0))?,
                            count: u32_at(r, 4),
                            base_register: u32_at(r, 8),
                            space: u32_at(r, 12),
                            flags,
                            offset,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                ParameterKind::Table(list)
            }
            1 => ParameterKind::Constants { register: u32_at(p, 8), space: u32_at(p, 12), count: u32_at(p, 16) },
            t @ 2..=4 => ParameterKind::Descriptor {
                view: [View::Cbv, View::Srv, View::Uav][(t - 2) as usize],
                register: u32_at(p, 8),
                space: u32_at(p, 12),
                flags: if v11 { u32_at(p, 16) } else { 0 },
            },
            _ => return None,
        };
        parameters.push(RootParameter { kind, visibility: u32_at(p, 24) });
    }
    // 1.2's D3D12_STATIC_SAMPLER_DESC1 adds a flags field (56 bytes, not 52).
    let stride = if version >= 3 { 56 } else { 52 };
    let static_samplers = (0..u64::from(samplers))
        .map(|i| {
            let s = sampler_ptr + stride * i;
            StaticSampler {
                filter: u32_at(s, 0),
                address: [u32_at(s, 4), u32_at(s, 8), u32_at(s, 12)],
                mip_lod_bias: f32::from_bits(u32_at(s, 16)),
                max_anisotropy: u32_at(s, 20),
                comparison: u32_at(s, 24),
                border_color: u32_at(s, 28),
                min_lod: f32::from_bits(u32_at(s, 32)),
                max_lod: f32::from_bits(u32_at(s, 36)),
                register: u32_at(s, 40),
                space: u32_at(s, 44),
                visibility: u32_at(s, 48),
            }
        })
        .collect();
    // Doors' blob format holds 1.0 or 1.1; 1.2 differs only in sampler flags, kept as 1.1.
    Some(RootSignature { version: if v11 { 2 } else { 1 }, parameters, static_samplers, flags })
}

/// `DOORS_SERIALIZE_ROOT_SIGNATURE(desc, versioned, blob_out, errors_out)`.
pub fn serialize(c: &Call) -> u64 {
    let (desc, versioned, out, errors) = (c.args[0], c.args[1], c.args[2], c.args[3]);
    // SAFETY: an optional `ID3DBlob **`.
    unsafe { crate::types::write(errors, 0u64) };
    if desc == 0 || out == 0 {
        return hr::E_INVALIDARG;
    }
    // D3D12_VERSIONED_ROOT_SIGNATURE_DESC: the version, then the desc at offset 8.
    let (version, at) = if versioned != 0 { (u32_at(desc, 0), desc + 8) } else { (1, desc) };
    let Some(rs) = read(at, version) else {
        doors_d3d12::invalid!("D3D12SerializeRootSignature of a malformed desc");
        return hr::E_INVALIDARG;
    };
    com::hand_out(out, crate::blob::new(rs.serialize_container()))
}
