//! `D3D12SerializeRootSignature` and `D3D12SerializeVersionedRootSignature`: a game's root
//! signature description to the blob `CreateRootSignature` takes. And back:
//! `D3D12Create(Versioned)RootSignatureDeserializer`.

use doors_d3d12::root_signature::{DescriptorRange, ParameterKind, RootParameter, RootSignature, StaticSampler, View};

use crate::Call;
use crate::com::{self, Guid, Kind, hr};
use crate::generated as g;
use crate::types::{u32_at, u64_at};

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
                flags: if version >= 3 { u32_at(s, 52) } else { 0 },
            }
        })
        .collect();
    Some(RootSignature { version: version.clamp(1, 3), parameters, static_samplers, flags })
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

/// A root signature as D3D12's own structs, for as long as the deserializer lives.
struct Descs {
    /// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`s of versions 1.0 and 1.1 (the plain desc is at
    /// byte 8), and all they point to.
    versions: [Box<[u64; 6]>; 3],
    /// Which one the blob was in.
    own: usize,
    _memory: Vec<Box<[u32]>>,
}

fn words(memory: &mut Vec<Box<[u32]>>, w: Vec<u32>) -> [u32; 2] {
    let kept = w.into_boxed_slice();
    let p = if kept.is_empty() { 0 } else { kept.as_ptr() as u64 };
    memory.push(kept);
    [p as u32, (p >> 32) as u32]
}

/// `rs` as a `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` of version 1.0 (1) or 1.1 (2).
fn desc(rs: &RootSignature, version: u32, memory: &mut Vec<Box<[u32]>>) -> Box<[u64; 6]> {
    let v11 = version >= 2;
    let mut params = Vec::with_capacity(8 * rs.parameters.len());
    for p in &rs.parameters {
        let mut w = [0u32; 8];
        match &p.kind {
            ParameterKind::Table(ranges) => {
                let mut r = Vec::with_capacity(6 * ranges.len());
                for d in ranges {
                    let ty = match d.view {
                        View::Srv => 0,
                        View::Uav => 1,
                        View::Cbv => 2,
                        View::Sampler => 3,
                    };
                    r.extend([ty, d.count, d.base_register, d.space]);
                    if v11 {
                        r.push(d.flags);
                    }
                    r.push(d.offset);
                }
                w[2] = ranges.len() as u32;
                w[4..6].copy_from_slice(&words(memory, r));
            }
            ParameterKind::Constants { register, space, count } => w[..5].copy_from_slice(&[1, 0, *register, *space, *count]),
            ParameterKind::Descriptor { view, register, space, flags } => {
                let ty = match view {
                    View::Srv => 3,
                    View::Uav => 4,
                    _ => 2,
                };
                w[..5].copy_from_slice(&[ty, 0, *register, *space, if v11 { *flags } else { 0 }]);
            }
        }
        w[6] = p.visibility;
        params.extend(w);
    }
    let mut samplers = Vec::with_capacity(13 * rs.static_samplers.len());
    for s in &rs.static_samplers {
        samplers.extend([s.filter, s.address[0], s.address[1], s.address[2], s.mip_lod_bias.to_bits(), s.max_anisotropy, s.comparison, s.border_color]);
        samplers.extend([s.min_lod.to_bits(), s.max_lod.to_bits(), s.register, s.space, s.visibility]);
        samplers.extend((version >= 3).then_some(s.flags));
    }
    let pointer = |[lo, hi]: [u32; 2]| u64::from(lo) | u64::from(hi) << 32;
    let (pp, sp) = (pointer(words(memory, params)), pointer(words(memory, samplers)));
    Box::new([u64::from(version), rs.parameters.len() as u64, pp, rs.static_samplers.len() as u64, sp, u64::from(rs.flags)])
}

static IIDS: [Guid; 1] = [g::IID_ID3D12ROOTSIGNATUREDESERIALIZER];
static VERSIONED_IIDS: [Guid; 1] = [g::IID_ID3D12VERSIONEDROOTSIGNATUREDESERIALIZER];

/// `DOORS_CREATE_ROOT_SIGNATURE_DESERIALIZER(data, size, riid, out, versioned)`.
pub fn create_deserializer(c: &Call) -> u64 {
    if c.args[0] == 0 || c.args[1] == 0 {
        return hr::E_INVALIDARG;
    }
    // SAFETY: the game's blob of that many bytes.
    let blob = unsafe { std::slice::from_raw_parts(c.args[0] as *const u8, c.args[1] as usize) };
    let rs = match RootSignature::parse(blob) {
        Ok(rs) => rs,
        Err(e) => {
            doors_d3d12::invalid!("root signature deserializer: {e}");
            return hr::E_INVALIDARG;
        }
    };
    let mut memory = Vec::new();
    let versions = [1, 2, 3].map(|version| desc(&rs, version, &mut memory));
    let descs = Descs { versions, own: rs.version.clamp(1, 3) as usize - 1, _memory: memory };
    let (vtable, iids): (_, &'static [Guid]) = if c.args[4] != 0 {
        (g::VTBL_ID3D12VERSIONEDROOTSIGNATUREDESERIALIZER, &VERSIONED_IIDS)
    } else {
        (g::VTBL_ID3D12ROOTSIGNATUREDESERIALIZER, &IIDS)
    };
    com::make(vtable, Kind::RootSignatureDeserializer, iids, None, descs, c.args[2], c.args[3])
}

pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if !(g::ID3D12ROOTSIGNATUREDESERIALIZER_GETROOTSIGNATUREDESC..=g::ID3D12VERSIONEDROOTSIGNATUREDESERIALIZER_GETUNCONVERTEDROOTSIGNATUREDESC).contains(&index) {
        return None;
    }
    // SAFETY: `This` of a deserializer method.
    let d = &unsafe { com::get::<Descs>(c.args[0], Kind::RootSignatureDeserializer) }?.inner;
    let at = |i: usize| d.versions[i].as_ptr() as u64;
    Some(match index {
        g::ID3D12ROOTSIGNATUREDESERIALIZER_GETROOTSIGNATUREDESC => at(0) + 8,
        g::ID3D12VERSIONEDROOTSIGNATUREDESERIALIZER_GETROOTSIGNATUREDESCATVERSION => {
            let version = c.args[1] as u32;
            if !(1..=3).contains(&version) {
                return Some(hr::E_INVALIDARG);
            }
            // SAFETY: a `const D3D12_VERSIONED_ROOT_SIGNATURE_DESC **`.
            if unsafe { crate::types::write(c.args[2], at(version as usize - 1)) } { hr::S_OK } else { hr::E_INVALIDARG }
        }
        _ => at(d.own),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descs_come_back_as_they_went() {
        let ranges = vec![DescriptorRange { view: View::Uav, count: u32::MAX, base_register: 3, space: 1, flags: 2, offset: 4 }];
        let sampler = StaticSampler {
            filter: 0x15,
            address: [1, 2, 3],
            mip_lod_bias: 0.5,
            max_anisotropy: 4,
            comparison: 1,
            border_color: 2,
            min_lod: 0.0,
            max_lod: 9.0,
            register: 7,
            space: 0,
            visibility: 5,
            flags: 0,
        };
        let rs = RootSignature {
            version: 2,
            parameters: vec![
                RootParameter { kind: ParameterKind::Table(ranges), visibility: 0 },
                RootParameter { kind: ParameterKind::Constants { register: 1, space: 2, count: 3 }, visibility: 5 },
                RootParameter { kind: ParameterKind::Descriptor { view: View::Srv, register: 6, space: 0, flags: 4 }, visibility: 1 },
            ],
            static_samplers: vec![sampler],
            flags: 1,
        };
        let mut memory = Vec::new();
        let v11 = desc(&rs, 2, &mut memory);
        assert_eq!(read(v11.as_ptr() as u64 + 8, 2), Some(rs.clone()));
        let old = read(desc(&rs, 1, &mut memory).as_ptr() as u64 + 8, 1).unwrap();
        let ParameterKind::Table(r) = &old.parameters[0].kind else { panic!() };
        assert_eq!((r[0].flags, r[0].offset, old.parameters.len()), (0, 4, 3));
        let mut v12 = rs;
        (v12.version, v12.static_samplers[0].flags) = (3, 2);
        assert_eq!(read(desc(&v12, 3, &mut memory).as_ptr() as u64 + 8, 3), Some(v12));
    }
}
