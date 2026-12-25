//! Serialized root signatures (`ID3D12Device::CreateRootSignature`).
//!
//! Apps hand D3D12 a blob from `D3D12SerializeVersionedRootSignature`, or a compiled shader that
//! carries one: a DXBC container with an `RTS0` part. This parses versions 1.0 to 1.2 into
//! [`RootSignature`], which [`crate::shader`] gives Metal Shader Converter to lay out a shader's
//! top-level argument buffer. Pure data, no Metal.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct RootSignature {
    /// 1 for 1.0, 2 for 1.1 (`D3D_ROOT_SIGNATURE_VERSION`).
    pub version: u32,
    pub parameters: Vec<RootParameter>,
    pub static_samplers: Vec<StaticSampler>,
    /// `D3D12_ROOT_SIGNATURE_FLAGS`.
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootParameter {
    pub kind: ParameterKind,
    /// `D3D12_SHADER_VISIBILITY`.
    pub visibility: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParameterKind {
    Table(Vec<DescriptorRange>),
    Constants { register: u32, space: u32, count: u32 },
    /// `D3D12_ROOT_PARAMETER_TYPE_CBV` / `_SRV` / `_UAV`: a root descriptor (a GPU address).
    Descriptor { view: View, register: u32, space: u32, flags: u32 },
}

/// The view types of root descriptors and descriptor ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescriptorRange {
    pub view: View,
    /// `u32::MAX` for an unbounded range.
    pub count: u32,
    pub base_register: u32,
    pub space: u32,
    /// `D3D12_DESCRIPTOR_RANGE_FLAGS` (1.1 only; 0 in 1.0).
    pub flags: u32,
    /// `D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND` (`u32::MAX`) or an offset in descriptors.
    pub offset: u32,
}

/// `D3D12_STATIC_SAMPLER_DESC`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub register: u32,
    pub space: u32,
    pub visibility: u32,
    /// `D3D12_SAMPLER_FLAGS`: 1 an integer border color, 2 coordinates in texels.
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid root signature: {}", self.0)
    }
}

impl std::error::Error for ParseError {}

fn err<T>(what: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError(what.into()))
}

/// Little-endian reads from the `RTS0` part, bounds-checked.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn u32(&self, at: usize) -> Result<u32, ParseError> {
        match self.0.get(at..at + 4) {
            Some(b) => Ok(u32::from_le_bytes(b.try_into().expect("4 bytes"))),
            None => err(format!("read past the end at {at}")),
        }
    }

    fn f32(&self, at: usize) -> Result<f32, ParseError> {
        self.u32(at).map(f32::from_bits)
    }
}

/// The `RTS0` part of a DXBC container, or `blob` itself if it is a bare `RTS0` part.
fn rts0(blob: &[u8]) -> Result<&[u8], ParseError> {
    if blob.get(..4) != Some(b"DXBC") {
        return Ok(blob);
    }
    let r = Reader(blob);
    let parts = r.u32(28)? as usize;
    for i in 0..parts {
        let offset = r.u32(32 + 4 * i)? as usize;
        let fourcc = blob.get(offset..offset + 4);
        let size = r.u32(offset + 4)? as usize;
        if fourcc == Some(b"RTS0") {
            return blob.get(offset + 8..offset + 8 + size).ok_or(ParseError("RTS0 part past the end".into()));
        }
    }
    err("no RTS0 part in the container")
}

fn view(range_type: u32) -> Result<View, ParseError> {
    match range_type {
        0 => Ok(View::Srv),
        1 => Ok(View::Uav),
        2 => Ok(View::Cbv),
        3 => Ok(View::Sampler),
        other => err(format!("descriptor range type {other}")),
    }
}

impl RootSignature {
    /// Parses a serialized root signature (DXBC container or bare `RTS0` part).
    pub fn parse(blob: &[u8]) -> Result<Self, ParseError> {
        let data = rts0(blob)?;
        let r = Reader(data);
        let version = r.u32(0)?;
        if !(1..=3).contains(&version) {
            return err(format!("version {version}"));
        }
        let v11 = version >= 2;
        let (count, params_at) = (r.u32(4)? as usize, r.u32(8)? as usize);
        let (samplers, samplers_at) = (r.u32(12)? as usize, r.u32(16)? as usize);
        let flags = r.u32(20)?;
        if count > 64 || samplers > 2032 {
            return err("too many parameters or static samplers");
        }

        let mut parameters = Vec::with_capacity(count);
        for i in 0..count {
            let at = params_at + 12 * i;
            let (kind, visibility, payload) = (r.u32(at)?, r.u32(at + 4)?, r.u32(at + 8)? as usize);
            let kind = match kind {
                0 => {
                    let (ranges, ranges_at) = (r.u32(payload)? as usize, r.u32(payload + 4)? as usize);
                    let stride = if v11 { 24 } else { 20 };
                    let mut list = Vec::with_capacity(ranges.min(1024));
                    for j in 0..ranges {
                        let at = ranges_at + stride * j;
                        let (flags, offset) = if v11 { (r.u32(at + 16)?, r.u32(at + 20)?) } else { (0, r.u32(at + 16)?) };
                        list.push(DescriptorRange {
                            view: view(r.u32(at)?)?,
                            count: r.u32(at + 4)?,
                            base_register: r.u32(at + 8)?,
                            space: r.u32(at + 12)?,
                            flags,
                            offset,
                        });
                    }
                    ParameterKind::Table(list)
                }
                1 => ParameterKind::Constants {
                    register: r.u32(payload)?,
                    space: r.u32(payload + 4)?,
                    count: r.u32(payload + 8)?,
                },
                2..=4 => ParameterKind::Descriptor {
                    view: [View::Cbv, View::Srv, View::Uav][(kind - 2) as usize],
                    register: r.u32(payload)?,
                    space: r.u32(payload + 4)?,
                    flags: if v11 { r.u32(payload + 8)? } else { 0 },
                },
                other => return err(format!("root parameter type {other}")),
            };
            parameters.push(RootParameter { kind, visibility });
        }

        let mut static_samplers = Vec::with_capacity(samplers);
        for i in 0..samplers {
            // Version 1.2 gave them flags.
            let at = samplers_at + if version >= 3 { 56 } else { 52 } * i;
            static_samplers.push(StaticSampler {
                filter: r.u32(at)?,
                address: [r.u32(at + 4)?, r.u32(at + 8)?, r.u32(at + 12)?],
                mip_lod_bias: r.f32(at + 16)?,
                max_anisotropy: r.u32(at + 20)?,
                comparison: r.u32(at + 24)?,
                border_color: r.u32(at + 28)?,
                min_lod: r.f32(at + 32)?,
                max_lod: r.f32(at + 36)?,
                register: r.u32(at + 40)?,
                space: r.u32(at + 44)?,
                visibility: r.u32(at + 48)?,
                flags: if version >= 3 { r.u32(at + 52)? } else { 0 },
            });
        }
        Ok(Self { version, parameters, static_samplers, flags })
    }
}

impl RootSignature {
    /// The `RTS0` part for this signature, in the layout [`RootSignature::parse`] reads
    /// (`D3D12SerializeRootSignature` and `D3D12SerializeVersionedRootSignature`).
    pub fn serialize(&self) -> Vec<u8> {
        let v11 = self.version >= 2;
        let mut out = Vec::new();
        let put = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
        let header = 24;
        let params_at = header;
        // Header, then the parameter array, then each parameter's payload, then the samplers.
        put(&mut out, self.version);
        put(&mut out, self.parameters.len() as u32);
        put(&mut out, params_at as u32);
        put(&mut out, self.static_samplers.len() as u32);
        put(&mut out, 0); // samplers offset, patched below
        put(&mut out, self.flags);
        let entries_at = out.len();
        out.resize(entries_at + 12 * self.parameters.len(), 0);
        for (i, p) in self.parameters.iter().enumerate() {
            let payload = out.len() as u32;
            let kind = match &p.kind {
                ParameterKind::Table(ranges) => {
                    put(&mut out, ranges.len() as u32);
                    put(&mut out, payload + 8);
                    for r in ranges {
                        let ty = match r.view {
                            View::Srv => 0,
                            View::Uav => 1,
                            View::Cbv => 2,
                            View::Sampler => 3,
                        };
                        put(&mut out, ty);
                        put(&mut out, r.count);
                        put(&mut out, r.base_register);
                        put(&mut out, r.space);
                        if v11 {
                            put(&mut out, r.flags);
                        }
                        put(&mut out, r.offset);
                    }
                    0
                }
                ParameterKind::Constants { register, space, count } => {
                    put(&mut out, *register);
                    put(&mut out, *space);
                    put(&mut out, *count);
                    1
                }
                ParameterKind::Descriptor { view, register, space, flags } => {
                    put(&mut out, *register);
                    put(&mut out, *space);
                    if v11 {
                        put(&mut out, *flags);
                    }
                    match view {
                        View::Cbv => 2,
                        View::Srv => 3,
                        _ => 4,
                    }
                }
            };
            let at = entries_at + 12 * i;
            out[at..at + 4].copy_from_slice(&(kind as u32).to_le_bytes());
            out[at + 4..at + 8].copy_from_slice(&p.visibility.to_le_bytes());
            out[at + 8..at + 12].copy_from_slice(&payload.to_le_bytes());
        }
        let samplers_at = out.len() as u32;
        out[16..20].copy_from_slice(&samplers_at.to_le_bytes());
        for s in &self.static_samplers {
            for v in [s.filter, s.address[0], s.address[1], s.address[2]] {
                put(&mut out, v);
            }
            put(&mut out, s.mip_lod_bias.to_bits());
            for v in [s.max_anisotropy, s.comparison, s.border_color] {
                put(&mut out, v);
            }
            put(&mut out, s.min_lod.to_bits());
            put(&mut out, s.max_lod.to_bits());
            for v in [s.register, s.space, s.visibility] {
                put(&mut out, v);
            }
            if self.version >= 3 {
                put(&mut out, s.flags);
            }
        }
        out
    }

    /// [`RootSignature::serialize`] in a DXBC container, the blob D3D12 hands games. Its
    /// checksum is left zero: only this layer reads the blob back.
    pub fn serialize_container(&self) -> Vec<u8> {
        let part = self.serialize();
        let mut out = Vec::with_capacity(part.len() + 44);
        out.extend(b"DXBC");
        out.extend([0u8; 16]); // checksum
        out.extend(1u32.to_le_bytes());
        out.extend(((part.len() + 44) as u32).to_le_bytes());
        out.extend(1u32.to_le_bytes()); // one part
        out.extend(36u32.to_le_bytes()); // at offset 36
        out.extend(b"RTS0");
        out.extend((part.len() as u32).to_le_bytes());
        out.extend(part);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// tests/shaders/affine_rs.hlsl compiled by DXC (`-T rootsig_1_1`):
    /// RootConstants(num32BitConstants=2, b0), UAV(u0), DescriptorTable(SRV(t0)),
    /// StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR).
    const AFFINE_RS: &[u8] = include_bytes!("../tests/shaders/affine.rs.bin");

    #[test]
    fn parses_a_dxc_root_signature() {
        let rs = RootSignature::parse(AFFINE_RS).unwrap();
        assert_eq!(rs.version, 2);
        assert_eq!(rs.parameters.len(), 3);
        assert_eq!(rs.parameters[0].kind, ParameterKind::Constants { register: 0, space: 0, count: 2 });
        assert!(matches!(rs.parameters[1].kind, ParameterKind::Descriptor { view: View::Uav, register: 0, space: 0, .. }));
        let ParameterKind::Table(ranges) = &rs.parameters[2].kind else { panic!("a table") };
        assert_eq!(ranges.len(), 1);
        assert_eq!((ranges[0].view, ranges[0].count, ranges[0].base_register), (View::Srv, 1, 0));
        assert_eq!(ranges[0].offset, u32::MAX, "DESCRIPTOR_RANGE_OFFSET_APPEND");
        assert_eq!(rs.static_samplers.len(), 1);
        assert_eq!(rs.static_samplers[0].filter, 0x15);
        assert_eq!(rs.static_samplers[0].register, 0);
    }

    /// What DXC built round-trips through Doors' serializer, in both forms.
    #[test]
    fn serializes_what_it_parses() {
        let rs = RootSignature::parse(AFFINE_RS).unwrap();
        assert_eq!(RootSignature::parse(&rs.serialize()).unwrap(), rs, "bare RTS0");
        assert_eq!(RootSignature::parse(&rs.serialize_container()).unwrap(), rs, "in a DXBC container");
        let mut v10 = rs.clone();
        v10.version = 1;
        for p in &mut v10.parameters {
            match &mut p.kind {
                ParameterKind::Table(ranges) => ranges.iter_mut().for_each(|r| r.flags = 0),
                ParameterKind::Descriptor { flags, .. } => *flags = 0,
                ParameterKind::Constants { .. } => {}
            }
        }
        assert_eq!(RootSignature::parse(&v10.serialize()).unwrap(), v10, "version 1.0 layout");
        let mut v12 = rs.clone();
        v12.version = 3;
        v12.static_samplers.iter_mut().for_each(|s| s.flags = 2);
        assert_eq!(RootSignature::parse(&v12.serialize()).unwrap(), v12, "version 1.2 layout");
    }

    #[test]
    fn rejects_garbage_without_panicking() {
        assert!(RootSignature::parse(b"").is_err());
        assert!(RootSignature::parse(b"DXBC").is_err());
        let mut truncated = AFFINE_RS.to_vec();
        truncated.truncate(80);
        assert!(RootSignature::parse(&truncated).is_err());
        let mut bad_version = AFFINE_RS.to_vec();
        bad_version[0x2c] = 9; // the RTS0 header's version
        assert!(RootSignature::parse(&bad_version).is_err());
    }
}
