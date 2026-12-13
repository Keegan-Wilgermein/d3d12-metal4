//! `ID3D12RootSignature` and `ID3D12PipelineState`.

use std::ffi::CStr;

use doors_d3d12::graphics::{self, Blend, DepthStencil, GraphicsPipeline, GraphicsPipelineDesc, InputElement, Rasterizer, StencilFace};
use doors_d3d12::metal4::Pipeline;
use doors_d3d12::shader::{self, RootSignatureObject, Stage};

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::types::{self, ComputePipelineStateDesc, GraphicsPipelineStateDesc, InputElementDesc};

pub struct RootSignature {
    pub core: RootSignatureObject,
}

static RS_IIDS: [Guid; 3] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12ROOTSIGNATURE];

/// `CreateRootSignature(node_mask, blob, size, riid, out)`.
pub fn create_root_signature(dev: &Object<Device>, c: &Call) -> u64 {
    let (data, len) = (c.args[2] as *const u8, c.args[3] as usize);
    if data.is_null() || len == 0 {
        return hr::E_INVALIDARG;
    }
    // SAFETY: the game's blob of `len` bytes.
    let blob = unsafe { std::slice::from_raw_parts(data, len) };
    let core = match dev.inner.core.root_signature(blob) {
        Ok(rs) => rs,
        Err(e) => {
            doors_d3d12::unsupported!("CreateRootSignature: {e}");
            return hr::E_INVALIDARG;
        }
    };
    let obj = com::create(g::VTBL_ID3D12ROOTSIGNATURE, Kind::RootSignature, &RS_IIDS, Some(&dev.header), RootSignature { core });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[4], c.args[5]);
    com::release(header);
    result
}

pub fn root_signature<'a>(ptr: u64) -> Option<&'a Object<RootSignature>> {
    // SAFETY: a root signature pointer from the game.
    unsafe { com::get::<RootSignature>(ptr, Kind::RootSignature) }
}

pub enum PipelineState {
    Graphics(GraphicsPipeline),
    Compute(Pipeline),
}

static PSO_IIDS: [Guid; 3] = [g::IID_ID3D12OBJECT, g::IID_ID3D12DEVICECHILD, g::IID_ID3D12PIPELINESTATE];

pub fn pipeline_state<'a>(ptr: u64) -> Option<&'a Object<PipelineState>> {
    // SAFETY: a pipeline state pointer from the game.
    unsafe { com::get::<PipelineState>(ptr, Kind::PipelineState) }
}

fn hand(dev: &Object<Device>, pso: PipelineState, riid: u64, out: u64) -> u64 {
    let obj = com::create(g::VTBL_ID3D12PIPELINESTATE, Kind::PipelineState, &PSO_IIDS, Some(&dev.header), pso);
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, riid, out);
    com::release(header);
    result
}

fn convert(bytes: &[u8], stage: Stage, rs: &RootSignatureObject) -> Option<shader::Converted> {
    convert_dual(bytes, stage, rs, false)
}

/// Whether render target 0 blends with the pixel shader's second output (D3D12_BLEND_SRC1_*).
fn dual_source(d: &types::GraphicsPipelineStateDesc) -> bool {
    let b = d.RenderTarget[0];
    let src1 = |f: u32| (16..=19).contains(&f);
    b.BlendEnable != 0 && [b.SrcBlend, b.DestBlend, b.SrcBlendAlpha, b.DestBlendAlpha].into_iter().any(src1)
}

fn convert_dual(bytes: &[u8], stage: Stage, rs: &RootSignatureObject, dual: bool) -> Option<shader::Converted> {
    let entry = match stage {
        Stage::Vertex => "doors_vs",
        Stage::Fragment => "doors_ps",
        Stage::Geometry => "doors_gs",
        Stage::Hull => "doors_hs",
        Stage::Domain => "doors_ds",
        Stage::Compute => "doors_cs",
    };
    shader::convert_with_options(bytes, entry, stage, Some(&rs.converter), dual).ok()
}

/// A short name for a shader's bytecode, for breadcrumbs. With `DOORS_D3D12_DUMP_DXIL` set to
/// a directory, the bytecode is saved there under that name too (`dxc -dumpbin` reads it).
fn shader_id(bytes: &[u8]) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    let id = format!("{:016x}", h.finish());
    if let Some(dir) = std::env::var_os("DOORS_D3D12_DUMP_DXIL").filter(|d| !d.is_empty()) {
        let path = std::path::Path::new(&dir).join(format!("{id}.dxil"));
        if !path.exists() {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(&path, bytes);
        }
    }
    id
}

/// Whether a DXBC container carries a DXIL part (shader model 6+).
fn dxbc_has_dxil(bytes: &[u8]) -> bool {
    let u32_at = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let Some(parts) = u32_at(28) else { return false };
    (0..parts as usize).any(|i| {
        u32_at(32 + 4 * i).and_then(|off| bytes.get(off as usize..off as usize + 4)).is_some_and(|f| f == b"DXIL")
    })
}

/// The desc's `D3D12_INPUT_LAYOUT_DESC`.
fn input_layout(d: &GraphicsPipelineStateDesc) -> Vec<InputElement> {
    let mut input_layout = Vec::with_capacity(d.NumElements as usize);
    for i in 0..d.NumElements as usize {
        // SAFETY: `NumElements` descs at `pInputElementDescs`.
        let e = unsafe { *(d.pInputElementDescs as *const InputElementDesc).add(i) };
        let semantic = if e.SemanticName == 0 {
            String::new()
        } else {
            // SAFETY: a NUL-terminated semantic name.
            unsafe { CStr::from_ptr(e.SemanticName as *const std::ffi::c_char) }.to_string_lossy().into_owned()
        };
        input_layout.push(InputElement {
            semantic,
            semantic_index: e.SemanticIndex,
            format: e.Format,
            slot: e.InputSlot,
            offset: e.AlignedByteOffset,
            per_instance: e.InputSlotClass == 1,
            step_rate: e.InstanceDataStepRate,
        });
    }
    input_layout
}

/// `CreateGraphicsPipelineState(desc, riid, out)`.
pub fn create_graphics(dev: &Object<Device>, c: &Call) -> u64 {
    // SAFETY: a `const D3D12_GRAPHICS_PIPELINE_STATE_DESC *`.
    let Some(d) = (unsafe { types::read::<GraphicsPipelineStateDesc>(c.args[1]) }) else { return hr::E_INVALIDARG };
    graphics_from(dev, &d, c.args[2], c.args[3])
}

fn graphics_from(dev: &Object<Device>, d: &GraphicsPipelineStateDesc, riid: u64, out: u64) -> u64 {
    let d = *d;
    let Some(rs) = root_signature(d.pRootSignature) else {
        doors_d3d12::unsupported!("CreateGraphicsPipelineState without a root signature (one embedded in the shaders)");
        return hr::E_INVALIDARG;
    };
    // SAFETY: bytecode pointers from the desc, valid for the call.
    let (hs_bytes, ds_bytes) = (unsafe { d.HS.bytes() }, unsafe { d.DS.bytes() });
    if hs_bytes.is_some() != ds_bytes.is_some() {
        doors_d3d12::invalid!("CreateGraphicsPipelineState with a hull shader but no domain shader, or the reverse");
        return hr::E_INVALIDARG;
    }
    if hs_bytes.is_some() && d.GS.BytecodeLength != 0 {
        doors_d3d12::unsupported!("CreateGraphicsPipelineState with tessellation and a geometry shader");
        return hr::E_NOTIMPL;
    }
    if d.StreamOutput[1] & 0xffff_ffff != 0 {
        doors_d3d12::unsupported!("CreateGraphicsPipelineState with stream output");
        return hr::E_NOTIMPL;
    }
    // SAFETY: bytecode pointers from the desc, valid for the call.
    let (Some(vs_bytes), ps_bytes) = (unsafe { d.VS.bytes() }, unsafe { d.PS.bytes() }) else { return hr::E_INVALIDARG };
    // SAFETY: as above.
    let gs_bytes = unsafe { d.GS.bytes() };
    let input_layout = input_layout(&d);
    // Tessellation: vertex, hull and domain shaders converted together for emulation.
    let tessellation = match (hs_bytes, ds_bytes) {
        (Some(hs), Some(ds)) => {
            if [vs_bytes, hs, ds].iter().any(|b| b.get(..4) == Some(b"DXBC") && !dxbc_has_dxil(b)) {
                doors_d3d12::unsupported!("a shader model 5 (DXBC) tessellation pipeline: only DXIL converts to Metal");
                return hr::E_INVALIDARG;
            }
            match shader::convert_tessellation(vs_bytes, hs, ds, &input_layout, Some(&rs.inner.core.converter)) {
                Ok(t) => Some(t),
                Err(_) => return hr::E_INVALIDARG,
            }
        }
        _ => None,
    };
    let geometry = match gs_bytes {
        Some(gs) => {
            if [vs_bytes, gs].iter().any(|b| b.get(..4) == Some(b"DXBC") && !dxbc_has_dxil(b)) {
                doors_d3d12::unsupported!("a shader model 5 (DXBC) geometry pipeline: only DXIL converts to Metal");
                return hr::E_INVALIDARG;
            }
            match shader::convert_geometry(vs_bytes, gs, &input_layout, Some(&rs.inner.core.converter)) {
                Ok(g) => Some(g),
                Err(_) => return hr::E_INVALIDARG,
            }
        }
        None => None,
    };
    let vs = match (&geometry, &tessellation) {
        (Some(g), _) => g.vertex.clone(),
        (_, Some(t)) => t.vertex.clone(),
        (None, None) => match convert(vs_bytes, Stage::Vertex, &rs.inner.core) {
            Some(vs) => vs,
            None => return hr::E_INVALIDARG,
        },
    };
    let ps = match ps_bytes {
        Some(b) => match convert_dual(b, Stage::Fragment, &rs.inner.core, dual_source(&d)) {
            Some(ps) => Some(ps),
            None => return hr::E_INVALIDARG,
        },
        None => None,
    };

    let targets = (d.NumRenderTargets as usize).min(8);
    let blend = (0..targets)
        .map(|i| {
            let b = d.RenderTarget[if d.IndependentBlendEnable != 0 { i } else { 0 }];
            if b.LogicOpEnable != 0 {
                doors_d3d12::unsupported!("blend logic ops");
            }
            Blend {
                enable: b.BlendEnable != 0,
                src: b.SrcBlend,
                dst: b.DestBlend,
                op: b.BlendOp,
                src_alpha: b.SrcBlendAlpha,
                dst_alpha: b.DestBlendAlpha,
                op_alpha: b.BlendOpAlpha,
                write_mask: b.RenderTargetWriteMask,
            }
        })
        .collect();
    let ds = d.DepthStencilState;
    let face = |f: types::StencilOpDesc| StencilFace { fail: f.StencilFailOp, depth_fail: f.StencilDepthFailOp, pass: f.StencilPassOp, func: f.StencilFunc };
    let r = d.RasterizerState;
    if r.ConservativeRaster != 0 {
        doors_d3d12::unsupported!("conservative rasterization");
    }
    let desc = GraphicsPipelineDesc {
        vs: &vs,
        geometry: geometry.as_ref(),
        ps: ps.as_ref(),
        input_layout,
        render_targets: d.RTVFormats[..targets].to_vec(),
        blend,
        depth_format: (d.DSVFormat != 0).then_some(d.DSVFormat),
        depth_stencil: DepthStencil {
            depth_enable: ds.DepthEnable != 0,
            depth_write: ds.DepthWriteMask != 0,
            depth_func: ds.DepthFunc,
            stencil_enable: ds.StencilEnable != 0,
            stencil_read_mask: ds.StencilReadMask,
            stencil_write_mask: ds.StencilWriteMask,
            front: face(ds.FrontFace),
            back: face(ds.BackFace),
        },
        // UAV-only rasterization (no targets) samples at ForcedSampleCount when it's set.
        sample_count: if d.NumRenderTargets == 0 && d.DSVFormat == 0 && r.ForcedSampleCount > 0 {
            r.ForcedSampleCount
        } else {
            d.SampleDesc.Count.max(1)
        },
        topology_type: d.PrimitiveTopologyType,
        rasterizer: Rasterizer {
            fill: r.FillMode,
            cull: r.CullMode,
            front_counter_clockwise: r.FrontCounterClockwise != 0,
            depth_bias: r.DepthBias,
            depth_bias_clamp: r.DepthBiasClamp,
            slope_scaled_depth_bias: r.SlopeScaledDepthBias,
            depth_clip: r.DepthClipEnable != 0,
            alpha_to_coverage: d.AlphaToCoverageEnable != 0,
        },
    };
    let made = match &tessellation {
        Some(t) => dev.inner.core.tessellation_pipeline(&desc, t),
        None => dev.inner.core.graphics_pipeline(&desc),
    };
    match made {
        Ok(mut p) => {
            if doors_d3d12::breadcrumbs::enabled() || doors_d3d12::log::level() >= doors_d3d12::log::Level::Warn {
                let mut label = format!("vs {}", shader_id(vs_bytes));
                for (name, b) in [("gs", gs_bytes), ("ps", ps_bytes)] {
                    if let Some(b) = b {
                        label += &format!(" {name} {}", shader_id(b));
                    }
                }
                label += &format!(" (dsv {} rtv {:?} depth {} write {})", d.DSVFormat, &d.RTVFormats[..targets], d.DepthStencilState.DepthEnable, d.DepthStencilState.DepthWriteMask);
                p.label = Some(label.into());
            }
            hand(dev, PipelineState::Graphics(p), riid, out)
        }
        Err(e) => {
            doors_d3d12::unsupported!("CreateGraphicsPipelineState: {e}");
            hr::E_INVALIDARG
        }
    }
}

/// `CreateComputePipelineState(desc, riid, out)`.
pub fn create_compute(dev: &Object<Device>, c: &Call) -> u64 {
    // SAFETY: a `const D3D12_COMPUTE_PIPELINE_STATE_DESC *`.
    let Some(d) = (unsafe { types::read::<ComputePipelineStateDesc>(c.args[1]) }) else { return hr::E_INVALIDARG };
    compute_from(dev, &d, c.args[2], c.args[3])
}

fn compute_from(dev: &Object<Device>, d: &ComputePipelineStateDesc, riid: u64, out: u64) -> u64 {
    let d = *d;
    let Some(rs) = root_signature(d.pRootSignature) else {
        doors_d3d12::unsupported!("CreateComputePipelineState without a root signature");
        return hr::E_INVALIDARG;
    };
    // SAFETY: the desc's bytecode.
    let Some(bytes) = (unsafe { d.CS.bytes() }) else { return hr::E_INVALIDARG };
    let Some(cs) = convert(bytes, Stage::Compute, &rs.inner.core) else { return hr::E_INVALIDARG };
    match dev.inner.core.converted_compute_pipeline(&cs) {
        Ok(mut p) => {
            if doors_d3d12::breadcrumbs::enabled() || doors_d3d12::log::level() >= doors_d3d12::log::Level::Warn {
                p.label = Some(format!("cs {}", shader_id(bytes)).into());
            }
            hand(dev, PipelineState::Compute(p), riid, out)
        }
        Err(e) => {
            doors_d3d12::unsupported!("CreateComputePipelineState: {e}");
            hr::E_INVALIDARG
        }
    }
}

/// `ID3D12Device2::CreatePipelineState(D3D12_PIPELINE_STATE_STREAM_DESC *, riid, out)`.
///
/// A stream is a run of subobjects, each a 32-bit type then its payload, padded to pointer
/// alignment (`CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT`). Absent subobjects take D3D12's
/// defaults. A stream with a compute shader makes a compute pipeline.
pub fn create_from_stream(dev: &Object<Device>, c: &Call) -> u64 {
    // D3D12_PIPELINE_STATE_STREAM_DESC: size, then the stream pointer.
    // SAFETY: a `const D3D12_PIPELINE_STATE_STREAM_DESC *`.
    let Some([size, base]) = (unsafe { types::read::<[u64; 2]>(c.args[1]) }) else { return hr::E_INVALIDARG };
    let mut g = default_graphics();
    let mut cs: Option<types::ShaderBytecode> = None;
    let mut at = 0u64;
    let read_u32 = |p: u64| -> u32 {
        // SAFETY: inside the stream, bounds-checked by the loop.
        unsafe { (p as *const u32).read_unaligned() }
    };
    while at + 4 <= size {
        let ty = read_u32(base + at);
        // (payload size, payload alignment) by subobject type.
        let (len, align) = match ty {
            0 => (8, 8),
            1..=6 | 0x18 | 0x19 => (16, 8),
            7 => (32, 8),
            8 => (328, 4),
            0xa | 0x1b => (44, 4),
            0xb => (52, 4),
            0xc | 0x13 => (16, 8),
            0xf => (36, 4),
            0x11 => (8, 4),
            0x15 => (56, 4),
            0x16 => (24, 8),
            0x1a => (60, 4),
            0x1c => (40, 4),
            9 | 0xd | 0xe | 0x10 | 0x12 | 0x14 => (4, 4),
            other => {
                doors_d3d12::unsupported!("pipeline state stream subobject {other}");
                return hr::E_INVALIDARG;
            }
        };
        let p = base + (at + 4).next_multiple_of(align);
        let end = (p - base) + len;
        if end > size {
            return hr::E_INVALIDARG;
        }
        // SAFETY: `len` bytes at `p` are inside the stream (checked above).
        let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, len as usize) };
        let take = |dst: &mut [u8]| dst.copy_from_slice(&bytes[..dst.len()]);
        // SAFETY (all `as_bytes` writes below): plain-data D3D12 structs, written from the
        // game's bytes of the same layout.
        match ty {
            0 => g.pRootSignature = u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            1 => take(as_bytes(&mut g.VS)),
            2 => take(as_bytes(&mut g.PS)),
            3 => take(as_bytes(&mut g.DS)),
            4 => take(as_bytes(&mut g.HS)),
            5 => take(as_bytes(&mut g.GS)),
            6 => {
                let mut b = types::ShaderBytecode { pShaderBytecode: 0, BytecodeLength: 0 };
                take(as_bytes(&mut b));
                cs = Some(b);
            }
            7 => take(as_bytes(&mut g.StreamOutput)),
            8 => {
                // D3D12_BLEND_DESC: the two BOOLs, then the eight render-target blends.
                g.AlphaToCoverageEnable = read_u32(p);
                g.IndependentBlendEnable = read_u32(p + 4);
                take_at(as_bytes(&mut g.RenderTarget), bytes, 8);
            }
            9 => g.SampleMask = read_u32(p),
            0xa => take(as_bytes(&mut g.RasterizerState)),
            0x1b | 0x1c => {
                // RASTERIZER1 has a float depth bias; RASTERIZER2 also drops the line AA flag.
                let f = |i: u64| read_u32(p + 4 * i);
                let r = &mut g.RasterizerState;
                r.FillMode = f(0);
                r.CullMode = f(1);
                r.FrontCounterClockwise = f(2);
                r.DepthBias = f32::from_bits(f(3)) as i32;
                r.DepthBiasClamp = f32::from_bits(f(4));
                r.SlopeScaledDepthBias = f32::from_bits(f(5));
                r.DepthClipEnable = f(6);
                r.ForcedSampleCount = if ty == 0x1b { f(9) } else { f(8) };
                r.ConservativeRaster = if ty == 0x1b { f(10) } else { f(9) };
            }
            0xb | 0x15 => take(as_bytes(&mut g.DepthStencilState)),
            0x1a => {
                // DEPTH_STENCIL2: per-face masks (front face's used), 20-byte faces.
                let f = |o: u64| read_u32(p + o);
                let ds = &mut g.DepthStencilState;
                ds.DepthEnable = f(0);
                ds.DepthWriteMask = f(4);
                ds.DepthFunc = f(8);
                ds.StencilEnable = f(12);
                let face = |o: u64| types::StencilOpDesc { StencilFailOp: f(o), StencilDepthFailOp: f(o + 4), StencilPassOp: f(o + 8), StencilFunc: f(o + 12) };
                ds.FrontFace = face(16);
                ds.BackFace = face(36);
                ds.StencilReadMask = bytes[32];
                ds.StencilWriteMask = bytes[33];
            }
            0xc => {
                g.pInputElementDescs = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                g.NumElements = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
            }
            0xd => g.IBStripCutValue = read_u32(p),
            0xe => g.PrimitiveTopologyType = read_u32(p),
            0xf => {
                take_at(as_bytes(&mut g.RTVFormats), bytes, 0);
                g.NumRenderTargets = read_u32(p + 32);
            }
            0x10 => g.DSVFormat = read_u32(p),
            0x11 => take(as_bytes(&mut g.SampleDesc)),
            0x12 => g.NodeMask = read_u32(p),
            0x14 => g.Flags = read_u32(p),
            0x18 | 0x19 => {
                doors_d3d12::unsupported!("mesh or amplification shaders");
                return hr::E_NOTIMPL;
            }
            _ => {} // cached PSOs and view instancing: nothing to do
        }
        at = end.next_multiple_of(8);
    }
    match cs {
        Some(cs) => {
            let d = ComputePipelineStateDesc { pRootSignature: g.pRootSignature, CS: cs, NodeMask: 0, CachedPSO: [0; 2], Flags: 0 };
            compute_from(dev, &d, c.args[2], c.args[3])
        }
        None => graphics_from(dev, &g, c.args[2], c.args[3]),
    }
}

fn take_at(dst: &mut [u8], src: &[u8], from: usize) {
    let n = dst.len().min(src.len() - from);
    dst[..n].copy_from_slice(&src[from..from + n]);
}

/// The bytes of a plain-data D3D12 struct, to fill from a stream.
fn as_bytes<T: Copy>(v: &mut T) -> &mut [u8] {
    // SAFETY: `T` is one of the `#[repr(C)]` plain-data structs in `types`, valid for any bytes.
    unsafe { std::slice::from_raw_parts_mut((v as *mut T).cast::<u8>(), size_of::<T>()) }
}

/// D3D12's defaults for subobjects a stream leaves out.
fn default_graphics() -> GraphicsPipelineStateDesc {
    let blend = types::RenderTargetBlendDesc {
        BlendEnable: 0,
        LogicOpEnable: 0,
        SrcBlend: 2,
        DestBlend: 1,
        BlendOp: 1,
        SrcBlendAlpha: 2,
        DestBlendAlpha: 1,
        BlendOpAlpha: 1,
        LogicOp: 4,
        RenderTargetWriteMask: 0xf,
        _pad: [0; 3],
    };
    let face = types::StencilOpDesc { StencilFailOp: 1, StencilDepthFailOp: 1, StencilPassOp: 1, StencilFunc: 8 };
    let empty = types::ShaderBytecode { pShaderBytecode: 0, BytecodeLength: 0 };
    GraphicsPipelineStateDesc {
        pRootSignature: 0,
        VS: empty,
        PS: empty,
        DS: empty,
        HS: empty,
        GS: empty,
        StreamOutput: [0; 4],
        AlphaToCoverageEnable: 0,
        IndependentBlendEnable: 0,
        RenderTarget: [blend; 8],
        SampleMask: u32::MAX,
        RasterizerState: types::RasterizerDesc {
            FillMode: 3,
            CullMode: 3,
            FrontCounterClockwise: 0,
            DepthBias: 0,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: 0.0,
            DepthClipEnable: 1,
            MultisampleEnable: 0,
            AntialiasedLineEnable: 0,
            ForcedSampleCount: 0,
            ConservativeRaster: 0,
        },
        DepthStencilState: types::DepthStencilDesc {
            DepthEnable: 1,
            DepthWriteMask: 1,
            DepthFunc: 2,
            StencilEnable: 0,
            StencilReadMask: 0xff,
            StencilWriteMask: 0xff,
            _pad: [0; 2],
            FrontFace: face,
            BackFace: face,
        },
        pInputElementDescs: 0,
        NumElements: 0,
        _pad_input_layout: 0,
        IBStripCutValue: 0,
        PrimitiveTopologyType: 3,
        NumRenderTargets: 0,
        RTVFormats: [0; 8],
        DSVFormat: 0,
        SampleDesc: types::SampleDesc { Count: 1, Quality: 0 },
        NodeMask: 0,
        CachedPSO: [0; 2],
        Flags: 0,
    }
}

const _: Option<graphics::Viewport> = None;
