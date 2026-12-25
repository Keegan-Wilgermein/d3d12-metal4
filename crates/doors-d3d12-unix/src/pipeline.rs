//! `ID3D12RootSignature` and `ID3D12PipelineState`.

use std::ffi::CStr;
use std::sync::Arc;

use doors_d3d12::graphics::{self, Blend, DepthStencil, GraphicsPipeline, GraphicsPipelineDesc, InputElement, Rasterizer, StencilFace};
use doors_d3d12::logic::{LogicOp, Outputs};
use doors_d3d12::metal4::Pipeline;
use doors_d3d12::stream_out::{Declaration, StreamOutput};
use doors_d3d12::shader::{self, ConverterRootSignature, RootSignatureObject, Stage};

use crate::Call;
use crate::com::{self, Guid, Kind, Object, hr};
use crate::device::Device;
use crate::generated as g;
use crate::types::{self, ComputePipelineStateDesc, GraphicsPipelineStateDesc, InputElementDesc};

pub struct RootSignature {
    /// Shared with the state objects it's associated in.
    pub core: Arc<RootSignatureObject>,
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
    match dev.inner.core.root_signature(blob) {
        Ok(rs) => hand_root_signature(dev, Arc::new(rs), c.args[4], c.args[5]),
        Err(e) => {
            doors_d3d12::unsupported!("CreateRootSignature: {e}");
            hr::E_INVALIDARG
        }
    }
}

pub fn hand_root_signature(dev: &Object<Device>, core: Arc<RootSignatureObject>, riid: u64, out: u64) -> u64 {
    let obj = com::create(g::VTBL_ID3D12ROOTSIGNATURE, Kind::RootSignature, &RS_IIDS, Some(&dev.header), RootSignature { core });
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, riid, out);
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

/// `GetCachedBlob`. The compiled shaders are kept by Doors' own caches ([`crate::library`]
/// explains), so there's nothing to say in it; a `CachedPSO` given back is ignored.
pub fn method(index: usize, c: &mut Call) -> Option<u64> {
    if index != g::ID3D12PIPELINESTATE_GETCACHEDBLOB {
        return None;
    }
    pipeline_state(c.args[0])?;
    Some(com::hand_out(c.args[1], crate::blob::new(b"DOORSPSO".to_vec())))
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
    convert_outputs(bytes, stage, &rs.converter, &Outputs::default())
}

/// Whether render target 0 blends with the pixel shader's second output (D3D12_BLEND_SRC1_*).
fn dual_source(d: &types::GraphicsPipelineStateDesc) -> bool {
    let b = d.RenderTarget[0];
    let src1 = |f: u32| (16..=19).contains(&f);
    b.BlendEnable != 0 && [b.SrcBlend, b.DestBlend, b.SrcBlendAlpha, b.DestBlendAlpha].into_iter().any(src1)
}

fn convert_outputs(bytes: &[u8], stage: Stage, rs: &ConverterRootSignature, outputs: &Outputs) -> Option<shader::Converted> {
    let entry = match stage {
        Stage::Vertex => "doors_vs",
        Stage::Fragment => "doors_ps",
        Stage::Geometry => "doors_gs",
        Stage::Hull => "doors_hs",
        Stage::Domain => "doors_ds",
        Stage::Mesh => "doors_ms",
        Stage::Amplification => "doors_as",
        _ => "doors_cs",
    };
    shader::convert_with_options(bytes, entry, stage, Some(rs), outputs).ok()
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
    graphics_from(dev, &d, &Extra::default(), c.args[2], c.args[3])
}

/// What pipeline state streams can say that `D3D12_GRAPHICS_PIPELINE_STATE_DESC` can't.
#[derive(Default)]
struct Extra {
    depth_bounds: bool,
    /// The back face's stencil read and write masks.
    back_masks: Option<(u8, u8)>,
    /// A fractional depth bias.
    depth_bias: Option<f32>,
    /// Mesh and amplification shaders, in place of the vertex stages.
    mesh: Option<types::ShaderBytecode>,
    amplification: Option<types::ShaderBytecode>,
    views: ViewInstancing,
}

/// The root signature a pipeline uses: the one given, or the one its shaders carry.
enum Root<'a> {
    Given(&'a Arc<RootSignatureObject>),
    Embedded(Arc<RootSignatureObject>),
}

impl Root<'_> {
    fn shared(&self) -> Arc<RootSignatureObject> {
        match self {
            Root::Given(r) => (*r).clone(),
            Root::Embedded(r) => r.clone(),
        }
    }
}

impl std::ops::Deref for Root<'_> {
    type Target = RootSignatureObject;
    fn deref(&self) -> &RootSignatureObject {
        match self {
            Root::Given(r) => r,
            Root::Embedded(r) => r,
        }
    }
}

fn root_for<'a>(dev: &Object<Device>, given: u64, shaders: &[types::ShaderBytecode]) -> Option<Root<'a>> {
    if given != 0 {
        return root_signature(given).map(|r| Root::Given(&r.inner.core));
    }
    // SAFETY: bytecode from the desc, valid for the call.
    let embedded = shaders.iter().filter_map(|s| unsafe { s.bytes() }).find_map(|b| dev.inner.core.root_signature(b).ok());
    if embedded.is_none() {
        doors_d3d12::invalid!("a pipeline with no root signature, given or in its shaders");
    }
    embedded.map(|rs| Root::Embedded(Arc::new(rs)))
}

/// `D3D12_VIEW_INSTANCING_DESC`.
#[derive(Default)]
struct ViewInstancing {
    /// What each view adds to the viewport and render target array indices.
    views: Vec<[u32; 2]>,
    masked: bool,
}

fn graphics_from(dev: &Object<Device>, d: &GraphicsPipelineStateDesc, extra: &Extra, riid: u64, out: u64) -> u64 {
    let ViewInstancing { views, masked } = &extra.views;
    // SAFETY: bytecode from the desc, valid for the call.
    let reads_view = [Some(d.VS), Some(d.PS), Some(d.DS), Some(d.HS), Some(d.GS), extra.mesh, extra.amplification]
        .iter()
        .flatten()
        .any(|s| unsafe { s.bytes() }.is_some_and(doors_d3d12::dxil_views::reads_view));
    // Draws go once for each view: with one that changes nothing, as for any other pipeline.
    let instanced = views.len() > 1 || views.first().is_some_and(|v| *v != [0, 0]) || *masked;
    let mut pipeline = match graphics_of_view(dev, d, extra, instanced.then_some(0)) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if instanced {
        let mut each = Vec::with_capacity(views.len());
        for (i, offsets) in views.iter().enumerate() {
            let own = if i > 0 && reads_view { graphics_of_view(dev, d, extra, Some(i as u32)) } else { Ok(pipeline.clone()) };
            match own {
                Ok(p) => each.push((p, *offsets)),
                Err(e) => return e,
            }
        }
        pipeline.views = Some(Arc::new(doors_d3d12::graphics::Views { each, masked: *masked }));
    }
    hand(dev, PipelineState::Graphics(pipeline), riid, out)
}

/// The pipeline, or one view of it if it has any: its shaders' `SV_ViewID` is `view`, else 0.
fn graphics_of_view(dev: &Object<Device>, d: &GraphicsPipelineStateDesc, extra: &Extra, view: Option<u32>) -> Result<GraphicsPipeline, u64> {
    let (mut d, mut mesh, mut amplification) = (*d, extra.mesh, extra.amplification);
    let mut shaders = [Some(&mut d.VS), Some(&mut d.PS), Some(&mut d.DS), Some(&mut d.HS), Some(&mut d.GS), mesh.as_mut(), amplification.as_mut()];
    // SAFETY: bytecode from the desc, valid for the call.
    let told: Vec<_> = shaders.iter().map(|s| s.as_ref().and_then(|s| unsafe { s.bytes() }).and_then(|b| doors_d3d12::dxil_views::of_view(b, view.unwrap_or(0)))).collect();
    for (shader, told) in shaders.iter_mut().zip(&told) {
        if let (Some(shader), Some(b)) = (shader, told) {
            // `told` lives as long as this call.
            **shader = types::ShaderBytecode { pShaderBytecode: b.as_ptr() as u64, BytecodeLength: b.len() };
        }
    }
    let Some(rs) = root_for(dev, d.pRootSignature, &[mesh.unwrap_or(d.VS), d.PS, d.DS, d.HS, d.GS]) else { return Err(hr::E_INVALIDARG) };
    // SAFETY: bytecode pointers from the desc, valid for the call.
    let (hs_bytes, ds_bytes) = (unsafe { d.HS.bytes() }, unsafe { d.DS.bytes() });
    if hs_bytes.is_some() != ds_bytes.is_some() {
        doors_d3d12::invalid!("CreateGraphicsPipelineState with a hull shader but no domain shader, or the reverse");
        return Err(hr::E_INVALIDARG);
    }
    let stream_output = stream_output(&d);
    if stream_output.is_some() && hs_bytes.is_some() {
        doors_d3d12::unsupported!("CreateGraphicsPipelineState with stream output of a domain shader");
        return Err(hr::E_NOTIMPL);
    }
    // SAFETY: bytecode pointers from the desc, valid for the call.
    let (Some(vs_bytes), ps_bytes) = (unsafe { mesh.as_ref().unwrap_or(&d.VS).bytes() }, unsafe { d.PS.bytes() }) else { return Err(hr::E_INVALIDARG) };
    // SAFETY: as above.
    let gs_bytes = unsafe { d.GS.bytes() };
    let input_layout = input_layout(&d);
    let whole_gs = gs_bytes;
    let sm5_gs = gs_bytes.is_some_and(doors_d3d12::dxbc::is_dxbc);
    let with_ids = gs_bytes.filter(|_| !sm5_gs).and_then(|gs| doors_d3d12::dxil_primitive::ordinary(gs, ps_bytes));
    let (gs_bytes, ps_bytes) = match &with_ids {
        Some((gs, ps)) => (Some(gs.as_slice()), ps.as_deref().or(ps_bytes)),
        None => (gs_bytes, ps_bytes),
    };
    // Tessellation: vertex, hull and domain shaders converted together for emulation.
    let mut translated = None;
    let tessellation = match (hs_bytes, ds_bytes) {
        (Some(hs), Some(ds)) if [vs_bytes, hs, ds].iter().any(|b| doors_d3d12::dxbc::is_dxbc(b)) => {
            match shader::translate_tessellation([vs_bytes, hs, ds], gs_bytes, &input_layout, Some(&rs.converter)) {
                Ok(t) => translated = Some(t),
                Err(e) => {
                    doors_d3d12::unsupported!("CreateGraphicsPipelineState with tessellation: {e}");
                    return Err(hr::E_INVALIDARG);
                }
            }
            None
        }
        (Some(hs), Some(ds)) => {
            if sm5_gs {
                doors_d3d12::unsupported!("CreateGraphicsPipelineState with a DXBC geometry shader after DXIL tessellation");
                return Err(hr::E_NOTIMPL);
            }
            match shader::convert_tessellation(vs_bytes, hs, ds, gs_bytes, &input_layout, Some(&rs.converter)) {
                Ok(t) => Some(t),
                Err(_) => return Err(hr::E_INVALIDARG),
            }
        }
        _ => None,
    };
    // Tessellation has its geometry shader already.
    let gs_bytes = gs_bytes.filter(|_| hs_bytes.is_none());
    if sm5_gs && stream_output.is_some() {
        doors_d3d12::unsupported!("CreateGraphicsPipelineState with stream output of a shader model 5 (DXBC) geometry shader");
        return Err(hr::E_NOTIMPL);
    }
    // Only triangles that are filled.
    let r = d.RasterizerState;
    let mut conservative = r.ConservativeRaster != 0 && d.PrimitiveTopologyType == 3 && r.FillMode != 2;
    if conservative && (mesh.is_some() || hs_bytes.is_some() || (stream_output.is_some() && gs_bytes.is_some())) {
        doors_d3d12::unsupported!("conservative rasterization of mesh shaders, tessellation or a geometry shader's stream output: not conservative");
        conservative = false;
    }
    if conservative && sm5_gs {
        doors_d3d12::unsupported!("conservative rasterization with a shader model 5 (DXBC) geometry shader: not conservative");
        conservative = false;
    }
    // Geometry shaders that record what they emit find the memory for it past the parameters.
    let recorder = match gs_bytes {
        Some(_) if stream_output.is_some() || conservative => match rs.converter.recording() {
            Ok(r) => Some(r),
            Err(e) => {
                doors_d3d12::unsupported!("CreateGraphicsPipelineState with a recorded geometry shader: {e}");
                return Err(hr::E_INVALIDARG);
            }
        },
        _ => None,
    };
    let mut recording = None;
    let geometry = match gs_bytes {
        Some(gs) => {
            let recorded = match (&recorder, &stream_output) {
                (Some(rs), Some(so)) => shader::convert_streaming_geometry(vs_bytes, gs, &input_layout, rs, so).map(Some),
                (Some(rs), None) => shader::convert_recorded_geometry(vs_bytes, gs, &input_layout, rs),
                (None, _) => Ok(None),
            };
            let converted = match recorded {
                Ok(Some((g, r))) => {
                    recording = Some(r);
                    Ok(g)
                }
                Ok(None) => {
                    conservative = false; // points or lines
                    shader::convert_geometry(vs_bytes, gs, &input_layout, Some(&rs.converter))
                }
                Err(e) => Err(e),
            };
            match converted {
                Ok(g) => Some(g),
                Err(e) => {
                    doors_d3d12::unsupported!("CreateGraphicsPipelineState with a geometry shader: {e}");
                    return Err(hr::E_INVALIDARG);
                }
            }
        }
        None => None,
    };
    let vs = match (&geometry, &tessellation) {
        _ if translated.is_some() => translated.as_ref().map(|t| t.object.clone()).expect("just checked"),
        (Some(g), _) => g.vertex.clone(),
        (_, Some(t)) => t.vertex.clone(),
        (None, None) => match convert(vs_bytes, if mesh.is_some() { Stage::Mesh } else { Stage::Vertex }, &rs) {
            Some(vs) => vs,
            None => return Err(hr::E_INVALIDARG),
        },
    };
    // SAFETY: bytecode from the desc, valid for the call.
    let object = match amplification.as_ref().and_then(|a| unsafe { a.bytes() }) {
        Some(b) => match convert(b, Stage::Amplification, &rs) {
            Some(a) => Some(a),
            None => return Err(hr::E_INVALIDARG),
        },
        None => None,
    };
    // The converter can't say how many samples the target has.
    let samples = if r.ForcedSampleCount > 0 { r.ForcedSampleCount } else { d.SampleDesc.Count.max(1) };
    let sampled = ps_bytes.filter(|b| !doors_d3d12::dxbc::is_dxbc(b)).and_then(|b| doors_d3d12::dxil_samples::of_target(b, samples));
    let ps_bytes = sampled.as_deref().or(ps_bytes);
    // Attributes read at a triangle's vertices: a mesh function gives them to the pixel shader.
    let cornered = ps_bytes.filter(|b| !doors_d3d12::dxbc::is_dxbc(b)).and_then(doors_d3d12::dxil_corners::corners);
    let corners = cornered.as_ref().map(|(_, c)| c.as_slice()).unwrap_or_default();
    if !corners.is_empty() && (mesh.is_some() || hs_bytes.is_some() || stream_output.is_some() || (gs_bytes.is_some() && !conservative)) {
        doors_d3d12::unsupported!("GetAttributeAtVertex after a geometry, domain or mesh shader, or with stream output");
        return Err(hr::E_NOTIMPL);
    }
    // One logic op for all targets: independent blending has none.
    let first = &d.RenderTarget[0];
    let logic = (first.LogicOpEnable != 0).then(|| LogicOp::new(first.LogicOp, &d.RTVFormats[..(d.NumRenderTargets as usize).min(8)]));
    let outputs = Outputs { dual_source: dual_source(&d), logic };
    let ps = match cornered.as_ref().map(|(ps, _)| ps.as_slice()).or(ps_bytes) {
        // Recorded with stream output, the geometry shader draws too, with the same root arguments.
        Some(b) => match convert_outputs(b, Stage::Fragment, recorder.as_ref().filter(|_| !conservative).unwrap_or(&rs.converter), &outputs) {
            Some(ps) => Some(ps),
            None => return Err(hr::E_INVALIDARG),
        },
        None => None,
    };

    let targets = (d.NumRenderTargets as usize).min(8);
    let blend = (0..targets)
        .map(|i| {
            let b = d.RenderTarget[if d.IndependentBlendEnable != 0 { i } else { 0 }];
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
            back_masks: extra.back_masks,
            depth_bounds: extra.depth_bounds,
        },
        // UAV-only rasterization (no targets) samples at ForcedSampleCount when it's set.
        sample_count: if d.NumRenderTargets == 0 && d.DSVFormat == 0 && r.ForcedSampleCount > 0 {
            r.ForcedSampleCount
        } else {
            d.SampleDesc.Count.max(1)
        },
        topology_type: d.PrimitiveTopologyType,
        view: view.is_some(),
        rasterizer: Rasterizer {
            fill: r.FillMode,
            cull: r.CullMode,
            front_counter_clockwise: r.FrontCounterClockwise != 0,
            depth_bias: extra.depth_bias.unwrap_or(r.DepthBias as f32),
            depth_bias_clamp: r.DepthBiasClamp,
            slope_scaled_depth_bias: r.SlopeScaledDepthBias,
            depth_clip: r.DepthClipEnable != 0,
            alpha_to_coverage: d.AlphaToCoverageEnable != 0,
        },
    };
    let made = match &tessellation {
        None if let Some(t) = &translated => dev.inner.core.mesh_tessellation_pipeline(&desc, t),
        Some(t) => dev.inner.core.tessellation_pipeline(&desc, t),
        None if mesh.is_some() => dev.inner.core.mesh_pipeline(&desc, object.as_ref()),
        None if (conservative || !corners.is_empty()) && gs_bytes.is_none() => shader::convert_object_vertex(vs_bytes, &desc.input_layout, Some(&rs.converter))
            .and_then(|vs| dev.inner.core.conservative_pipeline(&desc, &vs, vs_bytes, ps_bytes, corners, conservative)),
        None => dev.inner.core.graphics_pipeline(&desc),
    };
    match made {
        Ok(mut p) => {
            if let Some(so) = &stream_output {
                let streamed = match recording.take() {
                    Some(recording) => dev.inner.core.stream_geometry_out(&mut p, recording, so),
                    None => shader::convert_object_vertex(vs_bytes, &desc.input_layout, Some(&rs.converter))
                        .and_then(|vs| dev.inner.core.stream_vertices_out(&mut p, &desc, &vs, vs_bytes, so)),
                };
                if let Err(e) = streamed {
                    doors_d3d12::unsupported!("CreateGraphicsPipelineState with stream output: {e}");
                    return Err(hr::E_INVALIDARG);
                }
            }
            if let (true, Some(gs), Some(recording)) = (conservative, gs_bytes, recording.take())
                && let Err(e) = dev.inner.core.rasterize_recorded(&mut p, &desc, recording, gs, ps_bytes, corners)
            {
                doors_d3d12::unsupported!("CreateGraphicsPipelineState with conservative rasterization: {e}");
                return Err(hr::E_INVALIDARG);
            }
            // For indirect draws that change vertex or index buffers.
            if doors_d3d12::indirect::changes_buffers()
                && d.PrimitiveTopologyType == 3
                && tessellation.is_none()
                && translated.is_none()
                && mesh.is_none()
                && whole_gs.is_none()
                && corners.is_empty()
                && !conservative
            {
                p.fetching = Some(Arc::new(dev.inner.core.fetching(&desc, rs.shared(), vs_bytes, ps_bytes)));
            }
            p.writes = ps_bytes.is_some_and(shader::writes_memory);
            p.ordered = ps_bytes.is_some_and(|b| shader::features(b) & shader::feature::ORDERED_VIEWS != 0);
            if doors_d3d12::breadcrumbs::enabled() || doors_d3d12::log::level() >= doors_d3d12::log::Level::Warn {
                let mut label = format!("{} {}", if mesh.is_some() { "ms" } else { "vs" }, shader_id(vs_bytes));
                for (name, b) in [("hs", hs_bytes), ("ds", ds_bytes), ("gs", whole_gs), ("ps", ps_bytes)] {
                    if let Some(b) = b {
                        label += &format!(" {name} {}", shader_id(b));
                    }
                }
                label += &format!(" (dsv {} rtv {:?} depth {} write {})", d.DSVFormat, &d.RTVFormats[..targets], d.DepthStencilState.DepthEnable, d.DepthStencilState.DepthWriteMask);
                p.label = Some(label.into());
            }
            Ok(p)
        }
        Err(e) => {
            doors_d3d12::unsupported!("CreateGraphicsPipelineState: {e}");
            Err(hr::E_INVALIDARG)
        }
    }
}

/// The pipeline's `D3D12_STREAM_OUTPUT_DESC`, if it streams anything out.
fn stream_output(d: &GraphicsPipelineStateDesc) -> Option<StreamOutput> {
    /// `D3D12_SO_DECLARATION_ENTRY`.
    #[repr(C)]
    struct Entry {
        stream: u32,
        semantic: *const std::ffi::c_char,
        index: u32,
        start: u8,
        count: u8,
        slot: u8,
    }
    let [entries, n, strides, rest] = d.StreamOutput;
    let (entries, n, strides, strides_n, stream) = (entries as *const Entry, n as u32 as usize, strides as *const u32, rest as u32 as usize, (rest >> 32) as u32);
    if n == 0 || entries.is_null() {
        return None;
    }
    // SAFETY: the desc's arrays, valid for the call, with NUL-terminated names or null ones.
    let declarations = unsafe { std::slice::from_raw_parts(entries, n) }
        .iter()
        .map(|e| Declaration {
            stream: e.stream,
            semantic: (!e.semantic.is_null()).then(|| unsafe { CStr::from_ptr(e.semantic) }.to_string_lossy().into_owned()),
            index: e.index,
            start: e.start.into(),
            count: e.count.into(),
            slot: e.slot.into(),
        })
        .collect();
    // SAFETY: as above.
    let strides = if strides.is_null() { Vec::new() } else { unsafe { std::slice::from_raw_parts(strides, strides_n) }.to_vec() };
    Some(StreamOutput { declarations, strides, rasterized: (stream != u32::MAX).then_some(stream) })
}

/// `CreateComputePipelineState(desc, riid, out)`.
pub fn create_compute(dev: &Object<Device>, c: &Call) -> u64 {
    // SAFETY: a `const D3D12_COMPUTE_PIPELINE_STATE_DESC *`.
    let Some(d) = (unsafe { types::read::<ComputePipelineStateDesc>(c.args[1]) }) else { return hr::E_INVALIDARG };
    compute_from(dev, &d, c.args[2], c.args[3])
}

fn compute_from(dev: &Object<Device>, d: &ComputePipelineStateDesc, riid: u64, out: u64) -> u64 {
    let d = *d;
    let Some(rs) = root_for(dev, d.pRootSignature, &[d.CS]) else { return hr::E_INVALIDARG };
    // SAFETY: the desc's bytecode.
    let Some(bytes) = (unsafe { d.CS.bytes() }) else { return hr::E_INVALIDARG };
    let Some(cs) = convert(bytes, Stage::Compute, &rs) else { return hr::E_INVALIDARG };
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
    let mut extra = Extra::default();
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
                extra.depth_bias = Some(f32::from_bits(f(3)));
                r.DepthBiasClamp = f32::from_bits(f(4));
                r.SlopeScaledDepthBias = f32::from_bits(f(5));
                r.DepthClipEnable = f(6);
                r.ForcedSampleCount = if ty == 0x1b { f(9) } else { f(8) };
                r.ConservativeRaster = if ty == 0x1b { f(10) } else { f(9) };
            }
            0xb | 0x15 => {
                take(as_bytes(&mut g.DepthStencilState));
                extra.depth_bounds = ty == 0x15 && read_u32(p + 52) != 0;
            }
            0x1a => {
                // DEPTH_STENCIL2: each face has its own masks (20-byte faces).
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
                extra.back_masks = Some((bytes[52], bytes[53]));
                extra.depth_bounds = f(56) != 0;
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
                // AS, then MS. An absent shader may be there with no bytes.
                let mut b = types::ShaderBytecode { pShaderBytecode: 0, BytecodeLength: 0 };
                take(as_bytes(&mut b));
                let b = (b.BytecodeLength != 0).then_some(b);
                if ty == 0x18 {
                    extra.amplification = b;
                } else {
                    extra.mesh = b;
                }
            }
            0x16 => {
                // D3D12_VIEW_INSTANCING_DESC: how many, where, and flags. No more than four.
                let (n, at) = (read_u32(p), u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as *const [u32; 2]);
                if n > 4 || (n > 0 && at.is_null()) {
                    doors_d3d12::invalid!("view instancing with {n} views");
                    return hr::E_INVALIDARG;
                }
                // SAFETY: as many D3D12_VIEW_INSTANCE_LOCATIONs as it says.
                extra.views.views = (0..n as usize).map(|i| unsafe { at.add(i).read_unaligned() }).collect();
                extra.views.masked = n > 0 && read_u32(p + 16) & 1 != 0;
            }
            _ => {} // cached PSOs: nothing to do
        }
        at = end.next_multiple_of(8);
    }
    match cs {
        Some(cs) => {
            let d = ComputePipelineStateDesc { pRootSignature: g.pRootSignature, CS: cs, NodeMask: 0, CachedPSO: [0; 2], Flags: 0 };
            compute_from(dev, &d, c.args[2], c.args[3])
        }
        None => graphics_from(dev, &g, &extra, c.args[2], c.args[3]),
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
