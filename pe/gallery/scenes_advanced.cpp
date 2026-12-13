/* Optional D3D12 features, each gated on what the device reports: mesh shaders, variable-rate
 * shading, ray tracing, sampler feedback, tiled resources, enhanced barriers. Where the device
 * says yes, the scene exercises the feature; where Doors doesn't have it yet, the device says
 * no and the scene shows as unsupported. */
#include "gallery.h"

static const char *MESH_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
struct MOut { float4 pos : SV_Position; float4 color : COLOR; };
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void ms(uint t : SV_GroupThreadID, uint3 group : SV_GroupID, out vertices MOut verts[3], out indices uint3 tris[1])
{
    SetMeshOutputCounts(3, 1);
    float2 corner[3] = { float2(0, 0), float2(1, 0), float2(0, 1) };
    float2 base = float2(group.x * 0.5, 0);
    float2 p = base + corner[t] * 0.5;
    verts[t].pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0.5, 1);
    verts[t].color = group.x == 0 ? float4(1, 0, 1, 1) : float4(0, 1, 1, 1);
    if (t == 0) tris[0] = uint3(0, 1, 2);
}
float4 mps(MOut i) : SV_Target { return i.color; }
)HLSL";

template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE T, typename V> struct alignas(void *) Sub {
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type = T;
    V value;
};

struct MeshShaders : Scene {
    MeshShaders()
        : Scene("mesh shaders", "advanced",
                "A mesh shader (no vertex input) dispatched as two groups with DispatchMesh, each emitting one triangle in its own "
                "half; pipeline built from a pipeline state stream") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS7, o) || o.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED)
            return "unsupported: MeshShaderTier is 0";
        rs = root_signature(MESH_SRC);
        Blob ms = compile(MESH_SRC, "ms", "ms_6_5"), ps = compile(MESH_SRC, "mps", "ps_6_5");
        if (!rs || !ms.ok() || !ps.ok()) return "shaders";
        D3D12_RT_FORMAT_ARRAY rt = {{COLOR_FORMAT}, 1};
        D3D12_RASTERIZER_DESC rast = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE, FALSE, 0, 0, 0, TRUE};
        struct {
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature *> rs;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_SHADER_BYTECODE> ms;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> rt;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> rast;
        } stream = {{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, rs}, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms.code()},
                    {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps.code()}, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, rt},
                    {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, rast}};
        ID3D12Device2 *dev2 = nullptr;
        if (FAILED(g.dev->QueryInterface(IID_ID3D12Device2, (void **)&dev2))) return "no ID3D12Device2";
        D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof stream, &stream};
        HRESULT hr = dev2->CreatePipelineState(&sd, IID_ID3D12PipelineState, (void **)&pso);
        dev2->Release();
        return SUCCEEDED(hr) ? "" : "CreatePipelineState";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        ID3D12GraphicsCommandList6 *l6 = nullptr;
        if (FAILED(l->QueryInterface(IID_ID3D12GraphicsCommandList6, (void **)&l6))) return;
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l6->DispatchMesh(2, 1, 1);
        l6->Release();
    }
    std::vector<Probe> probes() override
    {
        return {{0.1f, 0.1f, COL(255, 0, 255), 1, "group 0's triangle"}, {0.6f, 0.1f, COL(0, 255, 255), 1, "group 1's triangle"},
                {0.4f, 0.4f, COL(0, 0, 0), 1, "outside both"}};
    }
};
SCENE(MeshShaders);

static const char *VRS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u0)"
RWStructuredBuffer<uint> invocations : register(u0);
float4 counted(VOut i) : SV_Target { InterlockedAdd(invocations[0], 1); return i.color; }
)HLSL";

struct VariableRateShading : Scene {
    VariableRateShading()
        : Scene("variable-rate shading", "advanced",
                "RSSetShadingRate(2x2) for a 64x64 quad: the pixel shader must run about a quarter as often (counted in a UAV) as at 1x1") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *count;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS6 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS6, o) || o.VariableShadingRateTier == D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED)
            return "unsupported: VariableShadingRateTier is 0";
        rs = root_signature(VRS_SRC);
        auto d = pso_desc(rs, compile(VRS_SRC, "quad", "vs_6_0"), compile(VRS_SRC, "counted", "ps_6_0"));
        pso = graphics_pso(d);
        if (!pso) return "pipeline";
        count = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        return "";
    }
    UINT64 last = 0;
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        ID3D12GraphicsCommandList5 *l5 = nullptr;
        if (FAILED(l->QueryInterface(IID_ID3D12GraphicsCommandList5, (void **)&l5))) return;
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER zero = {count->GetGPUVirtualAddress(), 0};
        barrier(l, count, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        l5->WriteBufferImmediate(1, &zero, nullptr);
        barrier(l, count, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        viewport(l, 0, 0, 64, 64);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootUnorderedAccessView(1, count->GetGPUVirtualAddress());
        l5->RSSetShadingRate(D3D12_SHADING_RATE_2X2, nullptr);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(255, 160, 0)));
        l5->RSSetShadingRate(D3D12_SHADING_RATE_1X1, nullptr);
        l5->Release();
    }
    std::string verify() override
    {
        auto v = read_buffer(count, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 4);
        uint32_t n;
        memcpy(&n, v.data(), 4);
        return n <= 4096 / 3 ? "" : "the pixel shader ran " + std::to_string(n) + " times at 2x2 (1x1 would be 4096)";
    }
    std::vector<Probe> probes() override { return {{0.1f, 0.1f, COL(255, 160, 0), 1, "shaded at 2x2"}}; }
};
SCENE(VariableRateShading);

/* Features whose drawing test waits until Doors reports them: for now, the report itself. */
struct FeatureReport : Scene {
    std::function<std::string()> query;
    FeatureReport(const char *n, const char *t, std::function<std::string()> q) : Scene(n, "advanced", t), query(q) {}
    std::string init() override
    {
        std::string r = query();
        return r.empty() ? "unsupported: Doors reports it, but this scene's test isn't written yet" : "unsupported: " + r;
    }
    void render(ID3D12GraphicsCommandList *, const Target &, float) override {}
};

struct RayTracing : FeatureReport {
    RayTracing()
        : FeatureReport("ray tracing", "DXR: acceleration structures, inline RayQuery and state objects (RaytracingTier)", [] {
              D3D12_FEATURE_DATA_D3D12_OPTIONS5 o = {};
              return feature(D3D12_FEATURE_D3D12_OPTIONS5, o) && o.RaytracingTier != D3D12_RAYTRACING_TIER_NOT_SUPPORTED ? "" : "RaytracingTier is 0";
          }) {}
};
SCENE(RayTracing);

struct SamplerFeedback : FeatureReport {
    SamplerFeedback()
        : FeatureReport("sampler feedback", "WriteSamplerFeedback into a MinMip feedback map (SamplerFeedbackTier)", [] {
              D3D12_FEATURE_DATA_D3D12_OPTIONS7 o = {};
              return feature(D3D12_FEATURE_D3D12_OPTIONS7, o) && o.SamplerFeedbackTier != D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED ? "" : "SamplerFeedbackTier is 0";
          }) {}
};
SCENE(SamplerFeedback);

struct TiledResources : FeatureReport {
    TiledResources()
        : FeatureReport("tiled resources", "CreateReservedResource and UpdateTileMappings, sampling mapped and unmapped tiles (TiledResourcesTier)", [] {
              D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
              return feature(D3D12_FEATURE_D3D12_OPTIONS, o) && o.TiledResourcesTier != D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED ? "" : "TiledResourcesTier is 0";
          }) {}
};
SCENE(TiledResources);

struct EnhancedBarriers : FeatureReport {
    EnhancedBarriers()
        : FeatureReport("enhanced barriers", "ID3D12GraphicsCommandList7::Barrier with texture layouts instead of resource states (EnhancedBarriersSupported)", [] {
              D3D12_FEATURE_DATA_D3D12_OPTIONS12 o = {};
              return feature(D3D12_FEATURE_D3D12_OPTIONS12, o) && o.EnhancedBarriersSupported ? "" : "EnhancedBarriersSupported is false";
          }) {}
};
SCENE(EnhancedBarriers);

static const char *ATOMIC64_SRC = R"HLSL(
#define RS "DescriptorTable(UAV(u0)), UAV(u1)"
RWTexture2D<uint64_t> tex : register(u0);
RWStructuredBuffer<uint64_t> buf : register(u1);
[numthreads(64, 1, 1)]
void cs(uint i : SV_GroupIndex)
{
    uint64_t v = ((uint64_t)i << 40) | i;
    InterlockedMax(buf[2], v);
    InterlockedMax(tex[uint2(0, 0)], v);
    DeviceMemoryBarrierWithGroupSync();
    if (i == 0) { buf[0] = buf[2]; buf[1] = tex[uint2(0, 0)]; }
}
groupshared uint64_t shared64;
[numthreads(64, 1, 1)]
void shared_cs(uint i : SV_GroupIndex)
{
    if (i == 0) shared64 = 0;
    GroupMemoryBarrierWithGroupSync();
    InterlockedMax(shared64, ((uint64_t)i << 40) | i);
    GroupMemoryBarrierWithGroupSync();
    if (i == 0) buf[0] = shared64;
}
)HLSL";

struct Atomics64 : Scene {
    Atomics64()
        : Scene("64-bit atomics", "advanced",
                "InterlockedMax on a uint64_t in a structured buffer and in an R32G32_UINT texture viewed as RWTexture2D<uint64_t> "
                "(shader model 6.6), with values whose high and low halves both matter") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *tex, *buf;
    View uav;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS9 o = {};
        D3D12_FEATURE_DATA_D3D12_OPTIONS11 o11 = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS9, o) || !o.AtomicInt64OnTypedResourceSupported)
            return "unsupported: AtomicInt64OnTypedResourceSupported is false";
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS11, o11) || !o11.AtomicInt64OnDescriptorHeapResourceSupported)
            return "unsupported: AtomicInt64OnDescriptorHeapResourceSupported is false";
        rs = root_signature(ATOMIC64_SRC);
        pso = compute_pso(rs, compile(ATOMIC64_SRC, "cs", "cs_6_6"));
        if (!pso) return "pipeline";
        tex = texture(tex_desc(DXGI_FORMAT_R32G32_UINT, 1, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        buf = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!tex || !buf) return "resources";
        uav = alloc_view();
        uav_2d(tex, uav);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetComputeRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetComputeRootDescriptorTable(0, uav.gpu);
        l->SetComputeRootUnorderedAccessView(1, buf->GetGPUVirtualAddress());
        l->Dispatch(1, 1, 1);
        uav_barrier(l, buf);
    }
    std::string verify() override
    {
        auto v = read_buffer(buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 16);
        uint64_t r[2];
        memcpy(r, v.data(), 16);
        uint64_t want = (63ull << 40) | 63;
        if (r[0] != want) return "buffer InterlockedMax gave " + std::to_string(r[0]) + ", want " + std::to_string(want);
        if (r[1] != want) return "texture InterlockedMax gave " + std::to_string(r[1]) + ", want " + std::to_string(want);
        return "";
    }
};
SCENE(Atomics64);

struct SharedAtomics64 : Scene {
    SharedAtomics64()
        : Scene("64-bit groupshared atomics", "advanced",
                "InterlockedMax on a groupshared uint64_t (AtomicInt64OnGroupSharedSupported); Metal has 64-bit atomics only in device "
                "memory, so Doors reports this missing") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *buf;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS9 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS9, o) || !o.AtomicInt64OnGroupSharedSupported)
            return "unsupported: AtomicInt64OnGroupSharedSupported is false";
        rs = root_signature(ATOMIC64_SRC);
        pso = compute_pso(rs, compile(ATOMIC64_SRC, "shared_cs", "cs_6_6"));
        if (!pso) return "pipeline";
        buf = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetComputeRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetComputeRootUnorderedAccessView(1, buf->GetGPUVirtualAddress());
        l->Dispatch(1, 1, 1);
        uav_barrier(l, buf);
    }
    std::string verify() override
    {
        auto v = read_buffer(buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 8);
        uint64_t r;
        memcpy(&r, v.data(), 8);
        return r == ((63ull << 40) | 63) ? "" : "groupshared InterlockedMax gave " + std::to_string(r);
    }
};
SCENE(SharedAtomics64);
