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

/* A pipeline of a mesh shader and maybe an amplification shader, drawing to the scene's colour. */
static ID3D12PipelineState *mesh_pso(ID3D12RootSignature *rs, const Blob &as, const Blob &ms, const Blob &ps)
{
    D3D12_RT_FORMAT_ARRAY rt = {{COLOR_FORMAT}, 1};
    D3D12_RASTERIZER_DESC rast = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE, FALSE, 0, 0, 0, TRUE};
    struct {
        Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature *> rs;
        Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_SHADER_BYTECODE> as;
        Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_SHADER_BYTECODE> ms;
        Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
        Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> rt;
        Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> rast;
    } stream = {{D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, rs}, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, as.code()},
                {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms.code()}, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps.code()},
                {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, rt}, {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, rast}};
    ID3D12Device2 *dev2 = nullptr;
    if (FAILED(g.dev->QueryInterface(IID_ID3D12Device2, (void **)&dev2))) return nullptr;
    D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof stream, &stream};
    ID3D12PipelineState *pso = nullptr;
    HRESULT hr = dev2->CreatePipelineState(&sd, IID_ID3D12PipelineState, (void **)&pso);
    dev2->Release();
    return SUCCEEDED(hr) ? pso : nullptr;
}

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
        pso = mesh_pso(rs, {}, ms, ps);
        return pso ? "" : "CreatePipelineState";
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

static const char *AMPLIFY_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0)"
cbuffer C : register(b0) { float2 origin; uint count; uint first; float4 unused; };
StructuredBuffer<float4> colors : register(t0);
struct Payload { float2 at[4]; uint color[4]; };
groupshared Payload payload;
struct MOut { float4 pos : SV_Position; float2 uv : UV; };
struct Prim { nointerpolation float4 color : COLOR; uint id : SV_PrimitiveID; bool cull : SV_CullPrimitive; };

// Two threads each fill half the payload, then launch `count` mesh groups.
[numthreads(2, 1, 1)]
void as(uint t : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    for (uint i = t * 2; i < t * 2 + 2; i++) {
        payload.at[i] = origin + float2(i * 0.125, group.x * 0.125);
        payload.color[i] = first + i;
    }
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(count, 1, 1, payload);
}
// A small square of two triangles; the third triangle covers a lot and is culled.
void square(uint t, float2 at, float4 color, inout MOut v, inout uint3 tri, inout Prim prim)
{
    float2 uv = float2(t & 1, (t >> 1) & 1);
    float2 p = at + uv * 0.1;
    v.pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0.5, 1);
    if (t == 3) v.pos = float4(at.x * 2 - 1 + 0.2, 1 - at.y * 2 - 0.2, 0.5, 1);
    v.uv = uv;
    tri = t == 0 ? uint3(0, 1, 2) : t == 1 ? uint3(1, 3, 2) : uint3(4, 5, 6);
    prim.color = t == 2 ? float4(1, 1, 1, 1) : color;
    prim.id = 40 + t;
    prim.cull = t == 2;
}
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms(uint t : SV_GroupThreadID, uint group : SV_GroupID, in payload Payload p, out vertices MOut verts[7], out indices uint3 tris[3],
        out primitives Prim prims[3])
{
    SetMeshOutputCounts(7, 3);
    MOut v; uint3 tri; Prim prim;
    square(t, p.at[group], colors[p.color[group]], v, tri, prim);
    verts[t] = v;
    if (t < 3) {
        tris[t] = tri;
        prims[t] = prim;
        MOut big; big.pos = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); big.uv = 0;
        verts[4 + t] = big;
    }
}
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void alone(uint t : SV_GroupThreadID, uint group : SV_GroupID, out vertices MOut verts[4], out indices uint3 tris[2], out primitives Prim prims[2])
{
    SetMeshOutputCounts(4, 2);
    MOut v; uint3 tri; Prim prim;
    square(t, origin + float2(group * 0.125, 0), colors[first + group], v, tri, prim);
    verts[t] = v;
    if (t < 2) { tris[t] = tri; prims[t] = prim; }
}
float4 ps(MOut i, nointerpolation float4 color : COLOR, uint id : SV_PrimitiveID) : SV_Target
{
    return id == 40 || id == 41 ? color : float4(0.5, 0.5, 0.5, 1);
}
)HLSL";

struct AmplificationShaders : Scene {
    AmplificationShaders()
        : Scene("amplification shaders", "advanced",
                "An amplification shader launching mesh groups that read its payload, per-primitive colours, IDs and culling; then "
                "ExecuteIndirect of DispatchMesh with root constants per command and a GPU count of 2 of 3, with and without amplification") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *amplified, *alone;
    ID3D12CommandSignature *sig;
    ID3D12Resource *args, *count, *colors;
    struct Cmd { float x, y; uint32_t count, first; float unused[4]; uint32_t groups[3], pad; };
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS7, o) || o.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED)
            return "unsupported: MeshShaderTier is 0";
        rs = root_signature(AMPLIFY_SRC);
        Blob as = compile(AMPLIFY_SRC, "as", "as_6_5"), ms = compile(AMPLIFY_SRC, "ms", "ms_6_5"), one = compile(AMPLIFY_SRC, "alone", "ms_6_5"),
             ps = compile(AMPLIFY_SRC, "ps", "ps_6_5");
        if (!rs || !as.ok() || !ms.ok() || !one.ok() || !ps.ok()) return "shaders: " + g.error;
        amplified = mesh_pso(rs, as, ms, ps);
        alone = mesh_pso(rs, {}, one, ps);
        if (!amplified || !alone) return "CreatePipelineState";
        float c[8][4];
        for (int i = 0; i < 8; i++)
            for (int k = 0; k < 4; k++) c[i][k] = k == 3 ? 1.0f : float(((i + 1) >> k) & 1);
        colors = upload(c, sizeof c);
        D3D12_INDIRECT_ARGUMENT_DESC a[2] = {};
        a[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        a[0].Constant = {0, 0, 8};
        a[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        D3D12_COMMAND_SIGNATURE_DESC sd = {sizeof(Cmd), 2, a, 0};
        if (FAILED(g.dev->CreateCommandSignature(&sd, rs, IID_ID3D12CommandSignature, (void **)&sig))) return "command signature";
        Cmd cmds[6] = {{0.0f, 0.375f, 1, 0, {}, {1, 1, 1}}, {0.5f, 0.375f, 2, 1, {}, {1, 1, 1}}, {0.0f, 0.5f, 4, 0, {}, {1, 1, 1}},
                       {0.0f, 0.75f, 0, 2, {}, {2, 1, 1}}, {0.5f, 0.75f, 0, 5, {}, {1, 1, 1}}, {0.0f, 0.875f, 0, 0, {}, {4, 1, 1}}};
        args = upload(cmds, sizeof cmds);
        uint32_t two = 2;
        count = upload(&two, 4);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        ID3D12GraphicsCommandList6 *l6 = nullptr;
        if (FAILED(l->QueryInterface(IID_ID3D12GraphicsCommandList6, (void **)&l6))) return;
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(amplified);
        l->SetGraphicsRootShaderResourceView(1, colors->GetGPUVirtualAddress());
        Cmd direct = {0, 0, 4, 0};
        l->SetGraphicsRoot32BitConstants(0, 8, &direct, 0);
        l6->DispatchMesh(2, 1, 1);
        direct = {0.5f, 0, 0, 0}; /* the amplification shader may launch nothing */
        l->SetGraphicsRoot32BitConstants(0, 8, &direct, 0);
        l6->DispatchMesh(1, 1, 1);
        l->ExecuteIndirect(sig, 3, args, 0, count, 0);
        l->SetPipelineState(alone);
        l->ExecuteIndirect(sig, 3, args, 3 * sizeof(Cmd), count, 0);
        l6->Release();
    }
    std::vector<Probe> probes() override
    {
        const uint32_t black = COL(0, 0, 0), c[] = {COL(255, 0, 0), COL(0, 255, 0), COL(255, 255, 0), COL(0, 0, 255), COL(255, 0, 255), COL(0, 255, 255)};
        const float m = 0.03f;
        return {{m, m, c[0], 1, "payload entry 0"}, {0.125f + m, m, c[1], 1, "payload entry 1"}, {0.375f + m, m, c[3], 1, "payload entry 3"},
                {0.375f + 0.08f, 0.08f, c[3], 1, "its second triangle"}, {0.25f + m, 0.125f + m, c[2], 1, "the second amplification group"},
                {0.5f + m, m, black, 1, "no mesh groups launched"}, {m, 0.375f + m, c[0], 1, "indirect command 0"},
                {0.125f + m, 0.375f + m, black, 1, "command 0 launches one"}, {0.625f + m, 0.375f + m, c[2], 1, "indirect command 1"},
                {m, 0.5f + m, black, 1, "past the count"}, {m, 0.75f + m, c[2], 1, "mesh only, group 0"},
                {0.125f + m, 0.75f + m, c[3], 1, "mesh only, group 1"}, {0.5f + m, 0.75f + m, c[5], 1, "mesh only, command 1"},
                {m, 0.875f + m, black, 1, "mesh only, past the count"}};
    }
};
SCENE(AmplificationShaders);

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

struct SamplerFeedback : FeatureReport {
    SamplerFeedback()
        : FeatureReport("sampler feedback", "WriteSamplerFeedback into a MinMip feedback map (SamplerFeedbackTier)", [] {
              D3D12_FEATURE_DATA_D3D12_OPTIONS7 o = {};
              return feature(D3D12_FEATURE_D3D12_OPTIONS7, o) && o.SamplerFeedbackTier != D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED ? "" : "SamplerFeedbackTier is 0";
          }) {}
};
SCENE(SamplerFeedback);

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

static const char *VIEWS_SRC = R"HLSL(
#define RS "RootFlags(0)"
struct V { float4 p : SV_Position; nointerpolation uint view : VIEW; };
V vs(uint id : SV_VertexID, uint view : SV_ViewID)
{
    V v;
    v.p = float4((((id & 1) * 2) + view) * 0.5 - 1, (id >> 1 & 1) * 4.0 - 1, 0.5, 1);
    v.view = view;
    return v;
}
V plain(uint id : SV_VertexID)
{
    V v;
    v.p = float4((id & 1) * 4.0 - 1, (id >> 1 & 1) * 4.0 - 1, 0.5, 1);
    v.view = 0;
    return v;
}
[maxvertexcount(3)] void gs(triangle V i[3], uint view : SV_ViewID, inout TriangleStream<V> o)
{
    for (int n = 0; n < 3; n++) { V v = i[n]; v.view = view; o.Append(v); }
}
[numthreads(1, 1, 1)][outputtopology("triangle")]
void ms(uint view : SV_ViewID, out vertices V v[3], out indices uint3 t[1])
{
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) { v[i].p = float4((i & 1) * 4.0 - 1, (i >> 1) * 4.0 - 1, 0.5, 1); v[i].view = view; }
    t[0] = uint3(0, 1, 2);
}
/* Which view the earlier shader saw, and which this one sees. */
float4 ps(V v, uint view : SV_ViewID) : SV_Target { return float4((v.view + 1) * 20 / 255.0, (view + 1) * 20 / 255.0, 0, 1); }
float4 unaware(V v) : SV_Target { return float4(20 / 255.0, 20 / 255.0, 0, 1); }
)HLSL";

/* Three views, drawn to slices 0, 1 and 3 of an array, the second through another viewport. */
struct ViewInstancing : Checks {
    ViewInstancing() : Checks("view instancing", "advanced", "SV_ViewID, viewport and array offsets, masks; vertex, geometry and mesh shaders, indexed and indirect draws") {}

    ID3D12PipelineState *pipeline(ID3D12RootSignature *rs, const Blob &vs, const Blob &gs, const Blob &ms, const Blob &ps, UINT views, bool masked)
    {
        static const D3D12_VIEW_INSTANCE_LOCATION where[3] = {{0, 0}, {1, 1}, {0, 3}};
        D3D12_VIEW_INSTANCING_DESC v = {views, where, masked ? D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING : D3D12_VIEW_INSTANCING_FLAG_NONE};
        D3D12_RASTERIZER_DESC rast = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE, FALSE, 0, 0, 0, TRUE};
        D3D12_DEPTH_STENCIL_DESC ds = {};
        struct {
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature *> rs;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, D3D12_SHADER_BYTECODE> vs;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, D3D12_SHADER_BYTECODE> gs;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_SHADER_BYTECODE> ms;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, D3D12_VIEW_INSTANCING_DESC> views;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE> type;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> rt;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, D3D12_DEPTH_STENCIL_DESC> ds;
            Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> rast;
        } stream = {};
        stream.rs.value = rs;
        stream.vs.value = vs.code();
        stream.gs.value = gs.code();
        stream.ms.value = ms.code();
        stream.ps.value = ps.code();
        stream.views.value = v;
        stream.type.value = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        stream.rt.value = {{COLOR_FORMAT}, 1};
        stream.ds.value = ds;
        stream.rast.value = rast;
        ID3D12Device2 *dev2 = as<ID3D12Device2>(g.dev);
        D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof stream, &stream};
        ID3D12PipelineState *pso = nullptr;
        if (dev2) dev2->CreatePipelineState(&sd, IID_ID3D12PipelineState, (void **)&pso);
        return pso;
    }

    enum How { Draw, Indexed, Indirect, Mesh };

    /* Draws, then says for each slice's two halves what they hold: "view.view" as the shaders saw it, "-" for nothing. */
    std::string drawn(ID3D12RootSignature *rs, ID3D12PipelineState *pso, How how, int mask)
    {
        ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 8, 8, 1, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        ID3D12Resource *back = buffer(256 * 8 * 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        const uint32_t indices[3] = {0, 1, 2}, args[4] = {3, 1, 0, 0};
        ID3D12Resource *ib = upload(indices, sizeof indices), *ab = upload(args, sizeof args);
        D3D12_INDIRECT_ARGUMENT_DESC a = {D3D12_INDIRECT_ARGUMENT_TYPE_DRAW};
        D3D12_COMMAND_SIGNATURE_DESC cd = {16, 1, &a};
        ID3D12CommandSignature *sig = nullptr;
        g.dev->CreateCommandSignature(&cd, nullptr, IID_ID3D12CommandSignature, (void **)&sig);
        immediate([&](ID3D12GraphicsCommandList *l) {
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
            D3D12_RENDER_TARGET_VIEW_DESC vd = {COLOR_FORMAT, D3D12_RTV_DIMENSION_TEXTURE2DARRAY};
            vd.Texture2DArray.ArraySize = 4;
            g.dev->CreateRenderTargetView(rt, &vd, rtv);
            const float none[4] = {};
            l->ClearRenderTargetView(rtv, none, 0, nullptr);
            l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            /* The second viewport is the left half. */
            D3D12_VIEWPORT vps[2] = {{0, 0, 8, 8, 0, 1}, {0, 0, 4, 8, 0, 1}};
            D3D12_RECT rects[2] = {{0, 0, 8, 8}, {0, 0, 4, 8}};
            l->RSSetViewports(2, vps);
            l->RSSetScissorRects(2, rects);
            l->SetGraphicsRootSignature(rs);
            l->SetPipelineState(pso);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ID3D12GraphicsCommandList1 *l1 = as<ID3D12GraphicsCommandList1>(l);
            if (mask >= 0) l1->SetViewInstanceMask(mask);
            D3D12_INDEX_BUFFER_VIEW iv = {ib->GetGPUVirtualAddress(), sizeof indices, DXGI_FORMAT_R32_UINT};
            l->IASetIndexBuffer(&iv);
            if (how == Draw) l->DrawInstanced(3, 1, 0, 0);
            if (how == Indexed) l->DrawIndexedInstanced(3, 1, 0, 0, 0);
            if (how == Indirect) l->ExecuteIndirect(sig, 1, ab, 0, nullptr, 0);
            if (how == Mesh) as<ID3D12GraphicsCommandList6>(l)->DispatchMesh(1, 1, 1);
            barrier(l, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (UINT i = 0; i < 4; i++) {
                D3D12_TEXTURE_COPY_LOCATION to = {back, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}, from = {rt, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                to.PlacedFootprint.Offset = 256 * 8 * i;
                to.PlacedFootprint.Footprint = {COLOR_FORMAT, 8, 8, 1, 256};
                from.SubresourceIndex = i;
                l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            }
        });
        uint8_t *p = nullptr;
        if (FAILED(back->Map(0, nullptr, (void **)&p))) return "no memory";
        std::string s;
        for (int i = 0; i < 4; i++) {
            s += i ? " " : "";
            for (int x : {1, 6}) {
                const uint8_t *at = p + 256 * 8 * i + 256 * 6 + 4 * x;
                s += at[3] ? std::to_string(at[0] / 20 - 1) + std::to_string(at[1] / 20 - 1) : std::string("-");
                if (x == 1) s += "|";
            }
        }
        back->Unmap(0, nullptr);
        return s;
    }

    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS3 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS3, o) || !o.ViewInstancingTier) return "unsupported: ViewInstancingTier is 0";
        ID3D12RootSignature *rs = root_signature(VIEWS_SRC);
        Blob vs = compile(VIEWS_SRC, "plain", "vs_6_1"), aware = compile(VIEWS_SRC, "vs", "vs_6_1"), gs = compile(VIEWS_SRC, "gs", "gs_6_1");
        Blob ps = compile(VIEWS_SRC, "ps", "ps_6_1"), unaware = compile(VIEWS_SRC, "unaware", "ps_6_1"), ms = compile(VIEWS_SRC, "ms", "ms_6_5");
        struct Case {
            const char *what;
            const Blob &vs, &gs, &ms, &ps;
            UINT views;
            int mask; /* -1: the pipeline has no masking; -2: it has, and nothing set one */
            How how;
            const char *want;
        };
        const Blob no;
        const Case cases[] = {
            {"SV_ViewID in the pixel shader", vs, no, no, ps, 3, -1, Draw, "00|00 01|- -|- 02|02"},
            {"without view instancing", vs, no, no, ps, 0, -1, Draw, "00|00 -|- -|- -|-"},
            {"shaders that don't ask", vs, no, no, unaware, 3, -1, Draw, "00|00 00|- -|- 00|00"},
            {"indexed", vs, no, no, ps, 3, -1, Indexed, "00|00 01|- -|- 02|02"},
            {"indirect", vs, no, no, ps, 3, -1, Indirect, "00|00 01|- -|- 02|02"},
            {"masked", vs, no, no, ps, 3, 5, Draw, "00|00 -|- -|- 02|02"},
            {"masked with no mask set", vs, no, no, ps, 3, -2, Draw, "-|- -|- -|- -|-"},
            {"in a geometry shader", vs, gs, no, ps, 3, -1, Draw, "00|00 11|- -|- 22|22"},
            {"in a mesh shader", no, no, ms, ps, 3, -1, Mesh, "00|00 11|- -|- 22|22"},
        };
        for (const Case &c : cases) {
            g.error.clear();
            ID3D12PipelineState *pso = pipeline(rs, c.vs, c.gs, c.ms, c.ps, c.views, c.mask != -1);
            check(pso != nullptr, std::string("a pipeline, ") + c.what, g.error);
            if (!pso) continue;
            std::string got = drawn(rs, pso, c.how, c.mask);
            check(got == c.want, c.what, got + ", not " + c.want);
        }
        ID3D12PipelineState *pso = pipeline(rs, aware, no, no, ps, 3, false);
        check(pso != nullptr, "a pipeline, in the vertex shader", g.error);
        if (pso) {
            /* It moves each view's triangle right by a quarter of the viewport. */
            std::string got = drawn(rs, pso, Draw, -1);
            check(got == "00|- 11|- -|- -|22", "in the vertex shader", got);
        }
        return "";
    }
};
SCENE(ViewInstancing);
