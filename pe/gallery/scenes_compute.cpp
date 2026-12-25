/* Compute and GPU-driven work: dispatches, UAVs, ExecuteIndirect, mips, wave ops, queues, queries. */
#include "gallery.h"
#include <cmath>

static ID3D12PipelineState *quad_pso(ID3D12RootSignature *rs, const char *src, const char *ps,
                                     const std::function<void(D3D12_GRAPHICS_PIPELINE_STATE_DESC &)> &tweak = nullptr)
{
    auto d = pso_desc(rs, compile(src, "quad", "vs_6_0"), compile(src, ps, "ps_6_0"));
    if (tweak) tweak(d);
    return graphics_pso(d);
}

/* Shows one texture over the whole target with point sampling: root param 1 is its table. */
static const char *SHOW_SRC = R"HLSL(
Texture2D shown : register(t0);
SamplerState shown_s : register(s0);
float4 show(VOut i) : SV_Target { return float4(shown.Sample(shown_s, i.uv).rgb, 1); }
)HLSL";
#define SHOW_RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"

static std::string with_show(const char *rs, const char *src) { return std::string("#define RS \"") + rs + "\"\n" + SHOW_SRC + src; }

static void show(ID3D12GraphicsCommandList *l, const Target &t, ID3D12RootSignature *rs, ID3D12PipelineState *pso, View srv)
{
    l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
    viewport(l, t);
    l->SetGraphicsRootSignature(rs);
    l->SetPipelineState(pso);
    l->SetGraphicsRootDescriptorTable(1, srv.gpu);
    draw_quad(l, 0, quad(0, 0, 1, 1, 0));
}

static std::string COMPUTE_SRC = with_show(SHOW_RS, R"HLSL(
RWTexture2D<float4> image : register(u0);
RWStructuredBuffer<uint> counts : register(u1);
groupshared uint sum;
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (index == 0) sum = 0;
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(sum, index);
    InterlockedAdd(counts[0], 1);
    GroupMemoryBarrierWithGroupSync();
    if (index == 0) counts[1 + group.y * 8 + group.x] = sum;
    image[id.xy] = float4(id.x / 64.0, id.y / 64.0, 0.5, 1);
}
)HLSL");
#define CS_RS "DescriptorTable(UAV(u0)), UAV(u1)"

struct ComputeScene : Scene {
    ComputeScene()
        : Scene("compute", "compute",
                "An 8x8-group dispatch writing a gradient into a UAV texture, counting threads with InterlockedAdd and summing "
                "SV_GroupIndex in groupshared memory per group; the texture is then shown") {}
    ID3D12RootSignature *rs, *crs;
    ID3D12PipelineState *pso, *shower;
    ID3D12Resource *image, *counts;
    View uav, srv;
    std::string init() override
    {
        std::string csrc = std::string("#define RS \"" CS_RS "\"\n") + COMPUTE_SRC.substr(COMPUTE_SRC.find('\n') + 1);
        crs = root_signature(csrc.c_str());
        pso = compute_pso(crs, compile(csrc.c_str(), "cs", "cs_6_0"));
        rs = root_signature(COMPUTE_SRC.c_str());
        shower = quad_pso(rs, COMPUTE_SRC.c_str(), "show");
        if (!pso || !shower) return "pipeline";
        image = texture(tex_desc(COLOR_FORMAT, 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        counts = buffer(4 * 65, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        uav = alloc_view();
        uav_2d(image, uav);
        srv = alloc_view();
        srv_2d(image, srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        barrier(l, image, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        l->SetComputeRootSignature(crs);
        l->SetPipelineState(pso);
        l->SetComputeRootDescriptorTable(0, uav.gpu);
        l->SetComputeRootUnorderedAccessView(1, counts->GetGPUVirtualAddress());
        l->Dispatch(8, 8, 1);
        barrier(l, image, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        uav_barrier(l, counts);
        show(l, t, rs, shower, srv);
    }
    std::vector<Probe> probes() override { return {{0.25f, 0.75f, COL(64, 191, 128), 3, "thread (16, 48)'s colour"}}; }
    std::string verify() override
    {
        /* The count grows with every frame; the group sums are the same each time. */
        auto v = read_buffer(counts, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 4 * 65);
        uint32_t c[65];
        memcpy(c, v.data(), sizeof c);
        if (c[0] == 0 || c[0] % 4096) return "thread count " + std::to_string(c[0]) + " isn't a multiple of 4096";
        for (int i = 1; i < 65; i++)
            if (c[i] != 2016) return "group " + std::to_string(i - 1) + "'s groupshared sum is " + std::to_string(c[i]) + ", want 2016";
        return "";
    }
};
SCENE(ComputeScene);

static std::string UAVONLY_SRC = with_show(SHOW_RS ", DescriptorTable(UAV(u0))", R"HLSL(
RWTexture2D<uint> hits : register(u0);
void count(VOut i) { InterlockedAdd(hits[uint2(i.pos.xy)], 1); }
Texture2D<uint> counted : register(t0);
float4 heat(VOut i) : SV_Target
{
    uint n = counted.Load(int3(i.uv * 64, 0));
    return n == 0 ? float4(0, 0, 0, 1) : n == 1 ? float4(1, 0, 0, 1) : n == 2 ? float4(0, 1, 0, 1) : float4(1, 1, 1, 1);
}
)HLSL");

struct UavOnly : Scene {
    UavOnly()
        : Scene("UAV-only draws", "compute",
                "Draws with no render or depth target: the pixel shader counts its pixels into an R32_UINT UAV (a full quad, then the left "
                "half again), shown as red for 1 and green for 2 (Unreal culls distance-field shadow objects this way)") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *count, *heat;
    ID3D12Resource *hits;
    View uav, cpu_uav, srv;
    std::string init() override
    {
        rs = root_signature(UAVONLY_SRC.c_str());
        count = quad_pso(rs, UAVONLY_SRC.c_str(), "count", [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.NumRenderTargets = 0;
            d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
        });
        heat = quad_pso(rs, UAVONLY_SRC.c_str(), "heat");
        if (!count || !heat) return "pipeline";
        hits = texture(tex_desc(DXGI_FORMAT_R32_UINT, 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        uav = alloc_view();
        uav_2d(hits, uav);
        cpu_uav = alloc_cpu_view();
        uav_2d(hits, cpu_uav);
        srv = alloc_view();
        srv_2d(hits, srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float time) override
    {
        barrier(l, hits, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        UINT zero[4] = {};
        l->ClearUnorderedAccessViewUint(uav.gpu, cpu_uav.cpu, hits, zero, 0, nullptr);
        uav_barrier(l, hits);
        l->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
        viewport(l, 0, 0, 64, 64);
        l->SetGraphicsRootSignature(rs);
        l->SetGraphicsRootDescriptorTable(2, uav.gpu);
        l->SetPipelineState(count);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
        float w = 0.5f + 0.15f * sinf(time);
        draw_quad(l, 0, quad(0, 0, w, 1, 0));
        barrier(l, hits, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        show(l, t, rs, heat, srv);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.5f, COL(0, 255, 0), 1, "covered twice"}, {0.75f, 0.5f, COL(255, 0, 0), 1, "covered once"}};
    }
};
SCENE(UavOnly);

static std::string TYPED_SRC = with_show(SHOW_RS, R"HLSL(
RWTexture2D<float4> a : register(u0);
RWTexture2D<float4> b : register(u1);
RWTexture2D<float4> c : register(u2);
RWTexture2D<float4> out_ : register(u3);
[numthreads(16, 16, 1)]
void cs(uint3 id : SV_DispatchThreadID)
{
    a[id.xy] = a[id.xy] * 2;
    b[id.xy] = b[id.xy] * 2;
    c[id.xy] = c[id.xy] * 2;
    float4 v = id.x < 5 ? a[id.xy] : id.x < 11 ? b[id.xy] : c[id.xy];
    out_[id.xy] = float4(saturate(v.rgb), 1);
}
)HLSL");
#define TYPED_CS_RS "DescriptorTable(UAV(u0, numDescriptors=4))"

struct TypedUav : Scene {
    TypedUav()
        : Scene("typed UAV loads", "compute",
                "Read-modify-write through typed UAVs (TypedUAVLoadAdditionalFormats): RG16F (0.5, 0.25), R11G11B10F (0.25, 0.5, 1) and RGBA8 "
                "(0.25) are cleared with ClearUnorderedAccessViewFloat, doubled in a compute shader, and shown in three bands") {}
    ID3D12RootSignature *rs, *crs;
    ID3D12PipelineState *pso, *shower;
    ID3D12Resource *tex[4];
    View uavs, cpu[3], srv;
    DXGI_FORMAT formats[4] = {DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM};
    float clears[3][4] = {{0.5f, 0.25f, 0, 0}, {0.25f, 0.5f, 1, 0}, {0.25f, 0.25f, 0.25f, 1}};
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || !o.TypedUAVLoadAdditionalFormats) return "unsupported: TypedUAVLoadAdditionalFormats is false";
        std::string csrc = std::string("#define RS \"" TYPED_CS_RS "\"\n") + TYPED_SRC.substr(TYPED_SRC.find('\n') + 1);
        crs = root_signature(csrc.c_str());
        pso = compute_pso(crs, compile(csrc.c_str(), "cs", "cs_6_0"));
        rs = root_signature(TYPED_SRC.c_str());
        shower = quad_pso(rs, TYPED_SRC.c_str(), "show");
        if (!pso || !shower) return "pipeline";
        uavs = alloc_view(4);
        for (int i = 0; i < 4; i++) {
            tex[i] = texture(tex_desc(formats[i], 16, 16, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!tex[i]) return "texture";
            uav_2d(tex[i], view_at(uavs, i));
            if (i < 3) {
                cpu[i] = alloc_cpu_view();
                uav_2d(tex[i], cpu[i]);
            }
        }
        srv = alloc_view();
        srv_2d(tex[3], srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        for (int i = 0; i < 3; i++) l->ClearUnorderedAccessViewFloat(view_at(uavs, i).gpu, cpu[i].cpu, tex[i], clears[i], 0, nullptr);
        uav_barrier(l);
        l->SetComputeRootSignature(crs);
        l->SetPipelineState(pso);
        l->SetComputeRootDescriptorTable(0, uavs.gpu);
        l->Dispatch(1, 1, 1);
        barrier(l, tex[3], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        show(l, t, rs, shower, srv);
        barrier(l, tex[3], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    std::vector<Probe> probes() override
    {
        return {{0.1f, 0.5f, COL(255, 128, 0), 2, "RG16F doubled"},
                {0.5f, 0.5f, COL(128, 255, 255), 2, "R11G11B10F doubled"},
                {0.85f, 0.5f, COL(128, 128, 128), 2, "RGBA8 doubled"}};
    }
};
SCENE(TypedUav);

static const char *INDIRECT_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=4, b1), UAV(u0)"
cbuffer Cmd : register(b1) { float x0; float x1; uint color; uint pad; };
VOut vs(uint id : SV_VertexID)
{
    float2 c = float2(id & 1, id >> 1);
    VOut o;
    o.pos = float4(lerp(x0, x1, c.x) * 2 - 1, 1 - c.y * 2 * 0.5 - 0.25, 0.5, 1);
    o.color = float4(color & 255, (color >> 8) & 255, (color >> 16) & 255, 255) / 255;
    o.uv = c;
    return o;
}
float4 ps(VOut i) : SV_Target { return i.color; }
RWStructuredBuffer<uint> ran : register(u0);
[numthreads(64, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID) { InterlockedAdd(ran[0], 1); }
)HLSL";

struct ExecuteIndirect : Scene {
    ExecuteIndirect()
        : Scene("ExecuteIndirect", "compute",
                "A command signature of root constants + DrawInstanced, three commands with a GPU count buffer of 2 (so the third quad must "
                "not appear), and an indirect Dispatch of 3 groups counted in a UAV") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *draw, *dispatch;
    ID3D12CommandSignature *draw_sig, *dispatch_sig;
    ID3D12Resource *args, *count, *dispatch_args, *ran;
    std::string init() override
    {
        rs = root_signature(INDIRECT_SRC);
        draw = graphics_pso(pso_desc(rs, compile(INDIRECT_SRC, "vs", "vs_6_0"), compile(INDIRECT_SRC, "ps", "ps_6_0")));
        dispatch = compute_pso(rs, compile(INDIRECT_SRC, "cs", "cs_6_0"));
        if (!draw || !dispatch) return "pipeline";
        D3D12_INDIRECT_ARGUMENT_DESC a[2] = {};
        a[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        a[0].Constant = {0, 0, 4};
        a[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        D3D12_COMMAND_SIGNATURE_DESC sd = {32, 2, a, 0};
        if (FAILED(g.dev->CreateCommandSignature(&sd, rs, IID_ID3D12CommandSignature, (void **)&draw_sig))) return "draw command signature";
        D3D12_INDIRECT_ARGUMENT_DESC da = {D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH};
        D3D12_COMMAND_SIGNATURE_DESC dsd = {12, 1, &da, 0};
        if (FAILED(g.dev->CreateCommandSignature(&dsd, nullptr, IID_ID3D12CommandSignature, (void **)&dispatch_sig))) return "dispatch command signature";
        struct Cmd { float x0, x1; uint32_t color, pad; uint32_t verts, inst, first_vert, first_inst; } cmds[3] = {
            {0.0f, 0.3f, COL(255, 0, 0), 0, 4, 1, 0, 0},
            {0.35f, 0.65f, COL(0, 255, 0), 0, 4, 1, 0, 0},
            {0.7f, 1.0f, COL(0, 0, 255), 0, 4, 1, 0, 0},
        };
        args = upload(cmds, sizeof cmds);
        uint32_t two = 2;
        count = upload(&two, 4);
        uint32_t groups[3] = {3, 1, 1};
        dispatch_args = upload(groups, 12);
        ran = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(draw);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        l->ExecuteIndirect(draw_sig, 3, args, 0, count, 0);
        l->SetComputeRootSignature(rs);
        l->SetPipelineState(dispatch);
        l->SetComputeRootUnorderedAccessView(1, ran->GetGPUVirtualAddress());
        l->ExecuteIndirect(dispatch_sig, 1, dispatch_args, 0, nullptr, 0);
        uav_barrier(l, ran);
    }
    std::vector<Probe> probes() override
    {
        return {{0.15f, 0.5f, COL(255, 0, 0), 1, "command 1"}, {0.5f, 0.5f, COL(0, 255, 0), 1, "command 2"},
                {0.85f, 0.5f, COL(0, 0, 0), 1, "command 3, beyond the count buffer's 2"}};
    }
    std::string verify() override
    {
        auto v = read_buffer(ran, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 4);
        uint32_t n;
        memcpy(&n, v.data(), 4);
        return n && n % 192 == 0 ? "" : "the indirect dispatch ran " + std::to_string(n) + " threads in all, want a multiple of 192";
    }
};
SCENE(ExecuteIndirect);

static const char *INDIRECT_FETCH_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), RootConstants(num32BitConstants=1, b0)"
uint color : register(b0);
struct V { float4 pos : SV_Position; };
V vs(float2 p : POSITION) { V v; v.pos = float4(p.x / 32 - 1, 1 - p.y / 8, 0.5, 1); return v; }
float4 ps() : SV_Target { return float4(color & 255, color >> 8 & 255, color >> 16 & 255, 255) / 255; }
[maxvertexcount(3)] void gs(triangle V v[3], inout TriangleStream<V> s) { for (uint i = 0; i < 3; i++) s.Append(v[i]); }
struct C { float edge[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
C constants(InputPatch<V, 3> p) { C c; c.edge[0] = c.edge[1] = c.edge[2] = c.inside = 3; return c; }
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")] [outputcontrolpoints(3)] [patchconstantfunc("constants")]
V hs(InputPatch<V, 3> p, uint i : SV_OutputControlPointID) { return p[i]; }
[domain("tri")] V ds(C c, const OutputPatch<V, 3> p, float3 at : SV_DomainLocation)
{
    V v; v.pos = p[0].pos * at.x + p[1].pos * at.y + p[2].pos * at.z; return v;
}
)HLSL";

struct IndirectBuffers : Checks {
    IndirectBuffers()
        : Checks("ExecuteIndirect of buffers", "compute",
                 "Commands with their own vertex and index buffers; indirect and predicated draws through geometry shaders and tessellation") {}
    std::string run() override
    {
        ID3D12RootSignature *rs = root_signature(INDIRECT_FETCH_SRC);
        D3D12_INDIRECT_ARGUMENT_DESC a[4] = {};
        a[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        a[0].Constant = {0, 0, 1};
        a[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW;
        a[2].Type = D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW;
        a[3].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
        /* A constant, the views, and the draw, with 4 bytes of padding at the end. */
        struct Indexed { UINT color; UINT vb[4], ib[4]; D3D12_DRAW_INDEXED_ARGUMENTS draw; };
        struct Plain { UINT color; D3D12_DRAW_ARGUMENTS draw; };
        ID3D12CommandSignature *with_buffers = nullptr, *plain = nullptr;
        D3D12_COMMAND_SIGNATURE_DESC sd = {sizeof(Indexed), 4, a, 0};
        if (FAILED(g.dev->CreateCommandSignature(&sd, rs, IID_PPV_ARGS(&with_buffers)))) return "a signature with buffers";
        a[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        sd = {sizeof(Plain), 2, a, 0};
        if (FAILED(g.dev->CreateCommandSignature(&sd, rs, IID_PPV_ARGS(&plain)))) return "a signature";

        D3D12_INPUT_ELEMENT_DESC layout = {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
        Blob vs = compile(INDIRECT_FETCH_SRC, "vs", "vs_6_0"), ps = compile(INDIRECT_FETCH_SRC, "ps", "ps_6_0");
        Blob gs = compile(INDIRECT_FETCH_SRC, "gs", "gs_6_0"), hs = compile(INDIRECT_FETCH_SRC, "hs", "hs_6_0"), ds = compile(INDIRECT_FETCH_SRC, "ds", "ds_6_0");
        const char *kinds[] = {"a vertex shader", "a geometry shader", "tessellation"};
        ID3D12PipelineState *psos[3];
        for (int i = 0; i < 3; i++) {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, ps, COLOR_FORMAT, i == 2 ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
            d.InputLayout = {&layout, 1};
            d.DSVFormat = DXGI_FORMAT_UNKNOWN;
            d.DepthStencilState = {};
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            if (i == 1) d.GS = gs.code();
            if (i == 2) d.HS = hs.code(), d.DS = ds.code();
            psos[i] = graphics_pso(d);
            check(psos[i] != nullptr, std::string("a pipeline of ") + kinds[i], g.error);
            if (!psos[i]) return "";
        }
        /* Three columns 16 pixels wide, each a buffer of its own: two triangles by 16-bit indices, or 32-bit ones. */
        const uint32_t colors[3] = {COL(255, 0, 0), COL(0, 255, 0), COL(0, 0, 255)};
        const uint16_t short_indices[] = {9, 0, 1, 2, 2, 1, 3};
        const uint32_t long_indices[] = {0, 1, 2, 2, 1, 3};
        ID3D12Resource *ib16 = upload(short_indices, sizeof short_indices), *ib32 = upload(long_indices, sizeof long_indices);
        Indexed indexed[3];
        Plain draws[3];
        float lists[3][6][2];
        for (int i = 0; i < 3; i++) {
            float x = i * 20.0f + 2, corner[4][2] = {{x, 0}, {x + 16, 0}, {x, 16}, {x + 16, 16}};
            ID3D12Resource *vb = upload(corner, sizeof corner);
            bool wide = i == 1;
            ID3D12Resource *ib = wide ? ib32 : ib16;
            D3D12_VERTEX_BUFFER_VIEW vv = {vb->GetGPUVirtualAddress(), sizeof corner, 8};
            D3D12_INDEX_BUFFER_VIEW iv = {ib->GetGPUVirtualAddress(), wide ? (UINT)sizeof long_indices : (UINT)sizeof short_indices, wide ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT};
            indexed[i].color = colors[i];
            memcpy(indexed[i].vb, &vv, 16), memcpy(indexed[i].ib, &iv, 16);
            indexed[i].draw = {6, 1, wide ? 0u : 1u, 0, 0};
            draws[i] = {colors[i], {6, 1, (UINT)i * 6, 0}};
            for (int k = 0; k < 6; k++) memcpy(lists[i][k], corner[long_indices[k]], 8);
        }
        ID3D12Resource *commands = upload(indexed, sizeof indexed), *others = upload(draws, sizeof draws), *all = upload(lists, sizeof lists);
        const UINT two = 2;
        const UINT64 predicates[2] = {0, 1};
        ID3D12Resource *count = upload(&two, 4), *predicate = upload(predicates, sizeof predicates);
        for (int i = 0; i < 3; i++) {
            auto columns = [&](const std::string &what, uint32_t drawn, const std::function<void(ID3D12GraphicsCommandList *)> &fn) {
                ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 64, 16, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
                immediate([&](ID3D12GraphicsCommandList *l) {
                    D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
                    const float black[4] = {0, 0, 0, 1};
                    D3D12_VERTEX_BUFFER_VIEW v = {all->GetGPUVirtualAddress(), sizeof lists, 8};
                    g.dev->CreateRenderTargetView(rt, nullptr, rtv);
                    l->ClearRenderTargetView(rtv, black, 0, nullptr);
                    l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
                    viewport(l, 0, 0, 64, 16);
                    l->SetGraphicsRootSignature(rs);
                    l->SetPipelineState(psos[i]);
                    l->IASetPrimitiveTopology(i == 2 ? D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    l->IASetVertexBuffers(0, 1, &v);
                    fn(l);
                });
                auto px = read_texture(rt, D3D12_RESOURCE_STATE_RENDER_TARGET);
                for (int c = 0; c < 3; c++) {
                    uint32_t want = drawn >> c & 1 ? colors[c] : COL(0, 0, 0), bad = 0, got = 0;
                    for (int p = 0; p < 256; p++)
                        if (uint32_t at = px[(p / 16) * 64 + c * 20 + 2 + p % 16]; at != want) bad++, got = at;
                    char text[80];
                    snprintf(text, sizeof text, "%u pixels, like %08x, not %08x", bad, got, want);
                    check(!bad, what + " of " + kinds[i] + ", column " + std::to_string(c), text);
                }
            };
            columns("own buffers", 7, [&](ID3D12GraphicsCommandList *l) { l->ExecuteIndirect(with_buffers, 3, commands, 0, nullptr, 0); });
            columns("own buffers, counted", 3, [&](ID3D12GraphicsCommandList *l) { l->ExecuteIndirect(with_buffers, 3, commands, 0, count, 0); });
            columns("draws, counted", 3, [&](ID3D12GraphicsCommandList *l) { l->ExecuteIndirect(plain, 3, others, 0, count, 0); });
            columns("predicated draws", 5, [&](ID3D12GraphicsCommandList *l) {
                for (int c = 0; c < 3; c++) {
                    l->SetPredication(predicate, c == 1 ? 0 : 8, D3D12_PREDICATION_OP_EQUAL_ZERO);
                    l->SetGraphicsRoot32BitConstant(0, colors[c], 0);
                    l->DrawInstanced(6, 1, c * 6, 0);
                }
                l->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
            });
            /* The pipeline and buffers are the list's own again afterwards. */
            columns("a plain draw after", 6, [&](ID3D12GraphicsCommandList *l) {
                l->ExecuteIndirect(with_buffers, 1, commands, sizeof(Indexed), nullptr, 0);
                D3D12_VERTEX_BUFFER_VIEW v = {all->GetGPUVirtualAddress(), sizeof lists, 8};
                l->IASetVertexBuffers(0, 1, &v);
                l->SetGraphicsRoot32BitConstant(0, colors[2], 0);
                l->DrawInstanced(6, 1, 12, 0);
            });
        }
        return "";
    }
};
SCENE(IndirectBuffers);

static std::string MIPS_SRC = with_show(SHOW_RS, R"HLSL(
RWTexture2D<float4> dst : register(u0);
Texture2D<float4> src : register(t1);
cbuffer Level : register(b2) { uint level; };
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID)
{
    if (level == 0) {
        uint2 q = id.xy / 32;
        float4 colors[4] = { float4(1, 0, 0, 1), float4(0, 1, 0, 1), float4(0, 0, 1, 1), float4(1, 1, 1, 1) };
        dst[id.xy] = colors[q.y * 2 + q.x];
        return;
    }
    uint2 p = id.xy * 2;
    dst[id.xy] = (src[p] + src[p + uint2(1, 0)] + src[p + uint2(0, 1)] + src[p + uint2(1, 1)]) / 4;
}
Texture2D<float4> all : register(t2);
float4 mips(VOut i) : SV_Target
{
    // seven mips side by side, each in a 1/7-wide column
    uint m = min((uint)(i.uv.x * 7), 6);
    float2 uv = float2(frac(i.uv.x * 7), i.uv.y);
    return float4(all.SampleLevel(shown_s, uv, m).rgb, 1);
}
)HLSL");
#define MIPS_CS_RS "DescriptorTable(UAV(u0)), DescriptorTable(SRV(t1)), RootConstants(num32BitConstants=1, b2)"

struct MipChain : Scene {
    MipChain()
        : Scene("mip generation", "compute",
                "A compute shader fills mip 0 of a 64x64 texture with four colours, then builds mips 1-6 one dispatch at a time through "
                "per-mip UAVs and SRVs with barriers between; all seven mips shown left to right") {}
    ID3D12RootSignature *rs, *crs;
    ID3D12PipelineState *pso, *shower;
    ID3D12Resource *tex;
    View uavs, srvs, all;
    std::string init() override
    {
        std::string csrc = std::string("#define RS \"" MIPS_CS_RS "\"\n") + MIPS_SRC.substr(MIPS_SRC.find('\n') + 1);
        crs = root_signature(csrc.c_str());
        pso = compute_pso(crs, compile(csrc.c_str(), "cs", "cs_6_0"));
        std::string ssrc = std::string("#define RS \"RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t2)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)\"\n") +
                           MIPS_SRC.substr(MIPS_SRC.find('\n') + 1);
        rs = root_signature(ssrc.c_str());
        shower = quad_pso(rs, ssrc.c_str(), "mips");
        if (!pso || !shower) return "pipeline";
        tex = texture(tex_desc(COLOR_FORMAT, 64, 64, 7, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        uavs = alloc_view(7);
        srvs = alloc_view(7);
        for (UINT m = 0; m < 7; m++) {
            uav_2d(tex, view_at(uavs, m), DXGI_FORMAT_UNKNOWN, m);
            D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
            d.Format = COLOR_FORMAT;
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Texture2D = {m, 1, 0, 0};
            g.dev->CreateShaderResourceView(tex, &d, view_at(srvs, m).cpu);
        }
        all = alloc_view();
        srv_2d(tex, all);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        l->SetComputeRootSignature(crs);
        l->SetPipelineState(pso);
        for (UINT m = 0; m < 7; m++) {
            if (m > 0) barrier(l, tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, m - 1);
            l->SetComputeRootDescriptorTable(0, view_at(uavs, m).gpu);
            l->SetComputeRootDescriptorTable(1, view_at(srvs, m ? m - 1 : 0).gpu);
            l->SetComputeRoot32BitConstant(2, m, 0);
            UINT size = 64 >> m;
            l->Dispatch((size + 7) / 8, (size + 7) / 8, 1);
        }
        barrier(l, tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 6);
        for (UINT m = 0; m < 7; m++)
            barrier(l, tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, m);
        show(l, t, rs, shower, all);
        barrier(l, tex, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f / 7, 0.25f, COL(255, 0, 0), 1, "mip 0, top-left"},
                {1.25f / 7, 0.75f, COL(0, 0, 255), 1, "mip 1, bottom-left"},
                {6.5f / 7, 0.5f, COL(128, 128, 128), 2, "mip 6 (1x1): the average"}};
    }
};
SCENE(MipChain);

static const char *WAVE_SRC = R"HLSL(
#define RS "UAV(u0)"
RWStructuredBuffer<uint4> results : register(u0);
[numthreads(64, 1, 1)]
void cs(uint index : SV_GroupIndex)
{
    uint lanes = WaveGetLaneCount();
    uint sum = WaveActiveSum(1u);
    uint prefix = WavePrefixSum(1u);
    uint first = WaveReadLaneFirst(index);
    uint4 ballot = WaveActiveBallot(index % 2 == 0);
    uint quad_x = QuadReadAcrossX(index);
    results[index] = uint4(lanes, sum, prefix, first);
    results[64 + index] = uint4(quad_x, countbits(ballot.x) + countbits(ballot.y), WaveIsFirstLane() ? 1 : 0, WaveGetLaneIndex());
}
)HLSL";

struct WaveOps : Scene {
    WaveOps()
        : Scene("wave intrinsics", "compute",
                "One 64-thread group: WaveGetLaneCount, WaveActiveSum, WavePrefixSum, WaveReadLaneFirst, WaveActiveBallot, QuadReadAcrossX, "
                "WaveIsFirstLane and WaveGetLaneIndex, each checked on the CPU against the reported lane count (nothing to see: the result is the border)") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *results;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS1, o) || !o.WaveOps) return "unsupported: WaveOps is false";
        rs = root_signature(WAVE_SRC);
        pso = compute_pso(rs, compile(WAVE_SRC, "cs", "cs_6_0"));
        if (!pso) return "pipeline";
        results = buffer(128 * 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetComputeRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetComputeRootUnorderedAccessView(0, results->GetGPUVirtualAddress());
        l->Dispatch(1, 1, 1);
        uav_barrier(l, results);
    }
    std::string verify() override
    {
        auto v = read_buffer(results, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 128 * 16);
        uint32_t r[128][4];
        memcpy(r, v.data(), sizeof r);
        uint32_t lanes = r[0][0];
        if (lanes != 4 && lanes != 8 && lanes != 16 && lanes != 32 && lanes != 64 && lanes != 128) return "odd lane count " + std::to_string(lanes);
        for (uint32_t i = 0; i < 64; i++) {
            uint32_t lane = i % lanes, wave_first = i - lane;
            auto bad = [&](const char *what, uint32_t got, uint32_t want) {
                return std::string(what) + " at thread " + std::to_string(i) + ": " + std::to_string(got) + ", want " + std::to_string(want);
            };
            if (r[i][1] != std::min(lanes, 64u)) return bad("WaveActiveSum(1)", r[i][1], std::min(lanes, 64u));
            if (r[i][2] != lane) return bad("WavePrefixSum(1)", r[i][2], lane);
            if (r[i][3] != wave_first) return bad("WaveReadLaneFirst", r[i][3], wave_first);
            if (r[64 + i][0] != (i ^ 1)) return bad("QuadReadAcrossX", r[64 + i][0], i ^ 1);
            if (r[64 + i][1] != std::min(lanes, 64u) / 2) return bad("WaveActiveBallot bits", r[64 + i][1], std::min(lanes, 64u) / 2);
            if (r[64 + i][2] != (lane == 0)) return bad("WaveIsFirstLane", r[64 + i][2], lane == 0);
            if (r[64 + i][3] != lane) return bad("WaveGetLaneIndex", r[64 + i][3], lane);
        }
        return "";
    }
};
SCENE(WaveOps);

static std::string ASYNC_SRC = with_show(SHOW_RS ", SRV(t1)", R"HLSL(
RWTexture2D<float4> fill_target : register(u0);
[numthreads(8, 8, 1)]
void fill(uint3 id : SV_DispatchThreadID) { fill_target[id.xy] = float4(0, 1, 1, 1); }
StructuredBuffer<float4> copied : register(t1);
float4 both(VOut i) : SV_Target { return i.uv.x < 0.5 ? float4(shown.Sample(shown_s, i.uv).rgb, 1) : copied[0]; }
)HLSL");

struct AsyncQueues : Scene {
    AsyncQueues()
        : Scene("async queues", "compute",
                "A compute queue fills a texture (left) and a copy queue copies a colour into a buffer (right); the direct queue waits on "
                "both fences (ID3D12CommandQueue::Wait) before drawing them") {}
    ID3D12CommandQueue *compute, *copy;
    ID3D12CommandAllocator *ca, *xa;
    ID3D12GraphicsCommandList *cl, *xl;
    ID3D12Fence *fence;
    UINT64 value = 0;
    ID3D12RootSignature *rs, *crs;
    ID3D12PipelineState *fill, *both;
    ID3D12Resource *tex, *src, *dst;
    View uav, srv;
    std::string init() override
    {
        D3D12_COMMAND_QUEUE_DESC c = {D3D12_COMMAND_LIST_TYPE_COMPUTE}, x = {D3D12_COMMAND_LIST_TYPE_COPY};
        if (FAILED(g.dev->CreateCommandQueue(&c, IID_ID3D12CommandQueue, (void **)&compute)) ||
            FAILED(g.dev->CreateCommandQueue(&x, IID_ID3D12CommandQueue, (void **)&copy)))
            return "command queues";
        g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_ID3D12CommandAllocator, (void **)&ca);
        g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_ID3D12CommandAllocator, (void **)&xa);
        g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, ca, nullptr, IID_ID3D12GraphicsCommandList, (void **)&cl);
        g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, xa, nullptr, IID_ID3D12GraphicsCommandList, (void **)&xl);
        cl->Close();
        xl->Close();
        g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, (void **)&fence);
        std::string csrc = std::string("#define RS \"DescriptorTable(UAV(u0))\"\n") + ASYNC_SRC.substr(ASYNC_SRC.find('\n') + 1);
        crs = root_signature(csrc.c_str());
        fill = compute_pso(crs, compile(csrc.c_str(), "fill", "cs_6_0"));
        rs = root_signature(ASYNC_SRC.c_str());
        both = quad_pso(rs, ASYNC_SRC.c_str(), "both");
        if (!fill || !both) return "pipeline";
        tex = texture(tex_desc(COLOR_FORMAT, 32, 32, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COMMON);
        float orange[4] = {1, 0.5f, 0, 1};
        src = upload(orange, 16);
        dst = buffer(16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        uav = alloc_view();
        uav_2d(tex, uav);
        srv = alloc_view();
        srv_2d(tex, srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        /* Earlier frames finished (the gallery waits every frame), so the lists can be reused. */
        ca->Reset();
        cl->Reset(ca, nullptr);
        ID3D12DescriptorHeap *heaps[] = {g.views};
        cl->SetDescriptorHeaps(1, heaps);
        barrier(cl, tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cl->SetComputeRootSignature(crs);
        cl->SetPipelineState(fill);
        cl->SetComputeRootDescriptorTable(0, uav.gpu);
        cl->Dispatch(4, 4, 1);
        barrier(cl, tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        cl->Close();
        xa->Reset();
        xl->Reset(xa, nullptr);
        xl->CopyBufferRegion(dst, 0, src, 0, 16);
        xl->Close();
        ID3D12CommandList *c[] = {cl}, *x[] = {xl};
        compute->ExecuteCommandLists(1, c);
        compute->Signal(fence, ++value);
        g.queue->Wait(fence, value);
        copy->ExecuteCommandLists(1, x);
        copy->Signal(fence, ++value);
        g.queue->Wait(fence, value);
        /* The direct list runs after these waits: it's submitted once every scene is recorded. */
        barrier(l, tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        barrier(l, dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(both);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        l->SetGraphicsRootShaderResourceView(2, dst->GetGPUVirtualAddress());
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
        barrier(l, tex, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        barrier(l, dst, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.5f, COL(0, 255, 255), 1, "filled on the compute queue"}, {0.75f, 0.5f, COL(255, 128, 0), 2, "copied on the copy queue"}};
    }
};
SCENE(AsyncQueues);

static const char *QUERY_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
)HLSL";

struct Queries : Scene {
    Queries()
        : Scene("queries + predication", "compute",
                "Occlusion queries around a hidden quad and a visible one, resolved to a buffer; SetPredication then skips a red quad "
                "(predicate: the hidden one's 0) and draws a green one; timestamps around it all must increase") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso, *nocolor;
    ID3D12QueryHeap *occl, *times;
    ID3D12Resource *resolved;
    std::string init() override
    {
        rs = root_signature(QUERY_SRC);
        auto depth = [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.DSVFormat = DEPTH_FORMAT;
            d.DepthStencilState.DepthEnable = TRUE;
        };
        pso = quad_pso(rs, QUERY_SRC, "color_ps", depth);
        nocolor = quad_pso(rs, QUERY_SRC, "color_ps", [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            depth(d);
            d.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
        });
        if (!pso || !nocolor) return "pipeline";
        D3D12_QUERY_HEAP_DESC o = {D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2}, t = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2};
        if (FAILED(g.dev->CreateQueryHeap(&o, IID_ID3D12QueryHeap, (void **)&occl))) return "occlusion query heap";
        if (FAILED(g.dev->CreateQueryHeap(&t, IID_ID3D12QueryHeap, (void **)&times))) return "timestamp query heap";
        resolved = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->EndQuery(times, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(nocolor);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0, 0.1f));
        l->SetPipelineState(pso);
        l->BeginQuery(occl, D3D12_QUERY_TYPE_OCCLUSION, 0);
        draw_quad(l, 0, quad(0.25f, 0.25f, 0.75f, 0.75f, COL(255, 0, 255), 0.5f));
        l->EndQuery(occl, D3D12_QUERY_TYPE_OCCLUSION, 0);
        l->BeginQuery(occl, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1);
        draw_quad(l, 0, quad(0.25f, 0.25f, 0.75f, 0.75f, COL(80, 80, 80), 0.05f));
        l->EndQuery(occl, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1);
        l->ResolveQueryData(occl, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, resolved, 0);
        l->ResolveQueryData(occl, D3D12_QUERY_TYPE_BINARY_OCCLUSION, 1, 1, resolved, 8);
        l->EndQuery(times, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        l->ResolveQueryData(times, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, resolved, 16);
        barrier(l, resolved, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PREDICATION);
        l->SetPipelineState(pso);
        l->SetPredication(resolved, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        draw_quad(l, 0, quad(0, 0, 0.5f, 1, COL(255, 0, 0), 0.01f));
        l->SetPredication(resolved, 8, D3D12_PREDICATION_OP_EQUAL_ZERO);
        draw_quad(l, 0, quad(0.5f, 0, 1, 1, COL(0, 255, 0), 0.01f));
        l->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        barrier(l, resolved, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    std::vector<Probe> probes() override
    {
        return {{0.1f, 0.1f, COL(0, 0, 0), 1, "red quad skipped (hidden quad's query is 0)"},
                {0.9f, 0.1f, COL(0, 255, 0), 1, "green quad drawn (visible quad's query is 1)"},
                {0.4f, 0.5f, COL(80, 80, 80), 1, "visible quad"}};
    }
    std::string verify() override
    {
        auto v = read_buffer(resolved, D3D12_RESOURCE_STATE_COPY_DEST, 32);
        uint64_t q[4];
        memcpy(q, v.data(), 32);
        if (q[0] != 0) return "hidden quad's occlusion query is " + std::to_string(q[0]) + ", want 0";
        if (q[1] != 1) return "visible quad's binary occlusion query is " + std::to_string(q[1]) + ", want 1";
        UINT64 freq = 0;
        g.queue->GetTimestampFrequency(&freq);
        if (!freq) return "GetTimestampFrequency is 0";
        if (q[3] <= q[2]) return "timestamps don't increase: " + std::to_string(q[2]) + " then " + std::to_string(q[3]);
        return "";
    }
};
SCENE(Queries);
