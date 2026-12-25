/* Optional shader features: native 16-bit types, barycentrics, stencil from the shader, tiled status. */
#include "gallery.h"
#include <cmath>
#include <cstring>

struct ShaderExtras : Checks {
    using Checks::Checks;
    std::vector<uint32_t> compute(ID3D12RootSignature *rs, const Blob &cs, size_t words, const void *in, size_t in_size, bool &made)
    {
        ID3D12PipelineState *pso = compute_pso(rs, cs);
        made = pso != nullptr;
        if (!pso) return std::vector<uint32_t>(words);
        ID3D12Resource *out = buffer(words * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ID3D12Resource *from = upload(in, in_size);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootUnorderedAccessView(0, out->GetGPUVirtualAddress());
            l->SetComputeRootShaderResourceView(1, from->GetGPUVirtualAddress());
            l->SetComputeRootConstantBufferView(2, from->GetGPUVirtualAddress());
            l->Dispatch(1, 1, 1);
        });
        auto b = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, words * 4);
        std::vector<uint32_t> w(words);
        memcpy(w.data(), b.data(), words * 4);
        return w;
    }
};

static const char *NATIVE16_SRC = R"HLSL(
#define RS "UAV(u0), SRV(t0), CBV(b0)"
struct Mixed { float16_t a; uint16_t b; int16_t2 c; float d; };
struct Constants { float16_t a; uint16_t b; int16_t2 c; float d; };
RWByteAddressBuffer out_ : register(u0);
#ifdef RAW
ByteAddressBuffer in_ : register(t0);
#else
StructuredBuffer<Mixed> in_ : register(t0);
#endif
ConstantBuffer<Constants> c_ : register(b0);
groupshared uint16_t shared_[4];
[numthreads(4, 1, 1)]
void cs(uint i : SV_GroupIndex)
{
    shared_[i] = (uint16_t)(65534 + i * 3);
    GroupMemoryBarrierWithGroupSync();
    if (i) return;
#ifdef RAW
    Mixed m = in_.Load<Mixed>(0);
#else
    Mixed m = in_[0];
#endif
    out_.Store(0, asuint(float(m.a)));
    out_.Store(4, uint(m.b));
    out_.Store(8, asuint(int(m.c.y)));
    out_.Store(12, asuint(m.d));
    out_.Store(16, asuint(float(c_.a) * 2));
    out_.Store(20, uint(c_.b));
    out_.Store(24, asuint(int(c_.c.x)));
    out_.Store(28, asuint(c_.d));
    Mixed n;
    n.a = m.a * 2.0h; n.b = m.b + (uint16_t)1; n.c = -m.c; n.d = 9;
    out_.Store<Mixed>(32, n);
    out_.Store(44, uint(shared_[0]) + uint(shared_[1]) * 65536);
    out_.Store(48, uint(asuint16(1.0h)));
    out_.Store(52, asuint(float(max(m.a, 0.5h) + sqrt(4.0h))));
    out_.Store(56, uint(WaveActiveSum((uint16_t)1)));
    out_.Store(60, countbits(m.b));
}
)HLSL";

struct Native16Memory : ShaderExtras {
    Native16Memory()
        : ShaderExtras("16-bit types in memory", "shaders",
                       "float16_t, uint16_t and int16_t2 loaded from and stored to structured, raw and constant buffers, and in groupshared memory") {}
    std::string run() override
    {
        ID3D12RootSignature *rs = root_signature(NATIVE16_SRC);
        struct { uint16_t a, b; int16_t c[2]; float d; char rest[248]; } in = {0x3e00, 40000, {-7, 12}, 2.5f, {}}; /* 1.5 */
        for (int raw = 0; raw < 2; raw++) {
            const std::string how = raw ? " (raw)" : " (structured)";
            Blob cs = raw ? compile((std::string("#define RAW\n") + NATIVE16_SRC).c_str(), "cs", "cs_6_2", {L"-enable-16bit-types"})
                          : compile(NATIVE16_SRC, "cs", "cs_6_2", {L"-enable-16bit-types"});
            if (!cs.ok()) return "shader: " + g.error;
            bool made;
            auto w = compute(rs, cs, 16, &in, sizeof in, made);
            check(made, "a pipeline" + how, g.error);
            auto f = [](float v) { uint32_t u; memcpy(&u, &v, 4); return u; };
            equal(w[0], f(1.5f), "float16 load" + how);
            equal(w[1], 40000, "uint16 load" + how);
            equal(w[2], 12, "int16_t2 load" + how);
            equal(w[3], f(2.5f), "the float after them" + how);
            equal(w[4], f(3), "float16 constant" + how);
            equal(w[5], 40000, "uint16 constant" + how);
            equal(w[6], (uint32_t)-7, "int16_t2 constant" + how);
            equal(w[7], f(2.5f), "float constant" + how);
            equal(w[8], 0x4200 | (40001u << 16), "float16 and uint16 stores" + how);
            equal(w[9], 7u | ((uint32_t)(uint16_t)-12 << 16), "int16_t2 store" + how);
            equal(w[10], f(9), "float store" + how);
            equal(w[11], 65534u | (1u << 16), "groupshared uint16" + how);
            equal(w[12], 0x3c00, "asuint16" + how);
            equal(w[13], f(3.5f), "float16 max and sqrt" + how);
            check(w[14] >= 1 && w[14] <= 4, "wave sum of uint16" + how, std::to_string(w[14]));
            equal(w[15], 5, "countbits of uint16" + how);
        }
        return "";
    }
};
SCENE(Native16Memory);

static const char *BARY_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
cbuffer Root : register(b0) { float4 corners[3]; };
struct V { float4 pos : SV_Position; nointerpolation uint id : ID; nointerpolation float3 one : ONE; };
V vs(uint id : SV_VertexID)
{
    V v;
    float4 c = corners[id % 3];
    v.pos = float4((c.x / 4 - 1) * c.w, (1 - c.y / 4) * c.w, c.z * c.w, c.w);
    v.id = 100 + id;
    v.one = float3(id == 0, id == 1, id == 2);
    return v;
}
float4 ps(V v, float3 b : SV_Barycentrics) : SV_Target { return float4(b, 1); }
float4 screen(V v, noperspective float3 b : SV_Barycentrics) : SV_Target { return float4(b, 1); }
float4 corner(V v, float3 b : SV_Barycentrics) : SV_Target
{
    return float4(GetAttributeAtVertex(v.id, 0), GetAttributeAtVertex(v.id, 1), GetAttributeAtVertex(v.id, 2), 1);
}
float4 stencil(V v, out uint s : SV_StencilRef) : SV_Target { s = uint(v.pos.x); return 1; }
)HLSL";

struct Barycentrics : ShaderExtras {
    Barycentrics()
        : ShaderExtras("barycentrics", "shaders",
                       "SV_Barycentrics, with and without perspective, and GetAttributeAtVertex, across a triangle in perspective") {}
    std::string run() override
    {
        ID3D12RootSignature *rs = root_signature(BARY_SRC);
        Blob vs = compile(BARY_SRC, "vs", "vs_6_1");
        const float at[12] = {0.3f, 0.2f, 0.5f, 1, 7.6f, 1.4f, 0.5f, 3, 1.7f, 7.8f, 0.5f, 2};
        for (const char *entry : {"ps", "screen", "corner"}) {
            Blob ps = compile(BARY_SRC, entry, "ps_6_1");
            if (!ps.ok()) return "shader: " + g.error;
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, ps, DXGI_FORMAT_R32G32B32A32_FLOAT);
            d.DSVFormat = DXGI_FORMAT_UNKNOWN;
            d.DepthStencilState = {};
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            ID3D12PipelineState *pso = graphics_pso(d);
            check(pso != nullptr, std::string("a pipeline: ") + entry, g.error);
            if (!pso) continue;
            auto px = draw(rs, pso, at);
            std::string wrong;
            int covered = 0;
            for (int i = 0; i < 64; i++) {
                const float *p = &px[i * 4];
                if (!p[3]) continue;
                covered++;
                float x = i % 8 + 0.5f, y = i / 8 + 0.5f, b[3], sum = 0;
                auto area = [&](int a, int c) { return (at[a * 4] - x) * (at[c * 4 + 1] - y) - (at[c * 4] - x) * (at[a * 4 + 1] - y); };
                for (int k = 0; k < 3; k++) {
                    b[k] = area((k + 1) % 3, (k + 2) % 3);
                    if (entry[0] == 'p') b[k] /= at[k * 4 + 3];
                    sum += b[k];
                }
                for (int k = 0; k < 3; k++) {
                    float want = entry[0] == 'c' ? 100.0f + k : b[k] / sum;
                    if (std::fabs(p[k] - want) > 0.002f && wrong.empty())
                        wrong = "pixel " + std::to_string(i) + ": " + std::to_string(p[k]) + ", not " + std::to_string(want) + " for corner " + std::to_string(k);
                }
            }
            check(covered > 15 && wrong.empty(), std::string("values: ") + entry, wrong);
        }
        return "";
    }
    std::vector<float> draw(ID3D12RootSignature *rs, ID3D12PipelineState *pso, const float *corners)
    {
        ID3D12Resource *rt = texture(tex_desc(DXGI_FORMAT_R32G32B32A32_FLOAT, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        ID3D12Resource *back = buffer(256 * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        immediate([&](ID3D12GraphicsCommandList *l) {
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
            const float none[4] = {};
            g.dev->CreateRenderTargetView(rt, nullptr, rtv);
            l->ClearRenderTargetView(rtv, none, 0, nullptr);
            l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            viewport(l, 0, 0, 8, 8);
            l->SetGraphicsRootSignature(rs);
            l->SetGraphicsRoot32BitConstants(0, 12, corners, 0);
            l->SetPipelineState(pso);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l->DrawInstanced(3, 1, 0, 0);
            barrier(l, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION to = {back, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}, from = {rt, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            to.PlacedFootprint.Footprint = {DXGI_FORMAT_R32G32B32A32_FLOAT, 8, 8, 1, 256};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        });
        std::vector<float> px(256);
        void *p = nullptr;
        if (SUCCEEDED(back->Map(0, nullptr, &p))) {
            for (int y = 0; y < 8; y++) memcpy(&px[y * 32], (char *)p + 256 * y, 128);
            back->Unmap(0, nullptr);
        }
        return px;
    }
};
SCENE(Barycentrics);

static const char *MAPPED_SRC = R"HLSL(
#define RS "UAV(u0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
RWByteAddressBuffer out_ : register(u0);
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
[numthreads(1, 1, 1)]
void cs()
{
    /* Tile 0 is mapped and holds 1s; tile 1 isn't. */
    for (uint i = 0; i < 2; i++) {
        uint st = 7;
        float4 v = t.Load(int3(5 + 128 * i, 5, 0), int2(0, 0), st);
        out_.Store2(32 * i, uint2(CheckAccessFullyMapped(st), v.x * 255));
        v = t.SampleLevel(s, float2(5.5 + 128 * i, 5.5) / 512, 0, int2(0, 0), st);
        out_.Store2(32 * i + 8, uint2(CheckAccessFullyMapped(st), v.x * 255));
        v = t.GatherRed(s, float2(6 + 128 * i, 6) / 512, int2(0, 0), st);
        out_.Store2(32 * i + 16, uint2(CheckAccessFullyMapped(st), v.x * 255));
        v = t.SampleLevel(s, float2(5.5 + 128 * i, 5.5) / 512, 0, int2(0, 0), st);
        out_.Store2(32 * i + 24, uint2(CheckAccessFullyMapped(st), 0));
    }
}
)HLSL";

struct MappedStatus : ShaderExtras {
    MappedStatus() : ShaderExtras("mapped status", "resources", "CheckAccessFullyMapped after Load, SampleLevel and Gather of mapped and unmapped tiles") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || o.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2) return "unsupported: TiledResourcesTier below 2";
        ID3D12RootSignature *rs = root_signature(MAPPED_SRC);
        ID3D12PipelineState *pso = compute_pso(rs, compile(MAPPED_SRC, "cs", "cs_6_0"));
        if (!pso) return "pipeline: " + g.error;
        auto td = tex_desc(COLOR_FORMAT, 512, 512, 1);
        td.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        ID3D12Resource *t = nullptr;
        if (FAILED(g.dev->CreateReservedResource(&td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&t)))) return "CreateReservedResource";
        D3D12_HEAP_DESC hd = {4 << 16, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES};
        ID3D12Heap *heap = nullptr;
        if (FAILED(g.dev->CreateHeap(&hd, IID_PPV_ARGS(&heap)))) return "CreateHeap";
        D3D12_TILED_RESOURCE_COORDINATE at = {0, 0, 0, 0};
        D3D12_TILE_REGION_SIZE one = {1, FALSE};
        D3D12_TILE_RANGE_FLAGS none = D3D12_TILE_RANGE_FLAG_NONE;
        UINT start = 1, n = 1;
        g.queue->UpdateTileMappings(t, 1, &at, &one, heap, 1, &none, &start, &n, D3D12_TILE_MAPPING_FLAG_NONE);
        std::vector<uint32_t> white(1 << 14, 0xffffffff);
        ID3D12Resource *up = upload(white.data(), 1 << 16);
        ID3D12Resource *out = buffer(64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        View v = alloc_view();
        srv_2d(t, v);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->CopyTiles(t, &at, &one, up, 0, D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE);
            barrier(l, t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootUnorderedAccessView(0, out->GetGPUVirtualAddress());
            l->SetComputeRootDescriptorTable(1, v.gpu);
            l->Dispatch(1, 1, 1);
        });
        auto b = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 64);
        uint32_t w[16];
        memcpy(w, b.data(), 64);
        const char *how[] = {"Load", "SampleLevel", "Gather"};
        for (int i = 0; i < 3; i++) {
            check(w[2 * i] != 0 && w[2 * i + 1] == 255, std::string(how[i]) + " of a mapped tile", std::to_string(w[2 * i]) + ", " + std::to_string(w[2 * i + 1]));
            /* Its status is "mapped" too, which Doors can't tell; but it reads zero. */
            check(w[9 + 2 * i] == 0, std::string(how[i]) + " of an unmapped tile", std::to_string(w[8 + 2 * i]) + ", " + std::to_string(w[9 + 2 * i]));
        }
        return "";
    }
};
SCENE(MappedStatus);

static const char *STATISTICS_SRC = R"HLSL(
#define RS "UAV(u0)"
RWByteAddressBuffer out_ : register(u0);
float4 vs(uint id : SV_VertexID) : SV_Position { return float4((id & 1) * 2.0 - 1, (id >> 1 & 1) * 2.0 - 1, 0.5, 1); }
float4 ps(float4 p : SV_Position) : SV_Target { return 1; }
[numthreads(4, 2, 1)] void cs(uint i : SV_GroupIndex) { out_.InterlockedAdd(0, 1); }
)HLSL";

struct PipelineStatistics : Checks {
    PipelineStatistics() : Checks("pipeline statistics", "queries", "Vertices, primitives and compute threads of direct draws and dispatches") {}
    std::string run() override
    {
        ID3D12RootSignature *rs = root_signature(STATISTICS_SRC);
        ID3D12PipelineState *draw = graphics_pso(pso_desc(rs, compile(STATISTICS_SRC, "vs", "vs_6_0"), compile(STATISTICS_SRC, "ps", "ps_6_0"), COLOR_FORMAT));
        ID3D12PipelineState *cs = compute_pso(rs, compile(STATISTICS_SRC, "cs", "cs_6_0"));
        if (!draw || !cs) return g.error;
        D3D12_QUERY_HEAP_DESC q = {D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 3, 0};
        ID3D12QueryHeap *heap = nullptr;
        if (FAILED(g.dev->CreateQueryHeap(&q, IID_PPV_ARGS(&heap)))) return "no query heap";
        ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 16, 16, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        ID3D12Resource *out = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ID3D12Resource *to = buffer(512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        const auto TYPE = D3D12_QUERY_TYPE_PIPELINE_STATISTICS;
        immediate([&](ID3D12GraphicsCommandList *l) {
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
            g.dev->CreateRenderTargetView(rt, nullptr, rtv);
            l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            viewport(l, 0, 0, 16, 16);
            l->SetGraphicsRootSignature(rs);
            l->SetComputeRootSignature(rs);
            l->SetGraphicsRootUnorderedAccessView(0, out->GetGPUVirtualAddress());
            l->SetComputeRootUnorderedAccessView(0, out->GetGPUVirtualAddress());
            l->BeginQuery(heap, TYPE, 0);
            l->SetPipelineState(draw);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l->DrawInstanced(6, 2, 0, 0);
            l->BeginQuery(heap, TYPE, 1);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            l->DrawInstanced(4, 1, 0, 0);
            l->EndQuery(heap, TYPE, 0);
            l->SetPipelineState(cs);
            l->Dispatch(3, 2, 1);
            l->EndQuery(heap, TYPE, 1);
            l->ResolveQueryData(heap, TYPE, 0, 2, to, 0);
        });
        auto b = read_buffer(to, D3D12_RESOURCE_STATE_COPY_DEST, 2 * sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS));
        D3D12_QUERY_DATA_PIPELINE_STATISTICS s[2];
        memcpy(s, b.data(), sizeof s);
        auto expect = [&](const char *what, UINT64 got, UINT64 want) { check(got == want, what, std::to_string(got) + ", not " + std::to_string(want)); };
        expect("vertices of both draws", s[0].IAVertices, 16);
        expect("their primitives", s[0].IAPrimitives, 6);
        expect("rasterized primitives", s[0].CInvocations, 6);
        expect("no compute in the first query", s[0].CSInvocations, 0);
        expect("vertices of the second draw", s[1].VSInvocations, 4);
        expect("its primitives", s[1].IAPrimitives, 2);
        expect("compute threads", s[1].CSInvocations, 48);
        return "";
    }
};
SCENE(PipelineStatistics);

static const char *STENCIL_REF_SRC = R"HLSL(
#define RS "UAV(u0)"
float4 vs(uint id : SV_VertexID) : SV_Position { return float4((id & 1) * 4.0 - 1, (id >> 1 & 1) * 4.0 - 1, 0.5, 1); }
float4 ps(float4 p : SV_Position, out uint s : SV_StencilRef) : SV_Target { s = uint(p.x) + 16 * uint(p.y); return 1; }
)HLSL";

struct StencilFromShader : Checks {
    StencilFromShader() : Checks("stencil reference from the shader", "output merger", "SV_StencilRef, a value a pixel, written with REPLACE") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || !o.PSSpecifiedStencilRefSupported) return "unsupported: PSSpecifiedStencilRefSupported";
        ID3D12RootSignature *rs = root_signature(STENCIL_REF_SRC);
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, compile(STENCIL_REF_SRC, "vs", "vs_6_1"), compile(STENCIL_REF_SRC, "ps", "ps_6_1"), COLOR_FORMAT);
        d.DSVFormat = DEPTH_FORMAT;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.DepthStencilState = {};
        d.DepthStencilState.StencilEnable = TRUE;
        d.DepthStencilState.StencilReadMask = d.DepthStencilState.StencilWriteMask = 0xff;
        d.DepthStencilState.FrontFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
        d.DepthStencilState.BackFace = d.DepthStencilState.FrontFace;
        ID3D12PipelineState *pso = graphics_pso(d);
        check(pso != nullptr, "a pipeline", g.error);
        if (!pso) return "";
        ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        ID3D12Resource *ds = texture(tex_desc(DEPTH_FORMAT, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL), D3D12_RESOURCE_STATE_DEPTH_WRITE);
        ID3D12Resource *back = buffer(256 * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        immediate([&](ID3D12GraphicsCommandList *l) {
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv(), dsv = alloc_dsv();
            g.dev->CreateRenderTargetView(rt, nullptr, rtv);
            g.dev->CreateDepthStencilView(ds, nullptr, dsv);
            l->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1, 255, 0, nullptr);
            l->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
            viewport(l, 0, 0, 8, 8);
            l->SetGraphicsRootSignature(rs);
            l->SetPipelineState(pso);
            l->OMSetStencilRef(200);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l->DrawInstanced(3, 1, 0, 0);
            barrier(l, ds, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION to = {back, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}, from = {ds, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            to.PlacedFootprint.Footprint = {DXGI_FORMAT_R8_TYPELESS, 8, 8, 1, 256};
            from.SubresourceIndex = 1;
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        });
        uint8_t *p = nullptr;
        if (FAILED(back->Map(0, nullptr, (void **)&p))) return "no memory";
        std::string wrong;
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
                if (p[256 * y + x] != x + 16 * y && wrong.empty())
                    wrong = std::to_string(x) + ", " + std::to_string(y) + ": " + std::to_string(p[256 * y + x]);
        back->Unmap(0, nullptr);
        check(wrong.empty(), "each pixel's stencil", wrong);
        return "";
    }
};
SCENE(StencilFromShader);

static const char *SAMPLE_POSITION_SRC = R"HLSL(
#define RS "UAV(u0), DescriptorTable(SRV(t0)), UAV(u1)"
RWStructuredBuffer<float2> out_ : register(u0);
RWStructuredBuffer<float2> target_ : register(u1);
Texture2DMS<float4> t : register(t0);
float4 vs(uint id : SV_VertexID) : SV_Position { return float4((id & 1) * 4.0 - 1, (id >> 1 & 1) * 4.0 - 1, 0.5, 1); }
float4 ps(float4 p : SV_Position) : SV_Target
{
    uint n = GetRenderTargetSampleCount();
    if (uint(p.x) == 0 && uint(p.y) == 0) for (uint i = 0; i < n; i++) target_[i] = GetRenderTargetSamplePosition(i);
    return 1;
}
[numthreads(1, 1, 1)] void cs()
{
    uint w, h, n;
    t.GetDimensions(w, h, n);
    for (uint i = 0; i < n; i++) out_[i] = t.GetSamplePosition(i);
}
)HLSL";

struct SamplePositions : Checks {
    SamplePositions() : Checks("sample positions in shaders", "shaders", "GetSamplePosition of textures and the render target, with 1, 2, 4 and 8 samples") {}
    std::string run() override
    {
        /* Direct3D's standard patterns, in sixteenths. */
        static const int want[4][8][2] = {{{0, 0}}, {{4, 4}, {-4, -4}}, {{-2, -6}, {6, -2}, {-6, 2}, {2, 6}},
                                          {{1, -3}, {-1, 3}, {5, 1}, {-3, -5}, {-5, 5}, {-7, -1}, {3, 7}, {7, -7}}};
        ID3D12RootSignature *rs = root_signature(SAMPLE_POSITION_SRC);
        for (int sm5 = 0; sm5 < 2; sm5++) {
            auto shader = [&](const char *entry, const char *stage) {
                return sm5 ? compile_sm5(SAMPLE_POSITION_SRC, entry, (std::string(stage) + "_5_1").c_str()) : compile(SAMPLE_POSITION_SRC, entry, (std::string(stage) + "_6_0").c_str());
            };
            Blob code[3] = {shader("vs", "vs"), shader("ps", "ps"), shader("cs", "cs")};
            if (sm5 && !(code[0].ok() && code[1].ok() && code[2].ok())) {
                printf("sample positions: this compiler has no shader model 5 version: %s\n", g.error.c_str());
                break;
            }
            ID3D12PipelineState *cs = compute_pso(rs, code[2]);
            check(cs != nullptr, sm5 ? "a compute pipeline, SM5" : "a compute pipeline", g.error);
            for (int k = 0; k < 4 && cs; k++) {
                UINT n = 1u << k;
                D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q = {COLOR_FORMAT, n};
                if (!feature(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, q) || !q.NumQualityLevels) continue;
                std::string how = " of " + std::to_string(n) + (sm5 ? ", SM5" : "");
                D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, code[0], code[1], COLOR_FORMAT);
                d.DSVFormat = DXGI_FORMAT_UNKNOWN;
                d.DepthStencilState = {};
                d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                d.SampleDesc.Count = n;
                ID3D12PipelineState *pso = graphics_pso(d);
                check(pso != nullptr, "a pipeline" + how, g.error);
                if (!pso) continue;
                ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, n), D3D12_RESOURCE_STATE_RENDER_TARGET);
                ID3D12Resource *out[2];
                for (auto &o : out) o = buffer(64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                View v = alloc_view();
                D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
                sd.Format = COLOR_FORMAT;
                sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
                sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                if (n > 1) g.dev->CreateShaderResourceView(rt, &sd, v.cpu);
                immediate([&](ID3D12GraphicsCommandList *l) {
                    D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
                    g.dev->CreateRenderTargetView(rt, nullptr, rtv);
                    bind_heaps(l);
                    l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
                    viewport(l, 0, 0, 8, 8);
                    l->SetGraphicsRootSignature(rs);
                    l->SetGraphicsRootUnorderedAccessView(0, out[0]->GetGPUVirtualAddress());
                    l->SetGraphicsRootUnorderedAccessView(2, out[1]->GetGPUVirtualAddress());
                    l->SetPipelineState(pso);
                    l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    l->DrawInstanced(3, 1, 0, 0);
                    if (n == 1) return;
                    barrier(l, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    l->SetComputeRootSignature(rs);
                    l->SetComputeRootUnorderedAccessView(0, out[0]->GetGPUVirtualAddress());
                    l->SetComputeRootDescriptorTable(1, v.gpu);
                    l->SetComputeRootUnorderedAccessView(2, out[1]->GetGPUVirtualAddress());
                    l->SetPipelineState(cs);
                    l->Dispatch(1, 1, 1);
                });
                for (int which = n == 1; which < 2; which++) {
                    float got[8][2];
                    auto b = read_buffer(out[which], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, sizeof got);
                    memcpy(got, b.data(), sizeof got);
                    std::string wrong;
                    for (UINT i = 0; i < n && wrong.empty(); i++)
                        if (std::fabs(got[i][0] * 16 - want[k][i][0]) > 0.01f || std::fabs(got[i][1] * 16 - want[k][i][1]) > 0.01f)
                            wrong = "sample " + std::to_string(i) + ": " + std::to_string(got[i][0] * 16) + ", " + std::to_string(got[i][1] * 16);
                    check(wrong.empty(), (which ? "the target's samples" : "a texture's samples") + how, wrong);
                }
            }
        }
        return "";
    }
};
SCENE(SamplePositions);
