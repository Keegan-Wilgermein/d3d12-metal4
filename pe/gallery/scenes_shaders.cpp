/* Shader stages beyond vertex + pixel: geometry, tessellation, stream output; 16-bit math. */
#include "gallery.h"
#include <cmath>
#include <cstring>

static const char *GS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
struct P { float2 pos : POSITION; float4 color : COLOR; uint id : ID; };
P pvs(uint id : SV_VertexID)
{
    float2 at[2] = { float2(0.25, 0.25), float2(0.75, 0.25) };
    float4 colors[2] = { float4(0, 1, 0, 1), float4(1, 1, 0, 1) };
    P o; o.pos = at[id]; o.color = colors[id]; o.id = id; return o;
}
[maxvertexcount(4)]
void expand(point P p[1], inout TriangleStream<VOut> stream)
{
    for (uint k = 0; k < 4; k++) {
        float2 c = float2(k & 1, k >> 1) - 0.5;
        float2 q = p[0].pos + c * 0.3;
        VOut v; v.pos = float4(q.x * 2 - 1, 1 - q.y * 2, 0.5, 1); v.color = p[0].color; v.uv = c + 0.5;
        stream.Append(v);
    }
}
struct LOut { float4 pos : SV_Position; float4 color : COLOR; uint layer : SV_RenderTargetArrayIndex; };
[maxvertexcount(3)]
void layer(point P p[1], inout TriangleStream<LOut> stream)
{
    float4 colors[2] = { float4(1, 0, 0, 1), float4(0, 0, 1, 1) };
    for (uint k = 0; k < 3; k++) {
        float2 uv = float2((k << 1) & 2, k & 2);
        LOut v; v.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0.5, 1); v.color = colors[p[0].id]; v.layer = p[0].id;
        stream.Append(v);
    }
}
float4 lps(LOut i) : SV_Target { return i.color; }
Texture2DArray slices : register(t0);
SamplerState s : register(s0);
float4 show(VOut i) : SV_Target { return slices.Sample(s, float3(i.uv, Q.pad.x)); }
)HLSL";

struct GeometryShader : Scene {
    GeometryShader()
        : Scene("geometry shader", "shaders",
                "A geometry shader turning two points into quads (top), and one sending each point's full-screen triangle to its own slice "
                "of a two-slice render target array with SV_RenderTargetArrayIndex (slices shown bottom left and right)") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *expand, *layer, *show;
    ID3D12Resource *arr;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv;
    View srv;
    std::string init() override
    {
        rs = root_signature(GS_SRC);
        Blob vs = compile(GS_SRC, "pvs", "vs_6_0");
        auto e = pso_desc(rs, vs, compile(GS_SRC, "color_ps", "ps_6_0"), COLOR_FORMAT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT);
        Blob gs1 = compile(GS_SRC, "expand", "gs_6_0"), gs2 = compile(GS_SRC, "layer", "gs_6_0");
        e.GS = gs1.code();
        expand = graphics_pso(e);
        auto la = pso_desc(rs, vs, compile(GS_SRC, "lps", "ps_6_0"), COLOR_FORMAT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT);
        la.GS = gs2.code();
        layer = graphics_pso(la);
        show = graphics_pso(pso_desc(rs, compile(GS_SRC, "quad", "vs_6_0"), compile(GS_SRC, "show", "ps_6_0")));
        if (!expand || !layer || !show) return "pipeline";
        arr = texture(tex_desc(COLOR_FORMAT, 16, 16, 1, 2, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        rtv = alloc_rtv();
        D3D12_RENDER_TARGET_VIEW_DESC rd = {COLOR_FORMAT, D3D12_RTV_DIMENSION_TEXTURE2DARRAY};
        rd.Texture2DArray = {0, 0, 2, 0};
        g.dev->CreateRenderTargetView(arr, &rd, rtv);
        srv = alloc_view();
        D3D12_SHADER_RESOURCE_VIEW_DESC sd = {COLOR_FORMAT, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        sd.Texture2DArray = {0, 1, 0, 2, 0, 0};
        g.dev->CreateShaderResourceView(arr, &sd, srv.cpu);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(expand);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        l->DrawInstanced(2, 1, 0, 0);
        barrier(l, arr, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        viewport(l, 0, 0, 16, 16);
        l->SetPipelineState(layer);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        l->DrawInstanced(2, 1, 0, 0);
        barrier(l, arr, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        viewport(l, t);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        for (int s = 0; s < 2; s++) {
            QuadArgs q = quad(s * 0.5f + 0.05f, 0.55f, s * 0.5f + 0.45f, 0.95f, 0);
            q.pad[0] = (float)s;
            draw_quad(l, 0, q);
        }
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(0, 255, 0), 1, "point 0 expanded"},
                {0.75f, 0.25f, COL(255, 255, 0), 1, "point 1 expanded"},
                {0.02f, 0.02f, COL(0, 0, 0), 1, "outside the expanded quads"},
                {0.25f, 0.75f, COL(255, 0, 0), 1, "array slice 0"},
                {0.75f, 0.75f, COL(0, 0, 255), 1, "array slice 1"}};
    }
};
SCENE(GeometryShader);

static const char *TESS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
struct CP { float2 pos : POSITION; };
CP tvs(uint id : SV_VertexID) { CP o; o.pos = float2(id & 1, id >> 1); return o; }
struct Factors { float edges[4] : SV_TessFactor; float inside[2] : SV_InsideTessFactor; };
Factors factors(InputPatch<CP, 4> p)
{
    Factors f;
    [unroll] for (int i = 0; i < 4; i++) f.edges[i] = 6;
    f.inside[0] = f.inside[1] = 6;
    return f;
}
[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("factors")]
CP hs(InputPatch<CP, 4> p, uint i : SV_OutputControlPointID) { return p[i]; }
[domain("quad")]
VOut ds(Factors f, float2 uv : SV_DomainLocation, const OutputPatch<CP, 4> p)
{
    float2 q = lerp(lerp(p[0].pos, p[1].pos, uv.x), lerp(p[2].pos, p[3].pos, uv.x), uv.y);
    q = 0.1 + q * 0.8;
    q.y += 0.05 * sin(q.x * 12.56637);
    VOut o; o.pos = float4(q.x * 2 - 1, 1 - q.y * 2, 0.5, 1); o.color = float4(uv, 0, 1); o.uv = uv;
    return o;
}
)HLSL";

struct Tessellation : Scene {
    Tessellation()
        : Scene("tessellation", "shaders",
                "A hull shader (quad domain, factor 6) and a domain shader that places each generated vertex on a wavy grid and colours "
                "it by SV_DomainLocation (red = u, green = v), over a depth-only pass of the same patch with no pixel shader") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso, *depth;
    std::string init() override
    {
        rs = root_signature(TESS_SRC);
        auto d = pso_desc(rs, compile(TESS_SRC, "tvs", "vs_6_0"), compile(TESS_SRC, "color_ps", "ps_6_0"), COLOR_FORMAT,
                          D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH);
        Blob hs = compile(TESS_SRC, "hs", "hs_6_0"), ds = compile(TESS_SRC, "ds", "ds_6_0");
        if (!hs.ok() || !ds.ok()) return "shaders";
        d.HS = hs.code();
        d.DS = ds.code();
        d.DSVFormat = DEPTH_FORMAT;
        d.DepthStencilState.DepthEnable = TRUE;
        d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        pso = graphics_pso(d);
        d.PS = {};
        d.NumRenderTargets = 0;
        d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
        depth = graphics_pso(d);
        return pso && depth ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
        l->OMSetRenderTargets(0, nullptr, FALSE, &t.dsv);
        l->SetPipelineState(depth);
        l->DrawInstanced(4, 1, 0, 0);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        l->SetPipelineState(pso);
        l->DrawInstanced(4, 1, 0, 0);
    }
    std::vector<Probe> probes() override
    {
        /* u = 0.5 lies on the wave's zero crossing (x = 0.5), so the centre doesn't move. */
        return {{0.5f, 0.5f, COL(128, 128, 0), 4, "domain location (0.5, 0.5)"},
                {0.15f, 0.5f, COL(16, 112, 0), 24, "the patch's outer ring (u ~0.06)"},
                {0.02f, 0.5f, COL(0, 0, 0), 1, "outside the patch"}};
    }
};
SCENE(Tessellation);

static const char *SO_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_STREAM_OUTPUT)"
struct SO { float4 pos : SV_Position; float4 value : VALUE; };
SO vs(uint id : SV_VertexID) { SO o; o.pos = float4(0, 0, 0.5, 1); o.value = float4(id, id * 2, id * 3, 1); return o; }
)HLSL";

struct StreamOutput : Scene {
    StreamOutput()
        : Scene("stream output", "shaders",
                "A vertex shader's VALUE output captured with stream output (no rasterization) for three vertices, read back and checked; "
                "the filled-size counter must say 48 bytes") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *so, *filled;
    std::string init() override
    {
        rs = root_signature(SO_SRC);
        auto d = pso_desc(rs, compile(SO_SRC, "vs", "vs_6_0"), Blob(), DXGI_FORMAT_UNKNOWN, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT);
        static D3D12_SO_DECLARATION_ENTRY decl = {0, "VALUE", 0, 0, 4, 0};
        static UINT stride = 16;
        d.StreamOutput = {&decl, 1, &stride, 1, D3D12_SO_NO_RASTERIZED_STREAM};
        pso = graphics_pso(d);
        if (!pso) return "pipeline";
        so = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_STREAM_OUT);
        filled = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_STREAM_OUT);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER zero = {filled->GetGPUVirtualAddress(), 0};
        ID3D12GraphicsCommandList2 *l2 = nullptr;
        if (SUCCEEDED(l->QueryInterface(IID_ID3D12GraphicsCommandList2, (void **)&l2))) {
            barrier(l, filled, D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_DEST);
            l2->WriteBufferImmediate(1, &zero, nullptr);
            barrier(l, filled, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            l2->Release();
        }
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        D3D12_STREAM_OUTPUT_BUFFER_VIEW v = {so->GetGPUVirtualAddress(), 256, filled->GetGPUVirtualAddress()};
        l->SOSetTargets(0, 1, &v);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        l->DrawInstanced(3, 1, 0, 0);
        l->SOSetTargets(0, 0, nullptr);
    }
    std::string verify() override
    {
        auto v = read_buffer(so, D3D12_RESOURCE_STATE_STREAM_OUT, 48);
        auto f = read_buffer(filled, D3D12_RESOURCE_STATE_STREAM_OUT, 8);
        float x[12];
        memcpy(x, v.data(), 48);
        for (int i = 0; i < 3; i++)
            if (x[i * 4] != i || x[i * 4 + 1] != i * 2 || x[i * 4 + 2] != i * 3 || x[i * 4 + 3] != 1)
                return "vertex " + std::to_string(i) + " captured as (" + std::to_string(x[i * 4]) + ", " + std::to_string(x[i * 4 + 1]) + ", ...)";
        uint64_t size;
        memcpy(&size, f.data(), 8);
        return size == 48 ? "" : "filled size " + std::to_string(size) + ", want 48";
    }
};
SCENE(StreamOutput);

static const char *HALF_SRC = R"HLSL(
#define RS "UAV(u0)"
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void cs()
{
    float16_t a = 1.5h, b = 2.25h;
    int16_t i = -3;
    uint16_t u = 65535;
    out_[0] = a * b;
    out_[1] = i * 2;
    out_[2] = (uint16_t)(u + 2);
}
)HLSL";

struct Native16 : Scene {
    Native16()
        : Scene("16-bit shader math", "shaders",
                "float16_t, int16_t and uint16_t arithmetic with -enable-16bit-types (shader model 6.2): 1.5 x 2.25, -3 x 2, and a uint16 "
                "wrap from 65535 + 2 to 1") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *out;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS4 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS4, o) || !o.Native16BitShaderOpsSupported) return "unsupported: Native16BitShaderOpsSupported is false";
        rs = root_signature(HALF_SRC);
        pso = compute_pso(rs, compile(HALF_SRC, "cs", "cs_6_2", {L"-enable-16bit-types"}));
        if (!pso) return "pipeline";
        out = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetComputeRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetComputeRootUnorderedAccessView(0, out->GetGPUVirtualAddress());
        l->Dispatch(1, 1, 1);
        uav_barrier(l, out);
    }
    std::string verify() override
    {
        auto v = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 12);
        float x[3];
        memcpy(x, v.data(), 12);
        if (x[0] != 3.375f) return "1.5h x 2.25h = " + std::to_string(x[0]);
        if (x[1] != -6) return "int16 -3 x 2 = " + std::to_string(x[1]);
        if (x[2] != 1) return "uint16 65535 + 2 = " + std::to_string(x[2]) + ", want 1";
        return "";
    }
};
SCENE(Native16);

/* One compute shader compiled both ways, its results compared number by number. Floats whose last
 * bits may differ are rounded first. */
static const char *SM5_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), RootConstants(num32BitConstants=8, b1), UAV(u0), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u1, numDescriptors=2)), UAV(u3), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP), StaticSampler(s1, filter=FILTER_COMPARISON_MIN_MAG_MIP_POINT, comparisonFunc=COMPARISON_LESS, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Args : register(b1) { uint4 U; float4 F; }; /* U: 5, 0, 0xffffff9c, 0x80001234; F: 0, -1.5, 2.5, 1e20 */
RWStructuredBuffer<uint> out_ : register(u0);
Texture2D<float4> tex : register(t0);       /* 4x4 RGBA8, mips */
Texture2D<float> single : register(t1);     /* 4x4 R32F */
ByteAddressBuffer raw : register(t2);       /* 16 bytes */
Buffer<uint> typed : register(t3);          /* 4 uints, from element 4 */
RWTexture2D<uint> counts : register(u1);
RWByteAddressBuffer bytes : register(u2);
RWStructuredBuffer<uint> more : register(u3);
SamplerState s : register(s0);
SamplerComparisonState sc : register(s1);
groupshared uint shared_[64];
groupshared uint total;
static const uint4 table[4] = { uint4(1, 2, 3, 4), uint4(5, 6, 7, 8), uint4(9, 10, 11, 12), uint4(13, 14, 15, 16) };
struct Wide { float3 a; uint b; };
uint q(float f) { return (uint)(int)round(f * 1000); }
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID, uint i : SV_GroupIndex, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    shared_[i] = i * 3;
    InterlockedAdd(total, i);
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(counts[uint2(0, 0)], 1);
    uint before;
    InterlockedMax(more[4], i, before);
    InterlockedMin(more[5], i + 1, before);
    InterlockedCompareExchange(more[2 + (i & 1)], 0, 7, before);
    if (i == 9) bytes.Store2(4, uint2(0xabcd, 0x1234));
    AllMemoryBarrierWithGroupSync();
    if (i != 0) return;
    uint n = 0;
#define PUT(v) out_[n++] = (v)
    /* integers */
    PUT(U.x + U.z); PUT(U.x * U.w); PUT((uint)((int)U.z / 3)); PUT(U.x / max(U.y, 2)); PUT(U.z % 7); PUT((uint)((int)U.z >> 3));
    PUT(U.z >> 3); PUT(U.x << (U.x + 30)); PUT(min((int)U.z, 4)); PUT(min(U.z, 4u)); PUT(max((int)U.z, 4)); PUT(~U.x); PUT(U.x ^ U.w);
    PUT(countbits(U.w)); PUT(reversebits(U.w)); PUT(firstbithigh(U.w)); PUT(firstbithigh((int)U.z)); PUT(firstbitlow(U.w));
    PUT(firstbithigh(U.y)); PUT(firstbitlow(U.y)); PUT((uint)abs((int)U.z)); PUT((uint)sign((int)U.z)); PUT((U.w >> 4) & 0xff);
    PUT((uint)((int)(U.w << 8) >> 20)); PUT(U.x == 5 ? 1 : 2); PUT((int)U.z < 0 ? 1 : 2); PUT(U.z < 0x80000000u ? 1 : 2);
    /* floats */
    PUT(asuint(F.y + F.z)); PUT(asuint(F.y * F.z)); PUT(q(F.y / F.z)); PUT(asuint(floor(F.y))); PUT(asuint(ceil(F.y))); PUT(asuint(trunc(F.y)));
    PUT(asuint(round(F.z))); PUT(asuint(round(F.y))); PUT(asuint(frac(F.y))); PUT(asuint(saturate(F.y))); PUT(asuint(saturate(F.z)));
    PUT(q(sqrt(F.z))); PUT(q(rsqrt(F.z))); PUT(q(rcp(F.z))); PUT(q(exp2(F.z))); PUT(q(log2(F.z))); PUT(q(pow(F.z, 3))); PUT(q(sin(F.z)));
    PUT(q(cos(F.z))); PUT(q(tan(F.z))); PUT(q(atan2(F.y, F.z))); PUT(q(dot(F.yz, F.zy))); PUT(q(length(float3(F.y, F.z, 1))));
    PUT(q(lerp(F.y, F.z, 0.25))); PUT(q(mad(F.y, F.z, 1))); PUT((uint)(int)F.y); PUT((uint)F.z); PUT((uint)F.y); PUT((uint)(int)F.w);
    PUT(asuint((float)U.z)); PUT(asuint((float)(int)U.z)); PUT(asuint(abs(F.y))); PUT(asuint(-F.y)); PUT(asuint(min(F.y, F.z)));
    PUT(asuint(max(F.y, F.z))); PUT(F.y < F.z ? 1 : 2); PUT(F.y >= F.z ? 1 : 2); PUT(F.x == 0 ? 1 : 2); PUT(asuint(sign(F.y)));
    float inf = 1 / F.x, nan = sqrt(F.y);
    PUT(isinf(inf) ? 1 : 2); PUT(isnan(nan) ? 1 : 2); PUT(nan == nan ? 1 : 2); PUT(nan < 1 ? 1 : 2); PUT(asuint(min(nan, 2))); PUT(asuint(max(3, nan)));
    PUT(asuint(saturate(log2(F.y)))); PUT(nan != 1 ? 1 : 2);
    /* half, packing */
    PUT(f32tof16(F.z)); PUT(asuint(f16tof32(0x4100))); PUT(f32tof16(F.y) | (f32tof16(F.z) << 16)); PUT(f32tof16(F.w));
    /* arrays, switches, loops */
    uint4 at[4];
    for (uint k = 0; k < 4; k++) at[k] = table[(k + U.x) & 3] * (k + 1);
    PUT(at[U.x & 3].x); PUT(at[(U.x + 1) & 3].w); PUT(table[U.x - 3].z);
    uint sum = 0;
    for (uint j = 0; j < 20; j++) {
        if (j == 3) continue;
        if (j > U.x + 8) break;
        switch (j & 3) {
        case 0: sum += 1; break;
        case 1:
        case 2: sum += 10; break;
        default: sum += 100; break;
        }
    }
    PUT(sum);
    Wide w; w.a = F.xyz; w.b = U.x;
    if (U.x > 2) { w.a.yz = w.a.zy; w.b++; }
    PUT(asuint(w.a.y)); PUT(w.b);
    /* shared memory, atomics */
    PUT(total); PUT(shared_[U.x + 20]); PUT(counts[uint2(0, 0)]); 
#ifdef WINE
#define LOAD(b, at) 0
#else
#define LOAD(b, at) b.Load(at)
#endif
    PUT(LOAD(bytes, 4)); PUT(LOAD(bytes, 8)); PUT(more[2]); PUT(more[3]); PUT(more[4]); PUT(more[5]);
    /* buffers: raw, past the end, typed */
    PUT(raw.Load(4)); PUT(raw.Load2(8).y); PUT(raw.Load(64)); PUT(typed[2]);
    uint size, stride, bw, bh, bl;
#ifndef WINE
    raw.GetDimensions(size); PUT(size);
    out_.GetDimensions(size, stride); PUT(stride);
#endif
    /* textures */
    tex.GetDimensions(1, bw, bh, bl); PUT(bw * 100 + bh * 10 + bl);
    PUT(q(tex.Load(int3(1, 2, 0)).g)); PUT(q(tex.Load(int3(0, 0, 0), int2(2, 1)).r)); PUT(q(tex.Load(int3(1, 1, 1)).r));
    PUT(q(tex.SampleLevel(s, float2(0.4, 0.6), 0).r)); PUT(q(tex.SampleLevel(s, float2(0.4, 0.6), 0.5).g));
    PUT(q(tex.SampleLevel(s, float2(0.3, 0.3), 0, int2(1, 0)).r)); PUT(q(tex.SampleGrad(s, float2(0.5, 0.5), float2(0.5, 0), float2(0, 0.5)).r));
    float4 g4 = tex.GatherRed(s, float2(0.5, 0.5)); PUT(q(g4.x)); PUT(q(g4.y)); PUT(q(g4.z)); PUT(q(g4.w));
    g4 = tex.GatherGreen(s, float2(0.5, 0.5), int2(-1, 1)); PUT(q(g4.x)); PUT(q(g4.w));
    g4 = single.Gather(s, float2(0.5, 0.5)); PUT(q(g4.x)); PUT(q(g4.z));
    PUT(q(single.SampleCmpLevelZero(sc, float2(0.3, 0.3), 0.1))); PUT(q(single.SampleCmpLevelZero(sc, float2(0.9, 0.9), 2)));
    g4 = single.GatherCmp(sc, float2(0.5, 0.5), 0.4); PUT(q(g4.x)); PUT(q(g4.y)); PUT(q(g4.z)); PUT(q(g4.w));
    PUT(q(tex[uint2(3, 3)].bgra.x));
    out_[255] = n;
}
)HLSL";

struct ShaderModel5 : Scene {
    ShaderModel5()
        : Scene("shader model 5", "shaders",
                "DXBC against DXIL: one compute shader of some 130 operations (integer and bit operations, NaN and infinity rules, half floats, "
                "arrays, switches, groupshared memory, atomics, raw and typed buffers, texture loads, gathers and comparisons) compiled as "
                "cs_5_1 by d3dcompiler_47 and as cs_6_0 by DXC must give the same numbers. A square per result: green agrees, red differs") {}
    ID3D12RootSignature *rs = nullptr, *qrs;
    ID3D12PipelineState *pso[2], *quads;
    ID3D12Resource *out[2], *counts, *bytes, *more;
    std::vector<uint32_t> got[2];
    View views;
    size_t n = 0;
    std::string init() override
    {
        rs = root_signature(SM5_SRC);
        std::string src = SM5_SRC;
        Blob five = compile_sm5(src.c_str(), "cs", "cs_5_1");
        if (!five.ok()) {
            /* Wine's compiler lacks a few functions. */
            src = std::string("#define WINE\n#define reversebits(x) (x)\n#define isnan(x) ((x) != (x))\n") + src;
            five = compile_sm5(src.c_str(), "cs", "cs_5_1");
        }
        if (!five.ok()) return "unsupported: d3dcompiler_47 couldn't compile it: " + g.error.substr(0, 1500);
        pso[0] = compute_pso(rs, five);
        bool only = sm5_only;
        sm5_only = false;
        pso[1] = compute_pso(rs, compile(src.c_str(), "cs", "cs_6_0"));
        sm5_only = only;
        static const char *QUADS = "#define RS \"RootConstants(num32BitConstants=12, b0)\"\n";
        qrs = root_signature(QUADS);
        quads = graphics_pso(pso_desc(qrs, compile(QUADS, "quad", "vs_6_0"), compile(QUADS, "color_ps", "ps_6_0")));
        if (!pso[0] || !pso[1] || !quads) return "pipeline";
        views = alloc_view(6);
        ID3D12Resource *tex = texture(tex_desc(COLOR_FORMAT, 4, 4, 2), D3D12_RESOURCE_STATE_COPY_DEST);
        uint32_t texels[16];
        for (int i = 0; i < 16; i++) texels[i] = COL(i * 16, 255 - i * 10, (i * 37) & 255);
        uint32_t small[4] = {COL(10, 0, 0), COL(60, 0, 0), COL(110, 0, 0), COL(200, 0, 0)};
        upload_texture(tex, 0, texels, 16, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        upload_texture(tex, 1, small, 8, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        srv_2d(tex, view_at(views, 0));
        ID3D12Resource *single = texture(tex_desc(DXGI_FORMAT_R32_FLOAT, 4, 4), D3D12_RESOURCE_STATE_COPY_DEST);
        float depths[16];
        for (int i = 0; i < 16; i++) depths[i] = i / 16.0f;
        upload_texture(single, 0, depths, 16, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        srv_2d(single, view_at(views, 1));
        uint32_t words[8] = {0x11111111, 0x22222222, 0x33333333, 0x44444444, 55, 66, 77, 88};
        ID3D12Resource *data = upload(words, sizeof words);
        D3D12_SHADER_RESOURCE_VIEW_DESC sd = {DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        sd.Buffer = {0, 4, 0, D3D12_BUFFER_SRV_FLAG_RAW};
        g.dev->CreateShaderResourceView(data, &sd, view_at(views, 2).cpu);
        sd.Format = DXGI_FORMAT_R32_UINT;
        sd.Buffer = {4, 4, 0, D3D12_BUFFER_SRV_FLAG_NONE};
        g.dev->CreateShaderResourceView(data, &sd, view_at(views, 3).cpu);
        counts = texture(tex_desc(DXGI_FORMAT_R32_UINT, 4, 4, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        uav_2d(counts, view_at(views, 4));
        more = buffer(64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        bytes = buffer(64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER};
        ud.Buffer = {0, 16, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW};
        g.dev->CreateUnorderedAccessView(bytes, nullptr, &ud, view_at(views, 5).cpu);
        uint32_t args[8] = {5, 0, 0xffffff9c, 0x80001234};
        float f[4] = {0, -1.5f, 2.5f, 1e20f};
        memcpy(args + 4, f, sizeof f);
        uint32_t zeros[64] = {};
        ID3D12Resource *zero = upload(zeros, sizeof zeros);
        for (int k = 0; k < 2; k++) {
            out[k] = buffer(1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            immediate([&](ID3D12GraphicsCommandList *l) {
                barrier(l, bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                barrier(l, counts, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                l->CopyBufferRegion(bytes, 0, zero, 0, 64);
                barrier(l, more, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                l->CopyBufferRegion(more, 0, zero, 0, 64);
                barrier(l, more, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                barrier(l, bytes, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                barrier(l, counts, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            });
            View cpu = alloc_cpu_view();
            uav_2d(counts, cpu);
            immediate([&](ID3D12GraphicsCommandList *l) {
                bind_heaps(l);
                UINT none[4] = {};
                l->ClearUnorderedAccessViewUint(view_at(views, 4).gpu, cpu.cpu, counts, none, 0, nullptr);
                uav_barrier(l);
                l->SetComputeRootSignature(rs);
                l->SetPipelineState(pso[k]);
                l->SetComputeRoot32BitConstants(1, 8, args, 0);
                l->SetComputeRootUnorderedAccessView(2, out[k]->GetGPUVirtualAddress());
                l->SetComputeRootDescriptorTable(3, views.gpu);
                l->SetComputeRootUnorderedAccessView(4, more->GetGPUVirtualAddress());
                l->Dispatch(1, 1, 1);
            });
            auto b = read_buffer(out[k], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1024);
            got[k].resize(256);
            memcpy(got[k].data(), b.data(), 1024);
        }
        n = got[1][255];
        return "";
    }
    static bool same(uint32_t a, uint32_t b)
    {
        /* NaNs are NaNs, and rounded values may be one apart. */
        float fa, fb;
        memcpy(&fa, &a, 4), memcpy(&fb, &b, 4);
        return a == b || (fa != fa && fb != fb) || a - b == 1 || b - a == 1;
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(qrs);
        l->SetPipelineState(quads);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        for (size_t i = 0; i < 256; i++) {
            float x = (i % 16) / 16.0f, y = (i / 16) / 16.0f;
            uint32_t c = i >= n ? COL(30, 30, 30) : same(got[0][i], got[1][i]) ? COL(0, 255, 0) : COL(255, 0, 0);
            draw_quad(l, 0, quad(x + 0.004f, y + 0.004f, x + 0.0585f, y + 0.0585f, c));
        }
    }
    std::vector<Probe> probes() override { return {{0.03f, 0.03f, COL(0, 255, 0), 1, "first result"}}; }
    std::string verify() override
    {
        std::string bad;
        if (n < 100 || n > 255) bad = "DXIL wrote " + std::to_string(n) + " results; ";
        for (size_t i = 0; i < 256; i++) {
            if (same(got[0][i], got[1][i])) continue;
            char m[96];
            snprintf(m, sizeof m, "#%zu: DXBC %08x, DXIL %08x; ", i, got[0][i], got[1][i]);
            bad += m;
        }
        return bad;
    }
};
SCENE(ShaderModel5);
