/* Resources: formats, samplers, texture kinds, copies, root arguments, bindless, aliasing, bundles. */
#include "gallery.h"
#include <cmath>

static ID3D12PipelineState *quad_pso(ID3D12RootSignature *rs, const char *src, const char *ps, const char *ps_target = "ps_6_0",
                                     const std::function<void(D3D12_GRAPHICS_PIPELINE_STATE_DESC &)> &tweak = nullptr)
{
    auto d = pso_desc(rs, compile(src, "quad", ps_target[3] == '6' && ps_target[5] >= '6' ? "vs_6_6" : "vs_6_0"), compile(src, ps, ps_target));
    if (tweak) tweak(d);
    return graphics_pso(d);
}

static uint16_t half(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, e = (x >> 23) & 255, m = x & 0x7fffff;
    if (e == 0) return (uint16_t)sign;
    int he = (int)e - 127 + 15;
    return (uint16_t)(sign | (he << 10) | (m >> 13));
}

/* A 4x4 texture in `format`, filled by repeating one texel (or one block for BC). */
struct Swatch {
    const char *name;
    DXGI_FORMAT format;
    std::vector<uint8_t> texel; /* one texel, or one 4x4 block */
    bool block;
    uint32_t want;
    int tol;
};

static std::vector<uint8_t> bytes_of(const void *p, size_t n) { return std::vector<uint8_t>((const uint8_t *)p, (const uint8_t *)p + n); }
template <typename T> static std::vector<uint8_t> bytes(std::initializer_list<T> v) { return bytes_of(v.begin(), v.size() * sizeof(T)); }

/* BC7 mode 6, one colour: 7-bit endpoints with a shared low bit, all indices 0. */
static std::vector<uint8_t> bc7_solid(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    std::vector<uint8_t> blk(16, 0);
    int bit = 0;
    auto put = [&](uint32_t v, int n) {
        for (int i = 0; i < n; i++, bit++)
            if (v >> i & 1) blk[bit / 8] |= 1 << (bit % 8);
    };
    put(1 << 6, 7);
    for (uint8_t c : {r, g, b, a}) {
        put(c >> 1, 7);
        put(c >> 1, 7);
    }
    put(1, 1);
    put(1, 1);
    return blk;
}

static std::vector<Swatch> swatches()
{
    uint32_t rgb10 = 1023 | (512 << 10) | (0u << 20) | (3u << 30);
    uint32_t r11 = (15u << 6) | ((14u << 6) << 11) | (0u << 22);
    uint16_t h4[4] = {half(0), half(0.5f), half(1), half(1)};
    float f4[4] = {0.25f, 0.75f, 0.25f, 1};
    std::vector<uint8_t> bc1 = bytes<uint16_t>({0x001f, 0x001f, 0, 0});
    std::vector<uint8_t> bc3(16, 0);
    bc3[0] = bc3[1] = 255;
    uint16_t white565[4] = {0xffff, 0xffff, 0, 0};
    memcpy(&bc3[8], white565, 8);
    std::vector<uint8_t> bc4 = {128, 128, 0, 0, 0, 0, 0, 0};
    std::vector<uint8_t> bc5 = {0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0};
    return {
        {"R8G8B8A8_UNORM", DXGI_FORMAT_R8G8B8A8_UNORM, {255, 0, 0, 255}, false, COL(255, 0, 0), 1},
        {"R8G8B8A8_UNORM_SRGB (188 = 0.5 linear)", DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, {188, 188, 188, 255}, false, COL(128, 128, 128), 3},
        {"B8G8R8A8_UNORM", DXGI_FORMAT_B8G8R8A8_UNORM, {255, 0, 0, 255}, false, COL(0, 0, 255), 1},
        {"R10G10B10A2_UNORM", DXGI_FORMAT_R10G10B10A2_UNORM, bytes_of(&rgb10, 4), false, COL(255, 128, 0), 2},
        {"R11G11B10_FLOAT", DXGI_FORMAT_R11G11B10_FLOAT, bytes_of(&r11, 4), false, COL(255, 128, 0), 2},
        {"R16G16B16A16_FLOAT", DXGI_FORMAT_R16G16B16A16_FLOAT, bytes_of(h4, 8), false, COL(0, 128, 255), 2},
        {"R32G32B32A32_FLOAT", DXGI_FORMAT_R32G32B32A32_FLOAT, bytes_of(f4, 16), false, COL(64, 191, 64), 2},
        {"R16_UNORM", DXGI_FORMAT_R16_UNORM, bytes<uint16_t>({32768}), false, COL(128, 0, 0), 2},
        {"R8_UNORM", DXGI_FORMAT_R8_UNORM, {64}, false, COL(64, 0, 0), 1},
        {"R8G8_UNORM", DXGI_FORMAT_R8G8_UNORM, {0, 255}, false, COL(0, 255, 0), 1},
        {"B5G6R5_UNORM", DXGI_FORMAT_B5G6R5_UNORM, bytes<uint16_t>({0x07e0}), false, COL(0, 255, 0), 2},
        {"BC1_UNORM", DXGI_FORMAT_BC1_UNORM, bc1, true, COL(0, 0, 255), 2},
        {"BC3_UNORM", DXGI_FORMAT_BC3_UNORM, bc3, true, COL(255, 255, 255), 2},
        {"BC4_UNORM", DXGI_FORMAT_BC4_UNORM, bc4, true, COL(128, 0, 0), 2},
        {"BC5_UNORM", DXGI_FORMAT_BC5_UNORM, bc5, true, COL(0, 255, 0), 2},
        {"BC7_UNORM (mode 6)", DXGI_FORMAT_BC7_UNORM, bc7_solid(255, 0, 0, 255), true, COL(255, 0, 0), 3},
    };
}

static const char *FORMATS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=16)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2D t[16] : register(t0);
SamplerState s : register(s0);
float4 ps(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * 4), 3);
    float2 inner = frac(i.uv * 4);
    if (any(inner < 0.06) || any(inner > 0.94)) return float4(0.1, 0.1, 0.1, 1);
    float4 c = t[NonUniformResourceIndex(cell.y * 4 + cell.x)].Sample(s, inner);
    return float4(c.rgb, 1);
}
)HLSL";

struct Formats : Scene {
    Formats()
        : Scene("texture formats", "resources",
                "Sixteen 4x4 textures, one per format, each holding one known colour, sampled into a 4x4 grid: RGBA8, sRGB, BGRA8, "
                "RGB10A2, R11G11B10F, RGBA16F, RGBA32F, R16, R8, RG8, B5G6R5, BC1, BC3, BC4, BC5, BC7") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    View srvs;
    std::vector<Swatch> list = swatches();
    std::string failed;
    std::string init() override
    {
        rs = root_signature(FORMATS_SRC);
        pso = quad_pso(rs, FORMATS_SRC, "ps");
        if (!pso) return "pipeline";
        srvs = alloc_view(16);
        for (size_t i = 0; i < list.size(); i++) {
            Swatch &s = list[i];
            ID3D12Resource *t = texture(tex_desc(s.format, 4, 4), D3D12_RESOURCE_STATE_COPY_DEST);
            if (!t) {
                failed += std::string(failed.empty() ? "" : ", ") + s.name;
                continue;
            }
            std::vector<uint8_t> data;
            UINT row;
            if (s.block) {
                data = s.texel;
                row = (UINT)s.texel.size();
            } else {
                for (int k = 0; k < 16; k++) data.insert(data.end(), s.texel.begin(), s.texel.end());
                row = (UINT)s.texel.size() * 4;
            }
            upload_texture(t, 0, data.data(), row, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            srv_2d(t, view_at(srvs, (UINT)i));
        }
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootDescriptorTable(1, srvs.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        std::vector<Probe> p;
        for (size_t i = 0; i < list.size(); i++) p.push_back({(i % 4) * 0.25f + 0.125f, (i / 4) * 0.25f + 0.125f, list[i].want, list[i].tol, list[i].name});
        return p;
    }
    std::string verify() override { return failed.empty() ? "" : "couldn't create: " + failed; }
};
SCENE(Formats);

static const char *SAMPLERS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=3)), DescriptorTable(Sampler(s0, numDescriptors=6)), StaticSampler(s6, filter=FILTER_MIN_MAG_MIP_POINT), StaticSampler(s7, filter=FILTER_COMPARISON_MIN_MAG_MIP_POINT, comparisonFunc=COMPARISON_LESS)"
Texture2D t : register(t0);
Texture2D<float> depthish : register(t1);
Texture2D mips : register(t2);
SamplerState s[6] : register(s0);
SamplerState point_static : register(s6);
SamplerComparisonState cmp : register(s7);
float4 ps(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * float2(4, 2)), uint2(3, 1));
    uint k = cell.y * 4 + cell.x;
    float2 inner = frac(i.uv * float2(4, 2));
    if (any(inner < 0.06) || any(inner > 0.94)) return float4(0.1, 0.1, 0.1, 1);
    switch (k) {
    case 0: return t.SampleLevel(s[0], float2(1.75, 0.25), 0);  // wrap
    case 1: return t.SampleLevel(s[1], float2(1.75, 0.25), 0);  // mirror
    case 2: return t.SampleLevel(s[2], float2(1.75, 0.75), 0);  // clamp
    case 3: return t.SampleLevel(s[3], float2(1.75, 0.25), 0);  // border (white; clamp would give green)
    case 4: return t.SampleLevel(s[4], float2(0.5, 0.5), 0);    // linear
    case 5: return mips.SampleLevel(s[5], float2(0.5, 0.5), 0); // MinLOD 1
    case 6: return t.SampleLevel(point_static, float2(1.25, 1.25), 0);
    default: { float c = depthish.SampleCmpLevelZero(cmp, float2(0.5, 0.5), 0.25); return float4(c, c, c, 1); }
    }
}
)HLSL";

struct Samplers : Scene {
    Samplers()
        : Scene("samplers", "resources",
                "A 2x2 red/green/blue/white texture through heap samplers (WRAP, MIRROR, CLAMP, BORDER with a white border colour, "
                "LINEAR, MinLOD 1 on a 2-mip texture), a static sampler, and SampleCmp on an R32_FLOAT texture with a comparison sampler") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    View srvs, samps;
    std::string init() override
    {
        rs = root_signature(SAMPLERS_SRC);
        pso = quad_pso(rs, SAMPLERS_SRC, "ps");
        if (!pso) return "pipeline";
        srvs = alloc_view(3);
        samps = alloc_sampler(6);
        ID3D12Resource *t = texture(tex_desc(COLOR_FORMAT, 2, 2), D3D12_RESOURCE_STATE_COPY_DEST);
        uint32_t px[4] = {COL(255, 0, 0), COL(0, 255, 0), COL(0, 0, 255), COL(255, 255, 255)};
        upload_texture(t, 0, px, 8, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        srv_2d(t, view_at(srvs, 0));
        ID3D12Resource *d = texture(tex_desc(DXGI_FORMAT_R32_FLOAT, 2, 2), D3D12_RESOURCE_STATE_COPY_DEST);
        float half[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        upload_texture(d, 0, half, 8, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        srv_2d(d, view_at(srvs, 1));
        ID3D12Resource *m = texture(tex_desc(COLOR_FORMAT, 2, 2, 2), D3D12_RESOURCE_STATE_COPY_DEST);
        uint32_t m0[4] = {COL(255, 0, 0), COL(255, 0, 0), COL(255, 0, 0), COL(255, 0, 0)}, m1 = COL(0, 255, 0);
        upload_texture(m, 0, m0, 8, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_DEST);
        upload_texture(m, 1, &m1, 4, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        srv_2d(m, view_at(srvs, 2));
        auto sampler = [&](UINT i, D3D12_FILTER f, D3D12_TEXTURE_ADDRESS_MODE a, float min_lod) {
            D3D12_SAMPLER_DESC sd = {f, a, a, a, 0, 1, D3D12_COMPARISON_FUNC_NEVER, {1, 1, 1, 1}, min_lod, D3D12_FLOAT32_MAX};
            D3D12_CPU_DESCRIPTOR_HANDLE h = {samps.cpu.ptr + (SIZE_T)i * g.sampler_inc};
            g.dev->CreateSampler(&sd, h);
        };
        auto P = D3D12_FILTER_MIN_MAG_MIP_POINT;
        sampler(0, P, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0);
        sampler(1, P, D3D12_TEXTURE_ADDRESS_MODE_MIRROR, 0);
        sampler(2, P, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0);
        sampler(3, P, D3D12_TEXTURE_ADDRESS_MODE_BORDER, 0);
        sampler(4, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0);
        sampler(5, P, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 1);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootDescriptorTable(1, srvs.gpu);
        l->SetGraphicsRootDescriptorTable(2, samps.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        const char *what[8] = {"WRAP (u 1.75 -> 0.75)", "MIRROR (u 1.75 -> 0.25)", "CLAMP", "BORDER (opaque white)", "LINEAR (average)",
                               "MinLOD 1 (mip 1)", "static sampler, WRAP", "SampleCmp LESS 0.25 < 0.5"};
        uint32_t want[8] = {COL(0, 255, 0), COL(255, 0, 0), COL(255, 255, 255), COL(255, 255, 255), COL(128, 128, 128), COL(0, 255, 0), COL(255, 0, 0), COL(255, 255, 255)};
        std::vector<Probe> p;
        for (int i = 0; i < 8; i++) p.push_back({(i % 4) * 0.25f + 0.125f, (i / 4) * 0.5f + 0.25f, want[i], 3, what[i]});
        return p;
    }
};
SCENE(Samplers);

static const char *MINMAX_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), DescriptorTable(Sampler(s0, numDescriptors=5)), UAV(u0), StaticSampler(s5, filter=FILTER_MAXIMUM_MIN_MAG_LINEAR_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float> t : register(t0);
SamplerState s[5] : register(s0);
SamplerState max_static : register(s5);
RWStructuredBuffer<float> o : register(u0);
float value(uint k)
{
    switch (k) {
    case 0: return t.SampleLevel(s[0], float2(0.5, 0.5), 0);     // average, for comparison
    case 1: return t.SampleLevel(s[1], float2(0.5, 0.5), 0);     // minimum, point mip
    case 2: return t.SampleLevel(s[2], float2(0.5, 0.5), 0);     // maximum, point mip
    case 3: return t.SampleLevel(max_static, float2(0.5, 0.5), 0);
    case 4: return t.SampleLevel(s[1], float2(0.5, 0.5), 1);     // minimum of mip 1
    case 5: return t.SampleLevel(s[2], float2(0.375, 0.375), 0); // a texel's centre: the rest weigh 0
    case 6: return t.SampleLevel(s[3], float2(0.5, 0.5), 0.5);   // minimum across two mips
    default: return t.SampleLevel(s[4], float2(0.5, 0.5), 0.5);  // maximum across two mips
    }
}
[numthreads(1, 1, 1)]
void cs() { for (uint k = 0; k < 8; k++) o[k] = value(k); }
float4 ps(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * float2(4, 2)), uint2(3, 1));
    float2 inner = frac(i.uv * float2(4, 2));
    if (any(inner < 0.06) || any(inner > 0.94)) return float4(0.1, 0.1, 0.1, 1);
    return float4(value(cell.y * 4 + cell.x).xxx, 1);
}
)HLSL";

/* D3D12 has no capability of its own for these filters (feature level 12_0 implies them), and a
 * GPU without them may just average, so the scene samples once in a compute shader to find out. */
struct MinMaxFilters : Scene {
    MinMaxFilters()
        : Scene("min/max filters", "resources",
                "MINIMUM and MAXIMUM sampler filters, as depth pyramids use: the extreme of four texels with a point mip filter, from "
                "heap and static samplers, in mip 1, at a texel's centre (its neighbours weigh nothing), and across two mips") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso, *cs;
    View srv, samps;
    ID3D12Resource *out;
    /* Mip 0 is 1/16 to 16/16, so its centre touches 6, 7, 10 and 11; mip 1 is 0.25, 1, 0.5, 0.75. */
    static constexpr float WANT[8] = {8.5f / 16, 6.0f / 16, 11.0f / 16, 11.0f / 16, 0.25f, 6.0f / 16, 0.25f, 1.0f};
    std::string init() override
    {
        rs = root_signature(MINMAX_SRC);
        Blob c = compile(MINMAX_SRC, "cs", "cs_6_0");
        if (!rs || !c.ok()) return "shaders";
        cs = compute_pso(rs, c);
        pso = quad_pso(rs, MINMAX_SRC, "ps");
        if (!cs || !pso) return "pipeline";
        ID3D12Resource *t = texture(tex_desc(DXGI_FORMAT_R32_FLOAT, 4, 4, 2), D3D12_RESOURCE_STATE_COPY_DEST);
        float m0[16], m1[4] = {0.25f, 1.0f, 0.5f, 0.75f};
        for (int i = 0; i < 16; i++) m0[i] = (i + 1) / 16.0f;
        const auto SR = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        upload_texture(t, 0, m0, 16, D3D12_RESOURCE_STATE_COPY_DEST, SR);
        upload_texture(t, 1, m1, 8, D3D12_RESOURCE_STATE_COPY_DEST, SR);
        srv = alloc_view();
        srv_2d(t, srv);
        samps = alloc_sampler(5);
        const D3D12_FILTER f[5] = {D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT, D3D12_FILTER_MINIMUM_MIN_MAG_LINEAR_MIP_POINT,
                                   D3D12_FILTER_MAXIMUM_MIN_MAG_LINEAR_MIP_POINT, D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR,
                                   D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR};
        for (UINT i = 0; i < 5; i++) {
            auto a = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            D3D12_SAMPLER_DESC sd = {f[i], a, a, a, 0, 1, D3D12_COMPARISON_FUNC_NEVER, {}, 0, D3D12_FLOAT32_MAX};
            g.dev->CreateSampler(&sd, {samps.cpu.ptr + (SIZE_T)i * g.sampler_inc});
        }
        out = buffer(32, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        immediate([&](ID3D12GraphicsCommandList *l) {
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(cs);
            l->SetComputeRootDescriptorTable(1, srv.gpu);
            l->SetComputeRootDescriptorTable(2, samps.gpu);
            l->SetComputeRootUnorderedAccessView(3, out->GetGPUVirtualAddress());
            l->Dispatch(1, 1, 1);
        });
        std::vector<uint8_t> bytes = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 32);
        const float *got = (const float *)bytes.data();
        auto near_ = [](float a, float b) { return a - b < 0.01f && b - a < 0.01f; };
        if (near_(got[1], WANT[0]) && near_(got[2], WANT[0])) return "unsupported: this GPU averages with MINIMUM and MAXIMUM filters";
        for (int i = 0; i < 8; i++)
            if (!near_(got[i], WANT[i])) {
                char s[96];
                snprintf(s, sizeof s, "compute sample %d: got %.4f, expected %.4f", i, got[i], WANT[i]);
                return s;
            }
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        l->SetGraphicsRootDescriptorTable(2, samps.gpu);
        l->SetGraphicsRootUnorderedAccessView(3, out->GetGPUVirtualAddress());
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        const char *what[8] = {"linear (average)", "MINIMUM, point mip", "MAXIMUM, point mip", "MAXIMUM, static sampler", "MINIMUM in mip 1",
                               "MAXIMUM at a texel's centre", "MINIMUM across two mips", "MAXIMUM across two mips"};
        std::vector<Probe> p;
        for (int i = 0; i < 8; i++) {
            uint8_t v = (uint8_t)(WANT[i] * 255 + 0.5f);
            p.push_back({(i % 4) * 0.25f + 0.125f, (i / 4) * 0.5f + 0.25f, COL(v, v, v), 3, what[i]});
        }
        return p;
    }
};
SCENE(MinMaxFilters);

static const char *KINDS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=8)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2DArray arr : register(t0);
TextureCube cube : register(t1);
Texture3D vol : register(t2);
Texture2D mips : register(t3);
Texture2D clamped : register(t4);
Texture2DArray arr_view : register(t5);
Texture1D strip1d : register(t6);
Texture2D from_mip1 : register(t7);
SamplerState s : register(s0);
float4 ps(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * float2(4, 2)), uint2(3, 1));
    float2 inner = frac(i.uv * float2(4, 2));
    if (any(inner < 0.06) || any(inner > 0.94)) return float4(0.1, 0.1, 0.1, 1);
    switch (cell.y * 4 + cell.x) {
    case 0: return arr.SampleLevel(s, float3(0.5, 0.5, 2), 0);
    case 1: return cube.SampleLevel(s, float3(0, 1, 0), 0);
    case 2: return vol.SampleLevel(s, float3(0.5, 0.5, 0.75), 0);
    case 3: return mips.SampleLevel(s, float2(0.5, 0.5), 2);
    case 4: return clamped.SampleLevel(s, float2(0.5, 0.5), 0);
    case 5: return arr_view.SampleLevel(s, float3(0.5, 0.5, 0), 0);
    case 6: return strip1d.SampleLevel(s, 0.9, 0);
    default: return from_mip1.SampleLevel(s, float2(0.5, 0.5), 0);
    }
}
)HLSL";

struct TextureKinds : Scene {
    TextureKinds()
        : Scene("texture types", "resources",
                "2D array (slice 2), cube map (+Y face), 3D texture (second slice), mip 2 by SampleLevel, an SRV with "
                "ResourceMinLODClamp 1, an array SRV starting at slice 1, a 1D texture, and an SRV with MostDetailedMip 1") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    View srvs;
    std::string init() override
    {
        rs = root_signature(KINDS_SRC);
        pso = quad_pso(rs, KINDS_SRC, "ps");
        if (!pso) return "pipeline";
        srvs = alloc_view(8);
        auto fill = [](ID3D12Resource *t, UINT sub, UINT n, uint32_t c, D3D12_RESOURCE_STATES after) {
            std::vector<uint32_t> px(n, c);
            UINT row = t->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D ? n * 4 : (UINT)sqrt((double)n) * 4;
            upload_texture(t, sub, px.data(), row, D3D12_RESOURCE_STATE_COPY_DEST, after);
        };
        const auto SR = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, CD = D3D12_RESOURCE_STATE_COPY_DEST;
        uint32_t R = COL(255, 0, 0), G = COL(0, 255, 0), B = COL(0, 0, 255), Y = COL(255, 255, 0), C = COL(0, 255, 255), M = COL(255, 0, 255);
        D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Format = COLOR_FORMAT;
        /* 0: array of three, R G B */
        ID3D12Resource *arr = texture(tex_desc(COLOR_FORMAT, 2, 2, 1, 3), CD);
        uint32_t ac[3] = {R, G, B};
        for (UINT s = 0; s < 3; s++) fill(arr, s, 4, ac[s], s == 2 ? SR : CD);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Texture2DArray = {0, 1, 0, 3, 0, 0};
        g.dev->CreateShaderResourceView(arr, &d, view_at(srvs, 0).cpu);
        /* 1: cube, faces +X -X +Y -Y +Z -Z */
        ID3D12Resource *cube = texture(tex_desc(COLOR_FORMAT, 2, 2, 1, 6), CD);
        uint32_t cc[6] = {R, G, Y, B, C, M};
        for (UINT s = 0; s < 6; s++) fill(cube, s, 4, cc[s], s == 5 ? SR : CD);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        d.TextureCube = {0, 1, 0};
        g.dev->CreateShaderResourceView(cube, &d, view_at(srvs, 1).cpu);
        /* 2: 3D 2x2x2, slice 0 red, slice 1 green */
        ID3D12Resource *vol = texture(tex_desc(COLOR_FORMAT, 2, 2, 1, 2, D3D12_RESOURCE_FLAG_NONE, 1, D3D12_RESOURCE_DIMENSION_TEXTURE3D), CD);
        uint32_t vx[8] = {R, R, R, R, G, G, G, G};
        upload_texture(vol, 0, vx, 8, CD, SR);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        d.Texture3D = {0, 1, 0};
        g.dev->CreateShaderResourceView(vol, &d, view_at(srvs, 2).cpu);
        /* 3, 4, 7: 4x4 with three mips R G B */
        ID3D12Resource *mips = texture(tex_desc(COLOR_FORMAT, 4, 4, 3), CD);
        fill(mips, 0, 16, R, CD);
        fill(mips, 1, 4, G, CD);
        fill(mips, 2, 1, B, SR);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Texture2D = {0, 3, 0, 0};
        g.dev->CreateShaderResourceView(mips, &d, view_at(srvs, 3).cpu);
        d.Texture2D = {0, 3, 0, 1.0f};
        g.dev->CreateShaderResourceView(mips, &d, view_at(srvs, 4).cpu);
        d.Texture2D = {1, 2, 0, 0};
        g.dev->CreateShaderResourceView(mips, &d, view_at(srvs, 7).cpu);
        /* 5: the array from slice 1 */
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Texture2DArray = {0, 1, 1, 2, 0, 0};
        g.dev->CreateShaderResourceView(arr, &d, view_at(srvs, 5).cpu);
        /* 6: 1D of four, last one yellow */
        ID3D12Resource *line = texture(tex_desc(COLOR_FORMAT, 4, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE, 1, D3D12_RESOURCE_DIMENSION_TEXTURE1D), CD);
        uint32_t lx[4] = {R, G, B, Y};
        upload_texture(line, 0, lx, 16, CD, SR);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
        d.Texture1D = {0, 1, 0};
        g.dev->CreateShaderResourceView(line, &d, view_at(srvs, 6).cpu);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootDescriptorTable(1, srvs.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        const char *what[8] = {"array slice 2", "cube +Y face", "3D second slice", "mip 2", "MinLODClamp 1 -> mip 1",
                               "array SRV from slice 1", "1D texel 3", "MostDetailedMip 1"};
        uint32_t want[8] = {COL(0, 0, 255), COL(255, 255, 0), COL(0, 255, 0), COL(0, 0, 255), COL(0, 255, 0), COL(0, 255, 0), COL(255, 255, 0), COL(0, 255, 0)};
        std::vector<Probe> p;
        for (int i = 0; i < 8; i++) p.push_back({(i % 4) * 0.25f + 0.125f, (i / 4) * 0.5f + 0.25f, want[i], 1, what[i]});
        return p;
    }
};
SCENE(TextureKinds);

static const char *SHOW4_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=4)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2D t[4] : register(t0);
SamplerState s : register(s0);
float4 ps(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * 2), 1);
    float2 inner = frac(i.uv * 2);
    if (any(inner < 0.03) || any(inner > 0.97)) return float4(0.1, 0.1, 0.1, 1);
    uint k = cell.y * 2 + cell.x;
    return k == 0 ? t[0].Sample(s, inner) : k == 1 ? t[1].Sample(s, inner) : k == 2 ? t[2].Sample(s, inner) : t[3].Sample(s, inner);
}
)HLSL";

struct Copies : Scene {
    Copies()
        : Scene("copies", "resources",
                "CopyTextureRegion from a buffer into part of a texture (A), a texture-to-texture box copy (A into B), CopyBufferRegion then "
                "a copy from a buffer footprint at an offset (C), and CopyResource (C into D), redone every frame") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *a, *b, *c, *d, *blue, *red, *green, *yellow, *staging;
    View srvs;
    std::string init() override
    {
        rs = root_signature(SHOW4_SRC);
        pso = quad_pso(rs, SHOW4_SRC, "ps");
        if (!pso) return "pipeline";
        const auto SR = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        a = texture(tex_desc(COLOR_FORMAT, 8, 8), SR);
        b = texture(tex_desc(COLOR_FORMAT, 8, 8), SR);
        c = texture(tex_desc(COLOR_FORMAT, 8, 8), SR);
        d = texture(tex_desc(COLOR_FORMAT, 8, 8), SR);
        auto rows = [](uint32_t col, UINT w, UINT h) {
            std::vector<uint8_t> v(256 * h, 0);
            for (UINT y = 0; y < h; y++)
                for (UINT x = 0; x < w; x++) memcpy(&v[y * 256 + x * 4], &col, 4);
            return v;
        };
        auto bv = rows(COL(0, 0, 255), 8, 8), rv = rows(COL(255, 0, 0), 4, 4), gv = rows(COL(0, 255, 0), 8, 8), yv = rows(COL(255, 255, 0), 8, 8);
        blue = upload(bv.data(), bv.size());
        red = upload(rv.data(), rv.size());
        green = upload(gv.data(), gv.size());
        /* yellow sits 512 bytes into its buffer, as CopyBufferRegion leaves it in `staging` */
        std::vector<uint8_t> yb(512 + yv.size(), 0);
        memcpy(&yb[512], yv.data(), yv.size());
        yellow = upload(yb.data(), yb.size());
        staging = buffer(yb.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        srvs = alloc_view(4);
        ID3D12Resource *all[4] = {a, b, c, d};
        for (int i = 0; i < 4; i++) srv_2d(all[i], view_at(srvs, i));
        return "";
    }
    static D3D12_TEXTURE_COPY_LOCATION from_buffer(ID3D12Resource *buf, UINT64 offset, UINT w, UINT h)
    {
        D3D12_TEXTURE_COPY_LOCATION l = {buf, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        l.PlacedFootprint = {offset, {COLOR_FORMAT, w, h, 1, 256}};
        return l;
    }
    static D3D12_TEXTURE_COPY_LOCATION sub0(ID3D12Resource *t)
    {
        D3D12_TEXTURE_COPY_LOCATION l = {t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        l.SubresourceIndex = 0;
        return l;
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        const auto SR = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, CD = D3D12_RESOURCE_STATE_COPY_DEST, CS = D3D12_RESOURCE_STATE_COPY_SOURCE;
        for (auto *t : {a, b, c, d}) barrier(l, t, SR, CD);
        auto da = sub0(a), db = sub0(b), dc = sub0(c), dd = sub0(d);
        auto sb = from_buffer(blue, 0, 8, 8), sr = from_buffer(red, 0, 4, 4), sg = from_buffer(green, 0, 8, 8);
        l->CopyTextureRegion(&da, 0, 0, 0, &sb, nullptr);
        l->CopyTextureRegion(&da, 4, 4, 0, &sr, nullptr);
        l->CopyTextureRegion(&db, 0, 0, 0, &sg, nullptr);
        barrier(l, a, CD, CS);
        D3D12_BOX box = {4, 4, 0, 8, 8, 1};
        l->CopyTextureRegion(&db, 0, 0, 0, &da, &box);
        l->CopyBufferRegion(staging, 0, yellow, 0, 512 + 256 * 8);
        barrier(l, staging, CD, CS);
        auto sy = from_buffer(staging, 512, 8, 8);
        l->CopyTextureRegion(&dc, 0, 0, 0, &sy, nullptr);
        barrier(l, staging, CS, CD);
        barrier(l, c, CD, CS);
        l->CopyResource(d, c);
        barrier(l, a, CS, SR);
        barrier(l, b, CD, SR);
        barrier(l, c, CS, SR);
        barrier(l, d, CD, SR);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootDescriptorTable(1, srvs.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        return {{0.12f, 0.12f, COL(0, 0, 255), 1, "A: whole copy from a buffer"},
                {0.38f, 0.38f, COL(255, 0, 0), 1, "A: 4x4 copied in at (4, 4)"},
                {0.62f, 0.12f, COL(255, 0, 0), 1, "B: box copied from A"},
                {0.88f, 0.38f, COL(0, 255, 0), 1, "B: outside the box"},
                {0.25f, 0.75f, COL(255, 255, 0), 1, "C: from a buffer footprint at offset 512"},
                {0.75f, 0.75f, COL(255, 255, 0), 1, "D: CopyResource of C"}};
    }
};
SCENE(Copies);

static const char *ROOT_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), CBV(b1), SRV(t0), UAV(u0), DescriptorTable(CBV(b2), SRV(t1))"
cbuffer Root : register(b1) { float4 root_color; };
StructuredBuffer<float4> root_srv : register(t0);
RWStructuredBuffer<uint> root_uav : register(u0);
cbuffer Table : register(b2) { float4 table_color; };
StructuredBuffer<float4> table_srv : register(t1);
float4 ps(VOut i) : SV_Target
{
    uint k = (uint)Q.pad.x;
    if (k == 0) return Q.color;
    if (k == 1) return root_color;
    if (k == 2) return root_srv[1];
    InterlockedAdd(root_uav[0], 1);
    return table_color + table_srv[0];
}
)HLSL";

struct RootArguments : Scene {
    RootArguments()
        : Scene("root arguments", "resources",
                "Each quadrant from a different binding: root constants, a root CBV, a root SRV (structured buffer, element 1), and a "
                "descriptor table (CBV + SRV, added); the last also counts its pixels through a root UAV") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *cb, *sb, *uav, *tcb, *tsb;
    View table;
    std::string init() override
    {
        rs = root_signature(ROOT_SRC);
        pso = quad_pso(rs, ROOT_SRC, "ps");
        if (!pso) return "pipeline";
        float green[64] = {0, 1, 0, 1};
        cb = upload(green, 256);
        float sbuf[8] = {0, 0, 0, 0, 0, 0, 1, 1};
        sb = upload(sbuf, sizeof sbuf);
        float tc[64] = {1, 0, 0, 1};
        tcb = upload(tc, 256);
        float ts[4] = {0, 1, 0, 0};
        tsb = upload(ts, sizeof ts);
        uav = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        table = alloc_view(2);
        D3D12_CONSTANT_BUFFER_VIEW_DESC cd = {tcb->GetGPUVirtualAddress(), 256};
        g.dev->CreateConstantBufferView(&cd, table.cpu);
        D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
        sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Buffer = {0, 1, 16, D3D12_BUFFER_SRV_FLAG_NONE};
        g.dev->CreateShaderResourceView(tsb, &sd, view_at(table, 1).cpu);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->SetGraphicsRootConstantBufferView(1, cb->GetGPUVirtualAddress());
        l->SetGraphicsRootShaderResourceView(2, sb->GetGPUVirtualAddress());
        l->SetGraphicsRootUnorderedAccessView(3, uav->GetGPUVirtualAddress());
        l->SetGraphicsRootDescriptorTable(4, table.gpu);
        uint32_t zero = 0;
        (void)zero;
        for (int k = 0; k < 4; k++) {
            float x = (k % 2) * 0.5f, y = (k / 2) * 0.5f;
            QuadArgs q = quad(x, y, x + 0.5f, y + 0.5f, COL(255, 0, 255));
            q.pad[0] = (float)k;
            draw_quad(l, 0, q);
        }
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(255, 0, 255), 1, "root constants"},
                {0.75f, 0.25f, COL(0, 255, 0), 1, "root CBV"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "root SRV element 1"},
                {0.75f, 0.75f, COL(255, 255, 0), 1, "table CBV + table SRV"}};
    }
    std::string verify() override
    {
        auto v = read_buffer(uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 4);
        uint32_t n;
        memcpy(&n, v.data(), 4);
        return n > 0 ? "" : "the root UAV counted no pixels";
    }
};
SCENE(RootArguments);

static const char *BINDLESS_SRC = R"HLSL(
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, space=1, numDescriptors=unbounded)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2D tables[] : register(t0, space1);
SamplerState s : register(s0);
float4 heap(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * 4), 3);
    Texture2D t = ResourceDescriptorHeap[(uint)Q.pad.x + cell.y * 4 + cell.x];
    return t.Sample(s, 0.5);
}
float4 table(VOut i) : SV_Target
{
    uint2 cell = min(uint2(i.uv * 4), 3);
    return tables[NonUniformResourceIndex(cell.y * 4 + cell.x)].Sample(s, 0.5);
}
)HLSL";

struct Bindless : Scene {
    Bindless()
        : Scene("bindless", "resources",
                "Sixteen 1x1 textures picked per pixel: top half through SM 6.6 ResourceDescriptorHeap[] (no table), bottom half through "
                "an unbounded descriptor range with NonUniformResourceIndex") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *heap, *table;
    View srvs;
    static uint32_t color(int i) { return COL((i & 1) * 255, ((i >> 1) & 1) * 255, ((i >> 2) & 1) * 255 | ((i >> 3) & 1) * 128); }
    std::string init() override
    {
        D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_6};
        if (!feature(D3D12_FEATURE_SHADER_MODEL, sm) || sm.HighestShaderModel < D3D_SHADER_MODEL_6_6)
            return "unsupported: shader model 6.6 (ResourceDescriptorHeap)";
        rs = root_signature(BINDLESS_SRC);
        heap = quad_pso(rs, BINDLESS_SRC, "heap", "ps_6_6");
        table = quad_pso(rs, BINDLESS_SRC, "table", "ps_6_6");
        if (!heap || !table) return "pipeline";
        srvs = alloc_view(16);
        for (int i = 0; i < 16; i++) srv_2d(solid_texture(color(i), 1, 1), view_at(srvs, i));
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetGraphicsRootDescriptorTable(1, srvs.gpu);
        QuadArgs top = quad(0, 0, 1, 0.5f, 0), bottom = quad(0, 0.5f, 1, 1, 0);
        top.pad[0] = (float)srvs.index;
        /* Each half shows all sixteen squeezed vertically. */
        l->SetPipelineState(heap);
        draw_quad(l, 0, top);
        l->SetPipelineState(table);
        draw_quad(l, 0, bottom);
    }
    std::vector<Probe> probes() override
    {
        std::vector<Probe> p;
        for (int i : {0, 5, 10, 15}) {
            float x = (i % 4) * 0.25f + 0.125f, y = (i / 4) * 0.125f + 0.0625f;
            p.push_back({x, y, color(i), 1, "heap-indexed texture"});
            p.push_back({x, y + 0.5f, color(i), 1, "unbounded-table texture"});
        }
        return p;
    }
};
SCENE(Bindless);

static const char *ALIAS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2D t : register(t0);
SamplerState s : register(s0);
float4 show(VOut i) : SV_Target { return t.Sample(s, i.uv); }
)HLSL";

struct Aliasing : Scene {
    Aliasing()
        : Scene("aliasing", "resources",
                "Two placed render targets at the same offset of one heap: draw into A, aliasing barrier, clear B and draw into its left "
                "half, then show B") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *draw, *show;
    ID3D12Heap *heap;
    ID3D12Resource *a, *b;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_a, rtv_b;
    View srv;
    std::string init() override
    {
        rs = root_signature(ALIAS_SRC);
        draw = quad_pso(rs, ALIAS_SRC, "color_ps");
        show = quad_pso(rs, ALIAS_SRC, "show");
        if (!draw || !show) return "pipeline";
        D3D12_HEAP_DESC hd = {1 << 20, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES};
        if (FAILED(g.dev->CreateHeap(&hd, IID_ID3D12Heap, (void **)&heap))) return "CreateHeap";
        auto desc = tex_desc(COLOR_FORMAT, 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        if (FAILED(g.dev->CreatePlacedResource(heap, 0, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_ID3D12Resource, (void **)&a)) ||
            FAILED(g.dev->CreatePlacedResource(heap, 0, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_ID3D12Resource, (void **)&b)))
            return "CreatePlacedResource";
        rtv_a = alloc_rtv();
        rtv_b = alloc_rtv();
        g.dev->CreateRenderTargetView(a, nullptr, rtv_a);
        g.dev->CreateRenderTargetView(b, nullptr, rtv_b);
        srv = alloc_view();
        srv_2d(b, srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float time) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(draw);
        viewport(l, 0, 0, 64, 64);
        l->OMSetRenderTargets(1, &rtv_a, FALSE, nullptr);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(255, 0, 0)));
        D3D12_RESOURCE_BARRIER ab = {};
        ab.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
        ab.Aliasing = {a, b};
        l->ResourceBarrier(1, &ab);
        float blue[4] = {0, 0, 1, 1};
        l->ClearRenderTargetView(rtv_b, blue, 0, nullptr);
        l->OMSetRenderTargets(1, &rtv_b, FALSE, nullptr);
        float w = 0.5f + 0.1f * sinf(time);
        draw_quad(l, 0, quad(0, 0, w, 1, COL(0, 255, 0)));
        barrier(l, b, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        viewport(l, t);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
        barrier(l, b, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        ab.Aliasing = {b, a};
        l->ResourceBarrier(1, &ab);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.5f, COL(0, 255, 0), 1, "drawn into B"}, {0.75f, 0.5f, COL(0, 0, 255), 1, "B's clear (not A's red)"}};
    }
};
SCENE(Aliasing);

static const char *BUNDLE_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
)HLSL";

struct Bundles : Scene {
    Bundles()
        : Scene("bundles", "resources",
                "A bundle that sets a pipeline and draws a quad, executed twice with different root constants set by the direct list "
                "(bundles inherit root arguments)") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12CommandAllocator *alloc;
    ID3D12GraphicsCommandList *bundle;
    std::string init() override
    {
        rs = root_signature(BUNDLE_SRC);
        pso = quad_pso(rs, BUNDLE_SRC, "color_ps");
        if (!pso) return "pipeline";
        if (FAILED(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_BUNDLE, IID_ID3D12CommandAllocator, (void **)&alloc)) ||
            FAILED(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_BUNDLE, alloc, pso, IID_ID3D12GraphicsCommandList, (void **)&bundle)))
            return "unsupported: bundle command lists";
        bundle->SetGraphicsRootSignature(rs);
        bundle->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        bundle->DrawInstanced(4, 1, 0, 0);
        bundle->Close();
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        QuadArgs a = quad(0, 0, 0.5f, 1, COL(255, 128, 0)), b = quad(0.5f, 0, 1, 1, COL(0, 128, 255));
        l->SetGraphicsRoot32BitConstants(0, 12, &a, 0);
        l->ExecuteBundle(bundle);
        l->SetGraphicsRoot32BitConstants(0, 12, &b, 0);
        l->ExecuteBundle(bundle);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.5f, COL(255, 128, 0), 1, "first execution"}, {0.75f, 0.5f, COL(0, 128, 255), 1, "second execution"}};
    }
};
SCENE(Bundles);
