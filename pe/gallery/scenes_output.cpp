/* Output merger: blending, MRT, MSAA, alpha-to-coverage, logic ops, conservative rasterization. */
#include "gallery.h"
#include <cmath>

static const char *QUAD_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
)HLSL";

static ID3D12PipelineState *quad_pso(ID3D12RootSignature *rs, const char *src, const char *ps,
                                     const std::function<void(D3D12_GRAPHICS_PIPELINE_STATE_DESC &)> &tweak = nullptr)
{
    auto d = pso_desc(rs, compile(src, "quad", "vs_6_0"), compile(src, ps, "ps_6_0"));
    if (tweak) tweak(d);
    return graphics_pso(d);
}

struct BlendCase {
    const char *what;
    D3D12_BLEND src, dst;
    D3D12_BLEND_OP op;
    D3D12_BLEND src_a, dst_a;
    UINT8 mask;
    uint32_t color;
    uint32_t want;
};

/* Over a 50% grey background (alpha 1). */
static const BlendCase BLENDS[8] = {
    {"SRC_ALPHA / INV_SRC_ALPHA, alpha 0.25", D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COLA(255, 0, 0, 64), COLA(159, 96, 96, 64)},
    {"ONE / ONE (additive)", D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COL(64, 0, 128), COL(192, 128, 255)},
    {"MIN", D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_OP_MIN, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COL(255, 64, 191), COL(128, 64, 128)},
    {"BLEND_FACTOR / INV_BLEND_FACTOR (0.5)", D3D12_BLEND_BLEND_FACTOR, D3D12_BLEND_INV_BLEND_FACTOR, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COL(255, 255, 0), COL(191, 191, 64)},
    {"write mask: red only", D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_COLOR_WRITE_ENABLE_RED, COL(0, 255, 255), COL(0, 128, 128)},
    {"MAX", D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_OP_MAX, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COL(64, 255, 64), COL(128, 255, 128)},
    {"REV_SUBTRACT (dest - src)", D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_OP_REV_SUBTRACT, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COL(64, 64, 64), COL(64, 64, 64)},
    {"separate alpha: colour kept, alpha replaced", D3D12_BLEND_ZERO, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15, COLA(0, 0, 0, 128), COLA(128, 128, 128, 128)},
};

struct BlendScene : Scene {
    BlendScene()
        : Scene("blend", "output merger",
                "Eight blend states over 50% grey: alpha, additive, MIN, MAX, REV_SUBTRACT, blend factor (OMSetBlendFactor), a red-only "
                "write mask, and a separate alpha blend") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *opaque, *pso[8];
    std::string init() override
    {
        rs = root_signature(QUAD_SRC);
        opaque = quad_pso(rs, QUAD_SRC, "color_ps");
        for (int i = 0; i < 8; i++) {
            const BlendCase &b = BLENDS[i];
            pso[i] = quad_pso(rs, QUAD_SRC, "color_ps", [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
                auto &r = d.BlendState.RenderTarget[0];
                r.BlendEnable = TRUE;
                r.SrcBlend = b.src;
                r.DestBlend = b.dst;
                r.BlendOp = b.op;
                r.SrcBlendAlpha = b.src_a;
                r.DestBlendAlpha = b.dst_a;
                r.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                r.RenderTargetWriteMask = b.mask;
            });
            if (!pso[i]) return std::string("pipeline for ") + b.what;
        }
        return opaque ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(opaque);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(128, 128, 128)));
        float f[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        l->OMSetBlendFactor(f);
        for (int i = 0; i < 8; i++) {
            l->SetPipelineState(pso[i]);
            float x = (i % 4) * 0.25f, y = (i / 4) * 0.5f;
            draw_quad(l, 0, quad(x, y, x + 0.25f, y + 0.5f, BLENDS[i].color));
        }
    }
    std::vector<Probe> probes() override
    {
        std::vector<Probe> p;
        for (int i = 0; i < 8; i++) p.push_back({(i % 4) * 0.25f + 0.125f, (i / 4) * 0.5f + 0.25f, BLENDS[i].want, 3, BLENDS[i].what});
        return p;
    }
};
SCENE(BlendScene);

static const char *DUAL_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
struct Two { float4 color : SV_Target0; float4 factor : SV_Target1; };
Two dual(VOut i) { Two o; o.color = float4(0.25, 0, 0, 1); o.factor = float4(1, 0.5, 0, 1); return o; }
)HLSL";

struct DualSource : Scene {
    DualSource()
        : Scene("dual-source blend", "output merger",
                "SV_Target0 + destination x SV_Target1 (SrcBlend ONE, DestBlend SRC1_COLOR) over 50% grey") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *opaque, *pso;
    std::string init() override
    {
        rs = root_signature(DUAL_SRC);
        opaque = quad_pso(rs, DUAL_SRC, "color_ps");
        pso = quad_pso(rs, DUAL_SRC, "dual", [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            auto &r = d.BlendState.RenderTarget[0];
            r.BlendEnable = TRUE;
            r.SrcBlend = D3D12_BLEND_ONE;
            r.DestBlend = D3D12_BLEND_SRC1_COLOR;
            r.BlendOp = D3D12_BLEND_OP_ADD;
            r.SrcBlendAlpha = D3D12_BLEND_ONE;
            r.DestBlendAlpha = D3D12_BLEND_ZERO;
            r.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        });
        return opaque && pso ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float time) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(opaque);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(128, 128, 128)));
        l->SetPipelineState(pso);
        float s = 0.1f * sinf(time);
        draw_quad(l, 0, quad(0.1f + s, 0.1f, 0.9f + s, 0.9f, 0));
    }
    std::vector<Probe> probes() override
    {
        return {{0.5f, 0.5f, COL(192, 64, 0), 3, "0.25 + 0.5 x (1, 0.5, 0)"}, {0.05f, 0.05f, COL(128, 128, 128), 1, "background"}};
    }
};
SCENE(DualSource);

static const char *MRT_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=4)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
struct Four { float4 a : SV_Target0; float4 b : SV_Target1; float c : SV_Target2; float2 d : SV_Target3; };
Four write(VOut i) { Four o; o.a = float4(1, 0, 0, 1); o.b = float4(0, 1, 0, 1); o.c = 0.5; o.d = float2(0.25, 0.75); return o; }
Texture2D t[4] : register(t0);
SamplerState s : register(s0);
float4 show(VOut i) : SV_Target
{
    uint k = (i.uv.x >= 0.5 ? 1 : 0) + (i.uv.y >= 0.5 ? 2 : 0);
    float4 v = k == 0 ? t[0].Sample(s, i.uv) : k == 1 ? t[1].Sample(s, i.uv) : k == 2 ? t[2].Sample(s, i.uv) : t[3].Sample(s, i.uv);
    if (k == 2) v = float4(v.r, v.r, v.r, 1);
    if (k == 3) v = float4(v.r, v.g, 0, 1);
    return v;
}
)HLSL";

struct Mrt : Scene {
    Mrt()
        : Scene("multiple render targets", "output merger",
                "One draw into four render targets of different formats (RGBA8, RGBA16F, R32F, RG8), then each sampled into a quadrant") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *write, *show;
    ID3D12Resource *rt[4];
    D3D12_CPU_DESCRIPTOR_HANDLE rtv[4];
    View srvs;
    DXGI_FORMAT formats[4] = {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8G8_UNORM};
    std::string init() override
    {
        rs = root_signature(MRT_SRC);
        write = quad_pso(rs, MRT_SRC, "write", [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.NumRenderTargets = 4;
            for (int i = 0; i < 4; i++) d.RTVFormats[i] = formats[i];
        });
        show = quad_pso(rs, MRT_SRC, "show");
        if (!write || !show) return "pipeline";
        srvs = alloc_view(4);
        for (int i = 0; i < 4; i++) {
            rt[i] = texture(tex_desc(formats[i], 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            if (!rt[i]) return "render target";
            rtv[i] = alloc_rtv();
            g.dev->CreateRenderTargetView(rt[i], nullptr, rtv[i]);
            srv_2d(rt[i], view_at(srvs, i));
        }
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        for (auto *r : rt) barrier(l, r, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        l->OMSetRenderTargets(4, rtv, FALSE, nullptr);
        viewport(l, 0, 0, 64, 64);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(write);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
        for (auto *r : rt) barrier(l, r, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        viewport(l, t);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srvs.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(255, 0, 0), 1, "RGBA8 target"},
                {0.75f, 0.25f, COL(0, 255, 0), 1, "RGBA16F target"},
                {0.25f, 0.75f, COL(128, 128, 128), 2, "R32F target (0.5)"},
                {0.75f, 0.75f, COL(64, 191, 0), 2, "RG8 target (0.25, 0.75)"}};
    }
};
SCENE(Mrt);

static const char *MSAA_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2D t : register(t0);
SamplerState s : register(s0);
float4 show(VOut i) : SV_Target { return t.Sample(s, i.uv); }
float4 tri(VOut i) : SV_Target { return float4(1, 1, 1, 1); }
float4 half_alpha(VOut i) : SV_Target { return float4(1, 1, 1, 0.5); }
)HLSL";

/* Draws into a 4x MSAA texture, resolves it and shows the result. */
struct MsaaBase : Scene {
    using Scene::Scene;
    ID3D12RootSignature *rs;
    ID3D12PipelineState *draw, *show;
    ID3D12Resource *ms, *resolved;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv;
    View srv;
    std::string setup(const char *ps, bool a2c)
    {
        rs = root_signature(MSAA_SRC);
        draw = quad_pso(rs, MSAA_SRC, ps, [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.SampleDesc.Count = 4;
            d.BlendState.AlphaToCoverageEnable = a2c;
        });
        show = quad_pso(rs, MSAA_SRC, "show");
        if (!draw || !show) return "pipeline";
        D3D12_CLEAR_VALUE c = {COLOR_FORMAT, {0, 0, 0, 1}};
        ms = texture(tex_desc(COLOR_FORMAT, 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 4), D3D12_RESOURCE_STATE_RESOLVE_SOURCE, &c);
        resolved = texture(tex_desc(COLOR_FORMAT, 64, 64), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        if (!ms || !resolved) return "textures";
        rtv = alloc_rtv();
        g.dev->CreateRenderTargetView(ms, nullptr, rtv);
        srv = alloc_view();
        srv_2d(resolved, srv);
        return "";
    }
    virtual void shape(ID3D12GraphicsCommandList *l, float time) = 0;
    void render(ID3D12GraphicsCommandList *l, const Target &t, float time) override
    {
        barrier(l, ms, D3D12_RESOURCE_STATE_RESOLVE_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float black[4] = {0, 0, 0, 1};
        l->ClearRenderTargetView(rtv, black, 0, nullptr);
        l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        viewport(l, 0, 0, 64, 64);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(draw);
        shape(l, time);
        barrier(l, ms, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        barrier(l, resolved, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        l->ResolveSubresource(resolved, 0, ms, 0, COLOR_FORMAT);
        barrier(l, resolved, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        viewport(l, t);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
};

struct Msaa : MsaaBase {
    Msaa()
        : MsaaBase("MSAA resolve", "output merger",
                   "A rotating quad drawn into a 4x multisampled 64x64 target, ResolveSubresource to a plain texture, shown with point "
                   "sampling: edges come out in between") {}
    std::string init() override { return setup("tri", false); }
    void shape(ID3D12GraphicsCommandList *l, float time) override
    {
        /* A slightly rotated square: its edges cut pixels partway. */
        QuadArgs q = quad(0.2f, 0.2f, 0.8f, 0.8f, COL(255, 255, 255));
        (void)time;
        draw_quad(l, 0, q);
        /* A thin sliver across pixel centres' gaps, for partial coverage. */
        draw_quad(l, 0, quad(0.1f, 0.0f, 0.1f + 0.4f / 64, 1, COL(255, 255, 255)));
    }
    std::vector<Probe> probes() override
    {
        return {{0.5f, 0.5f, COL(255, 255, 255), 1, "inside"}, {0.95f, 0.05f, COL(0, 0, 0), 1, "outside"}};
    }
    std::string verify() override
    {
        auto px = read_texture(resolved, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        int partial = 0;
        for (auto p : px) partial += (p & 255) > 10 && (p & 255) < 245;
        return partial >= 32 ? "" : "the resolve averaged no samples (" + std::to_string(partial) + " partly covered pixels, want a column of 64)";
    }
};
SCENE(Msaa);

struct AlphaToCoverage : MsaaBase {
    AlphaToCoverage()
        : MsaaBase("alpha to coverage", "output merger",
                   "White at alpha 0.5 into 4x MSAA with AlphaToCoverageEnable: about half the samples covered, so ~50% grey after the resolve") {}
    std::string init() override { return setup("half_alpha", true); }
    void shape(ID3D12GraphicsCommandList *l, float) override { draw_quad(l, 0, quad(0, 0, 1, 1, 0)); }
    std::vector<Probe> probes() override { return {{0.5f, 0.5f, COLA(128, 128, 128, 191), 40, "half the samples covered (alpha resolves to 0.75)"}}; }
};
SCENE(AlphaToCoverage);

static const char *UINT_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
uint4 bits(VOut i) : SV_Target { return uint4(Q.color * 255 + 0.5); }
Texture2D<uint4> t : register(t0);
float4 show(VOut i) : SV_Target { return float4(t.Load(int3(i.uv * 16, 0))) / 255; }
)HLSL";

struct LogicOps : Scene {
    LogicOps()
        : Scene("logic ops", "output merger", "LogicOp XOR on an R8G8B8A8_UINT target: 0xF0 XOR 0xFF = 0x0F per channel") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *write, *xor_, *show;
    ID3D12Resource *rt;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv;
    View srv;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || !o.OutputMergerLogicOp) return "unsupported: OutputMergerLogicOp is false";
        rs = root_signature(UINT_SRC);
        auto uint_target = [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) { d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UINT; };
        write = quad_pso(rs, UINT_SRC, "bits", uint_target);
        xor_ = quad_pso(rs, UINT_SRC, "bits", [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            uint_target(d);
            d.BlendState.RenderTarget[0].LogicOpEnable = TRUE;
            d.BlendState.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_XOR;
        });
        show = quad_pso(rs, UINT_SRC, "show");
        if (!write || !xor_ || !show) return "pipeline";
        rt = texture(tex_desc(DXGI_FORMAT_R8G8B8A8_UINT, 16, 16, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        rtv = alloc_rtv();
        g.dev->CreateRenderTargetView(rt, nullptr, rtv);
        srv = alloc_view();
        srv_2d(rt, srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        barrier(l, rt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        viewport(l, 0, 0, 16, 16);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(write);
        draw_quad(l, 0, quad(0, 0, 1, 1, COLA(0xf0, 0xf0, 0xf0, 0xf0)));
        l->SetPipelineState(xor_);
        draw_quad(l, 0, quad(0, 0, 0.5f, 1, COLA(0xff, 0xff, 0xff, 0xff)));
        barrier(l, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        viewport(l, t);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.5f, COLA(0x0f, 0x0f, 0x0f, 0x0f), 1, "0xF0 XOR 0xFF"}, {0.75f, 0.5f, COLA(0xf0, 0xf0, 0xf0, 0xf0), 1, "untouched 0xF0"}};
    }
};
SCENE(LogicOps);

static const char *CONS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"
Texture2D t : register(t0);
SamplerState s : register(s0);
float4 show(VOut i) : SV_Target { return t.Sample(s, i.uv); }
)HLSL";

struct ConservativeRaster : Scene {
    ConservativeRaster()
        : Scene("conservative raster", "output merger",
                "A quad smaller than a pixel that misses every pixel centre, drawn into 8x8 with ConservativeRaster ON: the pixel it "
                "touches must still be shaded") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *draw, *show;
    ID3D12Resource *rt;
    D3D12_CPU_DESCRIPTOR_HANDLE rtv;
    View srv;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || o.ConservativeRasterizationTier == D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED)
            return "unsupported: ConservativeRasterizationTier is 0";
        rs = root_signature(CONS_SRC);
        draw = quad_pso(rs, CONS_SRC, "color_ps", [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
        });
        show = quad_pso(rs, CONS_SRC, "show");
        if (!draw || !show) return "pipeline";
        rt = texture(tex_desc(COLOR_FORMAT, 8, 8, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        rtv = alloc_rtv();
        g.dev->CreateRenderTargetView(rt, nullptr, rtv);
        srv = alloc_view();
        srv_2d(rt, srv);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        barrier(l, rt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float black[4] = {0, 0, 0, 1};
        l->ClearRenderTargetView(rtv, black, 0, nullptr);
        l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        viewport(l, 0, 0, 8, 8);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(draw);
        /* Inside pixel (2, 2), away from its centre (2.5, 2.5). */
        draw_quad(l, 0, quad(2.05f / 8, 2.05f / 8, 2.3f / 8, 2.3f / 8, COL(0, 255, 0)));
        barrier(l, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
        viewport(l, t);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
    }
    std::vector<Probe> probes() override
    {
        return {{2.5f / 8, 2.5f / 8, COL(0, 255, 0), 1, "the touched pixel"}, {5.5f / 8, 5.5f / 8, COL(0, 0, 0), 1, "an untouched pixel"}};
    }
};
SCENE(ConservativeRaster);
