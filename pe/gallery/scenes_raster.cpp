/* What feature level 12_1 adds around the rasterizer, checked by what it leaves in buffers and
 * targets (see Checks in gallery.h). */
#include "gallery.h"
#include <cmath>

static const auto UAV = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
static const auto IN_UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

static const char *ORDERED_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3)"
cbuffer Root : register(b0) { uint first; uint slow; };
RasterizerOrderedTexture2D<uint> image : register(u0);
RasterizerOrderedStructuredBuffer<uint> words : register(u1);
RasterizerOrderedByteAddressBuffer bytes : register(u2);
RWStructuredBuffer<uint> plain : register(u3);
struct V { float4 pos : SV_Position; nointerpolation uint n : N; };
/* A triangle over the whole target, for each instance. */
V vs(uint id : SV_VertexID, uint instance : SV_InstanceID)
{
    V o;
    o.pos = float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5, 1);
    o.n = first + instance;
    return o;
}
void ps(V i)
{
    uint2 at = uint2(i.pos.xy);
    uint cell = at.y * 32 + at.x;
    /* Earlier triangles take longer, so without ordering later ones overtake them. */
    uint n = i.n, spin = (slow - min(slow, n)) * 40;
    for (uint k = 0; k < spin; k++) n = n * 1664525 + 1013904223;
    n = spin != 0 && n == 12345 ? i.n + 1 : i.n;
    image[at] = image[at] * 3 + n;
    words[cell] = words[cell] * 5 + n;
    bytes.Store(cell * 4, bytes.Load(cell * 4) * 7 + n);
    InterlockedAdd(plain[0], 1);
}
)HLSL";

struct OrderedViews : Checks {
    OrderedViews()
        : Checks("rasterizer-ordered views", "output merger",
                 "48 triangles over the same 32x32 pixels in three draws (one indexed, one through ExecuteIndirect), each doing "
                 "v = v * k + n on a texture, a structured and a raw buffer: right only if every pixel runs them in order") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || !o.ROVsSupported) return "unsupported: ROVsSupported is false";
        ID3D12RootSignature *rs = root_signature(ORDERED_SRC);
        Blob vs = compile(ORDERED_SRC, "vs", "vs_6_0"), ps = compile(ORDERED_SRC, "ps", "ps_6_0");
        if (!rs || !vs.ok() || !ps.ok()) return "shaders: " + g.error;
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, ps, DXGI_FORMAT_UNKNOWN);
        d.NumRenderTargets = 0;
        d.DSVFormat = DXGI_FORMAT_UNKNOWN;
        d.DepthStencilState = {};
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        ID3D12PipelineState *pso = graphics_pso(d);
        if (!pso) return "pipeline: " + g.error;

        const UINT N = 32, CELLS = N * N;
        std::vector<uint32_t> zero(CELLS + 1, 0);
        ID3D12Resource *image = texture(tex_desc(DXGI_FORMAT_R32_UINT, N, N, 1, 1, UAV), D3D12_RESOURCE_STATE_COPY_DEST);
        upload_texture(image, 0, zero.data(), N * 4, D3D12_RESOURCE_STATE_COPY_DEST, IN_UAV);
        View view = alloc_view();
        uav_2d(image, view, DXGI_FORMAT_R32_UINT);
        ID3D12Resource *up = upload(zero.data(), CELLS * 4), *out[3];
        for (auto &r : out) r = buffer(CELLS * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, UAV);
        const uint32_t indices[] = {0, 1, 2};
        ID3D12Resource *ib = upload(indices, sizeof indices);
        const D3D12_DRAW_ARGUMENTS args = {3, 16, 0, 0};
        ID3D12Resource *commands = upload(&args, sizeof args);
        D3D12_INDIRECT_ARGUMENT_DESC arg = {};
        arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        D3D12_COMMAND_SIGNATURE_DESC sd = {sizeof args, 1, &arg, 0};
        ID3D12CommandSignature *signature = nullptr;
        if (FAILED(g.dev->CreateCommandSignature(&sd, nullptr, IID_ID3D12CommandSignature, (void **)&signature))) return "CreateCommandSignature";
        immediate([&](ID3D12GraphicsCommandList *l) {
            for (auto r : out) {
                l->CopyBufferRegion(r, 0, up, 0, CELLS * 4);
                barrier(l, r, D3D12_RESOURCE_STATE_COPY_DEST, IN_UAV);
            }
            bind_heaps(l);
            viewport(l, 0, 0, (float)N, (float)N);
            l->SetGraphicsRootSignature(rs);
            l->SetPipelineState(pso);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l->SetGraphicsRootDescriptorTable(1, view.gpu);
            for (UINT i = 0; i < 3; i++) l->SetGraphicsRootUnorderedAccessView(2 + i, out[i]->GetGPUVirtualAddress());
            l->SetGraphicsRoot32BitConstant(0, 1, 0);
            l->SetGraphicsRoot32BitConstant(0, 48, 1);
            l->DrawInstanced(3, 16, 0, 0);
            l->SetGraphicsRoot32BitConstant(0, 17, 0);
            D3D12_INDEX_BUFFER_VIEW ibv = {ib->GetGPUVirtualAddress(), sizeof indices, DXGI_FORMAT_R32_UINT};
            l->IASetIndexBuffer(&ibv);
            l->DrawIndexedInstanced(3, 16, 0, 0, 0);
            l->SetGraphicsRoot32BitConstant(0, 33, 0);
            l->ExecuteIndirect(signature, 1, commands, 0, nullptr, 0);
        });
        uint32_t want[3] = {};
        const uint32_t k[3] = {3, 5, 7};
        for (UINT n = 1; n <= 48; n++)
            for (UINT i = 0; i < 3; i++) want[i] = want[i] * k[i] + n;
        auto compare = [&](const uint32_t *v, uint32_t expected, const char *what) {
            UINT wrong = 0, last = 0;
            for (UINT i = 0; i < CELLS; i++)
                if (v[i] != expected) wrong++, last = v[i];
            char got[64];
            snprintf(got, sizeof got, "%u pixels wrong, one %u, not %u", wrong, last, expected);
            check(!wrong, what, got);
        };
        auto pixels = read_texture(image, IN_UAV);
        compare(pixels.data(), want[0], "RasterizerOrderedTexture2D");
        auto a = read_buffer(out[0], IN_UAV, CELLS * 4), b = read_buffer(out[1], IN_UAV, CELLS * 4), c = read_buffer(out[2], IN_UAV, 4);
        compare((const uint32_t *)a.data(), want[1], "RasterizerOrderedStructuredBuffer");
        compare((const uint32_t *)b.data(), want[2], "RasterizerOrderedByteAddressBuffer");
        equal(*(const uint32_t *)c.data(), CELLS * 48, "pixels shaded");
        return "";
    }
};
SCENE(OrderedViews);

/* No resources at all in `plain`, so the pass that adds the target has no list to add it to. */
static const char *LOGIC_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0))"
float4 vs(uint id : SV_VertexID) : SV_Position { return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0.5, 1); }
struct Out { uint4 a : SV_Target0; uint2 b : SV_Target1; };
#ifdef PLAIN
Out ps() { Out o; o.a = uint4(0xf0, 0x33, 0x1ff, 0x0f); o.b = uint2(0x1234, 0x10000); return o; }
#else
cbuffer Root : register(b0) { uint4 value; };
Out ps(float4 at : SV_Position) { Out o; o.a = value; o.b = value.xy * 257; if (at.x < 0) discard; return o; }
#endif
)HLSL";

struct EveryLogicOp : Checks {
    EveryLogicOp()
        : Checks("every logic op", "output merger",
                 "All 16 of D3D12_LOGIC_OP on an R8G8B8A8_UINT and an R16G16_UINT target at once, from shader models 6.0, 6.6 and "
                 "5.1 and a shader with no resources; sources past a channel's range, and a write mask") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || !o.OutputMergerLogicOp) return "unsupported: OutputMergerLogicOp is false";
        D3D12_FEATURE_DATA_FORMAT_SUPPORT f = {DXGI_FORMAT_R8G8B8A8_UINT};
        check(feature(D3D12_FEATURE_FORMAT_SUPPORT, f) && f.Support2 & D3D12_FORMAT_SUPPORT2_OUTPUT_MERGER_LOGIC_OP, "R8G8B8A8_UINT reports it");
        ID3D12RootSignature *rs = root_signature(LOGIC_SRC);
        struct { const char *name; Blob vs, ps; } kinds[] = {
            {"6.0", compile(LOGIC_SRC, "vs", "vs_6_0"), compile(LOGIC_SRC, "ps", "ps_6_0")},
            {"6.6", compile(LOGIC_SRC, "vs", "vs_6_6"), compile(LOGIC_SRC, "ps", "ps_6_6")},
            {"6.0, no resources", compile(LOGIC_SRC, "vs", "vs_6_0"), compile(LOGIC_SRC, "ps", "ps_6_0", {L"-DPLAIN"})},
            {"5.1", compile_sm5(LOGIC_SRC, "vs", "vs_5_1"), compile_sm5(LOGIC_SRC, "ps", "ps_5_1")},
        };
        const UINT KINDS = 4;
        ID3D12Resource *rt[2] = {
            texture(tex_desc(DXGI_FORMAT_R8G8B8A8_UINT, 16, KINDS, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET),
            texture(tex_desc(DXGI_FORMAT_R16G16_UINT, 16, KINDS, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET)};
        D3D12_CPU_DESCRIPTOR_HANDLE rtv[2];
        for (int i = 0; i < 2; i++) g.dev->CreateRenderTargetView(rt[i], nullptr, rtv[i] = alloc_rtv());
        std::vector<ID3D12PipelineState *> psos;
        for (auto &k : kinds) {
            if (!k.vs.ok() || !k.ps.ok()) return "shaders: " + g.error;
            for (UINT op = 0; op < 16; op++) {
                D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, k.vs, k.ps, DXGI_FORMAT_R8G8B8A8_UINT);
                d.NumRenderTargets = 2;
                d.RTVFormats[1] = DXGI_FORMAT_R16G16_UINT;
                d.DSVFormat = DXGI_FORMAT_UNKNOWN;
                d.DepthStencilState = {};
                d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                d.BlendState.IndependentBlendEnable = FALSE;
                d.BlendState.RenderTarget[0].BlendEnable = FALSE;
                d.BlendState.RenderTarget[0].LogicOpEnable = TRUE;
                d.BlendState.RenderTarget[0].LogicOp = (D3D12_LOGIC_OP)op;
                /* Alpha keeps what's there. */
                d.BlendState.RenderTarget[0].RenderTargetWriteMask = 7;
                psos.push_back(graphics_pso(d));
                if (!psos.back()) return std::string("pipeline of ") + k.name + ": " + g.error;
            }
        }
        const float there[2][4] = {{0x55, 0xc3, 0xaa, 0x3c}, {0x0ff0, 0x3333, 0, 0}};
        immediate([&](ID3D12GraphicsCommandList *l) {
            for (int i = 0; i < 2; i++) l->ClearRenderTargetView(rtv[i], there[i], 0, nullptr);
            l->OMSetRenderTargets(2, rtv, FALSE, nullptr);
            bind_heaps(l);
            l->SetGraphicsRootSignature(rs);
            const UINT value[4] = {0xf0, 0x33, 0x1ff, 0x0f};
            l->SetGraphicsRoot32BitConstants(0, 4, value, 0);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            for (UINT k = 0; k < KINDS; k++)
                for (UINT op = 0; op < 16; op++) {
                    viewport(l, (float)op, (float)k, 1, 1);
                    l->SetPipelineState(psos[k * 16 + op]);
                    l->DrawInstanced(3, 1, 0, 0);
                }
        });
        auto a = read_texture(rt[0], D3D12_RESOURCE_STATE_RENDER_TARGET), b = read_texture(rt[1], D3D12_RESOURCE_STATE_RENDER_TARGET);
        auto apply = [](UINT op, uint32_t s, uint32_t d) -> uint32_t {
            switch (op) {
            case D3D12_LOGIC_OP_CLEAR: return 0;
            case D3D12_LOGIC_OP_SET: return ~0u;
            case D3D12_LOGIC_OP_COPY: return s;
            case D3D12_LOGIC_OP_COPY_INVERTED: return ~s;
            case D3D12_LOGIC_OP_NOOP: return d;
            case D3D12_LOGIC_OP_INVERT: return ~d;
            case D3D12_LOGIC_OP_AND: return s & d;
            case D3D12_LOGIC_OP_NAND: return ~(s & d);
            case D3D12_LOGIC_OP_OR: return s | d;
            case D3D12_LOGIC_OP_NOR: return ~(s | d);
            case D3D12_LOGIC_OP_XOR: return s ^ d;
            case D3D12_LOGIC_OP_EQUIV: return ~(s ^ d);
            case D3D12_LOGIC_OP_AND_REVERSE: return s & ~d;
            case D3D12_LOGIC_OP_AND_INVERTED: return ~s & d;
            case D3D12_LOGIC_OP_OR_REVERSE: return s | ~d;
            default: return ~s | d;
            }
        };
        for (UINT k = 0; k < KINDS; k++) {
            /* Sources past a channel's range are written as the largest value in it. */
            const uint32_t s8 = 0x0fff33f0, d8 = 0x3caac355, d16 = 0x33330ff0;
            const uint32_t s16 = k == 2 ? 0xffff1234 : 0x3333f0f0;
            std::string wrong;
            for (UINT op = 0; op < 16; op++) {
                uint32_t want[2] = {(apply(op, s8, d8) & 0xffffff) | (d8 & 0xff000000), apply(op, s16, d16)}, got[2] = {a[k * 16 + op], b[k * 16 + op]};
                for (int i = 0; i < 2 && wrong.empty(); i++) {
                    char text[80];
                    snprintf(text, sizeof text, "op %u, target %d: %08x, not %08x", op, i, got[i], want[i]);
                    if (got[i] != want[i]) wrong = text;
                }
            }
            check(wrong.empty(), std::string("shader model ") + kinds[k].name, wrong);
        }
        return "";
    }
};
SCENE(EveryLogicOp);

/* `uv` is the position in pixels, linear across the screen; `depth` is what's at w. */
static const char *CONS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
cbuffer Root : register(b0) { float4 corners[3]; };
struct V { float4 pos : SV_Position; float2 uv : UV; noperspective float2 flat_uv : FLATUV; nointerpolation uint id : ID; };
V vs(uint id : SV_VertexID)
{
    V v;
    float4 c = corners[id % 3];
    v.uv = c.xy;
    v.flat_uv = c.xy;
    v.pos = float4((c.x / 4 - 1) * c.w, (1 - c.y / 4) * c.w, c.z * c.w, c.w);
    v.id = 7 + id;
    return v;
}
[maxvertexcount(6)]
void gs(triangle V v[3], inout TriangleStream<V> s)
{
    /* Something small out of the way first, then the triangle. */
    for (uint i = 0; i < 3; i++) { V o = v[i]; o.pos = float4(20, 20 + i, 0.5, 1); s.Append(o); }
    s.RestartStrip();
    for (uint j = 0; j < 3; j++) s.Append(v[j]);
}
float4 ps(V v) : SV_Target { return float4(v.uv, v.flat_uv.x, v.id); }
)HLSL";

struct ConservativeTriangles : Checks {
    ConservativeTriangles()
        : Checks("conservative triangles", "rasterizer",
                 "Slivers, dots and large triangles in 8x8 pixels: just those a triangle touches are shaded, from vertex and geometry shaders, "
                 "with attributes that carry on past its edges, culling, perspective and the near plane") {}
    struct P { double x, y; };
    /* Whether a triangle and a pixel's square overlap by more than `least`, by separating axes. */
    static bool touches(const P t[3], int px, int py, double least)
    {
        P axes[5] = {{1, 0}, {0, 1}};
        for (int i = 0; i < 3; i++) {
            P a = t[i], b = t[(i + 1) % 3];
            double dx = b.x - a.x, dy = b.y - a.y, n = std::sqrt(dx * dx + dy * dy);
            axes[2 + i] = n > 0 ? P{dy / n, -dx / n} : P{1, 0};
        }
        for (P a : axes) {
            double lo = 1e9, hi = -1e9, slo = 1e9, shi = -1e9;
            for (int i = 0; i < 3; i++) {
                double d = t[i].x * a.x + t[i].y * a.y;
                lo = std::min(lo, d), hi = std::max(hi, d);
            }
            for (int i = 0; i < 4; i++) {
                double d = (px + (i & 1)) * a.x + (py + (i >> 1)) * a.y;
                slo = std::min(slo, d), shi = std::max(shi, d);
            }
            if (std::min(hi, shi) - std::max(lo, slo) <= least) return false;
        }
        return true;
    }
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || !o.ConservativeRasterizationTier) return "unsupported: ConservativeRasterizationTier is 0";
        ID3D12RootSignature *rs = root_signature(CONS_SRC);
        Blob vs = compile(CONS_SRC, "vs", "vs_6_0"), gs = compile(CONS_SRC, "gs", "gs_6_0"), ps = compile(CONS_SRC, "ps", "ps_6_0");
        if (!vs.ok() || !gs.ok() || !ps.ok()) return "shaders: " + g.error;
        auto pipeline = [&](bool geometry, D3D12_CULL_MODE cull) {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, ps, DXGI_FORMAT_R32G32B32A32_FLOAT);
            if (geometry) d.GS = gs.code();
            d.DSVFormat = DXGI_FORMAT_UNKNOWN;
            d.DepthStencilState = {};
            d.RasterizerState.CullMode = cull;
            d.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
            return graphics_pso(d);
        };
        ID3D12PipelineState *plain = pipeline(false, D3D12_CULL_MODE_NONE), *geometry = pipeline(true, D3D12_CULL_MODE_NONE), *culled = pipeline(false, D3D12_CULL_MODE_BACK);
        if (!plain || !geometry || !culled) return "pipeline: " + g.error;
        struct Case { const char *name; float v[12]; int cull; }; /* x, y in pixels, z / w, w */
        const Case cases[] = {
            {"a dot", {2.1f, 3.1f, 0.5f, 1, 2.3f, 3.1f, 0.5f, 1, 2.1f, 3.3f, 0.5f, 1}, 0},
            {"a dot across four pixels", {3.9f, 4.9f, 0.5f, 1, 4.2f, 4.9f, 0.5f, 1, 3.9f, 5.2f, 0.5f, 1}, 0},
            {"a sliver", {0.2f, 0.3f, 0.5f, 1, 7.7f, 6.1f, 0.5f, 1, 7.7f, 6.2f, 0.5f, 1}, 0},
            {"an upright sliver", {3.2f, 0.4f, 0.5f, 1, 3.3f, 0.4f, 0.5f, 1, 3.25f, 7.4f, 0.5f, 1}, 0},
            {"a triangle", {1.3f, 1.2f, 0.5f, 1, 6.6f, 2.4f, 0.5f, 1, 2.7f, 6.8f, 0.5f, 1}, 0},
            {"the other way round", {1.3f, 1.2f, 0.5f, 1, 2.7f, 6.8f, 0.5f, 1, 6.6f, 2.4f, 0.5f, 1}, 0},
            {"past the edges", {-9.3f, 3.2f, 0.5f, 1, 12.6f, 2.4f, 0.5f, 1, 2.7f, 20.8f, 0.5f, 1}, 0},
            {"in perspective", {1.3f, 1.2f, 0.9f, 1, 6.6f, 2.4f, 0.7f, 4, 2.7f, 6.8f, 0.8f, 2}, 0},
            {"facing the viewer", {1.3f, 1.2f, 0.5f, 1, 6.6f, 2.4f, 0.5f, 1, 2.7f, 6.8f, 0.5f, 1}, 1},
            {"facing away", {1.3f, 1.2f, 0.5f, 1, 2.7f, 6.8f, 0.5f, 1, 6.6f, 2.4f, 0.5f, 1}, 2},
        };
        for (const Case &c : cases) {
            for (ID3D12PipelineState *pso : {plain, geometry}) {
                if (c.cull && pso == geometry) continue;
                auto px = draw(rs, c.cull ? culled : pso, c.v);
                P t[3];
                for (int i = 0; i < 3; i++) t[i] = {c.v[i * 4], c.v[i * 4 + 1]};
                std::string wrong;
                for (int y = 0; y < 8 && wrong.empty(); y++)
                    for (int x = 0; x < 8 && wrong.empty(); x++) {
                        const float *p = &px[(y * 8 + x) * 4];
                        bool must = c.cull != 2 && touches(t, x, y, 0.004), may = c.cull != 2 && touches(t, x, y, -0.004), is = p[3] != 0;
                        char s[160];
                        snprintf(s, sizeof s, "pixel %d, %d: uv %g %g, across the screen %g, id %g", x, y, p[0], p[1], p[2], p[3]);
                        if (is ? !may : must) wrong = std::string(is ? "shaded, " : "not shaded, ") + s;
                        /* Everything's evaluated at the pixel's centre, on the triangle's plane. */
                        if (is && (p[3] != 7 || std::fabs(p[2] - (x + 0.5f)) > 0.01f)) wrong = s;
                        bool flat = c.v[3] == c.v[7];
                        if (is && flat && (std::fabs(p[0] - (x + 0.5f)) > 0.01f || std::fabs(p[1] - (y + 0.5f)) > 0.01f)) wrong = s;
                    }
                check(wrong.empty(), std::string(c.name) + (pso == geometry ? ", from a geometry shader" : ""), wrong);
            }
        }
        /* One corner behind the viewer: what's in front of the near plane is the part right of x = 4. */
        const float behind[12] = {-4, 3.3f, 0, -1, 6, 0.3f, 0.5f, 1, 6, 6.3f, 0.5f, 1};
        auto px = draw(rs, plain, behind);
        bool some = false, all = true;
        for (int i = 0; i < 64; i++) {
            const float *p = &px[i * 4];
            if (p[3] == 0) continue;
            some = true;
            all &= p[3] == 7 && std::isfinite(p[0]) && std::fabs(p[2] - (i % 8 + 0.5f)) < 0.01f;
        }
        check(some && all, "through the near plane");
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
SCENE(ConservativeTriangles);
