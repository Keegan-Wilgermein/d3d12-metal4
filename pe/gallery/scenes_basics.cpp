/* Basics: clears, vertex input, draw calls, topologies, depth, stencil, viewports, system values. */
#include "gallery.h"
#include <cmath>

#define QUAD_ONLY_RS "RootConstants(num32BitConstants=12, b0)"

/* A pipeline drawing `quad` with colour from the root constants. */
static ID3D12PipelineState *quad_pso(ID3D12RootSignature *rs, const char *src, const char *ps,
                                     const std::function<void(D3D12_GRAPHICS_PIPELINE_STATE_DESC &)> &tweak = nullptr)
{
    auto d = pso_desc(rs, compile(src, "quad", "vs_6_0"), compile(src, ps, "ps_6_0"));
    if (tweak) tweak(d);
    return graphics_pso(d);
}

struct ClearScene : Scene {
    ClearScene() : Scene("clear", "basics", "ClearRenderTargetView of the whole target, then of two rectangles (one moving)") {}
    std::string init() override { return ""; }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float time) override
    {
        float blue[4] = {0, 0, 1, 1}, red[4] = {1, 0, 0, 1}, green[4] = {0, 1, 0, 1};
        l->ClearRenderTargetView(t.rtv, blue, 0, nullptr);
        D3D12_RECT a = {0, 0, (LONG)t.w / 2, (LONG)t.h / 2};
        l->ClearRenderTargetView(t.rtv, red, 1, &a);
        LONG dx = (LONG)(sinf(time) * t.w / 8);
        D3D12_RECT b = {(LONG)t.w / 2 + dx, (LONG)t.h / 2, (LONG)t.w + dx, (LONG)t.h};
        l->ClearRenderTargetView(t.rtv, green, 1, &b);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(255, 0, 0), 1, "first rectangle"},
                {0.75f, 0.75f, COL(0, 255, 0), 1, "second rectangle"},
                {0.75f, 0.25f, COL(0, 0, 255), 1, "whole-target clear"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "whole-target clear"}};
    }
};
SCENE(ClearScene);

static const char *VERTEX_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)"
struct In { float2 pos : POSITION; float4 color : COLOR; float4 tint : TINT; };
VOut vs(In i) { VOut o; o.pos = float4(i.pos, 0.5, 1); o.color = i.color * i.tint; o.uv = 0; return o; }
)HLSL";

struct VertexFormats : Scene {
    VertexFormats() : Scene("vertex formats", "basics", "Two vertex buffers: positions (R32G32_FLOAT) in slot 0, colour (R8G8B8A8_UNORM) and tint (R10G10B10A2_UNORM) interleaved in slot 1") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *pos, *attr;
    std::string init() override
    {
        rs = root_signature(VERTEX_SRC);
        auto d = pso_desc(rs, compile(VERTEX_SRC, "vs", "vs_6_0"), compile(VERTEX_SRC, "color_ps", "ps_6_0"));
        D3D12_INPUT_ELEMENT_DESC el[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TINT", 0, DXGI_FORMAT_R10G10B10A2_UNORM, 1, 4, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        d.InputLayout = {el, 3};
        pso = graphics_pso(d);
        if (!pso) return "pipeline";
        float p[24];
        float quads[2][2] = {{-1, 0}, {0, 1}};
        for (int q = 0; q < 2; q++) {
            float x0 = quads[q][0], x1 = quads[q][1];
            float v[12] = {x0, 1, x1, 1, x0, -1, x0, -1, x1, 1, x1, -1};
            memcpy(p + q * 12, v, sizeof v);
        }
        uint32_t a[24];
        uint32_t tint_full = 1023 | (1023 << 10) | (1023u << 20) | (3u << 30);
        uint32_t tint_right = 0 | (512 << 10) | (1023u << 20) | (3u << 30);
        for (int i = 0; i < 12; i++) {
            bool right = i >= 6;
            a[i * 2] = right ? COL(255, 255, 255) : COL(255, 128, 0);
            a[i * 2 + 1] = right ? tint_right : tint_full;
        }
        pos = upload(p, sizeof p);
        attr = upload(a, sizeof a);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        D3D12_VERTEX_BUFFER_VIEW vb[2] = {{pos->GetGPUVirtualAddress(), 96, 8}, {attr->GetGPUVirtualAddress(), 96, 8}};
        l->IASetVertexBuffers(0, 2, vb);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l->DrawInstanced(12, 1, 0, 0);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.5f, COL(255, 128, 0), 2, "R8G8B8A8_UNORM colour, full tint"},
                {0.75f, 0.5f, COL(0, 128, 255), 2, "white tinted by R10G10B10A2_UNORM (0, 512, 1023)"}};
    }
};
SCENE(VertexFormats);

static const char *INSTANCE_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)"
struct In { float2 pos : POSITION; float2 offset : OFFSET; float4 color : COLOR; };
VOut vs(In i)
{
    float2 p = i.offset + i.pos * 0.5;
    VOut o; o.pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0.5, 1); o.color = i.color; o.uv = 0; return o;
}
)HLSL";

struct IndexedInstanced : Scene {
    IndexedInstanced()
        : Scene("indexed + instanced", "basics",
                "DrawIndexedInstanced with a 16-bit index buffer, then a 32-bit one with StartIndexLocation 6, BaseVertexLocation 4 and "
                "StartInstanceLocation 2; per-instance offsets and colours from a second vertex buffer") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    ID3D12Resource *verts, *inst, *ib16, *ib32;
    std::string init() override
    {
        rs = root_signature(INSTANCE_SRC);
        auto d = pso_desc(rs, compile(INSTANCE_SRC, "vs", "vs_6_0"), compile(INSTANCE_SRC, "color_ps", "ps_6_0"));
        D3D12_INPUT_ELEMENT_DESC el[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"OFFSET", 0, DXGI_FORMAT_R32G32_FLOAT, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 8, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
        };
        d.InputLayout = {el, 3};
        pso = graphics_pso(d);
        if (!pso) return "pipeline";
        float v[16] = {0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1};
        struct { float x, y; uint32_t c; } in[4] = {{0, 0, COL(255, 0, 0)}, {0.5f, 0, COL(0, 255, 0)}, {0, 0.5f, COL(0, 0, 255)}, {0.5f, 0.5f, COL(255, 255, 0)}};
        uint16_t i16[6] = {0, 1, 2, 2, 1, 3};
        uint32_t i32[12] = {99, 99, 99, 99, 99, 99, 0, 1, 2, 2, 1, 3};
        verts = upload(v, sizeof v);
        inst = upload(in, sizeof in);
        ib16 = upload(i16, sizeof i16);
        ib32 = upload(i32, sizeof i32);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        D3D12_VERTEX_BUFFER_VIEW vb[2] = {{verts->GetGPUVirtualAddress(), 64, 8}, {inst->GetGPUVirtualAddress(), 48, 12}};
        l->IASetVertexBuffers(0, 2, vb);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        D3D12_INDEX_BUFFER_VIEW a = {ib16->GetGPUVirtualAddress(), 12, DXGI_FORMAT_R16_UINT};
        l->IASetIndexBuffer(&a);
        l->DrawIndexedInstanced(6, 2, 0, 0, 0);
        D3D12_INDEX_BUFFER_VIEW b = {ib32->GetGPUVirtualAddress(), 48, DXGI_FORMAT_R32_UINT};
        l->IASetIndexBuffer(&b);
        l->DrawIndexedInstanced(6, 2, 6, 4, 2);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(255, 0, 0), 1, "instance 0 (16-bit indices)"},
                {0.75f, 0.25f, COL(0, 255, 0), 1, "instance 1 (16-bit indices)"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "instance 2 (32-bit, start instance 2)"},
                {0.75f, 0.75f, COL(255, 255, 0), 1, "instance 3 (32-bit, base vertex 4)"}};
    }
};
SCENE(IndexedInstanced);

static const char *TOPO_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)"
struct In { float2 pos : POSITION; float4 color : COLOR; };
VOut vs(In i) { VOut o; o.pos = float4(i.pos.x * 2 - 1, 1 - i.pos.y * 2, 0.5, 1); o.color = i.color; o.uv = 0; return o; }
)HLSL";

struct Topologies : Scene {
    Topologies()
        : Scene("topologies", "basics",
                "A triangle strip with a strip cut (0xFFFF) between two quads, a line list across one pixel row, and a point list of one pixel") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *tri, *line, *point;
    ID3D12Resource *vb, *ib;
    std::string init() override
    {
        rs = root_signature(TOPO_SRC);
        Blob vs = compile(TOPO_SRC, "vs", "vs_6_0"), ps = compile(TOPO_SRC, "color_ps", "ps_6_0");
        D3D12_INPUT_ELEMENT_DESC el[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };
        auto make = [&](D3D12_PRIMITIVE_TOPOLOGY_TYPE type, bool cut) {
            auto d = pso_desc(rs, vs, ps, COLOR_FORMAT, type);
            d.InputLayout = {el, 2};
            if (cut) d.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
            return graphics_pso(d);
        };
        tri = make(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, true);
        line = make(D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, false);
        point = make(D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, false);
        if (!tri || !line || !point) return "pipeline";
        float row = 192.5f / 256, px = 64.5f / 256, py = 224.5f / 256;
        float v[] = {
            0.05f, 0.05f, 0, 1, 0, 1, 0.3f, 0.05f, 0, 1, 0, 1, 0.05f, 0.45f, 0, 1, 0, 1, 0.3f, 0.45f, 0, 1, 0, 1,
            0.7f, 0.05f, 0, 1, 0, 1, 0.95f, 0.05f, 0, 1, 0, 1, 0.7f, 0.45f, 0, 1, 0, 1, 0.95f, 0.45f, 0, 1, 0, 1,
            0, row, 1, 1, 0, 1, 1, row, 1, 1, 0, 1, /* line */
            px, py, 1, 1, 1, 1,                     /* point */
        };
        uint16_t idx[] = {0, 1, 2, 3, 0xffff, 4, 5, 6, 7, 0};
        vb = upload(v, sizeof v);
        ib = upload(idx, sizeof idx);
        return "";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        D3D12_VERTEX_BUFFER_VIEW v = {vb->GetGPUVirtualAddress(), 11 * 24, 24};
        l->IASetVertexBuffers(0, 1, &v);
        D3D12_INDEX_BUFFER_VIEW i = {ib->GetGPUVirtualAddress(), 20, DXGI_FORMAT_R16_UINT};
        l->IASetIndexBuffer(&i);
        l->SetPipelineState(tri);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        l->DrawIndexedInstanced(9, 1, 0, 0, 0);
        l->SetPipelineState(line);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST);
        l->DrawInstanced(2, 1, 8, 0);
        l->SetPipelineState(point);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        l->DrawInstanced(1, 1, 10, 0);
    }
    std::vector<Probe> probes() override
    {
        return {{0.17f, 0.25f, COL(0, 255, 0), 1, "strip before the cut"},
                {0.83f, 0.25f, COL(0, 255, 0), 1, "strip after the cut"},
                {0.5f, 0.25f, COL(0, 0, 0), 1, "gap the cut leaves"},
                {0.5f, 192.5f / 256, COL(255, 255, 0), 1, "line"},
                {64.5f / 256, 224.5f / 256, COL(255, 255, 255), 1, "point"},
                {64.5f / 256, 230.5f / 256, COL(0, 0, 0), 1, "beside the point"}};
    }
};
SCENE(Topologies);

static const char *QUAD_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
)HLSL";

struct DepthScene : Scene {
    DepthScene()
        : Scene("depth", "basics",
                "Depth test LESS with writes: quads drawn back to front and front to back; a quad in front of the near plane drawn with "
                "DepthClipEnable off (clamped, so it shows)") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso, *clamp;
    std::string init() override
    {
        rs = root_signature(QUAD_SRC);
        auto depth = [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.DepthStencilState.DepthEnable = TRUE;
            d.DSVFormat = DEPTH_FORMAT;
        };
        pso = quad_pso(rs, QUAD_SRC, "color_ps", depth);
        clamp = quad_pso(rs, QUAD_SRC, "color_ps", [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            depth(d);
            d.RasterizerState.DepthClipEnable = FALSE;
        });
        return pso && clamp ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float time) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(255, 0, 0), 0.5f));
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(0, 255, 0), 0.7f));
        float w = 0.5f + 0.1f * sinf(time);
        draw_quad(l, 0, quad(0, 0, w, 1, COL(0, 0, 255), 0.3f));
        l->SetPipelineState(clamp);
        draw_quad(l, 0, quad(0.5f, 0.5f, 1, 1, COL(255, 255, 0), -0.5f));
    }
    std::vector<Probe> probes() override
    {
        return {{0.75f, 0.25f, COL(255, 0, 0), 1, "nearer quad drawn first stays"},
                {0.25f, 0.25f, COL(0, 0, 255), 1, "nearest quad"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "nearest quad"},
                {0.75f, 0.75f, COL(255, 255, 0), 1, "quad before the near plane, depth clamped"}};
    }
};
SCENE(DepthScene);

static D3D12_DEPTH_STENCILOP_DESC stencil_op(D3D12_COMPARISON_FUNC f, D3D12_STENCIL_OP pass)
{
    return {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, pass, f};
}

static ID3D12PipelineState *stencil_pso(ID3D12RootSignature *rs, const char *src, D3D12_DEPTH_STENCILOP_DESC front,
                                        D3D12_DEPTH_STENCILOP_DESC back, bool color)
{
    return quad_pso(rs, src, "color_ps", [&](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
        d.DSVFormat = DEPTH_FORMAT;
        d.DepthStencilState.DepthEnable = FALSE;
        d.DepthStencilState.StencilEnable = TRUE;
        d.DepthStencilState.FrontFace = front;
        d.DepthStencilState.BackFace = back;
        if (!color) d.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
    });
}

struct StencilScene : Scene {
    StencilScene()
        : Scene("stencil", "basics",
                "Stencil REPLACE into the left half (no colour), INCR_SAT from a back-facing quad only (separate front/back ops), then "
                "EQUAL and NOT_EQUAL tests with OMSetStencilRef 1 and 2") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *write, *backinc, *eq, *ne;
    std::string init() override
    {
        rs = root_signature(QUAD_SRC);
        auto A = D3D12_COMPARISON_FUNC_ALWAYS;
        write = stencil_pso(rs, QUAD_SRC, stencil_op(A, D3D12_STENCIL_OP_REPLACE), stencil_op(A, D3D12_STENCIL_OP_REPLACE), false);
        backinc = stencil_pso(rs, QUAD_SRC, stencil_op(A, D3D12_STENCIL_OP_KEEP), stencil_op(A, D3D12_STENCIL_OP_INCR_SAT), false);
        auto E = stencil_op(D3D12_COMPARISON_FUNC_EQUAL, D3D12_STENCIL_OP_KEEP), N = stencil_op(D3D12_COMPARISON_FUNC_NOT_EQUAL, D3D12_STENCIL_OP_KEEP);
        eq = stencil_pso(rs, QUAD_SRC, E, E, true);
        ne = stencil_pso(rs, QUAD_SRC, N, N, true);
        return write && backinc && eq && ne ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->OMSetStencilRef(1);
        l->SetPipelineState(write);
        draw_quad(l, 0, quad(0, 0, 0.5f, 1, 0));
        l->SetPipelineState(backinc);
        draw_quad(l, 0, quad(0, 0.5f, 0.5f, 1, 0, 0.5f, true));
        l->SetPipelineState(eq);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(0, 255, 0)));
        l->SetPipelineState(ne);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(255, 0, 0)));
        l->OMSetStencilRef(2);
        l->SetPipelineState(eq);
        draw_quad(l, 0, quad(0, 0, 1, 1, COL(0, 0, 255)));
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(0, 255, 0), 1, "stencil 1: EQUAL 1"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "stencil 2 (back face incremented): EQUAL 2"},
                {0.75f, 0.25f, COL(255, 0, 0), 1, "stencil 0: NOT_EQUAL 1"},
                {0.75f, 0.75f, COL(255, 0, 0), 1, "stencil 0: NOT_EQUAL 1"}};
    }
};
SCENE(StencilScene);

static const char *STENCIL_SRV_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0))"
Texture2D<uint4> stencil : register(t0);
float4 show(VOut i) : SV_Target
{
    uint s = stencil.Load(int3(i.pos.xy, 0)).g;
    float4 colors[5] = { float4(0, 0, 0, 1), float4(1, 0, 0, 1), float4(0, 1, 0, 1), float4(0, 0, 1, 1), float4(1, 1, 1, 1) };
    return colors[min(s, 4)];
}
Texture2D<float> depth : register(t0);
float4 show_depth(VOut i) : SV_Target { float d = depth.Load(int3(i.pos.xy, 0)); return float4(d, d, d, 1); }
)HLSL";

/* Shared by the two scenes that read the target's depth-stencil through an SRV. */
struct DepthReader : Scene {
    using Scene::Scene;
    ID3D12RootSignature *rs;
    ID3D12PipelineState *show;
    View srv;
    void read(ID3D12GraphicsCommandList *l, const Target &t, DXGI_FORMAT f, UINT plane)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
        d.Format = f;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1;
        d.Texture2D.PlaneSlice = plane;
        g.dev->CreateShaderResourceView(t.depth, &d, srv.cpu);
        barrier(l, t.depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, nullptr);
        l->SetPipelineState(show);
        l->SetGraphicsRootDescriptorTable(1, srv.gpu);
        draw_quad(l, 0, quad(0, 0, 1, 1, 0));
        barrier(l, t.depth, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
    }
};

struct StencilSrv : DepthReader {
    StencilSrv()
        : DepthReader("stencil SRV", "basics",
                      "Stencil values 1-4 written per quadrant, then read in a pixel shader through an X32_TYPELESS_G8X24_UINT SRV "
                      "(plane 1), where D3D12 puts the stencil in .g (Unreal reads custom stencil this way)") {}
    ID3D12PipelineState *write;
    std::string init() override
    {
        rs = root_signature(STENCIL_SRV_SRC);
        auto A = stencil_op(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_REPLACE);
        write = stencil_pso(rs, STENCIL_SRV_SRC, A, A, false);
        show = quad_pso(rs, STENCIL_SRV_SRC, "show");
        srv = alloc_view();
        return write && show ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(write);
        for (UINT i = 0; i < 4; i++) {
            l->OMSetStencilRef(i + 1);
            float x = (i % 2) * 0.5f, y = (i / 2) * 0.5f;
            draw_quad(l, 0, quad(x, y, x + 0.5f, y + 0.5f, 0));
        }
        read(l, t, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(255, 0, 0), 1, "stencil 1"},
                {0.75f, 0.25f, COL(0, 255, 0), 1, "stencil 2"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "stencil 3"},
                {0.75f, 0.75f, COL(255, 255, 255), 1, "stencil 4"}};
    }
};
SCENE(StencilSrv);

struct DepthSrv : DepthReader {
    DepthSrv()
        : DepthReader("depth SRV", "basics",
                      "Depths 0.25, 0.5 and 0.75 written per quadrant (the fourth left at the clear, 1.0), then read through an "
                      "R32_FLOAT_X8X24_TYPELESS SRV (plane 0) and shown as grey") {}
    ID3D12PipelineState *write;
    std::string init() override
    {
        rs = root_signature(STENCIL_SRV_SRC);
        write = quad_pso(rs, STENCIL_SRV_SRC, "color_ps", [](D3D12_GRAPHICS_PIPELINE_STATE_DESC &d) {
            d.DSVFormat = DEPTH_FORMAT;
            d.DepthStencilState.DepthEnable = TRUE;
            d.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
        });
        show = quad_pso(rs, STENCIL_SRV_SRC, "show_depth");
        srv = alloc_view();
        return write && show ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(write);
        float z[3] = {0.25f, 0.5f, 0.75f};
        for (int i = 0; i < 3; i++) {
            float x = (i % 2) * 0.5f, y = (i / 2) * 0.5f;
            draw_quad(l, 0, quad(x, y, x + 0.5f, y + 0.5f, 0, z[i]));
        }
        read(l, t, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(64, 64, 64), 2, "depth 0.25"},
                {0.75f, 0.25f, COL(128, 128, 128), 2, "depth 0.5"},
                {0.25f, 0.75f, COL(191, 191, 191), 2, "depth 0.75"},
                {0.75f, 0.75f, COL(255, 255, 255), 1, "cleared depth 1.0"}};
    }
};
SCENE(DepthSrv);

static const char *VIEWPORT_SRC = R"HLSL(
#define RS ""
struct VPOut { float4 pos : SV_Position; float4 color : COLOR; uint vp : SV_ViewportArrayIndex; };
VPOut vs(uint id : SV_VertexID, uint inst : SV_InstanceID)
{
    float2 uv = float2((id << 1) & 2, id & 2);
    float4 colors[4] = { float4(1, 0, 0, 1), float4(0, 1, 0, 1), float4(0, 0, 1, 1), float4(1, 1, 0, 1) };
    VPOut o; o.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0.5, 1); o.color = colors[inst]; o.vp = inst; return o;
}
float4 ps(VPOut i) : SV_Target { return i.color; }
)HLSL";

struct Viewports : Scene {
    Viewports()
        : Scene("viewports", "basics",
                "Four viewports and four scissor rectangles in one draw: the vertex shader picks the viewport (SV_ViewportArrayIndex) "
                "per instance; each scissor keeps only the middle of its viewport") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    std::string init() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (feature(D3D12_FEATURE_D3D12_OPTIONS, o) && !o.VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation)
            return "unsupported: viewport index from the vertex shader (VPAndRTArrayIndexFromAnyShaderFeedingRasterizer...)";
        rs = root_signature(VIEWPORT_SRC);
        pso = graphics_pso(pso_desc(rs, compile(VIEWPORT_SRC, "vs", "vs_6_1"), compile(VIEWPORT_SRC, "ps", "ps_6_1")));
        return pso ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &t, float time) override
    {
        D3D12_VIEWPORT vp[4];
        D3D12_RECT sc[4];
        float w = t.w / 2.f, h = t.h / 2.f, inset = (0.25f + 0.05f * sinf(time)) * w;
        for (int i = 0; i < 4; i++) {
            float x = (i % 2) * w, y = (i / 2) * h;
            vp[i] = {x, y, w, h, 0, 1};
            sc[i] = {(LONG)(x + inset), (LONG)(y + inset), (LONG)(x + w - inset), (LONG)(y + h - inset)};
        }
        l->RSSetViewports(4, vp);
        l->RSSetScissorRects(4, sc);
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l->DrawInstanced(3, 4, 0, 0);
    }
    std::vector<Probe> probes() override
    {
        return {{0.25f, 0.25f, COL(255, 0, 0), 1, "viewport 0"},
                {0.75f, 0.25f, COL(0, 255, 0), 1, "viewport 1"},
                {0.25f, 0.75f, COL(0, 0, 255), 1, "viewport 2"},
                {0.75f, 0.75f, COL(255, 255, 0), 1, "viewport 3"},
                {0.05f, 0.05f, COL(0, 0, 0), 1, "outside scissor 0"},
                {0.55f, 0.95f, COL(0, 0, 0), 1, "outside scissor 3"}};
    }
};
SCENE(Viewports);

static const char *SV_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
float4 ps(VOut i, uint prim : SV_PrimitiveID, bool front : SV_IsFrontFace) : SV_Target
{
    if (Q.pad.x > 0.5) return front ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1);
    return prim == 0 ? float4(1, 0, 0, 1) : float4(0, 1, 0, 1);
}
)HLSL";

struct SystemValues : Scene {
    SystemValues()
        : Scene("system values", "basics",
                "SV_PrimitiveID colours the two triangles of a strip (top); SV_IsFrontFace colours a clockwise quad green and a "
                "counter-clockwise one red (bottom), with culling off") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *pso;
    std::string init() override
    {
        rs = root_signature(SV_SRC);
        pso = quad_pso(rs, SV_SRC, "ps");
        return pso ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(pso);
        draw_quad(l, 0, quad(0, 0, 1, 0.5f, 0));
        QuadArgs f = quad(0, 0.5f, 0.5f, 1, 0), b = quad(0.5f, 0.5f, 1, 1, 0, 0.5f, true);
        f.pad[0] = b.pad[0] = 1;
        draw_quad(l, 0, f);
        draw_quad(l, 0, b);
    }
    std::vector<Probe> probes() override
    {
        return {{0.1f, 0.1f, COL(255, 0, 0), 1, "primitive 0"},
                {0.9f, 0.4f, COL(0, 255, 0), 1, "primitive 1"},
                {0.25f, 0.75f, COL(0, 255, 0), 1, "front face"},
                {0.75f, 0.75f, COL(255, 0, 0), 1, "back face"}};
    }
};
SCENE(SystemValues);

static const char *CLIP_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=12, b0)"
float4 checker(VOut i) : SV_Target
{
    uint2 cell = uint2(i.pos.xy) / 32;
    if ((cell.x + cell.y) & 1) discard;
    return float4(0, 1, 0, 1);
}
struct ClipOut { float4 pos : SV_Position; float4 color : COLOR; float clip : SV_ClipDistance0; };
ClipOut clip_vs(uint id : SV_VertexID)
{
    VOut v = quad(id);
    ClipOut o; o.pos = v.pos; o.color = v.color; o.clip = v.uv.x - 0.5; return o;
}
float4 clip_ps(ClipOut i) : SV_Target { return i.color; }
)HLSL";

struct DiscardClip : Scene {
    DiscardClip()
        : Scene("discard + clip", "basics",
                "discard in a pixel shader cuts a 32-pixel checkerboard (left); SV_ClipDistance clips away the left half of a quad (right)") {}
    ID3D12RootSignature *rs;
    ID3D12PipelineState *checker, *clip;
    std::string init() override
    {
        rs = root_signature(CLIP_SRC);
        checker = quad_pso(rs, CLIP_SRC, "checker");
        clip = graphics_pso(pso_desc(rs, compile(CLIP_SRC, "clip_vs", "vs_6_0"), compile(CLIP_SRC, "clip_ps", "ps_6_0")));
        return checker && clip ? "" : "pipeline";
    }
    void render(ID3D12GraphicsCommandList *l, const Target &, float) override
    {
        l->SetGraphicsRootSignature(rs);
        l->SetPipelineState(checker);
        draw_quad(l, 0, quad(0, 0, 0.5f, 1, 0));
        l->SetPipelineState(clip);
        draw_quad(l, 0, quad(0.5f, 0, 1, 1, COL(0, 0, 255)));
    }
    std::vector<Probe> probes() override
    {
        return {{16 / 256.f, 16 / 256.f, COL(0, 255, 0), 1, "kept checker cell"},
                {48 / 256.f, 16 / 256.f, COL(0, 0, 0), 1, "discarded checker cell"},
                {0.6f, 0.5f, COL(0, 0, 0), 1, "clipped half"},
                {0.9f, 0.5f, COL(0, 0, 255), 1, "unclipped half"}};
    }
};
SCENE(DiscardClip);
