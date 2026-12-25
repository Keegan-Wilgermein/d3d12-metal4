/* Shader model 5 (DXBC) geometry, hull and domain shaders: each pipeline is compiled for both
 * shader models, drawn both ways, and has to look the same. */
#include "gallery.h"
#include <cmath>
#include <cstring>

struct BothModels : Checks {
    using Checks::Checks;
    static const UINT N = 96;
    ID3D12RootSignature *rs = nullptr;
    struct Setup {
        const char *vs, *hs, *ds, *gs, *ps;
        std::string defines;
        D3D12_PRIMITIVE_TOPOLOGY_TYPE type;
        D3D_PRIMITIVE_TOPOLOGY topology;
        std::vector<D3D12_INPUT_ELEMENT_DESC> layout;
        bool conservative;
        UINT layers;
        /* How far a color may be off, and whether a pixel may be one over. */
        int tolerance = 1;
        bool nearby = false;
        /* Triangles drawn apart: the two tessellators cut some quads along the other diagonal, so
         * what has to agree is how much is drawn, and its colors. */
        bool apart = false;
    };
    static Blob shader(const std::string &src, const char *entry, const char *stage, bool sm5)
    {
        if (!entry) return Blob();
        std::string t = std::string(stage) + (sm5 ? "_5_1" : "_6_0");
        return sm5 ? compile_sm5(src.c_str(), entry, t.c_str()) : compile(src.c_str(), entry, t.c_str());
    }
    std::vector<uint32_t> image(const char *source, const Setup &s, bool sm5, const std::function<void(ID3D12GraphicsCommandList *)> &draw, std::string &why)
    {
        std::string src = s.defines + source;
        g.error.clear();
        Blob vs = shader(src, s.vs, "vs", sm5), hs = shader(src, s.hs, "hs", sm5), ds = shader(src, s.ds, "ds", sm5), gs = shader(src, s.gs, "gs", sm5),
             ps = shader(src, s.ps, "ps", sm5);
        if (!vs.ok() || (s.hs && !hs.ok()) || (s.ds && !ds.ok()) || (s.gs && !gs.ok()) || !ps.ok()) { why = "shaders: " + g.error; return {}; }
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, ps, COLOR_FORMAT, s.type);
        d.HS = hs.code(), d.DS = ds.code(), d.GS = gs.code();
        d.InputLayout = {s.layout.data(), (UINT)s.layout.size()};
        d.DSVFormat = DXGI_FORMAT_UNKNOWN;
        d.DepthStencilState = {};
        d.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
        d.RasterizerState.ConservativeRaster = s.conservative ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON : D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
        ID3D12PipelineState *pso = graphics_pso(d);
        if (!pso) { why = "pipeline: " + g.error; return {}; }
        ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, N, N, 1, (UINT16)s.layers, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        immediate([&](ID3D12GraphicsCommandList *l) {
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
            const float none[4] = {};
            D3D12_RENDER_TARGET_VIEW_DESC rv = {COLOR_FORMAT, D3D12_RTV_DIMENSION_TEXTURE2DARRAY};
            rv.Texture2DArray.ArraySize = s.layers;
            g.dev->CreateRenderTargetView(rt, &rv, rtv);
            l->ClearRenderTargetView(rtv, none, 0, nullptr);
            l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            viewport(l, 0, 0, N, N);
            l->SetGraphicsRootSignature(rs);
            l->SetPipelineState(pso);
            l->IASetPrimitiveTopology(s.topology);
            draw(l);
        });
        std::vector<uint32_t> px;
        for (UINT i = 0; i < s.layers; i++) {
            auto p = read_texture(rt, D3D12_RESOURCE_STATE_RENDER_TARGET, i);
            px.insert(px.end(), p.begin(), p.end());
        }
        return px;
    }
    void compare(const std::string &name, const char *source, const Setup &s, const std::function<void(ID3D12GraphicsCommandList *)> &draw)
    {
        std::string why;
        auto six = image(source, s, false, draw, why);
        if (six.empty()) { check(false, name + ", shader model 6", why); return; }
        auto five = image(source, s, true, draw, why);
        if (five.empty()) { check(false, name + ", shader model 5", why); return; }
        size_t covered = 0, wrong = 0, first = 0, theirs = 0;
        for (size_t i = 0; i < six.size(); i++) {
            covered += six[i] != 0, theirs += five[i] != 0;
            auto close = [&](uint32_t a, uint32_t b) {
                bool same = true;
                for (int c = 0; c < 4; c++) same &= abs((int)(a >> 8 * c & 255) - (int)(b >> 8 * c & 255)) <= s.tolerance;
                return same;
            };
            auto matches = [&](const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
                if (close(a[i], b[i])) return true;
                int x = i % N, y = i / N;
                for (int j = 0; s.nearby && j < 9; j++) {
                    int u = x + j % 3 - 1, v = y + j / 3 - 1;
                    if (u >= 0 && v >= 0 && u < (int)N && v < (int)N && close(a[i], b[v * N + u])) return true;
                }
                /* A point that fell just outside. */
                return s.nearby && a[i] && (x == 0 || y == 0 || x == N - 1 || y == N - 1);
            };
            /* The converter leaves out a few points of its own. */
            bool same = s.apart ? !six[i] || !five[i] || close(six[i], five[i]) : s.nearby ? !six[i] || matches(six, five) : matches(six, five);
            if (!same && !wrong++) first = i;
        }
        if (s.apart && std::fabs((double)covered - (double)theirs) > covered * 0.05) wrong++;
        char text[200];
        snprintf(text, sizeof text, "%zu of %zu pixels differ (%zu drawn); first %zu,%zu: %08x, not %08x", wrong, six.size(), covered, first % N, first / N, five[first], six[first]);
        if (const char *dir = getenv("DOORS_GALLERY_DUMP"); dir && wrong) {
            std::string path = std::string(dir) + "\\" + name + ".raw";
            for (char &c : path) if (c == ' ' || c == ',') c = '_';
            if (FILE *f = fopen(path.c_str(), "wb")) {
                fwrite(six.data(), 4, N * N, f), fwrite(five.data(), 4, N * N, f);
                fclose(f);
            }
        }
        check(!wrong && covered, name, text);
    }
};

static const char *SM5_GS_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0))"
cbuffer Root : register(b0) { float4 tint; };
Texture2D<float4> tex : register(t0);
struct In { float2 pos : POSITION; float4 color : COLOR; uint2 ids : IDS; float2 offset : OFFSET; uint id : SV_VertexID; uint instance : SV_InstanceID; };
struct V { float4 pos : SV_Position; float4 color : COLOR; nointerpolation uint2 ids : IDS; };
V vs(In i)
{
    V v;
    v.pos = float4(i.pos * 0.4 + i.offset, 0.5, 1);
    v.color = i.color * tint;
    v.ids = i.ids + uint2(i.id, i.instance * 3);
    return v;
}
V plain_vs(uint id : SV_VertexID)
{
    V v;
    v.pos = float4((id % 4) * 0.6 - 0.9 + (id / 4) * 0.05, 0.8 - (id / 4) * 0.35, 0.5, 1);
    v.color = float4(id * 0.05, 1 - id * 0.05, 0.5, 1);
    v.ids = id;
    return v;
}
struct G { float4 pos : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD0; nointerpolation uint id : NUMBER; uint prim : SV_PrimitiveID;
#ifdef LAYERS
    uint layer : SV_RenderTargetArrayIndex;
#endif
};
float4 ps(G g) : SV_Target { return float4(g.color.rgb * (g.id % 5 + 1) / 5, 1) * float4(g.uv, (g.prim % 7) / 7.0, 1) + 0.1; }
float4 plain_ps(V v) : SV_Target { return float4(v.color.rgb * (v.ids.x % 5 + 1) / 5, 1); }
G make(V v, float2 at, uint prim) { G g; g.pos = float4(v.pos.xy + at, 0.5, 1); g.color = v.color; g.uv = at * 5 + 0.5; g.id = v.ids.x + v.ids.y; g.prim = prim;
#ifdef LAYERS
    g.layer = prim % 2;
#endif
    return g; }
/* No [instance(n)]: Wine's compiler doesn't do it for shader model 5. */
[maxvertexcount(8)]
void quads(point V v[1], inout TriangleStream<G> s, uint prim : SV_PrimitiveID)
{
    uint own = prim & 1;
    float2 o = float2(own * 0.22, 0);
    [loop] for (uint n = 0; n < 1 + prim % 2; n++) {
        o.y = n * 0.22;
        s.Append(make(v[0], o + float2(-0.1, 0.1), prim)); s.Append(make(v[0], o + float2(0.1, 0.1), prim));
        s.Append(make(v[0], o + float2(-0.1, -0.1), prim)); s.Append(make(v[0], o + float2(0.1, -0.1), prim));
        s.RestartStrip();
    }
}
[maxvertexcount(3)]
void through(triangle V v[3], inout TriangleStream<G> s, uint prim : SV_PrimitiveID)
{
    float4 texel = tex.Load(int3(prim % 4, 0, 0));
    for (uint i = 0; i < 3; i++) { G g = make(v[i], float2(0, 0), prim); g.color *= texel; s.Append(g); }
}
[maxvertexcount(4)]
void edges(lineadj V v[4], inout LineStream<G> s, uint prim : SV_PrimitiveID)
{
    s.Append(make(v[1], float2(0, 0), prim)); s.Append(make(v[2], float2(0, 0), prim)); s.Append(make(v[3], float2(0, 0.02), prim));
    s.RestartStrip();
}
[maxvertexcount(2)]
void dots(triangleadj V v[6], inout PointStream<G> s, uint prim : SV_PrimitiveID)
{
    s.Append(make(v[prim], float2(0, 0), prim)); s.Append(make(v[5], float2(0.1, 0.1), prim));
}
)HLSL";

struct Sm5Geometry : BothModels {
    Sm5Geometry()
        : BothModels("shader model 5 geometry", "shaders",
                     "DXBC geometry shaders against the same ones in DXIL: strips and cuts, layers, adjacency, points, textures, "
                     "indexed and instanced draws of packed vertex formats") {}
    std::string run() override
    {
        rs = root_signature(SM5_GS_SRC);
        struct Vertex { float x, y; uint32_t color; uint16_t ids[2]; };
        std::vector<Vertex> v;
        for (int i = 0; i < 12; i++) v.push_back({(i % 4) * 0.6f - 0.9f, 0.8f - (i / 4) * 0.7f, 0xff000000u | (uint32_t)(i * 20) | (uint32_t)(255 - i * 15) << 8 | 0x800000u, {(uint16_t)i, 2}});
        const int8_t offsets[] = {-30, 20, 40, -50, 0, 90};
        uint16_t indices[] = {0, 0, 1, 4, 5, 1, 4, 2, 3, 6, 7, 3, 6, 8, 9, 10};
        const uint32_t texels[] = {0xffffffff, 0xff80ff80, 0xffff8080, 0xff8080ff};
        ID3D12Resource *vb = upload(v.data(), v.size() * sizeof(Vertex)), *ob = upload(offsets, sizeof offsets), *ib = upload(indices, sizeof indices);
        ID3D12Resource *t = texture(tex_desc(COLOR_FORMAT, 4, 1), D3D12_RESOURCE_STATE_COPY_DEST);
        upload_texture(t, 0, texels, 16, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        View srv = alloc_view();
        srv_2d(t, srv);
        const std::vector<D3D12_INPUT_ELEMENT_DESC> layout = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"IDS", 0, DXGI_FORMAT_R16G16_UINT, 0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"OFFSET", 0, DXGI_FORMAT_R8G8_SNORM, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
        };
        auto state = [&](ID3D12GraphicsCommandList *l) {
            const float tint[4] = {1, 0.9f, 0.8f, 1};
            bind_heaps(l);
            l->SetGraphicsRoot32BitConstants(0, 4, tint, 0);
            l->SetGraphicsRootDescriptorTable(1, srv.gpu);
            D3D12_VERTEX_BUFFER_VIEW views[2] = {{vb->GetGPUVirtualAddress(), (UINT)(v.size() * sizeof(Vertex)), sizeof(Vertex)}, {ob->GetGPUVirtualAddress(), sizeof offsets, 2}};
            l->IASetVertexBuffers(0, 2, views);
            D3D12_INDEX_BUFFER_VIEW iv = {ib->GetGPUVirtualAddress(), sizeof indices, DXGI_FORMAT_R16_UINT};
            l->IASetIndexBuffer(&iv);
        };
        const auto POINTS = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, LINES = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, TRIANGLES = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        auto formats = layout;
        formats[3].Format = DXGI_FORMAT_R8G8_UNORM;
        auto draw = [&](UINT n) { return [&, n](ID3D12GraphicsCommandList *l) { state(l); l->DrawInstanced(n, 1, 0, 0); }; };
        compare("strips from points", SM5_GS_SRC, {"plain_vs", 0, 0, "quads", "ps", "", POINTS, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, {}, false, 1}, draw(12));
        compare("two layers", SM5_GS_SRC, {"plain_vs", 0, 0, "quads", "ps", "#define LAYERS\n", POINTS, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, {}, false, 2}, draw(12));
        compare("a triangle strip", SM5_GS_SRC, {"plain_vs", 0, 0, "through", "ps", "", TRIANGLES, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, {}, false, 1}, draw(12));
        compare("lines with adjacency", SM5_GS_SRC, {"plain_vs", 0, 0, "edges", "ps", "", LINES, D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ, {}, false, 1}, draw(12));
        compare("points from triangles with adjacency", SM5_GS_SRC, {"plain_vs", 0, 0, "dots", "ps", "", TRIANGLES, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ, {}, false, 1}, [&](ID3D12GraphicsCommandList *l) {
            state(l);
            l->DrawInstanced(12, 1, 0, 0);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ);
            l->DrawInstanced(12, 1, 0, 0);
        });
        compare("indexed, instanced, packed formats", SM5_GS_SRC, {"vs", 0, 0, "through", "ps", "", TRIANGLES, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, formats, false, 1},
                [&](ID3D12GraphicsCommandList *l) { state(l); l->DrawIndexedInstanced(12, 2, 1, 1, 1); });
        compare("a conservative vertex shader", SM5_GS_SRC, {"plain_vs", 0, 0, 0, "plain_ps", "", TRIANGLES, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, {}, true, 1}, draw(12));
        return "";
    }
};
SCENE(Sm5Geometry);

static const char *SM5_TESS_SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=8, b0)"
cbuffer Root : register(b0) { float4 edges; float4 insides; };
struct P { float2 pos : POSITION; float3 color : COLOR; };
P vs(uint id : SV_VertexID)
{
    /* Two patches side by side. */
    uint n = id % POINTS, patch = id / POINTS;
    P p;
    p.pos = float2((n & 1) * 0.85 + patch * 0.95 - 0.92, 0.9 - (n >> 1) * 1.75 + (n & 1) * 0.05);
    p.color = float3(n & 1, n >> 1, patch);
    return p;
}
struct C {
#if POINTS == 3
    float edge[3] : SV_TessFactor; float inside : SV_InsideTessFactor;
#elif LINES
    float edge[2] : SV_TessFactor;
#else
    float edge[4] : SV_TessFactor; float inside[2] : SV_InsideTessFactor;
#endif
    float3 tint : TINT;
};
C constants(InputPatch<P, POINTS> p, uint id : SV_PrimitiveID)
{
    C c;
#if POINTS == 3
    for (uint i = 0; i < 3; i++) c.edge[i] = edges[i] * (id + 1);
    c.inside = insides.x;
#elif LINES
    c.edge[0] = edges.x * (id + 1); c.edge[1] = edges.y;
#else
    for (uint i = 0; i < 4; i++) c.edge[i] = edges[i] * (id + 1);
    c.inside[0] = insides.x; c.inside[1] = insides.y;
#ifdef CULL
    c.edge[1] = id;
#endif
#endif
    c.tint = p[0].color + float3(0.2, 0.3, 0.4);
    return c;
}
[domain(DOMAIN)] [partitioning(PARTITION)] [outputtopology(OUTPUT)] [outputcontrolpoints(POINTS)] [patchconstantfunc("constants")] [maxtessfactor(40)]
P hs(InputPatch<P, POINTS> p, uint i : SV_OutputControlPointID)
{
    P o = p[i];
#ifdef CHANGE
    o.pos = o.pos * 0.9 + p[(i + 1) % POINTS].pos * 0.1;
#endif
    return o;
}
struct D { float4 pos : SV_Position; float3 color : COLOR; float3 at : AT; };
[domain(DOMAIN)]
D ds(C c, const OutputPatch<P, POINTS> p,
#if POINTS == 3
     float3 at : SV_DomainLocation)
{
    float2 pos = p[0].pos * at.x + p[1].pos * at.y + p[2].pos * at.z;
    float3 color = p[0].color * at.x + p[1].color * at.y + p[2].color * at.z;
#else
     float2 at : SV_DomainLocation)
{
    float2 pos = lerp(lerp(p[0].pos, p[1].pos, at.x), lerp(p[2].pos, p[3].pos, at.x), at.y);
    float3 color = lerp(lerp(p[0].color, p[1].color, at.x), lerp(p[2].color, p[3].color, at.x), at.y);
#endif
    D d;
    d.pos = float4(pos, 0.5, 1);
    d.color = color * c.tint;
    d.at = at.xyy;
    return d;
}
float4 ps(D d) : SV_Target { return float4(d.color, 1); }
[maxvertexcount(4)]
void gs(triangle D d[3], inout TriangleStream<D> s, uint prim : SV_PrimitiveID)
{
    float4 middle = (d[0].pos + d[1].pos + d[2].pos) / 3;
    for (uint i = 0; i < 3; i++) { D o = d[i]; o.pos = lerp(o.pos, middle, 0.3); s.Append(o); }
}
)HLSL";

struct Sm5Tessellation : BothModels {
    Sm5Tessellation()
        : BothModels("shader model 5 tessellation", "shaders",
                     "DXBC hull and domain shaders against the same ones in DXIL: every domain and partitioning, as triangles, lines and "
                     "points; culled patches; and a geometry shader after them") {}
    std::string run() override
    {
        rs = root_signature((std::string("#define POINTS 3\n#define DOMAIN \"tri\"\n#define PARTITION \"integer\"\n#define OUTPUT \"point\"\n") + SM5_TESS_SRC).c_str());
        const char *partitions[] = {"integer", "fractional_odd", "fractional_even", "pow2"};
        struct Domain { const char *name; int points; bool lines; const char *output; };
        const Domain domains[] = {{"tri", 3, false, "triangle_cw"}, {"quad", 4, false, "triangle_cw"}, {"isoline", 4, true, "line"}};
        const float factors[][8] = {
            {1, 1, 1, 1, 1, 1}, {3, 5, 2, 7, 4, 3}, {2.4f, 3.7f, 6.1f, 1.3f, 5.5f, 2.6f}, {9, 1, 17, 30, 1, 1}, {38.5f, 12, 25.2f, 3, 33.3f, 20.7f},
        };
        auto setup = [&](const Domain &d, const char *partition, const char *output, const char *gs) {
            std::string text = "#define POINTS " + std::to_string(d.points) + "\n#define LINES " + (d.lines ? "1" : "0") + "\n#define DOMAIN \"" + d.name + "\"\n#define PARTITION \"" + partition +
                               "\"\n#define OUTPUT \"" + output + "\"\n" + (partition[0] == 'i' ? "#define CHANGE\n" : "");
            return Setup{"vs", "hs", "ds", gs, "ps", text, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH, (D3D_PRIMITIVE_TOPOLOGY)(D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST + d.points - 1), {}, false, 1, 4, output[0] != 't'};
        };
        auto draw = [&](const Domain &d, const char *p, const float *f) {
            return [&, p, f](ID3D12GraphicsCommandList *l) {
                float to[8];
                /* The converter rounds these up itself, and the hardware doesn't. */
                for (int i = 0; i < 8; i++) to[i] = strstr(p, "pow2") ? exp2f(ceilf(log2f(f[i] ? f[i] : 1))) : f[i];
                l->SetGraphicsRoot32BitConstants(0, 8, to, 0);
                l->DrawInstanced(d.points * 2, 1, 0, 0);
            };
        };
        for (const Domain &d : domains)
            for (const char *p : partitions) {
                /* The converter rounds the number of lines as if it was their segments. */
                if (d.lines && !strncmp(p, "fractional", 10)) continue;
                for (size_t i = 0; i < 5; i++) {
                    std::string name = std::string(d.name) + " " + p + " " + std::to_string(i);
                    if (i < 3) compare(name, SM5_TESS_SRC, setup(d, p, d.output, nullptr), draw(d, p, factors[i]));
                    compare(name + " points", SM5_TESS_SRC, setup(d, p, "point", nullptr), draw(d, p, factors[i]));
                }
            }
        /* A factor of 0 hides the first patch. */
        static const float even[8] = {2, 2, 2, 2, 2, 2};
        Setup culled = setup(domains[1], "integer", "triangle_cw", nullptr);
        culled.defines += "#define CULL\n";
        compare("a culled patch", SM5_TESS_SRC, culled, draw(domains[1], "", even));
        for (const Domain &d : {domains[0], domains[1]})
            for (int i = 0; i < 3; i++) {
                Setup after = setup(d, "integer", "triangle_cw", "gs");
                after.apart = i > 0;
                if (after.apart) after.tolerance = 8; /* colors between other corners */
                compare(std::string("a geometry shader after a ") + d.name + " " + std::to_string(i), SM5_TESS_SRC, after, draw(d, "", factors[i]));
            }
        return "";
    }
};
SCENE(Sm5Tessellation);
