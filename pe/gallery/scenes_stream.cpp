/* Stream output: what the vertex or geometry shader outputs, written to buffers. */
#include "gallery.h"
#include <array>

static const char *STREAM_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | ALLOW_STREAM_OUTPUT)"
struct In { uint id : SV_VertexID; uint instance : SV_InstanceID; float extra : EXTRA; };
struct Out { nointerpolation uint2 ids : IDS; float4 pos : SV_Position; float3 value[2] : VALUE; float one : ONE; };
Out vs(In i)
{
    Out o;
    o.ids = uint2(i.id, i.instance);
    o.pos = float4(i.id == 1 ? 3 : -1, i.id == 2 ? 3 : -1, 0.5, 1);
    o.value[0] = float3(i.id, i.id * 2, i.id * 3);
    o.value[1] = i.extra * float3(1, 10, 100);
    o.one = 7;
    return o;
}
float4 ps(Out i) : SV_Target { return float4(0, 1, 0, 1); }
)HLSL";

struct StreamedVertices : Checks {
    StreamedVertices()
        : Checks("stream output of vertex shaders", "stream output",
                 "Lists and strips of points, lines and triangles, indexed and instanced, into two buffers with gaps; full buffers; "
                 "filled sizes that carry on; both counts of the query; and drawing at the same time") {}
    ID3D12RootSignature *rs;
    Blob vs, ps;
    ID3D12Resource *vb, *ib, *a, *b, *filled, *query, *rt;
    ID3D12QueryHeap *heap;

    struct Vertex { uint32_t id; float extra10; uint32_t gap; float y; }; /* buffer 0: IDS.x, VALUE1.y, a gap, VALUE0.y */

    ID3D12PipelineState *pipeline(D3D12_PRIMITIVE_TOPOLOGY_TYPE type, bool draws)
    {
        static const D3D12_SO_DECLARATION_ENTRY decl[] = {
            {0, "IDS", 0, 0, 1, 0}, {0, "value", 1, 1, 1, 0}, {0, nullptr, 0, 0, 1, 0}, {0, "VALUE", 0, 1, 1, 0},
            {0, "ONE", 0, 0, 1, 1}, {0, "IDS", 0, 1, 1, 1},
        };
        static const UINT strides[] = {16, 12};
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, draws ? ps : Blob(), draws ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_UNKNOWN, type);
        static const D3D12_INPUT_ELEMENT_DESC in = {"EXTRA", 0, DXGI_FORMAT_R32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
        d.InputLayout = {&in, 1};
        d.StreamOutput = {decl, 6, strides, 2, draws ? 0 : D3D12_SO_NO_RASTERIZED_STREAM};
        d.DSVFormat = DXGI_FORMAT_UNKNOWN;
        d.DepthStencilState = {};
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        return graphics_pso(d);
    }

    struct Draw { const char *name; D3D_PRIMITIVE_TOPOLOGY topology; UINT count, instances; bool indexed; std::vector<UINT> ids; };

    std::string run() override
    {
        rs = root_signature(STREAM_SRC);
        vs = compile(STREAM_SRC, "vs", "vs_6_0");
        ps = compile(STREAM_SRC, "ps", "ps_6_0");
        if (!vs.ok() || !ps.ok()) return "shaders: " + g.error;
        float extra[16];
        uint16_t indices[8] = {5, 3, 4, 0, 2, 1, 7, 6};
        for (int i = 0; i < 16; i++) extra[i] = i + 0.5f;
        vb = upload(extra, sizeof extra);
        ib = upload(indices, sizeof indices);
        a = buffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_STREAM_OUT);
        b = buffer(4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_STREAM_OUT);
        filled = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        query = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        rt = texture(tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_QUERY_HEAP_DESC q = {D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 2, 0};
        if (FAILED(g.dev->CreateQueryHeap(&q, IID_PPV_ARGS(&heap)))) return "CreateQueryHeap";
        ID3D12PipelineState *psos[4] = {nullptr, pipeline(D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, false), pipeline(D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, false),
                                        pipeline(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, false)};
        ID3D12PipelineState *drawing = pipeline(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, true);
        if (!psos[1] || !psos[2] || !psos[3] || !drawing) return "pipeline: " + g.error;

        std::vector<Draw> draws = {
            {"points", D3D_PRIMITIVE_TOPOLOGY_POINTLIST, 3, 1, false, {0, 1, 2}},
            {"a line list", D3D_PRIMITIVE_TOPOLOGY_LINELIST, 5, 1, false, {0, 1, 2, 3}},
            {"a line strip", D3D_PRIMITIVE_TOPOLOGY_LINESTRIP, 4, 1, false, {0, 1, 1, 2, 2, 3}},
            {"a triangle list, twice", D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, 6, 2, false, {0, 1, 2, 3, 4, 5}},
            {"an indexed triangle list", D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, 6, 1, true, {5, 3, 4, 0, 2, 1}},
            {"a triangle strip", D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, 6, 1, false, {0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4}},
            {"an indexed line strip, twice", D3D_PRIMITIVE_TOPOLOGY_LINESTRIP, 3, 2, true, {5, 3, 3, 4}},
        };
        for (auto &d : draws) {
            stream(psos[per(d.topology)], d, 4096, 1, false);
            std::vector<UINT> want;
            for (UINT i = 0; i < d.instances; i++) want.insert(want.end(), d.ids.begin(), d.ids.end());
            check_written(d.name, want, want.size() / per(d.topology), d.ids.size());
        }
        /* Room for two and a half triangles in the first buffer, after 8 bytes: whole ones only. */
        Draw list = {"", D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, 9, 1, false, {}};
        stream(psos[3], list, 8 + 16 * 7, 1, false);
        check_written("a full buffer", {0, 1, 2, 3, 4, 5}, 3, 9);
        list.count = 3;
        stream(psos[3], list, 4096, 3, false);
        check_written("three draws in a row", {0, 1, 2, 0, 1, 2, 0, 1, 2}, 3, 9);
        stream(drawing, list, 4096, 1, true);
        check_written("while drawing", {0, 1, 2}, 1, 3);
        auto px = read_texture(rt, D3D12_RESOURCE_STATE_RENDER_TARGET);
        check(px[5] == 0xff00ff00, "and the draw is drawn", hex(px[5]));
        return "";
    }
    static UINT per(D3D_PRIMITIVE_TOPOLOGY t) { return t == D3D_PRIMITIVE_TOPOLOGY_POINTLIST ? 1 : t <= D3D_PRIMITIVE_TOPOLOGY_LINESTRIP ? 2 : 3; }
    static std::string hex(uint32_t v)
    {
        char s[16];
        snprintf(s, sizeof s, "%08x", v);
        return s;
    }

    /* The first buffer starts 8 bytes in, the second at its start. */
    void stream(ID3D12PipelineState *pso, const Draw &d, UINT size, int times, bool draws)
    {
        ID3D12Resource *start = upload(std::vector<uint32_t>{8, 0, 0, 0}.data(), 16);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->CopyBufferRegion(filled, 0, start, 0, 16);
            barrier(l, filled, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            if (draws) {
                D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
                const float red[4] = {1, 0, 0, 1};
                g.dev->CreateRenderTargetView(rt, nullptr, rtv);
                l->ClearRenderTargetView(rtv, red, 0, nullptr);
                l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
                viewport(l, 0, 0, 4, 4);
            }
            l->SetGraphicsRootSignature(rs);
            l->SetPipelineState(pso);
            D3D12_STREAM_OUTPUT_BUFFER_VIEW v[2] = {{a->GetGPUVirtualAddress(), size, filled->GetGPUVirtualAddress()},
                                                    {b->GetGPUVirtualAddress(), 4096, filled->GetGPUVirtualAddress() + 8}};
            l->SOSetTargets(0, 2, v);
            D3D12_VERTEX_BUFFER_VIEW vbv = {vb->GetGPUVirtualAddress(), 64, 4};
            D3D12_INDEX_BUFFER_VIEW ibv = {ib->GetGPUVirtualAddress(), 16, DXGI_FORMAT_R16_UINT};
            l->IASetVertexBuffers(0, 1, &vbv);
            l->IASetIndexBuffer(&ibv);
            l->IASetPrimitiveTopology(d.topology);
            l->BeginQuery(heap, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 1);
            for (int i = 0; i < times; i++) {
                if (d.indexed) l->DrawIndexedInstanced(d.count, d.instances, 0, 0, 0);
                else l->DrawInstanced(d.count, d.instances, 0, 0);
            }
            l->EndQuery(heap, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 1);
            l->ResolveQueryData(heap, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 1, 1, query, 16);
            l->SOSetTargets(0, 0, nullptr);
            barrier(l, filled, D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_DEST);
        });
    }

    /* `needed`: primitives there'd be with room, `last`: vertices per instance. */
    void check_written(const char *name, const std::vector<UINT> &ids, size_t needed, size_t last)
    {
        auto first = read_buffer(a, D3D12_RESOURCE_STATE_STREAM_OUT, 4096), second = read_buffer(b, D3D12_RESOURCE_STATE_STREAM_OUT, 4096);
        auto sizes = read_buffer(filled, D3D12_RESOURCE_STATE_COPY_DEST, 16), counts = read_buffer(query, D3D12_RESOURCE_STATE_COPY_DEST, 32);
        std::string wrong;
        for (size_t i = 0; i < ids.size() && wrong.empty(); i++) {
            Vertex v;
            struct { float one; uint32_t instance; } w;
            memcpy(&v, first.data() + 8 + i * 16, 16);
            memcpy(&w, second.data() + i * 12, 8);
            if (v.id != ids[i] || v.extra10 != (ids[i] + 0.5f) * 10 || v.y != ids[i] * 2.f || w.one != 7 || w.instance != i / last)
                wrong = "vertex " + std::to_string(i) + ": id " + std::to_string(v.id) + ", " + std::to_string(v.extra10) + ", " + std::to_string(v.y) +
                        ", instance " + std::to_string(w.instance) + "; want id " + std::to_string(ids[i]);
        }
        check(wrong.empty(), name, wrong);
        uint32_t size[4];
        uint64_t count[4];
        memcpy(size, sizes.data(), 16);
        memcpy(count, counts.data(), 32);
        check(size[0] == 8 + ids.size() * 16 && size[2] == ids.size() * 12, std::string(name) + ": filled sizes",
              std::to_string(size[0]) + " and " + std::to_string(size[2]));
        size_t per = last ? count[2] : 0;
        check(count[3] == needed && per <= needed && (needed == per || std::string(name) == "a full buffer"), std::string(name) + ": the query",
              std::to_string(count[2]) + " written of " + std::to_string(count[3]) + ", want " + std::to_string(needed));
    }
};
SCENE(StreamedVertices);

/* Each input point becomes (id % 3) strips of 3 + strip vertices; every vertex says where it's from. */
static const char *STREAM_GS_SRC = R"HLSL(
#define RS "RootFlags(ALLOW_STREAM_OUTPUT), RootConstants(num32BitConstants=1, b0)"
cbuffer Root : register(b0) { uint first; };
struct Point { uint id : ID; uint instance : INSTANCE; };
Point vs(uint id : SV_VertexID, uint instance : SV_InstanceID) { Point p; p.id = id + first; p.instance = instance; return p; }
struct Out { uint4 from : FROM; float4 pos : SV_Position; float value : VALUE; };
[instance(2)] [maxvertexcount(12)]
void gs(point Point p[1], inout TriangleStream<Out> s, uint own : SV_GSInstanceID, uint prim : SV_PrimitiveID)
{
    for (uint strip = 0; strip < p[0].id % 3; strip++) {
        for (uint v = 0; v < 3 + strip; v++) {
            Out o;
            o.from = uint4(p[0].id, p[0].instance, own, strip * 16 + v);
            o.pos = float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0.5, 1);
            o.value = prim + 0.5;
            s.Append(o);
        }
        s.RestartStrip();
    }
}
float4 ps(Out i) : SV_Target { return float4(0, 1, 0, 1); }

struct A { uint a : A; };
struct B { uint2 b : B; };
[maxvertexcount(4)]
void two(point Point p[1], inout PointStream<A> s, inout PointStream<B> t)
{
    A a; B b;
    a.a = p[0].id;
    s.Append(a);
    b.b = uint2(p[0].id, 100 + p[0].instance);
    t.Append(b);
    if (p[0].id & 1) { b.b.x += 1000; t.Append(b); }
}
)HLSL";

struct StreamedGeometry : Checks {
    StreamedGeometry()
        : Checks("stream output of geometry shaders", "stream output",
                 "Strips of several lengths with cuts, from instanced draws of an instanced geometry shader, in order; a full buffer; "
                 "two streams at once; and drawing at the same time") {}
    ID3D12RootSignature *rs;
    Blob vs;
    ID3D12Resource *out[2], *filled, *query, *rt;
    ID3D12QueryHeap *heap;

    ID3D12PipelineState *pipeline(const char *gs, const D3D12_SO_DECLARATION_ENTRY *decl, UINT n, const UINT *strides, bool draws)
    {
        Blob ps = draws ? compile(STREAM_GS_SRC, "ps", "ps_6_0") : Blob();
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = pso_desc(rs, vs, ps, draws ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_UNKNOWN, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT);
        Blob g_ = compile(STREAM_GS_SRC, gs, "gs_6_0");
        if (!g_.ok()) return nullptr;
        d.GS = g_.code();
        d.StreamOutput = {decl, n, strides, 2, draws ? 0 : D3D12_SO_NO_RASTERIZED_STREAM};
        d.DSVFormat = DXGI_FORMAT_UNKNOWN;
        d.DepthStencilState = {};
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        return graphics_pso(d);
    }
    void stream(ID3D12PipelineState *pso, UINT points, UINT instances, UINT size, bool draws)
    {
        std::vector<uint32_t> none(16);
        ID3D12Resource *start = upload(none.data(), 64);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->CopyBufferRegion(filled, 0, start, 0, 16);
            barrier(l, filled, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            if (draws) {
                D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
                const float red[4] = {1, 0, 0, 1};
                g.dev->CreateRenderTargetView(rt, nullptr, rtv);
                l->ClearRenderTargetView(rtv, red, 0, nullptr);
                l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
                viewport(l, 0, 0, 4, 4);
            }
            l->SetGraphicsRootSignature(rs);
            l->SetGraphicsRoot32BitConstant(0, 5, 0);
            l->SetPipelineState(pso);
            D3D12_STREAM_OUTPUT_BUFFER_VIEW v[2];
            for (int i = 0; i < 2; i++) v[i] = {out[i]->GetGPUVirtualAddress(), size, filled->GetGPUVirtualAddress() + 8 * i};
            l->SOSetTargets(0, 2, v);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            for (int s = 0; s < 2; s++) l->BeginQuery(heap, (D3D12_QUERY_TYPE)(D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0 + s), s);
            l->DrawInstanced(points, instances, 0, 0);
            for (int s = 0; s < 2; s++) {
                l->EndQuery(heap, (D3D12_QUERY_TYPE)(D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0 + s), s);
                l->ResolveQueryData(heap, (D3D12_QUERY_TYPE)(D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0 + s), s, 1, query, 16 * s);
            }
            l->SOSetTargets(0, 0, nullptr);
            barrier(l, filled, D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_DEST);
        });
    }
    std::vector<uint32_t> words(ID3D12Resource *r, D3D12_RESOURCE_STATES s, size_t bytes)
    {
        auto b = read_buffer(r, s, bytes);
        std::vector<uint32_t> w(bytes / 4);
        memcpy(w.data(), b.data(), bytes);
        return w;
    }

    std::string run() override
    {
        const UINT SIZE = 1 << 16;
        rs = root_signature(STREAM_GS_SRC);
        vs = compile(STREAM_GS_SRC, "vs", "vs_6_0");
        for (auto &o : out) o = buffer(SIZE, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_STREAM_OUT);
        filled = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        query = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        rt = texture(tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_QUERY_HEAP_DESC q = {D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 2, 0};
        if (FAILED(g.dev->CreateQueryHeap(&q, IID_PPV_ARGS(&heap)))) return "CreateQueryHeap";

        const D3D12_SO_DECLARATION_ENTRY decl[] = {{0, "FROM", 0, 0, 4, 0}, {0, "VALUE", 0, 0, 1, 0}};
        const UINT strides[] = {20, 0};
        ID3D12PipelineState *only = pipeline("gs", decl, 2, strides, false), *drawing = pipeline("gs", decl, 2, strides, true);
        if (!only || !drawing) return "pipeline: " + g.error;
        std::vector<std::array<uint32_t, 5>> want;
        const UINT POINTS = 90, INSTANCES = 3;
        for (UINT instance = 0; instance < INSTANCES; instance++)
            for (UINT p = 0; p < POINTS; p++)
                for (UINT own = 0; own < 2; own++)
                    for (UINT strip = 0; strip < (p + 5) % 3; strip++)
                        for (UINT t = 0; t < 1 + strip; t++)
                            for (UINT v = 0; v < 3; v++) {
                                float value = p + 0.5f;
                                uint32_t bits;
                                memcpy(&bits, &value, 4);
                                want.push_back({p + 5, instance, own, strip * 16 + t + (t & 1 && v ? 3 - v : v), bits});
                            }
        auto compare = [&](const char *name, size_t vertices) {
            auto got = words(out[0], D3D12_RESOURCE_STATE_STREAM_OUT, vertices * 20);
            auto size = words(filled, D3D12_RESOURCE_STATE_COPY_DEST, 4), n = words(query, D3D12_RESOURCE_STATE_COPY_DEST, 16);
            std::string wrong;
            for (size_t i = 0; i < vertices && wrong.empty(); i++)
                if (memcmp(&got[i * 5], want[i].data(), 20)) {
                    char s[160];
                    const uint32_t *a = &got[i * 5], *b = want[i].data();
                    snprintf(s, sizeof s, "vertex %zu: %u %u %u %x %x, not %u %u %u %x %x", i, a[0], a[1], a[2], a[3], a[4], b[0], b[1], b[2], b[3], b[4]);
                    wrong = s;
                }
            check(wrong.empty(), name, wrong);
            check(size[0] == vertices * 20, std::string(name) + ": filled size", std::to_string(size[0]) + ", not " + std::to_string(vertices * 20));
            check(n[0] == vertices / 3 && n[2] == want.size() / 3, std::string(name) + ": the query", std::to_string(n[0]) + " of " + std::to_string(n[2]));
        };
        stream(only, POINTS, INSTANCES, SIZE, false);
        compare("strips", want.size());
        stream(only, POINTS, INSTANCES, 20 * 3 * 100 + 40, false);
        compare("a full buffer", 300);
        stream(drawing, POINTS, INSTANCES, SIZE, true);
        compare("while drawing", want.size());
        auto px = read_texture(rt, D3D12_RESOURCE_STATE_RENDER_TARGET);
        check(px[5] == 0xff00ff00, "and the draw is drawn", std::to_string(px[5]));

        const D3D12_SO_DECLARATION_ENTRY both[] = {{0, "A", 0, 0, 1, 0}, {1, "B", 0, 0, 2, 1}};
        const UINT two[] = {4, 8};
        ID3D12PipelineState *pso = pipeline("two", both, 2, two, false);
        check(pso != nullptr, "a pipeline of two streams", g.error);
        if (!pso) return "";
        stream(pso, 100, 2, SIZE, false);
        auto a = words(out[0], D3D12_RESOURCE_STATE_STREAM_OUT, 800), b = words(out[1], D3D12_RESOURCE_STATE_STREAM_OUT, 300 * 8);
        auto size = words(filled, D3D12_RESOURCE_STATE_COPY_DEST, 16), n = words(query, D3D12_RESOURCE_STATE_COPY_DEST, 32);
        bool first = true, second = true;
        size_t at = 0;
        for (UINT i = 0; i < 200; i++) {
            UINT id = i % 100 + 5;
            first &= a[i] == id;
            second &= b[at * 2] == id && b[at * 2 + 1] == 100 + i / 100;
            at++;
            if (id & 1) second &= b[at * 2] == id + 1000, at++;
        }
        check(first && size[0] == 800, "the first stream", std::to_string(size[0]) + " bytes, starting " + std::to_string(a[0]));
        check(second && size[2] == at * 8, "the second stream", std::to_string(size[2]) + " bytes, starting " + std::to_string(b[0]) + " " + std::to_string(b[1]));
        check(n[0] == 200 && n[4] == at, "both queries", std::to_string(n[0]) + " and " + std::to_string(n[4]));
        return "";
    }
};
SCENE(StreamedGeometry);
