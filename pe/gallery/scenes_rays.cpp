/* Ray tracing (DXR 1.1): acceleration structures, RayQuery, and pipelines of ray shaders. Every
 * ray's result is written to a buffer and compared with what the geometry says. */
#include "gallery.h"
#include <cmath>
#include <cstring>

/* One small world for all the scenes, seen by rays down +Z from the middle of each cell of an
 * 8x4 grid (a quarter across it, to stay off diagonals). `quads` has two geometries, a unit quad
 * at x 0 (opaque) and one at x 1 (not opaque), of two triangles each; `boxes` has two unit boxes. */
struct World {
    ID3D12Resource *quads = nullptr, *boxes = nullptr, *top = nullptr, *scratch = nullptr, *instances = nullptr;
    ID3D12Resource *vertices, *indices, *bounds, *shift;
    UINT64 top_scratch = 0;
};

static bool has_rays()
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 o = {};
    return feature(D3D12_FEATURE_D3D12_OPTIONS5, o) && o.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
}

static ID3D12Resource *uav_buffer(UINT64 size, D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
{
    return buffer(size, D3D12_HEAP_TYPE_DEFAULT, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
}

static D3D12_RAYTRACING_INSTANCE_DESC instance(ID3D12Resource *blas, UINT id, UINT contribution, float x, float y, float scale = 1, UINT mask = 0xff)
{
    D3D12_RAYTRACING_INSTANCE_DESC d = {};
    d.Transform[0][0] = d.Transform[1][1] = d.Transform[2][2] = scale;
    d.Transform[0][3] = x;
    d.Transform[1][3] = y;
    d.InstanceID = id;
    d.InstanceMask = mask;
    d.InstanceContributionToHitGroupIndex = contribution;
    d.AccelerationStructure = blas->GetGPUVirtualAddress();
    return d;
}

static std::string make_world(World &w, ID3D12Device5 *dev)
{
    /* The second quad's vertices are at x 0 too: its geometry's transform moves it. */
    const float v[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
    const uint16_t ix[6] = {0, 1, 2, 2, 1, 3};
    const D3D12_RAYTRACING_AABB b[2] = {{0, 0, 0, 1, 1, 1}, {1, 0, 0, 2, 1, 1}};
    const float m[12] = {1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0};
    w.vertices = upload(v, sizeof v);
    w.indices = upload(ix, sizeof ix);
    w.bounds = upload(b, sizeof b);
    w.shift = upload(m, sizeof m);
    D3D12_RAYTRACING_GEOMETRY_DESC gq[2] = {}, gb = {};
    for (int i = 0; i < 2; i++) {
        gq[i].Flags = i ? D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION : D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        auto &t = gq[i].Triangles;
        t = {i ? w.shift->GetGPUVirtualAddress() : 0, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 6, 4, w.indices->GetGPUVirtualAddress(),
             {w.vertices->GetGPUVirtualAddress(), 12}};
    }
    gb.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
    gb.AABBs = {2, {w.bounds->GetGPUVirtualAddress(), sizeof(D3D12_RAYTRACING_AABB)}};
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC d[3] = {};
    d[0].Inputs = {D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE, 2, D3D12_ELEMENTS_LAYOUT_ARRAY, {}};
    d[0].Inputs.pGeometryDescs = gq;
    d[1].Inputs = {D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE, 1, D3D12_ELEMENTS_LAYOUT_ARRAY, {}};
    d[1].Inputs.pGeometryDescs = &gb;
    d[2].Inputs = {D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE, 5, D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS, {}};
    ID3D12Resource **out[3] = {&w.quads, &w.boxes, &w.top};
    UINT64 need = 0;
    for (int i = 0; i < 3; i++) {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO p = {};
        dev->GetRaytracingAccelerationStructurePrebuildInfo(&d[i].Inputs, &p);
        if (!p.ResultDataMaxSizeInBytes || !p.ScratchDataSizeInBytes) return "prebuild info is empty";
        *out[i] = uav_buffer(p.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        if (!*out[i]) return "acceleration structure buffer";
        d[i].DestAccelerationStructureData = (*out[i])->GetGPUVirtualAddress();
        need += (p.ScratchDataSizeInBytes + 255) & ~255ull;
    }
    w.scratch = uav_buffer(need);
    UINT64 at = w.scratch->GetGPUVirtualAddress();
    for (auto &b : d) {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO p = {};
        b.ScratchAccelerationStructureData = at;
        dev->GetRaytracingAccelerationStructurePrebuildInfo(&b.Inputs, &p);
        at += (p.ScratchDataSizeInBytes + 255) & ~255ull;
    }
    /* Instances through pointers, in reverse, with padding between. */
    struct Data {
        UINT64 pointers[6];
        D3D12_RAYTRACING_INSTANCE_DESC i[5];
    } data = {};
    data.i[0] = instance(w.quads, 5, 0, 0, 0);
    data.i[1] = instance(w.quads, 6, 2, 0, 2);
    data.i[2] = instance(w.boxes, 7, 4, 4, 0);
    data.i[3] = instance(w.boxes, 8, 5, 4, 2, 2);
    data.i[4] = instance(w.quads, 9, 0, 2, 0, 1, 0x2); /* masked out of most rays */
    w.instances = upload(&data, sizeof data);
    UINT64 base = w.instances->GetGPUVirtualAddress();
    for (int i = 0; i < 5; i++) data.pointers[i] = base + offsetof(Data, i) + (4 - i) * sizeof data.i[0];
    w.instances->Release();
    w.instances = upload(&data, sizeof data);
    base = w.instances->GetGPUVirtualAddress();
    for (int i = 0; i < 5; i++) data.pointers[i] = base + offsetof(Data, i) + (4 - i) * sizeof data.i[0];
    void *p;
    if (FAILED(w.instances->Map(0, nullptr, &p))) return "Map";
    memcpy(p, &data, sizeof data);
    w.instances->Unmap(0, nullptr);
    d[2].Inputs.InstanceDescs = base;
    immediate([&](ID3D12GraphicsCommandList *l) {
        ID3D12GraphicsCommandList4 *l4 = nullptr;
        if (FAILED(l->QueryInterface(IID_ID3D12GraphicsCommandList4, (void **)&l4))) return;
        l4->BuildRaytracingAccelerationStructure(&d[0], 0, nullptr);
        l4->BuildRaytracingAccelerationStructure(&d[1], 0, nullptr);
        uav_barrier(l);
        l4->BuildRaytracingAccelerationStructure(&d[2], 0, nullptr);
        uav_barrier(l);
        l4->Release();
    });
    return "";
}

/* What a ray at (x, y) meets first: the instance's ID (0: nothing), its geometry and primitive. */
struct Met {
    UINT id, geometry, primitive;
};
static Met meets(UINT x, UINT y, UINT mask)
{
    if (x < 2 && y == 0) return {5, x, 0};
    if (x < 2 && y == 2) return {6, x, 0};
    if (x >= 2 && x < 4 && y == 0 && (mask & 2) && mask != 0xfd) return {9, x - 2, 0};
    if (x >= 4 && x < 6 && y == 0) return {7, 0, x - 4};
    if (x >= 4 && y >= 2) return {8, 0, (x - 4) / 2};
    return {0, 0, 0};
}

static void AS_view(ID3D12Resource *as, View v)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.RaytracingAccelerationStructure.Location = as ? as->GetGPUVirtualAddress() : 0;
    g.dev->CreateShaderResourceView(nullptr, &d, v.cpu);
}

static const char *QUERY_SRC = R"HLSL(
#define RS "SRV(t0), DescriptorTable(SRV(t1, numDescriptors=2)), UAV(u0)"
RaytracingAccelerationStructure root_scene : register(t0);
RaytracingAccelerationStructure table_scene : register(t1);
RaytracingAccelerationStructure null_scene : register(t2);
struct Out { uint what; float t; float2 bary; uint candidates; uint table; uint nothing; uint culled; };
RWStructuredBuffer<Out> output : register(u0);
RayDesc ray(uint2 at) { RayDesc r = {float3(at + float2(0.25, 0.5), -10), 0, float3(0, 0, 1), 100}; return r; }
[numthreads(8, 4, 1)]
void cs(uint2 at : SV_DispatchThreadID)
{
    Out o = (Out)0;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(root_scene, RAY_FLAG_NONE, 0xfd, ray(at));
    while (q.Proceed()) {
        o.candidates++;
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) q.CommitProceduralPrimitiveHit(5 + q.CandidatePrimitiveIndex());
        else if (q.CandidateInstanceID() != 6) q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() != COMMITTED_NOTHING) {
        o.what = q.CommittedInstanceID() * 100 + q.CommittedGeometryIndex() * 10 + q.CommittedPrimitiveIndex();
        o.t = q.CommittedRayT();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) o.bary = q.CommittedTriangleBarycentrics();
    }
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> s;
    s.TraceRayInline(table_scene, RAY_FLAG_NONE, 0xff, ray(at));
    s.Proceed();
    o.table = s.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? s.CommittedInstanceID() : 0;
    s.TraceRayInline(null_scene, RAY_FLAG_NONE, 0xff, ray(at));
    s.Proceed();
    o.nothing = s.CommittedStatus();
    output[at.y * 8 + at.x] = o;
}
)HLSL";

struct InlineRays : Checks {
    InlineRays()
        : Checks("inline ray tracing", "advanced",
                 "RayQuery over bottom levels of indexed triangles and boxes under a top level of instance pointers: transforms, masks, "
                 "candidates, barycentrics; structures from a root SRV, a descriptor and a null descriptor") {}
    std::string run() override
    {
        if (!has_rays()) return "unsupported: RaytracingTier is below 1.1";
        ID3D12Device5 *dev = nullptr;
        if (FAILED(g.dev->QueryInterface(IID_ID3D12Device5, (void **)&dev))) return "ID3D12Device5";
        World w;
        std::string e = make_world(w, dev);
        if (!e.empty()) return e;
        ID3D12RootSignature *rs = root_signature(QUERY_SRC);
        ID3D12PipelineState *pso = compute_pso(rs, compile(QUERY_SRC, "cs", "cs_6_5"));
        if (!pso) return "pipeline: " + g.error;
        View v = alloc_view(2);
        AS_view(w.top, v);
        AS_view(nullptr, view_at(v, 1));
        struct Out { UINT what; float t, bary[2]; UINT candidates, table, nothing, culled; };
        ID3D12Resource *out = uav_buffer(32 * sizeof(Out));
        immediate([&](ID3D12GraphicsCommandList *l) {
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootShaderResourceView(0, w.top->GetGPUVirtualAddress());
            l->SetComputeRootDescriptorTable(1, v.gpu);
            l->SetComputeRootUnorderedAccessView(2, out->GetGPUVirtualAddress());
            l->Dispatch(1, 1, 1);
        });
        auto bytes = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 32 * sizeof(Out));
        const Out *o = (const Out *)bytes.data();
        for (UINT i = 0; i < 32; i++) {
            char at[32];
            snprintf(at, sizeof at, " at %u,%u", i % 8, i / 8);
            Met m = meets(i % 8, i / 8, 0xfd), all = meets(i % 8, i / 8, 0xff);
            bool ignored = m.id == 6 && m.geometry == 1, box = m.id >= 7;
            equal(o[i].what, ignored ? 0 : m.id * 100 + m.geometry * 10 + m.primitive, std::string("what's hit") + at);
            if (m.id && !ignored) {
                float t = box ? 5.0f + m.primitive : 10.0f;
                check(o[i].t == t, std::string("distance") + at, std::to_string(o[i].t));
                if (!box) check(fabsf(o[i].bary[0] - 0.25f) < 1e-4f && fabsf(o[i].bary[1] - 0.5f) < 1e-4f, std::string("barycentrics") + at);
            }
            check((o[i].candidates != 0) == (box || m.geometry == 1), std::string("candidates") + at, std::to_string(o[i].candidates));
            equal(o[i].table, all.id == 7 || all.id == 8 ? 0 : all.id, std::string("through a descriptor") + at);
            equal(o[i].nothing, 0, std::string("a null structure") + at);
        }
        return "";
    }
};
SCENE(InlineRays);

static const char *RAYS_SRC = R"HLSL(
#define RS "SRV(t0), UAV(u0), DescriptorTable(SRV(t1)), RootConstants(num32BitConstants=1, b0)"
#define LOCAL "RootFlags(LOCAL_ROOT_SIGNATURE), RootConstants(num32BitConstants=1, b0, space=1), SRV(t0, space=1)"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> output : register(u0);
Buffer<uint> typed : register(t1);
cbuffer Root : register(b0) { uint base; };
cbuffer Record : register(b0, space1) { uint tag; };
StructuredBuffer<uint> words : register(t0, space1);
struct Payload { uint value; uint depth; };
struct Call { uint value; };
struct Box { uint tag; };
RayDesc down(float2 at) { RayDesc r = {float3(at, -10), 0, float3(0, 0, 1), 100}; return r; }

[shader("raygeneration")] void RayGen()
{
    uint2 at = DispatchRaysIndex().xy;
    Payload p = {0, 0};
    TraceRay(scene, RAY_FLAG_NONE, 0xfd, 0, 1, 0, down(at + float2(0.25, 0.5)), p);
    output[base + at.y * DispatchRaysDimensions().x + at.x] = p.value + typed[at.x & 1];
}
[shader("raygeneration")] void Other() { output[base + DispatchRaysIndex().x] = 77 + DispatchRaysDimensions().x; }
[shader("miss")] void Miss(inout Payload p) { p.value = 1; }
[shader("miss")] void Away(inout Payload p) { p.value = tag + words[0]; }
[shader("closesthit")] void Quad(inout Payload p, BuiltInTriangleIntersectionAttributes a)
{
    p.value = tag + InstanceID() * 100 + GeometryIndex() * 10 + PrimitiveIndex() + words[1];
    if (p.depth == 0) {
        Payload q = {0, 1};
        RayDesc r = {WorldRayOrigin(), 0, float3(0, 0, -1), 100};
        TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 1, r, q);
        p.value += q.value * 100000;
    }
}
[shader("anyhit")] void Some(inout Payload p, BuiltInTriangleIntersectionAttributes a) { if (InstanceID() == 6) IgnoreHit(); }
[shader("intersection")] void Hull() { Box b = {tag + PrimitiveIndex()}; ReportHit(5, 0, b); }
[shader("closesthit")] void Inside(inout Payload p, Box b)
{
    Call c = {b.tag};
    CallShader(1, c);
    p.value = c.value + InstanceID() * 100;
}
[shader("callable")] void Unused(inout Call c) { c.value = 0; }
[shader("callable")] void Triple(inout Call c) { c.value *= 3; }
)HLSL";

static const char *LATER_SRC = R"HLSL(
struct Payload { uint value; uint depth; };
[shader("miss")] void Late(inout Payload p) { p.value = 9; }
)HLSL";

/* A whole pipeline described in HLSL, but for the library itself. */
static const char *SUBOBJECT_SRC = R"HLSL(
GlobalRootSignature Global = {"SRV(t0), UAV(u0)"};
LocalRootSignature Records = {"RootConstants(num32BitConstants=1, b0, space=1)"};
SubobjectToExportsAssociation Which = {"Records", "Group"};
TriangleHitGroup Group = {"", "Hit"};
RaytracingShaderConfig Shaders = {4, 8};
RaytracingPipelineConfig Pipeline = {1};
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> output : register(u0);
cbuffer Record : register(b0, space1) { uint tag; };
struct Payload { uint value; };
[shader("raygeneration")] void Gen()
{
    Payload p = {0};
    RayDesc r = {float3(DispatchRaysIndex().xy + float2(0.25, 0.5), -10), 0, float3(0, 0, 1), 100};
    TraceRay(scene, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0xfd, 0, 0, 0, r, p);
    output[DispatchRaysIndex().y * 8 + DispatchRaysIndex().x] = p.value;
}
[shader("miss")] void None(inout Payload p) { p.value = 3; }
[shader("closesthit")] void Hit(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.value = InstanceID() + tag; }
)HLSL";

struct RayPipelines : Checks {
    RayPipelines()
        : Checks("ray tracing pipelines", "advanced",
                 "State objects and DispatchRays: hit groups of closest-hit, any-hit and intersection shaders, recursion, callables, local root "
                 "arguments in shader records; ExecuteIndirect of rays; collections, AddToStateObject, and pipelines described in HLSL") {}
    ID3D12Device7 *dev = nullptr;
    World w;
    ID3D12RootSignature *rs = nullptr, *local = nullptr;
    ID3D12Resource *out = nullptr, *words = nullptr;
    View typed;
    static constexpr UINT RECORD = 64;

    /* A shader table: each record an export's identifier, its constant and its root SRV. */
    struct Record { const wchar_t *name; UINT tag; };
    ID3D12Resource *table(ID3D12StateObject *so, const std::vector<Record> &records)
    {
        ID3D12StateObjectProperties *p = nullptr;
        if (FAILED(so->QueryInterface(IID_ID3D12StateObjectProperties, (void **)&p))) return nullptr;
        std::vector<uint8_t> data(RECORD * records.size());
        for (size_t i = 0; i < records.size(); i++) {
            const void *id = p->GetShaderIdentifier(records[i].name);
            if (!id) {
                check(false, "GetShaderIdentifier finds every export");
                continue;
            }
            memcpy(&data[RECORD * i], id, 32);
            memcpy(&data[RECORD * i + 32], &records[i].tag, 4);
            UINT64 va = words->GetGPUVirtualAddress();
            memcpy(&data[RECORD * i + 40], &va, 8);
        }
        p->Release();
        return upload(data.data(), data.size());
    }
    struct Tables {
        ID3D12Resource *gen, *miss, *hit, *call;
        UINT misses, hits, calls;
        D3D12_DISPATCH_RAYS_DESC desc(UINT width, UINT height, UINT which = 0) const
        {
            D3D12_DISPATCH_RAYS_DESC d = {};
            d.RayGenerationShaderRecord = {gen->GetGPUVirtualAddress() + which * RECORD, RECORD};
            d.MissShaderTable = {miss->GetGPUVirtualAddress(), misses * RECORD, RECORD};
            d.HitGroupTable = {hit->GetGPUVirtualAddress(), hits * RECORD, RECORD};
            if (call) d.CallableShaderTable = {call->GetGPUVirtualAddress(), calls * RECORD, RECORD};
            d.Width = width;
            d.Height = height;
            d.Depth = 1;
            return d;
        }
    };
    Tables tables(ID3D12StateObject *so)
    {
        Tables t = {table(so, {{L"RayGen", 0}, {L"Other", 0}}), table(so, {{L"Miss", 0}, {L"Away", 2}}),
                    table(so, {{L"Quads", 1000}, {L"QuadsSome", 2000}, {L"Quads", 3000}, {L"QuadsSome", 4000}, {L"Boxes", 5000}, {L"Boxes", 6000}}),
                    table(so, {{L"Unused", 0}, {L"Triple", 0}}), 2, 6, 2};
        return t;
    }
    /* What the rays of `RayGen` write. */
    static UINT expect(UINT x, UINT y, UINT miss = 1)
    {
        Met m = meets(x, y, 0xfd);
        UINT add = 10 + (x & 1);
        if (!m.id || (m.id == 6 && m.geometry == 1)) return miss + add;
        if (m.id >= 7) return ((m.id == 7 ? 5000 : 6000) + m.primitive) * 3 + m.id * 100 + add;
        UINT tag = m.id == 5 ? 1000 + 1000 * m.geometry : 3000 + 1000 * m.geometry;
        return tag + m.id * 100 + m.geometry * 10 + m.primitive + 7 + (2 + 3) * 100000 + add;
    }
    void compare(const char *what, UINT first = 0, UINT miss = 1)
    {
        auto bytes = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1024);
        const UINT *v = (const UINT *)bytes.data() + first;
        UINT wrong = 0;
        char got[96] = "";
        for (UINT i = 0; i < 32; i++) {
            UINT want = expect(i % 8, i / 8, miss);
            if (v[i] == want) continue;
            if (!wrong++) snprintf(got, sizeof got, "%u at %u,%u, not %u", v[i], i % 8, i / 8, want);
        }
        check(wrong == 0, what, std::string(got) + " (" + std::to_string(wrong) + " wrong)");
    }
    void bind(ID3D12GraphicsCommandList4 *l, ID3D12StateObject *so, UINT base)
    {
        bind_heaps(l);
        l->SetComputeRootSignature(rs);
        l->SetPipelineState1(so);
        l->SetComputeRootShaderResourceView(0, w.top->GetGPUVirtualAddress());
        l->SetComputeRootUnorderedAccessView(1, out->GetGPUVirtualAddress());
        l->SetComputeRootDescriptorTable(2, typed.gpu);
        l->SetComputeRoot32BitConstant(3, base, 0);
    }
    void record(const std::function<void(ID3D12GraphicsCommandList4 *)> &fn)
    {
        immediate([&](ID3D12GraphicsCommandList *l) {
            ID3D12GraphicsCommandList4 *l4 = nullptr;
            if (FAILED(l->QueryInterface(IID_ID3D12GraphicsCommandList4, (void **)&l4))) return;
            fn(l4);
            l4->Release();
        });
    }
    ID3D12StateObject *create(D3D12_STATE_OBJECT_TYPE type, const std::vector<D3D12_STATE_SUBOBJECT> &s, ID3D12StateObject *from = nullptr)
    {
        D3D12_STATE_OBJECT_DESC d = {type, (UINT)s.size(), s.data()};
        ID3D12StateObject *so = nullptr;
        HRESULT hr = from ? dev->AddToStateObject(&d, from, IID_ID3D12StateObject, (void **)&so) : dev->CreateStateObject(&d, IID_ID3D12StateObject, (void **)&so);
        return SUCCEEDED(hr) ? so : nullptr;
    }

    std::string run() override
    {
        if (!has_rays()) return "unsupported: RaytracingTier is below 1.1";
        if (FAILED(g.dev->QueryInterface(IID_ID3D12Device7, (void **)&dev))) return "ID3D12Device7";
        std::string e = make_world(w, dev);
        if (!e.empty()) return e;
        rs = root_signature(RAYS_SRC);
        local = root_signature(RAYS_SRC, "LOCAL");
        Blob lib = compile(RAYS_SRC, "", "lib_6_5"), later = compile(LATER_SRC, "", "lib_6_5");
        if (!rs || !local || !lib.ok() || !later.ok()) return "shaders: " + g.error;
        out = uav_buffer(1024);
        const UINT data[2] = {3, 7}, small[2] = {10, 11};
        words = upload(data, sizeof data);
        ID3D12Resource *elements = upload(small, sizeof small);
        typed = alloc_view();
        D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
        sd.Format = DXGI_FORMAT_R32_UINT;
        sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Buffer.NumElements = 2;
        g.dev->CreateShaderResourceView(elements, &sd, typed.cpu);

        /* 1: everything in one pipeline. */
        D3D12_DXIL_LIBRARY_DESC ld = {lib.code(), 0, nullptr};
        D3D12_HIT_GROUP_DESC quads = {L"Quads", D3D12_HIT_GROUP_TYPE_TRIANGLES, nullptr, L"Quad", nullptr},
                             some = {L"QuadsSome", D3D12_HIT_GROUP_TYPE_TRIANGLES, L"Some", L"Quad", nullptr},
                             boxes = {L"Boxes", D3D12_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE, nullptr, L"Inside", L"Hull"};
        D3D12_RAYTRACING_SHADER_CONFIG sc = {8, 8};
        D3D12_RAYTRACING_PIPELINE_CONFIG pc = {2};
        D3D12_GLOBAL_ROOT_SIGNATURE grs = {rs};
        D3D12_LOCAL_ROOT_SIGNATURE lrs = {local};
        const wchar_t *with_local[] = {L"Quads", L"QuadsSome", L"Boxes", L"Away"};
        D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION assoc = {nullptr, 4, with_local};
        std::vector<D3D12_STATE_SUBOBJECT> s = {{D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE, &lrs},
                                                {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &ld},
                                                {D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &quads},
                                                {D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &some},
                                                {D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &boxes},
                                                {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &sc},
                                                {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pc},
                                                {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &grs},
                                                {D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION, &assoc}};
        assoc.pSubobjectToAssociate = &s[0];
        ID3D12StateObject *so = create(D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, s);
        if (!so) return "CreateStateObject";
        Tables t = tables(so);
        if (!t.gen || !t.miss || !t.hit || !t.call) return "shader tables";
        record([&](ID3D12GraphicsCommandList4 *l) {
            bind(l, so, 0);
            D3D12_DISPATCH_RAYS_DESC d = t.desc(8, 4);
            l->DispatchRays(&d);
            l->SetComputeRoot32BitConstant(3, 64, 0);
            d = t.desc(5, 1, 1);
            l->DispatchRays(&d);
        });
        compare("DispatchRays");
        auto bytes = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1024);
        const UINT *v = (const UINT *)bytes.data();
        for (UINT i = 0; i < 6; i++) equal(v[64 + i], i < 5 ? 82 : 0, "the second ray generation shader, ray " + std::to_string(i));

        /* 2: one ray generation shader alone, which becomes the kernel itself. */
        const char *names[] = {"RayGen", "Miss", "Away", "Quad", "Some", "Hull", "Inside", "Unused", "Triple"};
        std::vector<std::wstring> wide;
        for (auto n : names) wide.emplace_back(n, n + strlen(n));
        std::vector<D3D12_EXPORT_DESC> ex;
        for (auto &n : wide) ex.push_back({n.c_str(), nullptr, D3D12_EXPORT_FLAG_NONE});
        ld.NumExports = (UINT)ex.size();
        ld.pExports = ex.data();
        ID3D12StateObject *single = create(D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, s);
        if (!single) return "CreateStateObject with one ray generation shader";
        Tables t1 = {table(single, {{L"RayGen", 0}}), table(single, {{L"Miss", 0}, {L"Away", 2}}),
                     table(single, {{L"Quads", 1000}, {L"QuadsSome", 2000}, {L"Quads", 3000}, {L"QuadsSome", 4000}, {L"Boxes", 5000}, {L"Boxes", 6000}}),
                     table(single, {{L"Unused", 0}, {L"Triple", 0}}), 2, 6, 2};
        record([&](ID3D12GraphicsCommandList4 *l) {
            bind(l, single, 32);
            D3D12_DISPATCH_RAYS_DESC d = t1.desc(8, 4);
            l->DispatchRays(&d);
        });
        compare("a pipeline with one ray generation shader", 32);

        /* 3: ExecuteIndirect, a root constant per command and a GPU count of 2 of 3. */
        struct Cmd { UINT base, pad; D3D12_DISPATCH_RAYS_DESC d; };
        D3D12_INDIRECT_ARGUMENT_DESC a[3] = {};
        a[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        a[0].Constant = {3, 0, 1};
        a[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS;
        D3D12_COMMAND_SIGNATURE_DESC csd = {4 + sizeof(D3D12_DISPATCH_RAYS_DESC), 2, a, 0};
        ID3D12CommandSignature *sig = nullptr;
        check(SUCCEEDED(g.dev->CreateCommandSignature(&csd, rs, IID_ID3D12CommandSignature, (void **)&sig)), "a command signature of rays");
        if (sig) {
            std::vector<uint8_t> cmds(3 * csd.ByteStride);
            const UINT bases[3] = {96, 160, 200};
            for (UINT i = 0; i < 3; i++) {
                D3D12_DISPATCH_RAYS_DESC d = i == 0 ? t.desc(8, 4) : t.desc(3, 1, 1);
                memcpy(&cmds[i * csd.ByteStride], &bases[i], 4);
                memcpy(&cmds[i * csd.ByteStride + 4], &d, sizeof d);
            }
            UINT two = 2;
            ID3D12Resource *args = upload(cmds.data(), cmds.size()), *count = upload(&two, 4);
            record([&](ID3D12GraphicsCommandList4 *l) {
                bind(l, so, 0);
                l->ExecuteIndirect(sig, 3, args, 0, count, 0);
            });
            compare("ExecuteIndirect of rays", 96);
            bytes = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1024);
            v = (const UINT *)bytes.data();
            equal(v[162], 80, "the second indirect command");
            equal(v[163], 0, "the second indirect command's width");
            equal(v[200], 0, "a command past the count");
        }

        /* 4: collections joined into a pipeline that allows additions, then a miss shader added. */
        D3D12_STATE_OBJECT_CONFIG open = {D3D12_STATE_OBJECT_FLAG_ALLOW_STATE_OBJECT_ADDITIONS};
        ld.NumExports = 0;
        s.push_back({D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &open});
        assoc.pSubobjectToAssociate = &s[0];
        ID3D12StateObject *part = create(D3D12_STATE_OBJECT_TYPE_COLLECTION, s);
        if (!part) return "CreateStateObject of a collection";
        D3D12_EXISTING_COLLECTION_DESC cd = {part, 0, nullptr};
        ID3D12StateObject *joined = create(D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
                                           {{D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION, &cd},
                                            {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &sc},
                                            {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pc},
                                            {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &grs},
                                            {D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &open}});
        if (!joined) return "CreateStateObject from a collection";
        part->Release();
        Tables t2 = tables(joined);
        auto trace = [&](ID3D12StateObject *with, const Tables &tb) {
            record([&](ID3D12GraphicsCommandList4 *l) {
                bind(l, with, 0);
                D3D12_DISPATCH_RAYS_DESC d = tb.desc(8, 4);
                l->DispatchRays(&d);
            });
        };
        trace(joined, t2);
        compare("a pipeline from a collection");
        D3D12_DXIL_LIBRARY_DESC ld2 = {later.code(), 0, nullptr};
        ID3D12StateObject *grown = create(D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
                                          {{D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &ld2},
                                           {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &sc},
                                           {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pc},
                                           {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &grs},
                                           {D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &open}},
                                          joined);
        check(grown != nullptr, "AddToStateObject");
        if (grown) {
            ID3D12StateObjectProperties *before = nullptr, *after = nullptr;
            joined->QueryInterface(IID_ID3D12StateObjectProperties, (void **)&before);
            grown->QueryInterface(IID_ID3D12StateObjectProperties, (void **)&after);
            for (auto n : {L"RayGen", L"Miss", L"Triple", L"Quads", L"QuadsSome", L"Boxes"}) {
                const void *x = before->GetShaderIdentifier(n), *y = after->GetShaderIdentifier(n);
                std::wstring wn(n);
                check(x && y && !memcmp(x, y, 32), "after AddToStateObject, the same identifier for " + std::string(wn.begin(), wn.end()));
            }
            check(!before->GetShaderIdentifier(L"Late") && after->GetShaderIdentifier(L"Late"), "the added export");
            /* What it grew from may go first. */
            before->Release();
            after->Release();
            joined->Release();
            joined = nullptr;
            trace(grown, t2);
            compare("the grown pipeline with the old shader tables");
            t2.miss = table(grown, {{L"Late", 0}, {L"Away", 2}});
            trace(grown, t2);
            compare("the grown pipeline with the added miss shader", 0, 9);
        }

        /* 5: a pipeline described in HLSL. */
        Blob sub = compile(SUBOBJECT_SRC, "", "lib_6_5");
        if (!sub.ok()) return "subobject library: " + g.error;
        D3D12_DXIL_LIBRARY_DESC ld3 = {sub.code(), 0, nullptr};
        ID3D12StateObject *described = create(D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, {{D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &ld3}});
        check(described != nullptr, "a pipeline described in HLSL");
        ID3D12RootSignature *from_library = nullptr;
        /* ID3D12Device14 is newer than the headers: its method, by its place in the vtable. */
        const GUID IID_Device14 = {0x5f6e592d, 0xd895, 0x44c2, {0x8e, 0x4a, 0x88, 0xad, 0x49, 0x26, 0xd3, 0x23}};
        IUnknown *dev14 = nullptr;
        if (SUCCEEDED(g.dev->QueryInterface(IID_Device14, (void **)&dev14))) {
            typedef HRESULT(STDMETHODCALLTYPE * Create)(IUnknown *, UINT, const void *, SIZE_T, LPCWSTR, REFIID, void **);
            Create fn = (Create)(*(void ***)dev14)[82];
            check(SUCCEEDED(fn(dev14, 0, sub.data, sub.size, L"Global", IID_ID3D12RootSignature, (void **)&from_library)),
                  "CreateRootSignatureFromSubobjectInLibrary");
            dev14->Release();
        }
        if (described && from_library) {
            Tables t3 = {table(described, {{L"Gen", 0}}), table(described, {{L"None", 0}}),
                         table(described, {{L"Group", 10}, {L"Group", 20}, {L"Group", 30}, {L"Group", 40}, {L"Group", 50}, {L"Group", 60}}), nullptr, 1, 6, 0};
            record([&](ID3D12GraphicsCommandList4 *l) {
                l->SetComputeRootSignature(from_library);
                l->SetPipelineState1(described);
                l->SetComputeRootShaderResourceView(0, w.top->GetGPUVirtualAddress());
                l->SetComputeRootUnorderedAccessView(1, out->GetGPUVirtualAddress());
                D3D12_DISPATCH_RAYS_DESC d = t3.desc(8, 4);
                l->DispatchRays(&d);
            });
            bytes = read_buffer(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1024);
            v = (const UINT *)bytes.data();
            for (UINT i = 0; i < 32; i++) {
                Met m = meets(i % 8, i / 8, 0xfd);
                /* A multiplier of 0: every geometry of an instance uses its first record. */
                equal(v[i], m.id == 5 ? 15 : m.id == 6 ? 36 : 3, "described in HLSL, ray " + std::to_string(i));
            }
        }
        return "";
    }
};
SCENE(RayPipelines);
