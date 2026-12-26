/* Features checked by what they compute or copy: one Checks scene each (see gallery.h). */
#include "gallery.h"

static uint32_t word(const std::vector<uint8_t> &b, size_t i)
{
    uint32_t v = 0;
    if (i * 4 + 4 <= b.size()) memcpy(&v, &b[i * 4], 4);
    return v;
}

static const auto UAV = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
static const auto IN_UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

/* A structured buffer UAV of `count` elements, with an optional counter. */
static void structured_uav(ID3D12Resource *r, View v, UINT count, UINT stride, ID3D12Resource *counter = nullptr, UINT64 counter_offset = 0)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d.Buffer.NumElements = count;
    d.Buffer.StructureByteStride = stride;
    d.Buffer.CounterOffsetInBytes = counter_offset;
    g.dev->CreateUnorderedAccessView(r, counter, &d, v.cpu);
}

static const char *COUNTERS_SRC = R"HLSL(
#define RS "DescriptorTable(UAV(u0, numDescriptors=5))"
AppendStructuredBuffer<uint> appended : register(u0);
ConsumeStructuredBuffer<uint> consumed : register(u1);
RWStructuredBuffer<uint2> up : register(u2);
RWStructuredBuffer<uint> down : register(u3);
RWStructuredBuffer<uint> out_ : register(u4);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x % 4 == 0) appended.Append(id.x);
    uint v = consumed.Consume();
    uint i = up.IncrementCounter();
    up[i] = uint2(v, 1);
    uint j = down.DecrementCounter();
    down[j] = 7;
    InterlockedAdd(out_[0], v);
}
)HLSL";

struct UavCounters : Checks {
    UavCounters()
        : Checks("UAV counters", "resources",
                 "Append, Consume, IncrementCounter and DecrementCounter from 64 threads, their counters in one other buffer at four "
                 "offsets (4096 apart); the values stored, the final counts, and a clear that must leave a counter alone") {}
    std::string run() override
    {
        ID3D12RootSignature *rs = root_signature(COUNTERS_SRC);
        ID3D12PipelineState *pso = compute_pso(rs, compile(COUNTERS_SRC, "main", "cs_6_0"));
        if (!pso) return "pipeline";
        ID3D12Resource *data[5], *counters = buffer(4 * 4096 + 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, UAV);
        for (auto &d : data) d = buffer(1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, UAV);
        std::vector<uint32_t> start(4 * 1024 + 1, 0), values(256, 0);
        start[0] = 3;          /* three appended already */
        start[1024] = 64;      /* 64 to consume */
        start[2 * 1024] = 10;  /* counting up from 10 */
        start[3 * 1024] = 100; /* counting down from 100 */
        for (uint32_t i = 0; i < 64; i++) values[i] = i + 1;
        ID3D12Resource *start_up = upload(start.data(), start.size() * 4), *values_up = upload(values.data(), 1024);
        View v = alloc_view(5);
        UINT strides[4] = {4, 4, 8, 4};
        for (UINT i = 0; i < 4; i++) structured_uav(data[i], view_at(v, i), 1024 / strides[i], strides[i], counters, i * 4096ull);
        structured_uav(data[4], view_at(v, 4), 256, 4);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->CopyBufferRegion(counters, 0, start_up, 0, start.size() * 4);
            l->CopyBufferRegion(data[1], 0, values_up, 0, 1024);
            barrier(l, counters, D3D12_RESOURCE_STATE_COPY_DEST, IN_UAV);
            for (auto &d : data) barrier(l, d, D3D12_RESOURCE_STATE_COPY_DEST, IN_UAV);
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootDescriptorTable(0, v.gpu);
            l->Dispatch(1, 1, 1);
        });
        auto counts = read_buffer(counters, IN_UAV, 4 * 4096 + 4);
        equal(word(counts, 0), 3 + 16, "the append counter");
        equal(word(counts, 1024), 0, "the consume counter");
        equal(word(counts, 2 * 1024), 10 + 64, "the increment counter");
        equal(word(counts, 3 * 1024), 100 - 64, "the decrement counter");
        auto a = read_buffer(data[0], IN_UAV, 1024), u = read_buffer(data[2], IN_UAV, 1024), d = read_buffer(data[3], IN_UAV, 1024);
        uint32_t sum = 0, ones = 0, sevens = 0;
        for (int i = 0; i < 16; i++) sum += word(a, 3 + i);
        for (int i = 0; i < 64; i++) ones += word(u, (10 + i) * 2 + 1), sevens += word(d, 36 + i);
        equal(sum, 4 * (15 * 16 / 2), "the sum of the 16 values appended after the first three");
        equal(word(a, 2) + word(a, 19), 0, "nothing appended outside them");
        equal(ones, 64, "elements written where the counter counted up");
        equal(sevens, 64 * 7, "elements written where it counted down");
        equal(word(read_buffer(data[4], IN_UAV, 16), 0), 64 * 65 / 2, "the sum of the values consumed");
        /* Clearing the append buffer's view clears its elements, not its counter. */
        View cpu = alloc_cpu_view();
        structured_uav(data[0], cpu, 256, 4, counters, 0);
        immediate([&](ID3D12GraphicsCommandList *l) {
            bind_heaps(l);
            const UINT value[4] = {5, 5, 5, 5};
            l->ClearUnorderedAccessViewUint(v.gpu, cpu.cpu, data[0], value, 0, nullptr);
        });
        equal(word(read_buffer(data[0], IN_UAV, 1024), 255), 5, "the last element cleared");
        equal(word(read_buffer(counters, IN_UAV, 4), 0), 19, "the counter after the clear");
        return "";
    }
};
SCENE(UavCounters);

static bool ok(HRESULT hr) { return SUCCEEDED(hr); }

static D3D12_CPU_DESCRIPTOR_HANDLE rtv_of(ID3D12Resource *r)
{
    auto h = alloc_rtv();
    g.dev->CreateRenderTargetView(r, nullptr, h);
    return h;
}

struct DeviceMethods : Checks {
    DeviceMethods()
        : Checks("device methods", "resources",
                 "The newer device methods: custom heap properties, committed resources over existing memory, CPU writes and reads of a "
                 "texture, allocation infos, shared handles, waits on several fences, GetDesc1") {}
    std::string run() override
    {
        auto *d3 = as<ID3D12Device3>(g.dev);
        auto *d8 = as<ID3D12Device8>(g.dev);
        auto *d10 = as<ID3D12Device10>(g.dev);
        if (!d3 || !d8 || !d10) return "no ID3D12Device10";
        /* A CPU-visible texture in a custom heap. */
        D3D12_HEAP_PROPERTIES hp = g.dev->GetCustomHeapProperties(0, D3D12_HEAP_TYPE_READBACK);
        equal(hp.Type, D3D12_HEAP_TYPE_CUSTOM, "GetCustomHeapProperties: the heap type");
        equal(hp.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, "READBACK's CPU page property");
        auto td = tex_desc(COLOR_FORMAT, 32, 16, 2);
        ID3D12Resource *tex = nullptr;
        if (!ok(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&tex)))) return "a texture in a custom heap";
        check(ok(tex->Map(1, nullptr, nullptr)), "Map of a texture with no pointer");
        uint32_t in[8 * 16], out[4 * 4] = {};
        for (uint32_t i = 0; i < 128; i++) in[i] = i + 1;
        check(ok(tex->WriteToSubresource(1, nullptr, in, 64, 0)), "WriteToSubresource");
        D3D12_BOX box = {4, 2, 0, 8, 6, 1};
        check(ok(tex->ReadFromSubresource(out, 16, 0, 1, &box)), "ReadFromSubresource");
        equal(out[0], 2 * 16 + 4 + 1, "the first texel of the box read");
        equal(out[15], 5 * 16 + 7 + 1, "its last");
        equal(word(std::vector<uint8_t>((uint8_t *)&read_texture(tex, D3D12_RESOURCE_STATE_COMMON, 1)[0], (uint8_t *)&read_texture(tex, D3D12_RESOURCE_STATE_COMMON, 1)[0] + 4), 0), 1, "what the GPU sees of it");
        /* Memory the process has already. */
        auto *memory = (uint32_t *)VirtualAlloc(nullptr, 1 << 17, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        for (uint32_t i = 0; i < (1 << 15); i++) memory[i] = i * 3;
        ID3D12Heap *heap = nullptr;
        check(ok(d3->OpenExistingHeapFromAddress(memory, IID_PPV_ARGS(&heap))), "OpenExistingHeapFromAddress");
        if (heap) {
            equal(heap->GetDesc().SizeInBytes, 1 << 17, "the size of the heap");
            auto bd = buffer(1 << 16)->GetDesc();
            bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
            ID3D12Resource *b = nullptr;
            check(ok(g.dev->CreatePlacedResource(heap, 1 << 16, &bd, D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr, IID_PPV_ARGS(&b))), "a buffer placed in it");
            if (b) equal(word(read_buffer(b, D3D12_RESOURCE_STATE_COPY_SOURCE, 1 << 16), 5), ((1 << 14) + 5) * 3, "the memory, read by the GPU");
        }
        /* Two resources' places. */
        D3D12_RESOURCE_DESC1 descs[2] = {};
        for (auto &d : descs) d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER, d.Width = 100000, d.Height = d.DepthOrArraySize = d.MipLevels = 1, d.SampleDesc.Count = 1, d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12_RESOURCE_ALLOCATION_INFO1 infos[2] = {};
        auto all = d8->GetResourceAllocationInfo2(0, 2, descs, infos);
        equal(infos[1].Offset, 131072, "GetResourceAllocationInfo2: where the second goes");
        check(all.SizeInBytes >= 131072 + 100000 && all.SizeInBytes < 1 << 20, "the two together", std::to_string(all.SizeInBytes));
        /* Desc1, with castable formats. */
        D3D12_RESOURCE_DESC1 d1 = {};
        memcpy(&d1, &td, offsetof(D3D12_RESOURCE_DESC, Flags));
        d1.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        DXGI_FORMAT cast[] = {DXGI_FORMAT_R32_UINT};
        D3D12_HEAP_PROPERTIES def = {D3D12_HEAP_TYPE_DEFAULT};
        ID3D12Resource2 *castable = nullptr;
        check(ok(d10->CreateCommittedResource3(&def, D3D12_HEAP_FLAG_NONE, &d1, D3D12_BARRIER_LAYOUT_COMMON, nullptr, nullptr, 1, cast, IID_PPV_ARGS(&castable))), "CreateCommittedResource3");
        if (castable) {
            auto got = castable->GetDesc1();
            check(got.Width == 32 && got.MipLevels == 2 && got.SamplerFeedbackMipRegion.Width == 0, "GetDesc1");
            auto h = alloc_rtv();
            D3D12_RENDER_TARGET_VIEW_DESC rv = {DXGI_FORMAT_R32_UINT, D3D12_RTV_DIMENSION_TEXTURE2D};
            g.dev->CreateRenderTargetView(castable, &rv, h);
            immediate([&](ID3D12GraphicsCommandList *l) {
                barrier(l, castable, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
                float bits[4] = {66051, 0, 0, 0}; /* 0x00010203 */
                l->ClearRenderTargetView(h, bits, 0, nullptr);
            });
            equal(read_texture(castable, D3D12_RESOURCE_STATE_RENDER_TARGET)[0], 0x00010203, "RGBA8 texels cleared through an R32_UINT view");
        }
        /* Handles. */
        HANDLE shared = nullptr, named = nullptr;
        check(ok(g.dev->CreateSharedHandle(g.fence, nullptr, GENERIC_ALL, L"doors-gallery-fence", &shared)), "CreateSharedHandle");
        check(ok(g.dev->OpenSharedHandleByName(L"doors-gallery-fence", GENERIC_ALL, &named)), "OpenSharedHandleByName");
        ID3D12Fence *again = nullptr;
        check(ok(g.dev->OpenSharedHandle(named, IID_PPV_ARGS(&again))) && again == g.fence, "OpenSharedHandle gives the fence back");
        /* Waits on several fences. */
        ID3D12Fence *f[2];
        for (auto &x : f) g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&x));
        UINT64 one[2] = {1, 1};
        HANDLE any = CreateEventW(nullptr, FALSE, FALSE, nullptr), every = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        d3->SetEventOnMultipleFenceCompletion(f, one, 2, D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY, any);
        d3->SetEventOnMultipleFenceCompletion(f, one, 2, D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL, every);
        check(WaitForSingleObject(any, 50) == WAIT_TIMEOUT, "neither fence signalled yet");
        f[1]->Signal(1);
        check(WaitForSingleObject(any, 2000) == WAIT_OBJECT_0, "ANY, after the second");
        check(WaitForSingleObject(every, 50) == WAIT_TIMEOUT, "ALL, still waiting");
        f[0]->Signal(1);
        check(WaitForSingleObject(every, 2000) == WAIT_OBJECT_0, "ALL, after both");
        return "";
    }
};
SCENE(DeviceMethods);

struct PipelineLibraries : Checks {
    PipelineLibraries()
        : Checks("pipeline libraries", "shaders",
                 "ID3D12PipelineLibrary stored, serialized and loaded again; ID3D12ShaderCacheSession; root signatures embedded in "
                 "shaders and read back by the deserializer; GetCachedBlob") {}
    std::string run() override
    {
        static const char *SRC = R"HLSL(
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), StaticSampler(s3, filter=FILTER_ANISOTROPIC, maxAnisotropy=7)"
cbuffer C : register(b0) { uint value; };
RWByteAddressBuffer o : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { o.Store(0, value * 2); }
)HLSL";
        Blob cs = compile(SRC, "main", "cs_6_0");
        ID3D12RootSignature *rs = nullptr;
        if (!ok(g.dev->CreateRootSignature(0, cs.data, cs.size, IID_PPV_ARGS(&rs)))) return "the shader's root signature";
        /* No root signature in the desc: the shader's own. */
        D3D12_COMPUTE_PIPELINE_STATE_DESC cd = {};
        cd.CS = cs.code();
        ID3D12PipelineState *pso = nullptr;
        g.dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&pso));
        check(pso != nullptr, "a pipeline using its shader's root signature");
        if (!pso) return "";
        ID3D12Resource *out = buffer(256, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRoot32BitConstant(0, 21, 0);
            l->SetComputeRootUnorderedAccessView(1, out->GetGPUVirtualAddress());
            l->Dispatch(1, 1, 1);
        });
        equal(word(read_buffer(out, IN_UAV, 4), 0), 42, "what it computes");
        auto make = (HRESULT(WINAPI *)(const void *, SIZE_T, REFIID, void **))GetProcAddress(g.d3d12, "D3D12CreateVersionedRootSignatureDeserializer");
        ID3D12VersionedRootSignatureDeserializer *des = nullptr;
        check(make && ok(make(cs.data, cs.size, IID_PPV_ARGS(&des))), "D3D12CreateVersionedRootSignatureDeserializer");
        if (des) {
            const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *d = nullptr;
            des->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_0, &d);
            check(d && d->Version == D3D_ROOT_SIGNATURE_VERSION_1_0 && d->Desc_1_0.NumParameters == 2, "its desc as version 1.0");
            check(d && d->Desc_1_0.pParameters[0].Constants.Num32BitValues == 1 && d->Desc_1_0.pParameters[1].ParameterType == D3D12_ROOT_PARAMETER_TYPE_UAV, "its parameters");
            check(d && d->Desc_1_0.NumStaticSamplers == 1 && d->Desc_1_0.pStaticSamplers[0].MaxAnisotropy == 7 && d->Desc_1_0.pStaticSamplers[0].ShaderRegister == 3, "its sampler");
        }
        ID3DBlob *cached = nullptr;
        check(ok(pso->GetCachedBlob(&cached)) && cached && cached->GetBufferSize() > 0, "GetCachedBlob");
        /* The library. */
        auto *d1 = as<ID3D12Device1>(g.dev);
        ID3D12PipelineLibrary *lib = nullptr, *second = nullptr;
        if (!ok(d1->CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&lib)))) return "CreatePipelineLibrary";
        ID3D12PipelineState *p = nullptr;
        equal((UINT)lib->LoadComputePipeline(L"double", &cd, IID_PPV_ARGS(&p)), (UINT)E_INVALIDARG, "loading a name that isn't there");
        check(ok(lib->StorePipeline(L"double", pso)), "StorePipeline");
        equal((UINT)lib->StorePipeline(L"double", pso), (UINT)E_INVALIDARG, "storing the name again");
        check(ok(lib->LoadComputePipeline(L"double", &cd, IID_PPV_ARGS(&p))) && p == pso, "loading it gives the same pipeline");
        std::vector<uint8_t> bytes(lib->GetSerializedSize());
        check(ok(lib->Serialize(bytes.data(), bytes.size())), "Serialize");
        check(ok(d1->CreatePipelineLibrary(bytes.data(), bytes.size(), IID_PPV_ARGS(&second))), "a library from those bytes");
        p = nullptr;
        check(second && ok(second->LoadComputePipeline(L"double", &cd, IID_PPV_ARGS(&p))) && p && p != pso, "its pipeline, made anew");
        ID3D12PipelineLibrary *bad = nullptr;
        equal((UINT)d1->CreatePipelineLibrary("another driver's", 16, IID_PPV_ARGS(&bad)), (UINT)D3D12_ERROR_DRIVER_VERSION_MISMATCH, "another driver's library");
        /* The shader cache. */
        auto *d9 = as<ID3D12Device9>(g.dev);
        D3D12_SHADER_CACHE_SESSION_DESC sd = {};
        sd.Identifier = {0x9a5b7c11, 0x1234, 0x4321, {1, 2, 3, 4, 5, 6, 7, 8}};
        sd.Mode = D3D12_SHADER_CACHE_MODE_DISK;
        sd.Version = 3;
        ID3D12ShaderCacheSession *session = nullptr;
        for (int round = 0; round < 2; round++) { /* the second finds what the first left on disk */
            if (!ok(d9->CreateShaderCacheSession(&sd, IID_PPV_ARGS(&session)))) return "CreateShaderCacheSession";
            UINT size = 0;
            char value[8] = {};
            if (round == 0) {
                equal((UINT)session->FindValue("key", 3, nullptr, &size), (UINT)DXGI_ERROR_NOT_FOUND, "a value that isn't there");
                check(ok(session->StoreValue("key", 3, "value", 5)), "StoreValue");
                equal((UINT)session->StoreValue("key", 3, "other", 5), 0x887a0036u, "storing it again");
            }
            check(ok(session->FindValue("key", 3, nullptr, &size)) && size == 5, round ? "its size, from disk" : "its size");
            check(ok(session->FindValue("key", 3, value, &size)) && !memcmp(value, "value", 5), round ? "its bytes, from disk" : "its bytes");
            if (round == 1) session->SetDeleteOnDestroy();
            session->Release();
        }
        return "";
    }
};
SCENE(PipelineLibraries);

struct RenderPasses : Checks {
    RenderPasses()
        : Checks("render passes", "output merger",
                 "BeginRenderPass and EndRenderPass: clears, a multisample resolve of the whole target and of a rectangle, a suspended "
                 "and resumed pass, depth cleared and dropped; ResolveSubresourceRegion with MIN and MAX; WriteBufferImmediate; ClearState") {}
    std::string run() override
    {
        std::string src = std::string(PRELUDE) + R"HLSL(
float4 ps() : SV_Target { return float4(0, 1, 0, 1); }
float4 ps_samples(uint s : SV_SampleIndex) : SV_Target { return s == 2 ? float4(1, 0, 0, 1) : float4(0.2, 0.4, 0, 1); }
)HLSL";
        ID3D12RootSignature *rs = root_signature("#define RS \"\"\n");
        auto pd = pso_desc(rs, compile("", "fullscreen", "vs_6_0"), compile(src.c_str() + strlen(PRELUDE), "ps", "ps_6_0"));
        pd.SampleDesc.Count = 4;
        pd.DepthStencilState.DepthEnable = FALSE;
        ID3D12PipelineState *green = graphics_pso(pd);
        pd.PS = compile(src.c_str() + strlen(PRELUDE), "ps_samples", "ps_6_0").code();
        ID3D12PipelineState *varied = graphics_pso(pd);
        if (!green || !varied) return "pipelines: " + g.error;
        const auto RT = D3D12_RESOURCE_STATE_RENDER_TARGET, DST = D3D12_RESOURCE_STATE_RESOLVE_DEST;
        ID3D12Resource *ms = texture(tex_desc(COLOR_FORMAT, 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 4), RT);
        ID3D12Resource *flat[4];
        for (auto &f : flat) f = texture(tex_desc(COLOR_FORMAT, 64, 64, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), DST);
        ID3D12Resource *words = buffer(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        auto rtv = rtv_of(ms);
        D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_SUBRESOURCE_PARAMETERS whole = {0, 0, 0, 0, {0, 0, 64, 64}}, part = {0, 0, 32, 16, {0, 0, 16, 16}};
        auto target = [&](D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE begin, ID3D12Resource *into, const D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_SUBRESOURCE_PARAMETERS *how) {
            D3D12_RENDER_PASS_RENDER_TARGET_DESC t = {};
            t.cpuDescriptor = rtv;
            t.BeginningAccess.Type = begin;
            t.BeginningAccess.Clear.ClearValue.Format = COLOR_FORMAT;
            t.BeginningAccess.Clear.ClearValue.Color[2] = t.BeginningAccess.Clear.ClearValue.Color[3] = 1; /* blue */
            t.EndingAccess.Type = into ? D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE : D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_PRESERVE;
            if (into) {
                auto &r = t.EndingAccess.Resolve;
                r.pSrcResource = ms, r.pDstResource = into, r.SubresourceCount = 1, r.pSubresourceParameters = how;
                r.Format = COLOR_FORMAT, r.ResolveMode = D3D12_RESOLVE_MODE_AVERAGE, r.PreserveResolveSource = TRUE;
            }
            return t;
        };
        immediate([&](ID3D12GraphicsCommandList *l) {
            auto *l4 = as<ID3D12GraphicsCommandList4>(l);
            auto draw = [&](ID3D12PipelineState *p, LONG x0, LONG y0, LONG x1, LONG y1) {
                viewport(l, 0, 0, 64, 64);
                D3D12_RECT r = {x0, y0, x1, y1};
                l->RSSetScissorRects(1, &r);
                l->SetGraphicsRootSignature(rs);
                l->SetPipelineState(p);
                l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l->DrawInstanced(3, 1, 0, 0);
            };
            const auto CLEAR = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR, KEEP = D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_PRESERVE;
            /* Suspended, resumed, then resolved whole. */
            auto t = target(CLEAR, nullptr, nullptr);
            l4->BeginRenderPass(1, &t, nullptr, D3D12_RENDER_PASS_FLAG_SUSPENDING_PASS);
            draw(green, 0, 0, 32, 32);
            l4->EndRenderPass();
            t = target(CLEAR, flat[0], &whole); /* resuming, so not cleared again */
            l4->BeginRenderPass(1, &t, nullptr, D3D12_RENDER_PASS_FLAG_RESUMING_PASS);
            draw(green, 32, 32, 64, 64);
            l4->EndRenderPass();
            /* A rectangle of it. */
            const float white[4] = {1, 1, 1, 1};
            barrier(l, flat[1], DST, RT);
            l->ClearRenderTargetView(rtv_of(flat[1]), white, 0, nullptr);
            barrier(l, flat[1], RT, DST);
            t = target(KEEP, flat[1], &part);
            l4->BeginRenderPass(1, &t, nullptr, D3D12_RENDER_PASS_FLAG_NONE);
            l4->EndRenderPass();
            /* A sample unlike the others. */
            t = target(CLEAR, nullptr, nullptr);
            l4->BeginRenderPass(1, &t, nullptr, D3D12_RENDER_PASS_FLAG_NONE);
            draw(varied, 0, 0, 64, 64);
            l4->EndRenderPass();
            barrier(l, ms, RT, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
            l4->ResolveSubresourceRegion(flat[2], 0, 0, 0, ms, 0, nullptr, COLOR_FORMAT, D3D12_RESOLVE_MODE_MAX);
            l4->ResolveSubresourceRegion(flat[3], 0, 0, 0, ms, 0, nullptr, COLOR_FORMAT, D3D12_RESOLVE_MODE_MIN);
            barrier(l, ms, D3D12_RESOURCE_STATE_RESOLVE_SOURCE, RT);
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER w[2] = {{words->GetGPUVirtualAddress() + 4, 77}, {words->GetGPUVirtualAddress() + 12, 99}};
            l4->WriteBufferImmediate(2, w, nullptr);
            l->ClearState(green);
            l4->Release();
        });
        auto at = [](const std::vector<uint32_t> &px, int x, int y) { return px[y * 64 + x]; };
        auto a = read_texture(flat[0], DST), b = read_texture(flat[1], DST), c = read_texture(flat[2], DST), d = read_texture(flat[3], DST);
        equal(at(a, 10, 10), COL(0, 255, 0), "drawn before the pass was suspended");
        equal(at(a, 40, 40), COL(0, 255, 0), "drawn after it resumed");
        equal(at(a, 40, 10), COL(0, 0, 255), "its clear, once");
        equal(at(b, 40, 20), COL(0, 255, 0), "the rectangle resolved, moved to (32, 16)");
        equal(at(b, 31, 20), COL(255, 255, 255), "outside it");
        equal(at(b, 48, 20), COL(255, 255, 255), "past its end");
        equal(at(c, 5, 5), COL(255, 102, 0), "MAX of the samples");
        equal(at(d, 5, 5), COL(51, 0, 0), "MIN of the samples");
        auto w = read_buffer(words, D3D12_RESOURCE_STATE_COPY_DEST, 16);
        equal(word(w, 1) * 1000 + word(w, 3), 77099, "WriteBufferImmediate's two words");
        return "";
    }
};
SCENE(RenderPasses);

struct EnhancedBarriers : Checks {
    EnhancedBarriers()
        : Checks("enhanced barriers", "resources",
                 "ID3D12GraphicsCommandList7::Barrier: a compute shader's writes seen by the next, a render target sampled by compute, a "
                 "buffer copied, each ordered only by global, texture and buffer barriers with layouts") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS12 o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS12, o) || !o.EnhancedBarriersSupported) return "unsupported: EnhancedBarriersSupported is false";
        static const char *SRC = R"HLSL(
#define RS "UAV(u0), DescriptorTable(SRV(t0)), RootConstants(num32BitConstants=1, b0)"
RWByteAddressBuffer b : register(u0);
Texture2D<float4> t : register(t0);
cbuffer C : register(b0) { uint mode; };
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    if (mode == 0) { uint v = b.Load(4 * i); for (uint n = 0; n < 200; n++) v = v * 5 + 1; b.Store(4 * i, v); }
    else b.Store(4 * i, uint(t.Load(int3(i % 256, i / 256, 0)).y * 255 + 0.5));
}
)HLSL";
        ID3D12RootSignature *rs = root_signature(SRC);
        ID3D12PipelineState *pso = compute_pso(rs, compile(SRC, "main", "cs_6_0"));
        if (!pso) return "pipeline";
        const UINT N = 1 << 16;
        ID3D12Resource *b = buffer(4 * N, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV), *copy = buffer(4 * N, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        ID3D12Resource *seen = buffer(4 * N, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
        ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 256, 256, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        View v = alloc_view();
        srv_2d(rt, v);
        auto h = rtv_of(rt);
        immediate([&](ID3D12GraphicsCommandList *l) {
            auto *l7 = as<ID3D12GraphicsCommandList7>(l);
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootUnorderedAccessView(0, b->GetGPUVirtualAddress());
            l->SetComputeRootDescriptorTable(1, v.gpu);
            for (int pass = 0; pass < 8; pass++) {
                l->SetComputeRoot32BitConstant(2, 0, 0);
                l->Dispatch(N / 64, 1, 1);
                D3D12_GLOBAL_BARRIER gb = {D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS};
                D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
                group.pGlobalBarriers = &gb;
                l7->Barrier(1, &group);
            }
            const float green[4] = {0, 1, 0, 1};
            l->ClearRenderTargetView(h, green, 0, nullptr);
            D3D12_BUFFER_BARRIER bb = {D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE, b, 0, UINT64_MAX};
            D3D12_TEXTURE_BARRIER tb = {D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                        D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, rt, {0xffffffff, 0, 0, 0, 0, 0}, D3D12_TEXTURE_BARRIER_FLAG_NONE};
            D3D12_BARRIER_GROUP groups[2] = {{D3D12_BARRIER_TYPE_BUFFER, 1}, {D3D12_BARRIER_TYPE_TEXTURE, 1}};
            groups[0].pBufferBarriers = &bb;
            groups[1].pTextureBarriers = &tb;
            l7->Barrier(2, groups);
            l->CopyBufferRegion(copy, 0, b, 0, 4 * N);
            l->SetComputeRootUnorderedAccessView(0, seen->GetGPUVirtualAddress());
            l->SetComputeRoot32BitConstant(2, 1, 0);
            l->Dispatch(N / 64, 1, 1);
            l7->Release();
        });
        uint32_t want = 0;
        for (int i = 0; i < 1600; i++) want = want * 5 + 1;
        auto c = read_buffer(copy, D3D12_RESOURCE_STATE_COPY_DEST, 4 * N), s = read_buffer(seen, IN_UAV, 4 * N);
        uint32_t wrong = 0, dark = 0;
        for (UINT i = 0; i < N; i++) wrong += word(c, i) != want, dark += word(s, i) != 255;
        equal(wrong, 0, "values not from eight dispatches in order, then a copy");
        equal(dark, 0, "texels read before the clear");
        return "";
    }
};
SCENE(EnhancedBarriers);

struct TiledResources : Checks {
    TiledResources()
        : Checks("tiled resources", "resources",
                 "CreateReservedResource, GetResourceTiling, UpdateTileMappings (a box, reused, null and skipped tiles), CopyTileMappings, "
                 "CopyTiles; unmapped tiles read zero; a mip chain sampled through its packed mips") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        if (!feature(D3D12_FEATURE_D3D12_OPTIONS, o) || o.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2) return "unsupported: TiledResourcesTier below 2";
        auto td = tex_desc(COLOR_FORMAT, 512, 512, 0, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        td.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        ID3D12Resource *t[2] = {};
        for (auto &x : t)
            if (!ok(g.dev->CreateReservedResource(&td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&x)))) return "CreateReservedResource";
        UINT total = 0, count = 10;
        D3D12_PACKED_MIP_INFO packed = {};
        D3D12_TILE_SHAPE shape = {};
        D3D12_SUBRESOURCE_TILING tiling[10] = {};
        g.dev->GetResourceTiling(t[0], &total, &packed, &shape, &count, 0, tiling);
        check(shape.WidthInTexels == 128 && shape.HeightInTexels == 128 && shape.DepthInTexels == 1, "128x128 texels to a tile");
        equal(count, 10, "subresources described");
        check(tiling[0].WidthInTiles == 4 && tiling[0].HeightInTiles == 4 && tiling[1].StartTileIndexInOverallResource == 16, "mip 0: 4x4 tiles");
        equal(packed.NumStandardMips + packed.NumPackedMips, 10, "standard and packed mips");
        equal(total, packed.StartTileIndexInOverallResource + packed.NumTilesForPackedMips, "the total");
        D3D12_HEAP_DESC hd = {64 << 16, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES};
        ID3D12Heap *heap = nullptr;
        if (!ok(g.dev->CreateHeap(&hd, IID_PPV_ARGS(&heap)))) return "CreateHeap";
        /* Tiles (0,0) to (2,0) at heap 4, 5 and 6; then 4x mapped to one, one skipped, one unmapped. */
        D3D12_TILED_RESOURCE_COORDINATE at = {0, 0, 0, 0};
        D3D12_TILE_REGION_SIZE box = {4, TRUE, 4, 1, 1};
        D3D12_TILE_RANGE_FLAGS none = D3D12_TILE_RANGE_FLAG_NONE;
        UINT start = 4, four = 4;
        g.queue->UpdateTileMappings(t[0], 1, &at, &box, heap, 1, &none, &start, &four, D3D12_TILE_MAPPING_FLAG_NONE);
        D3D12_TILE_RANGE_FLAGS some[3] = {D3D12_TILE_RANGE_FLAG_SKIP, D3D12_TILE_RANGE_FLAG_NULL, D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE};
        UINT starts[3] = {0, 0, 4}, counts[3] = {1, 1, 2};
        g.queue->UpdateTileMappings(t[0], 1, &at, &box, heap, 3, some, starts, counts, D3D12_TILE_MAPPING_FLAG_NONE);
        /* So now: 4, none, 4, 4. The second texture's row below shares the first two. */
        D3D12_TILED_RESOURCE_COORDINATE below = {1, 2, 0, 0};
        D3D12_TILE_REGION_SIZE two = {2, TRUE, 2, 1, 1};
        g.queue->CopyTileMappings(t[1], &below, t[0], &at, &two, D3D12_TILE_MAPPING_FLAG_NONE);
        /* The packed mips. */
        D3D12_TILED_RESOURCE_COORDINATE tail = {0, 0, 0, packed.NumStandardMips};
        D3D12_TILE_REGION_SIZE tail_size = {packed.NumTilesForPackedMips, FALSE};
        UINT tail_heap = 20;
        g.queue->UpdateTileMappings(t[0], 1, &tail, &tail_size, heap, 1, &none, &tail_heap, &packed.NumTilesForPackedMips, D3D12_TILE_MAPPING_FLAG_NONE);
        std::vector<uint32_t> tile(1 << 14);
        for (uint32_t i = 0; i < tile.size(); i++) tile[i] = 0xff000000 | i;
        ID3D12Resource *up = upload(tile.data(), 1 << 16), *back = buffer(3 << 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        const auto DST = D3D12_RESOURCE_STATE_COPY_DEST, SRC = D3D12_RESOURCE_STATE_COPY_SOURCE;
        D3D12_TILE_REGION_SIZE single = {1, FALSE}, row = {3, TRUE, 3, 1, 1};
        UINT last = packed.NumStandardMips;
        auto h = alloc_rtv();
        D3D12_RENDER_TARGET_VIEW_DESC rv = {COLOR_FORMAT, D3D12_RTV_DIMENSION_TEXTURE2D};
        rv.Texture2D.MipSlice = last;
        g.dev->CreateRenderTargetView(t[0], &rv, h);
        immediate([&](ID3D12GraphicsCommandList *l) {
            l->CopyTiles(t[0], &at, &single, up, 0, D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE);
            barrier(l, t[0], DST, D3D12_RESOURCE_STATE_RENDER_TARGET, last);
            const float green[4] = {0, 1, 0, 1};
            l->ClearRenderTargetView(h, green, 0, nullptr);
            barrier(l, t[0], D3D12_RESOURCE_STATE_RENDER_TARGET, SRC, last);
            barrier(l, t[0], DST, SRC, 0);
            D3D12_RESOURCE_BARRIER alias = {D3D12_RESOURCE_BARRIER_TYPE_ALIASING};
            l->ResourceBarrier(1, &alias);
            l->CopyTiles(t[0], &at, &row, back, 0, D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER);
        });
        uint32_t *px = nullptr;
        back->Map(0, nullptr, (void **)&px);
        equal(px[129], 0xff000000 | 129, "a texel of the tile copied in");
        equal(px[(1 << 14) + 129], 0, "the unmapped tile");
        equal(px[(2 << 14) + 129], 0xff000000 | 129, "the tile that reuses its memory");
        auto other = read_texture(t[1], DST, 0);
        equal(other[(256 + 1) * 512 + 128 + 1], 0xff000000 | 129, "the other texture's tile, by CopyTileMappings");
        equal(other[0], 0, "its unmapped tiles");
        equal(read_texture(t[0], SRC, last)[0], COL(0, 255, 0), "the first packed mip, drawn to");
        return "";
    }
};
SCENE(TiledResources);

static const char *MINMAX_SHAPES = R"HLSL(
#define TABLES "DescriptorTable(SRV(t0, numDescriptors=3)), DescriptorTable(Sampler(s0, numDescriptors=3), visibility=SHADER_VISIBILITY_ALL), UAV(u0), " \
    "RootConstants(num32BitConstants=1, b0), StaticSampler(s5, filter=FILTER_MINIMUM_MIN_MAG_LINEAR_MIP_POINT), StaticSampler(s6, filter=FILTER_MIN_MAG_LINEAR_MIP_POINT)"
#define RS TABLES
#define RS_HEAP "RootFlags(SAMPLER_HEAP_DIRECTLY_INDEXED), " TABLES
Texture2D<float> t : register(t0);
Texture2DArray<float> a : register(t1);
Texture3D<float> v : register(t2);
#ifdef SM5 /* its compiler here has no arrays of samplers */
SamplerState s0_ : register(s0), s1_ : register(s1), s2_ : register(s2);
#else
SamplerState s[3] : register(s0); /* MINIMUM, MAXIMUM, average */
#endif
SamplerState fixed_min : register(s5), fixed_average : register(s6);
RWByteAddressBuffer o : register(u0);
cbuffer C : register(b0) { uint base; };
#ifdef HEAP
#define PICK(i) ((SamplerState)SamplerDescriptorHeap[base + i])
#elif defined(SM5)
#define PICK(i) s##i##_
#else
#define PICK(i) s[i]
#endif
#define EACH(i) { SamplerState p = PICK(i); \
    o.Store(4 * (6 * i + 0), asuint(t.SampleGrad(p, float2(0.5, 0.5), float2(0.5, 0), float2(0, 0.25)))); \
    o.Store(4 * (6 * i + 1), asuint(t.SampleLevel(p, float2(0.5, 0.5), 0, int2(1, 0)))); \
    o.Store(4 * (6 * i + 2), asuint(t.SampleLevel(p, float2(0, 0), 0))); \
    o.Store(4 * (6 * i + 3), asuint(a.SampleLevel(p, float3(0.5, 0.5, 1), 0))); \
    o.Store(4 * (6 * i + 4), asuint(v.SampleLevel(p, float3(0.5, 0.5, 0.5), 0))); \
    o.Store(4 * (6 * i + 5), asuint(t.SampleLevel(p, float2(0.375, 0.5), 0))); }
[numthreads(1, 1, 1)]
void main()
{
    EACH(0) EACH(1) EACH(2)
    o.Store(72, asuint(t.SampleLevel(fixed_min, float2(0.5, 0.5), 0)));
    o.Store(76, asuint(t.SampleLevel(fixed_average, float2(0.5, 0.5), 0)));
}
float4 vs(uint id : SV_VertexID, out float2 uv : TEXCOORD) : SV_Position
{
    uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
/* Two pixels across: mip 1. */
float4 ps(float4 p : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    uv += 0.25;
    return float4(t.Sample(s[0], uv), t.Sample(s[1], uv), t.SampleBias(s[0], uv, -1), t.Sample(fixed_min, uv));
}
)HLSL";

struct MinMaxShapes : Checks {
    MinMaxShapes()
        : Checks("min/max sampling", "resources",
                 "MINIMUM and MAXIMUM filters by every way to sample: gradients, offsets, wrapping, arrays, 3D, bias, implicit "
                 "derivatives; samplers from tables, static, and SamplerDescriptorHeap; shader model 5") {}
    std::string run() override
    {
        /* The samplers first: a GPU without these filters has shaders made after them do the work. */
        View samps = alloc_sampler(3);
        const D3D12_FILTER f[3] = {D3D12_FILTER_MINIMUM_MIN_MAG_LINEAR_MIP_POINT, D3D12_FILTER_MAXIMUM_MIN_MAG_LINEAR_MIP_POINT, D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT};
        for (UINT i = 0; i < 3; i++) {
            auto w = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            D3D12_SAMPLER_DESC sd = {f[i], w, w, w, 0, 1, D3D12_COMPARISON_FUNC_NEVER, {}, 0, D3D12_FLOAT32_MAX};
            g.dev->CreateSampler(&sd, {samps.cpu.ptr + (SIZE_T)i * g.sampler_inc});
        }
        const auto DST = D3D12_RESOURCE_STATE_COPY_DEST;
        const auto SR = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        const auto R32 = DXGI_FORMAT_R32_FLOAT;
        float m0[16], m1[4] = {100, 200, 300, 400}, slice[16], box[8];
        for (int i = 0; i < 16; i++) m0[i] = i + 1.0f, slice[i] = i + 21.0f;
        for (int i = 0; i < 8; i++) box[i] = i + 1.0f;
        ID3D12Resource *t = texture(tex_desc(R32, 4, 4, 2), DST), *a = texture(tex_desc(R32, 4, 4, 1, 2), DST);
        ID3D12Resource *v = texture(tex_desc(R32, 2, 2, 1, 2, D3D12_RESOURCE_FLAG_NONE, 1, D3D12_RESOURCE_DIMENSION_TEXTURE3D), DST);
        upload_texture(t, 0, m0, 16, DST, SR);
        upload_texture(t, 1, m1, 8, DST, SR);
        upload_texture(a, 0, m0, 16, DST, SR);
        upload_texture(a, 1, slice, 16, DST, SR);
        upload_texture(v, 0, box, 8, DST, SR);
        View srvs = alloc_view(3);
        ID3D12Resource *all[3] = {t, a, v};
        for (UINT i = 0; i < 3; i++) g.dev->CreateShaderResourceView(all[i], nullptr, view_at(srvs, i).cpu);

        const float want[3][6] = {{100, 7, 1, 26, 1, 6}, {400, 12, 16, 31, 8, 10}, {250, 9.5f, 8.5f, 28.5f, 4.5f, 8}};
        const char *what[6] = {"by gradients", "with an offset", "wrapped around", "in an array", "in 3D", "between two texels"};
        const char *kinds[3] = {"MINIMUM ", "MAXIMUM ", "average "}, *ways[3] = {"", ", from SamplerDescriptorHeap", ", shader model 5"};
        ID3D12RootSignature *rs = root_signature(MINMAX_SHAPES), *heap_rs = root_signature(MINMAX_SHAPES, "RS_HEAP");
        /* That far and no pixel shader, which indexes them. */
        std::string sm5 = std::string("#define SM5\n") + MINMAX_SHAPES;
        sm5.resize(sm5.find("float4 vs("));
        for (int way = 0; way < 3; way++) {
            g.error.clear();
            Blob cs = way == 2 ? compile_sm5(sm5.c_str(), "main", "cs_5_1")
                               : way == 1 ? compile(MINMAX_SHAPES, "main", "cs_6_6", {L"-DHEAP"}) : compile(MINMAX_SHAPES, "main", "cs_6_0");
            ID3D12RootSignature *sig = way == 1 ? heap_rs : rs;
            ID3D12PipelineState *pso = compute_pso(sig, cs);
            check(pso != nullptr, std::string("a pipeline") + ways[way], g.error + (sig ? "" : " (no root signature)") + (cs.ok() ? "" : " (no shader)"));
            if (!pso) continue;
            ID3D12Resource *out = buffer(256, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
            immediate([&](ID3D12GraphicsCommandList *l) {
                bind_heaps(l);
                l->SetComputeRootSignature(sig);
                l->SetPipelineState(pso);
                l->SetComputeRootDescriptorTable(0, srvs.gpu);
                l->SetComputeRootDescriptorTable(1, samps.gpu);
                l->SetComputeRootUnorderedAccessView(2, out->GetGPUVirtualAddress());
                l->SetComputeRoot32BitConstant(3, samps.index, 0);
                l->Dispatch(1, 1, 1);
            });
            auto bytes = read_buffer(out, IN_UAV, 80);
            const float *got = (const float *)bytes.data();
            auto close = [&](float x, float y, const std::string &name) { check(x - y < 0.01f && y - x < 0.01f, name + ways[way], std::to_string(x) + ", want " + std::to_string(y)); };
            for (int i = 0; i < 18; i++) close(got[i], want[i / 6][i % 6], std::string(kinds[i / 6]) + what[i % 6]);
            close(got[18], 6, "MINIMUM, a static sampler");
            close(got[19], 8.5f, "average, a static sampler");
        }
        auto pd = pso_desc(rs, compile(MINMAX_SHAPES, "vs", "vs_6_0"), compile(MINMAX_SHAPES, "ps", "ps_6_0"), DXGI_FORMAT_R32G32B32A32_FLOAT);
        pd.DepthStencilState.DepthEnable = FALSE;
        ID3D12PipelineState *draw = graphics_pso(pd);
        if (!draw) return "the drawing pipeline: " + g.error;
        ID3D12Resource *rt = texture(tex_desc(DXGI_FORMAT_R32G32B32A32_FLOAT, 2, 2, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
        ID3D12Resource *back = buffer(1024, D3D12_HEAP_TYPE_READBACK, DST);
        auto h = rtv_of(rt);
        immediate([&](ID3D12GraphicsCommandList *l) {
            bind_heaps(l);
            l->SetGraphicsRootSignature(rs);
            l->SetPipelineState(draw);
            l->SetGraphicsRootDescriptorTable(0, srvs.gpu);
            l->SetGraphicsRootDescriptorTable(1, samps.gpu);
            l->OMSetRenderTargets(1, &h, FALSE, nullptr);
            viewport(l, 0, 0, 2, 2);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l->DrawInstanced(3, 1, 0, 0);
            barrier(l, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION from = {rt, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}, to = {back, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
            to.PlacedFootprint.Footprint = {DXGI_FORMAT_R32G32B32A32_FLOAT, 2, 2, 1, 256};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        });
        float *px = nullptr;
        back->Map(0, nullptr, (void **)&px);
        equal((uint64_t)px[0], 100, "MINIMUM in the mip a pixel shader's derivatives choose");
        equal((uint64_t)px[1], 400, "MAXIMUM there");
        equal((uint64_t)px[2], 6, "MINIMUM with a bias of -1");
        equal((uint64_t)px[3], 100, "MINIMUM there, a static sampler");
        return "";
    }
};
SCENE(MinMaxShapes);

static const char *TEXELS_SRC = R"HLSL(
#define RS "DescriptorTable(SRV(t0)), DescriptorTable(Sampler(s0, numDescriptors=2)), UAV(u0)"
Texture2D<float> t : register(t0);
SamplerState s[2] : register(s0);
RWByteAddressBuffer out_ : register(u0);
[numthreads(1, 1, 1)] void main()
{
    out_.Store(0, asuint(t.SampleLevel(s[0], float2(2.5, 1.5), 0)));
    out_.Store(4, asuint(t.SampleLevel(s[1], float2(2.0, 1.5), 0)));
    out_.Store(8, asuint(t.SampleLevel(s[1], float2(3.0, 3.0), 0)));
    out_.Store(12, asuint(t.SampleLevel(s[0], float2(9.0, -4.0), 0)));
}
)HLSL";

struct TexelSamplers : Checks {
    TexelSamplers() : Checks("samplers in texels", "resources", "CreateSampler2 with D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES, nearest and linear") {}
    std::string run() override
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS17 o = {};
        /* ID3D12Device11, which this compiler's header doesn't have yet. */
        static const GUID device11 = {0x5405c344, 0xd457, 0x444e, {0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39}};
        struct SamplerDesc2 { D3D12_SAMPLER_DESC d; UINT flags; };
        void *dev = nullptr;
        g.dev->QueryInterface(device11, &dev);
        if (!dev || !feature(D3D12_FEATURE_D3D12_OPTIONS17, o) || !o.NonNormalizedCoordinateSamplersSupported) return "unsupported: NonNormalizedCoordinateSamplersSupported";
        ID3D12RootSignature *rs = root_signature(TEXELS_SRC);
        ID3D12PipelineState *pso = compute_pso(rs, compile(TEXELS_SRC, "main", "cs_6_0"));
        if (!pso) return "pipeline";
        float texels[16];
        for (int i = 0; i < 16; i++) texels[i] = (float)(i % 4 + 10 * (i / 4));
        ID3D12Resource *t = texture(tex_desc(DXGI_FORMAT_R32_FLOAT, 4, 4), D3D12_RESOURCE_STATE_COPY_DEST);
        upload_texture(t, 0, texels, 16, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        View v = alloc_view(), s = alloc_sampler(2);
        g.dev->CreateShaderResourceView(t, nullptr, v.cpu);
        for (UINT i = 0; i < 2; i++) {
            SamplerDesc2 two = {};
            D3D12_SAMPLER_DESC &d = two.d;
            d.Filter = i ? D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT : D3D12_FILTER_MIN_MAG_MIP_POINT;
            d.AddressU = d.AddressV = d.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            two.flags = 2;
            typedef void(STDMETHODCALLTYPE * CreateSampler2)(void *, const SamplerDesc2 *, D3D12_CPU_DESCRIPTOR_HANDLE);
            (*(CreateSampler2 **)dev)[79](dev, &two, {s.cpu.ptr + (SIZE_T)i * g.sampler_inc});
        }
        ID3D12Resource *out = buffer(256, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
        immediate([&](ID3D12GraphicsCommandList *l) {
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootDescriptorTable(0, v.gpu);
            l->SetComputeRootDescriptorTable(1, s.gpu);
            l->SetComputeRootUnorderedAccessView(2, out->GetGPUVirtualAddress());
            l->Dispatch(1, 1, 1);
        });
        auto b = read_buffer(out, IN_UAV, 16);
        float got[4];
        memcpy(got, b.data(), 16);
        const float want[4] = {12, 11.5f, 27.5f, 3};
        const char *what[4] = {"a texel", "between two texels", "between four", "clamped to the edge"};
        for (int i = 0; i < 4; i++) check(got[i] > want[i] - 0.05f && got[i] < want[i] + 0.05f, what[i], std::to_string(got[i]) + ", not " + std::to_string(want[i]));
        return "";
    }
};
SCENE(TexelSamplers);

static const char *PASS_WRITES_SRC = R"HLSL(
#define RS "UAV(u0), RootConstants(num32BitConstants=1, b0)"
RWByteAddressBuffer cells : register(u0);
uint round_ : register(b0);
float4 vs(uint id : SV_VertexID) : SV_Position { return float4((id & 1) * 4.0 - 1, (id >> 1 & 1) * 4.0 - 1, 0.5, 1); }
/* Each round writes its half of the buffer from the mirrored pixel's cell in the other half. */
float4 ps(float4 p : SV_Position) : SV_Target
{
    uint2 at = uint2(p.xy), far = 511 - at;
    uint mine = (round_ & 1) * 512 * 512, other = 512 * 512 - mine;
    uint v = round_ == 0 ? 1 : cells.Load(4 * (other + far.y * 512 + far.x)) + 1;
    [loop] for (uint i = 0; i < (at.y < 256 ? 200 : 0); i++) v = v * 5 / 5; /* the top is slower */
    cells.Store(4 * (mine + at.y * 512 + at.x), v);
    return 1;
}
)HLSL";

struct PassWrites : Checks {
    PassWrites() : Checks("UAV barriers in a pass", "resources", "Eight full-screen draws in one pass, each reading what the last one's pixel shader wrote at the far side") {}
    std::string run() override
    {
        ID3D12RootSignature *rs = root_signature(PASS_WRITES_SRC);
        {
            ID3D12PipelineState *pso = graphics_pso(pso_desc(rs, compile(PASS_WRITES_SRC, "vs", "vs_6_0"), compile(PASS_WRITES_SRC, "ps", "ps_6_0"), COLOR_FORMAT));
            if (!pso) return "pipeline";
            const UINT n = 512 * 512;
            ID3D12Resource *cells = buffer(8 * n, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
            ID3D12Resource *rt = texture(tex_desc(COLOR_FORMAT, 512, 512, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
            immediate([&](ID3D12GraphicsCommandList *l) {
                D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_of(rt);
                l->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
                viewport(l, 0, 0, 512, 512);
                l->SetGraphicsRootSignature(rs);
                l->SetPipelineState(pso);
                l->SetGraphicsRootUnorderedAccessView(0, cells->GetGPUVirtualAddress());
                l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                for (UINT i = 0; i < 8; i++) {
                    if (i) {
                        D3D12_RESOURCE_BARRIER b = {D3D12_RESOURCE_BARRIER_TYPE_UAV};
                        b.UAV.pResource = cells;
                        l->ResourceBarrier(1, &b);
                    }
                    l->SetGraphicsRoot32BitConstant(1, i, 0);
                    l->DrawInstanced(3, 1, 0, 0);
                }
            });
            auto got = read_buffer(cells, IN_UAV, 8 * n);
            const uint32_t *v = (const uint32_t *)got.data();
            UINT wrong = 0;
            for (UINT i = 0; i < n; i++) wrong += v[n + i] != 8;
            equal(wrong, 0, "pixels that missed an earlier draw's write");
        }
        return "";
    }
};
SCENE(PassWrites);

static const char *TARGET_WRITES_SRC = R"HLSL(
#define RS "DescriptorTable(SRV(t0), UAV(u0)), UAV(u1), RootConstants(num32BitConstants=2, b0)"
Texture2DArray<float4> read_ : register(t0);
RWTexture2DArray<float4> write_ : register(u0);
RWByteAddressBuffer out_ : register(u1);
cbuffer C : register(b0) { uint size, at; };
/* Swaps red and green, and marks the left half in blue. */
[numthreads(8, 8, 1)]
void change(uint3 id : SV_DispatchThreadID)
{
    float4 v = write_[uint3(id.xy, 0)];
    write_[uint3(id.xy, 0)] = float4(v.g, v.r, id.x < size / 2 ? 1 : 0, 1);
}
/* How many texels are as they should be: what was drawn, or changed. */
[numthreads(8, 8, 1)]
void count(uint3 id : SV_DispatchThreadID)
{
    float4 v = read_[uint3(id.xy, 0)];
    float3 was = float3(0.25, 0.75, 0), now = float3(0.75, 0.25, id.x < size / 2 ? 1 : 0);
    out_.InterlockedAdd(at, all(abs(v.rgb - was) < 0.01) ? 1 : 0);
    out_.InterlockedAdd(at + 4, all(abs(v.rgb - now) < 0.01) ? 1 : 0);
}
)HLSL";

struct TargetWrites : Checks {
    TargetWrites() : Checks("targets shaders write to", "resources", "Render targets with ALLOW_UNORDERED_ACCESS, drawn to, written by a compute shader in the UNORDERED_ACCESS state, and read") {}
    std::string run() override
    {
        const D3D12_RESOURCE_STATES RT = D3D12_RESOURCE_STATE_RENDER_TARGET, SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, UA = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12RootSignature *rs = root_signature(TARGET_WRITES_SRC);
        ID3D12PipelineState *change = compute_pso(rs, compile(TARGET_WRITES_SRC, "change", "cs_6_0"));
        ID3D12PipelineState *count = compute_pso(rs, compile(TARGET_WRITES_SRC, "count", "cs_6_0"));
        if (!change || !count) return "pipeline";
        const D3D12_RESOURCE_FLAGS both = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        /* One subresource of four changes: each mip and slice in turn. */
        for (DXGI_FORMAT f : {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT}) for (UINT changed = 0; changed < 4; changed++) {
            char what[96];
            ID3D12Resource *t = texture(tex_desc(f, 1024, 1024, 2, 2, both), RT);
            ID3D12Resource *out = buffer(64, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
            View views = alloc_view(8);
            for (UINT sub = 0; sub < 4; sub++) {
                D3D12_SHADER_RESOURCE_VIEW_DESC s = {f, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
                s.Texture2DArray = {sub % 2, 1, sub / 2, 1, 0, 0};
                g.dev->CreateShaderResourceView(t, &s, view_at(views, 2 * sub).cpu);
                D3D12_UNORDERED_ACCESS_VIEW_DESC u = {f, D3D12_UAV_DIMENSION_TEXTURE2DARRAY};
                u.Texture2DArray = {sub % 2, sub / 2, 1, 0};
                g.dev->CreateUnorderedAccessView(t, nullptr, &u, view_at(views, 2 * sub + 1).cpu);
            }
            immediate([&](ID3D12GraphicsCommandList *l) {
                for (UINT sub = 0; sub < 4; sub++) {
                    D3D12_RENDER_TARGET_VIEW_DESC v = {f, D3D12_RTV_DIMENSION_TEXTURE2DARRAY};
                    v.Texture2DArray = {sub % 2, sub / 2, 1, 0};
                    D3D12_CPU_DESCRIPTOR_HANDLE rtv = alloc_rtv();
                    g.dev->CreateRenderTargetView(t, &v, rtv);
                    const float drawn[4] = {0.25f, 0.75f, 0, 1};
                    l->ClearRenderTargetView(rtv, drawn, 0, nullptr);
                }
                bind_heaps(l);
                l->SetComputeRootSignature(rs);
                l->SetComputeRootUnorderedAccessView(1, out->GetGPUVirtualAddress());
                auto run = [&](ID3D12PipelineState *pso, UINT sub, UINT at) {
                    const UINT size = 1024 >> (sub % 2), c[2] = {size, at};
                    l->SetPipelineState(pso);
                    l->SetComputeRootDescriptorTable(0, view_at(views, 2 * sub).gpu);
                    l->SetComputeRoot32BitConstants(2, 2, c, 0);
                    l->Dispatch(size / 8, size / 8, 1);
                };
                barrier(l, t, RT, UA, changed);
                run(change, changed, 0);
                barrier(l, t, UA, SRV, changed);
                for (UINT sub = 0; sub < 4; sub++)
                    if (sub != changed) barrier(l, t, RT, SRV, sub);
                for (UINT sub = 0; sub < 4; sub++) run(count, sub, 8 * sub);
            });
            auto got = read_buffer(out, IN_UAV, 64);
            const uint32_t *v = (const uint32_t *)got.data();
            for (UINT sub = 0; sub < 4; sub++) {
                const UINT n = (1024u >> (sub % 2)) * (1024u >> (sub % 2));
                snprintf(what, sizeof what, "format %u subresource %u drawn (%u changed)", (UINT)f, sub, changed);
                equal(v[2 * sub], sub == changed ? 0 : n, what);
                snprintf(what, sizeof what, "format %u subresource %u changed (%u was)", (UINT)f, sub, changed);
                equal(v[2 * sub + 1], sub == changed ? n : 0, what);
            }
        }
        return "";
    }
};
SCENE(TargetWrites);

static const char *FREED_SRC = R"HLSL(
#define RS "DescriptorTable(SRV(t0, numDescriptors=2)), UAV(u0)"
Buffer<uint> typed : register(t0);
Texture2D<float4> image : register(t1);
RWByteAddressBuffer out_ : register(u0);
[numthreads(1, 1, 1)]
void main() { out_.InterlockedAdd(0, typed[1] + (uint)min(image[uint2(0, 0)].x, 0) + 1); }
)HLSL";

/* Games free buffers and textures without touching the descriptors of them. */
struct FreedMemory : Checks {
    FreedMemory() : Checks("freed memory", "resources", "Heaps whose placed buffers and textures were read through views, released with the views' descriptors left as they are: their memory is given back") {}
    std::string run() override
    {
        const UINT64 HEAP = 32ull << 20, HALF = HEAP / 2;
        const UINT COUNT = 6;
        ID3D12RootSignature *rs = root_signature(FREED_SRC);
        ID3D12PipelineState *pso = compute_pso(rs, compile(FREED_SRC, "main", "cs_6_0"));
        if (!pso) return "pipeline";
        IDXGIAdapter3 *adapter = as<IDXGIAdapter3>(g.adapter);
        if (!adapter) return "IDXGIAdapter3";
        auto used = [&] {
            DXGI_QUERY_VIDEO_MEMORY_INFO i = {};
            adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &i);
            return i.CurrentUsage;
        };
        /* Memory is kept for a few presents after it's released, which count though the window is hidden. */
        HWND window = CreateWindowExW(0, L"STATIC", L"freed memory", WS_POPUP, 0, 0, 64, 64, nullptr, nullptr, nullptr, nullptr);
        DXGI_SWAP_CHAIN_DESC1 sd = {64, 64, COLOR_FORMAT, FALSE, {1, 0}, DXGI_USAGE_RENDER_TARGET_OUTPUT, 2, DXGI_SCALING_STRETCH, DXGI_SWAP_EFFECT_FLIP_DISCARD};
        IDXGISwapChain1 *chain = nullptr;
        if (!window || FAILED(g.factory->CreateSwapChainForHwnd(g.queue, window, &sd, nullptr, nullptr, &chain))) return "swapchain";

        ID3D12Resource *out = buffer(64, D3D12_HEAP_TYPE_DEFAULT, IN_UAV, UAV);
        View views = alloc_view(2 * COUNT);
        const UINT64 before = used();
        ID3D12Heap *heaps[COUNT] = {};
        ID3D12Resource *made[2 * COUNT] = {};
        for (UINT i = 0; i < COUNT; i++) {
            D3D12_HEAP_DESC hd = {HEAP, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_NONE};
            if (FAILED(g.dev->CreateHeap(&hd, IID_PPV_ARGS(&heaps[i])))) return "unsupported: heaps of buffers and textures";
            D3D12_RESOURCE_DESC bd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, HALF, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
            auto td = tex_desc(COLOR_FORMAT, 1024, 1024);
            if (FAILED(g.dev->CreatePlacedResource(heaps[i], 0, &bd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&made[2 * i]))) ||
                FAILED(g.dev->CreatePlacedResource(heaps[i], HALF, &td, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&made[2 * i + 1]))))
                return "CreatePlacedResource";
            D3D12_SHADER_RESOURCE_VIEW_DESC s = {DXGI_FORMAT_R32_UINT, D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            s.Buffer = {64, 1024, 0, D3D12_BUFFER_SRV_FLAG_NONE};
            g.dev->CreateShaderResourceView(made[2 * i], &s, view_at(views, 2 * i).cpu);
            /* In another format, so it's a view of its own. */
            srv_2d(made[2 * i + 1], view_at(views, 2 * i + 1), DXGI_FORMAT_R8G8B8A8_UNORM);
        }
        const UINT64 during = used();
        immediate([&](ID3D12GraphicsCommandList *l) {
            bind_heaps(l);
            l->SetComputeRootSignature(rs);
            l->SetPipelineState(pso);
            l->SetComputeRootUnorderedAccessView(1, out->GetGPUVirtualAddress());
            for (UINT i = 0; i < COUNT; i++) {
                l->SetComputeRootDescriptorTable(0, view_at(views, 2 * i).gpu);
                l->Dispatch(1, 1, 1);
            }
        });
        equal(*(const uint32_t *)read_buffer(out, IN_UAV, 4).data(), COUNT, "each heap's buffer and texture were read");
        for (ID3D12Resource *r : made) r->Release();
        for (ID3D12Heap *h : heaps) h->Release();
        const ULONGLONG start = GetTickCount64();
        /* Views are looked over when descriptors are written, which games do all the time. */
        View other = alloc_view();
        for (UINT i = 0; used() > before + HEAP / 2 && GetTickCount64() - start < 12000; i++) {
            D3D12_SHADER_RESOURCE_VIEW_DESC s = {DXGI_FORMAT_R32_UINT, D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            s.Buffer = {i % 8, 4, 0, D3D12_BUFFER_SRV_FLAG_NONE};
            g.dev->CreateShaderResourceView(out, &s, other.cpu);
            immediate([](ID3D12GraphicsCommandList *) {});
            chain->Present(1, 0);
            Sleep(15);
        }
        const UINT64 after = used();
        char got[96];
        snprintf(got, sizeof got, "%llu MB before, %llu MB with them, %llu MB after", before >> 20, during >> 20, after >> 20);
        check(during >= before + COUNT * HEAP, "the heaps count as used memory", got);
        check(after <= before + HEAP / 2, "released, their memory is given back", got);
        wait_idle();
        chain->Release();
        DestroyWindow(window);
        return "";
    }
};
SCENE(FreedMemory);
