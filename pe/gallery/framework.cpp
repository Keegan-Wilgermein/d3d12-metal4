/* The gallery's plumbing: device, DXC, descriptors, uploads, read-backs. */
#include "gallery.h"
#include "dxcapi.h"
#include <cstring>

Gfx g;

std::vector<Scene *> &scenes()
{
    static std::vector<Scene *> list;
    return list;
}

const char *PRELUDE = R"HLSL(
struct QuadArgs { float4 rect; float4 color; float z; uint flip; float2 pad; };
#define QUAD_RS "RootConstants(num32BitConstants=12, b0)"
ConstantBuffer<QuadArgs> Q : register(b0);
struct VOut { float4 pos : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD; };
VOut quad(uint id : SV_VertexID)
{
    float2 c = float2(id & 1, id >> 1);
    if (Q.flip) c.x = 1 - c.x;
    float2 p = lerp(Q.rect.xy, Q.rect.zw, c);
    VOut o;
    o.pos = float4(p.x * 2 - 1, 1 - p.y * 2, Q.z, 1);
    o.color = Q.color;
    o.uv = c;
    return o;
}
float4 color_ps(VOut i) : SV_Target { return i.color; }
VOut fullscreen(uint id : SV_VertexID)
{
    float2 uv = float2((id << 1) & 2, id & 2);
    VOut o;
    o.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    o.color = 1;
    o.uv = uv;
    return o;
}
)HLSL";

/* ---- DXC ---- */

static const GUID IID_DxcCompiler3_ = {0x228b4687, 0x5a6a, 0x4730, {0x90, 0x0c, 0x97, 0x02, 0xb2, 0x20, 0x3f, 0x54}};
static const GUID IID_DxcResult_ = {0x58346cda, 0xdde7, 0x4497, {0x94, 0x61, 0x6f, 0x87, 0xaf, 0x5e, 0x06, 0x59}};
static const GUID IID_DxcBlob_ = {0x8ba5fb08, 0x5195, 0x40e2, {0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02}};
static const GUID IID_DxcBlobUtf8_ = {0x3da636c9, 0xba71, 0x4024, {0xa3, 0x01, 0x30, 0xcb, 0xf1, 0x25, 0x30, 0x5b}};
static const GUID CLSID_DxcCompiler_ = {0x73e22d93, 0xe6ce, 0x47f3, {0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0}};

static IDxcCompiler3 *dxc;

bool init_dxc()
{
    HMODULE m = LoadLibraryA("dxcompiler.dll");
    if (!m) return false;
    auto create = (DxcCreateInstanceProc)GetProcAddress(m, "DxcCreateInstance");
    return create && SUCCEEDED(create(CLSID_DxcCompiler_, IID_DxcCompiler3_, (void **)&dxc));
}

static std::wstring widen(const char *s)
{
    std::wstring w;
    while (*s) w += (wchar_t)*s++;
    return w;
}

/* ---- shader model 5: D3DCompile's DXBC in place of DXC's DXIL (--sm5) ---- */

struct IBlob : IUnknown { /* ID3DBlob, without d3dcommon's header */
    virtual void *STDMETHODCALLTYPE pointer() = 0;
    virtual SIZE_T STDMETHODCALLTYPE length() = 0;
};
typedef HRESULT(WINAPI *D3DCompileProc)(const void *, SIZE_T, const char *, const void *, void *, const char *, const char *, UINT, UINT,
                                        IBlob **, IBlob **);
static D3DCompileProc d3d_compile;
bool sm5_only; /* --sm5: every scene's vertex, pixel and compute shaders */
std::vector<std::string> sm5_compiled, sm5_fell_back;

/* Microsoft's compiler if a copy sits beside the program, else the system's (Wine's). */
bool init_d3dcompiler()
{
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, "d3dcompiler_47.dll");
    HMODULE m = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!m) m = LoadLibraryA("d3dcompiler_47.dll");
    if (m) d3d_compile = (D3DCompileProc)GetProcAddress(m, "D3DCompile");
    return d3d_compile != nullptr;
}

Blob compile_sm5(const char *src, const char *entry, const char *target)
{
    Blob out;
    if (!d3d_compile && !init_d3dcompiler()) {
        g.error = "no d3dcompiler_47.dll";
        return out;
    }
    std::string text = std::string(PRELUDE) + src;
    IBlob *code = nullptr, *err = nullptr;
    HRESULT hr = d3d_compile(text.data(), text.size(), "scene", nullptr, nullptr, entry, target, 0, 0, &code, &err);
    if (SUCCEEDED(hr) && code) {
        auto *p = (const uint8_t *)code->pointer();
        auto *kept = new std::vector<uint8_t>(p, p + code->length());
        out.data = kept->data();
        out.size = kept->size();
        if (const char *dir = getenv("DOORS_GALLERY_DUMP")) {
            char path[MAX_PATH];
            snprintf(path, sizeof path, "%s\\%s_%s_%zu.dxbc", dir, entry, target, out.size);
            if (FILE *f = fopen(path, "wb")) {
                fwrite(out.data, 1, out.size, f);
                fclose(f);
            }
        }
    } else {
        g.error = std::string("compiling ") + entry + " (" + target + "): " +
                  (err ? std::string((const char *)err->pointer(), err->length()) : "no output");
    }
    if (code) code->Release();
    if (err) err->Release();
    return out;
}

Blob compile(const char *src, const char *entry, const char *target, std::vector<const wchar_t *> extra)
{
    Blob out;
    std::string text = std::string(PRELUDE) + src;
    if (sm5_only && extra.empty() && (!strncmp(target, "vs_", 3) || !strncmp(target, "ps_", 3) || !strncmp(target, "cs_", 3))) {
        std::string t5 = std::string(target, 3) + "5_1", before = g.error;
        out = compile_sm5(src, entry, t5.c_str());
        if (out.ok()) {
            sm5_compiled.push_back(std::string(entry) + " " + t5);
            return out;
        }
        sm5_fell_back.push_back(std::string(entry) + " " + t5 + ": " + g.error.substr(0, 240));
        g.error = before;
    }
    std::wstring e = widen(entry), t = widen(target);
    std::vector<const wchar_t *> args = {L"-E", e.c_str(), L"-T", t.c_str(), L"-HV", L"2021"};
    args.insert(args.end(), extra.begin(), extra.end());
    DxcBuffer buf = {text.data(), text.size(), DXC_CP_UTF8};
    IDxcResult *res = nullptr;
    if (FAILED(dxc->Compile(&buf, args.data(), (UINT32)args.size(), nullptr, IID_DxcResult_, (void **)&res)) || !res) {
        g.error = std::string("DXC failed on ") + entry;
        return out;
    }
    HRESULT status = E_FAIL;
    res->GetStatus(&status);
    IDxcBlob *obj = nullptr;
    if (SUCCEEDED(status)) res->GetOutput(DXC_OUT_OBJECT, IID_DxcBlob_, (void **)&obj, nullptr);
    if (obj && obj->GetBufferSize()) {
        static std::vector<std::vector<uint8_t> *> kept;
        auto *p = (const uint8_t *)obj->GetBufferPointer();
        kept.push_back(new std::vector<uint8_t>(p, p + obj->GetBufferSize()));
        out.data = kept.back()->data();
        out.size = kept.back()->size();
        /* DOORS_GALLERY_DUMP=<dir>: keep every compiled shader, named by entry, target and size. */
        if (const char *dir = getenv("DOORS_GALLERY_DUMP")) {
            char path[MAX_PATH];
            snprintf(path, sizeof path, "%s\\%s_%s_%zu.dxil", dir, entry, target, out.size);
            if (FILE *f = fopen(path, "wb")) {
                fwrite(out.data, 1, out.size, f);
                fclose(f);
            }
        }
    } else {
        IDxcBlobUtf8 *err = nullptr;
        res->GetOutput(DXC_OUT_ERRORS, IID_DxcBlobUtf8_, (void **)&err, nullptr);
        g.error = std::string("compiling ") + entry + " (" + target + "): " +
                  (err && err->GetStringLength() ? std::string(err->GetStringPointer(), err->GetStringLength()) : "no output");
        if (err) err->Release();
    }
    if (obj) obj->Release();
    res->Release();
    return out;
}

ID3D12RootSignature *root_signature(const char *src, const char *name)
{
    Blob b = compile(src, name, "rootsig_1_1");
    if (!b.ok()) return nullptr;
    ID3D12RootSignature *rs = nullptr;
    HRESULT hr = g.dev->CreateRootSignature(0, b.data, b.size, IID_ID3D12RootSignature, (void **)&rs);
    if (FAILED(hr)) {
        char m[64];
        snprintf(m, sizeof m, "CreateRootSignature: %08lx", hr);
        g.error = m;
    }
    return rs;
}

/* ---- descriptors ---- */

View view_at(View first, UINT i)
{
    return {{first.cpu.ptr + (SIZE_T)i * g.view_inc}, {first.gpu.ptr + (UINT64)i * g.view_inc}, first.index + i};
}

View alloc_view(UINT count)
{
    UINT i = g.next_view;
    g.next_view += count;
    auto cpu = g.views->GetCPUDescriptorHandleForHeapStart();
    auto gpu = g.views->GetGPUDescriptorHandleForHeapStart();
    return {{cpu.ptr + (SIZE_T)i * g.view_inc}, {gpu.ptr + (UINT64)i * g.view_inc}, i};
}

View alloc_sampler(UINT count)
{
    UINT i = g.next_sampler;
    g.next_sampler += count;
    auto cpu = g.samplers->GetCPUDescriptorHandleForHeapStart();
    auto gpu = g.samplers->GetGPUDescriptorHandleForHeapStart();
    return {{cpu.ptr + (SIZE_T)i * g.sampler_inc}, {gpu.ptr + (UINT64)i * g.sampler_inc}, i};
}

View alloc_cpu_view()
{
    UINT i = g.next_cpu_view++;
    auto cpu = g.cpu_views->GetCPUDescriptorHandleForHeapStart();
    return {{cpu.ptr + (SIZE_T)i * g.view_inc}, {0}, i};
}

D3D12_CPU_DESCRIPTOR_HANDLE alloc_rtv()
{
    auto cpu = g.rtvs->GetCPUDescriptorHandleForHeapStart();
    return {cpu.ptr + (SIZE_T)g.next_rtv++ * g.rtv_inc};
}

D3D12_CPU_DESCRIPTOR_HANDLE alloc_dsv()
{
    auto cpu = g.dsvs->GetCPUDescriptorHandleForHeapStart();
    return {cpu.ptr + (SIZE_T)g.next_dsv++ * g.dsv_inc};
}

void bind_heaps(ID3D12GraphicsCommandList *l)
{
    ID3D12DescriptorHeap *heaps[] = {g.views, g.samplers};
    l->SetDescriptorHeaps(2, heaps);
}

void srv_2d(ID3D12Resource *r, View v, DXGI_FORMAT f, UINT mips)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = f == DXGI_FORMAT_UNKNOWN ? r->GetDesc().Format : f;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = mips;
    g.dev->CreateShaderResourceView(r, &d, v.cpu);
}

void uav_2d(ID3D12Resource *r, View v, DXGI_FORMAT f, UINT mip)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = f == DXGI_FORMAT_UNKNOWN ? r->GetDesc().Format : f;
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    d.Texture2D.MipSlice = mip;
    g.dev->CreateUnorderedAccessView(r, nullptr, &d, v.cpu);
}

/* ---- pipelines ---- */

D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc(ID3D12RootSignature *rs, const Blob &vs, const Blob &ps, DXGI_FORMAT rt,
                                            D3D12_PRIMITIVE_TOPOLOGY_TYPE topology)
{
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.VS = vs.code();
    if (ps.ok()) d.PS = ps.code();
    for (auto &b : d.BlendState.RenderTarget) b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    d.DepthStencilState.StencilReadMask = 0xff;
    d.DepthStencilState.StencilWriteMask = 0xff;
    D3D12_DEPTH_STENCILOP_DESC keep = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_ALWAYS};
    d.DepthStencilState.FrontFace = d.DepthStencilState.BackFace = keep;
    d.PrimitiveTopologyType = topology;
    d.NumRenderTargets = rt == DXGI_FORMAT_UNKNOWN ? 0 : 1;
    d.RTVFormats[0] = rt;
    d.SampleDesc.Count = 1;
    return d;
}

ID3D12PipelineState *graphics_pso(const D3D12_GRAPHICS_PIPELINE_STATE_DESC &d)
{
    if (!d.pRootSignature || !d.VS.BytecodeLength) return nullptr;
    ID3D12PipelineState *p = nullptr;
    HRESULT hr = g.dev->CreateGraphicsPipelineState(&d, IID_ID3D12PipelineState, (void **)&p);
    if (FAILED(hr)) {
        char m[64];
        snprintf(m, sizeof m, "CreateGraphicsPipelineState: %08lx", hr);
        g.error = m;
    }
    return p;
}

ID3D12PipelineState *compute_pso(ID3D12RootSignature *rs, const Blob &cs)
{
    if (!rs || !cs.ok()) return nullptr;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.CS = cs.code();
    ID3D12PipelineState *p = nullptr;
    HRESULT hr = g.dev->CreateComputePipelineState(&d, IID_ID3D12PipelineState, (void **)&p);
    if (FAILED(hr)) {
        char m[64];
        snprintf(m, sizeof m, "CreateComputePipelineState: %08lx", hr);
        g.error = m;
    }
    return p;
}

/* ---- resources ---- */

ID3D12Resource *buffer(UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_HEAP_PROPERTIES hp = {heap};
    D3D12_RESOURCE_DESC d = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                             D3D12_TEXTURE_LAYOUT_ROW_MAJOR, flags};
    if (heap == D3D12_HEAP_TYPE_UPLOAD) state = D3D12_RESOURCE_STATE_GENERIC_READ;
    if (heap == D3D12_HEAP_TYPE_READBACK) state = D3D12_RESOURCE_STATE_COPY_DEST;
    ID3D12Resource *r = nullptr;
    g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_ID3D12Resource, (void **)&r);
    return r;
}

ID3D12Resource *upload(const void *data, size_t size)
{
    ID3D12Resource *r = buffer(size, D3D12_HEAP_TYPE_UPLOAD);
    void *p = nullptr;
    if (r && SUCCEEDED(r->Map(0, nullptr, &p))) {
        memcpy(p, data, size);
        r->Unmap(0, nullptr);
    }
    return r;
}

D3D12_RESOURCE_DESC tex_desc(DXGI_FORMAT f, UINT w, UINT h, UINT16 mips, UINT16 array, D3D12_RESOURCE_FLAGS flags, UINT samples,
                             D3D12_RESOURCE_DIMENSION dim)
{
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = dim;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = array;
    d.MipLevels = mips;
    d.Format = f;
    d.SampleDesc.Count = samples;
    d.Flags = flags;
    return d;
}

ID3D12Resource *texture(const D3D12_RESOURCE_DESC &d, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE *clear)
{
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
    ID3D12Resource *r = nullptr;
    HRESULT hr = g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, clear, IID_ID3D12Resource, (void **)&r);
    if (FAILED(hr)) {
        char m[96];
        snprintf(m, sizeof m, "CreateCommittedResource (format %d): %08lx", d.Format, hr);
        g.error = m;
    }
    return r;
}

void upload_texture(ID3D12Resource *tex, UINT sub, const void *data, UINT row_bytes, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after)
{
    auto desc = tex->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size, total;
    g.dev->GetCopyableFootprints(&desc, sub, 1, 0, &fp, &rows, &row_size, &total);
    std::vector<uint8_t> staged(total);
    UINT slices = fp.Footprint.Depth;
    for (UINT z = 0; z < slices; z++)
        for (UINT y = 0; y < rows; y++)
            memcpy(&staged[fp.Offset + (z * rows + y) * fp.Footprint.RowPitch], (const uint8_t *)data + (z * rows + y) * row_bytes, row_bytes);
    ID3D12Resource *up = upload(staged.data(), staged.size());
    immediate([&](ID3D12GraphicsCommandList *l) {
        if (before != D3D12_RESOURCE_STATE_COPY_DEST) barrier(l, tex, before, D3D12_RESOURCE_STATE_COPY_DEST, sub);
        D3D12_TEXTURE_COPY_LOCATION dst = {tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        dst.SubresourceIndex = sub;
        D3D12_TEXTURE_COPY_LOCATION src = {up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        src.PlacedFootprint = fp;
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        if (after != D3D12_RESOURCE_STATE_COPY_DEST) barrier(l, tex, D3D12_RESOURCE_STATE_COPY_DEST, after, sub);
    });
    up->Release();
}

ID3D12Resource *solid_texture(uint32_t rgba, UINT w, UINT h)
{
    ID3D12Resource *t = texture(tex_desc(COLOR_FORMAT, w, h), D3D12_RESOURCE_STATE_COPY_DEST);
    std::vector<uint32_t> px(w * h, rgba);
    upload_texture(t, 0, px.data(), w * 4, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return t;
}

/* ---- command helpers ---- */

void wait_idle()
{
    g.queue->Signal(g.fence, ++g.fence_value);
    if (g.fence->GetCompletedValue() < g.fence_value) {
        g.fence->SetEventOnCompletion(g.fence_value, g.event);
        WaitForSingleObject(g.event, 10000);
    }
}

void immediate(const std::function<void(ID3D12GraphicsCommandList *)> &fn)
{
    static ID3D12CommandAllocator *alloc;
    static ID3D12GraphicsCommandList *list;
    if (!alloc) {
        g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator, (void **)&alloc);
        g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_ID3D12GraphicsCommandList, (void **)&list);
    } else {
        alloc->Reset();
        list->Reset(alloc, nullptr);
    }
    bind_heaps(list);
    fn(list);
    list->Close();
    ID3D12CommandList *lists[] = {list};
    g.queue->ExecuteCommandLists(1, lists);
    wait_idle();
}

void barrier(ID3D12GraphicsCommandList *l, ID3D12Resource *r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after, UINT sub)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = sub;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    l->ResourceBarrier(1, &b);
}

void uav_barrier(ID3D12GraphicsCommandList *l, ID3D12Resource *r)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    l->ResourceBarrier(1, &b);
}

void viewport(ID3D12GraphicsCommandList *l, float x, float y, float w, float h)
{
    D3D12_VIEWPORT vp = {x, y, w, h, 0, 1};
    D3D12_RECT sc = {(LONG)x, (LONG)y, (LONG)(x + w), (LONG)(y + h)};
    l->RSSetViewports(1, &vp);
    l->RSSetScissorRects(1, &sc);
}

void viewport(ID3D12GraphicsCommandList *l, const Target &t) { viewport(l, 0, 0, (float)t.w, (float)t.h); }

QuadArgs quad(float x0, float y0, float x1, float y1, uint32_t rgba, float z, bool flip)
{
    QuadArgs q = {{x0, y0, x1, y1}, {(rgba & 255) / 255.f, ((rgba >> 8) & 255) / 255.f, ((rgba >> 16) & 255) / 255.f, (rgba >> 24) / 255.f}, z, flip ? 1u : 0u, {0, 0}};
    return q;
}

void draw_quad(ID3D12GraphicsCommandList *l, UINT root_param, const QuadArgs &q)
{
    l->SetGraphicsRoot32BitConstants(root_param, 12, &q, 0);
    l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    l->DrawInstanced(4, 1, 0, 0);
}

std::vector<uint32_t> read_texture(ID3D12Resource *tex, D3D12_RESOURCE_STATES state, UINT sub, UINT *w, UINT *h)
{
    auto desc = tex->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size, total;
    g.dev->GetCopyableFootprints(&desc, sub, 1, 0, &fp, &rows, &row_size, &total);
    ID3D12Resource *rb = buffer(total, D3D12_HEAP_TYPE_READBACK);
    immediate([&](ID3D12GraphicsCommandList *l) {
        if (state != D3D12_RESOURCE_STATE_COPY_SOURCE) barrier(l, tex, state, D3D12_RESOURCE_STATE_COPY_SOURCE, sub);
        D3D12_TEXTURE_COPY_LOCATION dst = {rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        dst.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION src = {tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = sub;
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        if (state != D3D12_RESOURCE_STATE_COPY_SOURCE) barrier(l, tex, D3D12_RESOURCE_STATE_COPY_SOURCE, state, sub);
    });
    std::vector<uint32_t> px(fp.Footprint.Width * fp.Footprint.Height);
    uint8_t *p = nullptr;
    D3D12_RANGE range = {0, (SIZE_T)total};
    if (SUCCEEDED(rb->Map(0, &range, (void **)&p))) {
        for (UINT y = 0; y < fp.Footprint.Height; y++)
            memcpy(&px[y * fp.Footprint.Width], p + fp.Offset + y * fp.Footprint.RowPitch, fp.Footprint.Width * 4);
        rb->Unmap(0, nullptr);
    }
    rb->Release();
    if (w) *w = fp.Footprint.Width;
    if (h) *h = fp.Footprint.Height;
    return px;
}

std::vector<uint8_t> read_buffer(ID3D12Resource *buf, D3D12_RESOURCE_STATES state, size_t size)
{
    ID3D12Resource *rb = buffer(size, D3D12_HEAP_TYPE_READBACK);
    immediate([&](ID3D12GraphicsCommandList *l) {
        if (state != D3D12_RESOURCE_STATE_COPY_SOURCE) barrier(l, buf, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        l->CopyBufferRegion(rb, 0, buf, 0, size);
        if (state != D3D12_RESOURCE_STATE_COPY_SOURCE) barrier(l, buf, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
    });
    std::vector<uint8_t> out(size);
    void *p = nullptr;
    D3D12_RANGE range = {0, size};
    if (SUCCEEDED(rb->Map(0, &range, &p))) {
        memcpy(out.data(), p, size);
        rb->Unmap(0, nullptr);
    }
    rb->Release();
    return out;
}

void Checks::check(bool ok, const std::string &what, const std::string &got) { results.push_back({ok || got.empty() ? what : what + " (got " + got + ")", ok}); }

void Checks::equal(uint64_t got, uint64_t want, const std::string &what)
{
    char b[64];
    snprintf(b, sizeof b, "%llu, want %llu", (unsigned long long)got, (unsigned long long)want);
    check(got == want, what, b);
}

std::string Checks::init()
{
    results.clear();
    std::string r = run();
    return r.empty() && results.empty() ? "nothing was checked" : r;
}

void Checks::render(ID3D12GraphicsCommandList *l, const Target &t, float)
{
    UINT n = (UINT)results.size(), cols = 1;
    while (cols * cols < n) cols++;
    UINT rows = (n + cols - 1) / cols;
    for (UINT i = 0; i < n; i++) {
        LONG x = i % cols, y = i / cols, w = t.w / cols, h = t.h / rows, m = 2;
        D3D12_RECT r = {x * w + m, y * h + m, (x + 1) * w - m, (y + 1) * h - m};
        const float ok[4] = {0.1f, 0.6f, 0.25f, 1}, bad[4] = {0.8f, 0.1f, 0.1f, 1};
        l->ClearRenderTargetView(t.rtv, results[i].ok ? ok : bad, 1, &r);
    }
}

std::string Checks::verify()
{
    std::string out;
    for (auto &r : results)
        if (!r.ok) out += (out.empty() ? "" : "; ") + r.what;
    return out;
}
