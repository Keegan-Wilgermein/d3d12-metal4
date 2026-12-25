/* doors_gallery.exe [--check] [--sm5] [--scene NAME] [--only NAME[,NAME...]]
 *
 * Without --check: a window showing every scene as a tile (green border: its pixels came out as
 * expected; red: they didn't; grey: the device reports the feature missing; magenta: it failed
 * to set up). Click a tile to see it large with what it tests; click again or Esc for the grid;
 * Left/Right step through scenes; Space pauses; R re-runs the checks.
 * With --check: runs the checks and exits; the exit code is the number of failures.
 * --sm5 compiles the vertex, pixel and compute shaders it can as shader model 5 bytecode (DXBC)
 * with d3dcompiler_47 instead of DXC, and lists those it couldn't (they stay DXIL).
 * Results go to stdout and to results.txt beside the program. */
#include "gallery.h"
#include <algorithm>
#include <cmath>
#include <cstring>

bool init_dxc();

enum Status { UNCHECKED, OK, FAIL, UNSUPPORTED, ERRORED };
static const char *status_name[] = {"unchecked", "ok", "FAIL", "unsupported", "error"};
static const uint32_t status_color[] = {COL(90, 120, 200), COL(40, 200, 90), COL(230, 50, 50), COL(120, 120, 120), COL(220, 60, 220)};

struct Entry {
    Scene *scene;
    Status status = UNCHECKED;
    std::string detail;
    bool ready = false;
    /* tile target, and its SRV for the compositor */
    Target tile = {};
    View tile_srv = {};
    ID3D12Resource *label = nullptr;
    View label_srv = {};
};
static std::vector<Entry> entries;
static FILE *results;

static void say(const char *fmt, ...)
{
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fflush(stdout);
    if (results) {
        fputs(buf, results);
        fflush(results);
    }
}

static HMODULE load_beside(const char *name)
{
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, name);
    return LoadLibraryA(path);
}

static bool init_device()
{
    /* Doors' DLLs beside the program (as `doors gallery` installs them), else the system's. */
    HMODULE d3d12 = load_beside("d3d12_doors.dll");
    HMODULE dxgi = load_beside("dxgi_doors.dll");
    if (!d3d12) d3d12 = LoadLibraryA("d3d12.dll");
    if (!dxgi) dxgi = LoadLibraryA("dxgi.dll");
    g.d3d12 = d3d12;
    auto create_device = (PFN_D3D12_CREATE_DEVICE)GetProcAddress(d3d12, "D3D12CreateDevice");
    auto create_factory = (HRESULT(WINAPI *)(UINT, REFIID, void **))GetProcAddress(dxgi, "CreateDXGIFactory2");
    if (!create_device || !create_factory) return false;
    if (FAILED(create_factory(0, IID_IDXGIFactory4, (void **)&g.factory))) return false;
    g.factory->EnumAdapters1(0, &g.adapter);
    if (FAILED(create_device(g.adapter, D3D_FEATURE_LEVEL_12_0, IID_ID3D12Device, (void **)&g.dev))) return false;
    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    g.dev->CreateCommandQueue(&qd, IID_ID3D12CommandQueue, (void **)&g.queue);
    auto heap = [](D3D12_DESCRIPTOR_HEAP_TYPE t, UINT n, bool visible, ID3D12DescriptorHeap **out) {
        D3D12_DESCRIPTOR_HEAP_DESC d = {t, n, visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE};
        g.dev->CreateDescriptorHeap(&d, IID_ID3D12DescriptorHeap, (void **)out);
    };
    heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8192, true, &g.views);
    heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1024, false, &g.cpu_views);
    heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 256, true, &g.samplers);
    heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1024, false, &g.rtvs);
    heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 256, false, &g.dsvs);
    g.view_inc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g.sampler_inc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    g.rtv_inc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    g.dsv_inc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, (void **)&g.fence);
    g.event = CreateEventW(NULL, FALSE, FALSE, NULL);
    return true;
}

/* A colour + depth target of w x h; colour left in `state`. */
static Target make_target(UINT w, UINT h, D3D12_RESOURCE_STATES state)
{
    Target t = {};
    t.w = w;
    t.h = h;
    D3D12_CLEAR_VALUE cc = {COLOR_FORMAT, {0, 0, 0, 1}};
    t.color = texture(tex_desc(COLOR_FORMAT, w, h, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), state, &cc);
    D3D12_CLEAR_VALUE dc = {DEPTH_FORMAT};
    dc.DepthStencil.Depth = 1;
    t.depth = texture(tex_desc(DXGI_FORMAT_R32G8X24_TYPELESS, w, h, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
                      D3D12_RESOURCE_STATE_DEPTH_WRITE, &dc);
    t.rtv = alloc_rtv();
    g.dev->CreateRenderTargetView(t.color, nullptr, t.rtv);
    t.dsv = alloc_dsv();
    D3D12_DEPTH_STENCIL_VIEW_DESC dd = {DEPTH_FORMAT, D3D12_DSV_DIMENSION_TEXTURE2D};
    g.dev->CreateDepthStencilView(t.depth, &dd, t.dsv);
    return t;
}

static void free_target(Target &t)
{
    if (t.color) t.color->Release();
    if (t.depth) t.depth->Release();
    t.color = t.depth = nullptr;
}

/* Clears `t` and records the scene into it. */
static void record_scene(ID3D12GraphicsCommandList *l, Entry &e, const Target &t, float time)
{
    float black[4] = {0, 0, 0, 1};
    l->ClearRenderTargetView(t.rtv, black, 0, nullptr);
    l->ClearDepthStencilView(t.dsv, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 1, 0, 0, nullptr);
    bind_heaps(l);
    l->OMSetRenderTargets(1, &t.rtv, FALSE, &t.dsv);
    viewport(l, t);
    e.scene->render(l, t, time);
}

static bool close_enough(uint32_t a, uint32_t b, int tol)
{
    for (int i = 0; i < 32; i += 8)
        if (abs((int)((a >> i) & 255) - (int)((b >> i) & 255)) > tol) return false;
    return true;
}

static std::string hex(uint32_t c)
{
    char b[32];
    snprintf(b, sizeof b, "(%u,%u,%u,%u)", c & 255, (c >> 8) & 255, (c >> 16) & 255, c >> 24);
    return b;
}

static void check(Entry &e)
{
    if (!e.ready) return;
    Target t = make_target(256, 256, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!t.color || !t.depth) {
        e.status = ERRORED;
        e.detail = "couldn't make a target";
        return;
    }
    g.error.clear();
    immediate([&](ID3D12GraphicsCommandList *l) { record_scene(l, e, t, 0); });
    UINT w, h;
    auto px = read_texture(t.color, D3D12_RESOURCE_STATE_RENDER_TARGET, 0, &w, &h);
    std::string bad;
    auto probes = e.scene->probes();
    for (auto &p : probes) {
        UINT x = std::min<UINT>((UINT)(p.x * w), w - 1), y = std::min<UINT>((UINT)(p.y * h), h - 1);
        uint32_t got = px[y * w + x];
        if (!close_enough(got, p.rgba, p.tol))
            bad += std::string(bad.empty() ? "" : "; ") + p.what + ": got " + hex(got) + ", want " + hex(p.rgba);
    }
    std::string v = e.scene->verify();
    if (!v.empty()) bad += std::string(bad.empty() ? "" : "; ") + v;
    if (!bad.empty()) {
        e.status = FAIL;
        e.detail = bad;
    } else if (size_t n = e.scene->checked()) {
        e.status = OK;
        e.detail = std::to_string(n) + " check(s) passed";
    } else if (probes.empty() && v.empty()) {
        e.status = OK;
        e.detail = "ran (nothing to compare)";
    } else {
        e.status = OK;
        e.detail = std::to_string(probes.size()) + " pixel check(s) passed";
    }
    free_target(t);
}

static int group_rank(const char *g)
{
    const char *order[] = {"basics", "output merger", "resources", "shaders", "compute", "advanced"};
    for (int i = 0; i < 6; i++)
        if (!strcmp(g, order[i])) return i;
    return 6;
}

static void init_scenes(const std::vector<std::string> &only)
{
    std::vector<Scene *> list = scenes();
    std::stable_sort(list.begin(), list.end(), [](Scene *a, Scene *b) { return group_rank(a->group) < group_rank(b->group); });
    for (Scene *s : list) {
        if (!only.empty() && std::find(only.begin(), only.end(), s->name) == only.end()) continue;
        Entry e;
        e.scene = s;
        g.error.clear();
        std::string r = s->init();
        if (r.empty()) {
            e.ready = true;
        } else if (r.rfind("unsupported", 0) == 0) {
            e.status = UNSUPPORTED;
            e.detail = r.substr(r.find(':') == std::string::npos ? r.size() : r.find(':') + 2);
        } else {
            e.status = ERRORED;
            e.detail = r + (g.error.empty() ? "" : ": " + g.error);
        }
        /* Checked straight away: a shader that crashes Metal's compiler (it happens) then only
         * spoils the scenes after it, and they come out marked. */
        if (e.ready) check(e);
        say("%-12s %-24s %s\n", status_name[e.status], e.scene->name, e.detail.c_str());
        entries.push_back(e);
    }
}

static void run_checks()
{
    int counts[5] = {};
    for (auto &e : entries) {
        if (e.ready) check(e);
        counts[e.status]++;
        say("%-12s %-24s %s\n", status_name[e.status], e.scene->name, e.detail.c_str());
    }
    say("summary: %d ok, %d FAIL, %d unsupported, %d error\n", counts[OK], counts[FAIL], counts[UNSUPPORTED], counts[ERRORED]);
}

/* ---- the window ---- */

static const char *COMPOSITE = R"HLSL(
#define RS "RootConstants(num32BitConstants=8, b1), DescriptorTable(SRV(t0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
struct Rect { float4 rect; float4 color; };
ConstantBuffer<Rect> R : register(b1);
Texture2D tex : register(t0);
SamplerState s : register(s0);
VOut vs(uint id : SV_VertexID)
{
    float2 c = float2(id & 1, id >> 1);
    VOut o;
    o.pos = float4(lerp(R.rect.xy, R.rect.zw, c), 0, 1);
    o.uv = c;
    o.color = R.color;
    return o;
}
float4 ps(VOut i) : SV_Target { return i.color.a < 0 ? float4(tex.Sample(s, i.uv).rgb, 1) : i.color; }
)HLSL";

static HWND hwnd;
static IDXGISwapChain3 *swapchain;
static ID3D12Resource *back[2];
static D3D12_CPU_DESCRIPTOR_HANDLE back_rtv[2];
static UINT client_w = 1440, client_h = 900;
static bool resized, paused, rerun, snap;
static float snapshot_at = -1; /* --snapshot N: save the window after N seconds */
static int single = -1;      /* scene shown large, or -1 for the grid */
static Target big = {};      /* the single view's target */
static View big_srv;
static ID3D12Resource *big_label;
static View big_label_srv;
static int big_label_for = -2;
static std::vector<RECT> tile_rects;

static LRESULT CALLBACK wndproc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg) {
    case WM_SIZE:
        resized = true;
        break;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE) single = -1;
        if (wp == VK_SPACE) paused = !paused;
        if (wp == 'R') rerun = true;
        if (wp == 'S') snap = true;
        if (!entries.empty() && (wp == VK_RIGHT || wp == VK_LEFT)) {
            int n = (int)entries.size();
            single = ((single < 0 ? 0 : single) + (wp == VK_RIGHT ? 1 : n - 1)) % n;
        }
        return 0;
    case WM_LBUTTONDOWN: {
        if (single >= 0) {
            single = -1;
            return 0;
        }
        POINT p = {(short)LOWORD(lp), (short)HIWORD(lp)};
        for (size_t i = 0; i < tile_rects.size(); i++)
            if (PtInRect(&tile_rects[i], p)) single = (int)i;
        return 0;
    }
    }
    return DefWindowProcW(h, msg, wp, lp);
}

/* The window's pixels (RGBA8) as snapshot.bmp beside the program. */
static void save_snapshot(ID3D12Resource *buf)
{
    UINT w, h;
    auto px = read_texture(buf, D3D12_RESOURCE_STATE_PRESENT, 0, &w, &h);
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, "snapshot.bmp");
    FILE *f = fopen(path, "wb");
    if (!f) return;
    BITMAPFILEHEADER fh = {0x4d42, (DWORD)(54 + w * h * 4), 0, 0, 54};
    BITMAPINFOHEADER ih = {sizeof ih, (LONG)w, -(LONG)h, 1, 32, BI_RGB};
    fwrite(&fh, sizeof fh, 1, f);
    fwrite(&ih, sizeof ih, 1, f);
    for (auto p : px) {
        uint32_t bgra = (p & 0xff00ff00) | ((p & 255) << 16) | ((p >> 16) & 255);
        fwrite(&bgra, 4, 1, f);
    }
    fclose(f);
    say("saved %s (%ux%u)\n", path, w, h);
}

/* Text drawn with GDI into a BGRA texture. */
static ID3D12Resource *make_label(const std::string &title, const std::string &body, UINT w, UINT h, uint32_t accent)
{
    BITMAPINFO bi = {};
    bi.bmiHeader = {sizeof(BITMAPINFOHEADER), (LONG)w, -(LONG)h, 1, 32, BI_RGB};
    void *bits = nullptr;
    HDC dc = CreateCompatibleDC(NULL);
    HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, NULL, 0);
    HGDIOBJ old = SelectObject(dc, bmp);
    RECT all = {0, 0, (LONG)w, (LONG)h};
    HBRUSH bg = CreateSolidBrush(RGB(24, 24, 28) & 0xffffff);
    FillRect(dc, &all, bg);
    DeleteObject(bg);
    SetBkMode(dc, TRANSPARENT);
    int title_px = h >= 80 ? 20 : 14;
    HFONT bold = CreateFontA(title_px, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Tahoma");
    HFONT plain = CreateFontA(title_px - 2, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Tahoma");
    SelectObject(dc, bold);
    SetTextColor(dc, RGB(235, 235, 240) & 0xffffff);
    RECT r = {6, 2, (LONG)w - 6, (LONG)h};
    DrawTextA(dc, title.c_str(), -1, &r, DT_LEFT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS);
    SelectObject(dc, plain);
    /* GDI wants 0x00BBGGRR; the accent is R,G,B bytes. */
    SetTextColor(dc, (accent & 255) | (((accent >> 8) & 255) << 8) | (((accent >> 16) & 255) << 16));
    r.top += title_px + 2;
    DrawTextA(dc, body.c_str(), -1, &r, DT_LEFT | DT_TOP | DT_WORDBREAK | DT_END_ELLIPSIS);
    GdiFlush();
    std::vector<uint32_t> px((uint32_t *)bits, (uint32_t *)bits + w * h);
    for (auto &p : px) p |= 0xff000000;
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteObject(bold);
    DeleteObject(plain);
    DeleteDC(dc);
    ID3D12Resource *t = texture(tex_desc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h), D3D12_RESOURCE_STATE_COPY_DEST);
    upload_texture(t, 0, px.data(), w * 4, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return t;
}

static void make_tile_labels()
{
    for (auto &e : entries) {
        if (e.label) {
            wait_idle();
            e.label->Release();
        }
        std::string body = std::string(status_name[e.status]) + (e.detail.empty() ? "" : ": " + e.detail);
        e.label = make_label(e.scene->name, body, 256, 44, status_color[e.status]);
        if (!e.label_srv.cpu.ptr) e.label_srv = alloc_view();
        srv_2d(e.label, e.label_srv);
    }
    big_label_for = -2;
}

static void make_swapchain_views()
{
    for (int i = 0; i < 2; i++) {
        swapchain->GetBuffer(i, IID_ID3D12Resource, (void **)&back[i]);
        if (!back_rtv[i].ptr) back_rtv[i] = alloc_rtv();
        g.dev->CreateRenderTargetView(back[i], nullptr, back_rtv[i]);
    }
}

static int run_window(int start_scene)
{
    WNDCLASSW wc = {0, wndproc, 0, 0, GetModuleHandleW(NULL), NULL, LoadCursorW(NULL, (LPCWSTR)IDC_ARROW), NULL, NULL, L"doors_gallery"};
    RegisterClassW(&wc);
    RECT wr = {0, 0, (LONG)client_w, (LONG)client_h};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);
    hwnd = CreateWindowExW(0, L"doors_gallery", L"Doors D3D12 gallery", WS_OVERLAPPEDWINDOW | WS_VISIBLE, 60, 60,
                           wr.right - wr.left, wr.bottom - wr.top, NULL, NULL, wc.hInstance, NULL);
    DXGI_SWAP_CHAIN_DESC1 sd = {};
    sd.Format = COLOR_FORMAT;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    IDXGISwapChain1 *sc1 = nullptr;
    if (FAILED(g.factory->CreateSwapChainForHwnd(g.queue, hwnd, &sd, nullptr, nullptr, &sc1))) {
        say("error: couldn't make a swapchain\n");
        return 1;
    }
    sc1->QueryInterface(IID_IDXGISwapChain3, (void **)&swapchain);
    make_swapchain_views();
    single = start_scene;

    ID3D12RootSignature *rs = root_signature(COMPOSITE);
    auto pd = pso_desc(rs, compile(COMPOSITE, "vs", "vs_6_0"), compile(COMPOSITE, "ps", "ps_6_0"));
    ID3D12PipelineState *pso = graphics_pso(pd);
    if (!pso) {
        say("error: compositor: %s\n", g.error.c_str());
        return 1;
    }
    for (auto &e : entries) {
        if (!e.ready) continue;
        e.tile = make_target(256, 256, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        e.tile_srv = alloc_view();
        srv_2d(e.tile.color, e.tile_srv);
    }
    make_tile_labels();

    ID3D12CommandAllocator *alloc;
    ID3D12GraphicsCommandList *l;
    g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator, (void **)&alloc);
    g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_ID3D12GraphicsCommandList, (void **)&l);
    l->Close();
    LARGE_INTEGER freq, start, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&start);
    float time = 0;
    MSG msg;
    for (;;) {
        while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) return 0;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (rerun) {
            rerun = false;
            wait_idle();
            say("re-running checks\n");
            run_checks();
            make_tile_labels();
        }
        if (resized) {
            resized = false;
            RECT cr;
            GetClientRect(hwnd, &cr);
            if (cr.right > 0 && cr.bottom > 0) {
                wait_idle();
                for (auto &b : back) b->Release();
                client_w = cr.right;
                client_h = cr.bottom;
                swapchain->ResizeBuffers(2, client_w, client_h, COLOR_FORMAT, 0);
                make_swapchain_views();
            }
        }
        QueryPerformanceCounter(&now);
        float dt = (float)(now.QuadPart - start.QuadPart) / freq.QuadPart;
        start = now;
        if (!paused) time += dt;

        /* The single view's target and description follow the window and the scene. */
        UINT label_h = 110;
        UINT side = (UINT)std::max(64, (int)std::min(client_w - 40, client_h - label_h - 30));
        if (single >= 0 && entries[single].ready && (big.w != side)) {
            wait_idle();
            free_target(big);
            big = make_target(side, side, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            if (!big_srv.cpu.ptr) big_srv = alloc_view();
            srv_2d(big.color, big_srv);
        }
        if (single >= 0 && big_label_for != single) {
            wait_idle();
            if (big_label) big_label->Release();
            Entry &e = entries[single];
            std::string body = std::string(e.scene->group) + " - " + e.scene->tests + "\n" + status_name[e.status] +
                               (e.detail.empty() ? "" : ": " + e.detail);
            big_label = make_label(e.scene->name, body, side, label_h, status_color[e.status]);
            if (!big_label_srv.cpu.ptr) big_label_srv = alloc_view();
            srv_2d(big_label, big_label_srv);
            big_label_for = single;
        }

        alloc->Reset();
        l->Reset(alloc, nullptr);
        bind_heaps(l);
        auto scene_pass = [&](Entry &e, Target &t) {
            barrier(l, t.color, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            record_scene(l, e, t, time);
            barrier(l, t.color, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        };
        if (single >= 0) {
            if (entries[single].ready) scene_pass(entries[single], big);
        } else {
            for (auto &e : entries)
                if (e.ready) scene_pass(e, e.tile);
        }

        UINT bi = swapchain->GetCurrentBackBufferIndex();
        barrier(l, back[bi], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float bg[4] = {0.06f, 0.06f, 0.07f, 1};
        l->ClearRenderTargetView(back_rtv[bi], bg, 0, nullptr);
        l->OMSetRenderTargets(1, &back_rtv[bi], FALSE, nullptr);
        viewport(l, 0, 0, (float)client_w, (float)client_h);
        bind_heaps(l);
        l->SetPipelineState(pso);
        l->SetGraphicsRootSignature(rs);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        auto rect = [&](float x, float y, float w, float h, uint32_t rgba, const View *tex) {
            float c[8] = {x / client_w * 2 - 1, 1 - y / client_h * 2, (x + w) / client_w * 2 - 1, 1 - (y + h) / client_h * 2,
                          (rgba & 255) / 255.f, ((rgba >> 8) & 255) / 255.f, ((rgba >> 16) & 255) / 255.f, tex ? -1.f : 1.f};
            l->SetGraphicsRoot32BitConstants(0, 8, c, 0);
            if (tex) l->SetGraphicsRootDescriptorTable(1, tex->gpu);
            l->DrawInstanced(4, 1, 0, 0);
        };
        if (single >= 0) {
            Entry &e = entries[single];
            float x = (client_w - side) / 2.f, y = 10;
            rect(x - 3, y - 3, side + 6.f, side + 6.f, status_color[e.status], nullptr);
            if (e.ready) rect(x, y, (float)side, (float)side, 0, &big_srv);
            rect(x, y + side + 8, (float)side, (float)label_h, 0, &big_label_srv);
        } else {
            /* Tiles as large as fit: tile + 44-px label per cell. */
            int n = (int)entries.size();
            float best = 0;
            int cols = 1;
            for (int c = 1; c <= n; c++) {
                int rows = (n + c - 1) / c;
                float s = std::min((client_w - 8.f) / c - 8, (client_h - 8.f) / rows - 8 - 44 * 0.75f);
                if (s > best) best = s, cols = c;
            }
            float s = best, lh = 44 * std::min(1.f, s / 256);
            tile_rects.assign(n, RECT{});
            for (int i = 0; i < n; i++) {
                Entry &e = entries[i];
                float x = 8 + (i % cols) * (s + 8), y = 8 + (i / cols) * (s + lh + 8);
                rect(x - 2, y - 2, s + 4, s + 4, status_color[e.status], nullptr);
                if (e.ready) rect(x, y, s, s, 0, &e.tile_srv);
                rect(x, y + s + 2, s, lh, 0, &e.label_srv);
                tile_rects[i] = {(LONG)x, (LONG)y, (LONG)(x + s), (LONG)(y + s + lh)};
            }
        }
        barrier(l, back[bi], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        l->Close();
        ID3D12CommandList *lists[] = {l};
        g.queue->ExecuteCommandLists(1, lists);
        wait_idle();
        if (snap || (snapshot_at >= 0 && time >= snapshot_at)) {
            save_snapshot(back[bi]);
            snap = false;
            snapshot_at = -1;
        }
        swapchain->Present(1, 0);
    }
}

int main(int argc, char **argv)
{
    bool check_only = false;
    std::string start;
    std::vector<std::string> only;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--check")) check_only = true;
        else if (!strcmp(argv[i], "--sm5")) sm5_only = true;
        else if (!strcmp(argv[i], "--scene") && i + 1 < argc) start = argv[++i];
        else if (!strcmp(argv[i], "--snapshot") && i + 1 < argc) snapshot_at = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
            std::string list = argv[++i];
            size_t p;
            while ((p = list.find(',')) != std::string::npos) only.push_back(list.substr(0, p)), list.erase(0, p + 1);
            only.push_back(list);
        }
    }
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    strcpy(strrchr(path, '\\') + 1, "results.txt");
    results = fopen(path, "w");
    if (!init_dxc()) {
        say("error: dxcompiler.dll didn't load\n");
        return 1;
    }
    if (!init_device()) {
        say("error: no D3D12 device\n");
        return 1;
    }
    DXGI_ADAPTER_DESC1 ad;
    g.adapter->GetDesc1(&ad);
    say("adapter: %ls\n", ad.Description);
    init_scenes(only);
    int counts[5] = {};
    for (auto &e : entries) counts[e.status]++;
    say("summary: %d ok, %d FAIL, %d unsupported, %d error\n", counts[OK], counts[FAIL], counts[UNSUPPORTED], counts[ERRORED]);
    if (sm5_only) {
        say("shader model 5: %zu shaders, %zu left as DXIL\n", sm5_compiled.size(), sm5_fell_back.size());
        for (auto &m : sm5_fell_back) say("  %s\n", m.substr(0, m.find('\n')).c_str());
    }
    int failures = 0;
    for (auto &e : entries) failures += e.status == FAIL || e.status == ERRORED;
    if (check_only) {
        if (results) fclose(results);
        fflush(stdout);
        ExitProcess(failures);
    }
    int first = -1;
    for (size_t i = 0; i < entries.size(); i++)
        if (entries[i].scene->name == start) first = (int)i;
    int r = run_window(first);
    if (results) fclose(results);
    ExitProcess(r);
}
