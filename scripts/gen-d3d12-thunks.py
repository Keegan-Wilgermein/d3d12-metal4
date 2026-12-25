#!/usr/bin/env python3
"""Generates both sides of Doors' D3D12 COM layer from llvm-mingw's headers.

The PE side gets one trampoline per method (pe/d3d12/generated/thunks.c): it packs `This` and
the arguments into 64-bit slots and makes a unix call. The Unix side gets the matching table
(crates/doors-d3d12-unix/src/generated.rs): one entry per method, named constants to dispatch
on, and each method's name for the "not implemented" log.

Methods are keyed by the interface that *declares* them (the header's `/*** IFoo methods ***/`
comments), so AddRef, or ID3D12Device::CreateFence, is one entry however many vtables carry it.
Vtable order comes straight from the header, so it can't drift from what games compile against.

Usage: scripts/gen-d3d12-thunks.py [include dir]
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INCLUDE = os.path.expanduser(
    "~/Library/Caches/Doors/build/llvm-mingw/extracted/"
    "llvm-mingw-20261117-ucrt-macos-universal/generic-w64-mingw32/include")

# (header, most-derived vtable implemented). Each object answers QueryInterface for the
# versions it really supports (decided on the Unix side); the vtable carries all of them.
INTERFACES = [
    ("d3d12.h", "ID3D12Device14"),
    ("d3d12.h", "ID3D12CommandQueue1"),
    ("d3d12.h", "ID3D12CommandAllocator"),
    ("d3d12.h", "ID3D12GraphicsCommandList9"),
    ("d3d12.h", "ID3D12Fence1"),
    ("d3d12.h", "ID3D12Resource2"),
    ("d3d12.h", "ID3D12Heap1"),
    ("d3d12.h", "ID3D12DescriptorHeap"),
    ("d3d12.h", "ID3D12RootSignature"),
    ("d3d12.h", "ID3D12PipelineState"),
    ("d3d12.h", "ID3D12QueryHeap"),
    ("d3d12.h", "ID3D12CommandSignature"),
    ("d3d12.h", "ID3D12RootSignatureDeserializer"),
    ("d3d12.h", "ID3D12VersionedRootSignatureDeserializer"),
    ("d3d12.h", "ID3D12PipelineLibrary1"),
    ("d3d12sdklayers.h", "ID3D12Debug5"),
    ("d3dcommon.h", "ID3D10Blob"),
    ("dxgi1_5.h", "IDXGISwapChain4"),
    ("d3d12.h", "ID3D12StateObject"),
    ("d3d12.h", "ID3D12StateObjectProperties2"),
    ("d3d12.h", "ID3D12ShaderCacheSession"),
    ("d3d12.h", "ID3D12DeviceRemovedExtendedDataSettings1"),
]

# Interfaces newer than llvm-mingw's headers, from Microsoft's (DirectX-Headers): what each adds
# to the newest version the headers have. (declaring interface, return type, method, parameters
# after `This`); structs the headers lack are passed as `const void *`.
EXTENDED = {
    "ID3D12Device14": ("ID3D12Device10", [
        ("ID3D12Device11", "void", "CreateSampler2", ["const void *desc", "D3D12_CPU_DESCRIPTOR_HANDLE descriptor"]),
        ("ID3D12Device12", "D3D12_RESOURCE_ALLOCATION_INFO *", "GetResourceAllocationInfo3",
         ["D3D12_RESOURCE_ALLOCATION_INFO *__ret", "UINT visible_mask", "UINT count", "const D3D12_RESOURCE_DESC1 *descs",
          "const UINT32 *castable_counts", "const DXGI_FORMAT *const *castable_formats", "D3D12_RESOURCE_ALLOCATION_INFO1 *infos"]),
        ("ID3D12Device13", "HRESULT", "OpenExistingHeapFromAddress1", ["const void *address", "SIZE_T size", "REFIID riid", "void **heap"]),
        ("ID3D12Device14", "HRESULT", "CreateRootSignatureFromSubobjectInLibrary",
         ["UINT node_mask", "const void *library", "SIZE_T size", "LPCWSTR name", "REFIID riid", "void **root_signature"]),
    ]),
    "ID3D12CommandQueue1": ("ID3D12CommandQueue", [
        ("ID3D12CommandQueue1", "HRESULT", "SetProcessPriority", ["UINT priority"]),
        ("ID3D12CommandQueue1", "HRESULT", "GetProcessPriority", ["UINT *priority"]),
        ("ID3D12CommandQueue1", "HRESULT", "SetGlobalPriority", ["UINT priority"]),
        ("ID3D12CommandQueue1", "HRESULT", "GetGlobalPriority", ["UINT *priority"]),
    ]),
    "ID3D12GraphicsCommandList9": ("ID3D12GraphicsCommandList7", [
        ("ID3D12GraphicsCommandList8", "void", "OMSetFrontAndBackStencilRef", ["UINT front", "UINT back"]),
        ("ID3D12GraphicsCommandList9", "void", "RSSetDepthBias", ["FLOAT bias", "FLOAT clamp", "FLOAT slope_scaled"]),
        ("ID3D12GraphicsCommandList9", "void", "IASetIndexBufferStripCutValue", ["UINT value"]),
    ]),
    "ID3D12StateObjectProperties2": ("ID3D12StateObjectProperties", [
        ("ID3D12StateObjectProperties1", "void *", "GetProgramIdentifier", ["void *__ret", "LPCWSTR name"]),
        ("ID3D12StateObjectProperties2", "HRESULT", "GetGlobalRootSignatureForProgram", ["LPCWSTR name", "REFIID riid", "void **root_signature"]),
        ("ID3D12StateObjectProperties2", "HRESULT", "GetGlobalRootSignatureForShader", ["LPCWSTR name", "REFIID riid", "void **root_signature"]),
    ]),
}

# Their interface IDs.
EXTENDED_IIDS = {
    "ID3D12Device11": "5405c344-d457-444e-b4dd-2366e45aee39",
    "ID3D12Device12": "5af5c532-4c91-4cd0-b541-15a405395fc5",
    "ID3D12Device13": "14eecffc-4df8-40f7-a118-5c816f45695e",
    "ID3D12Device14": "5f6e592d-d895-44c2-8e4a-88ad4926d323",
    "ID3D12GraphicsCommandList8": "ee936ef9-599d-4d28-938e-23c4ad05ce51",
    "ID3D12GraphicsCommandList9": "34ed2808-ffe6-4c2b-b11a-cabd2b0c59e1",
    "ID3D12CommandQueue1": "3a3c3165-0ee7-4b8e-a0af-6356b4c3bbb9",
    "ID3D12StateObjectProperties1": "460caac7-1d24-446a-a184-ca67db494138",
    "ID3D12StateObjectProperties2": "d5e82917-f0f1-44cf-ae5e-ce222dd0b884",
}

# Unix functions before the methods: the hand-written entry points (DOORS_* in doors_unixlib.h).
FIXED = ["probe", "nop", "init", "create_device", "serialize_root_signature",
         "create_root_signature_deserializer", "get_debug_interface", "fence_wait",
         "adapter_info", "create_swapchain", "present_wait", "log"]

# Methods implemented by hand on the PE side (they need Windows objects, like events). The
# vtable points at doors_custom_<Interface>_<Method>; the unix entry still exists for them.
CUSTOM = {
    "ID3D12Fence::SetEventOnCompletion",
    "ID3D12CommandQueue::GetClockCalibration",
    # Windows handles and memory.
    "ID3D12Device::CreateSharedHandle",
    "ID3D12Device::OpenSharedHandle",
    "ID3D12Device::OpenSharedHandleByName",
    "ID3D12Device1::SetEventOnMultipleFenceCompletion",
    "ID3D12Device3::OpenExistingHeapFromAddress",
    "ID3D12Device3::OpenExistingHeapFromFileMapping",
    "ID3D12Device13::OpenExistingHeapFromAddress1",
    # Swapchains: frame-latency semaphores, client-rect sizes, and the PE-side factory and outputs.
    "IDXGISwapChain::Present",
    "IDXGISwapChain1::Present1",
    "IDXGISwapChain::ResizeBuffers",
    "IDXGISwapChain3::ResizeBuffers1",
    "IDXGIObject::GetParent",
    "IDXGISwapChain::GetContainingOutput",
    "IDXGISwapChain2::GetFrameLatencyWaitableObject",
    # Full screen: the window's own style and size.
    "IDXGISwapChain::SetFullscreenState",
    "IDXGISwapChain::GetFullscreenState",
    "IDXGISwapChain::ResizeTarget",
}

MAX_ARGS = 12


def parse_vtbl(text, name):
    m = re.search(r"typedef struct %sVtbl \{(.*?)\} %sVtbl;" % (name, name), text, re.S)
    if not m:
        sys.exit("no %sVtbl in the header" % name)
    body = m.group(1)
    methods = []
    declaring = None
    pos = 0
    # A return type never holds '/', ';' or '(' (so it can't swallow the comments between).
    pattern = re.compile(r"/\*\*\* (\w+) methods \*\*\*/|([^/;()]+?)\(STDMETHODCALLTYPE \*(\w+)\)\(([^;]*?)\);", re.S)
    for mm in pattern.finditer(body, pos):
        if mm.group(1):
            declaring = mm.group(1)
            continue
        ret = " ".join(mm.group(2).split())
        mname = mm.group(3)
        params = [" ".join(p.split()) for p in mm.group(4).split(",")]
        methods.append((declaring, ret, mname, params))
    return methods


def param_name(p):
    # The last identifier, minus array brackets: "const FLOAT color[4]" -> "color".
    return re.sub(r"\[.*\]", "", p).split()[-1].lstrip("*")


def main():
    include = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INCLUDE
    texts = {}
    keys = []          # "Iface::Method", unique, in first-seen order
    key_ret = {}       # key -> C return type
    vtables = []       # (name, [(key, ret, method, params)])
    for header, iface in INTERFACES:
        if header not in texts:
            with open(os.path.join(include, header)) as f:
                texts[header] = f.read()
        base, added = EXTENDED.get(iface, (iface, []))
        methods = parse_vtbl(texts[header], base)
        methods += [(d, ret, name, ["%s *This" % base] + params) for d, ret, name, params in added]
        entries = []
        for declaring, ret, mname, params in methods:
            key = "%s::%s" % (declaring, mname)
            if key not in key_ret:
                keys.append(key)
                key_ret[key] = ret
            entries.append((key, ret, mname, params))
            if len(params) > MAX_ARGS:
                sys.exit("%s has %d arguments; raise MAX_ARGS" % (key, len(params)))
        vtables.append((iface, entries))

    index = {k: len(FIXED) + i for i, k in enumerate(keys)}

    # ---- PE side ----
    c = ["/* Generated by scripts/gen-d3d12-thunks.py from llvm-mingw's headers. Don't edit. */",
         "#include \"../unixlib.h\"",
         "#include <string.h>",
         "#include <d3d12.h>",
         "#include <d3d12sdklayers.h>",
         "#include <dxgi1_6.h>",
         "",
         "#define DOORS_ARG(i, v) do { _Static_assert(sizeof(v) <= 8, \"argument wider than a slot\"); \\",
         "    memcpy(&c.args[i], &(v), sizeof(v)); } while (0)",
         ""]
    for iface, entries in vtables:
        for key, ret, mname, params in entries:
            if key in CUSTOM:
                c.append("%s STDMETHODCALLTYPE doors_custom_%s_%s(%s);" % (ret, iface, mname, ", ".join(params)))
                c.append("")
                continue
            names = [param_name(p) for p in params]
            fn = "doors_%s_%s" % (iface, mname)
            c.append("static %s STDMETHODCALLTYPE %s(%s)" % (ret, fn, ", ".join(params)))
            c.append("{")
            c.append("    struct doors_call c = {0};")
            for i, n in enumerate(names):
                c.append("    DOORS_ARG(%d, %s);" % (i, n))
            c.append("    doors_unix_call(%d, &c); /* %s */" % (index[key], key))
            if ret != "void":
                c.append("    %s r;" % ret)
                c.append("    memcpy(&r, &c.ret, sizeof(r));")
                c.append("    return r;")
            c.append("}")
            c.append("")
        base, added = EXTENDED.get(iface, (iface, []))
        if added:
            c.append("struct %s_vtbl_type" % iface)
            c.append("{")
            c.append("    %sVtbl base;" % base)
            for _, ret, mname, params in added:
                c.append("    %s (STDMETHODCALLTYPE *%s)(%s);" % (ret, mname, ", ".join(["%s *This" % base] + params)))
            c.append("};")
            c.append("static const struct %s_vtbl_type %s_vtbl = {" % (iface, iface))
            c.append("    {")
        else:
            c.append("static const %sVtbl %s_vtbl = {" % (iface, iface))
        for i, (key, ret, mname, params) in enumerate(entries):
            if added and i == len(entries) - len(added):
                c.append("    },")
            prefix = "doors_custom" if key in CUSTOM else "doors"
            c.append("    %s_%s_%s," % (prefix, iface, mname))
        c.append("};")
        c.append("")
    c.append("/* Handed to the Unix side at start-up, which puts these in the objects it creates. */")
    c.append("const void *const doors_vtables[] = {")
    for iface, _ in vtables:
        c.append("    &%s_vtbl," % iface)
    c.append("};")
    c.append("const unsigned int doors_vtable_count = %d;" % len(vtables))
    os.makedirs(os.path.join(ROOT, "pe/d3d12/generated"), exist_ok=True)
    def cname(key):
        return re.sub(r"[^A-Za-z0-9]+", "_", key).upper()
    h = ["/* Generated by scripts/gen-d3d12-thunks.py. Don't edit. Unix function numbers. */",
         "#ifndef DOORS_METHODS_H", "#define DOORS_METHODS_H"]
    for k in keys:
        h.append("#define DOORS_M_%s %d" % (cname(k), index[k]))
    h.append("#endif")
    with open(os.path.join(ROOT, "pe/d3d12/generated/methods.h"), "w") as f:
        f.write("\n".join(h) + "\n")
    with open(os.path.join(ROOT, "pe/d3d12/generated/thunks.c"), "w") as f:
        f.write("\n".join(c) + "\n")

    # ---- Unix side ----
    def const(key):
        return re.sub(r"[^A-Za-z0-9]+", "_", key).upper()

    r = ["// Generated by scripts/gen-d3d12-thunks.py from llvm-mingw's headers. Don't edit.",
         "#![allow(dead_code)]",
         "",
         "/// Unix functions before the methods (hand-written entry points).",
         "pub const FIXED: usize = %d;" % len(FIXED)]
    for i, name in enumerate(FIXED):
        r.append("pub const %s: usize = %d;" % (name.upper(), i))
    r.append("")
    r.append("/// Every COM method, by declaring interface.")
    for k in keys:
        r.append("pub const %s: usize = %d;" % (const(k), index[k]))
    r.append("")
    r.append("pub const COUNT: usize = %d;" % (len(FIXED) + len(keys)))
    r.append("")
    r.append("/// Each method's name, for the log.")
    r.append("pub const NAMES: [&str; COUNT] = [")
    for name in FIXED:
        r.append("    %r," % name)
    for k in keys:
        r.append("    %r," % k)
    r.append("];".replace("'", '"'))
    r[:] = [line.replace("'", '"') if line.startswith("    '") else line for line in r]
    r.append("")
    r.append("/// What an unimplemented method returns: `E_NOTIMPL` for HRESULTs, else zero.")
    r.append("pub const RETURNS_HRESULT: [bool; COUNT] = [")
    r.extend("    false," for _ in FIXED)
    for k in keys:
        r.append("    %s," % ("true" if key_ret[k] == "HRESULT" else "false"))
    r.append("];")
    r.append("")
    r.append("/// Vtables the PE side hands over, by index (`doors_vtables`).")
    for i, (iface, _) in enumerate(vtables):
        r.append("pub const VTBL_%s: usize = %d;" % (iface.upper(), i))
    r.append("pub const VTABLES: usize = %d;" % len(vtables))
    r.append("")
    r.append("/// Interface IDs from the headers, for QueryInterface.")
    guid = re.compile(r"DEFINE_GUID\(IID_(\w+), 0x([0-9a-fA-F]+), 0x([0-9a-fA-F]+), 0x([0-9a-fA-F]+), "
                      r"((?:0x[0-9a-fA-F]+,\s*){7}0x[0-9a-fA-F]+)\);")
    all_text = "\n".join(texts.values())
    for path in ("unknwn.h", "dxgi.h", "dxgi1_2.h", "dxgi1_3.h", "dxgi1_4.h", "dxgi1_5.h", "dxgi1_6.h"):
        try:
            with open(os.path.join(include, path)) as f:
                all_text += f.read()
        except OSError:
            pass
    seen = set()
    for m in guid.finditer(all_text):
        name = m.group(1)
        if name in seen or not (name.startswith("ID3D12") or name.startswith("ID3D10Blob") or name == "IUnknown"
                                or name.startswith("IDXGI")):
            continue
        seen.add(name)
        EXTENDED_IIDS.pop(name, None)  # the headers have caught up
        tail = ", ".join(b.strip() for b in m.group(5).split(","))
        r.append("pub const IID_%s: crate::com::Guid = crate::com::Guid(0x%s, 0x%s, 0x%s, [%s]);"
                 % (name.upper(), m.group(2), m.group(3), m.group(4), tail))
    for name, text in EXTENDED_IIDS.items():
        seen.add(name)
        a, b, d, e, f = text.split("-")
        tail = ", ".join("0x" + (e + f)[i:i + 2] for i in range(0, 16, 2))
        r.append("pub const IID_%s: crate::com::Guid = crate::com::Guid(0x%s, 0x%s, 0x%s, [%s]);" % (name.upper(), a, b, d, tail))
    r.append("")
    r.append("/// Interface names by IID, for the log.")
    r.append("pub const IID_NAMES: &[(crate::com::Guid, &str)] = &[")
    for name in sorted(seen):
        r.append('    (IID_%s, "%s"),' % (name.upper(), name))
    r.append("];")
    r.append("")
    r.append("/// The table Wine's dispatcher indexes.")
    r.append("#[unsafe(no_mangle)]")
    r.append("pub static __wine_unix_call_funcs: [crate::Entry; COUNT] = [")
    for i in range(len(FIXED) + len(keys)):
        r.append("    crate::entry::<%d>," % i)
    r.append("];")
    with open(os.path.join(ROOT, "crates/doors-d3d12-unix/src/generated.rs"), "w") as f:
        f.write("\n".join(r) + "\n")
    print("%d vtables, %d distinct methods" % (len(vtables), len(keys)))


main()
