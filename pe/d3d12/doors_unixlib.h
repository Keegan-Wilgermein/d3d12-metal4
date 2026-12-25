/* The ABI between Doors' d3d12.dll (PE, ARM64EC) and doors_d3d12.so (Unix, Rust).
 *
 * Each call passes one of these structs by pointer through __wine_unix_call. Both sides share
 * the process's memory, so pointers in them are plain addresses. Layouts must match
 * crates/doors-d3d12-unix/src/lib.rs exactly; append functions, never reorder them. */
#ifndef DOORS_UNIXLIB_H
#define DOORS_UNIXLIB_H

#include <stdint.h>

/* Fixed functions; COM methods follow, numbered by scripts/gen-d3d12-thunks.py (which keeps
 * this list in step with its FIXED). */
enum doors_unix_func
{
    DOORS_PROBE = 0,
    DOORS_NOP = 1,     /* does nothing: measures the crossing */
    DOORS_INIT = 2,    /* args: vtable array, count, Wine's own dispatcher or 0, where to store it if it is */
    DOORS_CREATE_DEVICE = 3,
    DOORS_SERIALIZE_ROOT_SIGNATURE = 4,
    DOORS_CREATE_ROOT_SIGNATURE_DESERIALIZER = 5,
    DOORS_GET_DEBUG_INTERFACE = 6,
    DOORS_FENCE_WAIT = 7,  /* args: fence, value, timeout ms; ret 1 once reached */
    DOORS_ADAPTER_INFO = 8,      /* args: struct doors_adapter_info * */
    DOORS_CREATE_SWAPCHAIN = 9,  /* args: queue, hwnd, DXGI_SWAP_CHAIN_DESC1 *, out */
    DOORS_PRESENT_WAIT = 10,     /* args: swapchain, present number, timeout ms; ret 1 once done */
    DOORS_LOG = 11,              /* args: const char *message, level (0 warn, 1 trace) */
};

/* Every COM method and entry point: `This` (if any) and the arguments, each in a 64-bit slot
 * exactly as the caller passed it, and the return value. */
#define DOORS_MAX_ARGS 12
struct doors_call
{
    uint64_t args[DOORS_MAX_ARGS];
    uint64_t ret;
};

struct doors_probe_params
{
    char *name;        /* out: the Metal device's name */
    uint32_t name_len;
    uint32_t metal4;   /* out: 1 if Metal 4 is supported */
};

/* DOORS_ADAPTER_INFO */
struct doors_adapter_info
{
    uint16_t name[128];          /* the GPU's name, UTF-16 */
    uint64_t memory;             /* bytes the GPU may use (Metal's recommended working set) */
    uint64_t luid;
    uint64_t usage;              /* bytes the device has allocated now */
};

#endif
