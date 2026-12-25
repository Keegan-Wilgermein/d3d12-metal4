#include "common.h"
#include <stdio.h>
#include <stdarg.h>

extern const void *const doors_vtables[];
extern const unsigned int doors_vtable_count;

HMODULE doors_self;
static INIT_ONCE init_once = INIT_ONCE_STATIC_INIT;
static NTSTATUS init_status = STATUS_DLL_INIT_FAILED;

/* A line on stderr (Wine passes it to the launching program's log). */
static void note(const char *what, NTSTATUS status)
{
    char line[MAX_PATH + 160], path[MAX_PATH] = {0};
    DWORD written;
    GetModuleFileNameA(doors_self, path, MAX_PATH);
    int n = snprintf(line, sizeof(line), "doors-d3d12: %s %s (status %08lx)\n", path, what, (unsigned long)status);
    if (n <= 0) return;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), line, (DWORD)n, &written, NULL);
    /* A game's stderr often goes nowhere: failures also go to a file in the prefix. */
    if (status)
    {
        HANDLE f = CreateFileA("C:\\users\\Public\\doors-d3d12-errors.txt", FILE_APPEND_DATA, FILE_SHARE_READ, NULL, OPEN_ALWAYS, 0, NULL);
        if (f != INVALID_HANDLE_VALUE)
        {
            WriteFile(f, line, (DWORD)n, &written, NULL);
            CloseHandle(f);
        }
    }
}

static BOOL CALLBACK init(INIT_ONCE *once, void *param, void **context)
{
    struct doors_call c = {0};
    init_status = doors_unixlib_init(doors_self);
    if (init_status)
    {
        note("couldn't load its Unix side, doors_d3d12.so, from beside it", init_status);
        return TRUE;
    }
    c.args[0] = (UINT_PTR)doors_vtables;
    c.args[1] = doors_vtable_count;
    c.args[2] = (UINT_PTR)doors_find_direct_dispatcher();
    c.args[3] = (UINT_PTR)&doors_direct_dispatcher;
    /* The Unix side keeps pointers into this DLL from here on, so it must never be unloaded. */
    HMODULE pinned;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, (const WCHAR *)doors_vtables, &pinned);
    init_status = doors_unix_call(DOORS_INIT, &c);
    if (init_status) note("was refused by doors_d3d12.so (a mismatched build?)", init_status);
    else
    {
        char path[MAX_PATH] = {0};
        GetModuleFileNameA(doors_self, path, MAX_PATH);
        doors_log(1, "%s is running", path);
    }
    return TRUE;
}

BOOL doors_ready(void)
{
    InitOnceExecuteOnce(&init_once, init, NULL, NULL);
    return init_status == STATUS_SUCCESS;
}

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, void *reserved)
{
    if (reason == DLL_PROCESS_ATTACH)
    {
        doors_self = instance;
        DisableThreadLibraryCalls(instance);
    }
    return TRUE;
}

void doors_log(int level, const char *fmt, ...)
{
    char line[512];
    va_list args;
    struct doors_call c = {0};
    va_start(args, fmt);
    vsnprintf(line, sizeof(line), fmt, args);
    va_end(args);
    c.args[0] = (UINT_PTR)line;
    c.args[1] = level;
    doors_unix_call(DOORS_LOG, &c);
}

HRESULT doors_call_hr(unsigned int func, struct doors_call *c)
{
    if (!doors_ready()) return E_FAIL;
    if (doors_unix_call(func, c)) return E_FAIL;
    return (HRESULT)c->ret;
}
