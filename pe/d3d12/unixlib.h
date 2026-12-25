#ifndef DOORS_PE_UNIXLIB_H
#define DOORS_PE_UNIXLIB_H
#define WIN32_NO_STATUS
#include <windows.h>
#undef WIN32_NO_STATUS
#include <ntstatus.h>
#include <winternl.h>
#include "doors_unixlib.h"

NTSTATUS doors_unixlib_init(HMODULE self);
/* What the emulator's wrapper of Wine's dispatcher jumps to, for DOORS_INIT to check, and where
 * DOORS_INIT stores it to make every later call use it. */
void *doors_find_direct_dispatcher(void);
extern void *doors_direct_dispatcher;
NTSTATUS doors_unix_call(enum doors_unix_func func, void *params);
#endif
