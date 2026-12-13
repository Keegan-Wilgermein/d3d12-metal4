/* Writes Apple's tessellator lookup tables (metal_irconverter_runtime/ir_tessellator_tables.h,
 * Apache-2.0) to a file, exactly as IRRuntimeLoadTessellatorTables loads them into a buffer.
 * Doors embeds the result as crates/doors-d3d12/src/tessellator_tables.bin:
 *   clang -I/usr/local/include scripts/extract-tessellator-tables.c -o /tmp/tables && /tmp/tables crates/doors-d3d12/src/tessellator_tables.bin */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { void *contents; } buffer_t;
#define IR_INLINE
#define IR_PRIVATE_IMPLEMENTATION
#include <metal_irconverter_runtime/ir_tessellator_tables.h>
int main(int argc, char **argv)
{
    buffer_t b = { malloc(IRRuntimeTessellatorTablesSize()) };
    IRRuntimeLoadTessellatorTables(b);
    FILE *f = fopen(argv[1], "wb");
    fwrite(b.contents, 1, IRRuntimeTessellatorTablesSize(), f);
    fclose(f);
    printf("%llu\n", (unsigned long long)IRRuntimeTessellatorTablesSize());
    return 0;
}
