#!/bin/bash
# Builds the PE side of Doors' D3D12 (ARM64X DLLs: native arm64 plus ARM64EC for x64 games
# under FEX, as Mach9 builds its Direct3D modules) with llvm-mingw, and the Unix side with
# Cargo, into target/d3d12/. LLVM_MINGW overrides the toolchain location.
set -euo pipefail
cd "$(dirname "$0")/.."
TOOLCHAIN="${LLVM_MINGW:-$HOME/Library/Caches/Doors/build/llvm-mingw/extracted/llvm-mingw-20261117-ucrt-macos-universal}"
CC="$TOOLCHAIN/bin/arm64ec-w64-mingw32-clang"
CC64="$TOOLCHAIN/bin/x86_64-w64-mingw32-clang"
OUT=target/d3d12
mkdir -p "$OUT"
FLAGS=(-O2 -Wall -Wno-unknown-pragmas -Wno-sizeof-array-argument -municode -marm64x -Ipe/d3d12)

python3 -I scripts/gen-d3d12-thunks.py "$TOOLCHAIN/generic-w64-mingw32/include"
# The Unix side's D3D12 struct layouts, against mingw's headers, for both PE targets.
"$CC" -fsyntax-only pe/d3d12/layout_check.c
"$CC64" -fsyntax-only pe/d3d12/layout_check.c
cargo build -p doors-d3d12-unix --profile unixlib
cp target/unixlib/libdoors_d3d12_unix.dylib "$OUT/doors_d3d12.so"

# d3d12.dll and dxgi.dll share every object (the vtables and the swapchain's PE methods);
# only their exports differ. Whichever loads first registers its vtables with the Unix side.
SOURCES=(pe/d3d12/common.c pe/d3d12/waiter.c pe/d3d12/fence.c pe/d3d12/sharing.c pe/d3d12/d3d12.c pe/d3d12/dxgi.c pe/d3d12/unixlib.c pe/d3d12/generated/thunks.c)
"$CC" "${FLAGS[@]}" -shared "${SOURCES[@]}" pe/d3d12/d3d12.def -o "$OUT/d3d12.dll" -lntdll -luuid -ldxguid -luser32
"$CC" "${FLAGS[@]}" -shared "${SOURCES[@]}" pe/d3d12/dxgi.def -o "$OUT/dxgi.dll" -lntdll -luuid -ldxguid -luser32
"$CC" "${FLAGS[@]}" -shared pe/d3d12/probe.c pe/d3d12/unixlib.c -o "$OUT/doors_probe.dll" -lntdll
"$CC64" -O2 pe/d3d12/probe_main.c -o "$OUT/doors_probe_test.exe"
cp "$OUT/d3d12.dll" "$OUT/d3d12_doors.dll"
cp "$OUT/dxgi.dll" "$OUT/dxgi_doors.dll"
for t in pe/d3d12/tests/*.c; do
    "$CC64" -O2 -Wall "$t" -o "$OUT/$(basename "${t%.c}").exe" -ld3d12 -ldxguid -luuid
done
echo "built into $OUT"
# --install: give Doors this build (doors_core::d3d12 copies it into prefixes of games that use it).
if [[ "${1:-}" == "--install" ]]; then
    DEST="${DOORS_HOME:-$HOME/Library/Application Support/Doors}/d3d12"
    mkdir -p "$DEST"
    cp "$OUT/d3d12.dll" "$OUT/dxgi.dll" "$OUT/doors_d3d12.so" "$DEST/"
    echo "installed into $DEST"
fi
# The gallery (`doors gallery`) runs against this build of the DLLs.
scripts/build-gallery.sh "${1:-}"
