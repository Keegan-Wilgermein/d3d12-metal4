#!/bin/bash
# Builds the D3D12 gallery (pe/gallery, an arm64 Windows program) into target/d3d12/gallery, beside
# Doors' D3D12 DLLs and DXC (which compiles the scenes' shaders at startup). Run
# scripts/build-d3d12-pe.sh first. --install copies it to <doors home>/d3d12/gallery, where
# `doors gallery` and Doors.app run it.
set -euo pipefail
cd "$(dirname "$0")/.."
TOOLCHAIN="${LLVM_MINGW:-$HOME/Library/Caches/Doors/build/llvm-mingw/extracted/llvm-mingw-20261117-ucrt-macos-universal}"
DXC="${DXC_DIR:-$HOME/Library/Caches/Doors/build/dxc/extracted}"
OUT=target/d3d12/gallery
mkdir -p "$OUT"
"$TOOLCHAIN/bin/aarch64-w64-mingw32-clang++" -std=c++20 -O2 -Wall -Wno-unused-function -fms-extensions -static \
    -I "$DXC/inc" pe/gallery/*.cpp -o "$OUT/doors_gallery.exe" -ld3d12 -ldxgi -luuid -ldxguid -lgdi32 -luser32
cp "$DXC/bin/arm64/dxcompiler.dll" "$DXC/bin/arm64/dxil.dll" "$OUT/"
cp target/d3d12/d3d12_doors.dll target/d3d12/dxgi_doors.dll target/d3d12/doors_d3d12.so "$OUT/"
echo "built $OUT/doors_gallery.exe"
if [[ "${1:-}" == "--install" ]]; then
    DEST="${DOORS_HOME:-$HOME/Library/Application Support/Doors}/d3d12/gallery"
    mkdir -p "$DEST"
    cp "$OUT"/* "$DEST/"
    echo "installed into $DEST"
fi
