#!/usr/bin/env bash
set -euo pipefail

# Compiles the pre-fix gpu_render.cu (commit efba1c8) into /tmp without modifying
# the working tree, then dumps:
#   1) The intersectSceneLights loop tail right after 0x4de0 (MOV R21, UR8)
#   2) Every instruction referencing UR8 across renderSamplesKernel
# This shows the exact SASS pattern that clobbered UR8 so we can build a tiny
# guaranteed reproducer.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP_CU="/tmp/gpu_render_efba1c8.cu"
TMP_O="/tmp/gpu_render_efba1c8.o"
OUT_TXT="$(dirname "$0")/ur8_analysis.txt"

git -C "$REPO_ROOT" show efba1c8:src/gpu_render.cu > "$TMP_CU"
nvcc -o "$TMP_O" -c "$TMP_CU" -O3 -lineinfo -std=c++17 -arch="${CUDA_ARCH:-sm_90}" \
    -DDOUBLE_AS_REAL -I"$REPO_ROOT/src" -I"$REPO_ROOT/include"

{
    echo "=== Loop tail around 0x4dc0..0x4e80 ==="
    cuobjdump -sass "$TMP_O" | sed -n '/\/\*4dc0\*\//,/\/\*4e80\*\//p'
    echo
    echo "=== All instructions referencing UR8 ==="
    cuobjdump -sass "$TMP_O" | grep -n "UR8"
} > "$OUT_TXT"

echo "Wrote $OUT_TXT ($(wc -l < "$OUT_TXT") lines)"
