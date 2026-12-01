#!/bin/bash
# Truly-isolated sm_90 (H100) ptxas UR-clobber reproduction.
#
# Compiles a single self-contained CUDA file (no project headers, no project
# sources, renamed identifiers, no project data types) with ptxas -O3 and
# checks the emitted SASS for the compiler bug signature.
#
# CUDA 12.6, target sm_90. No GPU is required for the SASS check itself.
#
#   ./reproduce.sh                 # compile + SASS check
set -euo pipefail

NVCC="${NVCC:-nvcc}"
ARCH="${CUDA_ARCH:-sm_90}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/isolated_repro.cu"
BIN="${TMPDIR:-/tmp}/isolated_repro.bin"
SASS="${TMPDIR:-/tmp}/isolated_repro.sass"

echo "=== Compiling isolated_repro.cu (single file, no project headers) ==="
"$NVCC" -O3 -std=c++17 -arch="$ARCH" "$SRC" -o "$BIN"

echo
echo "=== ptxas sm_90 UR-clobber SASS check ==="
command -v cuobjdump >/dev/null && cuobjdump -sass "$BIN" > "$SASS"
python3 "$HERE/sass_check.py" "$SASS" reproKernel

echo
echo "Note: a standalone single-file reproducer emits the buggy SASS (ptxas bug),"
echo "but the runtime out-of-bounds read requires the full project's scene +"
echo "warp divergence. See README_isolated_repro.md."
