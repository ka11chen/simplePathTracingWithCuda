#!/bin/bash
# Build script for the isolated reproduction
#
# Two variants are built:
#   1. repro_minimal  - standalone CUDA file (does NOT reproduce - ptxas assigns
#                       separate UR registers, no clobber)
#   2. efba1c8 project - full project code with efba1c8 gpu_render.cu (REPRODUCES)
#
# Run on H100 (CUDA 12.6):
#   ./build.sh
#   ./run.sh

set -euo pipefail

ARCH="${CUDA_ARCH:-sm_90}"
NVCC="${NVCC:-nvcc}"

echo "=== Building repro_minimal.cu (standalone - does NOT reproduce) ==="
$NVCC -O3 -lineinfo -std=c++17 -arch="$ARCH" repro_minimal.cu -o repro_minimal_O3 2>&1

echo ""
echo "=== SASS UR register check (repro_minimal) ==="
cuobjdump -sass repro_minimal_O3 2>&1 | grep -nE "ULDC UR[0-9].*c\[0x0\]|ISETP.*UR[0-9]" | head -20 || true

echo ""
echo "=== Note: repro_minimal does NOT reproduce the bug ==="
echo "   ptxas assigns lightCount and xyzTable pointer to different UR registers"
echo "   without the full kernel's register pressure."
