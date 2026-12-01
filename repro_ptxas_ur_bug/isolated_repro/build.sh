#!/bin/bash
# Build script for the isolated reproduction
#
# Builds efba1c8 gpu_render.cu standalone device file.
# To reproduce the bug, link this object into the full project build.
#
# Run on H100 (CUDA 12.6):
#   ./build.sh
#   ./run.sh

set -euo pipefail

ARCH="${CUDA_ARCH:-sm_90}"
NVCC="${NVCC:-nvcc}"

echo "=== Building efba1c8_gpu_render.cu ==="
$NVCC -O3 -lineinfo -std=c++17 -arch="$ARCH" -c efba1c8_gpu_render.cu -o efba1c8_gpu_render.o 2>&1

echo ""
echo "=== SASS UR register check ==="
cuobjdump -sass efba1c8_gpu_render.o 2>&1 | grep -nE "ULDC UR[0-9].*c\[0x0\]|ISETP.*UR[0-9]" | head -20 || true

echo ""
echo "=== Note ==="
echo "   efba1c8_gpu_render.o reproduces the bug when linked into the full project."
echo "   UR8 holds lightCount across tracePath loop and is clobbered by epilogue."
