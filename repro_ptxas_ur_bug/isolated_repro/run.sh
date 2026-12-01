#!/bin/bash
# Run script for the isolated reproduction
#
# To reproduce the bug:
#   1. Build efba1c8_gpu_render.o (see build.sh)
#   2. Link it into the full project and run compute-sanitizer
#
# Run on H100 (CUDA 12.6):
#   ./run.sh

set -euo pipefail

echo "============================================================"
echo "Reproducing the UR clobber bug with efba1c8 gpu_render.cu"
echo "============================================================"
echo ""
echo "To reproduce:"
echo "  1. Copy efba1c8_gpu_render.cu into the project's src/"
echo "  2. Build the full project: make"
echo "  3. Run compute-sanitizer:"
echo "     compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42"
echo ""
echo "Expected: Invalid __global__ read at renderSamplesKernel+0x4660,"
echo "          address d_lights+0x64, thread block (43,97,5)"
echo ""
