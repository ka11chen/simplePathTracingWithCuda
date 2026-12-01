#!/bin/bash
# Build and test pressure-scaling variants
# Tests how much register pressure triggers the UR clobber bug
#
# Usage: ./pressure_test.sh
#   Builds variants with PRESSURE_N = 0, 4, 8, 12, 16, 20, 24
#   Runs each under compute-sanitizer --tool memcheck

set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
module load gcc/12.5.0

SRC="repro_pressure.cu"
ARCH="sm_90"

echo "============================================"
echo "Pressure scaling test for UR clobber bug"
echo "============================================"
echo ""

for N in 0 4 8 12 16 20 24; do
    OUT="repro_pressure_N${N}"
    echo "=== Building PRESSURE_N=$N ==="
    nvcc -O3 -lineinfo -std=c++17 -arch="$ARCH" -DPRESSURE_N=$N "$SRC" -o "$OUT" 2>&1 | head -5
    
    if [ ! -f "$OUT" ]; then
        echo "  BUILD FAILED"
        continue
    fi
    
    echo "=== memcheck PRESSURE_N=$N ==="
    # Run 3 times (bug is intermittent)
    errors_total=0
    runs_with_errors=0
    for run in 1 2 3; do
        result=$(compute-sanitizer --tool memcheck "./$OUT" 2>&1 | grep -c "Invalid __global__ read" || true)
        if [ "$result" -gt 0 ]; then
            runs_with_errors=$((runs_with_errors + 1))
            errors_total=$((errors_total + result))
        fi
    done
    
    if [ "$runs_with_errors" -gt 0 ]; then
        echo "  RESULT: BUG REPRODUCES ($runs_with_errors/3 runs, $errors_total errors)"
    else
        echo "  RESULT: BUG GONE (0/3 runs)"
    fi
    echo ""
done

echo "============================================"
echo "Done. Check results above for pressure threshold."
echo "============================================"
