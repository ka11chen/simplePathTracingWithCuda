#!/bin/bash
# Run script for the isolated reproduction
#
# Runs compute-sanitizer --tool memcheck on both variants.
# Only the efba1c8 project version reproduces the bug.
#
# Run on H100 (CUDA 12.6):
#   ./run.sh

set -euo pipefail

echo "============================================================"
echo "Test 1: repro_minimal_O3 (standalone - does NOT reproduce)"
echo "============================================================"
if compute-sanitizer --tool memcheck ./repro_minimal_O3 2>&1 | grep -q "ERROR SUMMARY: 0 errors"; then
    echo "[PASS] repro_minimal - no errors (expected)"
else
    echo "[INFO] repro_minimal - errors detected (unexpected)"
fi
compute-sanitizer --tool memcheck ./repro_minimal_O3 2>&1 | grep -E "ERROR SUMMARY|Invalid __global__ read" | head -5 || true
