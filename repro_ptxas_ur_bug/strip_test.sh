#!/bin/bash
# Progressive stripping test on nano5 H100
# Tests efba1c8 gpu_render.cu with various functions stubbed out

set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
module load gcc/12.5.0

REPO="/work/u3663160/pp26/simplePathTracingWithCuda"
STUB_SCRIPT="/home/u3663160/opencode/nvtest/robust_stub.py"

# Function to stub a function body in gpu_render.cu
stub_func() {
    local func_name="$1"
    local ret_stub="$2"
    python3 "$STUB_SCRIPT" "$REPO/src/gpu_render.cu" "$func_name" "$ret_stub"
}

# Restore fixed gpu_render.cu
restore_fixed() {
    cd "$REPO"
    git checkout src/gpu_render.cu > /dev/null 2>&1
    make -s 2>&1 | tail -1
}

# Test a variant: build and run memcheck 3x
test_variant() {
    local vname="$1"
    echo ""
    echo "=========================================="
    echo "Testing variant: $vname"
    echo "=========================================="
    
    cd "$REPO"
    if ! make -s 2>&1 | tail -1; then
        echo "RESULT: $vname -> BUILD FAILED"
        return
    fi
    
    local errors=0
    local runs_with_errors=0
    for run in 1 2 3; do
        set +e
        result=$(compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42 2>&1 | grep -c "Invalid __global__ read")
        set -e
        if [ "$result" -gt 0 ]; then
            runs_with_errors=$((runs_with_errors + 1))
            errors=$((errors + result))
        fi
    done
    
    if [ "$runs_with_errors" -gt 0 ]; then
        echo "RESULT: $vname -> BUG REPRODUCES ($runs_with_errors/3 runs with errors, $errors total)"
    else
        echo "RESULT: $vname -> BUG GONE (0/3 runs with errors)"
    fi
}

echo "=== Progressive Stripping Test on nano5 H100 ==="
echo ""

# Restore fixed code first
restore_fixed

# Baseline: efba1c8 code
echo "Setting up efba1c8 baseline..."
cd "$REPO"
git show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make -s 2>&1 | tail -1
test_variant "v0_baseline_efba1c8"

# Cumulative stubbing
echo ""
echo "Stubbing sampleSSS..."
stub_func "sampleSSS" "return nextSimFail();"
test_variant "v1_no_sampleSSS"

echo ""
echo "Stubbing evalCustomRealLut..."
stub_func "evalCustomRealLut" "return (GpuReal)0.0;"
test_variant "v2_no_custom_lut"

echo ""
echo "Stubbing evalCustomComplexLut..."
stub_func "evalCustomComplexLut" "return GpuComplex{0, 0};"
test_variant "v3_no_custom_complex_lut"

echo ""
echo "Stubbing evalTableRefr..."
stub_func "evalTableRefr" "return GpuComplex{0, 0};"
test_variant "v4_no_table_refr"

echo ""
echo "Stubbing samplePhaseDirection..."
stub_func "samplePhaseDirection" "return GpuVec3{0, 0, 1};"
test_variant "v5_no_phase_direction"

echo ""
echo "Stubbing devBlackbody..."
stub_func "devBlackbody" "return 0.0;"
test_variant "v6_no_blackbody"

echo ""
echo "Stubbing evalBaseColor..."
stub_func "evalBaseColor" "return (GpuReal)0.8;"
test_variant "v7_no_basecolor"

echo ""
echo "Stubbing evalSigmaS..."
stub_func "evalSigmaS" "return (GpuReal)0.2;"
test_variant "v8_no_sigmas"

echo ""
echo "=========================================="
echo "Restoring fixed gpu_render.cu..."
restore_fixed
echo "Done."
