#!/bin/bash
# Progressive stripping test part 2 - strip core functions
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
module load gcc/12.5.0

REPO="/work/u3663160/pp26/simplePathTracingWithCuda"
STUB_SCRIPT="/home/u3663160/opencode/nvtest/robust_stub.py"

stub_func() {
    local func_name="$1"
    local ret_stub="$2"
    python3 "$STUB_SCRIPT" "$REPO/src/gpu_render.cu" "$func_name" "$ret_stub"
}

restore_fixed() {
    cd "$REPO"
    git checkout src/gpu_render.cu > /dev/null 2>&1
    make -s 2>&1 | tail -1
}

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

echo "=== Progressive Stripping Part 2: Core Functions ==="
echo ""

# Restore fixed code first
restore_fixed

# Start from efba1c8 baseline
cd "$REPO"
git show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make -s 2>&1 | tail -1
test_variant "v0_baseline"

# Stub sampleNEE (called from tracePath)
echo ""
echo "Stubbing sampleNEE..."
stub_func "sampleNEE" "return (GpuReal)0.0;"
test_variant "v1_no_sampleNEE"

# Restore and try stubbing evalBSDF
restore_fixed
cd "$REPO"
git show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make -s 2>&1 | tail -1

echo ""
echo "Stubbing evalBSDF..."
stub_func "evalBSDF" "return (GpuReal)0.0;"
test_variant "v2_no_evalBSDF"

# Restore and try stubbing evalPBSDF
restore_fixed
cd "$REPO"
git show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make -s 2>&1 | tail -1

echo ""
echo "Stubbing evalPBSDF..."
stub_func "evalPBSDF" "return (GpuReal)0.0;"
test_variant "v3_no_evalPBSDF"

# Restore and try stubbing evalPNEE
restore_fixed
cd "$REPO"
git show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make -s 2>&1 | tail -1

echo ""
echo "Stubbing evalPNEE..."
stub_func "evalPNEE" "return (GpuReal)0.0;"
test_variant "v4_no_evalPNEE"

# Restore fixed code
restore_fixed
echo ""
echo "Done. Fixed code restored."
