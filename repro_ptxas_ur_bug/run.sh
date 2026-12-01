#!/usr/bin/env bash
set -euo pipefail

ARCH="${CUDA_ARCH:-sm_90}"
NVCC="${NVCC:-nvcc}"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

echo "=== Building repro variants for ${ARCH} ==="
$NVCC -O3 -lineinfo -std=c++17 -arch="$ARCH" repro.cu -o repro_O3
$NVCC -O3 -Xptxas -O2 -lineinfo -std=c++17 -arch="$ARCH" repro.cu -o repro_ptxO2
$NVCC -O3 -Xptxas -O0 -lineinfo -std=c++17 -arch="$ARCH" repro.cu -o repro_ptxO0
$NVCC -O3 -DUSE_FIX -lineinfo -std=c++17 -arch="$ARCH" repro.cu -o repro_fixed

echo
echo "=== Checking SASS UR + loop bound + epilogue ULDC in repro_O3 ==="
cuobjdump -sass repro_O3 | grep -nE "ULDC|ISETP.*UR|MOV R[0-9]+, UR|BSYNC|BSSY" | head -n 60 || true

run_check() {
    local bin="$1"
    echo
    echo "=== compute-sanitizer --tool memcheck ./${bin} ==="
    if $SRUN compute-sanitizer --tool memcheck "./${bin}"; then
        echo "[PASS] ${bin}"
    else
        echo "[FAIL] ${bin} (exit $?)"
    fi
}

run_check repro_O3
run_check repro_ptxO2
run_check repro_ptxO0
run_check repro_fixed
