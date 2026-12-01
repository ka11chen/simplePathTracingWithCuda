#!/usr/bin/env bash
# Step 4 root-cause isolation (ONE single srun allocation, ~40s):
#   1. Inspect dbg_efba_inloop_sass.txt & dbg_fm_inloop_sass.txt (why they passed on POS!)
#      and dump cuobjdump -elf (.nv.info) for efba1c8, fastmath, ptxO1, ptxO0.
#   2. Exact bit-level proof via CUDA VMM: place scene.d_xyzTable at lo32 = 0x00, 0x04, 0x08, 0x80000000
#      on UNMODIFIED efba1c8 and ptxO1 kernels (ZERO kernel SASS change!).
#   3. Test fm_no_bmov (branchless rayXsegmentIntersection => 0 BMOVs in fastmath) to see if
#      BMOV barrier spilling / depth-13 barrier metadata triggers the BSYNC bug.
#   4. Test -arch=compute_90 (driver JIT) and -arch=sm_80 (Ampere SASS on H100) with d_xyzTable lo32=0x08.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step4_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
ARCH="${CUDA_ARCH:-sm_90}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    if [[ ! -f "$REPO_ROOT/build/gpu_scene.o" ]]; then
        echo "ERROR: $REPO_ROOT/build/gpu_scene.o not found; run 'make' in $REPO_ROOT first." >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 4 temporary source variants ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

def git_show(spec):
    return subprocess.check_output(["git", "-C", str(repo), "show", spec], text=True)

efba_render = git_show("efba1c8:src/gpu_render.cu")
head_scene  = (repo / "src/gpu_scene.cu").read_text()

(out / ".tmp_gpu_render_efba1c8.cu").write_text(efba_render)

# 1. Host-only CUDA VMM allocator for d_xyzTable to control exact lo32(scene.d_xyzTable)!
vmm_helper = """#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>

static void *uploadXyzAtControlledLo32(const std::vector<GpuColorXYZ> &h_xyz) {
    size_t bytes = h_xyz.size() * sizeof(GpuColorXYZ);
    const char *env_hint = getenv("XYZ_HINT");
    const char *env_off  = getenv("XYZ_OFFSET");
    unsigned long long hint = env_hint ? strtoull(env_hint, nullptr, 0) : 0x0000700000000000ULL;
    size_t off = env_off ? (size_t)strtoull(env_off, nullptr, 0) : 0;

    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuInit failed: %d\\n", (int)r); exit(1); }
    CUdevice dev = 0;
    r = cuDeviceGet(&dev, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuDeviceGet failed: %d\\n", (int)r); exit(1); }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    r = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuMemGetAllocationGranularity failed: %d\\n", (int)r); exit(1); }

    CUdeviceptr va = 0;
    r = cuMemAddressReserve(&va, gran, gran, (CUdeviceptr)hint, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuMemAddressReserve failed: %d\\n", (int)r); exit(1); }
    CUmemGenericAllocationHandle handle = 0;
    r = cuMemCreate(&handle, gran, &prop, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuMemCreate failed: %d\\n", (int)r); exit(1); }
    r = cuMemMap(va, gran, 0, handle, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuMemMap failed: %d\\n", (int)r); exit(1); }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cuMemSetAccess(va, gran, &access, 1);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "cuMemSetAccess failed: %d\\n", (int)r); exit(1); }

    void *d_ptr = (void *)(va + off);
    CUDA_CHECK(cudaMemcpy(d_ptr, h_xyz.data(), bytes, cudaMemcpyHostToDevice));
    return d_ptr;
}
"""

assert "scene->d_xyzTable = uploadVector(h_xyz);" in head_scene
assert "cudaFree(scene->d_xyzTable);" in head_scene

vmm_scene = head_scene.replace(
    "GpuScene *gpuUploadScene(",
    vmm_helper + "\nGpuScene *gpuUploadScene(",
    1,
).replace(
    "scene->d_xyzTable = uploadVector(h_xyz);",
    "scene->d_xyzTable = uploadXyzAtControlledLo32(h_xyz);",
    1,
).replace(
    "cudaFree(scene->d_xyzTable);",
    "/* d_xyzTable is VMM-mapped; skip cudaFree */",
    1,
)
old_ret = "    return scene;\n}"
new_ret = """    fprintf(stderr, "[VMM_XYZ] d_xyzTable=%p (lo32=0x%08x signed=%d) d_lights=%p (lo32=0x%08x %s)\\n",
            (void *)scene->d_xyzTable,
            (unsigned int)(uintptr_t)scene->d_xyzTable,
            (int32_t)(uint32_t)(uintptr_t)scene->d_xyzTable,
            (void *)scene->d_lights,
            (unsigned int)(uintptr_t)scene->d_lights,
            ((int32_t)(uint32_t)(uintptr_t)scene->d_lights < 0) ? "NEG" : "POS");
    return scene;
}"""
idx = vmm_scene.rfind(old_ret)
assert idx != -1
vmm_scene = vmm_scene[:idx] + new_ret + vmm_scene[idx + len(old_ret):]
(out / ".tmp_gpu_scene_vmm_xyz.cu").write_text(vmm_scene)

# 2. fm_no_bmov: branchless rayXsegmentIntersection => eliminates all 6 BMOVs in fastmath
old_rxs = """__device__ __forceinline__ bool rayXsegmentIntersection(GpuVec2 O, GpuVec2 A, GpuVec2 B) {
    if ((O.y < A.y) == (O.y < B.y)) return false;
    GpuReal xplust = g_lerpInterval(A.y, B.y, O.y, A.x, B.x);
    return (xplust - O.x) >= (GpuReal)0.0;
}"""

new_rxs = """__device__ __forceinline__ bool rayXsegmentIntersection(GpuVec2 O, GpuVec2 A, GpuVec2 B) {
    bool straddle = (O.y < A.y) != (O.y < B.y);
    GpuReal denom = B.y - A.y;
    bool degen = g_abs(denom) < GPU_EPS;
    GpuReal safeDenom = degen ? (GpuReal)1.0 : denom;
    GpuReal xplust = degen ? A.x : (A.x * (B.y - O.y) + B.x * (O.y - A.y)) / safeDenom;
    return straddle && ((xplust - O.x) >= (GpuReal)0.0);
}"""

assert old_rxs in efba_render
(out / ".tmp_gpu_render_no_bmov.cu").write_text(efba_render.replace(old_rxs, new_rxs, 1))

print("Generated Step 4 temporary .cu variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Inspect Step 3 dbg SASS (why dbg_efba_inloop & dbg_fm_inloop passed on POS!) ==="
for f in dbg_efba_inloop_sass.txt dbg_fm_inloop_sass.txt; do
    if [[ -f "$SCRIPT_DIR/$f" ]]; then
        echo "--- $f: ALL UR8/UR5/BMOV/B9/B11 mentions in renderSamplesKernel ---"
        awk '/Function : _Z19renderSamplesKernel/{in_r=1} /Function : _Z19resolvePixelsKernel/{in_r=0} in_r{print}' "$SCRIPT_DIR/$f" \
            | grep -nE "\bUR(5|8|9|10)\b|\bBMOV\b|BSSY B(9|11)|BSYNC B(9|11)" \
            | grep -v "UMOV UR8" | grep -v "UMOV UR9" | grep -v "DFMA.*UR8" | grep -v "DMUL.*UR8" \
            | head -n 60 || true
    else
        echo "  (not found: $SCRIPT_DIR/$f)"
    fi
done

OBJS_NO_GPU=()
for o in "$REPO_ROOT"/build/*.o; do
    base="$(basename "$o")"
    [[ "$base" == "gpu_render.o" || "$base" == "gpu_scene.o" ]] && continue
    OBJS_NO_GPU+=("$o")
done

NVCC_LINK_FLAGS=()
if command -v sdl2-config >/dev/null 2>&1; then
    for flag in $(sdl2-config --libs); do
        if [[ $flag == -Wl,* ]]; then
            NVCC_LINK_FLAGS+=(-Xlinker "${flag#-Wl,}")
        elif [[ $flag == -pthread ]]; then
            NVCC_LINK_FLAGS+=(-Xcompiler -pthread)
        else
            NVCC_LINK_FLAGS+=("$flag")
        fi
    done
fi

echo ""
echo "=== PART 2: Build Step 4 variants on login node ==="
nvcc -o "$SCRIPT_DIR/.tmp_gpu_scene_vmm_xyz.o" -c "$SCRIPT_DIR/.tmp_gpu_scene_vmm_xyz.cu" -arch=$ARCH $BASE_FLAGS

link_vmm() {
    local name="$1"
    local obj="$2"
    local arch_flag="$3"
    nvcc $arch_flag "${OBJS_NO_GPU[@]}" "$SCRIPT_DIR/.tmp_gpu_scene_vmm_xyz.o" "$obj" \
        -o "$SCRIPT_DIR/.tmp_bin_${name}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
}

nvcc -o "$SCRIPT_DIR/.tmp_r4_efba.o"      -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" -arch=sm_90 $BASE_FLAGS
nvcc -o "$SCRIPT_DIR/.tmp_r4_ptxO1.o"     -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" -arch=sm_90 $BASE_FLAGS -Xptxas -O1
nvcc -o "$SCRIPT_DIR/.tmp_r4_ptxO0.o"     -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" -arch=sm_90 $BASE_FLAGS -Xptxas -O0
nvcc -o "$SCRIPT_DIR/.tmp_r4_fm_nobmov.o" -c "$SCRIPT_DIR/.tmp_gpu_render_no_bmov.cu" -arch=sm_90 $BASE_FLAGS --use_fast_math
nvcc -o "$SCRIPT_DIR/.tmp_r4_compute90.o" -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" -arch=compute_90 $BASE_FLAGS
nvcc -o "$SCRIPT_DIR/.tmp_r4_compute80.o" -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" -arch=compute_80 $BASE_FLAGS

link_vmm "vmm_efba"      "$SCRIPT_DIR/.tmp_r4_efba.o"      "-arch=sm_90"
link_vmm "vmm_ptxO1"     "$SCRIPT_DIR/.tmp_r4_ptxO1.o"     "-arch=sm_90"
link_vmm "vmm_fm_nobmov" "$SCRIPT_DIR/.tmp_r4_fm_nobmov.o" "-arch=sm_90"
link_vmm "vmm_compute90" "$SCRIPT_DIR/.tmp_r4_compute90.o" "-arch=compute_90"
link_vmm "vmm_compute80" "$SCRIPT_DIR/.tmp_r4_compute80.o" "-arch=compute_80"

echo ""
echo "=== PART 3: SASS check of fm_no_bmov + cuobjdump -elf (.nv.info) ==="
echo "--- fm_no_bmov BMOV count & UR5/B11 check ---"
cuobjdump -sass "$SCRIPT_DIR/.tmp_r4_fm_nobmov.o" | grep -c "BMOV" || true
cuobjdump -sass "$SCRIPT_DIR/.tmp_r4_fm_nobmov.o" \
    | grep -nE "c\[0x0\]\[0x288\]|ISETP\.GE\.AND.*UR[0-9]|BSSY B(9|11)|BSYNC B(9|11)|ULDC.*UR(5|8), c\[0x0\]\[0x0\]|ULDC\.64 UR(5|8)" \
    | head -n 30 || true

echo "--- cuobjdump -elf (.nv.info for renderSamplesKernel) ---"
for tag in efba ptxO1 ptxO0 fm_nobmov; do
    echo ">>> .nv.info: $tag <<<"
    cuobjdump -elf "$SCRIPT_DIR/.tmp_r4_${tag}.o" \
        | awk '/\.nv\.info\._Z19renderSamplesKernel/{p=1} p{print} p && /^$/{c++; if(c>2) p=0}' \
        | head -n 80 || true
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 4: Running Step 4 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

run_san() {
    local label="$1"
    local bin="$2"
    local hint="$3"
    local off="$4"
    echo "--- $label (HINT=$hint OFF=$off) ---"
    XYZ_HINT="$hint" XYZ_OFFSET="$off" compute-sanitizer --tool memcheck "$bin" \
        --bench --spp 64 --seed 42 --out /tmp/s4_out.txt --out-xyz /tmp/s4_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
}

echo "============================================================"
echo "TEST 1: Exact bit-level proof on UNMODIFIED efba1c8 (lo32 = 0, 4, 8, 0x80000000)"
echo "============================================================"
run_san "vmm_efba lo32=0x00"       "$SD/.tmp_bin_vmm_efba" "0x0000700000000000" "0"
run_san "vmm_efba lo32=0x04"       "$SD/.tmp_bin_vmm_efba" "0x0000700000000000" "4"
run_san "vmm_efba lo32=0x08"       "$SD/.tmp_bin_vmm_efba" "0x0000700000000000" "8"
run_san "vmm_efba lo32=0x80000000" "$SD/.tmp_bin_vmm_efba" "0x0000700080000000" "0"

echo ""
echo "============================================================"
echo "TEST 2: Exact bit-level proof on UNMODIFIED ptxO1 (lo32 = 4 vs 8)"
echo "============================================================"
run_san "vmm_ptxO1 lo32=0x04"      "$SD/.tmp_bin_vmm_ptxO1" "0x0000700000000000" "4"
run_san "vmm_ptxO1 lo32=0x08"      "$SD/.tmp_bin_vmm_ptxO1" "0x0000700000000000" "8"

echo ""
echo "============================================================"
echo "TEST 3: fm_no_bmov (0 BMOVs in fastmath!)"
echo "============================================================"
run_san "vmm_fm_nobmov"            "$SD/.tmp_bin_vmm_fm_nobmov" "0x0000700000000000" "8"

echo ""
echo "============================================================"
echo "TEST 4: Driver JIT (-arch=compute_90 and -arch=compute_80) with lo32=0x08"
echo "============================================================"
run_san "vmm_compute90 lo32=0x08"  "$SD/.tmp_bin_vmm_compute90" "0x0000700000000000" "8"
run_san "vmm_compute80 lo32=0x08"  "$SD/.tmp_bin_vmm_compute80" "0x0000700000000000" "8"
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
