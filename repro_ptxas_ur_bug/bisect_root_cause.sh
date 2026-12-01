#!/usr/bin/env bash
set -euo pipefail

# One-shot root-cause isolation script on H100 (sm_90):
#   1) V_GUARD (cuda-gdb on UNMODIFIED efba1c8 SASS): puts d_lights at the very end
#      of a mapped 2MB GPU VMM page so d_lights+0x64 hits an unmapped guard page,
#      triggering an instant hardware MMU trap in cuda-gdb with live R6, UR8, and
#      all 32 warp lanes' PCs!
#   2) V_PTXO1:          efba1c8 with -Xptxas -O1
#   3) V_NO_UR8_ONLY:    efba1c8 with ONLY d_lightCount[laneId] (keeps v3Unit calls)
#   4) V_NO_NORMAL_ONLY: efba1c8 with ONLY intersectSphereDistance (keeps UR8)
#   5) V_FAST_MATH:      efba1c8 with --use_fast_math (eliminates 0x291f0 & BMOV)
#
# Never modifies src/, build/, or bin/. All GPU runs share ONE single srun allocation.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
ARCH="${CUDA_ARCH:-sm_90}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -arch=$ARCH -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" && ! -f "$REPO_ROOT/build/gpu_scene.o" ]]; then
    echo "ERROR: $REPO_ROOT/build/gpu_scene.o not found; run 'make' in $REPO_ROOT first." >&2
    exit 1
fi

echo "=== Generating temporary source variants in $SCRIPT_DIR ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" <<'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])

efba_render = subprocess.check_output(
    ["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True
)
head_scene = (repo / "src/gpu_scene.cu").read_text()

# 0. Exact efba1c8 gpu_render.cu
(out / ".tmp_gpu_render_efba1c8.cu").write_text(efba_render)

# 1. Guard-page gpu_scene.cu (places d_lights at end of mapped VMM page so +0x60.. is unmapped!)
guard_helper = """#include <cuda.h>

static void *uploadLightsAtGuardPage(const std::vector<GpuLightSource> &h_lights) {
    size_t bytes = h_lights.size() * sizeof(GpuLightSource);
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
    r = cuMemAddressReserve(&va, 2 * gran, gran, 0, 0);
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
    void *d_ptr = (void *)(va + gran - bytes);
    CUDA_CHECK(cudaMemcpy(d_ptr, h_lights.data(), bytes, cudaMemcpyHostToDevice));
    fprintf(stderr, "[GUARD] d_lights=%p bytes=%zu guard_start=%p gran=%zu\\n",
            d_ptr, bytes, (void *)(va + gran), gran);
    return d_ptr;
}
"""

guard_scene = head_scene.replace(
    "GpuScene *gpuUploadScene(",
    guard_helper + "\nGpuScene *gpuUploadScene(",
    1,
)
assert "scene->d_lights = uploadVector(h_lights);" in guard_scene
guard_scene = guard_scene.replace(
    "scene->d_lights = uploadVector(h_lights);",
    "scene->d_lights = uploadLightsAtGuardPage(h_lights);",
    1,
)
guard_scene = guard_scene.replace(
    "    return scene;\n}",
    '    fprintf(stderr, "[GUARD] xyzTable=%p prims=%p objects=%p textures=%p lightCount=%d\\n",\n'
    '            (const void *)scene->view.xyzTable, (const void *)scene->view.prims,\n'
    '            (const void *)scene->view.objects, (const void *)scene->view.textures, lightCount);\n'
    "    return scene;\n}",
    1,
)
guard_scene = guard_scene.replace(
    "    cudaFree(scene->d_lights);\n",
    "    /* d_lights is VMM-mapped for guard page; skip cudaFree */\n",
    1,
)
(out / ".tmp_gpu_scene_guard.cu").write_text(guard_scene)

# 2. V_NO_UR8_ONLY: efba1c8 + ONLY pinnedLightCount (d_lightCount[laneId]), keeping intersectSphereGeom untouched!
no_ur8 = efba_render
old_isl = """__device__ __forceinline__ GpuLightHit intersectSceneLights(const GpuSceneView &scene,
                                                            const GpuRay &ray) {
    GpuLightHit best{false, GPU_INF, GpuVec3{0, 0, 0}, -1};
    const int nLights = scene.lightCount;"""
new_isl = """__device__ __forceinline__ GpuLightHit intersectSceneLights(const GpuSceneView &scene,
                                                            const GpuRay &ray, int nLights) {
    GpuLightHit best{false, GPU_INF, GpuVec3{0, 0, 0}, -1};"""
assert old_isl in no_ur8
no_ur8 = no_ur8.replace(old_isl, new_isl, 1)

old_tp = """__device__ __forceinline__ GpuReal tracePath(const GpuSceneView &scene, const GpuRay &initRay,
                                             Pcg32 &rng, int maxDepth) {"""
new_tp = """__device__ __forceinline__ GpuReal tracePath(const GpuSceneView &scene, const GpuRay &initRay,
                                             Pcg32 &rng, int maxDepth, int nLights) {"""
assert old_tp in no_ur8
no_ur8 = no_ur8.replace(old_tp, new_tp, 1)
assert "GpuLightHit lightHit = intersectSceneLights(scene, curRay);" in no_ur8
no_ur8 = no_ur8.replace(
    "GpuLightHit lightHit = intersectSceneLights(scene, curRay);",
    "GpuLightHit lightHit = intersectSceneLights(scene, curRay, nLights);",
    1,
)
old_k_entry = """    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int s = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= imgW || row >= imgH || s >= batchSpp) return;"""
new_k_entry = """    const unsigned int laneId =
        (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31U;
    const int pinnedLightCount =
        (scene.lightCountPtr != nullptr)
            ? ((const volatile int *)scene.lightCountPtr)[laneId]
            : scene.lightCount;
    const int pinnedMaxDepth = maxDepth + (pinnedLightCount - scene.lightCount);

    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int s = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= imgW || row >= imgH || s >= batchSpp) return;"""
assert old_k_entry in no_ur8
no_ur8 = no_ur8.replace(old_k_entry, new_k_entry, 1)
assert "GpuReal intensityResult = tracePath(scene, initRay, rng, maxDepth);" in no_ur8
no_ur8 = no_ur8.replace(
    "GpuReal intensityResult = tracePath(scene, initRay, rng, maxDepth);",
    "GpuReal intensityResult = tracePath(scene, initRay, rng, pinnedMaxDepth, pinnedLightCount);",
    1,
)
(out / ".tmp_gpu_render_no_ur8.cu").write_text(no_ur8)

# 3. V_NO_NORMAL_ONLY: efba1c8 + ONLY intersectSphereDistance (keeping scene.lightCount in UR8!)
no_norm = efba_render
old_sph = """__device__ __forceinline__ bool intersectSphereGeom(GpuVec3 center, GpuReal radius,
                                                    const GpuRay &ray, GpuReal maxT,
                                                    GpuReal &tOut, GpuVec3 &nOut) {
    GpuVec3 W = v3Sub(ray.start, center);
    GpuReal a = v3Dot(ray.direction, ray.direction);
    if (a <= GPU_EPS) return false;
    GpuReal h = v3Dot(ray.direction, W);
    GpuReal c = v3Dot(W, W) - radius * radius;
    GpuReal disc = h * h - a * c;
    if (disc < (GpuReal)0.0) return false;
    GpuReal sqrtDisc = g_sqrt(disc);
    GpuReal t1, t2;
    if (h == (GpuReal)0.0 && c == (GpuReal)0.0) {
        return false;
    }
    GpuReal q = (h >= (GpuReal)0.0) ? (-h - sqrtDisc) : (-h + sqrtDisc);
    GpuReal r1 = q / a;
    GpuReal r2 = (q != (GpuReal)0.0) ? (c / q) : GPU_INF;
    t1 = g_min(r1, r2);
    t2 = g_max(r1, r2);
    GpuReal t = (t1 > GPU_T_EPS) ? t1 : t2;
    if (t <= GPU_T_EPS || t > maxT) return false;
    GpuVec3 p = v3Add(ray.start, v3Mul(t, ray.direction));
    tOut = t;
    nOut = v3Unit(v3Sub(p, center));
    return true;
}"""
new_sph = """__device__ __forceinline__ bool intersectSphereDistance(GpuVec3 center, GpuReal radius,
                                                        const GpuRay &ray, GpuReal maxT,
                                                        GpuReal &tOut) {
    GpuVec3 W = v3Sub(ray.start, center);
    GpuReal a = v3Dot(ray.direction, ray.direction);
    if (a <= GPU_EPS) return false;
    GpuReal h = v3Dot(ray.direction, W);
    GpuReal c = v3Dot(W, W) - radius * radius;
    GpuReal disc = h * h - a * c;
    if (disc < (GpuReal)0.0) return false;
    GpuReal sqrtDisc = g_sqrt(disc);
    if (h == (GpuReal)0.0 && c == (GpuReal)0.0) {
        return false;
    }
    GpuReal q = (h >= (GpuReal)0.0) ? (-h - sqrtDisc) : (-h + sqrtDisc);
    GpuReal r1 = q / a;
    GpuReal r2 = (q != (GpuReal)0.0) ? (c / q) : GPU_INF;
    GpuReal t1 = g_min(r1, r2);
    GpuReal t2 = g_max(r1, r2);
    GpuReal t = (t1 > GPU_T_EPS) ? t1 : t2;
    if (t <= GPU_T_EPS || t > maxT) return false;
    tOut = t;
    return true;
}

__device__ __forceinline__ bool intersectSphereGeom(GpuVec3 center, GpuReal radius,
                                                    const GpuRay &ray, GpuReal maxT,
                                                    GpuReal &tOut, GpuVec3 &nOut) {
    GpuReal t;
    if (!intersectSphereDistance(center, radius, ray, maxT, t)) return false;
    GpuVec3 p = v3Add(ray.start, v3Mul(t, ray.direction));
    tOut = t;
    nOut = v3Unit(v3Sub(p, center));
    return true;
}"""
assert old_sph in no_norm
no_norm = no_norm.replace(old_sph, new_sph, 1)

old_isl_body = """#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        GpuLightSource ls = lights[i];
        GpuReal t;
        GpuVec3 n;
        if (intersectSphereGeom(ls.center, ls.radius, ray, best.distance, t, n)) {
            if (t <= best.distance) {
                best.collide = true;
                best.distance = t;
                best.normal = n;
                best.lightIdx = i;
            }
        }
    }
    return best;"""
new_isl_body = """#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        GpuLightSource ls = lights[i];
        GpuReal t;
        if (intersectSphereDistance(ls.center, ls.radius, ray, best.distance, t)) {
            if (t <= best.distance) {
                best.collide = true;
                best.distance = t;
                best.lightIdx = i;
            }
        }
    }
    if (best.collide && best.lightIdx >= 0 && best.lightIdx < nLights) {
        GpuVec3 p = v3Add(ray.start, v3Mul(best.distance, ray.direction));
        best.normal = v3Unit(v3Sub(p, lights[best.lightIdx].center));
    }
    return best;"""
assert old_isl_body in no_norm
no_norm = no_norm.replace(old_isl_body, new_isl_body, 1)

old_vis_body = """        GpuVec3 n;
        if (intersectSphereGeom(ls.center, ls.radius, shadowRay, maxT, t, n)) {
            return false;
        }"""
new_vis_body = """        if (intersectSphereDistance(ls.center, ls.radius, shadowRay, maxT, t)) {
            return false;
        }"""
assert old_vis_body in no_norm
no_norm = no_norm.replace(old_vis_body, new_vis_body, 1)
(out / ".tmp_gpu_render_no_normal.cu").write_text(no_norm)

print("Generated all 4 temporary .cu variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

OBJS_NO_RENDER=()
OBJS_NO_RENDER_NO_SCENE=()
for o in "$REPO_ROOT"/build/*.o; do
    bn="$(basename "$o")"
    [[ "$bn" == "gpu_render.o" ]] && continue
    OBJS_NO_RENDER+=("$o")
    [[ "$bn" == "gpu_scene.o" ]] && continue
    OBJS_NO_RENDER_NO_SCENE+=("$o")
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

echo
echo "=== Building all variants on login node ==="
if [[ ! -f "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.o" ]]; then
    nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.o" -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" $BASE_FLAGS
fi
nvcc -o "$SCRIPT_DIR/.tmp_gpu_scene_guard.o" -c "$SCRIPT_DIR/.tmp_gpu_scene_guard.cu" $BASE_FLAGS
nvcc "${OBJS_NO_RENDER_NO_SCENE[@]}" "$SCRIPT_DIR/.tmp_gpu_scene_guard.o" "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.o" \
    -o "$SCRIPT_DIR/.tmp_bin_guard" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_ptxO1.o" -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" $BASE_FLAGS -Xptxas -O1
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_ptxO1.o" \
    -o "$SCRIPT_DIR/.tmp_bin_ptxO1" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_no_ur8.o" -c "$SCRIPT_DIR/.tmp_gpu_render_no_ur8.cu" $BASE_FLAGS
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_no_ur8.o" \
    -o "$SCRIPT_DIR/.tmp_bin_no_ur8" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_no_normal.o" -c "$SCRIPT_DIR/.tmp_gpu_render_no_normal.cu" $BASE_FLAGS
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_no_normal.o" \
    -o "$SCRIPT_DIR/.tmp_bin_no_normal" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_fastmath.o" -c "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu" $BASE_FLAGS --use_fast_math
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_fastmath.o" \
    -o "$SCRIPT_DIR/.tmp_bin_fastmath" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

echo
echo "=== Quick SASS summary of variants (UR8 / BMOV / lightCount loop) ==="
for tag in ptxO1 no_ur8 no_normal fastmath; do
    obj="$SCRIPT_DIR/.tmp_gpu_render_${tag}.o"
    echo "--- SASS $tag ---"
    echo "  UR8 refs: $(cuobjdump -sass "$obj" | grep -c 'UR8' || true), BMOV refs: $(cuobjdump -sass "$obj" | grep -c 'BMOV' || true)"
    cuobjdump -sass "$obj" | grep -nE "c\[0x0\]\[0x288\]|UR8" | head -n 12 || true
done

cd "$REPO_ROOT"

echo
echo "=== Running ALL 5 GPU experiments in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

echo "============================================================"
echo "TEST 1: V_GUARD under cuda-gdb (UNMODIFIED efba1c8 SASS!)"
echo "============================================================"
cuda-gdb -batch \
    -ex "set pagination off" \
    -ex "run --bench --spp 64 --seed 42 --out /tmp/g_out.txt --out-xyz /tmp/g_out.xyz" \
    -ex "info cuda kernels" \
    -ex "info cuda warps" \
    -ex "info cuda lanes" \
    -ex "x/16i \$pc-0x40" \
    -ex "info registers R2 R3 R6 R7 R37 R40 R41 R42 UR4 UR5 UR6 UR7 UR8 UR9 UR10 UR11" \
    -ex "info registers" \
    -ex "quit" \
    "$SD/.tmp_bin_guard" || true

for name in ptxO1 no_ur8 no_normal fastmath; do
    echo
    echo "============================================================"
    echo "TEST: $name (compute-sanitizer --tool memcheck)"
    echo "============================================================"
    if compute-sanitizer --tool memcheck "$SD/.tmp_bin_${name}" --bench --spp 64 --seed 42 \
        --out "/tmp/${name}_out.txt" --out-xyz "/tmp/${name}_out.xyz"; then
        echo "[PASS] $name"
    else
        echo "[FAIL] $name (exit $?)"
    fi
done
' _ "$SCRIPT_DIR"
