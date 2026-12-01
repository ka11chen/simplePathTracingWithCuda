#!/usr/bin/env bash
# Step 3 root-cause isolation:
# 1. Capture LIVE hardware values of i, nLights (UR5/UR8), __activemask(), tid, bid
#    via pure global memory (g_dbg) with ZERO printf/CALL so UR5/UR8 stays allocated.
# 2. Test whether ASLR sign of (int32_t)scene.d_xyzTable explains intermittent crashes
#    and whether no_norm_isl truly fixes the bug even when lo32(d_xyzTable) > 0.
# All GPU runs execute inside ONE single srun allocation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step3_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
ARCH="${CUDA_ARCH:-sm_90}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -arch=$ARCH -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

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
    echo "=== Toolchain / Environment ==="
    nvcc --version
    echo ""
fi

echo "=== Generating Step 3 temporary source variants ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

def git_show(spec):
    return subprocess.check_output(["git", "-C", str(repo), "show", spec], text=True)

efba_render = git_show("efba1c8:src/gpu_render.cu")
head_scene  = (repo / "src/gpu_scene.cu").read_text()

(out / ".tmp_gpu_render_efba1c8.cu").write_text(efba_render)

# Host-only pointer logger in HEAD's gpu_scene.cu (matches build/*.o and src/gpu_scene.cuh;
# does NOT modify gpu_render.cu SASS at all)
old_ret = "    return scene;\n}"
new_ret = """    fprintf(stderr, "[HOST_PTRS] d_lights=%p (lo32=0x%08x %s) d_xyzTable=%p (lo32=0x%08x %s)\\n",
            (void *)scene->d_lights,
            (unsigned int)(uintptr_t)scene->d_lights,
            ((int32_t)(uint32_t)(uintptr_t)scene->d_lights < 0) ? "NEG" : "POS",
            (void *)scene->d_xyzTable,
            (unsigned int)(uintptr_t)scene->d_xyzTable,
            ((int32_t)(uint32_t)(uintptr_t)scene->d_xyzTable < 0) ? "NEG" : "POS");
    return scene;
}"""
idx = head_scene.rfind(old_ret)
assert idx != -1, "Could not find return scene; in src/gpu_scene.cu"
scene_log = "#include <stdint.h>\n" + head_scene[:idx] + new_ret + head_scene[idx + len(old_ret):]
(out / ".tmp_gpu_scene_log.cu").write_text(scene_log)

# Helper to inject g_dbg symbol + host dump into efba_render
dbg_decl = """static __device__ unsigned int g_dbg[32];

__device__ __forceinline__ GpuLightHit intersectSceneLights"""

host_sync = """        launchSamples(sess, spp);
        CUDA_CHECK(cudaDeviceSynchronize());"""

host_dump = """        {
            unsigned int zeros[32] = {0};
            CUDA_CHECK(cudaMemcpyToSymbol(g_dbg, zeros, sizeof(zeros)));
        }
        launchSamples(sess, spp);
        CUDA_CHECK(cudaDeviceSynchronize());
        {
            unsigned int h_dbg[32] = {0};
            CUDA_CHECK(cudaMemcpyFromSymbol(h_dbg, g_dbg, sizeof(h_dbg)));
            fprintf(stderr,
                    "[HOST_BUF] d_accumX=%p d_accumY=%p d_accumZ=%p d_counts=%p\\n",
                    (void *)sess->d_accumX, (void *)sess->d_accumY,
                    (void *)sess->d_accumZ, (void *)sess->d_counts);
            fprintf(stderr,
                    "[G_DBG_OOB] hit=%u total=%u i=%u nLights=0x%08x (%d) mask=0x%08x tid=(%u,%u,%u) bid=(%u,%u,%u)\\n",
                    h_dbg[0], h_dbg[11], h_dbg[1], h_dbg[2], (int)h_dbg[2],
                    h_dbg[3], h_dbg[4], h_dbg[5], h_dbg[6], h_dbg[7], h_dbg[8], h_dbg[9]);
            fprintf(stderr,
                    "[G_DBG_ITER] hit=%u total=%u iters=%u nLights=0x%08x (%d) mask=0x%08x tid=(%u,%u,%u) bid=(%u,%u,%u)\\n",
                    h_dbg[16], h_dbg[27], h_dbg[17], h_dbg[18], (int)h_dbg[18],
                    h_dbg[19], h_dbg[20], h_dbg[21], h_dbg[22], h_dbg[23], h_dbg[24], h_dbg[25]);
        }"""

# Variant 1: dbg_inloop (ONLY in-loop if (i >= 4) trap; zero post-loop reads)
old_loop_body = """#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        GpuLightSource ls = lights[i];"""

new_loop_inloop = """#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        if (i >= 4) {
            atomicAdd(&g_dbg[11], 1u);
            if (atomicCAS(&g_dbg[0], 0u, 1u) == 0u) {
                g_dbg[1] = (unsigned int)i;
                g_dbg[2] = (unsigned int)nLights;
                g_dbg[3] = __activemask();
                g_dbg[4] = threadIdx.x;
                g_dbg[5] = threadIdx.y;
                g_dbg[6] = threadIdx.z;
                g_dbg[7] = blockIdx.x;
                g_dbg[8] = blockIdx.y;
                g_dbg[9] = blockIdx.z;
            }
            break;
        }
        GpuLightSource ls = lights[i];"""

assert "__device__ __forceinline__ GpuLightHit intersectSceneLights" in efba_render
assert old_loop_body in efba_render
assert host_sync in efba_render

r_inloop = efba_render.replace(
    "__device__ __forceinline__ GpuLightHit intersectSceneLights", dbg_decl, 1
).replace(old_loop_body, new_loop_inloop, 1).replace(host_sync, host_dump, 1)
(out / ".tmp_gpu_render_dbg_inloop.cu").write_text(r_inloop)

# Variant 2: dbg_iters (in-loop i>=4 trap + post-loop iters!=4 trap to catch negative UR8!)
old_isl_full = """#pragma unroll 1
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

new_isl_iters = """    int iters = 0;
#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        iters++;
        if (i >= 4) {
            atomicAdd(&g_dbg[11], 1u);
            if (atomicCAS(&g_dbg[0], 0u, 1u) == 0u) {
                g_dbg[1] = (unsigned int)i;
                g_dbg[2] = (unsigned int)nLights;
                g_dbg[3] = __activemask();
                g_dbg[4] = threadIdx.x;
                g_dbg[5] = threadIdx.y;
                g_dbg[6] = threadIdx.z;
                g_dbg[7] = blockIdx.x;
                g_dbg[8] = blockIdx.y;
                g_dbg[9] = blockIdx.z;
            }
            break;
        }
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
    if (iters != 4) {
        atomicAdd(&g_dbg[27], 1u);
        if (atomicCAS(&g_dbg[16], 0u, 1u) == 0u) {
            g_dbg[17] = (unsigned int)iters;
            g_dbg[18] = (unsigned int)nLights;
            g_dbg[19] = __activemask();
            g_dbg[20] = threadIdx.x;
            g_dbg[21] = threadIdx.y;
            g_dbg[22] = threadIdx.z;
            g_dbg[23] = blockIdx.x;
            g_dbg[24] = blockIdx.y;
            g_dbg[25] = blockIdx.z;
        }
    }
    return best;"""

assert old_isl_full in efba_render
r_iters = efba_render.replace(
    "__device__ __forceinline__ GpuLightHit intersectSceneLights", dbg_decl, 1
).replace(old_isl_full, new_isl_iters, 1).replace(host_sync, host_dump, 1)
(out / ".tmp_gpu_render_dbg_iters.cu").write_text(r_iters)

# Variant 3 & 4: exact intersectSphereDistance from isolate_step2.sh, with and without post-loop UR8 read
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

new_isl_with_post = """#pragma unroll 1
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

new_isl_nopost = """#pragma unroll 1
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
    if (best.collide && best.lightIdx >= 0) {
        GpuVec3 p = v3Add(ray.start, v3Mul(best.distance, ray.direction));
        best.normal = v3Unit(v3Sub(p, lights[best.lightIdx].center));
    }
    return best;"""

assert old_sph in efba_render
r_nni = efba_render.replace(old_sph, new_sph, 1).replace(old_isl_full, new_isl_with_post, 1)
(out / ".tmp_gpu_render_nni.cu").write_text(r_nni)

r_nni_nopost = efba_render.replace(old_sph, new_sph, 1).replace(old_isl_full, new_isl_nopost, 1)
(out / ".tmp_gpu_render_nni_nopost.cu").write_text(r_nni_nopost)

print("Generated all Step 3 temporary .cu variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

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
echo "=== Building Step 3 variants on login node ==="
nvcc -o "$SCRIPT_DIR/.tmp_gpu_scene_log.o" -c "$SCRIPT_DIR/.tmp_gpu_scene_log.cu" $BASE_FLAGS

build_v() {
    local name="$1"
    local cu="$2"
    local extra="$3"
    nvcc -o "$SCRIPT_DIR/.tmp_r_${name}.o" -c "$cu" $BASE_FLAGS $extra
    nvcc "${OBJS_NO_GPU[@]}" "$SCRIPT_DIR/.tmp_gpu_scene_log.o" \
         "$SCRIPT_DIR/.tmp_r_${name}.o" -o "$SCRIPT_DIR/.tmp_bin_${name}" \
         "${NVCC_LINK_FLAGS[@]}" -lm -lpthread
}

build_v "dbg_fm_inloop"   "$SCRIPT_DIR/.tmp_gpu_render_dbg_inloop.cu" "--use_fast_math"
build_v "dbg_efba_inloop" "$SCRIPT_DIR/.tmp_gpu_render_dbg_inloop.cu" ""
build_v "dbg_efba_iters"  "$SCRIPT_DIR/.tmp_gpu_render_dbg_iters.cu"  ""
build_v "log_efba"        "$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu"    ""
build_v "log_nni"         "$SCRIPT_DIR/.tmp_gpu_render_nni.cu"        ""
build_v "log_nni_nopost"  "$SCRIPT_DIR/.tmp_gpu_render_nni_nopost.cu" ""

echo ""
echo "=== SASS check: verify lightCount UR & epilogue reuse in dbg variants ==="
for v in dbg_fm_inloop dbg_efba_inloop dbg_efba_iters log_nni_nopost; do
    echo "--- SASS check: $v ---"
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r_${v}.o" \
        | grep -nE "c\[0x0\]\[0x288\]|c\[0x0\]\[0x2f8\]|ISETP\.GE\.(AND|OR).*UR[0-9]|BSSY B(9|11)|BSYNC B(9|11)|ULDC.*UR(5|8), c\[0x0\]\[0x0\]" \
        | head -n 30 || true
done

cuobjdump -sass "$SCRIPT_DIR/.tmp_r_dbg_fm_inloop.o"   > "$SCRIPT_DIR/dbg_fm_inloop_sass.txt"
cuobjdump -sass "$SCRIPT_DIR/.tmp_r_dbg_efba_inloop.o" > "$SCRIPT_DIR/dbg_efba_inloop_sass.txt"

cd "$REPO_ROOT"

echo ""
echo "=== Running Step 3 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

echo "--- GPU / Driver Info ---"
nvidia-smi --query-gpu=name,driver_version --format=csv

echo ""
echo "============================================================"
echo "TEST 1: dbg_fm_inloop (3x native + 1x compute-sanitizer)"
echo "============================================================"
for i in 1 2 3; do
    echo "--- dbg_fm_inloop native run $i ---"
    "$SD/.tmp_bin_dbg_fm_inloop" --bench --spp 64 --seed 42 \
        --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz || echo "[EXIT $?]"
done
echo "--- dbg_fm_inloop compute-sanitizer ---"
compute-sanitizer --tool memcheck "$SD/.tmp_bin_dbg_fm_inloop" --bench --spp 64 --seed 42 \
    --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz || echo "[EXIT $?]"

echo ""
echo "============================================================"
echo "TEST 2: dbg_efba_inloop (8x native + 2x compute-sanitizer)"
echo "============================================================"
for i in 1 2 3 4 5 6 7 8; do
    echo "--- dbg_efba_inloop native run $i ---"
    "$SD/.tmp_bin_dbg_efba_inloop" --bench --spp 64 --seed 42 \
        --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz || echo "[EXIT $?]"
done
for i in 1 2; do
    echo "--- dbg_efba_inloop compute-sanitizer run $i ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_bin_dbg_efba_inloop" --bench --spp 64 --seed 42 \
        --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz || echo "[EXIT $?]"
done

echo ""
echo "============================================================"
echo "TEST 3: dbg_efba_iters (8x native — catches BOTH i>=4 AND iters==1)"
echo "============================================================"
for i in 1 2 3 4 5 6 7 8; do
    echo "--- dbg_efba_iters native run $i ---"
    "$SD/.tmp_bin_dbg_efba_iters" --bench --spp 64 --seed 42 \
        --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz || echo "[EXIT $?]"
done

echo ""
echo "============================================================"
echo "TEST 4: ASLR correlation on unmodified kernels (compute-sanitizer)"
echo "============================================================"
for v in log_efba log_nni log_nni_nopost; do
    for i in 1 2 3 4; do
        echo "--- $v compute-sanitizer run $i ---"
        compute-sanitizer --tool memcheck "$SD/.tmp_bin_${v}" --bench --spp 64 --seed 42 \
            --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz 2>&1 \
            | grep -E "HOST_PTRS|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
            | head -n 25 || true
    done
done

if [[ -x "$SD/.tmp_bin_guard" ]]; then
    echo ""
    echo "============================================================"
    echo "TEST 5: Existing .tmp_bin_guard (4x native)"
    echo "============================================================"
    for i in 1 2 3 4; do
        echo "--- guard native run $i ---"
        "$SD/.tmp_bin_guard" --bench --spp 64 --seed 42 \
            --out /tmp/s3_out.txt --out-xyz /tmp/s3_out.xyz || echo "[GUARD_EXIT $?]"
    done
fi
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
