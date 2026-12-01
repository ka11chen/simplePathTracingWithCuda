#!/usr/bin/env bash
set -euo pipefail

# Step 2 isolation (1 single srun allocation, ~15s):
#   1) Dump full SASS of already-built fastmath (FAIL), ptxO1 (FAIL), no_normal (PASS)
#      for exact local diffing against efba1c8_sass.txt (FAIL).
#   2) Split no_normal (PASS) into:
#        - no_normal_isl_only: remove v3Unit ONLY in intersectSceneLights
#        - no_normal_vis_only: remove v3Unit ONLY in visibilityTest
#   3) Build printf_probe (both -O3 and -O3 --use_fast_math) that prints the exact
#      live value of `i` and `nLights` (from UR) when `i >= 4` — works without ptrace!

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
ARCH="${CUDA_ARCH:-sm_90}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -arch=$ARCH -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" && ! -f "$REPO_ROOT/build/gpu_scene.o" ]]; then
    echo "ERROR: $REPO_ROOT/build/gpu_scene.o not found; run 'make' in $REPO_ROOT first." >&2
    exit 1
fi

echo "=== Generating Step 2 temporary variants ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" <<'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(
    ["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True
)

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

old_vis_body = """        GpuVec3 n;
        if (intersectSphereGeom(ls.center, ls.radius, shadowRay, maxT, t, n)) {
            return false;
        }"""

new_vis_body = """        if (intersectSphereDistance(ls.center, ls.radius, shadowRay, maxT, t)) {
            return false;
        }"""

assert old_sph in efba and old_isl_body in efba and old_vis_body in efba

# 1. no_normal_isl_only
v_isl = efba.replace(old_sph, new_sph, 1).replace(old_isl_body, new_isl_body, 1)
(out / ".tmp_gpu_render_no_norm_isl.cu").write_text(v_isl)

# 2. no_normal_vis_only
v_vis = efba.replace(old_sph, new_sph, 1).replace(old_vis_body, new_vis_body, 1)
(out / ".tmp_gpu_render_no_norm_vis.cu").write_text(v_vis)

# 3. printf_probe: prints live `i` and `nLights` (from UR) if i >= 4!
old_loop_line = """    for (int i = 0; i < nLights; i++) {
        GpuLightSource ls = lights[i];"""
new_loop_line = """    for (int i = 0; i < nLights; i++) {
        if (i >= 4) {
            printf("OOB_TRAP blk=(%u,%u,%u) thr=(%u,%u,%u) i=%d nLights=%d (0x%08x)\\n",
                   blockIdx.x, blockIdx.y, blockIdx.z,
                   threadIdx.x, threadIdx.y, threadIdx.z,
                   i, nLights, (unsigned int)nLights);
            break;
        }
        GpuLightSource ls = lights[i];"""
assert old_loop_line in efba
v_pr = efba.replace(old_loop_line, new_loop_line, 1)
(out / ".tmp_gpu_render_printf.cu").write_text(v_pr)

print("Generated 3 Step 2 .cu variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo
echo "=== Dumping full SASS of fastmath (FAIL), ptxO1 (FAIL), no_normal (PASS) ==="
for tag in fastmath ptxO1 no_normal; do
    obj="$SCRIPT_DIR/.tmp_gpu_render_${tag}.o"
    if [[ -f "$obj" ]]; then
        cuobjdump -sass "$obj" > "$SCRIPT_DIR/${tag}_sass.txt"
        echo "Wrote ${tag}_sass.txt ($(wc -l < "$SCRIPT_DIR/${tag}_sass.txt") lines)"
    else
        echo "WARNING: $obj not found"
    fi
done

OBJS_NO_RENDER=()
for o in "$REPO_ROOT"/build/*.o; do
    [[ "$(basename "$o")" == "gpu_render.o" ]] && continue
    OBJS_NO_RENDER+=("$o")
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
echo "=== Building Step 2 variants ==="
nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_no_norm_isl.o" -c "$SCRIPT_DIR/.tmp_gpu_render_no_norm_isl.cu" $BASE_FLAGS
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_no_norm_isl.o" -o "$SCRIPT_DIR/.tmp_bin_no_norm_isl" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_no_norm_vis.o" -c "$SCRIPT_DIR/.tmp_gpu_render_no_norm_vis.cu" $BASE_FLAGS
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_no_norm_vis.o" -o "$SCRIPT_DIR/.tmp_bin_no_norm_vis" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_printf_O3.o" -c "$SCRIPT_DIR/.tmp_gpu_render_printf.cu" $BASE_FLAGS
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_printf_O3.o" -o "$SCRIPT_DIR/.tmp_bin_printf_O3" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

nvcc -o "$SCRIPT_DIR/.tmp_gpu_render_printf_fm.o" -c "$SCRIPT_DIR/.tmp_gpu_render_printf.cu" $BASE_FLAGS --use_fast_math
nvcc "${OBJS_NO_RENDER[@]}" "$SCRIPT_DIR/.tmp_gpu_render_printf_fm.o" -o "$SCRIPT_DIR/.tmp_bin_printf_fm" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

echo
echo "=== SASS check for lightCount UR in Step 2 variants ==="
for tag in no_norm_isl no_norm_vis printf_O3 printf_fm; do
    echo "--- $tag ---"
    cuobjdump -sass "$SCRIPT_DIR/.tmp_gpu_render_${tag}.o" | grep -nE "c\[0x0\]\[0x288\]|ISETP\.GE.*UR" | head -n 10 || true
done

cd "$REPO_ROOT"

echo
echo "=== Running Step 2 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

for name in no_norm_isl no_norm_vis; do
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

for name in printf_O3 printf_fm; do
    echo "============================================================"
    echo "TEST: $name (direct run — prints live UR value if i >= 4!)"
    echo "============================================================"
    "$SD/.tmp_bin_${name}" --bench --spp 64 --seed 42 \
        --out "/tmp/${name}_out.txt" --out-xyz "/tmp/${name}_out.xyz" | head -n 60 || true
done
' _ "$SCRIPT_DIR"
