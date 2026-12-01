#!/usr/bin/env bash
# Step 6: Bisect the exact construct inside anyHitObjectBlas/visibilityTest (8 vs 11 barriers
# vs multi-level BREAKs) AND test standalone repro_minimal.cu at NEST=7,9,10,11.
# All GPU runs execute inside ONE single srun allocation (~30s).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step6_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 6 temporary variants (from vis_nolights: 0 BMOVs, B0..B10, FAIL) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

def git_show(spec):
    return subprocess.check_output(["git", "-C", str(repo), "show", spec], text=True)

efba_render = git_show("efba1c8:src/gpu_render.cu")

# Start from vis_nolights (0 BMOVs, B0..B10, confirmed FAIL in Step 5!)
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
base = efba_render.replace(old_rxs, new_rxs, 1)

vis_pos = base.index("bool visibilityTest(")
vis_lights = "    const int nLights = scene.lightCount;"
vl_pos = base.index(vis_lights, vis_pos)
base = base[:vl_pos] + "    const int nLights = 0;" + base[vl_pos + len(vis_lights):]

old_anyhit = """    while (sp > 0) {
        const GpuBvhNode node = scene.blasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT, nodeTmin)) continue;

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                GpuReal t;
                GpuVec3 n;
                if (intersectPrim(scene, scene.prims[node.primOffset + i], ray, maxT, t, n)) {
                    return true;
                }
            }
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return false;"""
assert old_anyhit in base

# 1. no_blas_break: remove `return true;` inside anyHitObjectBlas (zero BREAK B2/B3/B4, keeps full nesting!)
new_no_blas_break = """    bool found = false;
    while (sp > 0) {
        const GpuBvhNode node = scene.blasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT, nodeTmin)) continue;

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                GpuReal t;
                GpuVec3 n;
                if (intersectPrim(scene, scene.prims[node.primOffset + i], ray, maxT, t, n)) {
                    found = true;
                }
            }
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return found;"""
(out / ".tmp_s6_no_blas_break.cu").write_text(base.replace(old_anyhit, new_no_blas_break, 1))

# 2. no_tlas_ret: keep anyHitObjectBlas intact (with BREAK B2/B3/B4), remove `return false;` in visibilityTest TLAS
old_tlas_call = "if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;"
old_vis_tail = "    return true;\n}"
assert old_tlas_call in base[vis_pos:]
v2 = base[:vis_pos] + base[vis_pos:].replace(
    "if (scene.tlasRoot >= 0) {",
    "bool occluded = false;\n    if (scene.tlasRoot >= 0) {",
    1,
).replace(
    old_tlas_call,
    "if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) occluded = true;",
    1,
).replace(
    old_vis_tail,
    "    return !occluded;\n}",
    1,
)
(out / ".tmp_s6_no_tlas_ret.cu").write_text(v2)

# 3. blas_one_prim: remove inner `for (int i = 0; i < node.primCount; i++)` (1 fewer barrier level)
new_one_prim = """    while (sp > 0) {
        const GpuBvhNode node = scene.blasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT, nodeTmin)) continue;

        if (node.primCount > 0) {
            GpuReal t;
            GpuVec3 n;
            if (intersectPrim(scene, scene.prims[node.primOffset], ray, maxT, t, n)) {
                return true;
            }
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return false;"""
(out / ".tmp_s6_blas_one_prim.cu").write_text(base.replace(old_anyhit, new_one_prim, 1))

# 4. blas_no_tri_loop: keep BLAS while+if+for, drop only `if (!intersectAABB...) continue;` inside BLAS (1 fewer barrier)
new_no_aabb = old_anyhit.replace(
    "        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT, nodeTmin)) continue;\n",
    "        (void)nodeTmin;\n",
    1,
)
(out / ".tmp_s6_blas_no_aabb.cu").write_text(base.replace(old_anyhit, new_no_aabb, 1))

print("Generated all 4 Step 6 temporary .cu variants cleanly.")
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

VMM_OBJ="$SCRIPT_DIR/.tmp_gpu_scene_vmm_xyz.o"

echo ""
echo "=== PART 1: Build Step 6 ablations + standalone repro_minimal.cu ==="
for name in no_blas_break no_tlas_ret blas_one_prim blas_no_aabb; do
    nvcc -o "$SCRIPT_DIR/.tmp_r6_${name}.o" -c "$SCRIPT_DIR/.tmp_s6_${name}.cu" -arch=sm_90 $BASE_FLAGS --use_fast_math
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r6_${name}.o" \
        -o "$SCRIPT_DIR/.tmp_bin6_${name}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
done

for nest in 7 9 10 11; do
    nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo -DNEST=$nest \
        "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro_n${nest}"
done

echo ""
echo "=== PART 2: SASS summary (barriers, BMOV, lc_UR, epilogue overwrite) ==="
summarize_sass() {
    local label="$1"
    local file="$2"
    local kname="$3"
    echo "--- SASS: $label ---"
    cuobjdump -sass "$file" > "$SCRIPT_DIR/.tmp_sass_chk.txt"
    python3 - "$SCRIPT_DIR/.tmp_sass_chk.txt" "$kname" << 'PYCHK'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
kname = sys.argv[2]
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = (kname in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
bmov = sum(1 for _, a in insns if "BMOV" in a)
brks = sum(1 for _, a in insns if re.search(r'\bBREAK\b', a))
# Find outer BSSY (first BSSY covering most of function)
outer = [(addr, a) for addr, a in insns if "BSSY" in a and addr < 0x1000]
lc_urs = [(addr, a) for addr, a in insns if "ULDC" in a and addr < 0x1000 and ("0x288" in a or "miniKernel" in kname)]
isetp_urs = [(addr, a) for addr, a in insns if re.search(r'ISETP\.GE\.AND.*UR\d+', a)]
print(f"  insns={len(insns)} bars=B{min(bars)}..B{max(bars)} ({len(bars)} total) BMOV={bmov} BREAK={brks}")
for addr, a in outer[:3]:
    print(f"  outer: {addr:05x}: {a}")
for addr, a in isetp_urs[:6]:
    print(f"  cmp:   {addr:05x}: {a}")
# Check epilogue ULDC into UR4..UR11 after last BSYNC of highest barrier
hi_b = f"B{max(bars)}"
last_hi = max((addr for addr, a in insns if f"BSYNC {hi_b}" in a), default=0)
for addr, a in insns:
    if addr > last_hi and "ULDC" in a:
        print(f"  epi:   {addr:05x}: {a}")
PYCHK
}

for name in no_blas_break no_tlas_ret blas_one_prim blas_no_aabb; do
    summarize_sass "$name" "$SCRIPT_DIR/.tmp_r6_${name}.o" "renderSamplesKernel"
done
for nest in 7 9 10 11; do
    summarize_sass "repro_minimal NEST=$nest" "$SCRIPT_DIR/.tmp_repro_n${nest}" "miniKernel"
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 3: Running Step 6 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

echo "============================================================"
echo "PART A: vis_nolights ablations (compute-sanitizer --tool memcheck)"
echo "============================================================"
for name in no_blas_break no_tlas_ret blas_one_prim blas_no_aabb; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin6_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s6_out.txt --out-xyz /tmp/s6_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done

echo ""
echo "============================================================"
echo "PART B: Standalone repro_minimal.cu (NEST=7,9,10,11)"
echo "============================================================"
for nest in 7 9 10 11; do
    echo "--- repro_minimal NEST=$nest ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_repro_n${nest}" 2>&1 \
        | grep -E "OK NEST|Invalid __global__|at miniKernel|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
