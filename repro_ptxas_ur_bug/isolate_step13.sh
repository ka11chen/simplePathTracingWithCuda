#!/usr/bin/env bash
# Step 13 (ONE single srun allocation, ~15s — all variants are single-warp, 4 bounces!):
#   1. Dump COMPLETE CF/barrier/ULDC SASS of s12_no_obj_no_bsdf (880 insns, 0 BMOV, 0 CALL, FAIL).
#   2. Test 7 surgical variants on top of s12_no_obj_no_bsdf:
#      - s13_stub_blas_5line : replace anyHitObjectBlas with 5-line bitmask table (ZERO BLAS/prims!)
#      - s13_stub_blas_loop  : replace anyHitObjectBlas with tiny 12-line while+for bitmask loop (ZERO BLAS/prims!)
#      - s13_no_blas_break   : remove `return true;` inside anyHitObjectBlas (keep ONLY TLAS 2-level BREAK!)
#      - s13_no_tlas_ret     : control: remove TLAS early return (`occluded = true;`)
#      - s13_tlas_1level     : control: 1-level TLAS break (`occluded = true; break;`)
#      - s13_ptxO0           : control: s12_no_obj_no_bsdf compiled with -Xptxas -O0
#      - s13_ptxO1           : s12_no_obj_no_bsdf compiled with -Xptxas -O1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step13_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include -I$SCRIPT_DIR"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== PART 1: COMPLETE CF/barrier/ULDC listing of s12_no_obj_no_bsdf (880 insns, FAIL) ==="
if [[ -f "$SCRIPT_DIR/.tmp_sass12_s12_no_obj_no_bsdf.txt" ]]; then
    python3 - "$SCRIPT_DIR/.tmp_sass12_s12_no_obj_no_bsdf.txt" << 'PYDUMP'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
for l in lines:
    if "Function :" in l: in_r = ("renderSamplesKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m:
        addr = int(m.group(1), 16)
        a = re.sub(r'\s+', ' ', m.group(2).strip())
        if any(k in a for k in ["BSSY", "BSYNC", "BREAK", "BMOV", "BRA", "EXIT", "ULDC", "ISETP.GE.AND", "ISETP.GT.AND", "CALL"]):
            print(f"  {addr:05x}: {a}")
PYDUMP
fi

echo ""
echo "=== Generating Step 13 variants (base = s12_no_obj_no_bsdf: 880 insns, FAIL) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True)

# Reconstruct s12_no_obj_no_bsdf cleanly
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
base = efba.replace(old_rxs, new_rxs, 1)
vis_pos = base.index("bool visibilityTest(")
vl_pos = base.index("    const int nLights = scene.lightCount;", vis_pos)
base = base[:vl_pos] + "    const int nLights = 0;" + base[vl_pos + len("    const int nLights = scene.lightCount;"):]

old_bounds = "    if (x >= imgW || row >= imgH || s >= batchSpp) return;"
new_sw = """    if (x >= imgW || row >= imgH || s >= batchSpp) return;
    if (blockIdx.x != 43 || blockIdx.y != 97 || blockIdx.z != 5 || threadIdx.z != 1) return;"""
base = base.replace(old_bounds, new_sw, 1)

tp_sig = "__device__ __forceinline__ GpuReal tracePath("
tp_start = base.index(tp_sig)
tp_end = base.index("/* ==================== Kernels ==================== */")

new_tp = """#include "s12_tables.cuh"

__device__ __forceinline__ GpuReal tracePath(const GpuSceneView &scene, const GpuRay &initRay,
                                             Pcg32 &rng, int maxDepth) {
    (void)rng;
    GpuReal intensity = (GpuReal)0.0;
    GpuReal throughput = (GpuReal)1.0;
    GpuRay curRay = initRay;
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    int loopLim = (maxDepth < 4) ? maxDepth : 4;
#pragma unroll 1
    for (int i = 0; i < loopLim; i++) {
        GpuLightHit lightHit = intersectSceneLights(scene, curRay);
        const RecStep rs = kRecStep[i][lane];
        if (rs.action == 1) {
            return (GpuReal)0.0;
        }
        if (rs.action == 2) {
            intensity += throughput + (lightHit.collide ? (GpuReal)0.1 : (GpuReal)0.0);
            break;
        }
        if (rs.action == 3) {
            break;
        }
        if (rs.doNEE) {
            GpuRay shadowRay{GpuVec3{rs.sx, rs.sy, rs.sz}, GpuVec3{rs.dx, rs.dy, rs.dz}, curRay.wavelength};
            if (visibilityTest(scene, shadowRay, rs.sdist, rs.lightIdx)) {
                intensity += throughput / (rs.sdist * rs.sdist + (GpuReal)1.0);
            }
        }
        throughput *= rs.scale;
        curRay = GpuRay{GpuVec3{rs.nsx, rs.nsy, rs.nsz}, GpuVec3{rs.ndx, rs.ndy, rs.ndz}, curRay.wavelength};
    }
    return intensity;
}

"""
s12 = base[:tp_start] + new_tp + base[tp_end:]

# Locate anyHitObjectBlas
ah_start = s12.index("__device__ __forceinline__ bool anyHitObjectBlas(")
ah_end = s12.index("__device__ __forceinline__ GpuHit intersectSceneObjects(")
old_ah = s12[ah_start:ah_end]

# Exact bounce-2 occlusion bitmask per objIdx (from trace_vis on block (43,97,5) warp z=1):
#   obj2: lane 7          -> 0x00000080
#   obj3: lane 17         -> 0x00020000
#   obj4: lane 24         -> 0x01000000
#   obj5: lanes 2, 18     -> 0x00040004
#   obj6: lanes 3, 10, 26 -> 0x04000408
#   (and bounce 1 lane 25 hits obj3 -> wait: bounce 1 lane 25 vis=0; bounce 1 lanes 2,22,23 vis=1!)
#   Wait: lane 25 on bounce 1 has shadowRay.start.y ~ 160 (ground=obj0), on bounce 2 has start.z ~ -480 (backWall=obj1)!
#   Even simpler: keep exact occlusion for b1 lane 25 (obj3 -> add lane 25 only when shadowRay.start.y < 200f)!
#   Wait: on b2, lane 25 NEVER hits obj3 anyway (lane 25 misses node 6!), so adding bit 25 to obj3 (0x02020000) is 100% exact for BOTH b1 AND b2!
ah_5line = """__device__ __forceinline__ bool anyHitObjectBlas(const GpuSceneView &scene, int objIdx,
                                                 const GpuRay &ray, GpuVec3 invDir, GpuReal maxT) {
    (void)scene; (void)ray; (void)invDir; (void)maxT;
    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, 0x00000080U, 0x02020000U,
        0x01000000U, 0x00040004U, 0x04000408U, 0x00000000U
    };
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    return ((kOccMask[objIdx & 7] >> lane) & 1U) != 0U;
}

"""

ah_loop = """__device__ __forceinline__ bool anyHitObjectBlas(const GpuSceneView &scene, int objIdx,
                                                 const GpuRay &ray, GpuVec3 invDir, GpuReal maxT) {
    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, 0x00000080U, 0x02020000U,
        0x01000000U, 0x00040004U, 0x04000408U, 0x00000000U
    };
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return false;
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    int sp = 0;
    int st[8];
    st[sp++] = 2 + (objIdx & 1);
    while (sp > 0) {
        int n = st[--sp];
        if (n <= 1) {
#pragma unroll 1
            for (int k = 0; k < 2; k++) {
                float acc = ray.start.x * invDir.x + (float)k - maxT;
                if (acc < 1e30f && (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U)) return true;
            }
        } else if (sp + 2 <= 8) {
            st[sp++] = n - 1;
            st[sp++] = n - 2;
        }
    }
    return false;
}

"""

ah_nobreak = old_ah.replace(
    "    while (sp > 0) {",
    "    bool hitAny = false;\n    while (sp > 0) {",
    1,
).replace(
    "                    return true;",
    "                    hitAny = true;",
    1,
).replace(
    "    return false;\n}",
    "    return hitAny;\n}",
    1,
)
assert ah_nobreak != old_ah

vpos = s12.index("bool visibilityTest(")
old_tlas_block = """            if (node.primCount > 0) {
#pragma unroll 1
                for (int i = 0; i < node.primCount; i++) {
                    int objIdx = scene.tlasObjIndices[node.primOffset + i];
                    if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;
                }
            } else if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }"""

new_tlas_noret = old_tlas_block.replace(
    "if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;",
    "if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) occluded = true;",
    1,
)
new_tlas_1level = """            if (node.primCount > 0) {
#pragma unroll 1
                for (int i = 0; i < node.primCount; i++) {
                    int objIdx = scene.tlasObjIndices[node.primOffset + i];
                    if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) {
                        occluded = true;
                        break;
                    }
                }
            } else if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }
            if (occluded) break;"""

v_noret = s12[:vpos] + s12[vpos:].replace(
    "if (scene.tlasRoot >= 0) {", "bool occluded = false;\n    if (scene.tlasRoot >= 0) {", 1
).replace(old_tlas_block, new_tlas_noret, 1).replace("    return true;\n}", "    return !occluded;\n}", 1)

v_1level = s12[:vpos] + s12[vpos:].replace(
    "if (scene.tlasRoot >= 0) {", "bool occluded = false;\n    if (scene.tlasRoot >= 0) {", 1
).replace(old_tlas_block, new_tlas_1level, 1).replace("    return true;\n}", "    return !occluded;\n}", 1)

variants = {
    "s13_base":            s12,
    "s13_stub_blas_5line": s12[:ah_start] + ah_5line + s12[ah_end:],
    "s13_stub_blas_loop":  s12[:ah_start] + ah_loop + s12[ah_end:],
    "s13_no_blas_break":   s12[:ah_start] + ah_nobreak + s12[ah_end:],
    "s13_no_tlas_ret":     v_noret,
    "s13_tlas_1level":     v_1level,
}

for name, src in variants.items():
    (out / f".tmp_{name}.cu").write_text(src)
print(f"Generated {len(variants)} Step 13 source files cleanly.")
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

SPECS=(
    "s13_stub_blas_5line:s13_stub_blas_5line:--use_fast_math"
    "s13_stub_blas_loop:s13_stub_blas_loop:--use_fast_math"
    "s13_no_blas_break:s13_no_blas_break:--use_fast_math"
    "s13_no_tlas_ret:s13_no_tlas_ret:--use_fast_math"
    "s13_tlas_1level:s13_tlas_1level:--use_fast_math"
    "s13_ptxO0:s13_base:-Xptxas -O0 --use_fast_math"
    "s13_ptxO1:s13_base:-Xptxas -O1 --use_fast_math"
)

echo ""
echo "=== PART 2: Build Step 13 variants + SASS inspection ==="
BIN_NAMES=()
for spec in "${SPECS[@]}"; do
    IFS=: read -r bname stem eflags <<< "$spec"
    BIN_NAMES+=("$bname")
    nvcc -o "$SCRIPT_DIR/.tmp_r13_${bname}.o" -c "$SCRIPT_DIR/.tmp_${stem}.cu" \
        -arch=sm_90 $BASE_FLAGS $eflags
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r13_${bname}.o" \
        -o "$SCRIPT_DIR/.tmp_bin13_${bname}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r13_${bname}.o" > "$SCRIPT_DIR/.tmp_sass13_${bname}.txt"
    python3 - "$SCRIPT_DIR/.tmp_sass13_${bname}.txt" "$bname" << 'PYCHK'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
name = sys.argv[2]
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = ("renderSamplesKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
bmovs = sum(1 for _, a in insns if "BMOV" in a)
calls = sum(1 for _, a in insns if "CALL" in a)
lc_urs = []
for addr, a in insns:
    m = re.search(r'ULDC\s+(UR\d+),\s*c\[0x0\]\[0x288\]', a)
    if m: lc_urs.append((addr, m.group(1), a))
exits = [addr for addr, a in insns if "EXIT" in a]
last_e = max(exits) if exits else 0
lc_ur_set = {u for _, u, _ in lc_urs}
epi_ov = []
for addr, a in insns:
    if last_e - 0xc00 <= addr <= last_e and "ULDC" in a:
        m = re.search(r'ULDC(?:\.64)?\s+(UR\d+),', a)
        if m:
            u = m.group(1)
            ov = (u in lc_ur_set) or (".64" in a and f"UR{int(u[2:])+1}" in lc_ur_set)
            if ov: epi_ov.append((addr, a))
brks = [(addr, a) for addr, a in insns if "BREAK" in a]
print(f"[{name}] insns={len(insns)} bars=B{min(bars)}..B{max(bars)}({len(bars)}) BMOV={bmovs} CALL={calls} BREAK={len(brks)}")
for addr, u, a in lc_urs:
    print(f"  lightCount: {addr:05x}: {a}")
print(f"  epilogue overwrites lightCount UR? {'YES (' + str(len(epi_ov)) + ')' if epi_ov else 'NO!'}")
for addr, a in epi_ov:
    print(f"    {addr:05x}: {a}")
print("  last 5 BREAKs: " + ", ".join(f"{ad:05x}:{am}" for ad, am in brks[-5:]))
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 3: Running Step 13 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
for name in "$@"; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin13_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s13_out.txt --out-xyz /tmp/s13_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR" "${BIN_NAMES[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
