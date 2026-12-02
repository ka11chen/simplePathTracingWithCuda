#!/usr/bin/env bash
# Step 14 (ONE single srun allocation, ~15s — all single-warp, 4 bounces!):
#   1. Dump visibilityTest SASS of s13_ptxO1 (B0..B7, 1 TLAS BREAK, FAIL) vs s13_tlas_1level (PASS).
#   2. Test TRUE kOccMaskB2 (fixing Step 13's buggy trace_vis mask!) in 4 stripped variants +
#      5 build modes of standalone repro_v6.cu (zero repo dependencies!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step14_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include -I$SCRIPT_DIR"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== PART 1: visibilityTest SASS of s13_ptxO1 (B0..B7, FAIL) vs s13_tlas_1level (PASS) ==="
python3 - "$SCRIPT_DIR/.tmp_sass13_s13_ptxO1.txt" "$SCRIPT_DIR/.tmp_sass13_s13_tlas_1level.txt" << 'PYDUMP'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
for path, label in [(sys.argv[1], "s13_ptxO1 (FAIL)"), (sys.argv[2], "s13_tlas_1level (PASS)")]:
    p = pathlib.Path(path)
    if not p.exists(): continue
    print(f"--- {label} ---")
    in_r = False
    for l in p.read_text().splitlines():
        if "Function :" in l: in_r = ("renderSamplesKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m:
            addr = int(m.group(1), 16)
            a = re.sub(r'\s+', ' ', m.group(2).strip())
            if (0x0f00 <= addr <= 0x1700) or (0x2c80 <= addr <= 0x3050):
                if any(k in a for k in ["BSSY", "BSYNC", "BREAK", "BRA", "ULDC", "EXIT"]):
                    print(f"  {addr:05x}: {a}")
PYDUMP

echo ""
echo "=== Generating Step 14 variants with TRUE kOccMaskB2 ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True)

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
base = base.replace(
    "    if (x >= imgW || row >= imgH || s >= batchSpp) return;",
    "    if (x >= imgW || row >= imgH || s >= batchSpp) return;\n"
    "    if (blockIdx.x != 43 || blockIdx.y != 97 || blockIdx.z != 5 || threadIdx.z != 1) return;",
    1,
)

tp_start = base.index("__device__ __forceinline__ GpuReal tracePath(")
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

ah_start = s12.index("__device__ __forceinline__ bool anyHitObjectBlas(")
ah_end = s12.index("__device__ __forceinline__ GpuHit intersectSceneObjects(")

# TRUE bounce-2 occlusion mask (from true_occ on s12_tables.cuh; bounce-1 only hits obj0 -> 0):
TRUE_MASK = """    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, 0x00000400U, 0x00020088U,
        0x01000000U, 0x02040000U, 0x04000002U, 0x00000000U
    };"""

ah_5line = f"""__device__ __forceinline__ bool anyHitObjectBlas(const GpuSceneView &scene, int objIdx,
                                                 const GpuRay &ray, GpuVec3 invDir, GpuReal maxT) {{
    (void)scene; (void)ray; (void)invDir; (void)maxT;
{TRUE_MASK}
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    return ((kOccMask[objIdx & 7] >> lane) & 1U) != 0U;
}}

"""

ah_delay = f"""__device__ __forceinline__ bool anyHitObjectBlas(const GpuSceneView &scene, int objIdx,
                                                 const GpuRay &ray, GpuVec3 invDir, GpuReal maxT) {{
    (void)scene; (void)ray; (void)invDir; (void)maxT;
{TRUE_MASK}
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    float acc = ray.start.x * invDir.x;
    int reps = 64 * (1 + (objIdx & 3));
#pragma unroll 1
    for (int d = 0; d < reps; d++) {{
        acc = fmaf(acc, 0.9999f, (float)d * 1e-4f);
    }}
    return (acc < 1e30f) && (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U);
}}

"""

ah_loop = f"""__device__ __forceinline__ bool anyHitObjectBlas(const GpuSceneView &scene, int objIdx,
                                                 const GpuRay &ray, GpuVec3 invDir, GpuReal maxT) {{
{TRUE_MASK}
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return false;
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    int sp = 0;
    int st[8];
    st[sp++] = 2 + (objIdx & 1);
    while (sp > 0) {{
        int n = st[--sp];
        if (n <= 1) {{
#pragma unroll 1
            for (int k = 0; k < 2; k++) {{
                float acc = ray.start.x * invDir.x + (float)k - maxT;
                if (acc < 1e30f && (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U)) return true;
            }}
        }} else if (sp + 2 <= 8) {{
            st[sp++] = n - 1;
            st[sp++] = n - 2;
        }}
    }}
    return false;
}}

"""

ah_real_bvh_stub = f"""__device__ __forceinline__ bool anyHitObjectBlas(const GpuSceneView &scene, int objIdx,
                                                 const GpuRay &ray, GpuVec3 invDir, GpuReal maxT) {{
{TRUE_MASK}
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return false;
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    int stack[32];
    int sp = 0;
    stack[sp++] = root;
    bool hitAny = false;
    while (sp > 0) {{
        const GpuBvhNode node = scene.blasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT, nodeTmin)) continue;
        if (node.primCount > 0) {{
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {{
                if (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U) hitAny = true;
            }}
        }} else if (sp + 2 <= 32) {{
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }}
    }}
    return hitAny;
}}

"""

variants = {
    "s14_true_occ_5line":       s12[:ah_start] + ah_5line + s12[ah_end:],
    "s14_true_occ_5line_delay": s12[:ah_start] + ah_delay + s12[ah_end:],
    "s14_true_occ_loop":        s12[:ah_start] + ah_loop + s12[ah_end:],
    "s14_real_bvh_true_occ":    s12[:ah_start] + ah_real_bvh_stub + s12[ah_end:],
}
for name, src in variants.items():
    (out / f".tmp_{name}.cu").write_text(src)
print(f"Generated {len(variants)} Step 14 variants cleanly.")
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
echo "=== PART 2: Build Step 14 variants + standalone repro_v6.cu + SASS check ==="
VNAMES=(s14_true_occ_5line s14_true_occ_5line_delay s14_true_occ_loop s14_real_bvh_true_occ)
for name in "${VNAMES[@]}"; do
    nvcc -o "$SCRIPT_DIR/.tmp_r14_${name}.o" -c "$SCRIPT_DIR/.tmp_${name}.cu" \
        -arch=sm_90 $BASE_FLAGS --use_fast_math
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r14_${name}.o" \
        -o "$SCRIPT_DIR/.tmp_bin14_${name}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r14_${name}.o" > "$SCRIPT_DIR/.tmp_sass14_${name}.txt"
done

nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" -DUSE_FIX=0 "$SCRIPT_DIR/repro_v6.cu" -o "$SCRIPT_DIR/.tmp_repro6_fm" -lcuda
nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" -DUSE_FIX=0 "$SCRIPT_DIR/repro_v6.cu" -o "$SCRIPT_DIR/.tmp_repro6_O3" -lcuda
nvcc -O3 -Xptxas -O1 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" -DUSE_FIX=0 "$SCRIPT_DIR/repro_v6.cu" -o "$SCRIPT_DIR/.tmp_repro6_ptxO1" -lcuda
nvcc -O3 -Xptxas -O0 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" -DUSE_FIX=0 "$SCRIPT_DIR/repro_v6.cu" -o "$SCRIPT_DIR/.tmp_repro6_O0" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" -DUSE_FIX=1 "$SCRIPT_DIR/repro_v6.cu" -o "$SCRIPT_DIR/.tmp_repro6_fix" -lcuda
cuobjdump -sass "$SCRIPT_DIR/.tmp_repro6_fm" > "$SCRIPT_DIR/.tmp_sass14_repro6_fm.txt"
cuobjdump -sass "$SCRIPT_DIR/.tmp_repro6_O3" > "$SCRIPT_DIR/.tmp_sass14_repro6_O3.txt"

python3 - "$SCRIPT_DIR" << 'PYCHK'
import re, sys, pathlib
sd = pathlib.Path(sys.argv[1])
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
checks = [
    ("s14_true_occ_5line",       ".tmp_sass14_s14_true_occ_5line.txt",       "renderSamplesKernel"),
    ("s14_true_occ_5line_delay", ".tmp_sass14_s14_true_occ_5line_delay.txt", "renderSamplesKernel"),
    ("s14_true_occ_loop",        ".tmp_sass14_s14_true_occ_loop.txt",        "renderSamplesKernel"),
    ("s14_real_bvh_true_occ",    ".tmp_sass14_s14_real_bvh_true_occ.txt",    "renderSamplesKernel"),
    ("repro6_fm",                ".tmp_sass14_repro6_fm.txt",                "reproKernel"),
    ("repro6_O3",                ".tmp_sass14_repro6_O3.txt",                "reproKernel"),
]
for name, fname, kn in checks:
    in_r = False
    insns = []
    for l in (sd / fname).read_text().splitlines():
        if "Function :" in l: in_r = (kn in l)
        if not in_r: continue
        m = pat.match(l)
        if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
    bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
    bmovs = sum(1 for _, a in insns if "BMOV" in a)
    brks = [(addr, a) for addr, a in insns if "BREAK" in a]
    # Find lightCount UR via ISETP.GE.AND ..., URn (in light loop, early in kernel)
    lc_uses = [(addr, a) for addr, a in insns if "ISETP.GE.AND" in a and "UR" in a and addr < 0x1200]
    exits = [addr for addr, a in insns if "EXIT" in a]
    last_e = max(exits) if exits else 0
    epi_uldc = [(addr, a) for addr, a in insns if last_e - 0x600 <= addr <= last_e and "ULDC" in a]
    print(f"[{name}] insns={len(insns)} bars=B{min(bars)}..B{max(bars)}({len(bars)}) BMOV={bmovs} BREAK={len(brks)}")
    print("  early ISETP..UR:", [f"{ad:05x}:{am}" for ad, am in lc_uses[:3]])
    print("  epi ULDC:", [f"{ad:05x}:{am}" for ad, am in epi_uldc])
    print("  last 4 BREAKs:", [f"{ad:05x}:{am}" for ad, am in brks[-4:]])
PYCHK

cd "$REPO_ROOT"

echo ""
echo "=== PART 3: Running Step 14 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
for name in s14_true_occ_5line s14_true_occ_5line_delay s14_true_occ_loop s14_real_bvh_true_occ; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin14_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s14_out.txt --out-xyz /tmp/s14_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
for name in repro6_fm repro6_O3 repro6_ptxO1 repro6_O0 repro6_fix; do
    echo "--- $name ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_${name}" 2>&1 \
        | grep -E "OK USE_FIX|Invalid __global__|at reproKernel|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
