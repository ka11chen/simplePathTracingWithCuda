#!/usr/bin/env bash
# Step 5 root-cause isolation (ONE single srun allocation, ~30s):
#   1. Inspect tail of dbg_efba_inloop_sass.txt / dbg_fm_inloop_sass.txt (epilogue UR8/UR5)
#      and full tail of .nv.info for efba, ptxO1, ptxO0, fm_nobmov.
#   2. Surgical ablations on fm_no_bmov (0 BMOVs, 100% deterministic regardless of ASLR):
#        - fm_vis_stub:        visibilityTest returns false (cuts barrier depth 11 -> ~5)
#        - fm_nee_stub:        sampleNEE returns 0 (removes visibilityTest + devBlackbody CALL)
#        - fm_sync_after_nee:  __syncwarp() at end of each bounce
#        - fm_no_exit_inf:     remove `if (!isfinite(radiance)) return;` after BSYNC
#        - fm_no_brx:          remove switch/BRX in sampleMaterial? (test vis_stub/nee_stub first!)
#   3. Fix compute_90 JIT test (build fatbin with -gencode arch=compute_90,code=compute_90
#      and print full error if any) with d_xyzTable lo32=0x08.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step5_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 5 temporary source variants ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

def git_show(spec):
    return subprocess.check_output(["git", "-C", str(repo), "show", spec], text=True)

efba_render = git_show("efba1c8:src/gpu_render.cu")

# Start from fm_no_bmov (0 BMOVs, confirmed FAIL in Step 4!)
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
base_nobmov = efba_render.replace(old_rxs, new_rxs, 1)

# 1. fm_vis_stub: make visibilityTest immediately return false (eliminates TLAS/BLAS deep barriers)
vis_sig = """__device__ __forceinline__ bool visibilityTest(const GpuSceneView &scene, const GpuRay &shadowRay,
                                               GpuReal distance, int targetLightIdx) {
    GpuReal maxT = distance - GPU_T_EPS;"""
vis_stub = """__device__ __forceinline__ bool visibilityTest(const GpuSceneView &scene, const GpuRay &shadowRay,
                                               GpuReal distance, int targetLightIdx) {
    (void)scene; (void)shadowRay; (void)distance; (void)targetLightIdx;
    return false;
    GpuReal maxT = distance - GPU_T_EPS;"""
assert vis_sig in base_nobmov
(out / ".tmp_s5_vis_stub.cu").write_text(base_nobmov.replace(vis_sig, vis_stub, 1))

# 2. fm_vis_no_blas: keep TLAS loop in visibilityTest, stub only BLAS call (depth ~8 vs 11)
vis_pos = base_nobmov.index("bool visibilityTest(")
blas_call = "if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;"
assert blas_call in base_nobmov[vis_pos:]
vis_no_blas = base_nobmov[:vis_pos] + base_nobmov[vis_pos:].replace(blas_call, "if (false && anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;", 1)
(out / ".tmp_s5_vis_noblas.cu").write_text(vis_no_blas)

# 3. fm_nee_stub: make sampleNEE immediately return 0 (removes devBlackbody CALL + visibilityTest)
nee_pos = base_nobmov.index("__device__ __forceinline__ GpuReal sampleNEE(")
nee_open = base_nobmov.index("{", nee_pos)
nee_stub = base_nobmov[:nee_open + 1] + "\n    return (GpuReal)0.0;\n" + base_nobmov[nee_open + 1:]
(out / ".tmp_s5_nee_stub.cu").write_text(nee_stub)

# 4. fm_sync_after_nee: insert __syncwarp() right after the if (!isPureDelta) NEE block
nee_call = "intensity += throughput * NEEres;"
assert nee_call in base_nobmov
idx_nc = base_nobmov.index(nee_call)
close_brace = base_nobmov.index("}", idx_nc)
sync_after = base_nobmov[:close_brace + 1] + "\n        __syncwarp(__activemask());" + base_nobmov[close_brace + 1:]
(out / ".tmp_s5_sync_nee.cu").write_text(sync_after)

# 5. fm_no_exit_inf: remove `if (!isfinite(intensityResult)) return;` right after tracePath
inf_check = "    if (!isfinite(intensityResult)) return;"
assert inf_check in base_nobmov
no_inf = base_nobmov.replace(inf_check, "    if (!isfinite(intensityResult)) intensityResult = (GpuReal)0.0;", 1)
(out / ".tmp_s5_no_exit_inf.cu").write_text(no_inf)

# 6. fm_vis_no_lights: in visibilityTest, keep TLAS+BLAS, stub only the light-occlusion loop at end
vis_lights = "    const int nLights = scene.lightCount;"
vl_pos = base_nobmov.index(vis_lights, vis_pos)
vis_nolights = base_nobmov[:vl_pos] + "    const int nLights = 0;" + base_nobmov[vl_pos + len(vis_lights):]
(out / ".tmp_s5_vis_nolights.cu").write_text(vis_nolights)

(out / ".tmp_s5_efba.cu").write_text(efba_render)
print("Generated all 6 Step 5 temporary .cu variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Epilogue of Step 3 dbg_efba_inloop / dbg_fm_inloop + full .nv.info tail ==="
for f in dbg_efba_inloop_sass.txt dbg_fm_inloop_sass.txt; do
    if [[ -f "$SCRIPT_DIR/$f" ]]; then
        echo "--- $f: epilogue UR / BSYNC mentions (tail) ---"
        awk '/Function : _Z19renderSamplesKernel/{in_r=1} /Function : _Z19resolvePixelsKernel/{in_r=0} in_r{print}' "$SCRIPT_DIR/$f" \
            | grep -nE "BSYNC B(9|10|11)|ULDC.*UR(5|8|9|10)" | tail -n 25 || true
    fi
done

echo "--- Full .nv.info attributes (skipping KPARAM_INFO) ---"
for tag in efba ptxO1 ptxO0 fm_nobmov; do
    obj="$SCRIPT_DIR/.tmp_r4_${tag}.o"
    if [[ -f "$obj" ]]; then
        echo ">>> .nv.info non-KPARAM: $tag <<<"
        cuobjdump -elf "$obj" \
            | awk '/^\.nv\.info\._Z19renderSamplesKernel/{p=1; next} /^\.nv\.info\./{p=0} /^\.section /{p=0} p{print}' \
            | grep -v -A 3 "EIATTR_KPARAM_INFO" | grep -v "^--$" | head -n 60 || true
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
echo "=== PART 2: Build Step 5 variants on login node ==="
VMM_OBJ="$SCRIPT_DIR/.tmp_gpu_scene_vmm_xyz.o"

build_fm() {
    local name="$1"
    local cu="$2"
    nvcc -o "$SCRIPT_DIR/.tmp_r5_${name}.o" -c "$cu" -arch=sm_90 $BASE_FLAGS --use_fast_math
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r5_${name}.o" \
        -o "$SCRIPT_DIR/.tmp_bin5_${name}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
}

build_fm "vis_stub"     "$SCRIPT_DIR/.tmp_s5_vis_stub.cu"
build_fm "vis_noblas"   "$SCRIPT_DIR/.tmp_s5_vis_noblas.cu"
build_fm "vis_nolights" "$SCRIPT_DIR/.tmp_s5_vis_nolights.cu"
build_fm "nee_stub"     "$SCRIPT_DIR/.tmp_s5_nee_stub.cu"
build_fm "sync_nee"     "$SCRIPT_DIR/.tmp_s5_sync_nee.cu"
build_fm "no_exit_inf"  "$SCRIPT_DIR/.tmp_s5_no_exit_inf.cu"

# Also build proper PTX-only fatbin for driver JIT (-gencode arch=compute_90,code=compute_90)
nvcc -o "$SCRIPT_DIR/.tmp_r5_jit90.o" -c "$SCRIPT_DIR/.tmp_s5_efba.cu" \
    -gencode arch=compute_90,code=compute_90 $BASE_FLAGS --use_fast_math
nvcc -gencode arch=compute_90,code=compute_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" \
    "$SCRIPT_DIR/.tmp_r5_jit90.o" -o "$SCRIPT_DIR/.tmp_bin5_jit90" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread

echo ""
echo "=== PART 3: SASS check of all 6 Step 5 variants (lightCount UR, outer BSSY/BSYNC, epilogue overwrite, max B#) ==="
for name in vis_stub vis_noblas vis_nolights nee_stub sync_nee no_exit_inf; do
    echo "--- SASS: $name ---"
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r5_${name}.o" > "$SCRIPT_DIR/.tmp_s5_${name}_sass.txt"
    python3 - "$SCRIPT_DIR/.tmp_s5_${name}_sass.txt" << 'PYCHK'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = ("renderSamplesKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
bmov = sum(1 for _, a in insns if "BMOV" in a)
# Find lightCount UR loaded before loop
lc_ur = None
for addr, a in insns:
    m = re.match(r'ULDC\s+(UR\d+),\s*c\[0x0\]\[0x288\]', a)
    if m and addr < 0x1000:
        lc_ur = m.group(1); break
print(f"  insns={len(insns)} bars=B{min(bars)}..B{max(bars)} ({len(bars)} total) BMOV={bmov} lc_UR={lc_ur}")
if lc_ur:
    # check uses and epilogue writes of lc_ur (or even pair)
    num = int(lc_ur[2:])
    pair = f"UR{num & ~1}"
    for addr, a in insns:
        if addr > 0x0900 and (re.search(rf'\b{lc_ur}\b', a) or (pair != lc_ur and re.search(rf'ULDC\.64\s+{pair}\b', a))):
            print(f"    {addr:05x}: {a}")
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 4: Running Step 5 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

run_san() {
    local label="$1"
    local bin="$2"
    echo "--- $label ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$bin" \
        --bench --spp 64 --seed 42 --out /tmp/s5_out.txt --out-xyz /tmp/s5_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|Program hit|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
}

for name in vis_stub vis_noblas vis_nolights nee_stub sync_nee no_exit_inf jit90; do
    run_san "$name" "$SD/.tmp_bin5_${name}"
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="