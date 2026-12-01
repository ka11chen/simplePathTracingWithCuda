#!/usr/bin/env bash
# Step 8 (ONE single srun allocation, ~20s):
#   1. Print exact BSSY/BSYNC/BREAK/BRA SASS diff between vis_nolights (FAIL) and no_tlas_ret (PASS).
#   2. Test tlas_break_1level (break 1 level at a time instead of back-to-back `BREAK B6; BREAK B7;`).
#   3. Test standalone repro_minimal.cu v4 (reaching 10-12 barriers + TLAS early return).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step8_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating tlas_break_1level variant (from vis_nolights: 0 BMOVs, FAIL) ==="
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

assert old_tlas_block in base[vis_pos:]
v1 = base[:vis_pos] + base[vis_pos:].replace(
    "if (scene.tlasRoot >= 0) {",
    "bool occluded = false;\n    if (scene.tlasRoot >= 0) {",
    1,
).replace(old_tlas_block, new_tlas_1level, 1).replace("    return true;\n}", "    return !occluded;\n}", 1)
(out / ".tmp_s8_tlas_1level.cu").write_text(v1)
print("Generated .tmp_s8_tlas_1level.cu cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Exact BSSY/BSYNC/BREAK/BRA diff: vis_nolights (FAIL) vs no_tlas_ret (PASS) ==="
python3 - "$SCRIPT_DIR/vis_nolights_sass.txt" "$SCRIPT_DIR/no_tlas_ret_sass.txt" << 'PYDIFF'
import re, sys, pathlib, difflib

def extract_cf(path):
    lines = pathlib.Path(path).read_text().splitlines()
    pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
    in_r = False
    out = []
    for l in lines:
        if "Function :" in l: in_r = ("renderSamplesKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m:
            addr = int(m.group(1), 16)
            asm = re.sub(r'\s+', ' ', m.group(2).strip())
            if any(k in asm for k in ["BSSY", "BSYNC", "BREAK", "BMOV", "EXIT"]):
                norm = re.sub(r'0x[0-9a-fA-F]{3,5}', 'ADDR', asm)
                out.append((addr, asm, norm))
    return out

a = extract_cf(sys.argv[1])
b = extract_cf(sys.argv[2])
print(f"vis_nolights (FAIL): {len(a)} barrier/EXIT ops; no_tlas_ret (PASS): {len(b)} barrier/EXIT ops")
sm = difflib.SequenceMatcher(None, [x[2] for x in a], [x[2] for x in b])
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == 'equal': continue
    print(f"--- {tag} ---")
    for k in range(i1, i2):
        print(f"  - FAIL {a[k][0]:05x}: {a[k][1]}")
    for k in range(j1, j2):
        print(f"  + PASS {b[k][0]:05x}: {b[k][1]}")
PYDIFF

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
echo "=== PART 2: Build tlas_1level + repro_minimal v4 ==="
nvcc -o "$SCRIPT_DIR/.tmp_r8_tlas_1level.o" -c "$SCRIPT_DIR/.tmp_s8_tlas_1level.cu" -arch=sm_90 $BASE_FLAGS --use_fast_math
nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r8_tlas_1level.o" \
    -o "$SCRIPT_DIR/.tmp_bin8_tlas_1level" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread

nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro4_O3" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro4_fm" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=0 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro4_fm_noret" -lcuda

echo ""
echo "=== PART 3: SASS check (barriers, lightCount UR, epilogue overwrite) ==="
for pair in "tlas_1level:.tmp_r8_tlas_1level.o:renderSamplesKernel" \
            "repro4_O3:.tmp_repro4_O3:miniKernel" \
            "repro4_fm:.tmp_repro4_fm:miniKernel"; do
    IFS=: read -r lbl f kn <<< "$pair"
    echo "--- SASS: $lbl ---"
    cuobjdump -sass "$SCRIPT_DIR/$f" > "$SCRIPT_DIR/.tmp_s8_chk.txt"
    python3 - "$SCRIPT_DIR/.tmp_s8_chk.txt" "$kn" << 'PYCHK'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
kn = sys.argv[2]
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = (kn in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
brks = [(addr, a) for addr, a in insns if re.search(r'\bBREAK\b', a)]
print(f"  insns={len(insns)} bars=B{min(bars)}..B{max(bars)} ({len(bars)} total) BREAK={len(brks)}")
for addr, a in insns:
    if re.search(r'ULDC\s+UR\d+,\s*c\[0x0\]\[0x288\]', a) or re.search(r'ISETP\.GE\.AND.*UR\d+', a):
        if addr < 0x4000:
            print(f"  {addr:05x}: {a}")
exits = [addr for addr, a in insns if "EXIT" in a]
last_e = max(exits) if exits else 0
for addr, a in insns:
    if last_e - 0xc00 <= addr <= last_e and "ULDC" in a:
        print(f"  epi {addr:05x}: {a}")
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 4: Running Step 8 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

echo "--- tlas_1level (compute-sanitizer) ---"
XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin8_tlas_1level" \
    --bench --spp 64 --seed 42 --out /tmp/s8_out.txt --out-xyz /tmp/s8_out.xyz 2>&1 \
    | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
    | head -n 16 || true

for name in repro4_O3 repro4_fm repro4_fm_noret; do
    echo "--- $name ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_${name}" 2>&1 \
        | grep -E "OK USE_EARLY_RET|Invalid __global__|at miniKernel|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
