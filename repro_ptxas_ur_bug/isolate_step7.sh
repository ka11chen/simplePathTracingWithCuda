#!/usr/bin/env bash
# Step 7 (ONE single srun allocation, ~20s):
#   1. Dump full SASS of no_tlas_ret (PASS) and vis_nolights (FAIL) for exact local diff.
#   2. Verify whether the 1-line no_tlas_ret change also fixes unmodified efba1c8 (-O3) and ptxO1
#      when d_xyzTable lo32=0x08 (POS).
#   3. Test standalone repro_minimal.cu v3 (exact visibilityTest TLAS early-return pattern +
#      VMM positive epilogue pointers so ASLR never masks the bug).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step7_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating efba1c8 + no_tlas_ret (1-line change ONLY) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True)
vis_pos = efba.index("bool visibilityTest(")
old_tlas_call = "if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;"
old_vis_tail = "    return true;\n}"
assert old_tlas_call in efba[vis_pos:]

efba_no_tlas_ret = efba[:vis_pos] + efba[vis_pos:].replace(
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
(out / ".tmp_s7_efba_no_tlas_ret.cu").write_text(efba_no_tlas_ret)
print("Generated .tmp_s7_efba_no_tlas_ret.cu cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Dump full SASS of no_tlas_ret (PASS) and vis_nolights (FAIL) ==="
if [[ -f "$SCRIPT_DIR/.tmp_r6_no_tlas_ret.o" ]]; then
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r6_no_tlas_ret.o" > "$SCRIPT_DIR/no_tlas_ret_sass.txt"
    echo "Wrote no_tlas_ret_sass.txt ($(wc -l < "$SCRIPT_DIR/no_tlas_ret_sass.txt") lines)"
fi
if [[ -f "$SCRIPT_DIR/.tmp_r5_vis_nolights.o" ]]; then
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r5_vis_nolights.o" > "$SCRIPT_DIR/vis_nolights_sass.txt"
    echo "Wrote vis_nolights_sass.txt ($(wc -l < "$SCRIPT_DIR/vis_nolights_sass.txt") lines)"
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
echo "=== PART 2: Build efba_no_tlas_ret (-O3 & -Xptxas -O1) + repro_minimal v3 ==="
nvcc -o "$SCRIPT_DIR/.tmp_r7_efba_ntr.o"  -c "$SCRIPT_DIR/.tmp_s7_efba_no_tlas_ret.cu" -arch=sm_90 $BASE_FLAGS
nvcc -o "$SCRIPT_DIR/.tmp_r7_ptxO1_ntr.o" -c "$SCRIPT_DIR/.tmp_s7_efba_no_tlas_ret.cu" -arch=sm_90 $BASE_FLAGS -Xptxas -O1
nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r7_efba_ntr.o" \
    -o "$SCRIPT_DIR/.tmp_bin7_efba_ntr" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r7_ptxO1_ntr.o" \
    -o "$SCRIPT_DIR/.tmp_bin7_ptxO1_ntr" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread

nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro3_O3" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro3_fm" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=0 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro3_fm_noret" -lcuda

echo ""
echo "=== PART 3: SASS check (lightCount UR & epilogue reuse) ==="
for pair in "efba_ntr:.tmp_r7_efba_ntr.o:renderSamplesKernel" \
            "ptxO1_ntr:.tmp_r7_ptxO1_ntr.o:renderSamplesKernel" \
            "repro3_O3:.tmp_repro3_O3:miniKernel" \
            "repro3_fm:.tmp_repro3_fm:miniKernel"; do
    IFS=: read -r lbl f kn <<< "$pair"
    echo "--- SASS: $lbl ---"
    cuobjdump -sass "$SCRIPT_DIR/$f" > "$SCRIPT_DIR/.tmp_s7_chk.txt"
    python3 - "$SCRIPT_DIR/.tmp_s7_chk.txt" "$kn" << 'PYCHK'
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
print(f"  insns={len(insns)} bars=B{min(bars)}..B{max(bars)} ({len(bars)} total)")
for addr, a in insns:
    if re.search(r'ULDC\s+UR\d+,\s*c\[0x0\]\[0x288\]', a) or re.search(r'ISETP\.GE\.AND.*UR\d+', a):
        print(f"  {addr:05x}: {a}")
# Show epilogue ULDCs (last 120 instructions before last EXIT)
exits = [addr for addr, a in insns if "EXIT" in a]
last_e = max(exits) if exits else 0
for addr, a in insns:
    if last_e - 0xc00 <= addr <= last_e and "ULDC" in a:
        print(f"  epi {addr:05x}: {a}")
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 4: Running Step 7 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"

echo "============================================================"
echo "TEST 1: efba_no_tlas_ret (-O3 & -Xptxas -O1) with d_xyzTable lo32=0x08 (POS)"
echo "============================================================"
for name in efba_ntr ptxO1_ntr; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin7_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s7_out.txt --out-xyz /tmp/s7_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done

echo ""
echo "============================================================"
echo "TEST 2: Standalone repro_minimal.cu v3 (VMM positive pointers)"
echo "============================================================"
for name in repro3_O3 repro3_fm repro3_fm_noret; do
    echo "--- $name ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_${name}" 2>&1 \
        | grep -E "OK USE_EARLY_RET|Invalid __global__|at miniKernel|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
