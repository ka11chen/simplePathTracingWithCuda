#!/usr/bin/env bash
# Step 14 (100% standalone — ZERO repo src/include/build dependencies! ONE single srun allocation, ~15s):
#   Builds & tests standalone repro_v6.cu (with TRUE kOccMaskB2 + exact 9-node TLAS + s12_tables.cuh)
#   across ANYHIT_MODE=0..3 and compiler modes (--use_fast_math, -O3, -Xptxas -O1, -Xptxas -O0, USE_FIX=1).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/step14_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH" >&2
    exit 1
fi
exec > >(tee "$OUT") 2>&1

echo "=== PART 1: Build standalone repro_v6.cu variants (ZERO repo dependencies) ==="
SPECS=(
    "m0_fm:-O3 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_O3:-O3 -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_ptxO1:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m1_delay_fm:-O3 --use_fast_math -DANYHIT_MODE=1 -DUSE_FIX=0"
    "m2_loop_fm:-O3 --use_fast_math -DANYHIT_MODE=2 -DUSE_FIX=0"
    "m3_bvh_fm:-O3 --use_fast_math -DANYHIT_MODE=3 -DUSE_FIX=0"
    "m3_bvh_O3:-O3 -DANYHIT_MODE=3 -DUSE_FIX=0"
    "m3_bvh_ptxO1:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=3 -DUSE_FIX=0"
    "m3_bvh_ptxO0:-O3 -Xptxas -O0 --use_fast_math -DANYHIT_MODE=3 -DUSE_FIX=0"
    "m3_bvh_fix:-O3 --use_fast_math -DANYHIT_MODE=3 -DUSE_FIX=1"
)

NAMES=()
for spec in "${SPECS[@]}"; do
    IFS=: read -r name flags <<< "$spec"
    NAMES+=("$name")
    nvcc $flags -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" \
        "$SCRIPT_DIR/repro_v6.cu" -o "$SCRIPT_DIR/.tmp_r14_${name}" -lcuda
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r14_${name}" > "$SCRIPT_DIR/.tmp_sass14_${name}.txt"
done

echo ""
echo "=== PART 2: SASS inspection (barriers, lightCount UR, epilogue ULDC, BREAKs) ==="
python3 - "$SCRIPT_DIR" "${NAMES[@]}" << 'PYCHK'
import re, sys, pathlib
sd = pathlib.Path(sys.argv[1])
names = sys.argv[2:]
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
for name in names:
    in_r = False
    insns = []
    for l in (sd / f".tmp_sass14_{name}.txt").read_text().splitlines():
        if "Function :" in l: in_r = ("reproKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
    bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
    bmovs = sum(1 for _, a in insns if "BMOV" in a)
    brks = [(addr, a) for addr, a in insns if "BREAK" in a]
    lc_uses = [(addr, a) for addr, a in insns if "ISETP.GE.AND" in a and "UR" in a and addr < 0x1000]
    exits = [addr for addr, a in insns if "EXIT" in a]
    last_e = max(exits) if exits else 0
    epi_uldc = [(addr, a) for addr, a in insns if last_e - 0x600 <= addr <= last_e and "ULDC" in a]
    bstr = f"B{min(bars)}..B{max(bars)}({len(bars)})" if bars else "none"
    print(f"[{name}] insns={len(insns)} bars={bstr} BMOV={bmovs} BREAK={len(brks)}")
    print("  early ISETP..UR:", [f"{ad:05x}:{am}" for ad, am in lc_uses[:3]])
    print("  epi ULDC:", [f"{ad:05x}:{am}" for ad, am in epi_uldc])
    print("  last 4 BREAKs:", [f"{ad:05x}:{am}" for ad, am in brks[-4:]])
PYCHK

echo ""
echo "=== PART 3: Running Step 14 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
for name in "$@"; do
    echo "--- $name ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_r14_${name}" 2>&1 \
        | grep -E "OK USE_FIX|Invalid __global__|at reproKernel|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR" "${NAMES[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
