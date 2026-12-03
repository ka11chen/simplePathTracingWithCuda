#!/usr/bin/env bash
# Step 15 (100% standalone — ZERO repo dependencies! ONE single srun allocation, ~10s):
#   1. Dump COMPLETE SASS of m0_ptxO1 (360 insns, B0..B4, ONLY 1 BREAK, FAIL!) and CF of m0_fm (FAIL)
#      so we can inspect every single barrier/branch/predicate instruction by hand!
#   2. Test our minimal ~180-line, single-file, zero-geometry repro.cu across -O3, --use_fast_math,
#      -Xptxas -O1, WITH_B1_NEE=0, -Xptxas -O0, and USE_FIX=1.
#   3. Test adding `__syncwarp();` right after tracePath() returns in repro_v6.cu (m0_ptxO1).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/step15_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH" >&2
    exit 1
fi
exec > >(tee "$OUT") 2>&1

echo "=== PART 1: COMPLETE CF/barrier/ULDC SASS of m0_ptxO1 (360 insns, 1 BREAK, FAIL) & m0_fm (FAIL) ==="
python3 - "$SCRIPT_DIR/.tmp_sass14_m0_ptxO1.txt" "$SCRIPT_DIR/.tmp_sass14_m0_fm.txt" << 'PYDUMP'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')

def dump_cf(path, label, full_from=None):
    p = pathlib.Path(path)
    if not p.exists():
        print(f"MISSING: {path}")
        return
    print(f"--- {label} ---")
    in_r = False
    for l in p.read_text().splitlines():
        if "Function :" in l: in_r = ("reproKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m:
            addr = int(m.group(1), 16)
            a = re.sub(r'\s+', ' ', m.group(2).strip())
            if full_from is not None and addr >= full_from:
                print(f"  {addr:05x}: {a}")
            elif any(k in a for k in ["BSSY", "BSYNC", "BREAK", "BMOV", "BRA", "EXIT", "ULDC", "ISETP", "PLOP3", "SEL", "WARPSYNC"]):
                print(f"  {addr:05x}: {a}")

dump_cf(sys.argv[1], "m0_ptxO1 (FAIL, 360 insns, B0..B4, 1 BREAK) — CF + FULL [0x0900..end]", full_from=0x0900)
dump_cf(sys.argv[2], "m0_fm (FAIL, 360 insns, B0..B4, 2 BREAKs) — CF", full_from=None)
PYDUMP

echo ""
echo "=== PART 2: Build minimal single-file repro.cu + m0_syncwarp ==="
python3 - "$SCRIPT_DIR" << 'PYSW'
import sys, pathlib
sd = pathlib.Path(sys.argv[1])
src = (sd / "repro_v6.cu").read_text()
old = "    float intensity = tracePath(sc, initRay, maxDepth, lane);"
new = "    float intensity = tracePath(sc, initRay, maxDepth, lane);\n    __syncwarp();"
assert old in src
(sd / ".tmp_repro_v6_syncwarp.cu").write_text(src.replace(old, new, 1))
PYSW

SPECS=(
    "repro_O3:$SCRIPT_DIR/repro.cu:-O3 -DUSE_FIX=0 -DWITH_B1_NEE=1"
    "repro_fm:$SCRIPT_DIR/repro.cu:-O3 --use_fast_math -DUSE_FIX=0 -DWITH_B1_NEE=1"
    "repro_ptxO1:$SCRIPT_DIR/repro.cu:-O3 -Xptxas -O1 -DUSE_FIX=0 -DWITH_B1_NEE=1"
    "repro_no_b1:$SCRIPT_DIR/repro.cu:-O3 -DUSE_FIX=0 -DWITH_B1_NEE=0"
    "repro_ptxO0:$SCRIPT_DIR/repro.cu:-O3 -Xptxas -O0 -DUSE_FIX=0 -DWITH_B1_NEE=1"
    "repro_fix:$SCRIPT_DIR/repro.cu:-O3 -DUSE_FIX=1 -DWITH_B1_NEE=1"
    "v6_m0_syncwarp:$SCRIPT_DIR/.tmp_repro_v6_syncwarp.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
)

NAMES=()
for spec in "${SPECS[@]}"; do
    IFS=: read -r name src flags <<< "$spec"
    NAMES+=("$name")
    nvcc $flags -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" "$src" -o "$SCRIPT_DIR/.tmp_r15_${name}" -lcuda
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r15_${name}" > "$SCRIPT_DIR/.tmp_sass15_${name}.txt"
done

python3 - "$SCRIPT_DIR" "${NAMES[@]}" << 'PYCHK'
import re, sys, pathlib
sd = pathlib.Path(sys.argv[1])
names = sys.argv[2:]
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
for name in names:
    in_r = False
    insns = []
    for l in (sd / f".tmp_sass15_{name}.txt").read_text().splitlines():
        if "Function :" in l: in_r = ("reproKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
    bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
    brks = [(addr, a) for addr, a in insns if "BREAK" in a]
    lc_uses = [(addr, a) for addr, a in insns if "ISETP.GE.AND" in a and "UR" in a and addr < 0x1000]
    exits = [addr for addr, a in insns if "EXIT" in a]
    last_e = max(exits) if exits else 0
    epi_uldc = [(addr, a) for addr, a in insns if last_e - 0x600 <= addr <= last_e and "ULDC" in a]
    bstr = f"B{min(bars)}..B{max(bars)}({len(bars)})" if bars else "none"
    print(f"[{name}] insns={len(insns)} bars={bstr} BREAK={len(brks)}")
    print("  early ISETP..UR:", [f"{ad:05x}:{am}" for ad, am in lc_uses[:3]])
    print("  epi ULDC:", [f"{ad:05x}:{am}" for ad, am in epi_uldc])
    print("  BREAKs:", [f"{ad:05x}:{am}" for ad, am in brks])
PYCHK

echo ""
echo "=== PART 3: Running Step 15 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
for name in "$@"; do
    echo "--- $name ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_r15_${name}" 2>&1 \
        | grep -E "OK USE_FIX|Invalid __global__|at reproKernel|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR" "${NAMES[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
