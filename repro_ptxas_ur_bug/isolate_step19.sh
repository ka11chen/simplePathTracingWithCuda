#!/usr/bin/env bash
# Step 19 (100% single-file repro_h100_bsync_bug.cu — ONE single srun allocation, ~10s):
#   1. Verify single-file repro_h100_bsync_bug.cu across:
#      - Native uninstrumented crashes (-O3, --use_fast_math, -Xptxas -O1) vs PASS (-DUSE_FIX=1, off=4)
#      - compute-sanitizer --tool memcheck (-O3 FAIL vs -DUSE_FIX=1 PASS vs -Xptxas -O0 PASS)
#   2. MILLION-DOLLAR HARDWARE vs COMPILER TEST:
#      Run `-DPRINT_CLOCKS=1` at `-Xptxas -O0`, `-Xptxas -O1`, `-O3`, `--use_fast_math`, and `-DUSE_FIX=1`!
#      -> Does `-Xptxas -O0` ALSO escape BSYNC B0 in clock64(), or does `-O0` converge all 32 lanes?
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/step19_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
SRC="$SCRIPT_DIR/repro_h100_bsync_bug.cu"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH" >&2
    exit 1
fi
exec > >(tee "$OUT") 2>&1

echo "=== PART 1: Build single-file repro_h100_bsync_bug.cu in all modes ==="
nvcc -O3 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_O3" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_fm" -lcuda
nvcc -O3 -Xptxas -O1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_O1" -lcuda
nvcc -O3 -Xptxas -O0 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_O0" -lcuda
nvcc -O3 -DUSE_FIX=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_fix" -lcuda

nvcc -O3 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_clk_O3" -lcuda
nvcc -O3 --use_fast_math -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_clk_fm" -lcuda
nvcc -O3 -Xptxas -O1 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_clk_O1" -lcuda
nvcc -O3 -Xptxas -O0 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_clk_O0" -lcuda
nvcc -O3 -DUSE_FIX=1 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r19_clk_fix" -lcuda

echo ""
echo "=== PART 2: Inspect -Xptxas -O0 visibilityTest BREAKs (for comparison) ==="
cuobjdump -sass "$SCRIPT_DIR/.tmp_r19_clk_O0" > "$SCRIPT_DIR/.tmp_sass19_clk_O0.txt"
python3 - "$SCRIPT_DIR/.tmp_sass19_clk_O0.txt" << 'PYCHK'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
for l in pathlib.Path(sys.argv[1]).read_text().splitlines():
    if "Function :" in l: in_r = ("reproKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m:
        addr = int(m.group(1), 16)
        asm = re.sub(r'\s+', ' ', m.group(2).strip())
        if any(k in asm for k in ["BSSY", "BSYNC", "BREAK", "BMOV", "EXIT"]):
            print(f"  {addr:05x}: {asm}")
PYCHK

echo ""
echo "=== PART 3: Run all tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
echo "--- Native uninstrumented runs (NO compute-sanitizer) ---"
echo -n "  -O3       off=4:          "; "$SD/.tmp_r19_O3"  4          2>&1 || true
echo -n "  -O3       off=0x10000000: "; "$SD/.tmp_r19_O3"  0x10000000 2>&1 || true
echo -n "  -fm       off=0x10000000: "; "$SD/.tmp_r19_fm"  0x10000000 2>&1 || true
echo -n "  -ptxas O1 off=0x10000000: "; "$SD/.tmp_r19_O1"  0x10000000 2>&1 || true
echo -n "  -ptxas O0 off=0x10000000: "; "$SD/.tmp_r19_O0"  0x10000000 2>&1 || true
echo -n "  -DUSE_FIX off=0x10000000: "; "$SD/.tmp_r19_fix" 0x10000000 2>&1 || true

echo ""
echo "--- compute-sanitizer --tool memcheck (off=256) ---"
for m in O3 fm O1 O0 fix; do
    res=$(compute-sanitizer --tool memcheck "$SD/.tmp_r19_${m}" 256 2>&1 \
        | grep -E "Invalid __global__|ERROR SUMMARY" | head -n 1)
    echo "  [$m] $res"
done

echo ""
echo "--- MILLION-DOLLAR clock64() CONVERGENCE CHECK (native, off=4) ---"
for m in O3 fm O1 O0 fix; do
    echo -n "  [clk_${m}] "
    "$SD/.tmp_r19_clk_${m}" 4
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
