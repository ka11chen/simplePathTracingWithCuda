#!/usr/bin/env bash
# Step 9 (ONE single srun allocation, ~15s):
#   1. Print exact barrier SASS diff between vis_nolights (FAIL) and tlas_1level (PASS).
#   2. Build & test repro_minimal.cu v5 (exact 9-node TLAS divergence trace from block (43,97,5)
#      warp z=1 bounce 2) across -O3, -O3 --use_fast_math, -Xptxas -O1, -Xptxas -O0, and USE_EARLY_RET=0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step9_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH" >&2
    exit 1
fi
exec > >(tee "$OUT") 2>&1

echo "=== PART 1: Exact barrier diff: vis_nolights (FAIL) vs tlas_1level (PASS) ==="
if [[ -f "$SCRIPT_DIR/.tmp_r8_tlas_1level.o" && -f "$SCRIPT_DIR/vis_nolights_sass.txt" ]]; then
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r8_tlas_1level.o" > "$SCRIPT_DIR/tlas_1level_sass.txt"
    python3 - "$SCRIPT_DIR/vis_nolights_sass.txt" "$SCRIPT_DIR/tlas_1level_sass.txt" << 'PYDIFF'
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
print(f"vis_nolights (FAIL): {len(a)} ops; tlas_1level (PASS): {len(b)} ops")
sm = difflib.SequenceMatcher(None, [x[2] for x in a], [x[2] for x in b])
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == 'equal': continue
    print(f"--- {tag} ---")
    for k in range(i1, i2): print(f"  - FAIL {a[k][0]:05x}: {a[k][1]}")
    for k in range(j1, j2): print(f"  + PASS {b[k][0]:05x}: {b[k][1]}")
PYDIFF
fi

echo ""
echo "=== PART 2: Build repro_minimal.cu v5 ==="
nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro5_O3" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro5_fm" -lcuda
nvcc -O3 -Xptxas -O1 -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro5_O1" -lcuda
nvcc -O3 -Xptxas -O0 -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=1 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro5_O0" -lcuda
nvcc -O3 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -DUSE_EARLY_RET=0 "$SCRIPT_DIR/repro_minimal.cu" -o "$SCRIPT_DIR/.tmp_repro5_noret" -lcuda

echo ""
echo "=== PART 3: Inspect repro5_fm SASS (barriers, BREAKs, lightCount UR, epilogue ULDC) ==="
cuobjdump -sass "$SCRIPT_DIR/.tmp_repro5_fm" > "$SCRIPT_DIR/.tmp_repro5_fm_sass.txt"
python3 - "$SCRIPT_DIR/.tmp_repro5_fm_sass.txt" << 'PYCHK'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = ("miniKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
print(f"repro5_fm: insns={len(insns)} bars=B{min(bars)}..B{max(bars)} ({len(bars)} total)")
for addr, a in insns:
    if any(k in a for k in ["BSSY", "BSYNC", "BREAK", "ULDC", "ISETP.GE.AND", "EXIT"]):
        print(f"  {addr:05x}: {a}")
PYCHK

echo ""
echo "=== PART 4: Running repro5 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
for name in repro5_O3 repro5_fm repro5_O1 repro5_O0 repro5_noret; do
    echo "--- $name ---"
    compute-sanitizer --tool memcheck "$SD/.tmp_${name}" 2>&1 \
        | grep -E "OK USE_EARLY_RET|Invalid __global__|at miniKernel|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
