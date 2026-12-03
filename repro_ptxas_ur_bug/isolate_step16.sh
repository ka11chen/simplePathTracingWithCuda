#!/usr/bin/env bash
# Step 16 (100% standalone — ZERO repo dependencies! ONE single srun allocation, ~15s):
#   1. Inspect .tmp_sass15_v6_m0_syncwarp.txt around 01050..01130 (did ptxas emit WARPSYNC?).
#   2. Test on m0_ptxO1 (360 insns, B0..B4, 1 BREAK, FAIL):
#      - s16_m0_xyz4 / xyz8    : confirm offset 4 PASS vs offset 8 FAIL on m0_ptxO1
#      - s16_m0_fix / ptxO0    : confirm USE_FIX=1 and -Xptxas -O0 PASS on ANYHIT_MODE=0
#      - s16_m0_bar_warpsync   : inline PTX `asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");` after tracePath
#      - s16_m0_1warp_block    : 1-warp CTA dim3(8,4,1) = 32 threads total in entire GPU grid!
#      - s16_m0_1warp_syncthr  : 1-warp CTA + `__syncthreads();` after tracePath
#      - s16_m0_ts_trace       : clock64() timestamp table per lane (b0..b3 + after_tracePath) on same binary (off=4 prints table, off=256 verifies OOB!)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/step16_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== PART 1: Check v6_m0_syncwarp SASS around 01040..01140 ==="
if [[ -f "$SCRIPT_DIR/.tmp_sass15_v6_m0_syncwarp.txt" ]]; then
    python3 - "$SCRIPT_DIR/.tmp_sass15_v6_m0_syncwarp.txt" << 'PYDUMP'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
for l in pathlib.Path(sys.argv[1]).read_text().splitlines():
    if "Function :" in l: in_r = ("reproKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m:
        addr = int(m.group(1), 16)
        if 0x1040 <= addr <= 0x1140:
            asm = re.sub(r'\s+', ' ', m.group(2).strip())
            print(f"  {addr:05x}: {asm}")
PYDUMP
fi

echo ""
echo "=== Generating Step 16 standalone .cu variants from repro_v6.cu ==="
python3 - "$SCRIPT_DIR" << 'PYEOF'
import sys, pathlib
sd = pathlib.Path(sys.argv[1])
base = (sd / "repro_v6.cu").read_text()

# Allow passing xyz offset as argv[1] (default 0x100)
base_argv = base.replace(
    "int main() {",
    "int main(int argc, char **argv) {\n    size_t xyzOff = (argc > 1) ? (size_t)strtoull(argv[1], nullptr, 0) : 0x100;",
    1,
).replace(
    'allocVmmPos(sizeof(h_xyz), 0x0000700000000000ULL, 0x100)',
    'allocVmmPos(sizeof(h_xyz), 0x0000700000000000ULL, xyzOff)',
    1,
)
assert "xyzOff" in base_argv
(sd / ".tmp_s16_m0_argv.cu").write_text(base_argv)

# Inline PTX bar.warp.sync with memory clobber right after tracePath()
v_ws = base_argv.replace(
    "    float intensity = tracePath(sc, initRay, maxDepth, lane);",
    '    float intensity = tracePath(sc, initRay, maxDepth, lane);\n    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");',
    1,
)
(sd / ".tmp_s16_m0_bar_warpsync.cu").write_text(v_ws)

# 1-warp CTA (32 threads total in entire grid: dim3(8,4,1), no threadIdx.z != 1 check!)
v_1w = base_argv.replace(
    "    if (blockIdx.x != 0 || blockIdx.y != 0 || blockIdx.z != 0 || threadIdx.z != 1) return;\n",
    "",
    1,
).replace(
    "const int W = 8, H = 4, SPP = 4;",
    "const int W = 8, H = 4, SPP = 1;",
    1,
).replace(
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 4)>>>",
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>",
    1,
)
(sd / ".tmp_s16_m0_1warp.cu").write_text(v_1w)

# 1-warp CTA + __syncthreads() after tracePath()
v_1w_st = v_1w.replace(
    "    float intensity = tracePath(sc, initRay, maxDepth, lane);",
    "    float intensity = tracePath(sc, initRay, maxDepth, lane);\n    __syncthreads();",
    1,
)
(sd / ".tmp_s16_m0_1warp_syncthr.cu").write_text(v_1w_st)

# clock64() timestamp trace on 1-warp CTA (records b0..b3 entry + after_tracePath)
v_ts = v_1w.replace(
    "__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane) {",
    "__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane, unsigned long long *ts) {",
    1,
).replace(
    "    for (int i = 0; i < loopLim; i++) {",
    "    for (int i = 0; i < loopLim; i++) {\n        ts[lane * 6 + i] = clock64();",
    1,
).replace(
    "    double *accumX, double *accumY, double *accumZ, unsigned long long *counts) {",
    "    double *accumX, double *accumY, double *accumZ, unsigned long long *counts, unsigned long long *ts) {",
    1,
).replace(
    "    float intensity = tracePath(sc, initRay, maxDepth, lane);",
    "    float intensity = tracePath(sc, initRay, maxDepth, lane, ts);\n    ts[lane * 6 + 4] = clock64();",
    1,
).replace(
    "    cudaMemset(d_c, 0, np * sizeof(unsigned long long));",
    "    cudaMemset(d_c, 0, np * sizeof(unsigned long long));\n    unsigned long long *d_ts = nullptr;\n    cudaMalloc(&d_ts, 32 * 6 * sizeof(unsigned long long));\n    cudaMemset(d_ts, 0, 32 * 6 * sizeof(unsigned long long));",
    1,
).replace(
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c);",
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c, d_ts);",
    1,
).replace(
    '    printf("OK USE_FIX=%d ANYHIT_MODE=%d\\n", USE_FIX, ANYHIT_MODE);',
    """    unsigned long long h_ts[32 * 6];
    cudaMemcpy(h_ts, d_ts, sizeof(h_ts), cudaMemcpyDeviceToHost);
    unsigned long long t0 = h_ts[0];
    for (int l = 0; l < 32; l++) if (h_ts[l * 6] && h_ts[l * 6] < t0) t0 = h_ts[l * 6];
    printf("OK xyzOff=%zu (relative clock64 cycles from warp start):\\n", xyzOff);
    printf("lane | role  |     b0 |     b1 |     b2 |     b3 | after_tracePath\\n");
    for (int l = 0; l < 32; l++) {
        const char *role = ((0x0706048eU >> l) & 1U) ? "NEE  "
                         : ((l==0||l==15||l==16||l==22||l==23) ? "EXIT " : "DELTA");
        auto rel = [&](int k) -> long long { return h_ts[l*6+k] ? (long long)(h_ts[l*6+k] - t0) : -1; };
        printf("  %2d | %s | %6lld | %6lld | %6lld | %6lld | %6lld\\n",
               l, role, rel(0), rel(1), rel(2), rel(3), rel(4));
    }""",
    1,
)
(sd / ".tmp_s16_m0_ts.cu").write_text(v_ts)
print("Generated 5 Step 16 variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 2: Build Step 16 variants (-Xptxas -O1 --use_fast_math, ANYHIT_MODE=0) + SASS check ==="
SPECS=(
    "m0_argv:.tmp_s16_m0_argv.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_fix:.tmp_s16_m0_argv.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=1"
    "m0_ptxO0:.tmp_s16_m0_argv.cu:-O3 -Xptxas -O0 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_bar_ws:.tmp_s16_m0_bar_warpsync.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_1warp:.tmp_s16_m0_1warp.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_1w_st:.tmp_s16_m0_1warp_syncthr.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
    "m0_ts:.tmp_s16_m0_ts.cu:-O3 -Xptxas -O1 --use_fast_math -DANYHIT_MODE=0 -DUSE_FIX=0"
)

for spec in "${SPECS[@]}"; do
    IFS=: read -r name file flags <<< "$spec"
    nvcc $flags -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" \
        "$SCRIPT_DIR/$file" -o "$SCRIPT_DIR/.tmp_r16_${name}" -lcuda
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r16_${name}" > "$SCRIPT_DIR/.tmp_sass16_${name}.txt"
done

python3 - "$SCRIPT_DIR" << 'PYCHK'
import re, sys, pathlib
sd = pathlib.Path(sys.argv[1])
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
for name in ["m0_argv", "m0_fix", "m0_bar_ws", "m0_1warp", "m0_1w_st", "m0_ts"]:
    in_r = False
    insns = []
    for l in (sd / f".tmp_sass16_{name}.txt").read_text().splitlines():
        if "Function :" in l: in_r = ("reproKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
    lc_uses = [(ad, a) for ad, a in insns if "ISETP.GE.AND" in a and "UR" in a and ad < 0x1000]
    syn = [(ad, a) for ad, a in insns if any(k in a for k in ["WARPSYNC", "BAR.SYNC", "BSYNC B0"])]
    epi_ur8 = [(ad, a) for ad, a in insns if "ULDC" in a and "UR8" in a]
    print(f"[{name}] insns={len(insns)}")
    print("  early ISETP..UR:", [f"{ad:05x}:{a}" for ad, a in lc_uses[:2]])
    print("  BSYNC B0 / WARPSYNC / BAR.SYNC:", [f"{ad:05x}:{a}" for ad, a in syn])
    print("  ALL ULDC..UR8:", [f"{ad:05x}:{a}" for ad, a in epi_ur8])
PYCHK

echo ""
echo "=== PART 3: Running Step 16 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
run_mc() {
    local lbl="$1"; shift
    echo "--- $lbl ---"
    compute-sanitizer --tool memcheck "$@" 2>&1 \
        | grep -E "OK |Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 14 || true
}
run_mc "m0_xyz4 (off=4)"        "$SD/.tmp_r16_m0_argv" 4
run_mc "m0_xyz8 (off=8)"        "$SD/.tmp_r16_m0_argv" 8
run_mc "m0_fix (off=256)"       "$SD/.tmp_r16_m0_fix" 256
run_mc "m0_ptxO0 (off=256)"     "$SD/.tmp_r16_m0_ptxO0" 256
run_mc "m0_bar_ws (off=256)"    "$SD/.tmp_r16_m0_bar_ws" 256
run_mc "m0_1warp (off=256)"     "$SD/.tmp_r16_m0_1warp" 256
run_mc "m0_1w_st (off=256)"     "$SD/.tmp_r16_m0_1w_st" 256
run_mc "m0_ts (off=256, OOB?)"  "$SD/.tmp_r16_m0_ts" 256
echo "--- m0_ts (off=4, FULL clock64 timestamp table!) ---"
"$SD/.tmp_r16_m0_ts" 4
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
