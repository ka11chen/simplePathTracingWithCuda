#!/usr/bin/env bash
# Step 17 (100% standalone — ZERO repo dependencies! ONE single srun allocation, ~10s):
#   1. Exact SASS diff between m0_argv (360 insns, FAIL) and m0_fix (368 insns, PASS).
#   2. Exact clock64() per TLAS iteration (iter 0..8) in m0_ts (off=4) vs m0_fix_ts (off=4)
#      to pinpoint the EXACT TLAS iteration where the 5 EXIT lanes escape BSYNC B0 at cycle ~16,007!
#   3. Knock out occlusion on iter 2 / iter 3 / iter 6 / iter 8 (1-bit mask edits, ZERO SASS change!)
#      to isolate the exact iteration triggering B0 release.
#   4. Native uninstrumented run (NO compute-sanitizer) with xyzOff=0x100000 to verify native crash.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/step17_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== PART 1: Exact SASS diff: m0_argv (FAIL, 360 insns) vs m0_fix (PASS, 368 insns) ==="
if [[ -f "$SCRIPT_DIR/.tmp_sass16_m0_argv.txt" && -f "$SCRIPT_DIR/.tmp_sass16_m0_fix.txt" ]]; then
    python3 - "$SCRIPT_DIR/.tmp_sass16_m0_argv.txt" "$SCRIPT_DIR/.tmp_sass16_m0_fix.txt" << 'PYDIFF'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
for path, lbl in [(sys.argv[1], "m0_argv (FAIL)"), (sys.argv[2], "m0_fix (PASS)")]:
    print(f"--- {lbl} [0x0c80..0x1140] ---")
    in_r = False
    for l in pathlib.Path(path).read_text().splitlines():
        if "Function :" in l: in_r = ("reproKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m:
            addr = int(m.group(1), 16)
            if 0x0c80 <= addr <= 0x1140:
                asm = re.sub(r'\s+', ' ', m.group(2).strip())
                print(f"  {addr:05x}: {asm}")
PYDIFF
fi

echo ""
echo "=== Generating Step 17 variants ==="
python3 - "$SCRIPT_DIR" << 'PYEOF'
import sys, pathlib
sd = pathlib.Path(sys.argv[1])
base = (sd / "repro_v6.cu").read_text()

# Base 1-warp argv version
v1w = base.replace(
    "int main() {",
    "int main(int argc, char **argv) {\n    size_t xyzOff = (argc > 1) ? (size_t)strtoull(argv[1], nullptr, 0) : 0x100;",
    1,
).replace(
    "allocVmmPos(sizeof(h_xyz), 0x0000700000000000ULL, 0x100)",
    "allocVmmPos(sizeof(h_xyz), 0x0000700000000000ULL, xyzOff)",
    1,
).replace(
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

# 1. Version with runtime-configurable kOccMask (passed via SceneView? No, macro override!)
# Allow overriding kOccMask via compile-time macros OCC2..OCC6!
old_mask = """    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, 0x00000400U, 0x00020088U,
        0x01000000U, 0x02040000U, 0x04000002U, 0x00000000U
    };"""
new_mask = """#ifndef OCC2
#define OCC2 0x00000400U
#endif
#ifndef OCC3
#define OCC3 0x00020088U
#endif
#ifndef OCC4
#define OCC4 0x01000000U
#endif
#ifndef OCC5
#define OCC5 0x02040000U
#endif
#ifndef OCC6
#define OCC6 0x04000002U
#endif
    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, OCC2, OCC3,
        OCC4, OCC5, OCC6, 0x00000000U
    };"""
assert old_mask in v1w
v_mask = v1w.replace(old_mask, new_mask, 1)
(sd / ".tmp_s17_mask.cu").write_text(v_mask)

# 2. Detailed clock64() trace per bounce AND per bounce-2 TLAS iteration (0..9)
#    Slots per lane (16 ull): [0..3]=b0..b3 entry, [4]=after_tracePath, [5..14]=b2 TLAS iter 0..9 entry
v_ts = v1w.replace(
    "__device__ __forceinline__ bool visibilityTest(const SceneView &sc, const Ray &sr, float dist, int lane) {",
    "__device__ __forceinline__ bool visibilityTest(const SceneView &sc, const Ray &sr, float dist, int lane, int bounce, unsigned long long *ts) {",
    1,
).replace(
    "        while (sp > 0) {",
    "        int tIter = 0;\n        while (sp > 0) {\n            if (bounce == 2 && tIter < 10) ts[lane * 16 + 5 + tIter] = clock64();\n            tIter++;",
    1,
).replace(
    "__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane) {",
    "__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane, unsigned long long *ts) {",
    1,
).replace(
    "    for (int i = 0; i < loopLim; i++) {",
    "    for (int i = 0; i < loopLim; i++) {\n        ts[lane * 16 + i] = clock64();",
    1,
).replace(
    "if (visibilityTest(sc, sr, rs.sdist, lane))",
    "if (visibilityTest(sc, sr, rs.sdist, lane, i, ts))",
    1,
).replace(
    "    double *accumX, double *accumY, double *accumZ, unsigned long long *counts) {",
    "    double *accumX, double *accumY, double *accumZ, unsigned long long *counts, unsigned long long *ts) {",
    1,
).replace(
    "    float intensity = tracePath(sc, initRay, maxDepth, lane);",
    "    float intensity = tracePath(sc, initRay, maxDepth, lane, ts);\n    ts[lane * 16 + 4] = clock64();",
    1,
).replace(
    "    cudaMemset(d_c, 0, np * sizeof(unsigned long long));",
    "    cudaMemset(d_c, 0, np * sizeof(unsigned long long));\n    unsigned long long *d_ts = nullptr;\n    cudaMalloc(&d_ts, 32 * 16 * sizeof(unsigned long long));\n    cudaMemset(d_ts, 0, 32 * 16 * sizeof(unsigned long long));",
    1,
).replace(
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c);",
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c, d_ts);",
    1,
).replace(
    '    printf("OK USE_FIX=%d ANYHIT_MODE=%d\\n", USE_FIX, ANYHIT_MODE);',
    """    unsigned long long h_ts[32 * 16];
    cudaMemcpy(h_ts, d_ts, sizeof(h_ts), cudaMemcpyDeviceToHost);
    unsigned long long t0 = h_ts[0];
    for (int l = 0; l < 32; l++) if (h_ts[l * 16] && h_ts[l * 16] < t0) t0 = h_ts[l * 16];
    printf("OK USE_FIX=%d xyzOff=%zu\\n", USE_FIX, xyzOff);
    printf("lane | role  |    b2 |   b3 | afterTP | it0   it1   it2   it3   it4   it5   it6   it7   it8\\n");
    for (int l = 0; l < 32; l++) {
        bool isN = ((0x0706048eU >> l) & 1U) != 0U;
        bool isE = (l==0||l==15||l==16||l==22||l==23);
        if (!isN && !isE && l != 4) continue;
        const char *role = isN ? "NEE  " : (isE ? "EXIT " : "DELTA");
        auto rel = [&](int k) -> long long { return h_ts[l*16+k] ? (long long)(h_ts[l*16+k] - t0) : -1; };
        printf("  %2d | %s | %5lld | %5lld | %7lld |", l, role, rel(2), rel(3), rel(4));
        for (int it = 0; it < 9; it++) printf(" %5lld", rel(5 + it));
        printf("\\n");
    }""",
    1,
)
(sd / ".tmp_s17_ts_iters.cu").write_text(v_ts)
print("Generated Step 17 variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 2: Build Step 17 variants (-Xptxas -O1 --use_fast_math, ANYHIT_MODE=0) ==="
F="-O3 -Xptxas -O1 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -I$SCRIPT_DIR -DANYHIT_MODE=0"
nvcc $F -DUSE_FIX=0 "$SCRIPT_DIR/.tmp_s17_ts_iters.cu" -o "$SCRIPT_DIR/.tmp_r17_ts_bug" -lcuda
nvcc $F -DUSE_FIX=1 "$SCRIPT_DIR/.tmp_s17_ts_iters.cu" -o "$SCRIPT_DIR/.tmp_r17_ts_fix" -lcuda
# Mask ablations (exact same code, only kOccMask bits changed!):
#   full:        OCC2=0x400 (iter6:l10), OCC3=0x20088 (iter3:l3,7,17), OCC4=0x1000000 (iter2:l24), OCC5=0x2040000 (iter2:l18,25), OCC6=0x4000002 (iter6:l26, iter8:l1)
nvcc $F -DUSE_FIX=0 "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_full" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC6=0x04000000U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_no_iter8" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC2=0U -DOCC6=0x00000002U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_no_iter6" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC3=0U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_no_iter3" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC4=0U -DOCC5=0U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_no_iter2" -lcuda
# Only iter 2 breaks (no iter 3, 6, 8)
nvcc $F -DUSE_FIX=0 -DOCC2=0U -DOCC3=0U -DOCC6=0U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_only_iter2" -lcuda
# Only iter 6 breaks (no iter 2, 3, 8)
nvcc $F -DUSE_FIX=0 -DOCC3=0U -DOCC4=0U -DOCC5=0U -DOCC6=0x04000000U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_only_iter6" -lcuda
# Only iter 8 breaks (1 single lane, lane 1, breaks!)
nvcc $F -DUSE_FIX=0 -DOCC2=0U -DOCC3=0U -DOCC4=0U -DOCC5=0U -DOCC6=0x00000002U "$SCRIPT_DIR/.tmp_s17_mask.cu" -o "$SCRIPT_DIR/.tmp_r17_only_iter8" -lcuda

echo ""
echo "=== PART 3: Running Step 17 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
echo "--- ts_bug (off=256, verify OOB under memcheck) ---"
compute-sanitizer --tool memcheck "$SD/.tmp_r17_ts_bug" 256 2>&1 \
    | grep -E "Invalid __global__|by thread|Address 0x|ERROR SUMMARY" | head -n 8 || true
echo "--- ts_bug (off=4, FULL per-iteration clock64 timeline!) ---"
"$SD/.tmp_r17_ts_bug" 4
echo "--- ts_fix (off=4, USE_FIX=1 timeline!) ---"
"$SD/.tmp_r17_ts_fix" 4

echo ""
echo "--- Native uninstrumented test (NO compute-sanitizer!) ---"
echo -n "native off=4:       "; "$SD/.tmp_r17_full" 4 2>&1 || true
echo -n "native off=0x100000: "; "$SD/.tmp_r17_full" 0x100000 2>&1 || true

echo ""
echo "--- Occlusion iteration ablation (compute-sanitizer, off=256) ---"
for name in full no_iter8 no_iter6 no_iter3 no_iter2 only_iter2 only_iter6 only_iter8; do
    res=$(compute-sanitizer --tool memcheck "$SD/.tmp_r17_${name}" 256 2>&1 \
        | grep -E "Invalid __global__|ERROR SUMMARY" | head -n 2 | tr "\n" " ")
    echo "  [$name] $res"
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
