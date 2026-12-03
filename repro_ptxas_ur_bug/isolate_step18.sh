#!/usr/bin/env bash
# Step 18 (100% standalone — ZERO repo dependencies! ONE single srun allocation, ~10s):
#   1. Pinpoint exact event ordering: log clock64() at after_B2, after_B1, b3, afterTP(EXIT), afterTP(DELTA)
#      for full, no_iter8, no_iter6, no_iter3, no_iter2, and USE_FIX=1.
#   2. Verify NATIVE uninstrumented crash (NO compute-sanitizer!) on m0_1warp using xyzOff=0x08000000 (3GB OOB).
#   3. Also test on m0_1warp with -O3 (no --use_fast_math) and -O3 --use_fast_math.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/step18_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 18 instrumented variant ==="
python3 - "$SCRIPT_DIR" << 'PYEOF'
import sys, pathlib
sd = pathlib.Path(sys.argv[1])
base = (sd / "repro_v6.cu").read_text()

# Base 1-warp argv + configurable OCC2..OCC6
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
assert old_mask in base

v1w = base.replace(old_mask, new_mask, 1).replace(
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
# Also allow huge xyzOff without mapping huge physical memory: map 1 granularity chunk at hint + (xyzOff & ~0xfff),
# wait: cuMemAddressReserve(va, sz, gran, hint, 0) — if xyzOff is 0x08000000 (128MB), just put it in `hint`!!
# Setting hint = 0x0000700000000000ULL + (xyzOff & ~(gran-1)), off = xyzOff & (gran-1) maps ONLY 2MB!
old_vmm = """    size_t sz = ((bytes + off + gran - 1) / gran) * gran;
    CUdeviceptr va = 0;
    cuMemAddressReserve(&va, sz, gran, (CUdeviceptr)hint, 0);
    CUmemGenericAllocationHandle h = 0;
    cuMemCreate(&h, sz, &prop, 0);
    cuMemMap(va, sz, 0, h, 0);
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = dev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(va, sz, &acc, 1);
    return (void *)(va + off);"""
new_vmm = """    size_t pageOff = off & (gran - 1);
    unsigned long long adjHint = hint + (off & ~(gran - 1));
    size_t sz = ((bytes + pageOff + gran - 1) / gran) * gran;
    CUdeviceptr va = 0;
    cuMemAddressReserve(&va, sz, gran, (CUdeviceptr)adjHint, 0);
    CUmemGenericAllocationHandle h = 0;
    cuMemCreate(&h, sz, &prop, 0);
    cuMemMap(va, sz, 0, h, 0);
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = dev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(va, sz, &acc, 1);
    return (void *)(va + pageOff);"""
assert old_vmm in v1w
v1w = v1w.replace(old_vmm, new_vmm, 1)
(sd / ".tmp_s18_native.cu").write_text(v1w)

# Timestamp version logging:
#   ts[lane*8 + 0..3] = b0..b3 entry
#   ts[lane*8 + 4]    = after_B2 (right after visibilityTest returns on b2)
#   ts[lane*8 + 5]    = after_B1 (right after if(rs.doNEE) closes on b2)
#   ts[lane*8 + 6]    = after_tracePath (right after BSYNC B0)
v_ts = v1w.replace(
    "__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane) {",
    "__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane, unsigned long long *ts) {",
    1,
).replace(
    "    for (int i = 0; i < loopLim; i++) {",
    "    for (int i = 0; i < loopLim; i++) {\n        ts[lane * 8 + i] = clock64();",
    1,
).replace(
    """        if (rs.doNEE) {
            Ray sr{{rs.sx, rs.sy, rs.sz}, {rs.dx, rs.dy, rs.dz}, curRay.wavelength};
            if (visibilityTest(sc, sr, rs.sdist, lane)) {
                intensity += throughput / (rs.sdist * rs.sdist + 1.0f);
            }
        }""",
    """        if (rs.doNEE) {
            Ray sr{{rs.sx, rs.sy, rs.sz}, {rs.dx, rs.dy, rs.dz}, curRay.wavelength};
            if (visibilityTest(sc, sr, rs.sdist, lane)) {
                intensity += throughput / (rs.sdist * rs.sdist + 1.0f);
            }
            if (i == 2) ts[lane * 8 + 4] = clock64();
        }
        if (i == 2) ts[lane * 8 + 5] = clock64();""",
    1,
).replace(
    "    double *accumX, double *accumY, double *accumZ, unsigned long long *counts) {",
    "    double *accumX, double *accumY, double *accumZ, unsigned long long *counts, unsigned long long *ts) {",
    1,
).replace(
    "    float intensity = tracePath(sc, initRay, maxDepth, lane);",
    "    float intensity = tracePath(sc, initRay, maxDepth, lane, ts);\n    ts[lane * 8 + 6] = clock64();",
    1,
).replace(
    "    cudaMemset(d_c, 0, np * sizeof(unsigned long long));",
    "    cudaMemset(d_c, 0, np * sizeof(unsigned long long));\n    unsigned long long *d_ts = nullptr;\n    cudaMalloc(&d_ts, 32 * 8 * sizeof(unsigned long long));\n    cudaMemset(d_ts, 0, 32 * 8 * sizeof(unsigned long long));",
    1,
).replace(
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c);",
    "reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 1)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c, d_ts);",
    1,
).replace(
    '    printf("OK USE_FIX=%d ANYHIT_MODE=%d\\n", USE_FIX, ANYHIT_MODE);',
    """    unsigned long long h_ts[32 * 8];
    cudaMemcpy(h_ts, d_ts, sizeof(h_ts), cudaMemcpyDeviceToHost);
    unsigned long long t0 = h_ts[0];
    for (int l = 0; l < 32; l++) if (h_ts[l * 8] && h_ts[l * 8] < t0) t0 = h_ts[l * 8];
    auto rel = [&](int l, int k) -> long long { return h_ts[l*8+k] ? (long long)(h_ts[l*8+k] - t0) : -1; };
    printf("  b2=%lld  after_B2(l1=%lld,l2=%lld,l18=%lld)  after_B1(l1=%lld,l4=%lld)  b3(l1=%lld,l4=%lld)  afterTP(EXIT0=%lld,NEE2=%lld,DELTA4=%lld)\\n",
           rel(1,2), rel(1,4), rel(2,4), rel(18,4), rel(1,5), rel(4,5), rel(1,3), rel(4,3), rel(0,6), rel(2,6), rel(4,6));""",
    1,
)
(sd / ".tmp_s18_ts.cu").write_text(v_ts)
print("Generated Step 18 variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Build Step 18 variants ==="
F="-O3 -Xptxas -O1 --use_fast_math -arch=sm_90 -std=c++17 -lineinfo -I$SCRIPT_DIR -DANYHIT_MODE=0"
nvcc $F -DUSE_FIX=0 "$SCRIPT_DIR/.tmp_s18_native.cu" -o "$SCRIPT_DIR/.tmp_r18_nat_O1" -lcuda
nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo -I"$SCRIPT_DIR" -DANYHIT_MODE=0 -DUSE_FIX=0 "$SCRIPT_DIR/.tmp_s18_native.cu" -o "$SCRIPT_DIR/.tmp_r18_nat_O3" -lcuda
nvcc $F -DUSE_FIX=1 "$SCRIPT_DIR/.tmp_s18_native.cu" -o "$SCRIPT_DIR/.tmp_r18_nat_fix" -lcuda

nvcc $F -DUSE_FIX=0 "$SCRIPT_DIR/.tmp_s18_ts.cu" -o "$SCRIPT_DIR/.tmp_r18_ts_full" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC6=0x04000000U "$SCRIPT_DIR/.tmp_s18_ts.cu" -o "$SCRIPT_DIR/.tmp_r18_ts_no_iter8" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC2=0U -DOCC6=0x00000002U "$SCRIPT_DIR/.tmp_s18_ts.cu" -o "$SCRIPT_DIR/.tmp_r18_ts_no_iter6" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC3=0U "$SCRIPT_DIR/.tmp_s18_ts.cu" -o "$SCRIPT_DIR/.tmp_r18_ts_no_iter3" -lcuda
nvcc $F -DUSE_FIX=0 -DOCC4=0U -DOCC5=0U "$SCRIPT_DIR/.tmp_s18_ts.cu" -o "$SCRIPT_DIR/.tmp_r18_ts_no_iter2" -lcuda
nvcc $F -DUSE_FIX=1 "$SCRIPT_DIR/.tmp_s18_ts.cu" -o "$SCRIPT_DIR/.tmp_r18_ts_fix" -lcuda

echo ""
echo "=== PART 2: Running Step 18 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
echo "--- NATIVE UNINSTRUMENTED CRASH TEST (NO compute-sanitizer!) ---"
echo -n "nat_O1  off=4:          "; "$SD/.tmp_r18_nat_O1"  4          2>&1 || true
echo -n "nat_O1  off=0x10000000: "; "$SD/.tmp_r18_nat_O1"  0x10000000 2>&1 || true
echo -n "nat_O3  off=0x10000000: "; "$SD/.tmp_r18_nat_O3"  0x10000000 2>&1 || true
echo -n "nat_fix off=0x10000000: "; "$SD/.tmp_r18_nat_fix" 0x10000000 2>&1 || true

echo ""
echo "--- EXACT EVENT ORDERING (b2 -> after_B2 -> after_B1 -> b3 -> afterTP) [native, off=4] ---"
for name in full no_iter8 no_iter6 no_iter3 no_iter2 fix; do
    echo "[$name]"
    "$SD/.tmp_r18_ts_${name}" 4
done

echo ""
echo "--- VERIFY ts_full & ts_no_iter8 STILL OOB AT off=256 (compute-sanitizer) ---"
for name in full no_iter8 no_iter6 no_iter3 no_iter2 fix; do
    res=$(compute-sanitizer --tool memcheck "$SD/.tmp_r18_ts_${name}" 256 2>&1 \
        | grep -E "Invalid __global__|ERROR SUMMARY" | head -n 1)
    echo "  [ts_${name}] $res"
done
' _ "$SCRIPT_DIR"

echo ""
echo "=== DONE. Output saved to $OUT ==="
