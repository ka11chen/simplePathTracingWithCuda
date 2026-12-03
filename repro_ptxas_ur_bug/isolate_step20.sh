#!/usr/bin/env bash
# Step 20 (ONE single srun allocation, ~30s):
#   1. Exhaustive line-by-line -Xptxas -O0 SASS CFG/barrier/CS2R audit (clk_O0 + uninstrumented O0).
#   2. Dynamic __activemask() check before BSSY B0, at b0..b3, and after BSYNC B0 (-O1, -O3, -O0, USE_FIX=1).
#   3. Discover available CUDA toolkits (`module avail cuda`, /usr/local/cuda*, apptainer) & test any extra ptxas/nvcc versions.
#   4. Real-renderer (670461a) VMM determinism test across 4 low-32-bit patterns (small/large POS/NEG)
#      for d_xyzTable, d_accumX/Y/Z, d_counts + live-UR SASS audit of 670461a!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step20_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
SRC="$SCRIPT_DIR/repro_h100_bsync_bug.cu"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 20 sources (activemask probe + 670461a host-only VMM harness) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib, tarfile, io

repo = pathlib.Path(sys.argv[1])
sd   = pathlib.Path(sys.argv[2])

# 1. Dynamic __activemask() variant of repro_h100_bsync_bug.cu
src = (sd / "repro_h100_bsync_bug.cu").read_text()
# Replace PRINT_CLOCKS recording with __activemask() recording (slots [0]=pre, [1..4]=b0..b3, [5]=afterTP)
am = src.replace(
    "unsigned long long *ts) {",
    "unsigned int *masks) {",
).replace(
    "(void)ts;",
    "(void)masks;",
).replace(
    "#if PRINT_CLOCKS\n        ts[lane * 8 + i] = clock64();\n#endif",
    "masks[lane * 8 + 1 + i] = __activemask();",
).replace(
    "#if PRINT_CLOCKS\n            if (i == 2) ts[lane * 8 + 4] = clock64();\n#endif",
    "/* b2 after vis */",
).replace(
    "#if PRINT_CLOCKS\n        if (i == 2) ts[lane * 8 + 5] = clock64();\n#endif",
    "/* b2 after nee */",
).replace(
    "float intensity = tracePath(sc, initRay, maxDepth, lane, ts);\n#if PRINT_CLOCKS\n    ts[lane * 8 + 6] = clock64();\n#endif",
    "masks[lane * 8 + 0] = __activemask();\n    float intensity = tracePath(sc, initRay, maxDepth, lane, masks);\n    masks[lane * 8 + 5] = __activemask();",
).replace(
    "unsigned long long *d_ts = nullptr;\n    cudaMalloc(&d_ts, 32 * 8 * sizeof(unsigned long long));",
    "unsigned int *d_masks = nullptr;\n    cudaMalloc(&d_masks, 32 * 8 * sizeof(unsigned int));",
).replace(
    "cudaMemset(d_ts, 0, 32 * 8 * sizeof(unsigned long long));",
    "cudaMemset(d_masks, 0, 32 * 8 * sizeof(unsigned int));",
).replace(
    "d_c, d_ts);",
    "d_c, d_masks);",
)
# Replace output block
old_out_start = am.index("#if PRINT_CLOCKS")
old_out_end   = am.index("    return 0;\n}")
new_out = """    unsigned int h_m[32 * 8];
    cudaMemcpy(h_m, d_masks, sizeof(h_m), cudaMemcpyDeviceToHost);
    bool allPreFull = true, allB0Full = true;
    for (int l = 0; l < 32; l++) {
        if (h_m[l * 8 + 0] != 0xffffffffU) allPreFull = false;
        if (h_m[l * 8 + 1] != 0xffffffffU) allB0Full = false;
    }
    printf("AM USE_FIX=%d allPre=0xffffffff:%d allB0=0xffffffff:%d | afterTP: EXIT0=0x%08x EXIT15=0x%08x NEE1=0x%08x NEE2=0x%08x DELTA4=0x%08x | b3: NEE1=0x%08x DELTA4=0x%08x\\n",
           USE_FIX, allPreFull ? 1 : 0, allB0Full ? 1 : 0,
           h_m[0*8+5], h_m[15*8+5], h_m[1*8+5], h_m[2*8+5], h_m[4*8+5],
           h_m[1*8+4], h_m[4*8+4]);
"""
am = am[:old_out_start] + new_out + am[old_out_end:]
(sd / ".tmp_s20_activemask.cu").write_text(am)

# 2. Extract 670461a into .tmp_det_670461a/ and apply HOST-ONLY VMM patch to d_xyzTable + d_accumX/Y/Z + d_counts
det_dir = sd / ".tmp_det_670461a"
if det_dir.exists():
    import shutil
    shutil.rmtree(det_dir)
det_dir.mkdir(parents=True)
tar_bytes = subprocess.check_output(["git", "-C", str(repo), "archive", "670461a"])
with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
    tf.extractall(det_dir)

vmm_helper = """
#include <cuda.h>
static void *vmmAllocAt(size_t bytes, unsigned long long baseHint, size_t off) {
    cuInit(0);
    CUdevice dev = 0;
    cuDeviceGet(&dev, 0);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    size_t pageOff = off & (gran - 1);
    unsigned long long adjHint = baseHint + (off & ~(gran - 1));
    size_t sz = ((bytes + pageOff + gran - 1) / gran) * gran;
    CUdeviceptr va = 0;
    CUresult r = cuMemAddressReserve(&va, sz, gran, (CUdeviceptr)adjHint, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "VMM reserve failed %d\\n", (int)r); exit(1); }
    CUmemGenericAllocationHandle h = 0;
    r = cuMemCreate(&h, sz, &prop, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "VMM create failed %d\\n", (int)r); exit(1); }
    r = cuMemMap(va, sz, 0, h, 0);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "VMM map failed %d\\n", (int)r); exit(1); }
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = dev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cuMemSetAccess(va, sz, &acc, 1);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "VMM access failed %d\\n", (int)r); exit(1); }
    return (void *)(va + pageOff);
}
static unsigned long long envU64(const char *k, unsigned long long defVal) {
    const char *v = getenv(k);
    return (v && *v) ? strtoull(v, nullptr, 0) : defVal;
}
"""

# Patch gpu_scene.cu (HOST ONLY: d_xyzTable placed via VMM; skip cudaFree(scene->d_xyzTable))
gs_path = det_dir / "src" / "gpu_scene.cu"
gs = gs_path.read_text()
assert "scene->d_xyzTable = uploadVector(h_xyz);" in gs
assert '#include "gpu_scene.cuh"' in gs
gs = gs.replace('#include "gpu_scene.cuh"', '#include "gpu_scene.cuh"\n' + vmm_helper, 1)
gs = gs.replace(
    "    scene->d_xyzTable = uploadVector(h_xyz);",
    """    {
        unsigned long long hBase = envU64("VMM_HINT", 0x0000700000000000ULL);
        size_t hOff = (size_t)envU64("VMM_OFF", 8ULL);
        size_t bytes = h_xyz.size() * sizeof(GpuColorXYZ);
        scene->d_xyzTable = vmmAllocAt(bytes, hBase, hOff);
        cudaMemcpy(scene->d_xyzTable, h_xyz.data(), bytes, cudaMemcpyHostToDevice);
        fprintf(stderr, "[VMM_670461a] d_xyzTable=%p (lo32=0x%08x)\\n",
                scene->d_xyzTable, (unsigned int)(uintptr_t)scene->d_xyzTable);
    }""",
    1,
).replace(
    "    cudaFree(scene->d_xyzTable);",
    "    /* VMM-mapped d_xyzTable kept until process exit */",
    1,
)
gs_path.write_text(gs)

# Patch gpu_render.cu (HOST ONLY: d_accumX/Y/Z + d_counts placed via VMM at same low-32 pattern; ZERO device edits!)
gr_path = det_dir / "src" / "gpu_render.cu"
gr = gr_path.read_text()
gr = gr.replace(
    "/* ==================== Host Session & Entry Points ==================== */",
    "/* ==================== Host Session & Entry Points ==================== */\n" + vmm_helper,
    1,
)
old_allocs = """    CUDA_CHECK(cudaMalloc(&sess->d_accumX, np * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sess->d_accumY, np * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sess->d_accumZ, np * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sess->d_counts, np * sizeof(unsigned long long)));"""
new_allocs = """    {
        unsigned long long hBase = envU64("VMM_HINT", 0x0000700000000000ULL);
        size_t hOff = (size_t)envU64("VMM_OFF", 8ULL);
        sess->d_accumX = (double *)vmmAllocAt(np * sizeof(double), hBase + 0x01000000ULL, hOff);
        sess->d_accumY = (double *)vmmAllocAt(np * sizeof(double), hBase + 0x02000000ULL, hOff);
        sess->d_accumZ = (double *)vmmAllocAt(np * sizeof(double), hBase + 0x03000000ULL, hOff);
        sess->d_counts = (unsigned long long *)vmmAllocAt(np * sizeof(unsigned long long), hBase + 0x04000000ULL, hOff);
        fprintf(stderr, "[VMM_670461a] d_accumX=%p d_accumY=%p d_accumZ=%p d_counts=%p\\n",
                (void *)sess->d_accumX, (void *)sess->d_accumY, (void *)sess->d_accumZ, (void *)sess->d_counts);
    }"""
assert old_allocs in gr
gr = gr.replace(old_allocs, new_allocs, 1).replace(
    "    cudaFree(sess->d_accumX);\n    cudaFree(sess->d_accumY);\n    cudaFree(sess->d_accumZ);\n    cudaFree(sess->d_counts);",
    "    /* VMM-mapped accum/counts kept until process exit */",
    1,
)
gr_path.write_text(gr)
print("Generated Step 20 activemask probe and 670461a VMM harness cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Exhaustive Line-by-Line -Xptxas -O0 SASS Audit ==="
nvcc -O3 -Xptxas -O0 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r20_clk_O0" -lcuda
nvcc -O3 -Xptxas -O0 -DPRINT_CLOCKS=0 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r20_O0" -lcuda
cuobjdump -sass "$SCRIPT_DIR/.tmp_r20_clk_O0" > "$SCRIPT_DIR/.tmp_sass20_clk_O0.txt"
cuobjdump -sass "$SCRIPT_DIR/.tmp_r20_O0"     > "$SCRIPT_DIR/.tmp_sass20_O0.txt"

python3 - "$SCRIPT_DIR/.tmp_sass20_clk_O0.txt" "$SCRIPT_DIR/.tmp_sass20_O0.txt" << 'PYAUDIT'
import re, sys, pathlib
from collections import deque

pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')

def audit(path, label):
    in_r = False
    insns = []
    for l in pathlib.Path(path).read_text().splitlines():
        if "Function :" in l: in_r = ("reproKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
    idx_of = {ad: i for i, (ad, _) in enumerate(insns)}
    adj = [[] for _ in range(len(insns))]
    for i, (ad, a) in enumerate(insns):
        pred = a.startswith("@")
        if "EXIT" in a:
            if pred and i + 1 < len(insns): adj[i].append(i + 1)
            continue
        m_bra = re.search(r'\bBRA\b.*?\b0x([0-9a-fA-F]+)', a)
        if m_bra:
            tgt = int(m_bra.group(1), 16)
            if tgt in idx_of: adj[i].append(idx_of[tgt])
            if pred and i + 1 < len(insns): adj[i].append(i + 1)
            continue
        if i + 1 < len(insns): adj[i].append(i + 1)

    outer = max(
        [(i, ad, m.group(1), int(m.group(2), 16))
         for i, (ad, a) in enumerate(insns)
         for m in [re.match(r'BSSY (B\d+), 0x([0-9a-fA-F]+)', a)] if m],
        key=lambda x: x[3] - x[1]
    )
    oi, oad, ob, otgt = outer
    print(f"--- Audit: {label} (insns={len(insns)}, outer {ob} at {oad:05x} -> {otgt:05x}) ---")
    print("  CF before outer BSSY:")
    for ad, a in insns[:oi+1]:
        if any(k in a for k in ["BRA", "EXIT", "BSSY", "BSYNC", "BREAK", "BMOV"]):
            print(f"    {ad:05x}: {a}")
    print(f"  ALL insns mentioning {ob}:")
    for ad, a in insns:
        if re.search(rf'\b{ob}\b', a):
            print(f"    {ad:05x}: {a}")
    # Check all BRA targeting >= otgt-0x20 from inside [oi+1 .. idx_of[otgt]]
    bsync_nodes = {i for i, (ad, a) in enumerate(insns) if f"BSYNC {ob}" in a and ad < otgt}
    seen = {oi + 1}
    q = deque([oi + 1])
    escaped = []
    while q:
        u = q.popleft()
        if u in bsync_nodes: continue
        if insns[u][0] >= otgt or "EXIT" in insns[u][1]:
            escaped.append((insns[u][0], insns[u][1]))
            continue
        for v in adj[u]:
            if v not in seen:
                seen.add(v); q.append(v)
    print(f"  Paths escaping {ob} without BSYNC {ob}: {len(escaped)} {escaped[:5]}")

    # Check nested same-barrier BSSY Bk reachable before BSYNC/BREAK/BMOV Bk
    nested = []
    for i, (ad, a) in enumerate(insns):
        m = re.match(r'BSSY (B\d+), 0x([0-9a-fA-F]+)', a)
        if not m: continue
        bk = m.group(1)
        vis = {i + 1}
        qq = deque([i + 1])
        while qq:
            u = qq.popleft()
            ua = insns[u][1]
            if re.search(rf'\b(BSYNC|BREAK)\b.*\b{bk}\b', ua) or re.search(rf'BMOV\.32\.CLEAR.*,\s*{bk}\b', ua):
                continue
            if re.match(rf'BSSY {bk},', ua):
                nested.append((ad, bk, insns[u][0], ua))
                continue
            for v in adj[u]:
                if v not in vis:
                    vis.add(v); qq.append(v)
    print(f"  Nested same-barrier BSSY Bk: {len(nested)} {nested[:5]}")

    # Print all CS2R (clock64) locations relative to outer BSSY/BSYNC
    cs2rs = [(ad, a) for ad, a in insns if "CS2R" in a]
    if cs2rs:
        print(f"  All CS2R (clock64) ops ({len(cs2rs)}):")
        for ad, a in cs2rs:
            pos = "BEFORE_B0" if ad < oad else ("INSIDE_B0" if ad < otgt else "AFTER_BSYNC_B0")
            print(f"    {ad:05x} [{pos}]: {a}")

audit(sys.argv[1], "clk_O0 (-Xptxas -O0 -DPRINT_CLOCKS=1)")
audit(sys.argv[2], "uninstrumented O0 (-Xptxas -O0)")
PYAUDIT

echo ""
echo "=== PART 2: Build __activemask() probes + check SASS ==="
AM_SRC="$SCRIPT_DIR/.tmp_s20_activemask.cu"
nvcc -O3 -Xptxas -O1 --use_fast_math -arch=sm_90 -std=c++17 -DUSE_FIX=0 "$AM_SRC" -o "$SCRIPT_DIR/.tmp_r20_am_O1" -lcuda
nvcc -O3 -arch=sm_90 -std=c++17 -DUSE_FIX=0 "$AM_SRC" -o "$SCRIPT_DIR/.tmp_r20_am_O3" -lcuda
nvcc -O3 -Xptxas -O0 -arch=sm_90 -std=c++17 -DUSE_FIX=0 "$AM_SRC" -o "$SCRIPT_DIR/.tmp_r20_am_O0" -lcuda
nvcc -O3 -Xptxas -O1 --use_fast_math -arch=sm_90 -std=c++17 -DUSE_FIX=1 "$AM_SRC" -o "$SCRIPT_DIR/.tmp_r20_am_fix" -lcuda

for tag in am_O1 am_O3 am_O0 am_fix; do
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r20_${tag}" > "$SCRIPT_DIR/.tmp_sass20_${tag}.txt"
    python3 - "$SCRIPT_DIR/.tmp_sass20_${tag}.txt" "$tag" << 'PYAM'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
hits = []
for l in pathlib.Path(sys.argv[1]).read_text().splitlines():
    if "Function :" in l: in_r = ("reproKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m:
        ad = int(m.group(1), 16)
        a = re.sub(r'\s+', ' ', m.group(2).strip())
        if any(k in a for k in ["BSSY B0", "BSYNC B0", "VOTE.ANY", "VOTE.ALL", "VOTE.EQ", "VOTE", "ULDC.64 UR8"]):
            hits.append(f"{ad:05x}:{a}")
print(f"  [{sys.argv[2]}] " + " | ".join(hits[:12]))
PYAM
done

echo ""
echo "=== PART 3: Discover available CUDA toolkits on cluster ==="
echo "--- module avail cuda ---"
(module avail cuda 2>&1 || true) | head -n 40
echo "--- /usr/local/cuda* & /opt/*cuda* ---"
ls -d /usr/local/cuda* /opt/*cuda* /work/*cuda* 2>/dev/null || true
echo "--- apptainer / singularity / pip ---"
which apptainer singularity 2>/dev/null || true
echo "--- current nvcc / ptxas version ---"
nvcc --version | tail -n 3
ptxas --version | tail -n 2

# Try compiling repro_h100_bsync_bug.cu with any OTHER installed cuda/* modules found!
EXTRA_BINS=()
MOD_LIST="$( (module avail cuda 2>&1 || true) | grep -oE 'cuda/[0-9][0-9a-zA-Z._-]*' | sort -u || true )"
CUR_NVCC_VER="$(nvcc --version | grep -oE 'V[0-9]+\.[0-9]+\.[0-9]+' | head -n 1 || true)"
echo "Detected cuda modules: ${MOD_LIST:-none} (current: $CUR_NVCC_VER)"
for mod in $MOD_LIST; do
    tag="${mod//\//_}"
    tag="${tag//./_}"
    (
        set +u
        module purge >/dev/null 2>&1 || true
        module load "$mod" >/dev/null 2>&1 || exit 1
        ver="$(nvcc --version 2>/dev/null | grep -oE 'V[0-9]+\.[0-9]+\.[0-9]+' | head -n 1 || true)"
        echo "  [module $mod] nvcc=$ver"
        nvcc -O3 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r20_mod_${tag}_O3" -lcuda 2>&1 \
            && nvcc -O3 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r20_mod_${tag}_clk" -lcuda 2>&1 \
            && nvcc -O3 -DUSE_FIX=1 -arch=sm_90 -std=c++17 "$SRC" -o "$SCRIPT_DIR/.tmp_r20_mod_${tag}_fix" -lcuda 2>&1
    ) && EXTRA_BINS+=("$tag") || echo "  [module $mod] skipped/failed to build for sm_90"
done

echo ""
echo "=== PART 4: Build 670461a real-renderer VMM determinism harness + live-UR SASS audit ==="
DET_DIR="$SCRIPT_DIR/.tmp_det_670461a"
mkdir -p "$DET_DIR/obj"
for cfile in "$DET_DIR/example.c" "$DET_DIR"/src/*.c; do
    base="$(basename "$cfile" .c)"
    gcc -O2 -pthread -DDOUBLE_AS_REAL -DNO_SDL -I"$DET_DIR/include" -I"$DET_DIR/src" \
        -c "$cfile" -o "$DET_DIR/obj/${base}.o"
done
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 -DDOUBLE_AS_REAL -DNO_SDL -I"$DET_DIR/include" -I"$DET_DIR/src" \
    -c "$DET_DIR/src/gpu_scene.cu" -o "$DET_DIR/obj/gpu_scene.o"
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 -DDOUBLE_AS_REAL -DNO_SDL -I"$DET_DIR/include" -I"$DET_DIR/src" \
    -c "$DET_DIR/src/gpu_render.cu" -o "$DET_DIR/obj/gpu_render.o"
nvcc -arch=sm_90 "$DET_DIR"/obj/*.o -o "$SCRIPT_DIR/.tmp_bin20_670461a_vmm" -lcuda -lm -lpthread

cuobjdump -sass "$DET_DIR/obj/gpu_render.o" > "$SCRIPT_DIR/.tmp_sass20_670461a.txt"
python3 - "$SCRIPT_DIR/.tmp_sass20_670461a.txt" << 'PYUR'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in pathlib.Path(sys.argv[1]).read_text().splitlines():
    if "Function :" in l: in_r = ("renderSamplesKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
outer = max(
    [(ad, m.group(1), int(m.group(2), 16))
     for ad, a in insns
     for m in [re.match(r'BSSY (B\d+), 0x([0-9a-fA-F]+)', a)] if m],
    key=lambda x: x[2] - x[0]
)
oad, ob, otgt = outer
# Find all URs written before oad+0x200, read in [oad..otgt], and written in [otgt..]
def ur_writes(a):
    out = set()
    m = re.match(r'(?:@!?\w+\s+)?U\w+(?:\.(\d+))?\s+(UR\d+),', a)
    if m:
        u = int(m.group(2)[2:])
        out.add(f"UR{u}")
        if m.group(1) == "64": out.add(f"UR{u+1}")
    return out
def ur_reads(a):
    # All URn after first comma
    parts = a.split(",", 1)
    if len(parts) < 2: return set()
    return set(re.findall(r'\bUR\d+\b', parts[1]))

pre_w = {}
for ad, a in insns:
    if ad <= oad + 0x200:
        for u in ur_writes(a): pre_w[u] = (ad, a)
loop_w = set()
loop_r = set()
for ad, a in insns:
    if oad + 0x200 < ad < otgt:
        loop_w |= ur_writes(a)
        loop_r |= ur_reads(a)
epi_w = {}
for ad, a in insns:
    if ad >= otgt:
        for u in ur_writes(a): epi_w.setdefault(u, []).append((ad, a))

print(f"670461a renderSamplesKernel: insns={len(insns)}, outer {ob} at {oad:05x}..{otgt:05x}")
live_across = sorted((set(pre_w) & loop_r) - loop_w, key=lambda x: int(x[2:]))
print(f"  URs written before loop, NOT rewritten in loop, READ inside loop: {live_across}")
for u in live_across:
    ad, a = pre_w[u]
    ew = epi_w.get(u, [])
    print(f"    {u}: pre={ad:05x}:{a} | overwritten in epilogue? {'YES ' + str([(hex(x), y) for x, y in ew[:2]]) if ew else 'no'}")
PYUR

cd "$REPO_ROOT"

echo ""
echo "=== PART 5: Running ALL Step 20 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
EXTRA_TAGS=("$@")

echo "--- GPU info ---"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1 || true

echo ""
echo "--- Dynamic __activemask() checks (native off=4) ---"
for tag in am_O1 am_O3 am_O0 am_fix; do
    echo -n "  [$tag] "
    "$SD/.tmp_r20_${tag}" 4
done

echo ""
echo "--- Verify __activemask() binaries still OOB at off=256 (compute-sanitizer) ---"
for tag in am_O1 am_O3 am_O0 am_fix; do
    res=$(compute-sanitizer --tool memcheck "$SD/.tmp_r20_${tag}" 256 2>&1 \
        | grep -E "Invalid __global__|ERROR SUMMARY" | head -n 1)
    echo "  [$tag] $res"
done

if (( ${#EXTRA_TAGS[@]} > 0 )); then
    echo ""
    echo "--- Multi-version CUDA toolkit tests ---"
    for tag in "${EXTRA_TAGS[@]}"; do
        echo -n "  [$tag O3  off=0x10000000] "; "$SD/.tmp_r20_mod_${tag}_O3" 0x10000000 2>&1 || true
        echo -n "  [$tag fix off=0x10000000] "; "$SD/.tmp_r20_mod_${tag}_fix" 0x10000000 2>&1 || true
        echo -n "  [$tag clk off=4]          "; "$SD/.tmp_r20_mod_${tag}_clk" 4 2>&1 || true
    done
fi

echo ""
echo "--- Real-renderer 670461a VMM determinism test (4 low-32-bit patterns, --spp 64 --seed 42) ---"
PATS=(
    "small_pos:0x0000700000000000:0x00000008"
    "large_pos:0x0000700070000000:0x00000100"
    "small_neg:0x0000700080000000:0x00000008"
    "large_neg:0x00007000f0000000:0x00000100"
)
for p in "${PATS[@]}"; do
    IFS=: read -r lbl hint off <<< "$p"
    echo "  Running 670461a [$lbl] hint=$hint off=$off"
    VMM_HINT="$hint" VMM_OFF="$off" "$SD/.tmp_bin20_670461a_vmm" \
        --bench --spp 64 --seed 42 \
        --out "/tmp/s20_670461a_${lbl}.txt" \
        --out-xyz "/tmp/s20_670461a_${lbl}.xyz" 2>&1 | grep -E "VMM_670461a|CUDA error|time" || true
done
echo "  SHA256 comparison (.txt and .xyz):"
sha256sum /tmp/s20_670461a_*.txt /tmp/s20_670461a_*.xyz
echo "  Byte-for-byte cmp against small_pos:"
for lbl in large_pos small_neg large_neg; do
    cmp -s /tmp/s20_670461a_small_pos.txt "/tmp/s20_670461a_${lbl}.txt" && echo "    txt small_pos == $lbl (IDENTICAL)" || echo "    txt small_pos != $lbl (DIFFERS!)"
    cmp -s /tmp/s20_670461a_small_pos.xyz "/tmp/s20_670461a_${lbl}.xyz" && echo "    xyz small_pos == $lbl (IDENTICAL)" || echo "    xyz small_pos != $lbl (DIFFERS!)"
done
echo "  670461a compute-sanitizer check (large_pos):"
VMM_HINT="0x0000700070000000" VMM_OFF="0x100" compute-sanitizer --tool memcheck "$SD/.tmp_bin20_670461a_vmm" \
    --bench --spp 64 --seed 42 --out /tmp/s20_mc.txt --out-xyz /tmp/s20_mc.xyz 2>&1 \
    | grep -E "Invalid __global__|ERROR SUMMARY" | head -n 5 || true
' _ "$SCRIPT_DIR" "${EXTRA_BINS[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
