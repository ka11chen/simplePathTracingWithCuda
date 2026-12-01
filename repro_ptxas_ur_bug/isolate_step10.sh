#!/usr/bin/env bash
# Step 10 (ONE single srun allocation, ~30s):
#   1. Dump exact SASS instructions in the 2 diff windows of vis_nolights (FAIL) vs tlas_1level (PASS).
#   2. Top-down delta debugging of vis_nolights (100% deterministic FAIL, 0 BMOVs):
#      - d1_no_light_hit : stub collideLightFirst body (removes evalLightIntensity/evalPNEE/evalPBSDF)
#      - d2_no_sss       : remove sampleSSS call (~1,500 insns + 2nd TLAS/BLAS traversal)
#      - d3_no_nee_math  : keep exact RNG + shadowRay + visibilityTest, stub evalLightIntensity/evalBSDF/evalPBSDF
#      - d4_no_rr        : remove Russian Roulette (i > 3)
#      - d5_all_stripped : d1 + d2 + d3 + d4 combined (~75% smaller kernel, 0 CALL.REL.NOINC)
#      - d6_no_blackbody : ONLY replace devBlackbody with `return 1.0;` (removes all 20 CALL.REL.NOINC)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step10_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 10 delta-debug variants (from vis_nolights: 0 BMOVs, FAIL) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True)

# Base = vis_nolights (branchless rayXsegmentIntersection + nLights=0 in visibilityTest)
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
assert old_rxs in efba
base = efba.replace(old_rxs, new_rxs, 1)
vis_pos = base.index("bool visibilityTest(")
vl_pos = base.index("    const int nLights = scene.lightCount;", vis_pos)
base = base[:vl_pos] + "    const int nLights = 0;" + base[vl_pos + len("    const int nLights = scene.lightCount;"):]

# Patch 1: d1_no_light_hit
old_lh = """        if (collideLightFirst) {
            GpuReal sourceIntensity = evalLightIntensity(scene, lightHit.lightIdx, curRay.wavelength);
            if (isSpecularBounce) {
                intensity += throughput * sourceIntensity;
                break;
            }
            GpuReal pNEE_BSDF = evalPNEE(scene, curRay, lightHit);
            GpuReal pBSDF_BSDF = evalPBSDF(scene, preN1, preN2, preObjIdx, preL, preV, preN);

            GpuReal M = g_max(pNEE_BSDF, pBSDF_BSDF);
            GpuReal weightBSDF = (GpuReal)0.0;
            if (M > (GpuReal)0.0) {
                GpuReal AM = pBSDF_BSDF / M;
                GpuReal BM = pNEE_BSDF / M;
                weightBSDF = (AM * AM) / (AM * AM + BM * BM);
            }
            intensity += throughput * weightBSDF * sourceIntensity;
            break;
        }"""
new_lh = """        if (collideLightFirst) {
            intensity += throughput;
            break;
        }"""
assert old_lh in base

# Patch 2: d2_no_sss
old_sss = """    if (halfTransparent) {
        const GpuTexture scatterTex = transmission ? nxtTex : curTex;
        nxt = sampleSSS(scene, hit.objIdx, scatterTex, IOR, rng, nxt.nxtRay);
        if (nxt.scalingFactor == (GpuReal)0.0) return nextSimFail();
        scalingFactor *= nxt.scalingFactor;
    }"""
new_sss = """    if (false && halfTransparent) {
        (void)curTex; (void)nxtTex;
    }"""
assert old_sss in base

# Patch 3: d3_no_nee_math (keep RNG + shadowRay + visibilityTest bit-identical!)
old_nee = """    GpuReal intensity = evalLightIntensity(scene, lightIdx, ray.wavelength);

    GpuReal u = rng.nextReal();
    GpuReal rv = rng.nextReal();
    GpuReal theta = (GpuReal)2.0 * GPU_PI * u;
    GpuReal z = (GpuReal)1.0 - (GpuReal)2.0 * rv;
    GpuReal sinPhi = g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - z * z));
    GpuVec3 lightN{sinPhi * g_cos(theta), sinPhi * g_sin(theta), z};
    GpuVec3 point = v3Add(src.center, v3Mul(src.radius, lightN));
    GpuReal randomPointPDF = (GpuReal)1.0 / ((GpuReal)4.0 * GPU_PI * src.radius * src.radius);

    GpuVec3 v = v3Neg(ray.direction);
    GpuVec3 l = v3Unit(v3Sub(point, collidePoint));
    GpuVec3 N = hit.normal;
    if (v3Dot(N, v) < (GpuReal)0.0) N = v3Neg(N);

    GpuReal roughness = scene.interfaces[scene.objects[hit.objIdx].ifaceIdx].roughness;
    GpuReal alpha = roughness * roughness;

    int dist = distinguishReflectionOrRefraction(l, v, N);
    if (dist == 0) return (GpuReal)0.0;
    bool transmission = (dist - 1) != 0;

    GpuVec3 nxtStart = fixedNextStart(collidePoint, N, transmission);
    GpuVec3 toLight = v3Sub(point, nxtStart);
    GpuReal distance = v3Len(toLight);
    if (distance < GPU_EPS) return (GpuReal)0.0;
    l = v3Mul((GpuReal)1.0 / distance, toLight);

    GpuReal BSDFTerm =
        evalBSDF(scene, n1, n2, l, v, N, alpha, hit.objIdx, ray.wavelength, transmission);
    if (BSDFTerm <= (GpuReal)0.0) return (GpuReal)0.0;

    GpuRay shadowRay = GpuRay{nxtStart, l, ray.wavelength};
    if (!visibilityTest(scene, shadowRay, distance, lightIdx)) return (GpuReal)0.0;

    GpuReal lightCos = g_abs(v3Dot(lightN, l));
    if (lightCos < GPU_EPS) return (GpuReal)0.0;

    GpuReal jacobian = (distance * distance) / lightCos;
    GpuReal pLightNEE = (randomPointPDF * jacobian) / (GpuReal)scene.lightCount;
    GpuReal pLightBSDF = evalPBSDF(scene, n1, n2, hit.objIdx, l, v, N);

    GpuReal M = g_max(pLightNEE, pLightBSDF);
    if (M <= (GpuReal)0.0) return (GpuReal)0.0;
    GpuReal A = pLightNEE / M;
    GpuReal B = pLightBSDF / M;
    GpuReal weightNEE = (A * A) / (A * A + B * B);

    GpuReal NEEext =
        transmission ? ((GpuReal)4.0 * GPU_PI * n2.I / ray.wavelength * (GpuReal)1e5)
                     : extinctionFactor;
    GpuReal beers = g_exp(-NEEext * distance);

    return weightNEE * beers * intensity * BSDFTerm / pLightNEE * g_abs(v3Dot(N, l));"""
new_nee = """    GpuReal intensity = (GpuReal)1.0;

    GpuReal u = rng.nextReal();
    GpuReal rv = rng.nextReal();
    GpuReal theta = (GpuReal)2.0 * GPU_PI * u;
    GpuReal z = (GpuReal)1.0 - (GpuReal)2.0 * rv;
    GpuReal sinPhi = g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - z * z));
    GpuVec3 lightN{sinPhi * g_cos(theta), sinPhi * g_sin(theta), z};
    GpuVec3 point = v3Add(src.center, v3Mul(src.radius, lightN));

    GpuVec3 v = v3Neg(ray.direction);
    GpuVec3 l = v3Unit(v3Sub(point, collidePoint));
    GpuVec3 N = hit.normal;
    if (v3Dot(N, v) < (GpuReal)0.0) N = v3Neg(N);

    int dist = distinguishReflectionOrRefraction(l, v, N);
    if (dist == 0) return (GpuReal)0.0;
    bool transmission = (dist - 1) != 0;

    GpuVec3 nxtStart = fixedNextStart(collidePoint, N, transmission);
    GpuVec3 toLight = v3Sub(point, nxtStart);
    GpuReal distance = v3Len(toLight);
    if (distance < GPU_EPS) return (GpuReal)0.0;
    l = v3Mul((GpuReal)1.0 / distance, toLight);

    if (transmission || g_abs(n1.R - n2.R) < GPU_EPS) return (GpuReal)0.0;

    GpuRay shadowRay = GpuRay{nxtStart, l, ray.wavelength};
    if (!visibilityTest(scene, shadowRay, distance, lightIdx)) return (GpuReal)0.0;

    return intensity * g_abs(v3Dot(N, l)) / (distance * distance + (GpuReal)1.0);"""
assert old_nee in base

# Patch 4: d4_no_rr
old_rr = """        if (i > 3 && !isSpecularBounce) {
            GpuReal chanceToLive = g_max((GpuReal)0.05, g_min((GpuReal)1.0, throughput));
            if (rng.nextReal() > chanceToLive) break;
            throughput /= chanceToLive;
        }"""
new_rr = """        /* RR removed */"""
assert old_rr in base

# Patch 6: d6_no_blackbody
old_bb = """__device__ __forceinline__ double devBlackbody(double wavelength, double T) {
    double lambda = wavelength * 1e-9;
    constexpr double h = 6.62607015e-34;
    constexpr double c = 2.99792458e+8;
    constexpr double kB = 1.380649e-23;
    constexpr double c1 = 2.0 * h * c * c;
    constexpr double c2 = (h * c) / kB;
    double exponent = c2 / (lambda * T);
    if (exponent > 700.0) return 0.0;
    double l2 = lambda * lambda;
    double l5 = l2 * l2 * lambda;
    return c1 / (l5 * (exp(exponent) - 1.0));
}"""
new_bb = """__device__ __forceinline__ double devBlackbody(double wavelength, double T) {
    return 1.0 + 0.0 * wavelength * T;
}"""
assert old_bb in base

variants = {
    "d1_no_light_hit": base.replace(old_lh, new_lh, 1),
    "d2_no_sss":       base.replace(old_sss, new_sss, 1),
    "d3_no_nee_math":  base.replace(old_nee, new_nee, 1),
    "d4_no_rr":        base.replace(old_rr, new_rr, 1),
    "d5_all_stripped": base.replace(old_lh, new_lh, 1)
                           .replace(old_sss, new_sss, 1)
                           .replace(old_nee, new_nee, 1)
                           .replace(old_rr, new_rr, 1),
    "d6_no_blackbody": base.replace(old_bb, new_bb, 1),
}

for name, src in variants.items():
    (out / f".tmp_s10_{name}.cu").write_text(src)
print(f"Generated {len(variants)} Step 10 variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Exact SASS windows in vis_nolights (FAIL) vs tlas_1level (PASS) ==="
if [[ -f "$SCRIPT_DIR/vis_nolights_sass.txt" && -f "$SCRIPT_DIR/tlas_1level_sass.txt" ]]; then
    python3 - "$SCRIPT_DIR/vis_nolights_sass.txt" "$SCRIPT_DIR/tlas_1level_sass.txt" << 'PYDUMP'
import re, sys, pathlib
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
def dump_win(path, label, ranges):
    print(f"--- {label} ---")
    in_r = False
    for l in pathlib.Path(path).read_text().splitlines():
        if "Function :" in l: in_r = ("renderSamplesKernel" in l)
        if not in_r: continue
        m = pat.match(l)
        if m:
            addr = int(m.group(1), 16)
            asm = re.sub(r'\s+', ' ', m.group(2).strip())
            if any(lo <= addr <= hi for lo, hi in ranges):
                if any(k in asm for k in ["BSSY", "BSYNC", "BREAK", "BRA", "ISETP", "PLOP3", "EXIT", "STL", "LDL", "IADD3"]):
                    print(f"  {addr:05x}: {asm}")
dump_win(sys.argv[1], "vis_nolights (FAIL)", [(0x11550, 0x11b20), (0x131b0, 0x13310)])
dump_win(sys.argv[2], "tlas_1level (PASS)",  [(0x114e0, 0x11ac0), (0x13160, 0x13290)])
PYDUMP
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

NAMES=(d1_no_light_hit d2_no_sss d3_no_nee_math d4_no_rr d5_all_stripped d6_no_blackbody)

echo ""
echo "=== PART 2: Build Step 10 variants (--use_fast_math) + SASS inspection ==="
for name in "${NAMES[@]}"; do
    nvcc -o "$SCRIPT_DIR/.tmp_r10_${name}.o" -c "$SCRIPT_DIR/.tmp_s10_${name}.cu" \
        -arch=sm_90 $BASE_FLAGS --use_fast_math
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r10_${name}.o" \
        -o "$SCRIPT_DIR/.tmp_bin10_${name}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r10_${name}.o" > "$SCRIPT_DIR/.tmp_sass10_${name}.txt"
    python3 - "$SCRIPT_DIR/.tmp_sass10_${name}.txt" "$name" << 'PYCHK'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
name = sys.argv[2]
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = ("renderSamplesKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
bars = sorted({int(m.group(1)) for _, a in insns for m in re.finditer(r'\bB(\d+)\b', a)})
bmovs = sum(1 for _, a in insns if "BMOV" in a)
calls = sum(1 for _, a in insns if "CALL" in a)
lc_urs = []
for addr, a in insns:
    m = re.search(r'ULDC\s+(UR\d+),\s*c\[0x0\]\[0x288\]', a)
    if m and addr < 0x4000:
        lc_urs.append((addr, m.group(1), a))
exits = [addr for addr, a in insns if "EXIT" in a]
last_e = max(exits) if exits else 0
epi_writes = []
lc_ur_set = {u for _, u, _ in lc_urs}
for addr, a in insns:
    if last_e - 0xc00 <= addr <= last_e and "ULDC" in a:
        m = re.search(r'ULDC(?:\.64)?\s+(UR\d+),\s*(c\[0x0\]\[0x[0-9a-fA-F]+\])', a)
        if m:
            u = m.group(1)
            # Check 64-bit pair overlap too
            ov = (u in lc_ur_set)
            if ".64" in a:
                un = int(u[2:])
                if f"UR{un+1}" in lc_ur_set: ov = True
            epi_writes.append((addr, a, ov))
print(f"[{name}] insns={len(insns)} bars=B{min(bars)}..B{max(bars)}({len(bars)}) BMOV={bmovs} CALL={calls}")
for addr, u, a in lc_urs:
    print(f"  lightCount: {addr:05x}: {a}")
ov_list = [x for x in epi_writes if x[2]]
print(f"  epilogue overwrites lightCount UR? {'YES (' + str(len(ov_list)) + ')' if ov_list else 'NO!'}")
for addr, a, _ in ov_list:
    print(f"    {addr:05x}: {a}")
if not ov_list:
    for addr, a, _ in epi_writes:
        print(f"    (other epi) {addr:05x}: {a}")
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 3: Running Step 10 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
for name in "$@"; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin10_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s10_out.txt --out-xyz /tmp/s10_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR" "${NAMES[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
