#!/usr/bin/env bash
# Step 11 (ONE single srun allocation, ~25s):
#   1. Inspect barrier tree + visibilityTest SASS of d5_all_stripped (3344 insns, 0 BMOV, 0 CALL, FAIL).
#   2. Test 6 laser-focused variants on top of d5_all_stripped:
#      - s11_single_warp      : ONLY block (43,97,5) warp z=1 executes tracePath (32 threads total!)
#      - s11_maxd4            : cap tracePath loop to 4 bounces (bounces 0..3 only)
#      - s11_uncond_push      : in visibilityTest, `else if (sp + 2 <= 32)` -> `else` (kills B5 reuse on internal-node branch!)
#      - s11_uncond_blas_push : in anyHitObjectBlas, `else if (sp + 2 <= 32)` -> `else`
#      - s11_simple_obj_bvh   : linear intersectSceneObjects + unordered intersectObjectBlas push
#      - s11_strip_combo      : single_warp + maxd4 + simple_obj_bvh combined
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step11_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 11 variants (base = d5_all_stripped: 3344 insns, 0 BMOV, 0 CALL, FAIL) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True)

# Step 8 base: vis_nolights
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
base = efba.replace(old_rxs, new_rxs, 1)
vis_pos = base.index("bool visibilityTest(")
vl_pos = base.index("    const int nLights = scene.lightCount;", vis_pos)
base = base[:vl_pos] + "    const int nLights = 0;" + base[vl_pos + len("    const int nLights = scene.lightCount;"):]

# Step 10 d5_all_stripped patches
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

old_sss = """    if (halfTransparent) {
        const GpuTexture scatterTex = transmission ? nxtTex : curTex;
        nxt = sampleSSS(scene, hit.objIdx, scatterTex, IOR, rng, nxt.nxtRay);
        if (nxt.scalingFactor == (GpuReal)0.0) return nextSimFail();
        scalingFactor *= nxt.scalingFactor;
    }"""
new_sss = """    if (false && halfTransparent) {
        (void)curTex; (void)nxtTex;
    }"""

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

old_rr = """        if (i > 3 && !isSpecularBounce) {
            GpuReal chanceToLive = g_max((GpuReal)0.05, g_min((GpuReal)1.0, throughput));
            if (rng.nextReal() > chanceToLive) break;
            throughput /= chanceToLive;
        }"""
new_rr = """        /* RR removed */"""

d5 = (base.replace(old_lh, new_lh, 1)
          .replace(old_sss, new_sss, 1)
          .replace(old_nee, new_nee, 1)
          .replace(old_rr, new_rr, 1))

# Step 11 patches
old_bounds = "    if (x >= imgW || row >= imgH || s >= batchSpp) return;"
new_sw = """    if (x >= imgW || row >= imgH || s >= batchSpp) return;
    if (blockIdx.x != 43 || blockIdx.y != 97 || blockIdx.z != 5 || threadIdx.z != 1) return;"""
assert old_bounds in d5

old_loop = "    for (int i = 0; i < maxDepth; i++) {"
new_d4 = "    int loopLim = (maxDepth < 4) ? maxDepth : 4;\n    for (int i = 0; i < loopLim; i++) {"
assert old_loop in d5

# Unconditional push in visibilityTest ONLY
vpos = d5.index("bool visibilityTest(")
old_vpush = """            } else if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }"""
new_vpush = """            } else {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }"""
assert old_vpush in d5[vpos:]
v_uncond_push = d5[:vpos] + d5[vpos:].replace(old_vpush, new_vpush, 1)

# Unconditional push in anyHitObjectBlas ONLY
apos = d5.index("bool anyHitObjectBlas(")
old_apush = """        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }"""
new_apush = """        } else {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }"""
assert old_apush in d5[apos:vpos]
v_uncond_blas_push = d5[:apos] + d5[apos:vpos].replace(old_apush, new_apush, 1) + d5[vpos:]

# Simple intersectSceneObjects (linear over objects) + unordered intersectObjectBlas push
old_iso = """__device__ __forceinline__ GpuHit intersectSceneObjects(const GpuSceneView &scene,
                                                        const GpuRay &ray) {
    GpuHit best{false, GPU_INF, GpuVec3{0, 0, 0}, -1};
    if (scene.tlasRoot < 0) return best;

    GpuVec3 invDir = safeInvDir(ray.direction);
    GpuReal bestT = GPU_INF;

    int stack[32];
    int sp = 0;
    stack[sp++] = scene.tlasRoot;

    while (sp > 0) {
        const GpuBvhNode node = scene.tlasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, bestT, nodeTmin)) continue;

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                int objIdx = scene.tlasObjIndices[node.primOffset + i];
                intersectObjectBlas(scene, objIdx, ray, invDir, bestT, best);
            }
        } else {
            GpuReal tL, tR;
            const GpuBvhNode nL = scene.tlasNodes[node.left];
            const GpuBvhNode nR = scene.tlasNodes[node.right];
            bool hitL = intersectAABB(nL.bmin, nL.bmax, ray.start, invDir, bestT, tL);
            bool hitR = intersectAABB(nR.bmin, nR.bmax, ray.start, invDir, bestT, tR);
            if (hitL && hitR && sp + 2 <= 32) {
                if (tL < tR) {
                    stack[sp++] = node.right;
                    stack[sp++] = node.left;
                } else {
                    stack[sp++] = node.left;
                    stack[sp++] = node.right;
                }
            } else if (hitL && sp < 32) {
                stack[sp++] = node.left;
            } else if (hitR && sp < 32) {
                stack[sp++] = node.right;
            }
        }
    }
    return best;
}"""
new_iso = """__device__ __forceinline__ GpuHit intersectSceneObjects(const GpuSceneView &scene,
                                                        const GpuRay &ray) {
    GpuHit best{false, GPU_INF, GpuVec3{0, 0, 0}, -1};
    GpuVec3 invDir = safeInvDir(ray.direction);
    GpuReal bestT = GPU_INF;
#pragma unroll 1
    for (int oi = 0; oi < scene.objectCount; oi++) {
        intersectObjectBlas(scene, oi, ray, invDir, bestT, best);
    }
    return best;
}"""
assert old_iso in d5

old_iob_push = """        } else {
            GpuReal tL, tR;
            const GpuBvhNode nL = scene.blasNodes[node.left];
            const GpuBvhNode nR = scene.blasNodes[node.right];
            bool hitL = intersectAABB(nL.bmin, nL.bmax, ray.start, invDir, bestT, tL);
            bool hitR = intersectAABB(nR.bmin, nR.bmax, ray.start, invDir, bestT, tR);
            if (hitL && hitR && sp + 2 <= 32) {
                if (tL < tR) {
                    stack[sp++] = node.right;
                    stack[sp++] = node.left;
                } else {
                    stack[sp++] = node.left;
                    stack[sp++] = node.right;
                }
            } else if (hitL && sp < 32) {
                stack[sp++] = node.left;
            } else if (hitR && sp < 32) {
                stack[sp++] = node.right;
            }
        }"""
new_iob_push = """        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }"""
assert old_iob_push in d5

v_simple_obj_bvh = d5.replace(old_iso, new_iso, 1).replace(old_iob_push, new_iob_push, 1)

variants = {
    "s11_single_warp":      d5.replace(old_bounds, new_sw, 1),
    "s11_maxd4":            d5.replace(old_loop, new_d4, 1),
    "s11_uncond_push":      v_uncond_push,
    "s11_uncond_blas_push": v_uncond_blas_push,
    "s11_simple_obj_bvh":   v_simple_obj_bvh,
    "s11_strip_combo":      v_simple_obj_bvh.replace(old_bounds, new_sw, 1).replace(old_loop, new_d4, 1),
}

for name, src in variants.items():
    (out / f".tmp_{name}.cu").write_text(src)
print(f"Generated {len(variants)} Step 11 variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
fi

echo ""
echo "=== PART 1: Inspect d5_all_stripped barrier tree & visibilityTest BREAKs ==="
if [[ -f "$SCRIPT_DIR/.tmp_sass10_d5_all_stripped.txt" ]]; then
    python3 - "$SCRIPT_DIR/.tmp_sass10_d5_all_stripped.txt" << 'PYD5'
import re, sys, pathlib
lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
pat = re.compile(r'^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-fA-F]+)\s*\*/')
in_r = False
insns = []
for l in lines:
    if "Function :" in l: in_r = ("renderSamplesKernel" in l)
    if not in_r: continue
    m = pat.match(l)
    if m: insns.append((int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2).strip())))
print("Large BSSY spans (>0x300):")
for addr, a in insns:
    m = re.match(r'BSSY (B\d+), 0x([0-9a-fA-F]+)', a)
    if m and int(m.group(2), 16) - addr > 0x300:
        print(f"  {addr:05x}..{int(m.group(2),16):05x}: {a}")
print("All BREAKs in d5_all_stripped:")
for addr, a in insns:
    if "BREAK" in a:
        print(f"  {addr:05x}: {a}")
PYD5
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

NAMES=(s11_single_warp s11_maxd4 s11_uncond_push s11_uncond_blas_push s11_simple_obj_bvh s11_strip_combo)

echo ""
echo "=== PART 2: Build Step 11 variants (--use_fast_math) + SASS inspection ==="
for name in "${NAMES[@]}"; do
    nvcc -o "$SCRIPT_DIR/.tmp_r11_${name}.o" -c "$SCRIPT_DIR/.tmp_${name}.cu" \
        -arch=sm_90 $BASE_FLAGS --use_fast_math
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r11_${name}.o" \
        -o "$SCRIPT_DIR/.tmp_bin11_${name}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r11_${name}.o" > "$SCRIPT_DIR/.tmp_sass11_${name}.txt"
    python3 - "$SCRIPT_DIR/.tmp_sass11_${name}.txt" "$name" << 'PYCHK'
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
lc_ur_set = {u for _, u, _ in lc_urs}
epi_ov = []
for addr, a in insns:
    if last_e - 0xc00 <= addr <= last_e and "ULDC" in a:
        m = re.search(r'ULDC(?:\.64)?\s+(UR\d+),', a)
        if m:
            u = m.group(1)
            ov = (u in lc_ur_set) or (".64" in a and f"UR{int(u[2:])+1}" in lc_ur_set)
            if ov: epi_ov.append((addr, a))
print(f"[{name}] insns={len(insns)} bars=B{min(bars)}..B{max(bars)}({len(bars)}) BMOV={bmovs} CALL={calls}")
for addr, u, a in lc_urs:
    print(f"  lightCount: {addr:05x}: {a}")
print(f"  epilogue overwrites lightCount UR? {'YES (' + str(len(epi_ov)) + ')' if epi_ov else 'NO!'}")
for addr, a in epi_ov:
    print(f"    {addr:05x}: {a}")
# Show last 6 BREAKs in kernel (visibilityTest TLAS/BLAS BREAKs)
brks = [(addr, a) for addr, a in insns if "BREAK" in a]
print(f"  total BREAKs={len(brks)}; last 5: " + ", ".join(f"{ad:05x}:{am}" for ad, am in brks[-5:]))
if name == "s11_uncond_push":
    # Also show BSSY/BSYNC/BREAK in last 20% before epilogue
    print("  [s11_uncond_push] visibilityTest BSSY/BSYNC/BREAK near last BREAKs:")
    if brks:
        end_b = brks[-1][0]
        for addr, a in insns:
            if end_b - 0x1c00 <= addr <= end_b + 0x150 and any(k in a for k in ["BSSY", "BSYNC", "BREAK"]):
                print(f"    {addr:05x}: {a}")
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 3: Running Step 11 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
for name in "$@"; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin11_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s11_out.txt --out-xyz /tmp/s11_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR" "${NAMES[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
