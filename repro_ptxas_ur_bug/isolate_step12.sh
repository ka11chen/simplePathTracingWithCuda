#!/usr/bin/env bash
# Step 12 (ONE single srun allocation, ~15s — all variants are single-warp, 4 bounces!):
#   Base = s11_strip_combo (single warp (43,97,5) z=1, 4 bounces, 3112 insns, 0 BMOV, 0 CALL, FAIL).
#   Tests:
#     1. s12_ret_to_break        : `return 0.0` on miss -> `intensity = 0; break;`
#     2. s12_no_obj_no_bsdf      : DELETE intersectSceneObjects + sampleBSDF (table-driven, ~600 insns!) [--use_fast_math]
#     3. s12_no_obj_no_bsdf_O3   : same as (2), compiled with plain -O3 (no --use_fast_math)
#     4. s12_no_obj_only         : DELETE intersectSceneObjects only (keep sampleBSDF + visibilityTest)
#     5. s12_no_bsdf_only        : DELETE sampleBSDF only (keep intersectSceneObjects + visibilityTest)
#     6. s12_no_delta_lanes      : 17 bounce-2 DELTA lanes break on bounce 0
#     7. s12_no_early_exits      : 5 early-exit lanes (0,15,16,22,23) prevented from exiting on b1/b2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT="$SCRIPT_DIR/step12_out.txt"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
BASE_FLAGS="-O3 -lineinfo -std=c++17 -DDOUBLE_AS_REAL -I$REPO_ROOT/src -I$REPO_ROOT/include -I$SCRIPT_DIR"

if [[ "${1:-}" != "--gen-only" ]]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: nvcc not found in PATH" >&2
        exit 1
    fi
    exec > >(tee "$OUT") 2>&1
fi

echo "=== Generating Step 12 variants (base = s11_strip_combo) ==="
python3 - "$REPO_ROOT" "$SCRIPT_DIR" << 'PYEOF'
import subprocess, sys, pathlib

repo = pathlib.Path(sys.argv[1])
out  = pathlib.Path(sys.argv[2])

efba = subprocess.check_output(["git", "-C", str(repo), "show", "efba1c8:src/gpu_render.cu"], text=True)

# Reconstruct s11_strip_combo cleanly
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

old_bounds = "    if (x >= imgW || row >= imgH || s >= batchSpp) return;"
new_sw = """    if (x >= imgW || row >= imgH || s >= batchSpp) return;
    if (blockIdx.x != 43 || blockIdx.y != 97 || blockIdx.z != 5 || threadIdx.z != 1) return;"""

old_loop = "    for (int i = 0; i < maxDepth; i++) {"
new_d4 = "    int loopLim = (maxDepth < 4) ? maxDepth : 4;\n    for (int i = 0; i < loopLim; i++) {"

s11 = (base.replace(old_lh, new_lh, 1)
           .replace(old_sss, new_sss, 1)
           .replace(old_nee, new_nee, 1)
           .replace(old_rr, new_rr, 1)
           .replace(old_iso, new_iso, 1)
           .replace(old_iob_push, new_iob_push, 1)
           .replace(old_bounds, new_sw, 1)
           .replace(old_loop, new_d4, 1))

# Include s12_tables.cuh right before tracePath
tp_sig = "__device__ __forceinline__ GpuReal tracePath("
assert tp_sig in s11
s11_inc = s11.replace(tp_sig, '#include "s12_tables.cuh"\n\n' + tp_sig, 1)

# 1. s12_ret_to_break
old_miss = """        if (!objHit.collide && !lightHit.collide) {
            return (GpuReal)0.0;
        }"""
new_miss = """        if (!objHit.collide && !lightHit.collide) {
            intensity = (GpuReal)0.0;
            break;
        }"""
assert old_miss in s11
v_ret_to_break = s11.replace(old_miss, new_miss, 1)

# Extract full tracePath function to build table-driven variants cleanly
tp_start = s11_inc.index(tp_sig)
tp_end = s11_inc.index("/* ==================== Kernels ==================== */")
old_tp_fn = s11_inc[tp_start:tp_end]

# 2. s12_no_obj_no_bsdf (deletes intersectSceneObjects + sampleBSDF + sampleNEE math!)
new_tp_no_both = """__device__ __forceinline__ GpuReal tracePath(const GpuSceneView &scene, const GpuRay &initRay,
                                             Pcg32 &rng, int maxDepth) {
    (void)rng;
    GpuReal intensity = (GpuReal)0.0;
    GpuReal throughput = (GpuReal)1.0;
    GpuRay curRay = initRay;
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    int loopLim = (maxDepth < 4) ? maxDepth : 4;
#pragma unroll 1
    for (int i = 0; i < loopLim; i++) {
        GpuLightHit lightHit = intersectSceneLights(scene, curRay);
        const RecStep rs = kRecStep[i][lane];
        if (rs.action == 1) {
            return (GpuReal)0.0;
        }
        if (rs.action == 2) {
            intensity += throughput + (lightHit.collide ? (GpuReal)0.1 : (GpuReal)0.0);
            break;
        }
        if (rs.action == 3) {
            break;
        }
        if (rs.doNEE) {
            GpuRay shadowRay{GpuVec3{rs.sx, rs.sy, rs.sz}, GpuVec3{rs.dx, rs.dy, rs.dz}, curRay.wavelength};
            if (visibilityTest(scene, shadowRay, rs.sdist, rs.lightIdx)) {
                intensity += throughput / (rs.sdist * rs.sdist + (GpuReal)1.0);
            }
        }
        throughput *= rs.scale;
        curRay = GpuRay{GpuVec3{rs.nsx, rs.nsy, rs.nsz}, GpuVec3{rs.ndx, rs.ndy, rs.ndz}, curRay.wavelength};
    }
    return intensity;
}

"""
v_no_obj_no_bsdf = s11_inc[:tp_start] + new_tp_no_both + s11_inc[tp_end:]

# 3. s12_no_obj_only (replace intersectSceneObjects call with kRecObj[i][lane])
old_obj_call = "        GpuHit objHit = intersectSceneObjects(scene, curRay);"
new_obj_call = """        int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
        const RecObj ro = kRecObj[i][lane];
        GpuHit objHit{ro.collide != 0, ro.collide ? ro.dist : GPU_INF, GpuVec3{ro.nx, ro.ny, ro.nz}, ro.objIdx};"""
assert old_obj_call in s11_inc
v_no_obj_only = s11_inc.replace(old_obj_call, new_obj_call, 1)

# 4. s12_no_bsdf_only (keep intersectSceneObjects + intersectSceneLights + visibilityTest, drop sampleBSDF)
new_tp_no_bsdf = """__device__ __forceinline__ GpuReal tracePath(const GpuSceneView &scene, const GpuRay &initRay,
                                             Pcg32 &rng, int maxDepth) {
    (void)rng;
    GpuReal intensity = (GpuReal)0.0;
    GpuReal throughput = (GpuReal)1.0;
    GpuRay curRay = initRay;
    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    int loopLim = (maxDepth < 4) ? maxDepth : 4;
#pragma unroll 1
    for (int i = 0; i < loopLim; i++) {
        GpuHit objHit = intersectSceneObjects(scene, curRay);
        GpuLightHit lightHit = intersectSceneLights(scene, curRay);
        if (!objHit.collide && !lightHit.collide) {
            return (GpuReal)0.0;
        }
        bool collideLightFirst = lightHit.collide && (lightHit.distance <= objHit.distance);
        if (collideLightFirst) {
            intensity += throughput;
            break;
        }
        const RecStep rs = kRecStep[i][lane];
        if (rs.action == 3) break;
        if (rs.doNEE) {
            GpuRay shadowRay{GpuVec3{rs.sx, rs.sy, rs.sz}, GpuVec3{rs.dx, rs.dy, rs.dz}, curRay.wavelength};
            if (visibilityTest(scene, shadowRay, rs.sdist, rs.lightIdx)) {
                intensity += throughput / (rs.sdist * rs.sdist + (GpuReal)1.0);
            }
        }
        throughput *= rs.scale;
        curRay = GpuRay{GpuVec3{rs.nsx, rs.nsy, rs.nsz}, GpuVec3{rs.ndx, rs.ndy, rs.ndz}, curRay.wavelength};
    }
    return intensity;
}

"""
v_no_bsdf_only = s11_inc[:tp_start] + new_tp_no_bsdf + s11_inc[tp_end:]

# 5. s12_no_delta_lanes: force the 17 bounce-2 DELTA lanes to break on bounce 0
delta_mask = 0
for l in [4,5,6,8,9,11,12,13,14,19,20,21,27,28,29,30,31]:
    delta_mask |= (1 << l)
v_no_delta = s11.replace(
    "    for (int i = 0; i < loopLim; i++) {",
    f"    int lane_id = (int)(threadIdx.y * blockDim.x + threadIdx.x);\n"
    f"    for (int i = 0; i < loopLim; i++) {{\n"
    f"        if (i == 0 && ((0x{delta_mask:08x}U >> lane_id) & 1U)) break;",
    1,
)

# 6. s12_no_early_exits: prevent the 5 early-exit lanes (0,15,16,22,23) from exiting on b0..b2
early_mask = 0
for l in [0,15,16,22,23]:
    early_mask |= (1 << l)
v_no_early = s11.replace(
    "    for (int i = 0; i < loopLim; i++) {",
    f"    int lane_id = (int)(threadIdx.y * blockDim.x + threadIdx.x);\n"
    f"    bool keepAlive = ((0x{early_mask:08x}U >> lane_id) & 1U) != 0;\n"
    f"    for (int i = 0; i < loopLim; i++) {{",
    1,
).replace(
    "        if (!objHit.collide && !lightHit.collide) {\n            return (GpuReal)0.0;\n        }",
    "        if (!objHit.collide && !lightHit.collide) {\n            if (keepAlive && i < 3) continue;\n            return (GpuReal)0.0;\n        }",
    1,
).replace(
    "        if (bsdfNxt.scalingFactor < GPU_EPS) break;",
    "        if (bsdfNxt.scalingFactor < GPU_EPS) { if (keepAlive && i < 3) continue; break; }",
    1,
)

variants = {
    "s12_ret_to_break":  v_ret_to_break,
    "s12_no_obj_no_bsdf": v_no_obj_no_bsdf,
    "s12_no_obj_only":   v_no_obj_only,
    "s12_no_bsdf_only":  v_no_bsdf_only,
    "s12_no_delta_lanes": v_no_delta,
    "s12_no_early_exits": v_no_early,
}

for name, src in variants.items():
    (out / f".tmp_{name}.cu").write_text(src)
print(f"Generated {len(variants)} Step 12 variants cleanly.")
PYEOF

if [[ "${1:-}" == "--gen-only" ]]; then
    exit 0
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

# Build list: (bin_name, cu_stem, extra_nvcc_flags)
SPECS=(
    "s12_ret_to_break:s12_ret_to_break:--use_fast_math"
    "s12_no_obj_no_bsdf:s12_no_obj_no_bsdf:--use_fast_math"
    "s12_no_obj_no_bsdf_O3:s12_no_obj_no_bsdf:"
    "s12_no_obj_only:s12_no_obj_only:--use_fast_math"
    "s12_no_bsdf_only:s12_no_bsdf_only:--use_fast_math"
    "s12_no_delta_lanes:s12_no_delta_lanes:--use_fast_math"
    "s12_no_early_exits:s12_no_early_exits:--use_fast_math"
)

echo ""
echo "=== PART 1: Build Step 12 variants + SASS inspection ==="
BIN_NAMES=()
for spec in "${SPECS[@]}"; do
    IFS=: read -r bname stem eflags <<< "$spec"
    BIN_NAMES+=("$bname")
    nvcc -o "$SCRIPT_DIR/.tmp_r12_${bname}.o" -c "$SCRIPT_DIR/.tmp_${stem}.cu" \
        -arch=sm_90 $BASE_FLAGS $eflags
    nvcc -arch=sm_90 "${OBJS_NO_GPU[@]}" "$VMM_OBJ" "$SCRIPT_DIR/.tmp_r12_${bname}.o" \
        -o "$SCRIPT_DIR/.tmp_bin12_${bname}" "${NVCC_LINK_FLAGS[@]}" -lcuda -lm -lpthread
    cuobjdump -sass "$SCRIPT_DIR/.tmp_r12_${bname}.o" > "$SCRIPT_DIR/.tmp_sass12_${bname}.txt"
    python3 - "$SCRIPT_DIR/.tmp_sass12_${bname}.txt" "$bname" << 'PYCHK'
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
    if m:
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
brks = [(addr, a) for addr, a in insns if "BREAK" in a]
print(f"[{name}] insns={len(insns)} bars=B{min(bars)}..B{max(bars)}({len(bars)}) BMOV={bmovs} CALL={calls} BREAK={len(brks)}")
for addr, u, a in lc_urs:
    print(f"  lightCount: {addr:05x}: {a}")
print(f"  epilogue overwrites lightCount UR? {'YES (' + str(len(epi_ov)) + ')' if epi_ov else 'NO!'}")
for addr, a in epi_ov:
    print(f"    {addr:05x}: {a}")
print("  last 5 BREAKs: " + ", ".join(f"{ad:05x}:{am}" for ad, am in brks[-5:]))
PYCHK
done

cd "$REPO_ROOT"

echo ""
echo "=== PART 2: Running Step 12 GPU tests in ONE single srun allocation ==="
$SRUN bash -c '
set -u
SD="$1"
shift
for name in "$@"; do
    echo "--- $name ---"
    XYZ_HINT="0x0000700000000000" XYZ_OFFSET="8" compute-sanitizer --tool memcheck "$SD/.tmp_bin12_${name}" \
        --bench --spp 64 --seed 42 --out /tmp/s12_out.txt --out-xyz /tmp/s12_out.xyz 2>&1 \
        | grep -E "VMM_XYZ|Invalid __global__|at intersectSceneLights|by thread|Address 0x|nearest allocation|ERROR SUMMARY" \
        | head -n 16 || true
done
' _ "$SCRIPT_DIR" "${BIN_NAMES[@]}"

echo ""
echo "=== DONE. Output saved to $OUT ==="
