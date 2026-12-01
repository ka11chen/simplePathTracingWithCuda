// ============================================================================
// Minimal reproduction of sm_90 ptxas -O2/-O3 UR clobber bug
//
// Root cause: ptxas keeps kernel-parameter `lightCount` in warp-uniform
// register UR8 across the divergent tracePath loop. Some warp lanes exit the
// loop early and run the epilogue (ULDC.64 UR8 = xyzTable pointer), clobbering
// UR8 for lanes still in the inner light loop → bound read as corrupted value
// → OOB read at lights[4].
//
// ESSENTIAL elements (removing any one eliminates the bug):
//   1. lightCount loaded once into UR before divergent outer loop
//   2. Divergent outer loop (tracePath) with early exit paths
//   3. Inner loop bounded by UR-held lightCount
//   4. sampleNEE + evalBSDF — create register pressure forcing UR reuse
//   5. BVH traversal — stack + divergence state
//   6. Epilogue clobbers UR8 with 64-bit pointer load
//
// Build & run on H100 (CUDA 12.6):
//   nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 repro_minimal.cu -o repro_minimal
//   compute-sanitizer --tool memcheck ./repro_minimal
// ============================================================================

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                       \
                    cudaGetErrorString(err__));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

// ---------------------------------------------------------------------------
// Minimal types (project-specific structs stripped to essentials)
// ---------------------------------------------------------------------------
using Real = float;
struct Vec3 { Real x, y, z; };
struct Ray { Vec3 start, direction; Real wavelength; };
struct ColorXYZ { Real X, Y, Z; };
struct Complex { Real R, I; };
struct Interface { int inTexIdx; int outTexIdx; Real roughness; };
struct Texture { uint32_t tags; int refrKind; int baseKind; int sigmaKind; int phaseKind; Real concentration; int refrLutOffset; int baseLutOffset; int sigmaLutOffset; };
struct LightSource { Vec3 center; Real radius; int lightKind; int lutOffset; };
struct Camera { Real width, height, startX, endX, startY, endY, z; Vec3 start; };

struct Hit { bool collide; Real distance; Vec3 normal; int objIdx; };
struct LightHit { bool collide; Real distance; Vec3 normal; int lightIdx; };

struct BvhNode { Vec3 bmin, bmax; int left, right; int primOffset, primCount; };
struct Object { int blasRoot; int ifaceIdx; };

struct SceneView {
    Camera cam;
    const BvhNode *tlasNodes;
    const int *tlasObjIndices;
    int tlasRoot;
    const Object *objects;
    const Interface *interfaces;
    const Texture *textures;
    const LightSource *lights;
    int lightCount;              // kernel param -> UR8 (ESSENTIAL)
    const int *lightCountPtr;
    const ColorXYZ *xyzTable;    // kernel param -> UR8 clobber (ESSENTIAL)
    int xyzCount;
};

// ---------------------------------------------------------------------------
// Forward declarations
// ---------------------------------------------------------------------------
__device__ __forceinline__ Vec3 v3Neg(const Vec3 &v);
__device__ __forceinline__ Real g_cos(Real v);
__device__ __forceinline__ Real g_sin(Real v);
__device__ __forceinline__ Real v3Len(const Vec3 &v);
__device__ __forceinline__ Real g_sqrt(Real v);

// ---------------------------------------------------------------------------
// Vector math
// ---------------------------------------------------------------------------
__device__ __forceinline__ Vec3 v3Add(const Vec3 &a, const Vec3 &b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ Vec3 v3Sub(const Vec3 &a, const Vec3 &b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ Vec3 v3Mul(Real s, const Vec3 &v) { return {s*v.x, s*v.y, s*v.z}; }
__device__ __forceinline__ Real v3Dot(const Vec3 &a, const Vec3 &b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ Vec3 v3Unit(const Vec3 &v) { Real inv = 1.0f/sqrtf(v.x*v.x+v.y*v.y+v.z*v.z); return {v.x*inv, v.y*inv, v.z*inv}; }
__device__ __forceinline__ Vec3 v3Neg(const Vec3 &v) { return {-v.x, -v.y, -v.z}; }
__device__ __forceinline__ Real v3Len(const Vec3 &v) { return g_sqrt(v.x*v.x + v.y*v.y + v.z*v.z); }
__device__ __forceinline__ Real g_sqrt(Real v) { return sqrtf(v); }
__device__ __forceinline__ Real g_exp(Real v) { return expf(v); }
__device__ __forceinline__ Real g_min(Real a, Real b) { return a < b ? a : b; }
__device__ __forceinline__ Real g_max(Real a, Real b) { return a > b ? a : b; }
__device__ __forceinline__ Real g_abs(Real v) { return fabsf(v); }
__device__ __forceinline__ bool g_isfinite(Real v) { return isfinite(v); }
__device__ __forceinline__ Real g_cos(Real v) { return cosf(v); }
__device__ __forceinline__ Real g_sin(Real v) { return sinf(v); }
__device__ __forceinline__ Real g_lerpInterval(Real l1, Real l2, Real v, Real c1, Real c2) {
    return c1 + (c2 - c1) * g_max((Real)0.0f, g_min((Real)1.0f, (v - l1) / (l2 - l1)));
}

static constexpr Real GPU_EPS = 1e-6f;
static constexpr Real GPU_INF = 1e30f;
static constexpr Real GPU_T_EPS = 1e-6f;

// ---------------------------------------------------------------------------
// Pcg32 RNG
// ---------------------------------------------------------------------------
struct Pcg32 { uint64_t state; };
__device__ __forceinline__ void rng_seed(Pcg32 &rng, uint64_t seed, uint64_t pixelIdx, uint64_t sampleIdx) {
    rng.state = seed ^ pixelIdx ^ sampleIdx;
}
__device__ __forceinline__ Real rng_nextReal(Pcg32 &rng) {
    rng.state = rng.state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (Real)((rng.state >> 32) & 0xFFFFFFFFu) / 4294967296.0f;
}
__device__ __forceinline__ uint32_t rng_nextInt(Pcg32 &rng, uint32_t bound) {
    rng.state = rng.state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)((rng.state >> 32) % bound);
}

// ---------------------------------------------------------------------------
// Sphere intersection
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool intersectSphereDistance(Vec3 center, Real radius,
                                                         const Ray &ray, Real maxT,
                                                         Real &tOut) {
    Vec3 W = v3Sub(ray.start, center);
    Real a = v3Dot(ray.direction, ray.direction);
    if (a <= GPU_EPS) return false;
    Real h = v3Dot(ray.direction, W);
    Real c = v3Dot(W, W) - radius * radius;
    Real disc = h * h - a * c;
    if (disc < (Real)0.0) return false;
    Real sqrtDisc = g_sqrt(disc);
    if (h == (Real)0.0 && c == (Real)0.0) return false;
    Real q = (h >= (Real)0.0) ? (-h - sqrtDisc) : (-h + sqrtDisc);
    Real r1 = q / a;
    Real r2 = (q != (Real)0.0) ? (c / q) : GPU_INF;
    Real t1 = g_min(r1, r2);
    Real t2 = g_max(r1, r2);
    Real t = (t1 > GPU_T_EPS) ? t1 : t2;
    if (t <= GPU_T_EPS || t > maxT) return false;
    tOut = t;
    return true;
}

// ---------------------------------------------------------------------------
// intersectSceneLights — inner loop bounded by UR-held lightCount (ESSENTIAL)
// ---------------------------------------------------------------------------
__device__ __forceinline__ LightHit intersectSceneLights(const SceneView &scene,
                                                          const Ray &ray, int nLights) {
    LightHit best{false, GPU_INF, Vec3{0, 0, 0}, -1};
    if (nLights <= 0 || scene.lights == nullptr) return best;
#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        const LightSource ls = scene.lights[i];
        Real t;
        if (intersectSphereDistance(ls.center, ls.radius, ray, best.distance, t)) {
            if (t <= best.distance) {
                best.collide = true;
                best.distance = t;
                best.lightIdx = i;
            }
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// evalBSDF — creates register pressure inside tracePath loop (ESSENTIAL)
// ---------------------------------------------------------------------------
__device__ __forceinline__ Real evalBSDF(Vec3 l, Vec3 v, Vec3 N,
                                          Real alpha, Real lambda) {
    Real NdotL = v3Dot(N, l);
    Real NdotV = v3Dot(N, v);
    Vec3 m = v3Unit(v3Add(l, v));
    Real NdotM = v3Dot(N, m);
    Real MdotL = v3Dot(m, l);
    Real MdotV = v3Dot(m, v);
    Real F0 = 0.04f;
    Real y = (Real)1.0 - g_abs(MdotV);
    Real y2 = y * y;
    Real y5 = y2 * y2 * y;
    Real F = F0 + ((Real)1.0 - F0) * y5;
    Real alpha2 = alpha * alpha;
    Real NdotM2 = NdotM * NdotM;
    Real denomPart = NdotM2 * (alpha2 - (Real)1.0) + (Real)1.0;
    Real D = alpha2 / (3.1415926f * denomPart * denomPart);
    Real GTermDenom = NdotL * g_sqrt(alpha2 + ((Real)1.0 - alpha2) * NdotV * NdotV) +
                      NdotV * g_sqrt(alpha2 + ((Real)1.0 - alpha2) * NdotL * NdotL);
    Real GTerm = (Real)2.0 * g_abs(NdotV) * g_abs(NdotL) / GTermDenom;
    Real BRDF = D * F * GTerm / g_abs((Real)4.0 * NdotL * NdotV);
    Real diffusion = 0.8f / 3.1415926f * ((Real)1.0 - F);
    return BRDF + diffusion;
}

// ---------------------------------------------------------------------------
// sampleNEE — creates register pressure + divergence inside tracePath (ESSENTIAL)
// ---------------------------------------------------------------------------
__device__ __forceinline__ Real sampleNEE(const SceneView &scene,
                                           const Hit &hit, Vec3 collidePoint,
                                           Pcg32 &rng, const Ray &ray,
                                           int nLights) {
    if (nLights <= 0 || scene.lights == nullptr) return (Real)0.0;
    int lightIdx = (int)rng_nextInt(rng, (uint32_t)nLights);
    const LightSource src = scene.lights[lightIdx];

    Real u = rng_nextReal(rng);
    Real rv = rng_nextReal(rng);
    Real theta = (Real)2.0 * 3.1415926f * u;
    Real z = (Real)1.0 - (Real)2.0 * rv;
    Real sinPhi = g_sqrt(g_max((Real)0.0, (Real)1.0 - z * z));
    Vec3 lightN{sinPhi * g_cos(theta), sinPhi * g_sin(theta), z};
    Vec3 point = v3Add(src.center, v3Mul(src.radius, lightN));

    Vec3 v = v3Neg(ray.direction);
    Vec3 l = v3Unit(v3Sub(point, collidePoint));
    Vec3 N = hit.normal;
    if (v3Dot(N, v) < (Real)0.0) N = v3Neg(N);

    Real roughness = 0.5f;
    Real alpha = roughness * roughness;

    Real dist = (v3Dot(l, v) * v3Dot(N, l) > GPU_EPS) ? 1.0f : 0.0f;
    if (dist == (Real)0.0) return (Real)0.0;

    Real BSDFTerm = evalBSDF(l, v, N, alpha, ray.wavelength);
    if (BSDFTerm <= (Real)0.0) return (Real)0.0;

    Real distance = v3Len(v3Sub(point, collidePoint));
    Real beers = g_exp(-0.1f * distance);

    return 1.0f * BSDFTerm * beers * g_abs(v3Dot(N, l));
}

// ---------------------------------------------------------------------------
// BVH intersection — stack + divergence state (ESSENTIAL)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool intersectAABB(Vec3 bmin, Vec3 bmax, Vec3 orig,
                                               Vec3 invDir, Real maxT, Real &tminOut) {
    Real t0x = (bmin.x - orig.x) * invDir.x;
    Real t1x = (bmax.x - orig.x) * invDir.x;
    Real tmin = g_min(t0x, t1x);
    Real tmax = g_max(t0x, t1x);
    Real t0y = (bmin.y - orig.y) * invDir.y;
    Real t1y = (bmax.y - orig.y) * invDir.y;
    tmin = g_max(tmin, g_min(t0y, t1y));
    tmax = g_min(tmax, g_max(t0y, t1y));
    Real t0z = (bmin.z - orig.z) * invDir.z;
    Real t1z = (bmax.z - orig.z) * invDir.z;
    tmin = g_max(tmin, g_min(t0z, t1z));
    tmax = g_min(tmax, g_max(t0z, t1z));
    tminOut = tmin;
    return tmax >= g_max((Real)0.0, tmin) && tmin < maxT;
}

__device__ __forceinline__ Vec3 safeInvDir(Vec3 d) {
    auto inv = [](Real v) { return g_abs(v) > 1e-20f ? (Real)1.0f / v : (v >= 0.0f ? 1e20f : -1e20f); };
    return {inv(d.x), inv(d.y), inv(d.z)};
}

__device__ __forceinline__ Hit intersectSceneObjects(const SceneView &scene,
                                                      const Ray &ray) {
    Hit best{false, GPU_INF, Vec3{0, 0, 0}, -1};
    if (scene.tlasRoot < 0) return best;
    Vec3 invDir = safeInvDir(ray.direction);
    Real bestT = GPU_INF;
    int stack[32];
    int sp = 0;
    stack[sp++] = scene.tlasRoot;
    while (sp > 0) {
        const BvhNode node = scene.tlasNodes[stack[--sp]];
        Real nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, bestT, nodeTmin)) continue;
        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                int objIdx = scene.tlasObjIndices[node.primOffset + i];
                (void)objIdx;
            }
        } else {
            if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// tracePath — divergent outer loop (ESSENTIAL)
// ---------------------------------------------------------------------------
__device__ __forceinline__ Real tracePath(const SceneView &scene, const Ray &initRay,
                                           Pcg32 &rng, int maxDepth, int nLights) {
    Real intensity = (Real)0.0;
    Real throughput = (Real)1.0;
    Real extinctionFactor = (Real)0.0;
    Ray curRay = initRay;
    bool isSpecularBounce = true;

    for (int i = 0; i < maxDepth; i++) {
        Hit objHit = intersectSceneObjects(scene, curRay);
        LightHit lightHit = intersectSceneLights(scene, curRay, nLights);

        Real travelingDistance = g_min(lightHit.distance, objHit.distance);
        throughput *= g_exp(-extinctionFactor * travelingDistance);

        if (!objHit.collide && !lightHit.collide) {
            return (Real)0.0;
        }

        bool collideLightFirst = lightHit.collide && (lightHit.distance <= objHit.distance);
        if (collideLightFirst) {
            if (isSpecularBounce) {
                intensity += throughput * 1.0f;
                break;
            }
            intensity += throughput * 0.5f;
            break;
        }

        if (objHit.collide) {
            Real NEEres = sampleNEE(scene, objHit, curRay.start, rng, curRay, nLights);
            intensity += throughput * NEEres;
        }

        throughput *= (Real)0.9;
        curRay.direction = v3Mul((Real)0.5f, curRay.direction);
        curRay.start = v3Add(curRay.start, v3Mul((Real)0.01f, curRay.direction));

        if (i > 3 && !isSpecularBounce) {
            Real chanceToLive = g_max((Real)0.05f, g_min((Real)1.0f, throughput));
            if (rng_nextReal(rng) > chanceToLive) break;
            throughput /= chanceToLive;
        }
    }
    return intensity;
}

// ---------------------------------------------------------------------------
// Kernel — epilogue clobbers UR8 with xyzTable pointer (ESSENTIAL)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void renderKernel(
    SceneView scene, int imgW, int imgH, int maxDepth, uint32_t seed,
    int sampleOffset, int batchSpp, double *accumX, double *accumY,
    double *accumZ, unsigned long long *counts) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int s = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= imgW || row >= imgH || s >= batchSpp) return;

    int y = imgH - row - 1;
    uint64_t pixelIdx = (uint64_t)row * (uint64_t)imgW + (uint64_t)x;
    uint64_t sampleIdx = (uint64_t)sampleOffset + (uint64_t)s;

    Pcg32 rng;
    rng_seed(rng, seed, pixelIdx, sampleIdx);

    Real fixedX = (Real)x + rng_nextReal(rng);
    Real fixedY = (Real)y + rng_nextReal(rng);
    constexpr Real intervalSize = (Real)400.0;
    Real lambda = rng_nextReal(rng) * intervalSize + (Real)390.0;

    Real cx = g_lerpInterval((Real)0.0, scene.cam.width, fixedX, scene.cam.startX, scene.cam.endX);
    Real cy = g_lerpInterval((Real)0.0, scene.cam.height, fixedY, scene.cam.startY, scene.cam.endY);
    Vec3 dir = v3Sub(Vec3{cx, cy, scene.cam.z}, scene.cam.start);
    Ray initRay = {scene.cam.start, v3Unit(dir), lambda};

    Real intensityResult = tracePath(scene, initRay, rng, maxDepth, scene.lightCount);
    if (!g_isfinite(intensityResult)) return;

    intensityResult = g_min(intensityResult, (Real)1e7);

    // Epilogue: xyzTable reload clobbers UR8 holding lightCount (ESSENTIAL)
    ColorXYZ xyz = {0, 0, 0};
    if (scene.xyzTable != nullptr && scene.xyzCount > 0) {
        int slot = (int)((lambda - (Real)390.0) / (Real)5.0);
        if (slot >= 0 && slot < scene.xyzCount - 1) {
            xyz = scene.xyzTable[slot];
        }
    }
    Real scale = intensityResult * intervalSize;

    atomicAdd(&accumX[pixelIdx], (double)(scale * xyz.X));
    atomicAdd(&accumY[pixelIdx], (double)(scale * xyz.Y));
    atomicAdd(&accumZ[pixelIdx], (double)(scale * xyz.Z));
    atomicAdd(&counts[pixelIdx], 1ULL);
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------
int main() {
    const int W = 720, H = 480;
    const int NP = W * H;
    const int SPP = 64;
    const int MAX_DEPTH = 32;

    LightSource h_lights[4] = {
        {{0.0f, 5.0f, 0.0f}, 1.0f, 0, 0},
        {{0.0f, -5.0f, 0.0f}, 1.0f, 1, 0},
        {{5.0f, 0.0f, 0.0f}, 0.5f, 2, 0},
        {{-5.0f, 0.0f, 0.0f}, 0.3f, 3, 0},
    };
    ColorXYZ h_xyz[100] = {};
    for (int i = 0; i < 100; i++) { h_xyz[i].X = (Real)i * 0.01f; h_xyz[i].Y = 0; h_xyz[i].Z = 0; }

    LightSource *d_lights;
    ColorXYZ *d_xyz;
    double *d_accumX, *d_accumY, *d_accumZ;
    unsigned long long *d_counts;
    BvhNode *d_tlas;
    int *d_tlasObj;
    Object *d_objects;
    Interface *d_interfaces;
    Texture *d_textures;

    CUDA_CHECK(cudaMalloc(&d_lights, 4 * sizeof(LightSource)));
    CUDA_CHECK(cudaMalloc(&d_xyz, 100 * sizeof(ColorXYZ)));
    CUDA_CHECK(cudaMalloc(&d_accumX, NP * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_accumY, NP * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_accumZ, NP * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_counts, NP * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_tlas, sizeof(BvhNode)));
    CUDA_CHECK(cudaMalloc(&d_tlasObj, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_objects, sizeof(Object)));
    CUDA_CHECK(cudaMalloc(&d_interfaces, sizeof(Interface)));
    CUDA_CHECK(cudaMalloc(&d_textures, sizeof(Texture)));
    CUDA_CHECK(cudaMemcpy(d_lights, h_lights, 4 * sizeof(LightSource), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xyz, h_xyz, 100 * sizeof(ColorXYZ), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_accumX, 0, NP * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_accumY, 0, NP * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_accumZ, 0, NP * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_counts, 0, NP * sizeof(unsigned long long)));

    // Large sphere — many rays hit, creating divergence
    BvhNode h_tlas{};
    h_tlas.bmin = {-3.0f, -3.0f, -3.0f};
    h_tlas.bmax = {3.0f, 3.0f, 3.0f};
    h_tlas.left = -1; h_tlas.right = -1;
    h_tlas.primOffset = 0; h_tlas.primCount = 1;
    CUDA_CHECK(cudaMemcpy(d_tlas, &h_tlas, sizeof(BvhNode), cudaMemcpyHostToDevice));

    int h_tlasObj[1] = {0};
    CUDA_CHECK(cudaMemcpy(d_tlasObj, h_tlasObj, sizeof(int), cudaMemcpyHostToDevice));

    Object h_obj{}; h_obj.blasRoot = 0; h_obj.ifaceIdx = 0;
    CUDA_CHECK(cudaMemcpy(d_objects, &h_obj, sizeof(Object), cudaMemcpyHostToDevice));

    Interface h_iface{}; h_iface.inTexIdx = 0; h_iface.outTexIdx = 0; h_iface.roughness = 0.0f;
    CUDA_CHECK(cudaMemcpy(d_interfaces, &h_iface, sizeof(Interface), cudaMemcpyHostToDevice));

    Texture h_tex{};
    h_tex.tags = 0; h_tex.refrKind = 1; h_tex.baseKind = 0;
    h_tex.sigmaKind = 0; h_tex.phaseKind = 0; h_tex.concentration = 0.0f;
    h_tex.refrLutOffset = -1; h_tex.baseLutOffset = -1; h_tex.sigmaLutOffset = -1;
    CUDA_CHECK(cudaMemcpy(d_textures, &h_tex, sizeof(Texture), cudaMemcpyHostToDevice));

    SceneView scene{};
    scene.lights = d_lights;
    scene.lightCount = 4;
    scene.xyzTable = d_xyz;
    scene.xyzCount = 100;
    scene.cam = {2.0f, 2.0f, -1.0f, 1.0f, -1.0f, 1.0f, 5.0f, {0,0,0}};
    scene.tlasRoot = 0;
    scene.objects = d_objects;
    scene.interfaces = d_interfaces;
    scene.textures = d_textures;
    scene.tlasNodes = d_tlas;
    scene.tlasObjIndices = d_tlasObj;
    scene.lightCountPtr = nullptr;

    dim3 block(8, 4, 4);
    dim3 grid((W + 7) / 8, (H + 3) / 4, (SPP + 3) / 4);

    renderKernel<<<grid, block>>>(scene, W, H, MAX_DEPTH, 42u, 0, SPP,
                                  d_accumX, d_accumY, d_accumZ, d_counts);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("DONE\n");
    cudaFree(d_lights);
    cudaFree(d_xyz);
    cudaFree(d_accumX);
    cudaFree(d_accumY);
    cudaFree(d_accumZ);
    cudaFree(d_counts);
    cudaFree(d_tlas);
    cudaFree(d_tlasObj);
    cudaFree(d_objects);
    cudaFree(d_interfaces);
    cudaFree(d_textures);
    return 0;
}
