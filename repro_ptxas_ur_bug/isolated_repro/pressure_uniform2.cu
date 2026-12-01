// pressure_uniform2.cu — add evalBSDF + sampleNEE back to create register pressure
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

using Real = float;
struct Vec3 { Real x, y, z; };
struct Ray { Vec3 start, direction; Real wavelength; };
struct ColorXYZ { Real X, Y, Z; };
struct Camera { Real width, height, startX, endX, startY, endY, z; Vec3 start; };
struct LightSource { Vec3 center; Real radius; int lightKind; int lutOffset; };
struct Hit { bool collide; Real distance; Vec3 normal; int objIdx; };
struct LightHit { bool collide; Real distance; Vec3 normal; int lightIdx; };

struct SceneView {
    Camera cam;
    const LightSource *lights;
    int lightCount;              // kernel param -> UR8 across loop
    const ColorXYZ *xyzTable;    // kernel param -> UR8 clobber target
    int xyzCount;
    // Uniform params for UR pressure:
    int p0, p1, p2, p3, p4, p5, p6, p7, p8, p9;
    int p10, p11, p12, p13, p14, p15, p16, p17, p18, p19;
    Real fp0, fp1, fp2, fp3, fp4, fp5, fp6, fp7, fp8, fp9;
    Real fp10, fp11, fp12, fp13, fp14, fp15, fp16, fp17, fp18, fp19;
    const LightSource *lights2;
    const LightSource *lights3;
};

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

__device__ __forceinline__ Real g_sqrt(Real v) { return sqrtf(v); }
__device__ __forceinline__ Real g_exp(Real v) { return expf(v); }
__device__ __forceinline__ Real g_min(Real a, Real b) { return a < b ? a : b; }
__device__ __forceinline__ Real g_max(Real a, Real b) { return a > b ? a : b; }
__device__ __forceinline__ Real g_abs(Real v) { return fabsf(v); }
__device__ __forceinline__ bool g_isfinite(Real v) { return isfinite(v); }
__device__ __forceinline__ Real g_cos(Real v) { return cosf(v); }
__device__ __forceinline__ Real g_sin(Real v) { return sinf(v); }

__device__ __forceinline__ Vec3 v3Add(const Vec3 &a, const Vec3 &b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ Vec3 v3Sub(const Vec3 &a, const Vec3 &b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ Vec3 v3Mul(Real s, const Vec3 &v) { return {s*v.x, s*v.y, s*v.z}; }
__device__ __forceinline__ Real v3Dot(const Vec3 &a, const Vec3 &b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ Vec3 v3Unit(const Vec3 &v) { Real inv = 1.0f/sqrtf(v.x*v.x+v.y*v.y+v.z*v.z); return {v.x*inv, v.y*inv, v.z*inv}; }

static constexpr Real GPU_EPS = 1e-6f;
static constexpr Real GPU_INF = 1e30f;
static constexpr Real GPU_T_EPS = 1e-6f;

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

// ========== evalBSDF — register pressure (ESSENTIAL) ==========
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

// ========== sampleNEE — register pressure + divergence (ESSENTIAL) ==========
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

    Vec3 v = {-ray.direction.x, -ray.direction.y, -ray.direction.z};
    Vec3 l = v3Unit(v3Sub(point, collidePoint));
    Vec3 N = hit.normal;
    if (v3Dot(N, v) < (Real)0.0) N = {-N.x, -N.y, -N.z};

    Real roughness = 0.5f;
    Real alpha = roughness * roughness;

    Real dist = (v3Dot(l, v) * v3Dot(N, l) > GPU_EPS) ? 1.0f : 0.0f;
    if (dist == (Real)0.0) return (Real)0.0;

    Real BSDFTerm = evalBSDF(l, v, N, alpha, ray.wavelength);
    if (BSDFTerm <= (Real)0.0) return (Real)0.0;

    Real distance = g_sqrt(v3Dot(v3Sub(point, collidePoint), v3Sub(point, collidePoint)));
    Real beers = g_exp(-0.1f * distance);

    return 1.0f * BSDFTerm * beers * g_abs(v3Dot(N, l));
}

// ========== tracePath — divergent outer loop (ESSENTIAL) ==========
__device__ __forceinline__ Real tracePath(const SceneView &scene, const Ray &initRay,
                                           Pcg32 &rng, int maxDepth, int nLights) {
    Real intensity = (Real)0.0;
    Real throughput = (Real)1.0;
    Real extinctionFactor = (Real)0.0;
    Ray curRay = initRay;
    int lane = (int)(rng.state & 31);

    for (int i = 0; i < maxDepth; i++) {
        bool objHit = (lane < 8) ? true : false;
        Real objDist = objHit ? 5.0f : GPU_INF;

        LightHit lightHit = intersectSceneLights(scene, curRay, nLights);
        Real lightDist = lightHit.collide ? lightHit.distance : GPU_INF;

        Real travelingDistance = g_min(lightDist, objDist);
        throughput *= g_exp(-extinctionFactor * travelingDistance);

        if (!objHit && !lightHit.collide) {
            return (Real)0.0;
        }

        if (!objHit && lightHit.collide) {
            intensity += throughput * 1.0f;
            break;
        }

        if (objHit) {
            Hit dummyHit{true, 1.0f, Vec3{0,0,0}, 0};
            Real NEEres = sampleNEE(scene, dummyHit, curRay.start, rng, curRay, nLights);
            intensity += throughput * NEEres;
        }

        throughput *= (Real)0.9;
        curRay.direction = v3Mul((Real)0.5f, curRay.direction);
        curRay.start = v3Add(curRay.start, v3Mul((Real)0.01f, curRay.direction));
    }
    return intensity;
}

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

    Real cx = (fixedX / (Real)imgW) * scene.cam.width + scene.cam.startX;
    Real cy = (fixedY / (Real)imgH) * scene.cam.height + scene.cam.startY;
    Vec3 dir = v3Sub(Vec3{cx, cy, scene.cam.z}, scene.cam.start);
    Ray initRay = {scene.cam.start, v3Unit(dir), lambda};

    Real intensityResult = tracePath(scene, initRay, rng, maxDepth, scene.lightCount);
    if (!g_isfinite(intensityResult)) return;

    intensityResult = g_min(intensityResult, (Real)1e7);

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

    CUDA_CHECK(cudaMalloc(&d_lights, 4 * sizeof(LightSource)));
    CUDA_CHECK(cudaMalloc(&d_xyz, 100 * sizeof(ColorXYZ)));
    CUDA_CHECK(cudaMalloc(&d_accumX, NP * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_accumY, NP * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_accumZ, NP * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_counts, NP * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_lights, h_lights, 4 * sizeof(LightSource), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xyz, h_xyz, 100 * sizeof(ColorXYZ), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_accumX, 0, NP * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_accumY, 0, NP * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_accumZ, 0, NP * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_counts, 0, NP * sizeof(unsigned long long)));

    SceneView scene{};
    scene.lights = d_lights;
    scene.lightCount = 4;
    scene.xyzTable = d_xyz;
    scene.xyzCount = 100;
    scene.cam = {2.0f, 2.0f, -1.0f, 1.0f, -1.0f, 1.0f, 5.0f, {0,0,0}};
    scene.p0 = 1; scene.p1 = 2; scene.p2 = 3; scene.p3 = 4; scene.p4 = 5;
    scene.p5 = 6; scene.p6 = 7; scene.p7 = 8; scene.p8 = 9; scene.p9 = 10;
    scene.p10 = 11; scene.p11 = 12; scene.p12 = 13; scene.p13 = 14; scene.p14 = 15;
    scene.p15 = 16; scene.p16 = 17; scene.p17 = 18; scene.p18 = 19; scene.p19 = 20;
    scene.fp0 = 0.1f; scene.fp1 = 0.2f; scene.fp2 = 0.3f; scene.fp3 = 0.4f; scene.fp4 = 0.5f;
    scene.fp5 = 0.6f; scene.fp6 = 0.7f; scene.fp7 = 0.8f; scene.fp8 = 0.9f; scene.fp9 = 1.0f;
    scene.fp10 = 1.1f; scene.fp11 = 1.2f; scene.fp12 = 1.3f; scene.fp13 = 1.4f; scene.fp15 = 1.5f;
    scene.fp16 = 1.6f; scene.fp17 = 1.7f; scene.fp18 = 1.8f; scene.fp19 = 1.9f;
    scene.lights2 = d_lights;
    scene.lights3 = d_lights;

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
    return 0;
}
