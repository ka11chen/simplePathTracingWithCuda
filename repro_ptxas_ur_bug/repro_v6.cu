// Standalone single-warp CUDA reproducer v6 (ZERO repo dependencies!):
// Exact 9-node TLAS + exact bounce 0..3 trace (s12_tables.cuh) + TRUE kOccMaskB2
// from block (43,97,5) warp z=1.
//
// Compile flags:
//   -DUSE_FIX=0|1        (0 = TLAS `return false;`, 1 = 1-level `occluded=true; break;`)
//   -DANYHIT_MODE=0..3:
//      0 = 5-line bitmask table (fewest barriers, B0..B4)
//      1 = 5-line bitmask + divergent FMA latency loop
//      2 = nested while+for with inner `return true;` (B0..B8)
//      3 = synthetic BVH while+for reading global blasNodes without inner `return true;` (B0..B9, matches s13_no_blas_break!)
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "s12_tables.cuh"

#ifndef USE_FIX
#define USE_FIX 0
#endif

#ifndef ANYHIT_MODE
#define ANYHIT_MODE 0
#endif

struct Vec3 { float x, y, z; };
struct Ray  { Vec3 start, dir; float wavelength; };
struct BvhNode { Vec3 bmin, bmax; int left, right, primOffset, primCount; };
struct Light { Vec3 center; float radius; int kind, lutOffset; };
struct ColorXYZ { float X, Y, Z; };

struct SceneView {
    const BvhNode *tlasNodes;
    const int *tlasObjIndices;
    int tlasRoot;
    const BvhNode *blasNodes;
    const int *objBlasRoot;
    const Light *lights;
    int lightCount;
    const ColorXYZ *xyzTable;
    int xyzCount;
};

__device__ __forceinline__ float vdot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ Vec3 vsub(Vec3 a, Vec3 b)  { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ Vec3 vadd(Vec3 a, Vec3 b)  { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ Vec3 vmul(float s, Vec3 a) { return {s*a.x, s*a.y, s*a.z}; }
__device__ __forceinline__ Vec3 vunit(Vec3 a) {
    float l = sqrtf(vdot(a, a));
    return l > 1e-6f ? vmul(1.0f / l, a) : Vec3{0.f, 0.f, 0.f};
}

__device__ __forceinline__ Vec3 safeInvDir(Vec3 d) {
    auto inv = [](float v) {
        if (fabsf(v) < 1e-20f) return (v >= 0.0f) ? 1e20f : -1e20f;
        return 1.0f / v;
    };
    return {inv(d.x), inv(d.y), inv(d.z)};
}

__device__ __forceinline__ bool intersectAABB(Vec3 bmin, Vec3 bmax, Vec3 orig, Vec3 invDir, float maxT) {
    float t1 = (bmin.x - orig.x) * invDir.x, t2 = (bmax.x - orig.x) * invDir.x;
    float tmin = fminf(t1, t2), tmax = fmaxf(t1, t2);
    t1 = (bmin.y - orig.y) * invDir.y; t2 = (bmax.y - orig.y) * invDir.y;
    tmin = fmaxf(tmin, fminf(t1, t2)); tmax = fminf(tmax, fmaxf(t1, t2));
    t1 = (bmin.z - orig.z) * invDir.z; t2 = (bmax.z - orig.z) * invDir.z;
    tmin = fmaxf(tmin, fminf(t1, t2)); tmax = fminf(tmax, fmaxf(t1, t2));
    return tmax >= fmaxf(0.0f, tmin) && tmin < maxT;
}

__device__ __forceinline__ bool intersectSphere(Vec3 center, float radius, const Ray &ray, float maxT, float &tOut) {
    Vec3 W = vsub(ray.start, center);
    float a = vdot(ray.dir, ray.dir);
    float h = vdot(ray.dir, W);
    float c = vdot(W, W) - radius * radius;
    float disc = h * h - a * c;
    if (disc < 0.0f) return false;
    float sq = sqrtf(disc);
    if (h == 0.0f && c == 0.0f) return false;
    float q = (h >= 0.0f) ? (-h - sq) : (-h + sq);
    float r1 = q / a;
    float r2 = (q != 0.0f) ? (c / q) : 1e30f;
    float t1 = fminf(r1, r2), t2 = fmaxf(r1, r2);
    float t = (t1 > 1e-4f) ? t1 : t2;
    if (t <= 1e-4f || t > maxT) return false;
    tOut = t;
    return true;
}

__device__ __forceinline__ bool intersectSceneLights(const SceneView &sc, const Ray &ray) {
    bool hit = false;
    float bestT = 1e30f;
    const int nLights = sc.lightCount;
    const Light *lights = sc.lights;
    if (nLights <= 0 || lights == nullptr) return false;
#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        Light ls = lights[i];
        float t;
        if (intersectSphere(ls.center, ls.radius, ray, bestT, t)) {
            if (t <= bestT) { bestT = t; hit = true; }
        }
    }
    return hit;
}

__device__ __forceinline__ bool anyHitObj(const SceneView &sc, int objIdx, const Ray &ray,
                                          Vec3 invDir, float maxT, int lane) {
    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, 0x00000400U, 0x00020088U,
        0x01000000U, 0x02040000U, 0x04000002U, 0x00000000U
    };
#if ANYHIT_MODE == 0
    (void)sc; (void)ray; (void)invDir; (void)maxT;
    return ((kOccMask[objIdx & 7] >> lane) & 1U) != 0U;
#elif ANYHIT_MODE == 1
    (void)sc; (void)maxT;
    float acc = ray.start.x * invDir.x;
    int reps = 64 * (1 + (objIdx & 3));
#pragma unroll 1
    for (int d = 0; d < reps; d++) {
        acc = fmaf(acc, 0.9999f, (float)d * 1e-4f);
    }
    return (acc < 1e30f) && (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U);
#elif ANYHIT_MODE == 2
    int root = sc.objBlasRoot[objIdx & 7];
    if (root < 0) return false;
    int sp = 0, st[8];
    st[sp++] = 2 + (objIdx & 1);
    while (sp > 0) {
        int n = st[--sp];
        if (n <= 1) {
#pragma unroll 1
            for (int k = 0; k < 2; k++) {
                float acc = ray.start.x * invDir.x + (float)k - maxT;
                if (acc < 1e30f && (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U)) return true;
            }
        } else if (sp + 2 <= 8) {
            st[sp++] = n - 1;
            st[sp++] = n - 2;
        }
    }
    return false;
#else
    // Mode 3: real BVH traversal over global blasNodes without inner `return true;` (matches s13_no_blas_break)
    int root = sc.objBlasRoot[objIdx & 7];
    if (root < 0) return false;
    int stack[32], sp = 0;
    stack[sp++] = root;
    bool hitAny = false;
    while (sp > 0) {
        const BvhNode node = sc.blasNodes[stack[--sp]];
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT)) continue;
        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                float s = 0.0f;
                int kind = (objIdx + i) & 3;
                if (kind == 0) {
                    s = vdot(ray.dir, node.bmin) + 1.0f;
                } else if (kind == 1) {
                    float ttmp;
                    s = intersectSphere(node.bmin, 10.0f, ray, maxT, ttmp) ? ttmp : 1.0f;
                } else {
#pragma unroll 1
                    for (int e = 0; e < 3; e++) {
                        s += (node.bmax.x - ray.start.x) * 1e-6f + (float)e;
                    }
                }
                if (s > -1e30f && (((kOccMask[objIdx & 7] >> lane) & 1U) != 0U)) hitAny = true;
            }
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return hitAny;
#endif
}

__device__ __forceinline__ bool visibilityTest(const SceneView &sc, const Ray &sr, float dist, int lane) {
    float maxT = dist - 1e-4f;
    if (maxT <= 1e-4f) return true;
#if USE_FIX
    bool occluded = false;
#endif
    if (sc.tlasRoot >= 0) {
        Vec3 invDir = safeInvDir(sr.dir);
        int stack[32];
        int sp = 0;
        stack[sp++] = sc.tlasRoot;
        while (sp > 0) {
            const BvhNode node = sc.tlasNodes[stack[--sp]];
            if (!intersectAABB(node.bmin, node.bmax, sr.start, invDir, maxT)) continue;
            if (node.primCount > 0) {
#pragma unroll 1
                for (int i = 0; i < node.primCount; i++) {
                    int objIdx = sc.tlasObjIndices[node.primOffset + i];
#if USE_FIX
                    if (anyHitObj(sc, objIdx, sr, invDir, maxT, lane)) { occluded = true; break; }
#else
                    if (anyHitObj(sc, objIdx, sr, invDir, maxT, lane)) return false;
#endif
                }
            } else if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }
#if USE_FIX
            if (occluded) break;
#endif
        }
    }
#if USE_FIX
    return !occluded;
#else
    return true;
#endif
}

__device__ __forceinline__ ColorXYZ wavelengthToXYZ(const SceneView &sc, float lam) {
    if (sc.xyzTable == nullptr || sc.xyzCount <= 0) return {0.f, 0.f, 0.f};
    if (lam < 390.0f || lam > 835.0f) return {0.f, 0.f, 0.f};
    int slot = (int)((lam - 390.0f) / 5.0f);
    int lastIdx = sc.xyzCount - 1;
    if (slot < 0) return {0.f, 0.f, 0.f};
    if (slot >= lastIdx) return sc.xyzTable[lastIdx];
    ColorXYZ c1 = sc.xyzTable[slot], c2 = sc.xyzTable[slot + 1];
    float t = (lam - (390.0f + 5.0f * (float)slot)) / 5.0f;
    return {c1.X + (c2.X - c1.X) * t, c1.Y + (c2.Y - c1.Y) * t, c1.Z + (c2.Z - c1.Z) * t};
}

__device__ __forceinline__ float tracePath(const SceneView &sc, const Ray &initRay, int maxDepth, int lane) {
    float intensity = 0.0f;
    float throughput = 1.0f;
    Ray curRay = initRay;
    int loopLim = (maxDepth < 4) ? maxDepth : 4;
#pragma unroll 1
    for (int i = 0; i < loopLim; i++) {
        bool hitL = intersectSceneLights(sc, curRay);
        const RecStep rs = kRecStep[i][lane];
        if (rs.action == 1) return 0.0f;
        if (rs.action == 2) { intensity += throughput + (hitL ? 0.1f : 0.0f); break; }
        if (rs.action == 3) break;
        if (rs.doNEE) {
            Ray sr{{rs.sx, rs.sy, rs.sz}, {rs.dx, rs.dy, rs.dz}, curRay.wavelength};
            if (visibilityTest(sc, sr, rs.sdist, lane)) {
                intensity += throughput / (rs.sdist * rs.sdist + 1.0f);
            }
        }
        throughput *= rs.scale;
        curRay = {{rs.nsx, rs.nsy, rs.nsz}, {rs.ndx, rs.ndy, rs.ndz}, curRay.wavelength};
    }
    return intensity;
}

__global__ __launch_bounds__(128) void reproKernel(
    SceneView sc, int imgW, int imgH, int maxDepth, int batchSpp,
    double *accumX, double *accumY, double *accumZ, unsigned long long *counts) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int s = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= imgW || row >= imgH || s >= batchSpp) return;
    if (blockIdx.x != 0 || blockIdx.y != 0 || blockIdx.z != 0 || threadIdx.z != 1) return;

    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    uint64_t pixelIdx = (uint64_t)row * (uint64_t)imgW + (uint64_t)x;
    float lam = 400.0f + 10.0f * (float)lane;
    Ray initRay{{360.f, 320.f, 200.f}, vunit({0.f, 0.f, -1.f}), lam};

    float intensity = tracePath(sc, initRay, maxDepth, lane);
    if (!isfinite(intensity)) return;
    ColorXYZ xyz = wavelengthToXYZ(sc, lam);
    atomicAdd(&accumX[pixelIdx], (double)(intensity * xyz.X));
    atomicAdd(&accumY[pixelIdx], (double)(intensity * xyz.Y));
    atomicAdd(&accumZ[pixelIdx], (double)(intensity * xyz.Z));
    atomicAdd(&counts[pixelIdx], 1ULL);
}

static void *allocVmmPos(size_t bytes, unsigned long long hint, size_t off) {
    cuInit(0);
    CUdevice dev = 0;
    cuDeviceGet(&dev, 0);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    size_t sz = ((bytes + off + gran - 1) / gran) * gran;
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
    return (void *)(va + off);
}

int main() {
    BvhNode h_tlas[9] = {
        /*0*/ {{-7.202160034e+02f,1.597839966e+02f,-4.802160034e+02f},{1.440215942e+03f,7.202160034e+02f,2.402160034e+02f},1,6,0,0},
        /*1*/ {{-7.202160034e+02f,1.597839966e+02f,-4.802160034e+02f},{1.440215942e+03f,7.202160034e+02f,2.402160034e+02f},2,5,0,0},
        /*2*/ {{-7.202160034e+02f,1.597839966e+02f,-4.802160034e+02f},{1.440215942e+03f,7.202160034e+02f,-2.639855957e+02f},3,4,0,0},
        /*3*/ {{1.079856033e+02f,1.679855957e+02f,-4.080144043e+02f},{2.520144043e+02f,4.596108093e+02f,-2.639855957e+02f},-1,-1,0,2},
        /*4*/ {{-7.202160034e+02f,1.597839966e+02f,-4.802160034e+02f},{1.440215942e+03f,7.202160034e+02f,-4.797839966e+02f},-1,-1,2,1},
        /*5*/ {{-7.202160034e+02f,1.597839966e+02f,-4.802160034e+02f},{1.440215942e+03f,1.602160034e+02f,2.402160034e+02f},-1,-1,3,1},
        /*6*/ {{2.879927979e+02f,1.776375732e+02f,-4.159052734e+02f},{6.102127075e+02f,4.758126526e+02f,-2.560947571e+02f},7,8,0,0},
        /*7*/ {{2.879927979e+02f,1.776375732e+02f,-3.858921814e+02f},{4.320072021e+02f,4.636661072e+02f,-2.925723572e+02f},-1,-1,4,2},
        /*8*/ {{4.697873230e+02f,1.823842621e+02f,-4.159052734e+02f},{6.102127075e+02f,4.758126526e+02f,-2.560947571e+02f},-1,-1,6,2},
    };
    int h_objIdx[8] = {6, 2, 1, 0, 7, 3, 5, 4};

    // Synthetic 3-node BLAS per object (always hit by rays hitting the parent TLAS leaf)
    BvhNode h_blas[3] = {
        {{-1e4f, -1e4f, -1e4f}, {1e4f, 1e4f, 1e4f}, 1, 2, 0, 0},
        {{-1e4f, -1e4f, -1e4f}, {1e4f, 1e4f, 1e4f}, -1, -1, 0, 2},
        {{-1e4f, -1e4f, -1e4f}, {1e4f, 1e4f, 1e4f}, -1, -1, 2, 2},
    };
    int h_objBlasRoot[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    Light h_lights[4] = {
        {{0.f, 480.f, -192.f}, 72.f, 1, -1},
        {{360.f, 240.f, -462.f}, 18.f, 2, -1},
        {{720.f, 480.f, -192.f}, 72.f, 0, 0},
        {{0.f, 480.f, 0.f}, 180.f, 2, -1},
    };
    ColorXYZ h_xyz[90];
    for (int i = 0; i < 90; i++) h_xyz[i] = {0.5f, 0.5f, 0.5f};

    BvhNode *d_tlas = nullptr, *d_blas = nullptr;
    int *d_objIdx = nullptr, *d_objBlasRoot = nullptr;
    Light *d_lights = nullptr;
    cudaMalloc(&d_tlas, sizeof(h_tlas));
    cudaMalloc(&d_blas, sizeof(h_blas));
    cudaMalloc(&d_objIdx, sizeof(h_objIdx));
    cudaMalloc(&d_objBlasRoot, sizeof(h_objBlasRoot));
    cudaMalloc(&d_lights, sizeof(h_lights));
    cudaMemcpy(d_tlas, h_tlas, sizeof(h_tlas), cudaMemcpyHostToDevice);
    cudaMemcpy(d_blas, h_blas, sizeof(h_blas), cudaMemcpyHostToDevice);
    cudaMemcpy(d_objIdx, h_objIdx, sizeof(h_objIdx), cudaMemcpyHostToDevice);
    cudaMemcpy(d_objBlasRoot, h_objBlasRoot, sizeof(h_objBlasRoot), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lights, h_lights, sizeof(h_lights), cudaMemcpyHostToDevice);

    const int W = 8, H = 4, SPP = 4;
    size_t np = (size_t)W * (size_t)H;
    ColorXYZ *d_xyz = (ColorXYZ *)allocVmmPos(sizeof(h_xyz), 0x0000700000000000ULL, 0x100);
    double *d_x = (double *)allocVmmPos(np * sizeof(double), 0x0000700001000000ULL, 0x100);
    double *d_y = (double *)allocVmmPos(np * sizeof(double), 0x0000700002000000ULL, 0x100);
    double *d_z = (double *)allocVmmPos(np * sizeof(double), 0x0000700003000000ULL, 0x100);
    unsigned long long *d_c = (unsigned long long *)allocVmmPos(np * sizeof(unsigned long long), 0x0000700004000000ULL, 0x100);
    cudaMemcpy(d_xyz, h_xyz, sizeof(h_xyz), cudaMemcpyHostToDevice);
    cudaMemset(d_x, 0, np * sizeof(double));
    cudaMemset(d_y, 0, np * sizeof(double));
    cudaMemset(d_z, 0, np * sizeof(double));
    cudaMemset(d_c, 0, np * sizeof(unsigned long long));

    SceneView sc{d_tlas, d_objIdx, 0, d_blas, d_objBlasRoot, d_lights, 4, d_xyz, 90};
    reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 4)>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("OK USE_FIX=%d ANYHIT_MODE=%d\n", USE_FIX, ANYHIT_MODE);
    return 0;
}
