#include "gpu_render.h"
#include "gpu_scene.cuh"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                       \
                    cudaGetErrorString(err__));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static constexpr int WAVE_BLOCK_SIZE = 128;
static constexpr int WAVE_POOL_SIZE = 524288; // 512K paths: saturates H100 & stays hot in 50MB L2
static constexpr int SSS_STEPS_PER_WAVE = 32;
static constexpr int SSS_MAX_STEPS = 10000000;

#ifdef GPU_DOUBLE
#define LB_GEN __launch_bounds__(WAVE_BLOCK_SIZE, 8)
#define LB_ISCT __launch_bounds__(WAVE_BLOCK_SIZE, 6)
#define LB_SHADOW __launch_bounds__(WAVE_BLOCK_SIZE, 8)
#define LB_SHADE __launch_bounds__(WAVE_BLOCK_SIZE, 4)
#define LB_SSS __launch_bounds__(WAVE_BLOCK_SIZE, 4)
#else
// Targets on sm_90 (65536 regs/SM, 2048 threads/SM):
// - 16 blocks/SM (2048 thr) -> <=32 regs (100% occupancy)
// - 12 blocks/SM (1536 thr) -> <=40 regs (75% occupancy)
// - 10 blocks/SM (1280 thr) -> <=48 regs (62.5% occupancy)
#define LB_GEN __launch_bounds__(WAVE_BLOCK_SIZE, 16)
#define LB_ISCT __launch_bounds__(WAVE_BLOCK_SIZE, 12)
#define LB_SHADOW __launch_bounds__(WAVE_BLOCK_SIZE, 16)
#define LB_SHADE __launch_bounds__(WAVE_BLOCK_SIZE, 10)
#define LB_SSS __launch_bounds__(WAVE_BLOCK_SIZE, 10)
#endif

struct alignas(sizeof(GpuReal) * 2) GpuReal2 {
    GpuReal x, y;
};

static constexpr uint32_t TEX_METALLIC = 0x1U;
static constexpr uint32_t TEX_FULLY_TRANSPARENT = 0x2U;
static constexpr uint32_t TEX_HALF_TRANSPARENT = 0x6U;

/* ==================== Wavefront Queue Structures (SoA) ==================== */

struct WavePathPool {
    GpuReal4 *origWvl;   // {ox, oy, oz, wavelength}
    GpuReal4 *dirThru;   // {dx, dy, dz, throughput}
    GpuReal *intensity;  // accumulated path radiance
    GpuReal2 *extPdf;    // {extinctionFactor, prevBsdfPdf}
    ulonglong2 *rng;     // Pcg32 {state, inc}
    uint2 *meta;         // {pixelIdx, depthFlags = (depth << 1) | isSpecular}
};

struct WaveHitBuf {
    GpuReal4 *normDist; // {nx, ny, nz, dist}
    int *hitId;         // -1 = miss, >= 0 = objIdx, <= -2 = -(lightIdx + 2)
};

struct WaveShadowQueue {
    GpuReal4 *origMaxT; // {ox, oy, oz, maxT}
    GpuReal4 *dirWvl;   // {dx, dy, dz, wavelength}
    GpuReal2 *radBase;  // {neeContrib, baseIntensity}
    int2 *targetMeta;   // {targetLightIdx, dstOrNegPixel (>=0 => nxtPool idx, <0 => ~pixelIdx)}
};

struct WaveSssContext {
    GpuVec3 collidePoint;
    GpuVec3 N;
    GpuVec3 v;
    GpuComplex n1;
    GpuComplex n2;
    GpuReal preScale;
    GpuReal throughput;
    GpuReal intensity;
    GpuReal extinctionFactor;
    GpuReal iorImag;
    uint32_t pixelIdx;
    uint32_t depthFlags; // (depth << 2) | (isSpecular << 1) | isPureDelta
    int objIdx;
    int scatterTexIdx;
};

struct WaveSssQueue {
    GpuReal4 *rayOrigWvl;  // current walk {ox, oy, oz, wavelength}
    GpuReal4 *rayDirScale; // current walk {dx, dy, dz, sssScalingFactor}
    ulonglong2 *rng;       // Pcg32 {state, inc}
    int *steps;            // steps taken so far
    WaveSssContext *ctx;   // per-item static entry context
    int *activeIdxA;       // ping-pong active item indices
    int *activeIdxB;
};

/* ==================== Device Helpers ==================== */

__device__ __forceinline__ int warpAppend(int *counter) {
    unsigned int mask = __activemask();
    unsigned int laneId = threadIdx.x & 31U;
    int leader = __ffs(mask) - 1;
    int total = __popc(mask);
    int offset = __popc(mask & ((1U << laneId) - 1U));
    int base = 0;
    if ((int)laneId == leader) {
        base = atomicAdd(counter, total);
    }
    base = __shfl_sync(mask, base, leader);
    return base + offset;
}

__device__ __forceinline__ int loadPinnedLightCount(const GpuSceneView &scene) {
    const unsigned int laneId = threadIdx.x & 31U;
    return (scene.lightCountPtr != nullptr)
               ? ((const volatile int *)scene.lightCountPtr)[laneId]
               : scene.lightCount;
}

#if defined(ABLATION_OLD_BVH) || defined(ABLATION_NO_LUT)
template <typename T>
__device__ __forceinline__ const T *pinPtr(const T *ptr, int pinZero) {
    return (ptr != nullptr) ? (ptr + pinZero) : nullptr;
}

__device__ __forceinline__ void pinAblationTraversalScene(GpuSceneView &scene, int nLights) {
    const int pinZero = nLights - scene.lightCount;
    scene.lights = pinPtr(scene.lights, pinZero);
    scene.prims = pinPtr(scene.prims, pinZero);
    scene.objects = pinPtr(scene.objects, pinZero);
#ifdef ABLATION_OLD_BVH
    scene.blasNodes = pinPtr(scene.blasNodes, pinZero);
    scene.tlasNodes = pinPtr(scene.tlasNodes, pinZero);
    scene.tlasObjIndices = pinPtr(scene.tlasObjIndices, pinZero);
    scene.tlasRoot += pinZero;
    scene.polyVerts3D = pinPtr(scene.polyVerts3D, pinZero);
#endif
}
#endif

__device__ __forceinline__ bool texIsMetallic(uint32_t tags) { return (tags & TEX_METALLIC) != 0; }
__device__ __forceinline__ bool texIsTransparent(uint32_t tags) {
    return (tags & TEX_FULLY_TRANSPARENT) != 0;
}
__device__ __forceinline__ bool texIsFullyTransparent(uint32_t tags) {
    return (tags & TEX_HALF_TRANSPARENT) == TEX_FULLY_TRANSPARENT;
}
__device__ __forceinline__ bool texIsHalfTransparent(uint32_t tags) {
    return (tags & TEX_HALF_TRANSPARENT) == TEX_HALF_TRANSPARENT;
}

/* ==================== Spectral / Material Evaluation ==================== */

#ifdef ABLATION_NO_LUT

__device__ __forceinline__ GpuReal evalCustomRealLut(const GpuReal *luts, int offset,
                                                     GpuReal lambda) {
    if (luts == nullptr || offset < 0) return (GpuReal)0.0;
    GpuReal t = (lambda - GPU_LUT_MIN_LAMBDA) * ((GpuReal)1.0 / GPU_LUT_STEP);
    if (t <= (GpuReal)0.0) return luts[offset];
    if (t >= (GpuReal)(GPU_LUT_SAMPLES - 1)) return luts[offset + GPU_LUT_SAMPLES - 1];
    int idx = (int)t;
    GpuReal frac = t - (GpuReal)idx;
    return g_lerp(luts[offset + idx], luts[offset + idx + 1], frac);
}

__device__ __forceinline__ GpuComplex evalCustomComplexLut(const GpuReal *luts, int offset,
                                                           GpuReal lambda) {
    if (luts == nullptr || offset < 0) return GpuComplex{0, 0};
    GpuReal t = (lambda - GPU_LUT_MIN_LAMBDA) * ((GpuReal)1.0 / GPU_LUT_STEP);
    if (t <= (GpuReal)0.0) return GpuComplex{luts[offset], luts[offset + 1]};
    if (t >= (GpuReal)(GPU_LUT_SAMPLES - 1)) {
        int last = offset + 2 * (GPU_LUT_SAMPLES - 1);
        return GpuComplex{luts[last], luts[last + 1]};
    }
    int idx = (int)t;
    GpuReal frac = t - (GpuReal)idx;
    int base = offset + 2 * idx;
    return GpuComplex{g_lerp(luts[base], luts[base + 2], frac),
                      g_lerp(luts[base + 1], luts[base + 3], frac)};
}

__device__ __forceinline__ GpuComplex evalTableRefr(GpuReal lambda, const GpuComplex *eta,
                                                    GpuReal lambdaStep, int lineCount) {
    if (eta == nullptr || lineCount < 2) return GpuComplex{0, 0};
    if (lambda < (GpuReal)390.0) return GpuComplex{0, 0};
    if (lambda > (GpuReal)390.0 + (GpuReal)lineCount * lambdaStep) return GpuComplex{0, 0};
    int slot = (int)((lambda - (GpuReal)390.0) / lambdaStep);
    if (slot < 0 || slot + 1 >= lineCount) return GpuComplex{0, 0};
    GpuReal preLambda = (GpuReal)390.0 + lambdaStep * (GpuReal)slot;
    GpuReal nxtLambda = (GpuReal)390.0 + lambdaStep * (GpuReal)(slot + 1);
    return GpuComplex{g_lerpInterval(preLambda, nxtLambda, lambda, eta[slot].R, eta[slot + 1].R),
                      g_lerpInterval(preLambda, nxtLambda, lambda, eta[slot].I, eta[slot + 1].I)};
}

__device__ __forceinline__ GpuComplex evalRefractiveIndex(const GpuSceneView &scene,
                                                          const GpuTexture &tex, GpuReal lambda) {
    switch (tex.refrKind) {
    case PT_REFR_AIR:
        return GpuComplex{(GpuReal)1.0, (GpuReal)0.0};
    case PT_REFR_PLASTIC:
        return GpuComplex{(GpuReal)1.5, (GpuReal)0.0};
    case PT_REFR_AEROGEL:
        return GpuComplex{(GpuReal)1.01, (GpuReal)1e-7};
    case PT_REFR_DIAMOND: {
        GpuReal x = lambda * (GpuReal)1e-3;
        GpuReal t1 = (GpuReal)0.1750 / x;
        GpuReal t2 = (GpuReal)0.1060 / x;
        GpuReal n2 = (GpuReal)1.0 + (GpuReal)0.3306 / ((GpuReal)1.0 - t1 * t1) +
                     (GpuReal)4.3356 / ((GpuReal)1.0 - t2 * t2);
        return GpuComplex{g_sqrt(n2), (GpuReal)0.0};
    }
    case PT_REFR_MARBLE: {
        GpuReal l = lambda * (GpuReal)1e-3;
        GpuReal l2 = l * l;
        GpuReal n2 = (GpuReal)0.73358749 +
                     ((GpuReal)0.96464345 * l2) / (l2 - (GpuReal)1.94325203e-2) +
                     ((GpuReal)1.82831454 * l2) / (l2 - (GpuReal)120.0);
        return GpuComplex{g_sqrt(n2), (GpuReal)6e-6};
    }
    case PT_REFR_PINK_MARBLE: {
        GpuReal k;
        if (lambda < (GpuReal)470.0) {
            k = (GpuReal)6e-6;
        } else if (lambda < (GpuReal)530.0) {
            k = g_lerp((GpuReal)6e-6, (GpuReal)8e-6, (lambda - (GpuReal)470.0) / (GpuReal)60.0);
        } else if (lambda < (GpuReal)650.0) {
            k = g_lerp((GpuReal)8e-6, (GpuReal)2e-6, (lambda - (GpuReal)530.0) / (GpuReal)120.0);
        } else {
            k = (GpuReal)2e-6;
        }
        GpuReal l = lambda * (GpuReal)1e-3;
        GpuReal l2 = l * l;
        GpuReal n2 = (GpuReal)0.73358749 +
                     ((GpuReal)0.96464345 * l2) / (l2 - (GpuReal)1.94325203e-2) +
                     ((GpuReal)1.82831454 * l2) / (l2 - (GpuReal)120.0);
        return GpuComplex{g_sqrt(n2), k};
    }
    case PT_REFR_SAPPHIRE: {
        GpuComplex eCombined =
            evalTableRefr(lambda, scene.sapphireEC, (GpuReal)10.0, scene.sapphireCount);
        GpuReal l = lambda * (GpuReal)1e-3;
        GpuReal l2 = l * l;
        GpuReal nterm1 = (GpuReal)1.5039759 * l2 / (l2 - (GpuReal)(0.0740288 * 0.0740288));
        GpuReal nterm2 = (GpuReal)0.55069141 * l2 / (l2 - (GpuReal)(0.1216529 * 0.1216529));
        GpuReal nterm3 = (GpuReal)6.5927379 * l2 / (l2 - (GpuReal)(20.072248 * 20.072248));
        GpuReal n = g_sqrt((GpuReal)1.0 + nterm1 + nterm2 + nterm3);
        GpuReal epsilon = (eCombined.R + eCombined.I) * (GpuReal)0.5;
        GpuReal alpha = (GpuReal)2.302585092994046 * epsilon * tex.concentration * (GpuReal)1e-4;
        GpuReal k = alpha * l / ((GpuReal)4.0 * GPU_PI);
        return GpuComplex{n, k};
    }
    case PT_REFR_SILVER:
        return evalTableRefr(lambda, scene.agEta, (GpuReal)1.0, scene.agCount);
    case PT_REFR_GOLD:
        return evalTableRefr(lambda, scene.auEta, (GpuReal)10.0, scene.auCount);
    case PT_REFR_COPPER:
        return evalTableRefr(lambda, scene.cuEta, (GpuReal)10.0, scene.cuCount);
    case PT_REFR_IRON:
        return evalTableRefr(lambda, scene.feEta, (GpuReal)10.0, scene.feCount);
    case PT_REFR_GLASS:
        return evalTableRefr(lambda, scene.glassEta, (GpuReal)10.0, scene.glassCount);
    default:
        return evalCustomComplexLut(scene.customLuts, tex.refrLutOffset, lambda);
    }
}

__device__ __forceinline__ GpuReal evalBaseColor(const GpuSceneView &scene, const GpuTexture &tex,
                                                 GpuReal lambda) {
    switch (tex.baseKind) {
    case PT_BASE_WHITE:
        return (GpuReal)0.8;
    case PT_BASE_BLACK:
        return (GpuReal)0.0;
    case PT_BASE_RED:
        return (GpuReal)0.05 +
               (GpuReal)0.75 / ((GpuReal)1.0 + g_exp((GpuReal)(-0.06) * (lambda - (GpuReal)650.0)));
    default:
        return evalCustomRealLut(scene.customLuts, tex.baseLutOffset, lambda);
    }
}

__device__ __forceinline__ GpuReal evalSigmaS(const GpuSceneView &scene, const GpuTexture &tex,
                                              GpuReal lambda) {
    switch (tex.sigmaKind) {
    case PT_SIGMA_MARBLE:
        return (GpuReal)0.2;
    case PT_SIGMA_PINK_MARBLE:
        if (lambda < (GpuReal)470.0) return (GpuReal)0.21;
        if (lambda < (GpuReal)530.0) {
            return g_lerp((GpuReal)0.21, (GpuReal)0.22, (lambda - (GpuReal)470.0) / (GpuReal)60.0);
        }
        if (lambda < (GpuReal)650.0) {
            return g_lerp((GpuReal)0.22, (GpuReal)0.20, (lambda - (GpuReal)530.0) / (GpuReal)120.0);
        }
        return (GpuReal)0.20;
    case PT_SIGMA_AEROGEL: {
        GpuReal r = (GpuReal)550.0 / lambda;
        GpuReal r2 = r * r;
        return (GpuReal)4e-3 * r2 * r2;
    }
    default:
        return evalCustomRealLut(scene.customLuts, tex.sigmaLutOffset, lambda);
    }
}

__device__ __forceinline__ double devBlackbody(double wavelength, double T) {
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
}

__device__ __forceinline__ GpuReal evalLightIntensity(const GpuSceneView &scene, int lightIdx,
                                                      int nLights, GpuReal wavelength) {
    if (lightIdx < 0 || lightIdx >= nLights || scene.lights == nullptr) {
        return (GpuReal)0.0;
    }
    const GpuLightSource ls = scene.lights[lightIdx];
    switch (ls.lightKind) {
    case PT_LIGHT_TUNGSTEN:
        return (GpuReal)(devBlackbody((double)wavelength, 2800.0) / 215561768139.854309);
    case PT_LIGHT_SUNLIGHT:
        return (GpuReal)(devBlackbody((double)wavelength, 5500.0) / 20481294390815.578125);
    case PT_LIGHT_WHITE:
        return (GpuReal)(devBlackbody((double)wavelength, 6500.0) / devBlackbody(555.0, 6500.0));
    default:
        return evalCustomRealLut(scene.customLuts, ls.lutOffset, wavelength);
    }
}

#else

__device__ __forceinline__ GpuReal evalRealLut(const GpuReal *__restrict__ luts, int offset,
                                               GpuReal lambda) {
    if (luts == nullptr || offset < 0) return (GpuReal)0.0;
    GpuReal t = (lambda - GPU_LUT_MIN_LAMBDA) * ((GpuReal)1.0 / GPU_LUT_STEP);
    if (t <= (GpuReal)0.0) return luts[offset];
    if (t >= (GpuReal)(GPU_LUT_SAMPLES - 1)) return luts[offset + GPU_LUT_SAMPLES - 1];
    int idx = (int)t;
    GpuReal frac = t - (GpuReal)idx;
    GpuReal a = luts[offset + idx];
    GpuReal b = luts[offset + idx + 1];
    return a + frac * (b - a);
}

__device__ __forceinline__ GpuComplex evalRefractiveIndex(const GpuSceneView &scene,
                                                          const GpuTexture &tex, GpuReal lambda) {
    if (tex.refrLutOffset < 0) return tex.constRefr;
    const GpuComplex *__restrict__ luts = scene.complexLuts;
    GpuReal t = (lambda - GPU_LUT_MIN_LAMBDA) * ((GpuReal)1.0 / GPU_LUT_STEP);
    if (t <= (GpuReal)0.0) return luts[tex.refrLutOffset];
    if (t >= (GpuReal)(GPU_LUT_SAMPLES - 1)) {
        return luts[tex.refrLutOffset + GPU_LUT_SAMPLES - 1];
    }
    int idx = (int)t;
    GpuReal frac = t - (GpuReal)idx;
    GpuComplex a = luts[tex.refrLutOffset + idx];
    GpuComplex b = luts[tex.refrLutOffset + idx + 1];
    return GpuComplex{a.R + frac * (b.R - a.R), a.I + frac * (b.I - a.I)};
}

__device__ __forceinline__ GpuReal evalBaseColor(const GpuSceneView &scene, const GpuTexture &tex,
                                                 GpuReal lambda) {
    if (tex.baseLutOffset < 0) return tex.constBase;
    return evalRealLut(scene.realLuts, tex.baseLutOffset, lambda);
}

__device__ __forceinline__ GpuReal evalSigmaS(const GpuSceneView &scene, const GpuTexture &tex,
                                              GpuReal lambda) {
    if (tex.sigmaLutOffset < 0) return tex.constSigma;
    return evalRealLut(scene.realLuts, tex.sigmaLutOffset, lambda);
}

__device__ __forceinline__ GpuReal evalLightIntensity(const GpuSceneView &scene, int lightIdx,
                                                      int nLights, GpuReal wavelength) {
    if (lightIdx < 0 || lightIdx >= nLights || scene.lights == nullptr) {
        return (GpuReal)0.0;
    }
    return evalRealLut(scene.realLuts, scene.lights[lightIdx].lutOffset, wavelength);
}

#endif

__device__ __forceinline__ GpuColorXYZ devWavelengthToXYZ(const GpuSceneView &scene,
                                                          GpuReal wavelength) {
    if (scene.xyzTable == nullptr || scene.xyzCount <= 0) return GpuColorXYZ{0, 0, 0};
    if (wavelength < (GpuReal)390.0 || wavelength > (GpuReal)(390.0 + 5.0 * 89.0)) {
        return GpuColorXYZ{0, 0, 0};
    }
    int slot = (int)((wavelength - (GpuReal)390.0) * (GpuReal)0.2);
    int lastIdx = scene.xyzCount - 1;
    if (slot < 0) return GpuColorXYZ{0, 0, 0};
    if (slot >= lastIdx) return scene.xyzTable[lastIdx];
    GpuReal frac = (wavelength - ((GpuReal)390.0 + (GpuReal)5.0 * (GpuReal)slot)) * (GpuReal)0.2;
    const GpuColorXYZ c1 = scene.xyzTable[slot];
    const GpuColorXYZ c2 = scene.xyzTable[slot + 1];
    return GpuColorXYZ{c1.X + frac * (c2.X - c1.X), c1.Y + frac * (c2.Y - c1.Y),
                       c1.Z + frac * (c2.Z - c1.Z)};
}

__device__ __forceinline__ void flushSampleToPixel(const GpuSceneView &scene, uint32_t pixelIdx,
                                                   GpuReal wavelength, GpuReal intensityResult,
                                                   double *accumX, double *accumY, double *accumZ,
                                                   unsigned long long *counts) {
    if (!isfinite(intensityResult)) return;
    if (intensityResult > (GpuReal)0.0) {
        GpuReal clamped = g_min(intensityResult, (GpuReal)1e7);
        GpuColorXYZ xyz = devWavelengthToXYZ(scene, wavelength);
        GpuReal scale = clamped * (GpuReal)400.0;
        atomicAdd(&accumX[pixelIdx], (double)(scale * xyz.X));
        atomicAdd(&accumY[pixelIdx], (double)(scale * xyz.Y));
        atomicAdd(&accumZ[pixelIdx], (double)(scale * xyz.Z));
    }
    atomicAdd(&counts[pixelIdx], 1ULL);
}

__device__ __forceinline__ uint8_t devAdj(double C) {
    if (C < 0.0) C = 0.0;
    double sRGB = (fabs(C) < 0.0031308) ? (12.92 * C) : (1.055 * pow(C, 0.41666) - 0.055);
    double v = sRGB / (1.0 + sRGB) * 255.0;
    if (v < 0.0) v = 0.0;
    if (v > 255.0) v = 255.0;
    return (uint8_t)v;
}

__device__ __forceinline__ uint32_t devXYZtoRGB(double X, double Y, double Z) {
    ScreenColor sc;
    sc.color.R = devAdj(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
    sc.color.G = devAdj(-0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z);
    sc.color.B = devAdj(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
    sc.color.A = 0;
    return sc.pixel;
}

/* ==================== Geometry & Child-In-Parent BVH Intersection ==================== */

__device__ __forceinline__ GpuReal safeInv1(GpuReal v) {
    if (g_abs(v) > (GpuReal)1e-20) return (GpuReal)1.0 / v;
    return v >= (GpuReal)0.0 ? (GpuReal)1e20 : (GpuReal)-1e20;
}

__device__ __forceinline__ GpuVec3 safeInvDir(GpuVec3 d) {
    return GpuVec3{safeInv1(d.x), safeInv1(d.y), safeInv1(d.z)};
}

__device__ __forceinline__ bool intersectAABB6(GpuReal bminX, GpuReal bminY, GpuReal bminZ,
                                               GpuReal bmaxX, GpuReal bmaxY, GpuReal bmaxZ,
                                               GpuVec3 orig, GpuVec3 invDir, GpuReal maxT,
                                               GpuReal &tminOut) {
    GpuReal t0x = (bminX - orig.x) * invDir.x;
    GpuReal t1x = (bmaxX - orig.x) * invDir.x;
    GpuReal tmin = g_min(t0x, t1x);
    GpuReal tmax = g_max(t0x, t1x);

    GpuReal t0y = (bminY - orig.y) * invDir.y;
    GpuReal t1y = (bmaxY - orig.y) * invDir.y;
    tmin = g_max(tmin, g_min(t0y, t1y));
    tmax = g_min(tmax, g_max(t0y, t1y));

    GpuReal t0z = (bminZ - orig.z) * invDir.z;
    GpuReal t1z = (bmaxZ - orig.z) * invDir.z;
    tmin = g_max(tmin, g_min(t0z, t1z));
    tmax = g_min(tmax, g_max(t0z, t1z));

    tminOut = tmin;
    return tmax >= g_max((GpuReal)0.0, tmin) && tmin < maxT;
}

__device__ __forceinline__ bool intersectSphereDistanceR2(GpuVec3 center, GpuReal radius2,
                                                          GpuVec3 rayStart, GpuVec3 rayDir,
                                                          GpuReal maxT, GpuReal &tOut) {
    GpuVec3 W = v3Sub(rayStart, center);
    GpuReal a = v3Dot(rayDir, rayDir);
    if (a <= GPU_EPS) return false;
    GpuReal h = v3Dot(rayDir, W);
    GpuReal c = v3Dot(W, W) - radius2;
    GpuReal disc = h * h - a * c;
    if (disc < (GpuReal)0.0) return false;
    GpuReal sqrtDisc = g_sqrt(disc);
    if (h == (GpuReal)0.0 && c == (GpuReal)0.0) return false;
    GpuReal q = (h >= (GpuReal)0.0) ? (-h - sqrtDisc) : (-h + sqrtDisc);
    GpuReal r1 = q / a;
    GpuReal r2 = (q != (GpuReal)0.0) ? (c / q) : GPU_INF;
    GpuReal t1 = g_min(r1, r2);
    GpuReal t2 = g_max(r1, r2);
    GpuReal t = (t1 > GPU_T_EPS) ? t1 : t2;
    if (t <= GPU_T_EPS || t > maxT) return false;
    tOut = t;
    return true;
}

__device__ __forceinline__ bool intersectPolygonPrim(const GpuVec2 *__restrict__ polyVerts2D,
                                                     const GpuPrim &prim, GpuVec3 rayStart,
                                                     GpuVec3 rayDir, GpuReal maxT, GpuReal &tOut) {
    if (prim.vertCount < 3 || polyVerts2D == nullptr) return false;
    GpuVec3 N = prim.normal;
    GpuReal NdotD = v3Dot(N, rayDir);
    if (g_abs(NdotD) < GPU_EPS) return false;
    GpuReal t = (v3Dot(N, prim.a) - v3Dot(N, rayStart)) / NdotD;
    if (t <= GPU_T_EPS || t > maxT) return false;
    GpuVec3 collidePoint = v3Add(rayStart, v3Mul(t, rayDir));
    GpuVec3 disp = v3Sub(collidePoint, prim.a);
    GpuVec2 P{v3Dot(disp, prim.b), v3Dot(disp, prim.c)};
    int hits = 0;
    const int vCount = prim.vertCount;
    for (int i = 0; i < vCount; i++) {
        GpuVec2 A = polyVerts2D[prim.vertOffset + i];
        GpuVec2 B = polyVerts2D[prim.vertOffset + ((i + 1 == vCount) ? 0 : i + 1)];
        if ((P.y < A.y) != (P.y < B.y)) {
            GpuReal xplust = g_lerpInterval(A.y, B.y, P.y, A.x, B.x);
            if ((xplust - P.x) >= (GpuReal)0.0) hits++;
        }
    }
    if ((hits & 1) == 0) return false;
    tOut = t;
    return true;
}

#ifdef ABLATION_OLD_BVH

__device__ __forceinline__ bool intersectPrimOld(const GpuSceneView &scene, const GpuPrim &prim,
                                                 GpuVec3 rayStart, GpuVec3 rayDir, GpuReal maxT,
                                                 GpuReal &tOut) {
    if (prim.type == GPU_PRIM_TRIANGLE) {
        GpuVec3 A = v3Sub(prim.b, prim.a);
        GpuVec3 B = v3Sub(prim.c, prim.a);
        GpuVec3 pvec = v3Cross(rayDir, B);
        GpuReal det = v3Dot(A, pvec);
        if (g_abs(det) < GPU_EPS) return false;
        GpuReal invDet = (GpuReal)1.0 / det;
        GpuVec3 W = v3Sub(rayStart, prim.a);
        GpuReal u = v3Dot(W, pvec) * invDet;
        if (u < (GpuReal)0.0 || u > (GpuReal)1.0) return false;
        GpuVec3 qvec = v3Cross(W, A);
        GpuReal v = v3Dot(rayDir, qvec) * invDet;
        if (v < (GpuReal)0.0 || u + v > (GpuReal)1.0) return false;
        GpuReal t = v3Dot(B, qvec) * invDet;
        if (t <= GPU_T_EPS || t > maxT) return false;
        tOut = t;
        return true;
    } else if (prim.type == GPU_PRIM_SPHERE) {
        return intersectSphereDistanceR2(prim.a, prim.b.x * prim.b.x, rayStart, rayDir, maxT, tOut);
    } else if (prim.type == GPU_PRIM_CONVEX_POLYGON) {
        if (prim.vertCount < 3 || scene.polyVerts3D == nullptr) return false;
        GpuVec3 N = prim.normal;
        GpuReal NdotD = v3Dot(N, rayDir);
        if (g_abs(NdotD) < GPU_EPS) return false;
        GpuVec3 v0 = scene.polyVerts3D[prim.vertOffset];
        GpuReal t = (v3Dot(N, v0) - v3Dot(N, rayStart)) / NdotD;
        if (t <= GPU_T_EPS || t > maxT) return false;
        GpuVec3 P = v3Add(rayStart, v3Mul(t, rayDir));
        const int vCount = prim.vertCount;
#pragma unroll 1
        for (int i = 0; i < vCount; i++) {
            GpuVec3 p1 = scene.polyVerts3D[prim.vertOffset + i];
            GpuVec3 p2 = scene.polyVerts3D[prim.vertOffset + ((i + 1 == vCount) ? 0 : i + 1)];
            GpuVec3 E = v3Sub(P, p1);
            GpuVec3 E1 = v3Sub(p2, p1);
            if (v3Dot(v3Cross(E1, E), N) < (GpuReal)0.0) return false;
        }
        tOut = t;
        return true;
    } else {
        return intersectPolygonPrim(scene.polyVerts2D, prim, rayStart, rayDir, maxT, tOut);
    }
}

__device__ __forceinline__ void intersectObjectBlasOld(const GpuSceneView &scene, int objIdx,
                                                       GpuVec3 rayStart, GpuVec3 rayDir,
                                                       GpuVec3 invDir, GpuReal &bestT,
                                                       int &bestPrimIdx) {
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return;

    int stack[32];
    int sp = 0;
    stack[sp++] = root;

    while (sp > 0) {
        const GpuBvhNode node = scene.blasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB6(node.bmin.x, node.bmin.y, node.bmin.z, node.bmax.x, node.bmax.y,
                            node.bmax.z, rayStart, invDir, bestT, nodeTmin)) {
            continue;
        }

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                int pid = node.primOffset + i;
                GpuReal t;
                if (intersectPrimOld(scene, scene.prims[pid], rayStart, rayDir, bestT, t)) {
                    if (t <= bestT) {
                        bestT = t;
                        bestPrimIdx = pid;
                    }
                }
            }
        } else {
            GpuReal tL, tR;
            const GpuBvhNode nL = scene.blasNodes[node.left];
            const GpuBvhNode nR = scene.blasNodes[node.right];
            bool hitL = intersectAABB6(nL.bmin.x, nL.bmin.y, nL.bmin.z, nL.bmax.x, nL.bmax.y,
                                       nL.bmax.z, rayStart, invDir, bestT, tL);
            bool hitR = intersectAABB6(nR.bmin.x, nR.bmin.y, nR.bmin.z, nR.bmax.x, nR.bmax.y,
                                       nR.bmax.z, rayStart, invDir, bestT, tR);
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
}

__device__ __forceinline__ int traverseSceneOld(const GpuSceneView &scene, GpuVec3 rayStart,
                                                GpuVec3 rayDir, GpuVec3 invDir, GpuReal &bestT) {
    int bestPrimIdx = -1;
    if (scene.tlasRoot < 0) return -1;

    int stack[32];
    int sp = 0;
    stack[sp++] = scene.tlasRoot;

    while (sp > 0) {
        const GpuBvhNode node = scene.tlasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB6(node.bmin.x, node.bmin.y, node.bmin.z, node.bmax.x, node.bmax.y,
                            node.bmax.z, rayStart, invDir, bestT, nodeTmin)) {
            continue;
        }

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                int objIdx = scene.tlasObjIndices[node.primOffset + i];
                intersectObjectBlasOld(scene, objIdx, rayStart, rayDir, invDir, bestT, bestPrimIdx);
            }
        } else {
            GpuReal tL, tR;
            const GpuBvhNode nL = scene.tlasNodes[node.left];
            const GpuBvhNode nR = scene.tlasNodes[node.right];
            bool hitL = intersectAABB6(nL.bmin.x, nL.bmin.y, nL.bmin.z, nL.bmax.x, nL.bmax.y,
                                       nL.bmax.z, rayStart, invDir, bestT, tL);
            bool hitR = intersectAABB6(nR.bmin.x, nR.bmin.y, nR.bmin.z, nR.bmax.x, nR.bmax.y,
                                       nR.bmax.z, rayStart, invDir, bestT, tR);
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
    return bestPrimIdx;
}

__device__ __forceinline__ bool anyHitObjectBlasOld(const GpuSceneView &scene, int objIdx,
                                                    GpuVec3 rayStart, GpuVec3 rayDir,
                                                    GpuVec3 invDir, GpuReal maxT) {
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return false;

    int stack[32];
    int sp = 0;
    stack[sp++] = root;
    bool hit = false;

    while (sp > 0) {
        const GpuBvhNode node = scene.blasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB6(node.bmin.x, node.bmin.y, node.bmin.z, node.bmax.x, node.bmax.y,
                            node.bmax.z, rayStart, invDir, maxT, nodeTmin)) {
            continue;
        }

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                GpuReal t;
                if (intersectPrimOld(scene, scene.prims[node.primOffset + i], rayStart, rayDir,
                                     maxT, t)) {
                    hit = true;
                    break;
                }
            }
            if (hit) break;
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return hit;
}

__device__ __forceinline__ bool anyHitSceneOld(const GpuSceneView &scene, GpuVec3 rayStart,
                                               GpuVec3 rayDir, GpuVec3 invDir, GpuReal maxT) {
    if (scene.tlasRoot < 0) return false;

    int stack[32];
    int sp = 0;
    stack[sp++] = scene.tlasRoot;
    bool occluded = false;

    while (sp > 0) {
        const GpuBvhNode node = scene.tlasNodes[stack[--sp]];
        GpuReal nodeTmin;
        if (!intersectAABB6(node.bmin.x, node.bmin.y, node.bmin.z, node.bmax.x, node.bmax.y,
                            node.bmax.z, rayStart, invDir, maxT, nodeTmin)) {
            continue;
        }

        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                int objIdx = scene.tlasObjIndices[node.primOffset + i];
                if (anyHitObjectBlasOld(scene, objIdx, rayStart, rayDir, invDir, maxT)) {
                    occluded = true;
                    break;
                }
            }
            if (occluded) break;
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return occluded;
}

#else

template <bool HasPolygons>
__device__ __forceinline__ bool intersectPrimDist(const GpuVec2 *__restrict__ polyVerts2D,
                                                  const GpuPrim &prim, GpuVec3 rayStart,
                                                  GpuVec3 rayDir, GpuReal maxT, GpuReal &tOut) {
    if (prim.type == GPU_PRIM_TRIANGLE) {
        // prim.a = v0, prim.b = e1, prim.c = e2 (precomputed on host)
        GpuVec3 pvec = v3Cross(rayDir, prim.c);
        GpuReal det = v3Dot(prim.b, pvec);
        if (g_abs(det) < GPU_EPS) return false;
        GpuReal invDet = (GpuReal)1.0 / det;
        GpuVec3 W = v3Sub(rayStart, prim.a);
        GpuReal u = v3Dot(W, pvec) * invDet;
        if (u < (GpuReal)0.0 || u > (GpuReal)1.0) return false;
        GpuVec3 qvec = v3Cross(W, prim.b);
        GpuReal v = v3Dot(rayDir, qvec) * invDet;
        if (v < (GpuReal)0.0 || u + v > (GpuReal)1.0) return false;
        GpuReal t = v3Dot(prim.c, qvec) * invDet;
        if (t <= GPU_T_EPS || t > maxT) return false;
        tOut = t;
        return true;
    } else if (!HasPolygons || prim.type == GPU_PRIM_SPHERE) {
        return intersectSphereDistanceR2(prim.a, prim.b.y, rayStart, rayDir, maxT, tOut);
    } else {
        return intersectPolygonPrim(polyVerts2D, prim, rayStart, rayDir, maxT, tOut);
    }
}

template <bool HasPolygons>
__device__ __forceinline__ void intersectLeafClosest(const GpuPrim *__restrict__ prims,
                                                     const GpuVec2 *__restrict__ polyVerts2D,
                                                     int primOffset, int primCount,
                                                     GpuVec3 rayStart, GpuVec3 rayDir,
                                                     GpuReal &bestT, int &bestPrimIdx) {
    for (int i = 0; i < primCount; i++) {
        int pid = primOffset + i;
        GpuReal t;
        if (intersectPrimDist<HasPolygons>(polyVerts2D, prims[pid], rayStart, rayDir, bestT, t)) {
            if (t <= bestT) {
                bestT = t;
                bestPrimIdx = pid;
            }
        }
    }
}

template <bool HasPolygons>
__device__ __forceinline__ bool anyHitLeaf(const GpuPrim *__restrict__ prims,
                                           const GpuVec2 *__restrict__ polyVerts2D, int primOffset,
                                           int primCount, GpuVec3 rayStart, GpuVec3 rayDir,
                                           GpuReal maxT) {
    for (int i = 0; i < primCount; i++) {
        GpuReal t;
        if (intersectPrimDist<HasPolygons>(polyVerts2D, prims[primOffset + i], rayStart, rayDir,
                                           maxT, t)) {
            return true;
        }
    }
    return false;
}

template <bool HasPolygons>
__device__ __forceinline__ int traverseBvhClosest(const GpuBvhNode *__restrict__ nodes,
                                                  const GpuPrim *__restrict__ prims,
                                                  const GpuVec2 *__restrict__ polyVerts2D, int root,
                                                  GpuVec3 rayStart, GpuVec3 rayDir, GpuVec3 invDir,
                                                  GpuReal &bestT) {
    int bestPrimIdx = -1;
    if (root < 0) return -1;

    int stack[28];
    int sp = 0;
    int nodeIdx = root;

    while (true) {
        const GpuBvhNode node = nodes[nodeIdx];
        GpuReal tL = GPU_INF, tR = GPU_INF;
        bool hitL = (node.left >= 0) &&
                    intersectAABB6(node.lMinX, node.lMinY, node.lMinZ, node.lMaxX, node.lMaxY,
                                   node.lMaxZ, rayStart, invDir, bestT, tL);
        bool hitR = (node.right >= 0) &&
                    intersectAABB6(node.rMinX, node.rMinY, node.rMinZ, node.rMaxX, node.rMaxY,
                                   node.rMaxZ, rayStart, invDir, bestT, tR);

        if (hitL && node.leftCount > 0) {
            intersectLeafClosest<HasPolygons>(prims, polyVerts2D, node.left, node.leftCount,
                                              rayStart, rayDir, bestT, bestPrimIdx);
            hitL = false;
            if (hitR && tR >= bestT) hitR = false;
        }
        if (hitR && node.rightCount > 0) {
            intersectLeafClosest<HasPolygons>(prims, polyVerts2D, node.right, node.rightCount,
                                              rayStart, rayDir, bestT, bestPrimIdx);
            hitR = false;
        }

        if (hitL && hitR) {
            if (tL <= tR) {
                if (sp < 28) stack[sp++] = node.right;
                nodeIdx = node.left;
            } else {
                if (sp < 28) stack[sp++] = node.left;
                nodeIdx = node.right;
            }
        } else if (hitL) {
            nodeIdx = node.left;
        } else if (hitR) {
            nodeIdx = node.right;
        } else {
            if (sp == 0) break;
            nodeIdx = stack[--sp];
        }
    }
    return bestPrimIdx;
}

template <bool HasPolygons>
__device__ __forceinline__ bool traverseBvhAnyHit(const GpuBvhNode *__restrict__ nodes,
                                                  const GpuPrim *__restrict__ prims,
                                                  const GpuVec2 *__restrict__ polyVerts2D, int root,
                                                  GpuVec3 rayStart, GpuVec3 rayDir, GpuVec3 invDir,
                                                  GpuReal maxT) {
    if (root < 0) return false;

    int stack[28];
    int sp = 0;
    int nodeIdx = root;

    while (true) {
        const GpuBvhNode node = nodes[nodeIdx];
        GpuReal tL = GPU_INF, tR = GPU_INF;
        bool hitL = (node.left >= 0) &&
                    intersectAABB6(node.lMinX, node.lMinY, node.lMinZ, node.lMaxX, node.lMaxY,
                                   node.lMaxZ, rayStart, invDir, maxT, tL);
        bool hitR = (node.right >= 0) &&
                    intersectAABB6(node.rMinX, node.rMinY, node.rMinZ, node.rMaxX, node.rMaxY,
                                   node.rMaxZ, rayStart, invDir, maxT, tR);

        if (hitL && node.leftCount > 0) {
            if (anyHitLeaf<HasPolygons>(prims, polyVerts2D, node.left, node.leftCount, rayStart,
                                        rayDir, maxT)) {
                return true;
            }
            hitL = false;
        }
        if (hitR && node.rightCount > 0) {
            if (anyHitLeaf<HasPolygons>(prims, polyVerts2D, node.right, node.rightCount, rayStart,
                                        rayDir, maxT)) {
                return true;
            }
            hitR = false;
        }

        if (hitL && hitR) {
            if (sp < 28) stack[sp++] = node.right;
            nodeIdx = node.left;
        } else if (hitL) {
            nodeIdx = node.left;
        } else if (hitR) {
            nodeIdx = node.right;
        } else {
            if (sp == 0) break;
            nodeIdx = stack[--sp];
        }
    }
    return false;
}

#endif

/* ==================== BSDF / NEE / Phase Math ==================== */

__device__ __forceinline__ GpuVec3 fixedNextStart(GpuVec3 curPoint, GpuVec3 N, bool transmission) {
    return v3Add(curPoint, v3Mul(transmission ? -GPU_MOVE_EPS : GPU_MOVE_EPS, N));
}

__device__ __forceinline__ GpuVec3 sampleGGX(Pcg32 &rng, GpuReal alpha) {
    GpuReal u1 = rng.nextReal();
    GpuReal u2 = rng.nextReal();
    GpuReal theta = (GpuReal)2.0 * GPU_PI * u1;
    GpuReal cosPhi =
        g_sqrt(((GpuReal)1.0 - u2) / ((GpuReal)1.0 + (alpha * alpha - (GpuReal)1.0) * u2));
    GpuReal sinPhi = g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - cosPhi * cosPhi));
    return GpuVec3{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, cosPhi};
}

__device__ __forceinline__ GpuVec3 sampleCosine(Pcg32 &rng) {
    GpuReal u1 = rng.nextReal();
    GpuReal u2 = rng.nextReal();
    GpuReal sinPhi = g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - u1));
    GpuReal theta = (GpuReal)2.0 * GPU_PI * u2;
    return GpuVec3{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, g_sqrt(u1)};
}

__device__ __forceinline__ GpuVec3 samplePhaseDirection(int phaseKind, GpuVec3 input, Pcg32 &rng) {
    if (phaseKind == PT_PHASE_HG_MARBLE) {
        constexpr GpuReal g = (GpuReal)0.9;
        constexpr GpuReal g2 = (GpuReal)0.81;
        GpuReal u = rng.nextReal();
        GpuReal v = rng.nextReal();
        GpuReal theta = (GpuReal)2.0 * GPU_PI * u;
        GpuReal temp = ((GpuReal)1.0 - g2) / ((GpuReal)1.0 + g - (GpuReal)2.0 * g * v);
        GpuReal cosPhi = ((GpuReal)1.0 + g2 - temp * temp) / ((GpuReal)2.0 * g);
        GpuReal sinPhi = g_sqrt(g_max((GpuReal)1.0 - cosPhi * cosPhi, (GpuReal)0.0));
        GpuVec3 local{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, cosPhi};
        return g_toWorld(local, input);
    }
    // PT_PHASE_RAYLEIGH
    GpuReal v = (GpuReal)2.0 - (GpuReal)4.0 * rng.nextReal();
    GpuReal t = g_cbrt(v + g_sqrt(v * v + (GpuReal)1.0));
    GpuReal cosPhi = t - ((GpuReal)1.0 / t);
    GpuReal sinPhi = g_sqrt(g_max((GpuReal)1.0 - cosPhi * cosPhi, (GpuReal)0.0));
    GpuReal theta = (GpuReal)2.0 * GPU_PI * rng.nextReal();
    GpuVec3 local{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, cosPhi};
    return g_toWorld(local, input);
}

__device__ __forceinline__ GpuVec3 getRefractionDirection(GpuReal n1R, GpuReal n2R,
                                                          GpuReal cosTheta1, GpuVec3 I, GpuVec3 N) {
    GpuReal eta = n1R / n2R;
    GpuReal eta2 = eta * eta;
    GpuReal sin2Theta1 = g_max((GpuReal)1.0 - cosTheta1 * cosTheta1, (GpuReal)0.0);
    GpuReal coeff = eta * cosTheta1 - g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - eta2 * sin2Theta1));
    return v3Add(v3Mul(eta, I), v3Mul(coeff, N));
}

__device__ __forceinline__ GpuReal getGeometryTermDenom(GpuReal NdotL, GpuReal NdotV,
                                                        GpuReal alpha) {
    GpuReal alpha2 = alpha * alpha;
    GpuReal NdotV2 = NdotV * NdotV;
    GpuReal NdotL2 = NdotL * NdotL;
    return NdotL * g_sqrt(alpha2 + ((GpuReal)1.0 - alpha2) * NdotV2) +
           NdotV * g_sqrt(alpha2 + ((GpuReal)1.0 - alpha2) * NdotL2);
}

__device__ __forceinline__ GpuReal getGeometryTerm(GpuReal NdotV, GpuReal NdotL, GpuReal alpha) {
    GpuReal absNdotV = g_abs(NdotV);
    GpuReal absNdotL = g_abs(NdotL);
    return (GpuReal)2.0 * absNdotV * absNdotL / getGeometryTermDenom(absNdotL, absNdotV, alpha);
}

__device__ __forceinline__ GpuReal getNormalDistributionTerm(GpuReal NdotM, GpuReal alpha) {
    alpha = g_max(alpha, GPU_EPS);
    GpuReal alpha2 = alpha * alpha;
    GpuReal NdotM2 = NdotM * NdotM;
    GpuReal denomPart = NdotM2 * (alpha2 - (GpuReal)1.0) + (GpuReal)1.0;
    return alpha2 / (GPU_PI * denomPart * denomPart);
}

__device__ __forceinline__ GpuReal getFresnelTerm(GpuComplex n1, GpuComplex n2, GpuReal cosTheta) {
    GpuReal cosThetaForF;
    if (n1.R > n2.R) {
        GpuReal n1R2 = n1.R * n1.R;
        GpuReal n2R2 = n2.R * n2.R;
        GpuReal sin2Theta = g_max((GpuReal)0.0, (GpuReal)1.0 - cosTheta * cosTheta);
        if (n1R2 * sin2Theta >= n2R2) return (GpuReal)1.0;
        GpuReal sin2Theta2 = (n1R2 / n2R2) * sin2Theta;
        cosThetaForF = g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - sin2Theta2));
    } else {
        cosThetaForF = cosTheta;
    }

    GpuComplex num = gcSub(n1, n2);
    GpuComplex den = gcAdd(n1, n2);
    GpuReal F0 = gcMod2(gcDiv(num, den));
    GpuReal y = (GpuReal)1.0 - cosThetaForF;
    GpuReal y2 = y * y;
    GpuReal y5 = y2 * y2 * y;
    return F0 + ((GpuReal)1.0 - F0) * y5;
}

__device__ __forceinline__ int distinguishReflectionOrRefraction(GpuVec3 l, GpuVec3 v, GpuVec3 N) {
    GpuReal prod = v3Dot(N, l) * v3Dot(N, v);
    if (prod > GPU_EPS) return 1;
    if (prod < -GPU_EPS) return 2;
    return 0;
}

// Fused BSDF + PDF evaluation for NEE (computes m, F, D, G once instead of twice)
__device__ __forceinline__ bool evalBSDFAndPDF(const GpuSceneView &scene, GpuComplex n1,
                                               GpuComplex n2, GpuVec3 l, GpuVec3 v, GpuVec3 N,
                                               GpuReal alpha, const GpuTexture &inTex,
                                               GpuReal lambda, bool transmission, GpuReal &bsdfOut,
                                               GpuReal &pdfOut) {
    if (g_abs(n1.R - n2.R) < GPU_EPS) return false;

    bool metallic = texIsMetallic(inTex.tags);
    bool transparent = texIsTransparent(inTex.tags);

    GpuVec3 Nf = (v3Dot(N, l) < (GpuReal)0.0) ? v3Neg(N) : N;
    GpuReal NdotL = v3Dot(Nf, l);
    GpuReal NdotV = v3Dot(Nf, v);
    GpuVec3 m;
    GpuReal NdotM, MdotL, MdotV;

    if (!transmission) {
        if (NdotL * NdotV <= GPU_EPS) return false;
        m = v3Unit(v3Add(l, v));
        NdotM = v3Dot(Nf, m);
        MdotL = v3Dot(m, l);
        MdotV = v3Dot(m, v);
        if (MdotL * MdotV <= GPU_EPS || NdotM <= GPU_EPS) return false;
    } else {
        if (NdotL * NdotV >= -GPU_EPS) return false;
        m = v3Unit(v3Add(v3Mul(n1.R, v), v3Mul(n2.R, l)));
        if (v3Dot(Nf, m) < (GpuReal)0.0) m = v3Neg(m);
        NdotM = v3Dot(Nf, m);
        MdotL = v3Dot(m, l);
        MdotV = v3Dot(m, v);
        if (MdotL * MdotV >= -GPU_EPS || NdotM <= GPU_EPS) return false;
    }

    GpuReal F = getFresnelTerm(n1, n2, g_abs(MdotV));
    GpuReal G = getGeometryTerm(NdotV, NdotL, alpha);
    GpuReal D = getNormalDistributionTerm(NdotM, alpha);

    if (transmission) {
        GpuReal firstTerm = g_abs(MdotL * MdotV / (NdotL * NdotV));
        GpuReal denom = n2.R * MdotL + n1.R * MdotV;
        GpuReal denom2 = denom * denom;
        bsdfOut = firstTerm * (n1.R * n1.R * D * ((GpuReal)1.0 - F) * G) / denom2;
        if (bsdfOut <= (GpuReal)0.0) return false;
        if (!transparent) {
            pdfOut = (GpuReal)0.0;
        } else {
            pdfOut = (((GpuReal)1.0 - F) * D * g_abs(NdotM) * n2.R * n2.R * g_abs(MdotL)) / denom2;
        }
        return true;
    }

    GpuReal brdf = D * F * G / g_abs((GpuReal)4.0 * NdotL * NdotV);
    GpuReal pdfBranch = metallic ? (GpuReal)1.0 : F;
    GpuReal pdfSpec = (D * g_abs(NdotM)) / ((GpuReal)4.0 * g_abs(MdotL));
    if (!metallic && !transparent) {
        GpuReal diffusion = evalBaseColor(scene, inTex, lambda) / GPU_PI;
        bsdfOut = brdf + diffusion * ((GpuReal)1.0 - F);
        GpuReal pdfDiff = g_abs(NdotL) / GPU_PI;
        pdfOut = pdfBranch * pdfSpec + ((GpuReal)1.0 - F) * pdfDiff;
    } else {
        bsdfOut = brdf;
        pdfOut = pdfBranch * pdfSpec;
    }
    return bsdfOut > (GpuReal)0.0;
}

__device__ __forceinline__ GpuReal evalPBSDF(const GpuInterface &iface, const GpuTexture &inTex,
                                             GpuComplex n1, GpuComplex n2, GpuVec3 l, GpuVec3 v,
                                             GpuVec3 N) {
    if (g_abs(n1.R - n2.R) < GPU_EPS) return (GpuReal)0.0;

    int dist = distinguishReflectionOrRefraction(l, v, N);
    if (dist == 0) return (GpuReal)0.0;
    bool transmission = (dist - 1) != 0;

    bool transparent = texIsTransparent(inTex.tags);
    bool metallic = texIsMetallic(inTex.tags);

    GpuVec3 m;
    if (transmission) {
        if (!transparent) return (GpuReal)0.0;
        m = v3Unit(v3Add(v3Mul(n1.R, v), v3Mul(n2.R, l)));
    } else {
        m = v3Unit(v3Add(v, l));
    }
    if (v3Dot(N, m) < (GpuReal)0.0) m = v3Neg(m);

    GpuReal MdotL = v3Dot(m, l);
    GpuReal MdotV = v3Dot(m, v);
    GpuReal NdotM = v3Dot(m, N);
    GpuReal D = getNormalDistributionTerm(NdotM, iface.alpha);
    GpuReal F = getFresnelTerm(n1, n2, g_abs(MdotV));

    if (transmission) {
        if (MdotL * MdotV > -GPU_EPS || NdotM < GPU_EPS) return (GpuReal)0.0;
        GpuReal nom = ((GpuReal)1.0 - F) * D * g_abs(NdotM) * n2.R * n2.R * g_abs(MdotL);
        GpuReal denomPart = n1.R * MdotV + n2.R * MdotL;
        return nom / (denomPart * denomPart);
    } else {
        if (MdotL * MdotV < GPU_EPS || NdotM < GPU_EPS) return (GpuReal)0.0;
        GpuReal pdfBranch = metallic ? (GpuReal)1.0 : F;
        GpuReal pdfSpecular = (D * g_abs(NdotM)) / ((GpuReal)4.0 * g_abs(MdotL));
        if (!metallic && !transparent) {
            GpuReal pdfDiffuse = g_abs(v3Dot(N, l)) / GPU_PI;
            return pdfBranch * pdfSpecular + ((GpuReal)1.0 - F) * pdfDiffuse;
        }
        return pdfBranch * pdfSpecular;
    }
}

__device__ __forceinline__ GpuReal evalPNEE(const GpuSceneView &scene, GpuVec3 rayStart,
                                            GpuVec3 rayDir, GpuReal distance, int lightIdx,
                                            int nLights) {
    if (lightIdx < 0 || lightIdx >= nLights || nLights <= 0 || scene.lights == nullptr) {
        return (GpuReal)0.0;
    }
    const GpuLightSource src = scene.lights[lightIdx];
    GpuVec3 collidePoint = v3Add(rayStart, v3Mul(distance, rayDir));
    GpuVec3 lightN = v3Unit(v3Sub(collidePoint, src.center));
    GpuReal cosineTerm = g_abs(v3Dot(lightN, rayDir));
    if (cosineTerm < GPU_EPS) return (GpuReal)0.0;
    return ((GpuReal)1.0 / (GpuReal)nLights) * distance * distance * src.invArea / cosineTerm;
}

struct PreparedShadow {
    bool hasShadowRay;
    GpuVec3 orig;
    GpuVec3 dir;
    GpuReal maxT;
    int targetLightIdx;
    GpuReal neeContrib;
};

__device__ __forceinline__ PreparedShadow prepareNEE(const GpuSceneView &scene, GpuComplex n1,
                                                     GpuComplex n2, const GpuInterface &iface,
                                                     const GpuTexture &inTex, GpuVec3 collidePoint,
                                                     GpuVec3 N, GpuVec3 v, GpuReal wavelength,
                                                     GpuReal throughput, GpuReal extinctionFactor,
                                                     int nLights, Pcg32 &rng,
                                                     GpuReal &immediateIntensity) {
    PreparedShadow out{};
    if (nLights <= 0 || scene.lights == nullptr) return out;

    int lightIdx = (int)rng.nextInt((uint32_t)nLights);
    if (lightIdx < 0 || lightIdx >= nLights) return out;
    const GpuLightSource src = scene.lights[lightIdx];
    GpuReal lightIntensity = evalLightIntensity(scene, lightIdx, nLights, wavelength);

    GpuReal u = rng.nextReal();
    GpuReal rv = rng.nextReal();
    GpuReal theta = (GpuReal)2.0 * GPU_PI * u;
    GpuReal z = (GpuReal)1.0 - (GpuReal)2.0 * rv;
    GpuReal sinPhi = g_sqrt(g_max((GpuReal)0.0, (GpuReal)1.0 - z * z));
    GpuVec3 lightN{sinPhi * g_cos(theta), sinPhi * g_sin(theta), z};
    GpuVec3 point = v3Add(src.center, v3Mul(src.radius, lightN));

    // N already satisfies dot(N, v) >= 0 from sampleBSDF
    GpuVec3 l = v3Unit(v3Sub(point, collidePoint));
    int dist = distinguishReflectionOrRefraction(l, v, N);
    if (dist == 0) return out;
    bool transmission = (dist - 1) != 0;

    GpuVec3 nxtStart = fixedNextStart(collidePoint, N, transmission);
    GpuVec3 toLight = v3Sub(point, nxtStart);
    GpuReal distance = v3Len(toLight);
    if (distance < GPU_EPS) return out;
    l = v3Mul((GpuReal)1.0 / distance, toLight);

    GpuReal bsdfTerm = (GpuReal)0.0;
    GpuReal pLightBSDF = (GpuReal)0.0;
    if (!evalBSDFAndPDF(scene, n1, n2, l, v, N, iface.alpha, inTex, wavelength, transmission,
                        bsdfTerm, pLightBSDF)) {
        return out;
    }

    GpuReal lightCos = g_abs(v3Dot(lightN, l));
    if (lightCos < GPU_EPS) return out;

    GpuReal jacobian = (distance * distance) / lightCos;
    GpuReal pLightNEE = (src.invArea * jacobian) / (GpuReal)nLights;

    GpuReal M = g_max(pLightNEE, pLightBSDF);
    if (M <= (GpuReal)0.0) return out;
    GpuReal A = pLightNEE / M;
    GpuReal B = pLightBSDF / M;
    GpuReal weightNEE = (A * A) / (A * A + B * B);

    GpuReal NEEext =
        transmission ? ((GpuReal)4.0 * GPU_PI * n2.I / wavelength * (GpuReal)1e5) : extinctionFactor;
    GpuReal beers = g_exp(-NEEext * distance);
    GpuReal neeContrib =
        throughput * weightNEE * beers * lightIntensity * bsdfTerm / pLightNEE * g_abs(v3Dot(N, l));
    if (neeContrib <= (GpuReal)0.0) return out;

    GpuReal maxT = distance - GPU_T_EPS;
    if (maxT <= GPU_T_EPS) {
        immediateIntensity += neeContrib;
        return out;
    }

    out.hasShadowRay = true;
    out.orig = nxtStart;
    out.dir = l;
    out.maxT = maxT;
    out.targetLightIdx = lightIdx;
    out.neeContrib = neeContrib;
    return out;
}

__device__ __forceinline__ void emitSurvivingOrDyingBounce(
    const GpuSceneView &scene, int maxDepth, uint32_t pixelIdx, int depth, bool isSpecularBounce,
    bool isPureDelta, GpuReal wavelength, GpuReal intensity, GpuReal throughput,
    GpuReal scalingFactor, GpuReal extinctionFactor, GpuVec3 nxtStart, GpuVec3 nxtDir,
    const GpuInterface &iface, const GpuTexture &inTex, GpuComplex n1, GpuComplex n2,
    GpuVec3 collidePoint, GpuVec3 N, GpuVec3 v, int nLights, Pcg32 &rng, WavePathPool nxtPool,
    WaveShadowQueue shadowQueue, int *d_nextActiveCount, int *d_shadowCount, double *accumX,
    double *accumY, double *accumZ, unsigned long long *counts) {
    PreparedShadow sh{};
    if (!isPureDelta) {
        sh = prepareNEE(scene, n1, n2, iface, inTex, collidePoint, N, v, wavelength, throughput,
                        extinctionFactor, nLights, rng, intensity);
    }

    throughput *= scalingFactor;

    bool alive = (depth + 1 < maxDepth);
    if (alive && depth > 3 && !isSpecularBounce) {
        GpuReal chanceToLive = g_max((GpuReal)0.05, g_min((GpuReal)1.0, throughput));
        if (rng.nextReal() > chanceToLive) {
            alive = false;
        } else {
            throughput /= chanceToLive;
        }
    }

    if (alive) {
        GpuReal prevBsdfPdf =
            isSpecularBounce ? (GpuReal)0.0 : evalPBSDF(iface, inTex, n1, n2, nxtDir, v, N);
        int dst = warpAppend(d_nextActiveCount);
        nxtPool.origWvl[dst] = GpuReal4{nxtStart.x, nxtStart.y, nxtStart.z, wavelength};
        nxtPool.dirThru[dst] = GpuReal4{nxtDir.x, nxtDir.y, nxtDir.z, throughput};
        nxtPool.intensity[dst] = intensity;
        nxtPool.extPdf[dst] = GpuReal2{extinctionFactor, prevBsdfPdf};
        nxtPool.rng[dst] =
            make_ulonglong2((unsigned long long)rng.state, (unsigned long long)rng.inc);
        uint32_t nextDepthFlags = ((uint32_t)(depth + 1) << 1U) | (isSpecularBounce ? 1U : 0U);
        nxtPool.meta[dst] = make_uint2(pixelIdx, nextDepthFlags);

        if (sh.hasShadowRay) {
            int sdst = warpAppend(d_shadowCount);
            shadowQueue.origMaxT[sdst] = GpuReal4{sh.orig.x, sh.orig.y, sh.orig.z, sh.maxT};
            shadowQueue.dirWvl[sdst] = GpuReal4{sh.dir.x, sh.dir.y, sh.dir.z, wavelength};
            shadowQueue.radBase[sdst] = GpuReal2{sh.neeContrib, (GpuReal)0.0};
            shadowQueue.targetMeta[sdst] = make_int2(sh.targetLightIdx, dst);
        }
    } else {
        if (sh.hasShadowRay) {
            int sdst = warpAppend(d_shadowCount);
            shadowQueue.origMaxT[sdst] = GpuReal4{sh.orig.x, sh.orig.y, sh.orig.z, sh.maxT};
            shadowQueue.dirWvl[sdst] = GpuReal4{sh.dir.x, sh.dir.y, sh.dir.z, wavelength};
            shadowQueue.radBase[sdst] = GpuReal2{sh.neeContrib, intensity};
            shadowQueue.targetMeta[sdst] = make_int2(sh.targetLightIdx, ~(int)pixelIdx);
        } else {
            flushSampleToPixel(scene, pixelIdx, wavelength, intensity, accumX, accumY, accumZ,
                               counts);
        }
    }
}

/* ==================== Wavefront Kernels ==================== */

__global__ LB_GEN void generateRaysKernel(GpuSceneView scene, int imgW, int imgH, uint32_t tilesX,
                                          uint32_t tilesY, uint32_t seed, int sampleOffset,
                                          uint64_t startPaddedRay, int spawnCount, int baseOffset,
                                          bool directIndex, WavePathPool pool, int *d_activeCount) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= spawnCount) return;

    uint64_t rayIdx = startPaddedRay + (uint64_t)tid;
    uint64_t tileIdx = rayIdx >> 5;
    uint32_t localIdx = (uint32_t)(rayIdx & 31ULL);
    uint64_t tilesPerSample = (uint64_t)tilesX * (uint64_t)tilesY;
    uint64_t s = tileIdx / tilesPerSample;
    uint32_t rem = (uint32_t)(tileIdx - s * tilesPerSample);
    uint32_t ty = rem / tilesX;
    uint32_t tx = rem - ty * tilesX;

    int x = (int)(tx * 8U + (localIdx & 7U));
    int row = (int)(ty * 4U + (localIdx >> 3));
    if (x >= imgW || row >= imgH) return;

    int y = imgH - row - 1;
    uint32_t pixelIdx = (uint32_t)((uint64_t)row * (uint64_t)imgW + (uint64_t)x);
    uint64_t sampleIdx = (uint64_t)sampleOffset + s;

    Pcg32 rng;
    rng.seed(seed, (uint64_t)pixelIdx, sampleIdx);

    GpuReal fixedX = (GpuReal)x + rng.nextReal();
    GpuReal fixedY = (GpuReal)y + rng.nextReal();
    GpuReal lambda = rng.nextReal() * (GpuReal)400.0 + (GpuReal)390.0;

    GpuReal cx =
        g_lerpInterval((GpuReal)0.0, scene.cam.width, fixedX, scene.cam.startX, scene.cam.endX);
    GpuReal cy =
        g_lerpInterval((GpuReal)0.0, scene.cam.height, fixedY, scene.cam.startY, scene.cam.endY);
    GpuVec3 dir = v3Unit(v3Sub(GpuVec3{cx, cy, scene.cam.z}, scene.cam.start));

    int dst = directIndex ? (baseOffset + tid) : warpAppend(d_activeCount);
    pool.origWvl[dst] = GpuReal4{scene.cam.start.x, scene.cam.start.y, scene.cam.start.z, lambda};
    pool.dirThru[dst] = GpuReal4{dir.x, dir.y, dir.z, (GpuReal)1.0};
    pool.intensity[dst] = (GpuReal)0.0;
    pool.extPdf[dst] = GpuReal2{(GpuReal)0.0, (GpuReal)0.0};
    pool.rng[dst] = make_ulonglong2((unsigned long long)rng.state, (unsigned long long)rng.inc);
    pool.meta[dst] = make_uint2(pixelIdx, 1U); // depth = 0, isSpecularBounce = true
}

template <bool HasPolygons>
__global__ LB_ISCT void intersectClosestKernel(GpuSceneView scene, int activeCount,
                                               const GpuReal4 *__restrict__ origWvl,
                                               const GpuReal4 *__restrict__ dirThru,
                                               WaveHitBuf hits) {
    const int nLights = loadPinnedLightCount(scene);
#if defined(ABLATION_OLD_BVH) || defined(ABLATION_NO_LUT)
    pinAblationTraversalScene(scene, nLights);
#endif
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= activeCount) return;

    GpuReal4 ow = origWvl[idx];
    GpuReal4 dt = dirThru[idx];
    GpuVec3 rayStart{ow.x, ow.y, ow.z};
    GpuVec3 rayDir{dt.x, dt.y, dt.z};
    GpuVec3 invDir = safeInvDir(rayDir);

    GpuReal bestT = GPU_INF;
#ifdef ABLATION_OLD_BVH
    int bestPrimIdx = traverseSceneOld(scene, rayStart, rayDir, invDir, bestT);
#else
    int bestPrimIdx = traverseBvhClosest<HasPolygons>(
        scene.bvhNodes, scene.prims, scene.polyVerts2D, scene.bvhRoot, rayStart, rayDir, invDir,
        bestT);
#endif

    // Intersect light spheres; keep light hit if lightDist <= objDist
    int bestLightIdx = -1;
    if (nLights > 0 && scene.lights != nullptr) {
#pragma unroll 1
        for (int i = 0; i < nLights; i++) {
            const GpuLightSource ls = scene.lights[i];
            GpuReal t;
            if (intersectSphereDistanceR2(ls.center, ls.radius2, rayStart, rayDir, bestT, t)) {
                if (t <= bestT) {
                    bestT = t;
                    bestLightIdx = i;
                }
            }
        }
    }

    if (bestLightIdx >= 0) {
        hits.normDist[idx] = GpuReal4{(GpuReal)0.0, (GpuReal)0.0, (GpuReal)0.0, bestT};
        hits.hitId[idx] = -(bestLightIdx + 2);
    } else if (bestPrimIdx >= 0) {
        const GpuPrim prim = scene.prims[bestPrimIdx];
        GpuVec3 n;
        if (prim.type == GPU_PRIM_SPHERE) {
            GpuVec3 p = v3Add(rayStart, v3Mul(bestT, rayDir));
#ifdef ABLATION_OLD_BVH
            n = v3Unit(v3Sub(p, prim.a));
#else
            n = v3Mul(prim.b.z, v3Sub(p, prim.a)); // precomputed 1 / radius
#endif
        } else {
            n = prim.normal;
        }
        hits.normDist[idx] = GpuReal4{n.x, n.y, n.z, bestT};
        hits.hitId[idx] = prim.objIdx;
    } else {
        hits.normDist[idx] = GpuReal4{(GpuReal)0.0, (GpuReal)0.0, (GpuReal)0.0, GPU_INF};
        hits.hitId[idx] = -1;
    }
}

__global__ LB_SHADE void shadeKernel(GpuSceneView scene, int maxDepth, int activeCount,
                                     WavePathPool curPool, WaveHitBuf hits, WavePathPool nxtPool,
                                     WaveShadowQueue shadowQueue, WaveSssQueue sssQueue,
                                     int *d_nextActiveCount, int *d_shadowCount, int *d_sssCount,
                                     double *accumX, double *accumY, double *accumZ,
                                     unsigned long long *counts) {
    const int nLights = loadPinnedLightCount(scene);
#ifdef ABLATION_NO_LUT
    const int pinZero = nLights - scene.lightCount;
    scene.lights = pinPtr(scene.lights, pinZero);
    scene.customLuts = pinPtr(scene.customLuts, pinZero);
#endif
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= activeCount) return;

    int hitId = hits.hitId[idx];
    uint2 meta = curPool.meta[idx];
    uint32_t pixelIdx = meta.x;

    // Case 1: Miss everything -> tracePath returns 0.0 (discards prior intensity, counts += 1)
    if (hitId == -1) {
        atomicAdd(&counts[pixelIdx], 1ULL);
        return;
    }

    GpuReal4 ow = curPool.origWvl[idx];
    GpuReal4 dt = curPool.dirThru[idx];
    GpuReal4 nd = hits.normDist[idx];
    GpuReal intensity = curPool.intensity[idx];
    GpuReal2 ep = curPool.extPdf[idx];

    GpuVec3 rayStart{ow.x, ow.y, ow.z};
    GpuReal wavelength = ow.w;
    GpuVec3 rayDir{dt.x, dt.y, dt.z};
    GpuReal throughput = dt.w;
    GpuReal hitDist = nd.w;
    GpuReal extinctionFactor = ep.x;
    GpuReal prevBsdfPdf = ep.y;

    int depth = (int)(meta.y >> 1U);
    bool isSpecularBounce = (meta.y & 1U) != 0U;

    // Beer's law attenuation along segment
    throughput *= g_exp(-extinctionFactor * hitDist);

    // Case 2: Hit a light source first
    if (hitId < -1) {
        int lightIdx = -hitId - 2;
        GpuReal sourceIntensity = evalLightIntensity(scene, lightIdx, nLights, wavelength);
        if (isSpecularBounce) {
            intensity += throughput * sourceIntensity;
        } else {
            GpuReal pNEE = evalPNEE(scene, rayStart, rayDir, hitDist, lightIdx, nLights);
            GpuReal M = g_max(pNEE, prevBsdfPdf);
            GpuReal weightBSDF = (GpuReal)0.0;
            if (M > (GpuReal)0.0) {
                GpuReal AM = prevBsdfPdf / M;
                GpuReal BM = pNEE / M;
                weightBSDF = (AM * AM) / (AM * AM + BM * BM);
            }
            intensity += throughput * weightBSDF * sourceIntensity;
        }
        flushSampleToPixel(scene, pixelIdx, wavelength, intensity, accumX, accumY, accumZ, counts);
        return;
    }

    // Case 3: Hit an object surface -> sample BSDF
    int objIdx = hitId;
    ulonglong2 rngRaw = curPool.rng[idx];
    Pcg32 rng{(uint64_t)rngRaw.x, (uint64_t)rngRaw.y};

    const GpuInterface iface = scene.interfaces[scene.objects[objIdx].ifaceIdx];
    const GpuTexture inTex = scene.textures[iface.inTexIdx];

    GpuVec3 collidePoint = v3Add(rayStart, v3Mul(hitDist, rayDir));
    GpuVec3 N{nd.x, nd.y, nd.z};
    bool hitFromInside = v3Dot(N, rayDir) > (GpuReal)0.0;
    int curTexIdx = hitFromInside ? iface.inTexIdx : iface.outTexIdx;
    int nxtTexIdx = hitFromInside ? iface.outTexIdx : iface.inTexIdx;
    const GpuTexture curTex = scene.textures[curTexIdx];
    const GpuTexture nxtTex = scene.textures[nxtTexIdx];
    if (hitFromInside) N = v3Neg(N);

    GpuComplex n1 = evalRefractiveIndex(scene, curTex, wavelength);
    GpuComplex n2 = evalRefractiveIndex(scene, nxtTex, wavelength);
    bool isCurHalfTrans = texIsHalfTransparent(curTex.tags);
    bool isNxtHalfTrans = texIsHalfTransparent(nxtTex.tags);
    bool isNxtFullTrans = texIsFullyTransparent(nxtTex.tags);
    bool isNxtMetallic = texIsMetallic(nxtTex.tags);

    GpuVec3 v = v3Neg(rayDir);
    GpuReal alpha = iface.alpha;

    GpuVec3 m = (iface.roughness >= GPU_EPS) ? g_toWorld(sampleGGX(rng, alpha), N) : N;
    GpuReal VdotM = v3Dot(v, m);
    if (VdotM <= (GpuReal)0.0) {
        flushSampleToPixel(scene, pixelIdx, wavelength, intensity, accumX, accumY, accumZ, counts);
        return;
    }

    GpuReal F = getFresnelTerm(n1, n2, VdotM);
    GpuReal scalingFactor = (GpuReal)0.0;
    GpuVec3 nxtStart{};
    GpuVec3 nxtDir{};
    bool nextIsSpecular = false;

    if (isNxtMetallic || rng.nextReal() <= F) {
        if (F >= GPU_EPS) {
            if (alpha < GPU_EPS) {
                nextIsSpecular = true;
                nxtDir = v3Unit(v3Sub(v3Mul((GpuReal)2.0 * v3Dot(v, N), N), v));
                nxtStart = fixedNextStart(collidePoint, N, false);
                scalingFactor = isNxtMetallic ? F : (GpuReal)1.0;
            } else {
                GpuVec3 l = v3Sub(v3Mul((GpuReal)2.0 * v3Dot(v, m), m), v);
                GpuReal NdotV = v3Dot(N, v);
                GpuReal NdotL = v3Dot(N, l);
                GpuReal NdotM = v3Dot(N, m);
                if (NdotV > GPU_EPS && NdotL > GPU_EPS && NdotM > GPU_EPS) {
                    GpuReal denom = getGeometryTermDenom(NdotL, NdotV, alpha);
                    GpuReal brdfScale = F * ((GpuReal)2.0 * NdotL * VdotM) / (denom * NdotM);
                    scalingFactor = isNxtMetallic ? brdfScale : (brdfScale / F);
                    nxtDir = v3Unit(l);
                    nxtStart = fixedNextStart(collidePoint, N, false);
                }
            }
        }
    } else {
        GpuReal oneMinusF = (GpuReal)1.0 - F;
        if (oneMinusF >= GPU_EPS) {
            if (isNxtFullTrans || isNxtHalfTrans) {
                if (alpha < GPU_EPS) {
                    nextIsSpecular = true;
                    GpuReal cosTheta1 = v3Dot(v, N);
                    GpuVec3 l = getRefractionDirection(n1.R, n2.R, cosTheta1, rayDir, N);
                    GpuReal eta = n1.R / n2.R;
                    scalingFactor = (eta * eta) / oneMinusF;
                    nxtDir = v3Unit(l);
                    nxtStart = fixedNextStart(collidePoint, N, true);
                } else {
                    if (g_abs(n1.R - n2.R) < GPU_EPS) {
                        scalingFactor = (GpuReal)1.0 / oneMinusF;
                        nxtDir = v3Unit(rayDir);
                        nxtStart = fixedNextStart(collidePoint, N, true);
                    } else {
                        GpuVec3 l = getRefractionDirection(n1.R, n2.R, VdotM, rayDir, m);
                        GpuReal NdotL = v3Dot(N, l);
                        GpuReal NdotV = v3Dot(N, v);
                        GpuReal NdotM = v3Dot(N, m);
                        if (NdotL < -GPU_EPS && NdotV > GPU_EPS && NdotM > GPU_EPS) {
                            GpuReal MdotL = v3Dot(m, l);
                            if (MdotL * VdotM < -GPU_EPS) {
                                GpuReal absNdotL = g_abs(NdotL);
                                GpuReal GTerm = ((GpuReal)2.0 * NdotV * absNdotL) /
                                                getGeometryTermDenom(absNdotL, NdotV, alpha);
                                GpuReal eta = n1.R / n2.R;
                                scalingFactor =
                                    eta * eta * (g_abs(VdotM) * GTerm) / (NdotV * NdotM);
                                nxtDir = v3Unit(l);
                                nxtStart = fixedNextStart(collidePoint, N, true);
                            }
                        }
                    }
                }
            } else {
                // Diffuse Lambertian reflection
                GpuVec3 local = sampleCosine(rng);
                nxtDir = v3Unit(g_toWorld(local, N));
                nxtStart = fixedNextStart(collidePoint, N, false);
                scalingFactor = evalBaseColor(scene, inTex, wavelength);
            }
        }
    }

    if (scalingFactor == (GpuReal)0.0) {
        flushSampleToPixel(scene, pixelIdx, wavelength, intensity, accumX, accumY, accumZ, counts);
        return;
    }

    bool transmission = v3Dot(N, nxtDir) < (GpuReal)0.0;
    GpuComplex IOR = transmission ? n2 : n1;
    GpuReal newExtinction = (GpuReal)4.0 * GPU_PI * IOR.I / wavelength * (GpuReal)1e5;

    bool isPureDelta = (alpha < GPU_EPS) &&
                       (texIsFullyTransparent(inTex.tags) || texIsHalfTransparent(inTex.tags) ||
                        texIsMetallic(inTex.tags));

    bool halfTransparent = transmission ? isNxtHalfTrans : isCurHalfTrans;
    if (halfTransparent) {
        // Offload SSS random walk to dedicated compacted queue so non-SSS lanes never stall
        int sssDst = warpAppend(d_sssCount);
        sssQueue.rayOrigWvl[sssDst] = GpuReal4{nxtStart.x, nxtStart.y, nxtStart.z, wavelength};
        sssQueue.rayDirScale[sssDst] = GpuReal4{nxtDir.x, nxtDir.y, nxtDir.z, (GpuReal)1.0};
        sssQueue.rng[sssDst] =
            make_ulonglong2((unsigned long long)rng.state, (unsigned long long)rng.inc);
        sssQueue.steps[sssDst] = 0;

        WaveSssContext ctx{};
        ctx.collidePoint = collidePoint;
        ctx.N = N;
        ctx.v = v;
        ctx.n1 = n1;
        ctx.n2 = n2;
        ctx.preScale = scalingFactor;
        ctx.throughput = throughput;
        ctx.intensity = intensity;
        ctx.extinctionFactor = newExtinction;
        ctx.iorImag = IOR.I;
        ctx.pixelIdx = pixelIdx;
        ctx.depthFlags = ((uint32_t)depth << 2U) | (nextIsSpecular ? 2U : 0U) |
                         (isPureDelta ? 1U : 0U);
        ctx.objIdx = objIdx;
        ctx.scatterTexIdx = transmission ? nxtTexIdx : curTexIdx;
        sssQueue.ctx[sssDst] = ctx;
        return;
    }

    if (scalingFactor < GPU_EPS) {
        flushSampleToPixel(scene, pixelIdx, wavelength, intensity, accumX, accumY, accumZ, counts);
        return;
    }

    emitSurvivingOrDyingBounce(scene, maxDepth, pixelIdx, depth, nextIsSpecular, isPureDelta,
                               wavelength, intensity, throughput, scalingFactor, newExtinction,
                               nxtStart, nxtDir, iface, inTex, n1, n2, collidePoint, N, v, nLights,
                               rng, nxtPool, shadowQueue, d_nextActiveCount, d_shadowCount, accumX,
                               accumY, accumZ, counts);
}

template <bool HasPolygons>
__global__ LB_SSS void sampleSssKernel(GpuSceneView scene, int maxDepth, int sssCount,
                                       const int *__restrict__ inIdx, int *__restrict__ outIdx,
                                       WaveSssQueue sssQueue, WavePathPool nxtPool,
                                       WaveShadowQueue shadowQueue, int *d_nextActiveCount,
                                       int *d_shadowCount, int *d_nextSssCount, double *accumX,
                                       double *accumY, double *accumZ, unsigned long long *counts) {
    const int nLights = loadPinnedLightCount(scene);
#if defined(ABLATION_OLD_BVH) || defined(ABLATION_NO_LUT)
    pinAblationTraversalScene(scene, nLights);
#endif
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= sssCount) return;

    int itemIdx = (inIdx != nullptr) ? inIdx[tid] : tid;

    GpuReal4 ow = sssQueue.rayOrigWvl[itemIdx];
    GpuReal4 ds = sssQueue.rayDirScale[itemIdx];
    ulonglong2 rngRaw = sssQueue.rng[itemIdx];
    int stepStart = sssQueue.steps[itemIdx];
    const WaveSssContext ctx = sssQueue.ctx[itemIdx];

    GpuVec3 rayStart{ow.x, ow.y, ow.z};
    GpuReal wavelength = ow.w;
    GpuVec3 rayDir{ds.x, ds.y, ds.z};
    GpuReal sssScale = ds.w;
    Pcg32 rng{(uint64_t)rngRaw.x, (uint64_t)rngRaw.y};

    const GpuTexture scatterTex = scene.textures[ctx.scatterTexIdx];
    GpuReal sigmaS = evalSigmaS(scene, scatterTex, wavelength);
    GpuReal sigmaA = ((GpuReal)4.0 * GPU_PI * ctx.iorImag / wavelength) * (GpuReal)1e5;
    GpuReal sigmaT = sigmaA + sigmaS;
    GpuReal albedo = (sigmaT > GPU_EPS) ? (sigmaS / sigmaT) : (GpuReal)1.0;
#ifndef ABLATION_OLD_BVH
    int blasRoot = scene.objects[ctx.objIdx].sssBlasRoot;
#endif

    bool exited = false;
    bool dead = false;
    int stepsDone = stepStart;

#pragma unroll 1
    for (int localStep = 0; localStep < SSS_STEPS_PER_WAVE; localStep++) {
        int i = stepStart + localStep;
        if (i >= SSS_MAX_STEPS) {
            dead = true;
            break;
        }
        stepsDone = i + 1;

        GpuReal bestT = GPU_INF;
        GpuVec3 invDir = safeInvDir(rayDir);
#ifdef ABLATION_OLD_BVH
        int hitPrim = -1;
        intersectObjectBlasOld(scene, ctx.objIdx, rayStart, rayDir, invDir, bestT, hitPrim);
#else
        int hitPrim = traverseBvhClosest<HasPolygons>(
            scene.sssBvhNodes, scene.sssPrims, scene.polyVerts2D, blasRoot, rayStart, rayDir,
            invDir, bestT);
#endif
        GpuReal boundaryDistance = (hitPrim >= 0) ? bestT : GPU_INF;

        GpuReal xi = g_max(GPU_EPS, rng.nextReal());
        GpuReal walkDistance = (sigmaT < GPU_EPS) ? GPU_INF : (-g_log(xi) / sigmaT);

        if (walkDistance >= boundaryDistance) {
            GpuReal step = (boundaryDistance > GPU_SSS_BACKSTEP)
                               ? (boundaryDistance - GPU_SSS_BACKSTEP)
                               : (GpuReal)0.0;
            rayStart = v3Add(rayStart, v3Mul(step, rayDir));
            exited = true;
            break;
        }

        GpuReal q = (i > 10) ? g_min(albedo, (GpuReal)0.99) : albedo;
        if (rng.nextReal() > q) {
            dead = true;
            break;
        }
        sssScale *= (albedo / q);

        rayStart = v3Add(rayStart, v3Mul(walkDistance, rayDir));
        rayDir = v3Unit(samplePhaseDirection(scatterTex.phaseKind, rayDir, rng));
    }

    if (!exited && !dead) {
        sssQueue.rayOrigWvl[itemIdx] = GpuReal4{rayStart.x, rayStart.y, rayStart.z, wavelength};
        sssQueue.rayDirScale[itemIdx] = GpuReal4{rayDir.x, rayDir.y, rayDir.z, sssScale};
        sssQueue.rng[itemIdx] =
            make_ulonglong2((unsigned long long)rng.state, (unsigned long long)rng.inc);
        sssQueue.steps[itemIdx] = stepsDone;
        int dst = warpAppend(d_nextSssCount);
        outIdx[dst] = itemIdx;
        return;
    }

    GpuReal totalScale = dead ? (GpuReal)0.0 : (ctx.preScale * sssScale);
    if (totalScale < GPU_EPS) {
        flushSampleToPixel(scene, ctx.pixelIdx, wavelength, ctx.intensity, accumX, accumY, accumZ,
                           counts);
        return;
    }

    int depth = (int)(ctx.depthFlags >> 2U);
    bool isSpecularBounce = (ctx.depthFlags & 2U) != 0U;
    bool isPureDelta = (ctx.depthFlags & 1U) != 0U;

    const GpuInterface iface = scene.interfaces[scene.objects[ctx.objIdx].ifaceIdx];
    const GpuTexture inTex = scene.textures[iface.inTexIdx];

    emitSurvivingOrDyingBounce(scene, maxDepth, ctx.pixelIdx, depth, isSpecularBounce, isPureDelta,
                               wavelength, ctx.intensity, ctx.throughput, totalScale,
                               ctx.extinctionFactor, rayStart, rayDir, iface, inTex, ctx.n1, ctx.n2,
                               ctx.collidePoint, ctx.N, ctx.v, nLights, rng, nxtPool, shadowQueue,
                               d_nextActiveCount, d_shadowCount, accumX, accumY, accumZ, counts);
}

template <bool HasPolygons>
__global__ LB_SHADOW void intersectShadowKernel(GpuSceneView scene, int shadowCount,
                                                WaveShadowQueue shadowQueue,
                                                GpuReal *__restrict__ nxtIntensity, double *accumX,
                                                double *accumY, double *accumZ,
                                                unsigned long long *counts) {
    const int nLights = loadPinnedLightCount(scene);
#if defined(ABLATION_OLD_BVH) || defined(ABLATION_NO_LUT)
    pinAblationTraversalScene(scene, nLights);
#endif
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= shadowCount) return;

    GpuReal4 om = shadowQueue.origMaxT[idx];
    GpuReal4 dw = shadowQueue.dirWvl[idx];
    int2 tm = shadowQueue.targetMeta[idx];

    GpuVec3 rayStart{om.x, om.y, om.z};
    GpuReal maxT = om.w;
    GpuVec3 rayDir{dw.x, dw.y, dw.z};
    int targetLightIdx = tm.x;
    int dstOrNegPixel = tm.y;

    GpuVec3 invDir = safeInvDir(rayDir);
#ifdef ABLATION_OLD_BVH
    bool occluded = anyHitSceneOld(scene, rayStart, rayDir, invDir, maxT);
#else
    bool occluded = traverseBvhAnyHit<HasPolygons>(scene.bvhNodes, scene.prims, scene.polyVerts2D,
                                                   scene.bvhRoot, rayStart, rayDir, invDir, maxT);
#endif

    if (!occluded && nLights > 0 && scene.lights != nullptr) {
#pragma unroll 1
        for (int i = 0; i < nLights; i++) {
            if (i != targetLightIdx) {
                const GpuLightSource ls = scene.lights[i];
                GpuReal t;
                if (intersectSphereDistanceR2(ls.center, ls.radius2, rayStart, rayDir, maxT, t)) {
                    occluded = true;
                    break;
                }
            }
        }
    }

    if (dstOrNegPixel >= 0) {
        if (!occluded) {
            GpuReal2 rb = shadowQueue.radBase[idx];
            nxtIntensity[dstOrNegPixel] += rb.x;
        }
    } else {
        GpuReal2 rb = shadowQueue.radBase[idx];
        GpuReal finalIntensity = occluded ? rb.y : (rb.y + rb.x);
        uint32_t pixelIdx = (uint32_t)(~dstOrNegPixel);
        flushSampleToPixel(scene, pixelIdx, dw.w, finalIntensity, accumX, accumY, accumZ, counts);
    }
}

__global__ void resolvePixelsKernel(int numPixels, const double *accumX, const double *accumY,
                                    const double *accumZ, const unsigned long long *counts,
                                    ColorXYZ *meanOut, uint32_t *pixelsOut) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= numPixels) return;

    unsigned long long n = counts[i];
    if (n > 0) {
        double inv = 1.0 / (double)n;
        double mx = accumX[i] * inv;
        double my = accumY[i] * inv;
        double mz = accumZ[i] * inv;
        if (meanOut != nullptr) {
            meanOut[i] = ColorXYZ{(Real)mx, (Real)my, (Real)mz};
        }
        pixelsOut[i] = devXYZtoRGB(mx, my, mz);
    } else {
        if (meanOut != nullptr) {
            meanOut[i] = ColorXYZ{(Real)0.0, (Real)0.0, (Real)0.0};
        }
        pixelsOut[i] = 0U;
    }
}

/* ==================== Host Session & Entry Points ==================== */

struct GpuRenderSession {
    VirtualScreen *vs;
    GpuScene *scene;
    int width;
    int height;
    int numPixels;
    int maxDepth;
    uint32_t seed;
    int totalSamplesLaunched;
    int poolSize;

    // Pixel accumulation buffers
    double *d_accumX;
    double *d_accumY;
    double *d_accumZ;
    unsigned long long *d_counts;
    ColorXYZ *d_mean;
    uint32_t *d_pixels;
    uint32_t *h_pixelsTmp;

    // Wavefront ping-pong pools & queues
    WavePathPool pools[2];
    WaveHitBuf hits;
    WaveShadowQueue shadowQueue;
    WaveSssQueue sssQueue;
    int *d_counters; // [activeCount, nextActiveCount, shadowCount, sssCount]
    int *h_counters; // pinned host staging
};

static void allocWavePool(WavePathPool &p, size_t n) {
    CUDA_CHECK(cudaMalloc(&p.origWvl, n * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&p.dirThru, n * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&p.intensity, n * sizeof(GpuReal)));
    CUDA_CHECK(cudaMalloc(&p.extPdf, n * sizeof(GpuReal2)));
    CUDA_CHECK(cudaMalloc(&p.rng, n * sizeof(ulonglong2)));
    CUDA_CHECK(cudaMalloc(&p.meta, n * sizeof(uint2)));
}

static void freeWavePool(WavePathPool &p) {
    cudaFree(p.origWvl);
    cudaFree(p.dirThru);
    cudaFree(p.intensity);
    cudaFree(p.extPdf);
    cudaFree(p.rng);
    cudaFree(p.meta);
}

void gpuInitDevice(void) {
    CUDA_CHECK(cudaFree(0));
#if defined(ABLATION_OLD_BVH) || defined(ABLATION_NO_LUT)
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 8192));
#else
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 2048));
#endif
}

GpuRenderSession *gpuCreateSession(VirtualScreen *vs, Object **objects, LightSource **sources,
                                   Camera *camera, int maxDepth, uint32_t seed) {
#if defined(ABLATION_OLD_BVH) || defined(ABLATION_NO_LUT)
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 8192));
#else
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 2048));
#endif
    GpuRenderSession *sess = new GpuRenderSession{};
    sess->vs = vs;
    sess->width = getScreenWidth(vs);
    sess->height = getScreenHeight(vs);
    sess->numPixels = sess->width * sess->height;
    sess->maxDepth = maxDepth;
    sess->seed = seed;
    sess->totalSamplesLaunched = 0;
    sess->poolSize = WAVE_POOL_SIZE;
    sess->scene = gpuUploadScene(objects, sources, camera);

    size_t np = (size_t)sess->numPixels;
    CUDA_CHECK(cudaMalloc(&sess->d_accumX, np * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sess->d_accumY, np * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sess->d_accumZ, np * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sess->d_counts, np * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&sess->d_mean, np * sizeof(ColorXYZ)));
    CUDA_CHECK(cudaMalloc(&sess->d_pixels, np * sizeof(uint32_t)));
    sess->h_pixelsTmp = (uint32_t *)malloc(np * sizeof(uint32_t));

    CUDA_CHECK(cudaMemset(sess->d_accumX, 0, np * sizeof(double)));
    CUDA_CHECK(cudaMemset(sess->d_accumY, 0, np * sizeof(double)));
    CUDA_CHECK(cudaMemset(sess->d_accumZ, 0, np * sizeof(double)));
    CUDA_CHECK(cudaMemset(sess->d_counts, 0, np * sizeof(unsigned long long)));

    size_t ps = (size_t)sess->poolSize;
    allocWavePool(sess->pools[0], ps);
    allocWavePool(sess->pools[1], ps);

    CUDA_CHECK(cudaMalloc(&sess->hits.normDist, ps * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&sess->hits.hitId, ps * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&sess->shadowQueue.origMaxT, ps * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&sess->shadowQueue.dirWvl, ps * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&sess->shadowQueue.radBase, ps * sizeof(GpuReal2)));
    CUDA_CHECK(cudaMalloc(&sess->shadowQueue.targetMeta, ps * sizeof(int2)));

    CUDA_CHECK(cudaMalloc(&sess->sssQueue.rayOrigWvl, ps * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&sess->sssQueue.rayDirScale, ps * sizeof(GpuReal4)));
    CUDA_CHECK(cudaMalloc(&sess->sssQueue.rng, ps * sizeof(ulonglong2)));
    CUDA_CHECK(cudaMalloc(&sess->sssQueue.steps, ps * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&sess->sssQueue.ctx, ps * sizeof(WaveSssContext)));
    CUDA_CHECK(cudaMalloc(&sess->sssQueue.activeIdxA, ps * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&sess->sssQueue.activeIdxB, ps * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&sess->d_counters, 4 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&sess->h_counters, 4 * sizeof(int)));

    return sess;
}

static void launchSamples(GpuRenderSession *sess, int batchSpp) {
    if (batchSpp <= 0 || sess->maxDepth <= 0 || sess->width <= 0 || sess->height <= 0) return;

    uint32_t tilesX = (uint32_t)((sess->width + 7) / 8);
    uint32_t tilesY = (uint32_t)((sess->height + 3) / 4);
    bool exactTiles = ((sess->width & 7) == 0) && ((sess->height & 3) == 0);
    uint64_t totalPaddedRays =
        (uint64_t)tilesX * (uint64_t)tilesY * 32ULL * (uint64_t)batchSpp;
    uint64_t nextPaddedRay = 0;

    int curBuf = 0;
    int activeCount = 0;

    while (activeCount > 0 || nextPaddedRay < totalPaddedRays) {
        WavePathPool &curPool = sess->pools[curBuf];
        WavePathPool &nxtPool = sess->pools[curBuf ^ 1];

        // 1. Continuously regenerate primary rays to keep GPU at full saturation
        if (nextPaddedRay < totalPaddedRays && activeCount < sess->poolSize) {
            int freeSlots = sess->poolSize - activeCount;
            uint64_t rem = totalPaddedRays - nextPaddedRay;
            int toSpawn = (rem < (uint64_t)freeSlots) ? (int)rem : freeSlots;

            if (!exactTiles) {
                sess->h_counters[0] = activeCount;
                CUDA_CHECK(cudaMemcpyAsync(&sess->d_counters[0], &sess->h_counters[0], sizeof(int),
                                           cudaMemcpyHostToDevice, 0));
            }

            int gridGen = (toSpawn + WAVE_BLOCK_SIZE - 1) / WAVE_BLOCK_SIZE;
            generateRaysKernel<<<gridGen, WAVE_BLOCK_SIZE>>>(
                sess->scene->view, sess->width, sess->height, tilesX, tilesY, sess->seed,
                sess->totalSamplesLaunched, nextPaddedRay, toSpawn, activeCount, exactTiles,
                curPool, &sess->d_counters[0]);
            CUDA_CHECK(cudaGetLastError());
            nextPaddedRay += (uint64_t)toSpawn;

            if (exactTiles) {
                activeCount += toSpawn;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&sess->h_counters[0], &sess->d_counters[0], sizeof(int),
                                           cudaMemcpyDeviceToHost, 0));
                CUDA_CHECK(cudaStreamSynchronize(0));
                activeCount = sess->h_counters[0];
            }
        }

        if (activeCount == 0) continue;

        // 2. Reset [nextActiveCount, shadowCount, sssCount]
        CUDA_CHECK(cudaMemsetAsync(&sess->d_counters[1], 0, 3 * sizeof(int), 0));

        // 3. Closest-hit single-level BVH + light sphere intersection
        int gridActive = (activeCount + WAVE_BLOCK_SIZE - 1) / WAVE_BLOCK_SIZE;
        if (sess->scene->view.hasPolygons) {
            intersectClosestKernel<true><<<gridActive, WAVE_BLOCK_SIZE>>>(
                sess->scene->view, activeCount, curPool.origWvl, curPool.dirThru, sess->hits);
        } else {
            intersectClosestKernel<false><<<gridActive, WAVE_BLOCK_SIZE>>>(
                sess->scene->view, activeCount, curPool.origWvl, curPool.dirThru, sess->hits);
        }
        CUDA_CHECK(cudaGetLastError());

        // 4. Shade + BSDF + NEE setup + Russian Roulette + SSS queueing
        shadeKernel<<<gridActive, WAVE_BLOCK_SIZE>>>(
            sess->scene->view, sess->maxDepth, activeCount, curPool, sess->hits, nxtPool,
            sess->shadowQueue, sess->sssQueue, &sess->d_counters[1], &sess->d_counters[2],
            &sess->d_counters[3], sess->d_accumX, sess->d_accumY, sess->d_accumZ, sess->d_counts);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyAsync(&sess->h_counters[1], &sess->d_counters[1], 3 * sizeof(int),
                                   cudaMemcpyDeviceToHost, 0));
        CUDA_CHECK(cudaStreamSynchronize(0));

        int nextActiveCount = sess->h_counters[1];
        int shadowCount = sess->h_counters[2];
        int sssCount = sess->h_counters[3];

        // 5. Compacted SSS random walk (only runs when rays enter half-transparent media)
        if (sssCount > 0) {
            bool firstPass = true;
            int sssBuf = 0;
            while (sssCount > 0) {
                CUDA_CHECK(cudaMemsetAsync(&sess->d_counters[3], 0, sizeof(int), 0));
                int gridSss = (sssCount + WAVE_BLOCK_SIZE - 1) / WAVE_BLOCK_SIZE;
                const int *inIdx =
                    firstPass ? nullptr
                              : (sssBuf == 0 ? sess->sssQueue.activeIdxA : sess->sssQueue.activeIdxB);
                int *outIdx =
                    (sssBuf == 0 ? sess->sssQueue.activeIdxB : sess->sssQueue.activeIdxA);

                if (sess->scene->view.hasPolygons) {
                    sampleSssKernel<true><<<gridSss, WAVE_BLOCK_SIZE>>>(
                        sess->scene->view, sess->maxDepth, sssCount, inIdx, outIdx, sess->sssQueue,
                        nxtPool, sess->shadowQueue, &sess->d_counters[1], &sess->d_counters[2],
                        &sess->d_counters[3], sess->d_accumX, sess->d_accumY, sess->d_accumZ,
                        sess->d_counts);
                } else {
                    sampleSssKernel<false><<<gridSss, WAVE_BLOCK_SIZE>>>(
                        sess->scene->view, sess->maxDepth, sssCount, inIdx, outIdx, sess->sssQueue,
                        nxtPool, sess->shadowQueue, &sess->d_counters[1], &sess->d_counters[2],
                        &sess->d_counters[3], sess->d_accumX, sess->d_accumY, sess->d_accumZ,
                        sess->d_counts);
                }
                CUDA_CHECK(cudaGetLastError());

                CUDA_CHECK(cudaMemcpyAsync(&sess->h_counters[1], &sess->d_counters[1],
                                           3 * sizeof(int), cudaMemcpyDeviceToHost, 0));
                CUDA_CHECK(cudaStreamSynchronize(0));

                nextActiveCount = sess->h_counters[1];
                shadowCount = sess->h_counters[2];
                sssCount = sess->h_counters[3];
                firstPass = false;
                sssBuf ^= 1;
            }
        }

        // 6. Shadow ray any-hit visibility test + NEE radiance commit
        if (shadowCount > 0) {
            int gridShadow = (shadowCount + WAVE_BLOCK_SIZE - 1) / WAVE_BLOCK_SIZE;
            if (sess->scene->view.hasPolygons) {
                intersectShadowKernel<true><<<gridShadow, WAVE_BLOCK_SIZE>>>(
                    sess->scene->view, shadowCount, sess->shadowQueue, nxtPool.intensity,
                    sess->d_accumX, sess->d_accumY, sess->d_accumZ, sess->d_counts);
            } else {
                intersectShadowKernel<false><<<gridShadow, WAVE_BLOCK_SIZE>>>(
                    sess->scene->view, shadowCount, sess->shadowQueue, nxtPool.intensity,
                    sess->d_accumX, sess->d_accumY, sess->d_accumZ, sess->d_counts);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        activeCount = nextActiveCount;
        curBuf ^= 1;
    }

    sess->totalSamplesLaunched += batchSpp;
}

void gpuRenderProgressiveBatch(GpuRenderSession *sess, int batchSpp) {
    if (!sess || batchSpp <= 0 || sess->scene->view.lightCount <= 0) return;

    launchSamples(sess, batchSpp);

    int threads = 256;
    int blocks = (sess->numPixels + threads - 1) / threads;
    resolvePixelsKernel<<<blocks, threads>>>(sess->numPixels, sess->d_accumX, sess->d_accumY,
                                             sess->d_accumZ, sess->d_counts, nullptr,
                                             sess->d_pixels);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(sess->h_pixelsTmp, sess->d_pixels,
                          (size_t)sess->numPixels * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    ScreenColor *dst = ptGetScreenColorBuffer(sess->vs);
    memcpy(dst, sess->h_pixelsTmp, (size_t)sess->numPixels * sizeof(uint32_t));
}

void gpuDestroySession(GpuRenderSession *sess) {
    if (!sess) return;
    cudaDeviceSynchronize();
    gpuFreeScene(sess->scene);
    cudaFree(sess->d_accumX);
    cudaFree(sess->d_accumY);
    cudaFree(sess->d_accumZ);
    cudaFree(sess->d_counts);
    cudaFree(sess->d_mean);
    cudaFree(sess->d_pixels);
    free(sess->h_pixelsTmp);

    freeWavePool(sess->pools[0]);
    freeWavePool(sess->pools[1]);
    cudaFree(sess->hits.normDist);
    cudaFree(sess->hits.hitId);
    cudaFree(sess->shadowQueue.origMaxT);
    cudaFree(sess->shadowQueue.dirWvl);
    cudaFree(sess->shadowQueue.radBase);
    cudaFree(sess->shadowQueue.targetMeta);
    cudaFree(sess->sssQueue.rayOrigWvl);
    cudaFree(sess->sssQueue.rayDirScale);
    cudaFree(sess->sssQueue.rng);
    cudaFree(sess->sssQueue.steps);
    cudaFree(sess->sssQueue.ctx);
    cudaFree(sess->sssQueue.activeIdxA);
    cudaFree(sess->sssQueue.activeIdxB);
    cudaFree(sess->d_counters);
    cudaFreeHost(sess->h_counters);

    delete sess;
}

void gpuRunFixedWorkload(VirtualScreen *vs, Object **objects, LightSource **sources, Camera *camera,
                         int maxDepth, int spp, uint32_t seed) {
    if (sources == NULL || spp <= 0) return;

    GpuRenderSession *sess = gpuCreateSession(vs, objects, sources, camera, maxDepth, seed);
    if (sess->scene->view.lightCount > 0) {
        launchSamples(sess, spp);
        CUDA_CHECK(cudaDeviceSynchronize());

        int threads = 256;
        int blocks = (sess->numPixels + threads - 1) / threads;
        resolvePixelsKernel<<<blocks, threads>>>(sess->numPixels, sess->d_accumX, sess->d_accumY,
                                                 sess->d_accumZ, sess->d_counts, sess->d_mean,
                                                 sess->d_pixels);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        size_t np = (size_t)sess->numPixels;
        CUDA_CHECK(cudaMemcpy(ptGetScreenColorBuffer(vs), sess->d_pixels, np * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ptGetScreenMeanBuffer(vs), sess->d_mean, np * sizeof(ColorXYZ),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ptGetScreenRenderCountBuffer(vs), sess->d_counts,
                              np * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    }
    gpuDestroySession(sess);
}
