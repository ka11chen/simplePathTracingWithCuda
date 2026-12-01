#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
enum PtRefrKind { PT_REFR_CUSTOM=0, PT_REFR_AIR, PT_REFR_PLASTIC, PT_REFR_AEROGEL, PT_REFR_MARBLE, PT_REFR_PINK_MARBLE, PT_REFR_DIAMOND, PT_REFR_SAPPHIRE, PT_REFR_SILVER, PT_REFR_GOLD, PT_REFR_COPPER, PT_REFR_IRON, PT_REFR_GLASS };
enum PtBaseColorKind { PT_BASE_CUSTOM=0, PT_BASE_WHITE, PT_BASE_BLACK, PT_BASE_RED };
enum PtSigmaSKind { PT_SIGMA_CUSTOM=0, PT_SIGMA_MARBLE, PT_SIGMA_PINK_MARBLE, PT_SIGMA_AEROGEL };
enum PtPhaseKind { PT_PHASE_CUSTOM=0, PT_PHASE_HG_MARBLE, PT_PHASE_RAYLEIGH };
enum PtLightKind { PT_LIGHT_CUSTOM=0, PT_LIGHT_TUNGSTEN, PT_LIGHT_SUNLIGHT, PT_LIGHT_WHITE };
union ScreenColor { struct { uint8_t R, G, B, A; } color; uint32_t pixel; };
#ifdef GPU_DOUBLE
typedef double RealT;
static constexpr RealT GPU_EPS = 1e-6;
static constexpr RealT GPU_T_EPS = 1e-6;
static constexpr RealT GPU_MOVE_EPS = 1e-4;
static constexpr RealT GPU_SSS_BACKSTEP = 2e-6;
static constexpr RealT GPU_INF = 1e300;
#else
typedef float RealT;
static constexpr RealT GPU_EPS = 1e-6f;
static constexpr RealT GPU_T_EPS = 1e-4f;
static constexpr RealT GPU_MOVE_EPS = 2e-4f;
static constexpr RealT GPU_SSS_BACKSTEP = 5e-4f;
static constexpr RealT GPU_INF = 1e30f;
#endif
static constexpr RealT GPU_PI = (RealT)3.14159265358979323846;
__host__ __device__ __forceinline__ RealT g_abs(RealT x) {
#ifdef GPU_DOUBLE
    return fabs(x);
#else
    return fabsf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_sqrt(RealT x) {
#ifdef GPU_DOUBLE
    return sqrt(x);
#else
    return sqrtf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_cbrt(RealT x) {
#ifdef GPU_DOUBLE
    return cbrt(x);
#else
    return cbrtf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_sin(RealT x) {
#ifdef GPU_DOUBLE
    return sin(x);
#else
    return sinf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_cos(RealT x) {
#ifdef GPU_DOUBLE
    return cos(x);
#else
    return cosf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_exp(RealT x) {
#ifdef GPU_DOUBLE
    return exp(x);
#else
    return expf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_log(RealT x) {
#ifdef GPU_DOUBLE
    return log(x);
#else
    return logf(x);
#endif
}
__host__ __device__ __forceinline__ RealT g_pow(RealT x, RealT y) {
#ifdef GPU_DOUBLE
    return pow(x, y);
#else
    return powf(x, y);
#endif
}
__host__ __device__ __forceinline__ RealT g_min(RealT a, RealT b) {
#ifdef GPU_DOUBLE
    return fmin(a, b);
#else
    return fminf(a, b);
#endif
}
__host__ __device__ __forceinline__ RealT g_max(RealT a, RealT b) {
#ifdef GPU_DOUBLE
    return fmax(a, b);
#else
    return fmaxf(a, b);
#endif
}
__host__ __device__ __forceinline__ RealT g_lerp(RealT a, RealT b, RealT t) {
    return a + t * (b - a);
}
__host__ __device__ __forceinline__ RealT g_lerpInterval(RealT x1, RealT x2, RealT x,
                                                            RealT y1, RealT y2) {
    if (g_abs(x2 - x1) < GPU_EPS) return y1;
    return (y1 * (x2 - x) + y2 * (x - x1)) / (x2 - x1);
}
struct Vec2 {
    RealT x, y;
};
struct Vec3 {
    RealT x, y, z;
};
__host__ __device__ __forceinline__ Vec3 v3(RealT x, RealT y, RealT z) {
    return Vec3{x, y, z};
}
__host__ __device__ __forceinline__ Vec3 v3Add(Vec3 a, Vec3 b) {
    return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
}
__host__ __device__ __forceinline__ Vec3 v3Sub(Vec3 a, Vec3 b) {
    return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}
__host__ __device__ __forceinline__ Vec3 v3Neg(Vec3 v) {
    return Vec3{-v.x, -v.y, -v.z};
}
__host__ __device__ __forceinline__ Vec3 v3Mul(RealT c, Vec3 v) {
    return Vec3{c * v.x, c * v.y, c * v.z};
}
__host__ __device__ __forceinline__ RealT v3Dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ __forceinline__ Vec3 v3Cross(Vec3 a, Vec3 b) {
    return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__host__ __device__ __forceinline__ RealT v3Len(Vec3 v) {
    return g_sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}
__host__ __device__ __forceinline__ Vec3 v3Unit(Vec3 v) {
    RealT len = v3Len(v);
    if (len < GPU_EPS) return Vec3{0, 0, 0};
    RealT inv = (RealT)1.0 / len;
    return Vec3{v.x * inv, v.y * inv, v.z * inv};
}
__device__ __forceinline__ Vec3 g_toWorld(Vec3 local, Vec3 N) {
    Vec3 helper = (g_abs(N.x) > (RealT)0.9) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 T = v3Unit(v3Cross(helper, N));
    Vec3 B = v3Cross(N, T);
    return Vec3{local.x * T.x + local.y * B.x + local.z * N.x,
                   local.x * T.y + local.y * B.y + local.z * N.y,
                   local.x * T.z + local.y * B.z + local.z * N.z};
}
struct Complex {
    RealT R, I;
};
__device__ __forceinline__ Complex gcSub(Complex a, Complex b) {
    return Complex{a.R - b.R, a.I - b.I};
}
__device__ __forceinline__ Complex gcAdd(Complex a, Complex b) {
    return Complex{a.R + b.R, a.I + b.I};
}
__device__ __forceinline__ Complex gcDiv(Complex a, Complex b) {
    RealT deno = b.R * b.R + b.I * b.I;
    if (deno <= (RealT)0.0) return Complex{0, 0};
    return Complex{(a.R * b.R + a.I * b.I) / deno, (a.I * b.R - a.R * b.I) / deno};
}
__device__ __forceinline__ RealT gcMod2(Complex z) {
    return z.R * z.R + z.I * z.I;
}
struct Ray {
    Vec3 start;
    Vec3 direction;
    RealT wavelength;
};
struct ColorXYZ {
    RealT X, Y, Z;
};
struct Rng {
    uint64_t state;
    uint64_t inc;
    __device__ __forceinline__ void seed(uint32_t userSeed, uint64_t pixelIdx,
                                         uint64_t sampleIdx) {
        uint64_t s =
            ((uint64_t)userSeed << 32) ^ (pixelIdx * 0x9E3779B97F4A7C15ULL + sampleIdx);
        s += 0x9E3779B97F4A7C15ULL;
        s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ULL;
        s = (s ^ (s >> 27)) * 0x94D049BB133111EBULL;
        s = s ^ (s >> 31);
        uint64_t seq = (pixelIdx << 16) ^ sampleIdx ^
                       ((uint64_t)userSeed * 0x517CC1B727220A95ULL);
        inc = (seq << 1u) | 1u;
        state = 0ULL;
        nextU32();
        state += s;
        nextU32();
    }
    __device__ __forceinline__ uint32_t nextU32() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = (uint32_t)(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }
    __device__ __forceinline__ RealT nextReal() {
#ifdef GPU_DOUBLE
        uint32_t hi = nextU32() >> 5;
        uint32_t lo = nextU32() >> 6;
        uint64_t r = ((uint64_t)hi << 26) | (uint64_t)lo;
        return (RealT)r * (1.0 / 9007199254740992.0);
#else
        return (RealT)(nextU32() >> 8) * (1.0f / 16777216.0f);
#endif
    }
    __device__ __forceinline__ uint32_t nextInt(uint32_t n) {
        uint64_t m = (uint64_t)nextU32() * (uint64_t)n;
        uint32_t l = (uint32_t)m;
        if (l < n) {
            uint32_t t = (0u - n) % n;
            while (l < t) {
                m = (uint64_t)nextU32() * (uint64_t)n;
                l = (uint32_t)m;
            }
        }
        return (uint32_t)(m >> 32);
    }
};
static constexpr int GPU_LUT_SAMPLES = 801;
static constexpr RealT GPU_LUT_MIN_LAMBDA = (RealT)390.0;
static constexpr RealT GPU_LUT_MAX_LAMBDA = (RealT)790.0;
static constexpr RealT GPU_LUT_STEP = (RealT)0.5;
enum PrimType {
    PRIM_TRIANGLE = 0,
    PRIM_SPHERE = 1,
    PRIM_CONVEX_POLYGON = 2,
    PRIM_POLYGON = 3
};
struct Prim {
    int type;
    int objIdx;
    Vec3 a, b, c;
    Vec3 normal;
    int vertOffset;
    int vertCount;
};
struct BvhNode {
    Vec3 bmin;
    Vec3 bmax;
    int left;
    int right;
    int primOffset;
    int primCount;
};
struct Object {
    int blasRoot;
    int ifaceIdx;
};
struct Texture {
    uint32_t tags;
    int refrKind;
    int baseKind;
    int sigmaKind;
    int phaseKind;
    RealT concentration;
    int refrLutOffset;
    int baseLutOffset;
    int sigmaLutOffset;
};
struct Material {
    int inTexIdx;
    int outTexIdx;
    RealT roughness;
};
struct Light {
    Vec3 center;
    RealT radius;
    int lightKind;
    int lutOffset;
};
struct Camera {
    RealT width, height;
    RealT startX, endX;
    RealT startY, endY;
    RealT z;
    Vec3 start;
};
struct Scene {
    Camera cam;
    const Prim *prims;
    const BvhNode *blasNodes;
    const BvhNode *tlasNodes;
    const int *tlasObjIndices;
    int tlasRoot;
    const Object *objects;
    const Material *interfaces;
    const Texture *textures;
    const Light *lights;
    int itemCount;
    const Vec3 *polyVerts3D;
    const Vec2 *polyVerts2D;
    const RealT *customLuts;
    const Complex *agEta;
    const Complex *auEta;
    const Complex *cuEta;
    const Complex *feEta;
    const Complex *glassEta;
    const Complex *sapphireEC;
    int agCount, auCount, cuCount, feCount, glassCount, sapphireCount;
    const ColorXYZ *xyzTable;
    int xyzCount;
};
#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                       \
                    cudaGetErrorString(err__));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
struct Hit {
    bool collide;
    RealT distance;
    Vec3 normal;
    int objIdx;
};
struct LightHit {
    bool collide;
    RealT distance;
    Vec3 normal;
    int lightIdx;
};
struct Bounce {
    RealT scalingFactor;
    Ray nxtRay;
    Complex n1, n2;
    Vec3 l, v, N;
    Vec3 collidePoint;
    bool isSpecularBounce;
};
__device__ __forceinline__ Bounce nextSimFail() { return Bounce{}; }
__device__ __forceinline__ Bounce nextSimStep(RealT scale, const Ray &ray) {
    Bounce r{};
    r.scalingFactor = scale;
    r.nxtRay = ray;
    return r;
}
static constexpr uint32_t TEX_METALLIC = 0x1U;
static constexpr uint32_t TEX_FULLY_TRANSPARENT = 0x2U;
static constexpr uint32_t TEX_HALF_TRANSPARENT = 0x6U;
__device__ __forceinline__ bool texIsMetallic(const Texture &t) {
    return (t.tags & TEX_METALLIC) != 0;
}
__device__ __forceinline__ bool texIsTransparent(const Texture &t) {
    return (t.tags & TEX_FULLY_TRANSPARENT) != 0;
}
__device__ __forceinline__ bool texIsFullyTransparent(const Texture &t) {
    return (t.tags & TEX_HALF_TRANSPARENT) == TEX_FULLY_TRANSPARENT;
}
__device__ __forceinline__ bool texIsHalfTransparent(const Texture &t) {
    return (t.tags & TEX_HALF_TRANSPARENT) == TEX_HALF_TRANSPARENT;
}
__device__ __forceinline__ RealT evalCustomRealLut(const RealT *luts, int offset,
                                                     RealT lambda) {
    if (luts == nullptr || offset < 0) return (RealT)0.0;
    RealT t = (lambda - GPU_LUT_MIN_LAMBDA) * ((RealT)1.0 / GPU_LUT_STEP);
    if (t <= (RealT)0.0) return luts[offset];
    if (t >= (RealT)(GPU_LUT_SAMPLES - 1)) return luts[offset + GPU_LUT_SAMPLES - 1];
    int idx = (int)t;
    RealT frac = t - (RealT)idx;
    return g_lerp(luts[offset + idx], luts[offset + idx + 1], frac);
}
__device__ __forceinline__ Complex evalCustomComplexLut(const RealT *luts, int offset,
                                                           RealT lambda) {
    if (luts == nullptr || offset < 0) return Complex{0, 0};
    RealT t = (lambda - GPU_LUT_MIN_LAMBDA) * ((RealT)1.0 / GPU_LUT_STEP);
    if (t <= (RealT)0.0) return Complex{luts[offset], luts[offset + 1]};
    if (t >= (RealT)(GPU_LUT_SAMPLES - 1)) {
        int last = offset + 2 * (GPU_LUT_SAMPLES - 1);
        return Complex{luts[last], luts[last + 1]};
    }
    int idx = (int)t;
    RealT frac = t - (RealT)idx;
    int base = offset + 2 * idx;
    return Complex{g_lerp(luts[base], luts[base + 2], frac),
                      g_lerp(luts[base + 1], luts[base + 3], frac)};
}
__device__ __forceinline__ Complex evalTableRefr(RealT lambda, const Complex *eta,
                                                    RealT lambdaStep, int lineCount) {
    if (eta == nullptr || lineCount < 2) return Complex{0, 0};
    if (lambda < (RealT)390.0) return Complex{0, 0};
    if (lambda > (RealT)390.0 + (RealT)lineCount * lambdaStep) return Complex{0, 0};
    int slot = (int)((lambda - (RealT)390.0) / lambdaStep);
    if (slot < 0 || slot + 1 >= lineCount) return Complex{0, 0};
    RealT preLambda = (RealT)390.0 + lambdaStep * (RealT)slot;
    RealT nxtLambda = (RealT)390.0 + lambdaStep * (RealT)(slot + 1);
    return Complex{g_lerpInterval(preLambda, nxtLambda, lambda, eta[slot].R, eta[slot + 1].R),
                      g_lerpInterval(preLambda, nxtLambda, lambda, eta[slot].I, eta[slot + 1].I)};
}
__device__ __forceinline__ Complex evalRefractiveIndex(const Scene &scene,
                                                          const Texture &tex, RealT lambda) {
    switch (tex.refrKind) {
    case PT_REFR_AIR:
        return Complex{(RealT)1.0, (RealT)0.0};
    case PT_REFR_PLASTIC:
        return Complex{(RealT)1.5, (RealT)0.0};
    case PT_REFR_AEROGEL:
        return Complex{(RealT)1.01, (RealT)1e-7};
    case PT_REFR_DIAMOND: {
        RealT x = lambda * (RealT)1e-3;
        RealT t1 = (RealT)0.1750 / x;
        RealT t2 = (RealT)0.1060 / x;
        RealT n2 = (RealT)1.0 + (RealT)0.3306 / ((RealT)1.0 - t1 * t1) +
                     (RealT)4.3356 / ((RealT)1.0 - t2 * t2);
        return Complex{g_sqrt(n2), (RealT)0.0};
    }
    case PT_REFR_MARBLE: {
        RealT l = lambda * (RealT)1e-3;
        RealT l2 = l * l;
        RealT n2 = (RealT)0.73358749 +
                     ((RealT)0.96464345 * l2) / (l2 - (RealT)1.94325203e-2) +
                     ((RealT)1.82831454 * l2) / (l2 - (RealT)120.0);
        return Complex{g_sqrt(n2), (RealT)6e-6};
    }
    case PT_REFR_PINK_MARBLE: {
        RealT k;
        if (lambda < (RealT)470.0) {
            k = (RealT)6e-6;
        } else if (lambda < (RealT)530.0) {
            k = g_lerp((RealT)6e-6, (RealT)8e-6, (lambda - (RealT)470.0) / (RealT)60.0);
        } else if (lambda < (RealT)650.0) {
            k = g_lerp((RealT)8e-6, (RealT)2e-6, (lambda - (RealT)530.0) / (RealT)120.0);
        } else {
            k = (RealT)2e-6;
        }
        RealT l = lambda * (RealT)1e-3;
        RealT l2 = l * l;
        RealT n2 = (RealT)0.73358749 +
                     ((RealT)0.96464345 * l2) / (l2 - (RealT)1.94325203e-2) +
                     ((RealT)1.82831454 * l2) / (l2 - (RealT)120.0);
        return Complex{g_sqrt(n2), k};
    }
    case PT_REFR_SAPPHIRE: {
        Complex eCombined =
            evalTableRefr(lambda, scene.sapphireEC, (RealT)10.0, scene.sapphireCount);
        RealT l = lambda * (RealT)1e-3;
        RealT l2 = l * l;
        RealT nterm1 = (RealT)1.5039759 * l2 / (l2 - (RealT)(0.0740288 * 0.0740288));
        RealT nterm2 = (RealT)0.55069141 * l2 / (l2 - (RealT)(0.1216529 * 0.1216529));
        RealT nterm3 = (RealT)6.5927379 * l2 / (l2 - (RealT)(20.072248 * 20.072248));
        RealT n = g_sqrt((RealT)1.0 + nterm1 + nterm2 + nterm3);
        RealT epsilon = (eCombined.R + eCombined.I) * (RealT)0.5;
        RealT alpha = (RealT)2.302585092994046 * epsilon * tex.concentration * (RealT)1e-4;
        RealT k = alpha * l / ((RealT)4.0 * GPU_PI);
        return Complex{n, k};
    }
    case PT_REFR_SILVER:
        return evalTableRefr(lambda, scene.agEta, (RealT)1.0, scene.agCount);
    case PT_REFR_GOLD:
        return evalTableRefr(lambda, scene.auEta, (RealT)10.0, scene.auCount);
    case PT_REFR_COPPER:
        return evalTableRefr(lambda, scene.cuEta, (RealT)10.0, scene.cuCount);
    case PT_REFR_IRON:
        return evalTableRefr(lambda, scene.feEta, (RealT)10.0, scene.feCount);
    case PT_REFR_GLASS:
        return evalTableRefr(lambda, scene.glassEta, (RealT)10.0, scene.glassCount);
    default:
        return evalCustomComplexLut(scene.customLuts, tex.refrLutOffset, lambda);
    }
}
__device__ __forceinline__ RealT evalBaseColor(const Scene &scene, const Texture &tex,
                                                 RealT lambda) {
    switch (tex.baseKind) {
    case PT_BASE_WHITE:
        return (RealT)0.8;
    case PT_BASE_BLACK:
        return (RealT)0.0;
    case PT_BASE_RED:
        return (RealT)0.05 +
               (RealT)0.75 / ((RealT)1.0 + g_exp((RealT)(-0.06) * (lambda - (RealT)650.0)));
    default:
        return evalCustomRealLut(scene.customLuts, tex.baseLutOffset, lambda);
    }
}
__device__ __forceinline__ RealT evalSigmaS(const Scene &scene, const Texture &tex,
                                              RealT lambda) {
    switch (tex.sigmaKind) {
    case PT_SIGMA_MARBLE:
        return (RealT)0.2;
    case PT_SIGMA_PINK_MARBLE:
        if (lambda < (RealT)470.0) return (RealT)0.21;
        if (lambda < (RealT)530.0) {
            return g_lerp((RealT)0.21, (RealT)0.22, (lambda - (RealT)470.0) / (RealT)60.0);
        }
        if (lambda < (RealT)650.0) {
            return g_lerp((RealT)0.22, (RealT)0.20, (lambda - (RealT)530.0) / (RealT)120.0);
        }
        return (RealT)0.20;
    case PT_SIGMA_AEROGEL: {
        RealT r = (RealT)550.0 / lambda;
        RealT r2 = r * r;
        return (RealT)4e-3 * r2 * r2;
    }
    default:
        return evalCustomRealLut(scene.customLuts, tex.sigmaLutOffset, lambda);
    }
}
__device__ __forceinline__ Vec3 samplePhaseDirection(const Texture &tex, Vec3 input,
                                                        Rng &rng) {
    if (tex.phaseKind == PT_PHASE_HG_MARBLE) {
        RealT g = (RealT)0.9;
        RealT u = rng.nextReal();
        RealT v = rng.nextReal();
        RealT theta = (RealT)2.0 * GPU_PI * u;
        RealT g2 = g * g;
        RealT temp = ((RealT)1.0 - g2) / ((RealT)1.0 + g - (RealT)2.0 * g * v);
        RealT cosPhi = ((RealT)1.0 + g2 - temp * temp) / ((RealT)2.0 * g);
        RealT sinPhi = g_sqrt(g_max((RealT)1.0 - cosPhi * cosPhi, (RealT)0.0));
        Vec3 local{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, cosPhi};
        return g_toWorld(local, input);
    }
    RealT v = (RealT)2.0 - (RealT)4.0 * rng.nextReal();
    RealT t = g_cbrt(v + g_sqrt(v * v + (RealT)1.0));
    RealT cosPhi = t - ((RealT)1.0 / t);
    RealT sinPhi = g_sqrt(g_max((RealT)1.0 - cosPhi * cosPhi, (RealT)0.0));
    RealT theta = (RealT)2.0 * GPU_PI * rng.nextReal();
    Vec3 local{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, cosPhi};
    return g_toWorld(local, input);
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
__device__ __forceinline__ RealT evalLightIntensity(const Scene &scene, int lightIdx,
                                                      RealT wavelength) {
    const Light ls = scene.lights[lightIdx];
    switch (ls.lightKind) {
    case PT_LIGHT_TUNGSTEN:
        return (RealT)(devBlackbody((double)wavelength, 2800.0) / 215561768139.854309);
    case PT_LIGHT_SUNLIGHT:
        return (RealT)(devBlackbody((double)wavelength, 5500.0) / 20481294390815.578125);
    case PT_LIGHT_WHITE:
        return (RealT)(devBlackbody((double)wavelength, 6500.0) / devBlackbody(555.0, 6500.0));
    default:
        return evalCustomRealLut(scene.customLuts, ls.lutOffset, wavelength);
    }
}
__device__ __forceinline__ ColorXYZ devWavelengthToXYZ(const Scene &scene,
                                                          RealT wavelength) {
    if (scene.xyzTable == nullptr || scene.xyzCount <= 0) return ColorXYZ{0, 0, 0};
    if (wavelength < (RealT)390.0 || wavelength > (RealT)(390.0 + 5.0 * 89.0)) {
        return ColorXYZ{0, 0, 0};
    }
    int slot = (int)((wavelength - (RealT)390.0) / (RealT)5.0);
    int lastIdx = scene.xyzCount - 1;
    if (slot < 0) return ColorXYZ{0, 0, 0};
    if (slot >= lastIdx) return scene.xyzTable[lastIdx];
    RealT l1 = (RealT)390.0 + (RealT)5.0 * (RealT)slot;
    RealT l2 = l1 + (RealT)5.0;
    const ColorXYZ c1 = scene.xyzTable[slot];
    const ColorXYZ c2 = scene.xyzTable[slot + 1];
    return ColorXYZ{g_lerpInterval(l1, l2, wavelength, c1.X, c2.X),
                       g_lerpInterval(l1, l2, wavelength, c1.Y, c2.Y),
                       g_lerpInterval(l1, l2, wavelength, c1.Z, c2.Z)};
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
__device__ __forceinline__ RealT safeInv1(RealT v) {
    if (g_abs(v) > (RealT)1e-20) return (RealT)1.0 / v;
    return v >= (RealT)0.0 ? (RealT)1e20 : (RealT)-1e20;
}
__device__ __forceinline__ Vec3 safeInvDir(Vec3 d) {
    return Vec3{safeInv1(d.x), safeInv1(d.y), safeInv1(d.z)};
}
__device__ __forceinline__ bool intersectAABB(Vec3 bmin, Vec3 bmax, Vec3 orig,
                                              Vec3 invDir, RealT maxT, RealT &tminOut) {
    RealT t0x = (bmin.x - orig.x) * invDir.x;
    RealT t1x = (bmax.x - orig.x) * invDir.x;
    RealT tmin = g_min(t0x, t1x);
    RealT tmax = g_max(t0x, t1x);
    RealT t0y = (bmin.y - orig.y) * invDir.y;
    RealT t1y = (bmax.y - orig.y) * invDir.y;
    tmin = g_max(tmin, g_min(t0y, t1y));
    tmax = g_min(tmax, g_max(t0y, t1y));
    RealT t0z = (bmin.z - orig.z) * invDir.z;
    RealT t1z = (bmax.z - orig.z) * invDir.z;
    tmin = g_max(tmin, g_min(t0z, t1z));
    tmax = g_min(tmax, g_max(t0z, t1z));
    tminOut = tmin;
    return tmax >= g_max((RealT)0.0, tmin) && tmin < maxT;
}
__device__ __forceinline__ bool intersectSphereGeom(Vec3 center, RealT radius,
                                                    const Ray &ray, RealT maxT,
                                                    RealT &tOut, Vec3 &nOut) {
    Vec3 W = v3Sub(ray.start, center);
    RealT a = v3Dot(ray.direction, ray.direction);
    if (a <= GPU_EPS) return false;
    RealT h = v3Dot(ray.direction, W);
    RealT c = v3Dot(W, W) - radius * radius;
    RealT disc = h * h - a * c;
    if (disc < (RealT)0.0) return false;
    RealT sqrtDisc = g_sqrt(disc);
    RealT t1, t2;
    if (h == (RealT)0.0 && c == (RealT)0.0) {
        return false;
    }
    RealT q = (h >= (RealT)0.0) ? (-h - sqrtDisc) : (-h + sqrtDisc);
    RealT r1 = q / a;
    RealT r2 = (q != (RealT)0.0) ? (c / q) : GPU_INF;
    t1 = g_min(r1, r2);
    t2 = g_max(r1, r2);
    RealT t = (t1 > GPU_T_EPS) ? t1 : t2;
    if (t <= GPU_T_EPS || t > maxT) return false;
    Vec3 p = v3Add(ray.start, v3Mul(t, ray.direction));
    tOut = t;
    nOut = v3Unit(v3Sub(p, center));
    return true;
}
__device__ __forceinline__ bool rayXsegmentIntersection(Vec2 O, Vec2 A, Vec2 B) {
    if ((O.y < A.y) == (O.y < B.y)) return false;
    RealT xplust = g_lerpInterval(A.y, B.y, O.y, A.x, B.x);
    return (xplust - O.x) >= (RealT)0.0;
}
__device__ __forceinline__ bool intersectPrim(const Scene &scene, const Prim &prim,
                                              const Ray &ray, RealT maxT, RealT &tOut,
                                              Vec3 &nOut) {
    if (prim.type == PRIM_TRIANGLE) {
        Vec3 A = v3Sub(prim.b, prim.a);
        Vec3 B = v3Sub(prim.c, prim.a);
        Vec3 D = ray.direction;
        Vec3 pvec = v3Cross(D, B);
        RealT det = v3Dot(A, pvec);
        if (g_abs(det) < GPU_EPS) return false;
        RealT invDet = (RealT)1.0 / det;
        Vec3 W = v3Sub(ray.start, prim.a);
        RealT u = v3Dot(W, pvec) * invDet;
        if (u < (RealT)0.0 || u > (RealT)1.0) return false;
        Vec3 qvec = v3Cross(W, A);
        RealT v = v3Dot(D, qvec) * invDet;
        if (v < (RealT)0.0 || u + v > (RealT)1.0) return false;
        RealT t = v3Dot(B, qvec) * invDet;
        if (t <= GPU_T_EPS || t > maxT) return false;
        tOut = t;
        nOut = prim.normal;
        return true;
    } else if (prim.type == PRIM_SPHERE) {
        return intersectSphereGeom(prim.a, prim.b.x, ray, maxT, tOut, nOut);
    } else if (prim.type == PRIM_CONVEX_POLYGON) {
        if (prim.vertCount < 3 || scene.polyVerts3D == nullptr) return false;
        Vec3 N = prim.normal;
        RealT NdotD = v3Dot(N, ray.direction);
        if (g_abs(NdotD) < GPU_EPS) return false;
        Vec3 v0 = scene.polyVerts3D[prim.vertOffset];
        RealT t = (v3Dot(N, v0) - v3Dot(N, ray.start)) / NdotD;
        if (t <= GPU_T_EPS || t > maxT) return false;
        Vec3 P = v3Add(ray.start, v3Mul(t, ray.direction));
        const int vCount = prim.vertCount;
#pragma unroll 1
        for (int i = 0; i < vCount; i++) {
            Vec3 p1 = scene.polyVerts3D[prim.vertOffset + i];
            Vec3 p2 = scene.polyVerts3D[prim.vertOffset + ((i + 1 == vCount) ? 0 : i + 1)];
            Vec3 E = v3Sub(P, p1);
            Vec3 E1 = v3Sub(p2, p1);
            if (v3Dot(v3Cross(E1, E), N) < (RealT)0.0) return false;
        }
        tOut = t;
        nOut = N;
        return true;
    } else {
        if (prim.vertCount < 3 || scene.polyVerts2D == nullptr) return false;
        Vec3 N = prim.normal;
        RealT NdotD = v3Dot(N, ray.direction);
        if (g_abs(NdotD) < GPU_EPS) return false;
        RealT t = (v3Dot(N, prim.a) - v3Dot(N, ray.start)) / NdotD;
        if (t <= GPU_T_EPS || t > maxT) return false;
        Vec3 collidePoint = v3Add(ray.start, v3Mul(t, ray.direction));
        Vec3 disp = v3Sub(collidePoint, prim.a);
        Vec2 P{v3Dot(disp, prim.b), v3Dot(disp, prim.c)};
        int hits = 0;
        const int vCount = prim.vertCount;
#pragma unroll 1
        for (int i = 0; i < vCount; i++) {
            Vec2 p1 = scene.polyVerts2D[prim.vertOffset + i];
            Vec2 p2 = scene.polyVerts2D[prim.vertOffset + ((i + 1 == vCount) ? 0 : i + 1)];
            if (rayXsegmentIntersection(P, p1, p2)) hits++;
        }
        if ((hits & 1) == 0) return false;
        tOut = t;
        nOut = N;
        return true;
    }
}
__device__ __forceinline__ void intersectObjectBlas(const Scene &scene, int objIdx,
                                                    const Ray &ray, Vec3 invDir,
                                                    RealT &bestT, Hit &bestHit) {
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return;
    int stack[32];
    int sp = 0;
    stack[sp++] = root;
    while (sp > 0) {
        const BvhNode node = scene.blasNodes[stack[--sp]];
        RealT nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, bestT, nodeTmin)) continue;
        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                RealT t;
                Vec3 n;
                if (intersectPrim(scene, scene.prims[node.primOffset + i], ray, bestT, t, n)) {
                    if (t <= bestT) {
                        bestT = t;
                        bestHit.collide = true;
                        bestHit.distance = t;
                        bestHit.normal = n;
                        bestHit.objIdx = objIdx;
                    }
                }
            }
        } else {
            RealT tL, tR;
            const BvhNode nL = scene.blasNodes[node.left];
            const BvhNode nR = scene.blasNodes[node.right];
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
}
__device__ __forceinline__ bool anyHitObjectBlas(const Scene &scene, int objIdx,
                                                 const Ray &ray, Vec3 invDir, RealT maxT) {
    int root = scene.objects[objIdx].blasRoot;
    if (root < 0) return false;
    int stack[32];
    int sp = 0;
    stack[sp++] = root;
    while (sp > 0) {
        const BvhNode node = scene.blasNodes[stack[--sp]];
        RealT nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, maxT, nodeTmin)) continue;
        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                RealT t;
                Vec3 n;
                if (intersectPrim(scene, scene.prims[node.primOffset + i], ray, maxT, t, n)) {
                    return true;
                }
            }
        } else if (sp + 2 <= 32) {
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }
    return false;
}
__device__ __forceinline__ Hit intersectSceneObjects(const Scene &scene,
                                                        const Ray &ray) {
    Hit best{false, GPU_INF, Vec3{0, 0, 0}, -1};
    if (scene.tlasRoot < 0) return best;
    Vec3 invDir = safeInvDir(ray.direction);
    RealT bestT = GPU_INF;
    int stack[32];
    int sp = 0;
    stack[sp++] = scene.tlasRoot;
    while (sp > 0) {
        const BvhNode node = scene.tlasNodes[stack[--sp]];
        RealT nodeTmin;
        if (!intersectAABB(node.bmin, node.bmax, ray.start, invDir, bestT, nodeTmin)) continue;
        if (node.primCount > 0) {
#pragma unroll 1
            for (int i = 0; i < node.primCount; i++) {
                int objIdx = scene.tlasObjIndices[node.primOffset + i];
                intersectObjectBlas(scene, objIdx, ray, invDir, bestT, best);
            }
        } else {
            RealT tL, tR;
            const BvhNode nL = scene.tlasNodes[node.left];
            const BvhNode nR = scene.tlasNodes[node.right];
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
}
__device__ __forceinline__ LightHit intersectSceneLights(const Scene &scene,
                                                            const Ray &ray) {
    LightHit best{false, GPU_INF, Vec3{0, 0, 0}, -1};
    const int nLights = scene.itemCount;
    const Light *lights = scene.lights;
    if (nLights <= 0 || lights == nullptr) return best;
#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        Light ls = lights[i];
        RealT t;
        Vec3 n;
        if (intersectSphereGeom(ls.center, ls.radius, ray, best.distance, t, n)) {
            if (t <= best.distance) {
                best.collide = true;
                best.distance = t;
                best.normal = n;
                best.lightIdx = i;
            }
        }
    }
    return best;
}
__device__ __forceinline__ bool visibilityTest(const Scene &scene, const Ray &shadowRay,
                                               RealT distance, int targetLightIdx) {
    RealT maxT = distance - GPU_T_EPS;
    if (maxT <= GPU_T_EPS) return true;
    if (scene.tlasRoot >= 0) {
        Vec3 invDir = safeInvDir(shadowRay.direction);
        int stack[32];
        int sp = 0;
        stack[sp++] = scene.tlasRoot;
        while (sp > 0) {
            const BvhNode node = scene.tlasNodes[stack[--sp]];
            RealT nodeTmin;
            if (!intersectAABB(node.bmin, node.bmax, shadowRay.start, invDir, maxT, nodeTmin)) {
                continue;
            }
            if (node.primCount > 0) {
#pragma unroll 1
                for (int i = 0; i < node.primCount; i++) {
                    int objIdx = scene.tlasObjIndices[node.primOffset + i];
                    if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;
                }
            } else if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }
        }
    }
    const int nLights = scene.itemCount;
    const Light *lights = scene.lights;
#pragma unroll 1
    for (int i = 0; i < nLights; i++) {
        if (i == targetLightIdx) continue;
        Light ls = lights[i];
        RealT t;
        Vec3 n;
        if (intersectSphereGeom(ls.center, ls.radius, shadowRay, maxT, t, n)) {
            return false;
        }
    }
    return true;
}
__device__ __forceinline__ Vec3 fixedNextStart(Vec3 curPoint, Vec3 N, bool transmission) {
    return v3Add(curPoint, v3Mul(transmission ? -GPU_MOVE_EPS : GPU_MOVE_EPS, N));
}
__device__ __forceinline__ Ray makeRay(Vec3 start, Vec3 dir, RealT wavelength) {
    return Ray{start, v3Unit(dir), wavelength};
}
__device__ __forceinline__ Vec3 sampleGGX(Rng &rng, RealT alpha) {
    RealT u1 = rng.nextReal();
    RealT u2 = rng.nextReal();
    RealT theta = (RealT)2.0 * GPU_PI * u1;
    RealT cosPhi = g_sqrt(((RealT)1.0 - u2) / ((RealT)1.0 + (alpha * alpha - (RealT)1.0) * u2));
    RealT sinPhi = g_sqrt(g_max((RealT)0.0, (RealT)1.0 - cosPhi * cosPhi));
    return Vec3{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, cosPhi};
}
__device__ __forceinline__ Vec3 sampleCosine(Rng &rng) {
    RealT u1 = rng.nextReal();
    RealT u2 = rng.nextReal();
    RealT sinPhi = g_sqrt(g_max((RealT)0.0, (RealT)1.0 - u1));
    RealT theta = (RealT)2.0 * GPU_PI * u2;
    return Vec3{g_cos(theta) * sinPhi, g_sin(theta) * sinPhi, g_sqrt(u1)};
}
__device__ __forceinline__ Vec3 getRefractionDirection(RealT n1R, RealT n2R, RealT cosTheta1,
                                                          Vec3 I, Vec3 N) {
    RealT eta = n1R / n2R;
    RealT eta2 = eta * eta;
    RealT sin2Theta1 = g_max((RealT)1.0 - cosTheta1 * cosTheta1, (RealT)0.0);
    RealT coeff = eta * cosTheta1 - g_sqrt(g_max((RealT)0.0, (RealT)1.0 - eta2 * sin2Theta1));
    return v3Add(v3Mul(eta, I), v3Mul(coeff, N));
}
__device__ __forceinline__ RealT getGeometryTermDenom(RealT NdotL, RealT NdotV, RealT alpha) {
    RealT alpha2 = alpha * alpha;
    RealT NdotV2 = NdotV * NdotV;
    RealT NdotL2 = NdotL * NdotL;
    return NdotL * g_sqrt(alpha2 + ((RealT)1.0 - alpha2) * NdotV2) +
           NdotV * g_sqrt(alpha2 + ((RealT)1.0 - alpha2) * NdotL2);
}
__device__ __forceinline__ RealT getGeometryTerm(RealT NdotV, RealT NdotL, RealT alpha) {
    RealT absNdotV = g_abs(NdotV);
    RealT absNdotL = g_abs(NdotL);
    return (RealT)2.0 * absNdotV * absNdotL / getGeometryTermDenom(absNdotL, absNdotV, alpha);
}
__device__ __forceinline__ RealT getFresnelTerm(Complex n1, Complex n2, RealT cosTheta) {
    RealT cosThetaForF;
    if (n1.R > n2.R) {
        RealT n1R2 = n1.R * n1.R;
        RealT n2R2 = n2.R * n2.R;
        RealT sin2Theta = g_max((RealT)0.0, (RealT)1.0 - cosTheta * cosTheta);
        if (n1R2 * sin2Theta >= n2R2) {
            return (RealT)1.0;
        }
        RealT sin2Theta2 = (n1R2 / n2R2) * sin2Theta;
        cosThetaForF = g_sqrt(g_max((RealT)0.0, (RealT)1.0 - sin2Theta2));
    } else {
        cosThetaForF = cosTheta;
    }
    Complex num = gcSub(n1, n2);
    Complex den = gcAdd(n1, n2);
    RealT F0 = gcMod2(gcDiv(num, den));
    RealT y = (RealT)1.0 - cosThetaForF;
    RealT y2 = y * y;
    RealT y5 = y2 * y2 * y;
    return F0 + ((RealT)1.0 - F0) * y5;
}
__device__ __forceinline__ Bounce sampleBRDF(Vec3 m, Vec3 v, Vec3 N, RealT alpha,
                                                 RealT F, Vec3 collidePoint,
                                                 const Ray &curRay) {
    Vec3 l = v3Sub(v3Mul((RealT)2.0 * v3Dot(v, m), m), v);
    RealT NdotV = v3Dot(N, v);
    RealT NdotL = v3Dot(N, l);
    RealT NdotM = v3Dot(N, m);
    RealT MdotV = v3Dot(m, v);
    if (NdotV <= GPU_EPS || NdotL <= GPU_EPS || NdotM <= GPU_EPS) {
        return nextSimFail();
    }
    RealT denom = getGeometryTermDenom(NdotL, NdotV, alpha);
    RealT scalingFactor = F * ((RealT)2.0 * NdotL * MdotV) / (denom * NdotM);
    Vec3 nxtStart = fixedNextStart(collidePoint, N, false);
    return nextSimStep(scalingFactor, makeRay(nxtStart, l, curRay.wavelength));
}
__device__ __forceinline__ Bounce sampleSpecular(Vec3 N, Vec3 v, RealT F,
                                                     Vec3 collidePoint, const Ray &curRay) {
    Vec3 l = v3Sub(v3Mul((RealT)2.0 * v3Dot(v, N), N), v);
    Vec3 nxtStart = fixedNextStart(collidePoint, N, false);
    return nextSimStep(F, makeRay(nxtStart, l, curRay.wavelength));
}
__device__ __forceinline__ Bounce sampleBTDF(Vec3 N, Vec3 v, Vec3 m, RealT alpha,
                                                 RealT F, Vec3 collidePoint, const Ray &ray,
                                                 Complex n1, Complex n2) {
    RealT n1R = n1.R;
    RealT n2R = n2.R;
    if (g_abs(n1R - n2R) < GPU_EPS) {
        Vec3 nxtStart = fixedNextStart(collidePoint, N, true);
        return nextSimStep((RealT)1.0, makeRay(nxtStart, ray.direction, ray.wavelength));
    }
    RealT cosTheta1 = v3Dot(m, v);
    Vec3 l = getRefractionDirection(n1R, n2R, cosTheta1, ray.direction, m);
    RealT NdotL = v3Dot(N, l);
    RealT NdotV = v3Dot(N, v);
    RealT NdotM = v3Dot(N, m);
    if (NdotL >= -GPU_EPS || NdotV <= GPU_EPS || NdotM <= GPU_EPS) {
        return nextSimFail();
    }
    RealT MdotL = v3Dot(m, l);
    RealT MdotV = v3Dot(m, v);
    if (MdotL * MdotV >= -GPU_EPS) {
        return nextSimFail();
    }
    RealT absNdotL = g_abs(NdotL);
    RealT absMdotV = g_abs(MdotV);
    RealT GTermDenom = getGeometryTermDenom(absNdotL, NdotV, alpha);
    RealT GTerm = ((RealT)2.0 * NdotV * absNdotL) / GTermDenom;
    RealT eta = n1R / n2R;
    RealT scalingFactor = ((RealT)1.0 - F) * eta * eta * (absMdotV * GTerm) / (NdotV * NdotM);
    Vec3 nxtStart = fixedNextStart(collidePoint, N, true);
    return nextSimStep(scalingFactor, makeRay(nxtStart, l, ray.wavelength));
}
__device__ __forceinline__ Bounce sampleRefraction(Vec3 N, Vec3 v, Vec3 collidePoint,
                                                       const Ray &ray, Complex n1,
                                                       Complex n2) {
    RealT n1R = n1.R;
    RealT n2R = n2.R;
    RealT cosTheta1 = v3Dot(v, N);
    Vec3 l = getRefractionDirection(n1R, n2R, cosTheta1, ray.direction, N);
    Vec3 nxtStart = fixedNextStart(collidePoint, N, true);
    RealT eta = n1R / n2R;
    return nextSimStep(eta * eta, makeRay(nxtStart, l, ray.wavelength));
}
__device__ __forceinline__ Bounce sampleDiffusion(const Scene &scene, Rng &rng,
                                                      Vec3 N, RealT F, const Ray &ray,
                                                      Vec3 collidePoint,
                                                      const Texture &insideTex) {
    Vec3 local = sampleCosine(rng);
    Vec3 nxtDir = g_toWorld(local, N);
    Vec3 nxtStart = fixedNextStart(collidePoint, N, false);
    RealT baseColor = evalBaseColor(scene, insideTex, ray.wavelength);
    RealT scalingFactor = baseColor * ((RealT)1.0 - F);
    return nextSimStep(scalingFactor, makeRay(nxtStart, nxtDir, ray.wavelength));
}
__device__ __forceinline__ Bounce sampleSSS(const Scene &scene, int objIdx,
                                                const Texture &scatterTex, Complex n2,
                                                Rng &rng, const Ray &curRay) {
    static constexpr int SSS_MAX_STEPS = 10000000;
    RealT lambda = curRay.wavelength;
    RealT sigmaS = evalSigmaS(scene, scatterTex, lambda);
    RealT k = n2.I;
    RealT sigmaA = ((RealT)4.0 * GPU_PI * k / lambda) * (RealT)1e5;
    RealT sigmaT = sigmaA + sigmaS;
    RealT albedo = (sigmaT > GPU_EPS) ? (sigmaS / sigmaT) : (RealT)1.0;
    Ray ray = curRay;
    RealT scalingFactor = (RealT)1.0;
    for (int i = 0; i < SSS_MAX_STEPS; i++) {
        Hit hit{false, GPU_INF, Vec3{0, 0, 0}, -1};
        RealT bestT = GPU_INF;
        Vec3 invDir = safeInvDir(ray.direction);
        intersectObjectBlas(scene, objIdx, ray, invDir, bestT, hit);
        RealT boundaryDistance = hit.collide ? hit.distance : GPU_INF;
        RealT xi = g_max(GPU_EPS, rng.nextReal());
        RealT walkDistance = (sigmaT < GPU_EPS) ? GPU_INF : (-g_log(xi) / sigmaT);
        if (walkDistance >= boundaryDistance) {
            RealT step = (boundaryDistance > GPU_SSS_BACKSTEP)
                               ? (boundaryDistance - GPU_SSS_BACKSTEP)
                               : (RealT)0.0;
            ray.start = v3Add(ray.start, v3Mul(step, ray.direction));
            return nextSimStep(scalingFactor, ray);
        }
        RealT q = (i > 10) ? g_min(albedo, (RealT)0.99) : albedo;
        if (rng.nextReal() > q) {
            return nextSimFail();
        }
        scalingFactor *= (albedo / q);
        Vec3 nxtDir = samplePhaseDirection(scatterTex, ray.direction, rng);
        Vec3 nxtStart = v3Add(ray.start, v3Mul(walkDistance, ray.direction));
        ray = makeRay(nxtStart, nxtDir, lambda);
    }
    return nextSimFail();
}
__device__ __forceinline__ Bounce sampleBSDF(const Scene &scene, const Hit &hit,
                                                 RealT &extinctionFactor, const Ray &ray,
                                                 Rng &rng) {
    const Material iface = scene.interfaces[scene.objects[hit.objIdx].ifaceIdx];
    const Texture inTex = scene.textures[iface.inTexIdx];
    Vec3 d = ray.direction;
    Vec3 collidePoint = v3Add(ray.start, v3Mul(hit.distance, d));
    Vec3 N = hit.normal;
    bool hitFromInside = v3Dot(N, d) > (RealT)0.0;
    const Texture curTex = scene.textures[hitFromInside ? iface.inTexIdx : iface.outTexIdx];
    const Texture nxtTex = scene.textures[hitFromInside ? iface.outTexIdx : iface.inTexIdx];
    if (hitFromInside) N = v3Neg(N);
    Complex n1 = evalRefractiveIndex(scene, curTex, ray.wavelength);
    Complex n2 = evalRefractiveIndex(scene, nxtTex, ray.wavelength);
    bool isCurrentHalfTransparent = texIsHalfTransparent(curTex);
    bool isNextHalfTransparent = texIsHalfTransparent(nxtTex);
    bool isNextFullyTransparent = texIsFullyTransparent(nxtTex);
    bool isNextMetallic = texIsMetallic(nxtTex);
    Vec3 v = v3Neg(d);
    RealT roughness = iface.roughness;
    RealT alpha = roughness * roughness;
    Vec3 m = (roughness >= GPU_EPS) ? g_toWorld(sampleGGX(rng, alpha), N) : N;
    RealT VdotM = v3Dot(v, m);
    if (VdotM <= (RealT)0.0) return nextSimFail();
    RealT F = getFresnelTerm(n1, n2, VdotM);
    RealT scalingFactor = (RealT)1.0;
    Bounce nxt{};
    bool isSpecularBounce = false;
    if (isNextMetallic || rng.nextReal() <= F) {
        if (F < GPU_EPS) return nextSimFail();
        if (alpha < GPU_EPS) {
            isSpecularBounce = true;
            nxt = sampleSpecular(N, v, F, collidePoint, ray);
        } else {
            nxt = sampleBRDF(m, v, N, alpha, F, collidePoint, ray);
        }
        scalingFactor *= nxt.scalingFactor;
        if (!isNextMetallic) scalingFactor /= F;
    } else {
        if ((RealT)1.0 - F < GPU_EPS) return nextSimFail();
        if (isNextFullyTransparent || isNextHalfTransparent) {
            if (alpha < GPU_EPS) {
                isSpecularBounce = true;
                nxt = sampleRefraction(N, v, collidePoint, ray, n1, n2);
            } else {
                nxt = sampleBTDF(N, v, m, alpha, F, collidePoint, ray, n1, n2);
            }
            scalingFactor *= nxt.scalingFactor / ((RealT)1.0 - F);
        } else {
            nxt = sampleDiffusion(scene, rng, N, F, ray, collidePoint, inTex);
            scalingFactor *= nxt.scalingFactor / ((RealT)1.0 - F);
        }
    }
    if (nxt.scalingFactor == (RealT)0.0) return nextSimFail();
    bool transmission = v3Dot(N, nxt.nxtRay.direction) < (RealT)0.0;
    Complex IOR = transmission ? n2 : n1;
    extinctionFactor = (RealT)4.0 * GPU_PI * IOR.I / ray.wavelength * (RealT)1e5;
    bool halfTransparent = transmission ? isNextHalfTransparent : isCurrentHalfTransparent;
    if (halfTransparent) {
        const Texture scatterTex = transmission ? nxtTex : curTex;
        nxt = sampleSSS(scene, hit.objIdx, scatterTex, IOR, rng, nxt.nxtRay);
        if (nxt.scalingFactor == (RealT)0.0) return nextSimFail();
        scalingFactor *= nxt.scalingFactor;
    }
    Bounce out;
    out.scalingFactor = scalingFactor;
    out.nxtRay = nxt.nxtRay;
    out.n1 = n1;
    out.n2 = n2;
    out.l = nxt.nxtRay.direction;
    out.v = v;
    out.N = N;
    out.collidePoint = collidePoint;
    out.isSpecularBounce = isSpecularBounce;
    return out;
}
__device__ __forceinline__ RealT getNormalDistributionTerm(RealT NdotM, RealT alpha) {
    alpha = g_max(alpha, GPU_EPS);
    RealT alpha2 = alpha * alpha;
    RealT NdotM2 = NdotM * NdotM;
    RealT denomPart = NdotM2 * (alpha2 - (RealT)1.0) + (RealT)1.0;
    return alpha2 / (GPU_PI * denomPart * denomPart);
}
__device__ __forceinline__ int distinguishReflectionOrRefraction(Vec3 l, Vec3 v, Vec3 N) {
    RealT NdotL = v3Dot(N, l);
    RealT NdotV = v3Dot(N, v);
    RealT prod = NdotL * NdotV;
    if (prod > GPU_EPS) return 1;
    if (prod < -GPU_EPS) return 2;
    return 0;
}
__device__ __forceinline__ RealT evalBSDF(const Scene &scene, Complex n1, Complex n2,
                                            Vec3 l, Vec3 v, Vec3 N, RealT alpha,
                                            int objIdx, RealT lambda, bool transmission) {
    if (g_abs(n1.R - n2.R) < GPU_EPS) return (RealT)0.0;
    const Material iface = scene.interfaces[scene.objects[objIdx].ifaceIdx];
    const Texture inTex = scene.textures[iface.inTexIdx];
    bool metallic = texIsMetallic(inTex);
    bool transparent = texIsTransparent(inTex);
    if (v3Dot(N, l) < (RealT)0.0) N = v3Neg(N);
    RealT NdotL = v3Dot(N, l);
    RealT NdotV = v3Dot(N, v);
    Vec3 m;
    RealT NdotM, MdotL, MdotV;
    if (!transmission) {
        if (NdotL * NdotV <= GPU_EPS) return (RealT)0.0;
        m = v3Unit(v3Add(l, v));
        NdotM = v3Dot(N, m);
        MdotL = v3Dot(m, l);
        MdotV = v3Dot(m, v);
        if (MdotL * MdotV <= GPU_EPS || NdotM <= GPU_EPS) return (RealT)0.0;
    } else {
        if (NdotL * NdotV >= -GPU_EPS) return (RealT)0.0;
        m = v3Unit(v3Add(v3Mul(n1.R, v), v3Mul(n2.R, l)));
        if (v3Dot(N, m) < (RealT)0.0) m = v3Neg(m);
        NdotM = v3Dot(N, m);
        MdotL = v3Dot(m, l);
        MdotV = v3Dot(m, v);
        if (MdotL * MdotV >= -GPU_EPS || NdotM <= GPU_EPS) return (RealT)0.0;
    }
    RealT F = getFresnelTerm(n1, n2, g_abs(MdotV));
    RealT G = getGeometryTerm(NdotV, NdotL, alpha);
    RealT D = getNormalDistributionTerm(NdotM, alpha);
    if (transmission) {
        RealT firstTerm = g_abs(MdotL * MdotV / (NdotL * NdotV));
        RealT secondTermDenom = n2.R * MdotL + n1.R * MdotV;
        RealT secondTerm =
            (n1.R * n1.R * D * ((RealT)1.0 - F) * G) / (secondTermDenom * secondTermDenom);
        return firstTerm * secondTerm;
    }
    RealT BRDF = D * F * G / g_abs((RealT)4.0 * NdotL * NdotV);
    if (!metallic && !transparent) {
        RealT diffusion = evalBaseColor(scene, inTex, lambda) / GPU_PI;
        return BRDF + diffusion * ((RealT)1.0 - F);
    }
    return BRDF;
}
__device__ __forceinline__ RealT evalPBSDF(const Scene &scene, Complex n1,
                                             Complex n2, int objIdx, Vec3 l, Vec3 v,
                                             Vec3 N) {
    if (g_abs(n1.R - n2.R) < GPU_EPS) return (RealT)0.0;
    int dist = distinguishReflectionOrRefraction(l, v, N);
    if (dist == 0) return (RealT)0.0;
    bool transmission = (dist - 1) != 0;
    const Material iface = scene.interfaces[scene.objects[objIdx].ifaceIdx];
    const Texture inTex = scene.textures[iface.inTexIdx];
    bool transparent = texIsFullyTransparent(inTex) || texIsHalfTransparent(inTex);
    bool metallic = texIsMetallic(inTex);
    Vec3 m;
    if (transmission) {
        if (!transparent) return (RealT)0.0;
        m = v3Unit(v3Add(v3Mul(n1.R, v), v3Mul(n2.R, l)));
    } else {
        m = v3Unit(v3Add(v, l));
    }
    if (v3Dot(N, m) < (RealT)0.0) m = v3Neg(m);
    RealT MdotL = v3Dot(m, l);
    RealT MdotV = v3Dot(m, v);
    RealT NdotM = v3Dot(m, N);
    RealT roughness = iface.roughness;
    RealT alpha = roughness * roughness;
    RealT D = getNormalDistributionTerm(NdotM, alpha);
    RealT F = getFresnelTerm(n1, n2, g_abs(MdotV));
    if (transmission) {
        if (MdotL * MdotV > -GPU_EPS || NdotM < GPU_EPS) return (RealT)0.0;
        RealT nom = ((RealT)1.0 - F) * D * g_abs(NdotM) * n2.R * n2.R * g_abs(MdotL);
        RealT denomPart = n1.R * MdotV + n2.R * MdotL;
        return nom / (denomPart * denomPart);
    } else {
        if (MdotL * MdotV < GPU_EPS || NdotM < GPU_EPS) return (RealT)0.0;
        RealT pdfBranch = metallic ? (RealT)1.0 : F;
        RealT pdfSpecular = (D * g_abs(NdotM)) / ((RealT)4.0 * g_abs(MdotL));
        if (!metallic && !transparent) {
            RealT pdfDiffuse = g_abs(v3Dot(N, l)) / GPU_PI;
            return pdfBranch * pdfSpecular + ((RealT)1.0 - F) * pdfDiffuse;
        }
        return pdfBranch * pdfSpecular;
    }
}
__device__ __forceinline__ RealT sampleNEE(const Scene &scene, Complex n1,
                                             Complex n2, const Hit &hit, Vec3 collidePoint,
                                             Rng &rng, const Ray &ray,
                                             RealT extinctionFactor) {
    if (scene.itemCount <= 0 || scene.lights == nullptr) return (RealT)0.0;
    int lightIdx = (int)rng.nextInt((uint32_t)scene.itemCount);
    const Light src = scene.lights[lightIdx];
    RealT intensity = evalLightIntensity(scene, lightIdx, ray.wavelength);
    RealT u = rng.nextReal();
    RealT rv = rng.nextReal();
    RealT theta = (RealT)2.0 * GPU_PI * u;
    RealT z = (RealT)1.0 - (RealT)2.0 * rv;
    RealT sinPhi = g_sqrt(g_max((RealT)0.0, (RealT)1.0 - z * z));
    Vec3 lightN{sinPhi * g_cos(theta), sinPhi * g_sin(theta), z};
    Vec3 point = v3Add(src.center, v3Mul(src.radius, lightN));
    RealT randomPointPDF = (RealT)1.0 / ((RealT)4.0 * GPU_PI * src.radius * src.radius);
    Vec3 v = v3Neg(ray.direction);
    Vec3 l = v3Unit(v3Sub(point, collidePoint));
    Vec3 N = hit.normal;
    if (v3Dot(N, v) < (RealT)0.0) N = v3Neg(N);
    RealT roughness = scene.interfaces[scene.objects[hit.objIdx].ifaceIdx].roughness;
    RealT alpha = roughness * roughness;
    int dist = distinguishReflectionOrRefraction(l, v, N);
    if (dist == 0) return (RealT)0.0;
    bool transmission = (dist - 1) != 0;
    Vec3 nxtStart = fixedNextStart(collidePoint, N, transmission);
    Vec3 toLight = v3Sub(point, nxtStart);
    RealT distance = v3Len(toLight);
    if (distance < GPU_EPS) return (RealT)0.0;
    l = v3Mul((RealT)1.0 / distance, toLight);
    RealT BSDFTerm =
        evalBSDF(scene, n1, n2, l, v, N, alpha, hit.objIdx, ray.wavelength, transmission);
    if (BSDFTerm <= (RealT)0.0) return (RealT)0.0;
    Ray shadowRay = Ray{nxtStart, l, ray.wavelength};
    if (!visibilityTest(scene, shadowRay, distance, lightIdx)) return (RealT)0.0;
    RealT lightCos = g_abs(v3Dot(lightN, l));
    if (lightCos < GPU_EPS) return (RealT)0.0;
    RealT jacobian = (distance * distance) / lightCos;
    RealT pLightNEE = (randomPointPDF * jacobian) / (RealT)scene.itemCount;
    RealT pLightBSDF = evalPBSDF(scene, n1, n2, hit.objIdx, l, v, N);
    RealT M = g_max(pLightNEE, pLightBSDF);
    if (M <= (RealT)0.0) return (RealT)0.0;
    RealT A = pLightNEE / M;
    RealT B = pLightBSDF / M;
    RealT weightNEE = (A * A) / (A * A + B * B);
    RealT NEEext =
        transmission ? ((RealT)4.0 * GPU_PI * n2.I / ray.wavelength * (RealT)1e5)
                     : extinctionFactor;
    RealT beers = g_exp(-NEEext * distance);
    return weightNEE * beers * intensity * BSDFTerm / pLightNEE * g_abs(v3Dot(N, l));
}
__device__ __forceinline__ RealT evalPNEE(const Scene &scene, const Ray &shadowRay,
                                            const LightHit &lightHit) {
    if (lightHit.lightIdx < 0 || scene.itemCount <= 0 || scene.lights == nullptr) {
        return (RealT)0.0;
    }
    const Light src = scene.lights[lightHit.lightIdx];
    RealT distance = lightHit.distance;
    Vec3 collidePoint = v3Add(shadowRay.start, v3Mul(distance, shadowRay.direction));
    Vec3 lightN = v3Unit(v3Sub(collidePoint, src.center));
    RealT cosineTerm = g_abs(v3Dot(lightN, shadowRay.direction));
    if (cosineTerm < GPU_EPS) return (RealT)0.0;
    RealT surfaceTerm = (RealT)1.0 / ((RealT)4.0 * GPU_PI * src.radius * src.radius);
    return ((RealT)1.0 / (RealT)scene.itemCount) * distance * distance * surfaceTerm /
           cosineTerm;
}
__device__ __forceinline__ RealT tracePath(const Scene &scene, const Ray &initRay,
                                             Rng &rng, int maxDepth) {
    RealT intensity = (RealT)0.0;
    RealT throughput = (RealT)1.0;
    RealT extinctionFactor = (RealT)0.0;
    Ray curRay = initRay;
    Complex preN1{}, preN2{};
    int preObjIdx = -1;
    Vec3 preL{}, preV{}, preN{};
    bool isSpecularBounce = true;
    for (int i = 0; i < maxDepth; i++) {
        Hit objHit = intersectSceneObjects(scene, curRay);
        LightHit lightHit = intersectSceneLights(scene, curRay);
        RealT travelingDistance = g_min(lightHit.distance, objHit.distance);
        throughput *= g_exp(-extinctionFactor * travelingDistance);
        if (!objHit.collide && !lightHit.collide) {
            return (RealT)0.0;
        }
        bool collideLightFirst = lightHit.collide && (lightHit.distance <= objHit.distance);
        if (collideLightFirst) {
            RealT sourceIntensity = evalLightIntensity(scene, lightHit.lightIdx, curRay.wavelength);
            if (isSpecularBounce) {
                intensity += throughput * sourceIntensity;
                break;
            }
            RealT pNEE_BSDF = evalPNEE(scene, curRay, lightHit);
            RealT pBSDF_BSDF = evalPBSDF(scene, preN1, preN2, preObjIdx, preL, preV, preN);
            RealT M = g_max(pNEE_BSDF, pBSDF_BSDF);
            RealT weightBSDF = (RealT)0.0;
            if (M > (RealT)0.0) {
                RealT AM = pBSDF_BSDF / M;
                RealT BM = pNEE_BSDF / M;
                weightBSDF = (AM * AM) / (AM * AM + BM * BM);
            }
            intensity += throughput * weightBSDF * sourceIntensity;
            break;
        }
        Bounce bsdfNxt = sampleBSDF(scene, objHit, extinctionFactor, curRay, rng);
        if (bsdfNxt.scalingFactor < GPU_EPS) break;
        isSpecularBounce = bsdfNxt.isSpecularBounce;
        Complex n1 = bsdfNxt.n1;
        Complex n2 = bsdfNxt.n2;
        const Material iface = scene.interfaces[scene.objects[objHit.objIdx].ifaceIdx];
        const Texture inTex = scene.textures[iface.inTexIdx];
        RealT alpha = iface.roughness * iface.roughness;
        bool isPureDelta = (alpha < GPU_EPS) && (texIsFullyTransparent(inTex) ||
                                                 texIsHalfTransparent(inTex) ||
                                                 texIsMetallic(inTex));
        if (!isPureDelta) {
            RealT NEEres = sampleNEE(scene, n1, n2, objHit, bsdfNxt.collidePoint, rng, curRay,
                                       extinctionFactor);
            intensity += throughput * NEEres;
        }
        throughput *= bsdfNxt.scalingFactor;
        curRay = bsdfNxt.nxtRay;
        preN1 = n1;
        preN2 = n2;
        preObjIdx = objHit.objIdx;
        preL = bsdfNxt.l;
        preV = bsdfNxt.v;
        preN = bsdfNxt.N;
        if (i > 3 && !isSpecularBounce) {
            RealT chanceToLive = g_max((RealT)0.05, g_min((RealT)1.0, throughput));
            if (rng.nextReal() > chanceToLive) break;
            throughput /= chanceToLive;
        }
    }
    return intensity;
}
__global__ __launch_bounds__(128) void reproKernel(
    Scene scene, int imgW, int imgH, int maxDepth, uint32_t seed, int sampleOffset,
    int batchSpp, double *accumX, double *accumY, double *accumZ, unsigned long long *counts) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int s = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= imgW || row >= imgH || s >= batchSpp) return;
    int y = imgH - row - 1;
    uint64_t pixelIdx = (uint64_t)row * (uint64_t)imgW + (uint64_t)x;
    uint64_t sampleIdx = (uint64_t)sampleOffset + (uint64_t)s;
    Rng rng;
    rng.seed(seed, pixelIdx, sampleIdx);
    RealT fixedX = (RealT)x + rng.nextReal();
    RealT fixedY = (RealT)y + rng.nextReal();
    constexpr RealT intervalSize = (RealT)400.0;
    RealT lambda = rng.nextReal() * intervalSize + (RealT)390.0;
    RealT cx =
        g_lerpInterval((RealT)0.0, scene.cam.width, fixedX, scene.cam.startX, scene.cam.endX);
    RealT cy =
        g_lerpInterval((RealT)0.0, scene.cam.height, fixedY, scene.cam.startY, scene.cam.endY);
    Vec3 dir = v3Sub(Vec3{cx, cy, scene.cam.z}, scene.cam.start);
    Ray initRay = makeRay(scene.cam.start, dir, lambda);
    RealT intensityResult = tracePath(scene, initRay, rng, maxDepth);
    if (!isfinite(intensityResult)) return;
    intensityResult = g_min(intensityResult, (RealT)1e7);
    ColorXYZ xyz = devWavelengthToXYZ(scene, lambda);
    RealT scale = intensityResult * intervalSize;
    atomicAdd(&accumX[pixelIdx], (double)(scale * xyz.X));
    atomicAdd(&accumY[pixelIdx], (double)(scale * xyz.Y));
    atomicAdd(&accumZ[pixelIdx], (double)(scale * xyz.Z));
    atomicAdd(&counts[pixelIdx], 1ULL);
}
int main() {
    const int W=720,H=480,SPP=64,MAX_DEPTH=32;
    const int NP=W*H;
    Light h_lights[4] = {
        {{0.f,5.f,0.f},1.f,0,0}, {{0.f,-5.f,0.f},1.f,1,0},
        {{5.f,0.f,0.f},0.5f,2,0}, {{-5.f,0.f,0.f},0.3f,3,0},
    };
    ColorXYZ h_xyz[100] = {};
    for (int i=0;i<100;i++){ h_xyz[i].X=(RealT)i*0.01f; }
    Light* d_lights; ColorXYZ* d_xyz;
    double *d_accumX,*d_accumY,*d_accumZ; unsigned long long* d_counts;
    Prim* d_prims; BvhNode *d_blas,*d_tlas; int* d_tlasObj;
    Object* d_objects; Material* d_interfaces; Texture* d_textures;
    cudaMalloc(&d_lights,4*sizeof(Light));
    cudaMalloc(&d_xyz,100*sizeof(ColorXYZ));
    cudaMalloc(&d_accumX,NP*sizeof(double)); cudaMalloc(&d_accumY,NP*sizeof(double));
    cudaMalloc(&d_accumZ,NP*sizeof(double)); cudaMalloc(&d_counts,NP*sizeof(unsigned long long));
    cudaMalloc(&d_prims,sizeof(Prim)); cudaMalloc(&d_blas,sizeof(BvhNode));
    cudaMalloc(&d_tlas,sizeof(BvhNode)); cudaMalloc(&d_tlasObj,sizeof(int));
    cudaMalloc(&d_objects,sizeof(Object)); cudaMalloc(&d_interfaces,sizeof(Material));
    cudaMalloc(&d_textures,sizeof(Texture));
    cudaMemcpy(d_lights,h_lights,4*sizeof(Light),cudaMemcpyHostToDevice);
    cudaMemcpy(d_xyz,h_xyz,100*sizeof(ColorXYZ),cudaMemcpyHostToDevice);
    cudaMemset(d_accumX,0,NP*sizeof(double)); cudaMemset(d_accumY,0,NP*sizeof(double));
    cudaMemset(d_accumZ,0,NP*sizeof(double)); cudaMemset(d_counts,0,NP*sizeof(unsigned long long));
    Prim h_prim{}; h_prim.type=1; h_prim.a={0,0,0}; h_prim.b={0.5f,0,0};
    cudaMemcpy(d_prims,&h_prim,sizeof(Prim),cudaMemcpyHostToDevice);
    BvhNode h_blas{}; h_blas.bmin={-0.5f,-0.5f,-0.5f}; h_blas.bmax={0.5f,0.5f,0.5f};
    h_blas.left=-1; h_blas.right=-1; h_blas.primCount=1;
    cudaMemcpy(d_blas,&h_blas,sizeof(BvhNode),cudaMemcpyHostToDevice);
    BvhNode h_tlas=h_blas; cudaMemcpy(d_tlas,&h_tlas,sizeof(BvhNode),cudaMemcpyHostToDevice);
    int h_tlasObj[1]={0}; cudaMemcpy(d_tlasObj,h_tlasObj,sizeof(int),cudaMemcpyHostToDevice);
    Object h_obj{}; h_obj.blasRoot=0; h_obj.ifaceIdx=0;
    cudaMemcpy(d_objects,&h_obj,sizeof(Object),cudaMemcpyHostToDevice);
    Material h_iface{}; h_iface.inTexIdx=0; h_iface.outTexIdx=0; h_iface.roughness=0.f;
    cudaMemcpy(d_interfaces,&h_iface,sizeof(Material),cudaMemcpyHostToDevice);
    Texture h_tex{}; h_tex.refrKind=1; h_tex.refrLutOffset=-1; h_tex.baseLutOffset=-1; h_tex.sigmaLutOffset=-1;
    cudaMemcpy(d_textures,&h_tex,sizeof(Texture),cudaMemcpyHostToDevice);
    Scene scene{}; scene.lights=d_lights; scene.itemCount=4; scene.xyzTable=d_xyz; scene.xyzCount=100;
    scene.cam={2.f,2.f,-1.f,1.f,-1.f,1.f,5.f,{0,0,0}}; scene.tlasRoot=0; scene.objects=d_objects;
    scene.interfaces=d_interfaces; scene.textures=d_textures; scene.prims=d_prims; scene.blasNodes=d_blas;
    scene.tlasNodes=d_tlas; scene.tlasObjIndices=d_tlasObj; scene.polyVerts3D=nullptr; scene.polyVerts2D=nullptr;
    scene.customLuts=nullptr; scene.agEta=nullptr; scene.auEta=nullptr; scene.cuEta=nullptr; scene.feEta=nullptr;
    scene.glassEta=nullptr; scene.sapphireEC=nullptr; scene.agCount=0; scene.auCount=0; scene.cuCount=0;
    scene.feCount=0; scene.glassCount=0; scene.sapphireCount=0;
    dim3 block(8,4,4); dim3 grid((W+7)/8,(H+3)/4,(SPP+3)/4);
    reproKernel<<<grid,block>>>(scene,W,H,MAX_DEPTH,42u,0,SPP,d_accumX,d_accumY,d_accumZ,d_counts);
    cudaDeviceSynchronize();
    printf("DONE\n");
    return 0;
}
