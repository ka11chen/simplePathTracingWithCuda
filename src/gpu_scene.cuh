#ifndef GPU_SCENE_CUH
#define GPU_SCENE_CUH

#include "gpu_common.cuh"
#include "scene_internal.h"

static constexpr int GPU_LUT_SAMPLES = 801;
static constexpr GpuReal GPU_LUT_MIN_LAMBDA = (GpuReal)390.0;
static constexpr GpuReal GPU_LUT_MAX_LAMBDA = (GpuReal)790.0;
static constexpr GpuReal GPU_LUT_STEP = (GpuReal)0.5;
static constexpr int GPU_BVH_MAX_DEPTH = 24;

struct alignas(sizeof(GpuReal) * 4) GpuReal4 {
    GpuReal x, y, z, w;
};

enum GpuPrimType {
    GPU_PRIM_TRIANGLE = 0,
    GPU_PRIM_SPHERE = 1,
    GPU_PRIM_POLYGON = 2
};

// 64-byte aligned primitive (in FP32 mode):
// - TRIANGLE: a = v0, b = e1 (v1 - v0), c = e2 (v2 - v0), normal = unit face normal
// - SPHERE:   a = center, b = {radius, radius*radius, 1/radius}
// - POLYGON:  a = p0, b = axisI, c = axisJ, normal = plane normal, vertOffset/vertCount in polyVerts2D
struct alignas(16) GpuPrim {
    GpuVec3 a;
    int type;
    GpuVec3 b;
    int objIdx;
    GpuVec3 c;
    int vertOffset;
    GpuVec3 normal;
    int vertCount;
};

// Child-bounds-in-parent BVH2 node (64 bytes in FP32 mode = 4x LDG.128, 1 cache line).
// If leftCount > 0, left is primOffset into prims array (leaf); else left is child node index.
// Same for rightCount / right. Empty child has count == 0, child == -1, and inverted AABB (+INF..-INF).
struct alignas(64) GpuBvhNode {
    GpuReal lMinX, lMinY, lMinZ, lMaxX;
    GpuReal lMaxY, lMaxZ, rMinX, rMinY;
    GpuReal rMinZ, rMaxX, rMaxY, rMaxZ;
    int left;
    int right;
    int leftCount;
    int rightCount;
};

struct GpuObject {
    int sssBlasRoot; // >= 0 only for half-transparent objects used by sampleSSS
    int ifaceIdx;
};

// Unified LUT-backed texture: constant materials avoid LUT loads via offset < 0.
struct GpuTexture {
    uint32_t tags;
    int phaseKind;
    int refrLutOffset;  // index into complexLuts (stride GPU_LUT_SAMPLES), or -1 => use constRefr
    int baseLutOffset;  // index into realLuts (stride GPU_LUT_SAMPLES), or -1 => use constBase
    int sigmaLutOffset; // index into realLuts (stride GPU_LUT_SAMPLES), or -1 => use constSigma
    GpuReal constBase;
    GpuReal constSigma;
    GpuComplex constRefr;
};

struct GpuInterface {
    int inTexIdx;
    int outTexIdx;
    GpuReal roughness;
    GpuReal alpha; // roughness * roughness
};

struct GpuLightSource {
    GpuVec3 center;
    GpuReal radius;
    GpuReal radius2;
    GpuReal invArea; // 1 / (4 * pi * radius^2)
    int lutOffset;   // index into realLuts (stride GPU_LUT_SAMPLES)
};

struct GpuCamera {
    GpuReal width, height;
    GpuReal startX, endX;
    GpuReal startY, endY;
    GpuReal z;
    GpuVec3 start;
};

struct GpuSceneView {
    GpuCamera cam;
    const GpuPrim *prims;
    const GpuBvhNode *bvhNodes;
    int bvhRoot;
    const GpuPrim *sssPrims;
    const GpuBvhNode *sssBvhNodes;
    const GpuObject *objects;
    int objectCount;
    const GpuInterface *interfaces;
    const GpuTexture *textures;
    const GpuLightSource *lights;
    int lightCount;
    const int *lightCountPtr;
    const GpuVec2 *polyVerts2D;
    bool hasPolygons;
    const GpuComplex *complexLuts;
    const GpuReal *realLuts;
    const GpuColorXYZ *xyzTable;
    int xyzCount;
};

struct GpuScene {
    GpuSceneView view;
    void *d_prims;
    void *d_bvhNodes;
    void *d_sssPrims;
    void *d_sssBvhNodes;
    void *d_objects;
    void *d_interfaces;
    void *d_textures;
    void *d_lights;
    void *d_lightCount;
    void *d_polyVerts2D;
    void *d_complexLuts;
    void *d_realLuts;
    void *d_xyzTable;
};

GpuScene *gpuUploadScene(Object **objects, LightSource **sources, Camera *camera);
void gpuFreeScene(GpuScene *scene);

#endif
