#include "gpu_scene.cuh"
#include <algorithm>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                       \
                    cudaGetErrorString(err__));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static inline int daSize(const void *arr) { return ptGetDynamicArraySize(arr); }

static inline GpuVec3 toG3(Tuple t) {
    return GpuVec3{(GpuReal)t.x, (GpuReal)t.y, (GpuReal)t.z};
}

struct Aabb {
    GpuVec3 bmin;
    GpuVec3 bmax;

    static Aabb empty() {
        return Aabb{GpuVec3{GPU_INF, GPU_INF, GPU_INF}, GpuVec3{-GPU_INF, -GPU_INF, -GPU_INF}};
    }

    void expand(GpuVec3 p) {
        bmin.x = g_min(bmin.x, p.x);
        bmin.y = g_min(bmin.y, p.y);
        bmin.z = g_min(bmin.z, p.z);
        bmax.x = g_max(bmax.x, p.x);
        bmax.y = g_max(bmax.y, p.y);
        bmax.z = g_max(bmax.z, p.z);
    }

    void expand(const Aabb &o) {
        expand(o.bmin);
        expand(o.bmax);
    }

    void pad(GpuReal eps) {
        bmin.x -= eps;
        bmin.y -= eps;
        bmin.z -= eps;
        bmax.x += eps;
        bmax.y += eps;
        bmax.z += eps;
    }

    GpuVec3 centroid() const {
        return GpuVec3{(GpuReal)0.5 * (bmin.x + bmax.x), (GpuReal)0.5 * (bmin.y + bmax.y),
                       (GpuReal)0.5 * (bmin.z + bmax.z)};
    }

    GpuReal surfaceArea() const {
        GpuReal dx = g_max((GpuReal)0.0, bmax.x - bmin.x);
        GpuReal dy = g_max((GpuReal)0.0, bmax.y - bmin.y);
        GpuReal dz = g_max((GpuReal)0.0, bmax.z - bmin.z);
        return (GpuReal)2.0 * (dx * dy + dy * dz + dz * dx);
    }
};

struct PrimEntry {
    GpuPrim prim;
    Aabb box;
    GpuVec3 centroid;
};

static inline GpuReal vecCoord(const GpuVec3 &v, int axis) {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

static Aabb computePrimAabb(const GpuPrim &prim, const std::vector<GpuVec2> &verts2D) {
    Aabb box = Aabb::empty();
    if (prim.type == GPU_PRIM_TRIANGLE) {
        box.expand(prim.a);
        box.expand(v3Add(prim.a, prim.b));
        box.expand(v3Add(prim.a, prim.c));
    } else if (prim.type == GPU_PRIM_SPHERE) {
        GpuReal r = prim.b.x;
        box.expand(GpuVec3{prim.a.x - r, prim.a.y - r, prim.a.z - r});
        box.expand(GpuVec3{prim.a.x + r, prim.a.y + r, prim.a.z + r});
    } else if (prim.type == GPU_PRIM_POLYGON) {
        for (int i = 0; i < prim.vertCount; i++) {
            GpuVec2 p2 = verts2D[prim.vertOffset + i];
            GpuVec3 p = v3Add(prim.a, v3Add(v3Mul(p2.x, prim.b), v3Mul(p2.y, prim.c)));
            box.expand(p);
        }
    }
    GpuVec3 ext = v3Sub(box.bmax, box.bmin);
    GpuReal maxExt = g_max(ext.x, g_max(ext.y, ext.z));
    box.pad(g_max((GpuReal)1e-3, maxExt * (GpuReal)1e-4));
    return box;
}

static void buildBvhRange(std::vector<PrimEntry> &elems, int start, int end, int depth,
                          std::vector<GpuBvhNode> &nodes, Aabb &outBox, int &outIdx,
                          int &outCount) {
    Aabb bounds = Aabb::empty();
    Aabb centBounds = Aabb::empty();
    for (int i = start; i < end; i++) {
        bounds.expand(elems[i].box);
        centBounds.expand(elems[i].centroid);
    }
    outBox = bounds;

    int count = end - start;
    if (count <= 2 || depth >= GPU_BVH_MAX_DEPTH) {
        outIdx = start;
        outCount = count;
        return;
    }

    // 3-axis binned SAH evaluation
    static constexpr int BINS = 12;
    struct Bin {
        Aabb box = Aabb::empty();
        int count = 0;
    };

    int bestAxis = -1;
    GpuReal bestSplitPos = (GpuReal)0.0;
    GpuReal bestCost = GPU_INF;

    for (int axis = 0; axis < 3; axis++) {
        GpuReal cMin = vecCoord(centBounds.bmin, axis);
        GpuReal cMax = vecCoord(centBounds.bmax, axis);
        if (cMax - cMin <= (GpuReal)1e-6) continue;

        Bin bins[BINS];
        GpuReal scale = (GpuReal)BINS / (cMax - cMin);
        for (int i = start; i < end; i++) {
            int b = (int)((vecCoord(elems[i].centroid, axis) - cMin) * scale);
            if (b < 0) b = 0;
            if (b >= BINS) b = BINS - 1;
            bins[b].count++;
            bins[b].box.expand(elems[i].box);
        }

        Aabb leftBox[BINS - 1], rightBox[BINS - 1];
        int leftCount[BINS - 1], rightCount[BINS - 1];

        Aabb curL = Aabb::empty();
        int cntL = 0;
        for (int i = 0; i < BINS - 1; i++) {
            if (bins[i].count > 0) curL.expand(bins[i].box);
            cntL += bins[i].count;
            leftBox[i] = curL;
            leftCount[i] = cntL;
        }

        Aabb curR = Aabb::empty();
        int cntR = 0;
        for (int i = BINS - 1; i > 0; i--) {
            if (bins[i].count > 0) curR.expand(bins[i].box);
            cntR += bins[i].count;
            rightBox[i - 1] = curR;
            rightCount[i - 1] = cntR;
        }

        for (int i = 0; i < BINS - 1; i++) {
            if (leftCount[i] == 0 || rightCount[i] == 0) continue;
            GpuReal cost = (GpuReal)leftCount[i] * leftBox[i].surfaceArea() +
                           (GpuReal)rightCount[i] * rightBox[i].surfaceArea();
            if (cost < bestCost) {
                bestCost = cost;
                bestAxis = axis;
                bestSplitPos = cMin + ((GpuReal)(i + 1)) / scale;
            }
        }
    }

    int mid = start + count / 2;
    if (bestAxis < 0) {
        if (count <= 4) {
            outIdx = start;
            outCount = count;
            return;
        }
        // Fallback midpoint split when centroids coincide
    } else {
        auto it = std::partition(elems.begin() + start, elems.begin() + end,
                                 [&](const PrimEntry &e) {
                                     return vecCoord(e.centroid, bestAxis) < bestSplitPos;
                                 });
        int splitIdx = (int)(it - elems.begin());
        if (splitIdx > start && splitIdx < end) {
            mid = splitIdx;
        } else {
            std::nth_element(elems.begin() + start, elems.begin() + mid, elems.begin() + end,
                             [&](const PrimEntry &a, const PrimEntry &b) {
                                 return vecCoord(a.centroid, bestAxis) <
                                        vecCoord(b.centroid, bestAxis);
                             });
        }
    }

    int nodeIdx = (int)nodes.size();
    nodes.push_back(GpuBvhNode{});

    Aabb lBox, rBox;
    int lIdx = -1, lCnt = 0;
    int rIdx = -1, rCnt = 0;
    buildBvhRange(elems, start, mid, depth + 1, nodes, lBox, lIdx, lCnt);
    buildBvhRange(elems, mid, end, depth + 1, nodes, rBox, rIdx, rCnt);

    GpuBvhNode node{};
    node.lMinX = lBox.bmin.x;
    node.lMinY = lBox.bmin.y;
    node.lMinZ = lBox.bmin.z;
    node.lMaxX = lBox.bmax.x;
    node.lMaxY = lBox.bmax.y;
    node.lMaxZ = lBox.bmax.z;
    node.rMinX = rBox.bmin.x;
    node.rMinY = rBox.bmin.y;
    node.rMinZ = rBox.bmin.z;
    node.rMaxX = rBox.bmax.x;
    node.rMaxY = rBox.bmax.y;
    node.rMaxZ = rBox.bmax.z;
    node.left = lIdx;
    node.right = rIdx;
    node.leftCount = lCnt;
    node.rightCount = rCnt;
    nodes[nodeIdx] = node;

    outIdx = nodeIdx;
    outCount = 0;
}

static int buildBvhRoot(std::vector<PrimEntry> &elems, int start, int end,
                        std::vector<GpuBvhNode> &nodes) {
    if (start >= end) return -1;

    Aabb rootBox;
    int rootIdx = -1;
    int rootCnt = 0;
    buildBvhRange(elems, start, end, 0, nodes, rootBox, rootIdx, rootCnt);

    if (rootCnt > 0) {
        // Wrap single-leaf BVH in one root node with empty right child
        int nodeIdx = (int)nodes.size();
        GpuBvhNode node{};
        node.lMinX = rootBox.bmin.x;
        node.lMinY = rootBox.bmin.y;
        node.lMinZ = rootBox.bmin.z;
        node.lMaxX = rootBox.bmax.x;
        node.lMaxY = rootBox.bmax.y;
        node.lMaxZ = rootBox.bmax.z;
        node.rMinX = GPU_INF;
        node.rMinY = GPU_INF;
        node.rMinZ = GPU_INF;
        node.rMaxX = -GPU_INF;
        node.rMaxY = -GPU_INF;
        node.rMaxZ = -GPU_INF;
        node.left = rootIdx;
        node.right = -1;
        node.leftCount = rootCnt;
        node.rightCount = 0;
        nodes.push_back(node);
        return nodeIdx;
    }
    return rootIdx;
}

static void flattenShape(const Shape *shape, int objIdx, std::vector<PrimEntry> &prims,
                         std::vector<GpuVec2> &verts2D) {
    PtShapeKind kind = ptGetShapeKind(shape);
    if (kind == PT_SHAPE_TRIANGLE) {
        Point p1, p2, p3;
        Vector normal;
        ptGetTriangleData(shape, &p1, &p2, &p3, &normal);
        GpuVec3 v0 = toG3(p1);
        GpuVec3 v1 = toG3(p2);
        GpuVec3 v2 = toG3(p3);
        GpuPrim gp{};
        gp.type = GPU_PRIM_TRIANGLE;
        gp.objIdx = objIdx;
        gp.a = v0;
        gp.b = v3Sub(v1, v0); // precomputed edge e1
        gp.c = v3Sub(v2, v0); // precomputed edge e2
        gp.normal = toG3(normal);
        Aabb box = computePrimAabb(gp, verts2D);
        prims.push_back(PrimEntry{gp, box, box.centroid()});
    } else if (kind == PT_SHAPE_SPHERE) {
        Point center;
        Real radius;
        ptGetSphereData(shape, &center, &radius);
        GpuReal r = (GpuReal)radius;
        GpuReal invR = (r > GPU_EPS) ? ((GpuReal)1.0 / r) : (GpuReal)0.0;
        GpuPrim gp{};
        gp.type = GPU_PRIM_SPHERE;
        gp.objIdx = objIdx;
        gp.a = toG3(center);
        gp.b = GpuVec3{r, r * r, invR};
        Aabb box = computePrimAabb(gp, verts2D);
        prims.push_back(PrimEntry{gp, box, box.centroid()});
    } else if (kind == PT_SHAPE_CONVEX_POLYGON) {
        // Fan-triangulate convex polygons on the host into GPU_PRIM_TRIANGLE
        const Point *verts = nullptr;
        int count = 0;
        Vector normal;
        ptGetConvexPolygonData(shape, &verts, &count, &normal);
        if (count < 3) return;
        GpuVec3 v0 = toG3(verts[0]);
        GpuVec3 n = toG3(normal);
        for (int i = 1; i + 1 < count; i++) {
            GpuVec3 v1 = toG3(verts[i]);
            GpuVec3 v2 = toG3(verts[i + 1]);
            GpuPrim gp{};
            gp.type = GPU_PRIM_TRIANGLE;
            gp.objIdx = objIdx;
            gp.a = v0;
            gp.b = v3Sub(v1, v0);
            gp.c = v3Sub(v2, v0);
            gp.normal = n;
            Aabb box = computePrimAabb(gp, verts2D);
            prims.push_back(PrimEntry{gp, box, box.centroid()});
        }
    } else if (kind == PT_SHAPE_POLYGON) {
        const Real *v2d = nullptr;
        int count = 0;
        Point p0;
        Vector normal, axisI, axisJ;
        ptGetPolygonData(shape, &v2d, &count, &p0, &normal, &axisI, &axisJ);
        int offset = (int)verts2D.size();
        for (int i = 0; i < count; i++) {
            verts2D.push_back(GpuVec2{(GpuReal)v2d[2 * i], (GpuReal)v2d[2 * i + 1]});
        }
        GpuPrim gp{};
        gp.type = GPU_PRIM_POLYGON;
        gp.objIdx = objIdx;
        gp.a = toG3(p0);
        gp.b = toG3(axisI);
        gp.c = toG3(axisJ);
        gp.normal = toG3(normal);
        gp.vertOffset = offset;
        gp.vertCount = count;
        Aabb box = computePrimAabb(gp, verts2D);
        prims.push_back(PrimEntry{gp, box, box.centroid()});
    } else if (kind == PT_SHAPE_GROUP) {
        Shape *const *elements = nullptr;
        int count = 0;
        ptGetGroupData(shape, &elements, &count);
        for (int i = 0; i < count; i++) {
            flattenShape(elements[i], objIdx, prims, verts2D);
        }
    } else {
        fprintf(stderr, "Unsupported shape kind in GPU scene upload\n");
        exit(1);
    }
}

template <typename T>
static void *uploadVector(const std::vector<T> &vec) {
    if (vec.empty()) return nullptr;
    void *d_ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, vec.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d_ptr, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d_ptr;
}

GpuScene *gpuUploadScene(Object **objects, LightSource **sources, Camera *camera) {
    GpuScene *scene = new GpuScene{};

    // 1. Camera
    Real cw, ch, sx, ex, sy, ey, cz;
    Point cstart;
    if (!ptGetRegularCameraParams(camera, &cw, &ch, &sx, &ex, &sy, &ey, &cz, &cstart)) {
        fprintf(stderr, "GPU backend currently requires a regular camera (newRegularCamera)\n");
        exit(1);
    }
    scene->view.cam = GpuCamera{(GpuReal)cw, (GpuReal)ch, (GpuReal)sx, (GpuReal)ex,
                                (GpuReal)sy, (GpuReal)ey, (GpuReal)cz, toG3(cstart)};

    // 2. Textures & Interfaces deduplication + unified spectral LUT baking
    std::vector<GpuTexture> h_textures;
    std::vector<GpuInterface> h_interfaces;
    std::vector<GpuComplex> h_complexLuts;
    std::vector<GpuReal> h_realLuts;
    std::unordered_map<const Texture *, int> texMap;
    std::unordered_map<const Interface *, int> ifaceMap;

    auto addTexture = [&](const Texture *tex) -> int {
        auto it = texMap.find(tex);
        if (it != texMap.end()) return it->second;

        GpuTexture gt{};
        gt.tags = ptGetTextureTags(tex);
        gt.phaseKind = (int)ptGetTexturePhaseKind(tex);
        gt.refrLutOffset = -1;
        gt.baseLutOffset = -1;
        gt.sigmaLutOffset = -1;
        gt.constBase = (GpuReal)0.0;
        gt.constSigma = (GpuReal)0.0;
        gt.constRefr = GpuComplex{(GpuReal)1.0, (GpuReal)0.0};

        PtRefrKind refrKind = ptGetTextureRefrKind(tex);
        if (refrKind == PT_REFR_AIR || refrKind == PT_REFR_PLASTIC || refrKind == PT_REFR_AEROGEL) {
            Complex c = ptEvalTextureRefractiveIndex(tex, (Real)550.0);
            gt.constRefr = GpuComplex{(GpuReal)c.R, (GpuReal)c.I};
        } else {
            gt.refrLutOffset = (int)h_complexLuts.size();
            for (int k = 0; k < GPU_LUT_SAMPLES; k++) {
                Real lambda = (Real)GPU_LUT_MIN_LAMBDA + (Real)k * (Real)GPU_LUT_STEP;
                Complex c = ptEvalTextureRefractiveIndex(tex, lambda);
                h_complexLuts.push_back(GpuComplex{(GpuReal)c.R, (GpuReal)c.I});
            }
        }

        if ((gt.tags & 0x6U) == 0x4U && !(gt.tags & 0x1U)) {
            PtBaseColorKind baseKind = ptGetTextureBaseColorKind(tex);
            if (baseKind == PT_BASE_WHITE) {
                gt.constBase = (GpuReal)0.8;
            } else if (baseKind == PT_BASE_BLACK) {
                gt.constBase = (GpuReal)0.0;
            } else {
                gt.baseLutOffset = (int)h_realLuts.size();
                for (int k = 0; k < GPU_LUT_SAMPLES; k++) {
                    Real lambda = (Real)GPU_LUT_MIN_LAMBDA + (Real)k * (Real)GPU_LUT_STEP;
                    h_realLuts.push_back((GpuReal)ptEvalTextureBaseColor(tex, lambda));
                }
            }
        }

        if ((gt.tags & 0x6U) == 0x6U) {
            PtSigmaSKind sigmaKind = ptGetTextureSigmaSKind(tex);
            if (sigmaKind == PT_SIGMA_MARBLE) {
                gt.constSigma = (GpuReal)0.2;
            } else {
                gt.sigmaLutOffset = (int)h_realLuts.size();
                for (int k = 0; k < GPU_LUT_SAMPLES; k++) {
                    Real lambda = (Real)GPU_LUT_MIN_LAMBDA + (Real)k * (Real)GPU_LUT_STEP;
                    h_realLuts.push_back((GpuReal)ptEvalTextureSigmaS(tex, lambda));
                }
            }
            if (gt.phaseKind == PT_PHASE_CUSTOM) {
                fprintf(stderr, "Unsupported custom phase function in half-transparent texture\n");
                exit(1);
            }
        }

        int idx = (int)h_textures.size();
        h_textures.push_back(gt);
        texMap[tex] = idx;
        return idx;
    };

    auto addInterface = [&](const Interface *iface) -> int {
        auto it = ifaceMap.find(iface);
        if (it != ifaceMap.end()) return it->second;

        const Texture *inTex = nullptr, *outTex = nullptr;
        Real roughness = 0;
        ptGetInterfaceParts(iface, &inTex, &outTex, &roughness);

        GpuInterface gi{};
        gi.inTexIdx = addTexture(inTex);
        gi.outTexIdx = addTexture(outTex);
        gi.roughness = (GpuReal)roughness;
        gi.alpha = gi.roughness * gi.roughness;

        int idx = (int)h_interfaces.size();
        h_interfaces.push_back(gi);
        ifaceMap[iface] = idx;
        return idx;
    };

    // 3. Objects, flattened primitives, single-level scene BVH, and SSS-only per-object BLAS
    int objectCount = daSize(objects);
    std::vector<PrimEntry> h_scenePrimEntries;
    std::vector<PrimEntry> h_sssPrimEntries;
    std::vector<GpuVec2> h_verts2D;
    std::vector<GpuBvhNode> h_bvhNodes;
    std::vector<GpuBvhNode> h_sssBvhNodes;
    std::vector<GpuObject> h_objects(objectCount);

    for (int i = 0; i < objectCount; i++) {
        const Object *obj = objects[i];
        int ifaceIdx = addInterface(ptGetObjectInterface(obj));
        const GpuInterface &gi = h_interfaces[ifaceIdx];
        bool needsSssBlas = ((h_textures[gi.inTexIdx].tags & 0x6U) == 0x6U) ||
                            ((h_textures[gi.outTexIdx].tags & 0x6U) == 0x6U);

        size_t before = h_scenePrimEntries.size();
        flattenShape(ptGetObjectShape(obj), i, h_scenePrimEntries, h_verts2D);
        size_t after = h_scenePrimEntries.size();

        int sssBlasRoot = -1;
        if (needsSssBlas && after > before) {
            int sssStart = (int)h_sssPrimEntries.size();
            for (size_t k = before; k < after; k++) {
                h_sssPrimEntries.push_back(h_scenePrimEntries[k]);
            }
            int sssEnd = (int)h_sssPrimEntries.size();
            sssBlasRoot = buildBvhRoot(h_sssPrimEntries, sssStart, sssEnd, h_sssBvhNodes);
        }
        h_objects[i] = GpuObject{sssBlasRoot, ifaceIdx};
    }

    int bvhRoot = buildBvhRoot(h_scenePrimEntries, 0, (int)h_scenePrimEntries.size(), h_bvhNodes);

    std::vector<GpuPrim> h_prims(h_scenePrimEntries.size());
    for (size_t i = 0; i < h_scenePrimEntries.size(); i++) {
        h_prims[i] = h_scenePrimEntries[i].prim;
    }

    std::vector<GpuPrim> h_sssPrims(h_sssPrimEntries.size());
    for (size_t i = 0; i < h_sssPrimEntries.size(); i++) {
        h_sssPrims[i] = h_sssPrimEntries[i].prim;
    }

    // 4. Light sources + baked spectral LUTs (eliminates FP64 blackbody exp on GPU)
    int lightCount = daSize(sources);
    std::vector<GpuLightSource> h_lights(lightCount);
    for (int i = 0; i < lightCount; i++) {
        const LightSource *src = sources[i];
        if (ptGetShapeKind(src->shape) != PT_SHAPE_SPHERE) {
            fprintf(stderr, "LightSource shape must be Sphere\n");
            exit(1);
        }
        Point center;
        Real radius;
        ptGetSphereData(src->shape, &center, &radius);

        GpuReal r = (GpuReal)radius;
        GpuLightSource gl{};
        gl.center = toG3(center);
        gl.radius = r;
        gl.radius2 = r * r;
        gl.invArea = (GpuReal)1.0 / ((GpuReal)4.0 * GPU_PI * r * r);
        gl.lutOffset = (int)h_realLuts.size();
        for (int k = 0; k < GPU_LUT_SAMPLES; k++) {
            Real lambda = (Real)GPU_LUT_MIN_LAMBDA + (Real)k * (Real)GPU_LUT_STEP;
            h_realLuts.push_back((GpuReal)getLightIntensity(src, lambda));
        }
        h_lights[i] = gl;
    }

    // 5. XYZ color matching table
    int xyzCount = 0;
    const ColorXYZ *xyzSrc = ptGetWavelengthToXYZTable(&xyzCount);
    std::vector<GpuColorXYZ> h_xyz(xyzCount);
    for (int i = 0; i < xyzCount; i++) {
        h_xyz[i] = GpuColorXYZ{(GpuReal)xyzSrc[i].X, (GpuReal)xyzSrc[i].Y, (GpuReal)xyzSrc[i].Z};
    }

    // 6. Upload buffers to device
    scene->d_prims = uploadVector(h_prims);
    scene->d_bvhNodes = uploadVector(h_bvhNodes);
    scene->d_sssPrims = uploadVector(h_sssPrims);
    scene->d_sssBvhNodes = uploadVector(h_sssBvhNodes);
    scene->d_objects = uploadVector(h_objects);
    scene->d_interfaces = uploadVector(h_interfaces);
    scene->d_textures = uploadVector(h_textures);
    scene->d_lights = uploadVector(h_lights);
    // 32 identical per-lane copies (128B = 1 cache line) so each warp lane can
    // load lightCount from a distinct volatile address into a per-thread R register,
    // defending against the CUDA 12.6 ptxas sm_90 UR bug across divergent loops.
    std::vector<int> h_lightCount(32, lightCount);
    scene->d_lightCount = uploadVector(h_lightCount);
    scene->d_polyVerts2D = uploadVector(h_verts2D);
    scene->d_complexLuts = uploadVector(h_complexLuts);
    scene->d_realLuts = uploadVector(h_realLuts);
    scene->d_xyzTable = uploadVector(h_xyz);

    scene->view.prims = (const GpuPrim *)scene->d_prims;
    scene->view.bvhNodes = (const GpuBvhNode *)scene->d_bvhNodes;
    scene->view.bvhRoot = bvhRoot;
    scene->view.sssPrims = (const GpuPrim *)scene->d_sssPrims;
    scene->view.sssBvhNodes = (const GpuBvhNode *)scene->d_sssBvhNodes;
    scene->view.objects = (const GpuObject *)scene->d_objects;
    scene->view.objectCount = objectCount;
    scene->view.interfaces = (const GpuInterface *)scene->d_interfaces;
    scene->view.textures = (const GpuTexture *)scene->d_textures;
    scene->view.lights = (const GpuLightSource *)scene->d_lights;
    scene->view.lightCount = lightCount;
    scene->view.lightCountPtr = (const int *)scene->d_lightCount;
    scene->view.polyVerts2D = (const GpuVec2 *)scene->d_polyVerts2D;
    scene->view.hasPolygons = !h_verts2D.empty();
    scene->view.complexLuts = (const GpuComplex *)scene->d_complexLuts;
    scene->view.realLuts = (const GpuReal *)scene->d_realLuts;
    scene->view.xyzTable = (const GpuColorXYZ *)scene->d_xyzTable;
    scene->view.xyzCount = xyzCount;

    return scene;
}

void gpuFreeScene(GpuScene *scene) {
    if (!scene) return;
    cudaFree(scene->d_prims);
    cudaFree(scene->d_bvhNodes);
    cudaFree(scene->d_sssPrims);
    cudaFree(scene->d_sssBvhNodes);
    cudaFree(scene->d_objects);
    cudaFree(scene->d_interfaces);
    cudaFree(scene->d_textures);
    cudaFree(scene->d_lights);
    cudaFree(scene->d_lightCount);
    cudaFree(scene->d_polyVerts2D);
    cudaFree(scene->d_complexLuts);
    cudaFree(scene->d_realLuts);
    cudaFree(scene->d_xyzTable);
    delete scene;
}
