#include "bvh.h"
#include "dynamicArray.h"
#include "scene_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Single-level scene BVH2 and per-object SSS BLAS (CPU implementation modeled on GPUbaseline).
 * Uses child-bounds-in-parent BVH2 nodes built with 3-axis 12-bin SAH, flattened primitives
 * (fan-triangulated convex polygons, precomputed triangle edges, sphere radius^2 / 1/radius,
 * and shared 2D vertex buffer for general polygons), plus stack-based ordered traversal.
 */

#define BVH_MAX_DEPTH 24
#define BVH_STACK_SIZE 32
#define BVH_SAH_BINS 12

#ifdef DOUBLE_AS_REAL
static const Real BVH_INF = 1e300;
static const Real BVH_EPS = 1e-6;
static const Real BVH_T_EPS = 1e-6;
static inline Real bvhNextafter(Real x, Real y) { return nextafter(x, y); }
#else
static const Real BVH_INF = 1e30f;
static const Real BVH_EPS = 1e-6f;
static const Real BVH_T_EPS = 1e-3f;
static inline Real bvhNextafter(Real x, Real y) { return nextafterf(x, y); }
#endif

typedef enum {
    BVH_PRIM_TRIANGLE = 0,
    BVH_PRIM_SPHERE = 1,
    BVH_PRIM_POLYGON = 2
} BvhPrimType;

typedef struct {
    Real x, y;
} BvhVec2;

// Flattened primitive:
// - TRIANGLE: a = v0, b = e1 (v1 - v0), c = e2 (v2 - v0), normal = unit face normal
// - SPHERE:   a = center, b = {radius, radius*radius, 1/radius}
// - POLYGON:  a = p0, b = axisI, c = axisJ, normal = plane normal, vertOffset/vertCount in polyVerts2D
typedef struct {
    Vector a;
    Vector b;
    Vector c;
    Vector normal;
    int type;
    int objIdx;
    int vertOffset;
    int vertCount;
} BvhPrim;

// Child-bounds-in-parent BVH2 node.
// If leftCount > 0, left is primOffset into prims array (leaf); else left is child node index.
// Same for rightCount / right. Empty child has count == 0, child == -1, and inverted AABB (+INF..-INF).
typedef struct {
    Real lMinX, lMinY, lMinZ, lMaxX;
    Real lMaxY, lMaxZ, rMinX, rMinY;
    Real rMinZ, rMaxX, rMaxY, rMaxZ;
    int left;
    int right;
    int leftCount;
    int rightCount;
} BvhNode;

typedef struct {
    Vector bmin;
    Vector bmax;
} Aabb;

typedef struct {
    BvhPrim prim;
    Aabb box;
    Vector centroid;
} PrimEntry;

struct SceneBvh {
    BvhPrim *prims;
    int primCount;
    BvhNode *nodes;
    int nodeCount;
    int root;

    BvhPrim *sssPrims;
    int sssPrimCount;
    BvhNode *sssNodes;
    int sssNodeCount;

    int *objSssBlasRoot;
    Object **objects;
    int objectCount;

    BvhVec2 *polyVerts2D;
    int polyVertCount;
    bool hasPolygons;
};

static void *allocAligned64(size_t bytes) {
    if (bytes == 0) return NULL;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0 || ptr == NULL) {
        fprintf(stderr, "BVH memory allocation failed (%zu bytes)\n", bytes);
        exit(1);
    }
    return ptr;
}

static inline Aabb aabbEmpty(void) {
    return (Aabb){{BVH_INF, BVH_INF, BVH_INF}, {-BVH_INF, -BVH_INF, -BVH_INF}};
}

static inline void aabbExpandPoint(Aabb *box, Vector p) {
    box->bmin.x = rmin(box->bmin.x, p.x);
    box->bmin.y = rmin(box->bmin.y, p.y);
    box->bmin.z = rmin(box->bmin.z, p.z);
    box->bmax.x = rmax(box->bmax.x, p.x);
    box->bmax.y = rmax(box->bmax.y, p.y);
    box->bmax.z = rmax(box->bmax.z, p.z);
}

static inline void aabbExpandBox(Aabb *box, Aabb o) {
    aabbExpandPoint(box, o.bmin);
    aabbExpandPoint(box, o.bmax);
}

static inline void aabbPad(Aabb *box, Real eps) {
    box->bmin.x -= eps;
    box->bmin.y -= eps;
    box->bmin.z -= eps;
    box->bmax.x += eps;
    box->bmax.y += eps;
    box->bmax.z += eps;
}

static inline Vector aabbCentroid(Aabb box) {
    return (Vector){(Real)0.5 * (box.bmin.x + box.bmax.x),
                    (Real)0.5 * (box.bmin.y + box.bmax.y),
                    (Real)0.5 * (box.bmin.z + box.bmax.z)};
}

static inline Real aabbSurfaceArea(Aabb box) {
    Real dx = rmax((Real)0.0, box.bmax.x - box.bmin.x);
    Real dy = rmax((Real)0.0, box.bmax.y - box.bmin.y);
    Real dz = rmax((Real)0.0, box.bmax.z - box.bmin.z);
    return (Real)2.0 * (dx * dy + dy * dz + dz * dx);
}

static inline Real vecCoord(Vector v, int axis) {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

static Aabb computePrimAabb(const BvhPrim *prim, const BvhVec2 *verts2D) {
    Aabb box = aabbEmpty();
    if (prim->type == BVH_PRIM_TRIANGLE) {
        aabbExpandPoint(&box, prim->a);
        aabbExpandPoint(&box, vecAdd(prim->a, prim->b));
        aabbExpandPoint(&box, vecAdd(prim->a, prim->c));
    } else if (prim->type == BVH_PRIM_SPHERE) {
        Real r = prim->b.x;
        aabbExpandPoint(&box, (Vector){prim->a.x - r, prim->a.y - r, prim->a.z - r});
        aabbExpandPoint(&box, (Vector){prim->a.x + r, prim->a.y + r, prim->a.z + r});
    } else if (prim->type == BVH_PRIM_POLYGON) {
        for (int i = 0; i < prim->vertCount; i++) {
            BvhVec2 p2 = verts2D[prim->vertOffset + i];
            Vector p = vecAdd(prim->a, vecAdd(vecMultiply(p2.x, prim->b),
                                              vecMultiply(p2.y, prim->c)));
            aabbExpandPoint(&box, p);
        }
    }
    Vector ext = vecMinus(box.bmax, box.bmin);
    Real maxExt = rmax(ext.x, rmax(ext.y, ext.z));
    aabbPad(&box, rmax((Real)1e-3, maxExt * (Real)1e-4));
    return box;
}

static int partitionBySplit(PrimEntry *elems, int start, int end, int axis, Real splitPos) {
    int i = start;
    int j = end - 1;
    while (i <= j) {
        if (vecCoord(elems[i].centroid, axis) < splitPos) {
            i++;
        } else {
            PrimEntry tmp = elems[i];
            elems[i] = elems[j];
            elems[j] = tmp;
            j--;
        }
    }
    return i;
}

static void nthElementAxis(PrimEntry *elems, int start, int mid, int end, int axis) {
    int lo = start;
    int hi = end - 1;
    while (lo < hi) {
        int pivotIdx = lo + ((hi - lo) >> 1);
        Real pivot = vecCoord(elems[pivotIdx].centroid, axis);
        int lt = lo;
        int i = lo;
        int gt = hi;
        while (i <= gt) {
            Real v = vecCoord(elems[i].centroid, axis);
            if (v < pivot) {
                PrimEntry tmp = elems[lt];
                elems[lt] = elems[i];
                elems[i] = tmp;
                lt++;
                i++;
            } else if (v > pivot) {
                PrimEntry tmp = elems[i];
                elems[i] = elems[gt];
                elems[gt] = tmp;
                gt--;
            } else {
                i++;
            }
        }
        if (mid < lt) {
            hi = lt - 1;
        } else if (mid > gt) {
            lo = gt + 1;
        } else {
            return;
        }
    }
}

static void buildBvhRange(PrimEntry *elems, int start, int end, int depth, BvhNode **nodesPtr,
                          Aabb *outBox, int *outIdx, int *outCount) {
    Aabb bounds = aabbEmpty();
    Aabb centBounds = aabbEmpty();
    for (int i = start; i < end; i++) {
        aabbExpandBox(&bounds, elems[i].box);
        aabbExpandPoint(&centBounds, elems[i].centroid);
    }
    *outBox = bounds;

    int count = end - start;
    if (count <= 2 || depth >= BVH_MAX_DEPTH) {
        *outIdx = start;
        *outCount = count;
        return;
    }

    // 3-axis binned SAH evaluation
    typedef struct {
        Aabb box;
        int count;
    } Bin;

    int bestAxis = -1;
    Real bestSplitPos = (Real)0.0;
    Real bestCost = BVH_INF;

    for (int axis = 0; axis < 3; axis++) {
        Real cMin = vecCoord(centBounds.bmin, axis);
        Real cMax = vecCoord(centBounds.bmax, axis);
        if (cMax - cMin <= (Real)1e-6) continue;

        Bin bins[BVH_SAH_BINS];
        for (int b = 0; b < BVH_SAH_BINS; b++) {
            bins[b].box = aabbEmpty();
            bins[b].count = 0;
        }

        Real scale = (Real)BVH_SAH_BINS / (cMax - cMin);
        for (int i = start; i < end; i++) {
            int b = (int)((vecCoord(elems[i].centroid, axis) - cMin) * scale);
            if (b < 0) b = 0;
            if (b >= BVH_SAH_BINS) b = BVH_SAH_BINS - 1;
            bins[b].count++;
            aabbExpandBox(&bins[b].box, elems[i].box);
        }

        Aabb leftBox[BVH_SAH_BINS - 1], rightBox[BVH_SAH_BINS - 1];
        int leftCount[BVH_SAH_BINS - 1], rightCount[BVH_SAH_BINS - 1];

        Aabb curL = aabbEmpty();
        int cntL = 0;
        for (int i = 0; i < BVH_SAH_BINS - 1; i++) {
            if (bins[i].count > 0) aabbExpandBox(&curL, bins[i].box);
            cntL += bins[i].count;
            leftBox[i] = curL;
            leftCount[i] = cntL;
        }

        Aabb curR = aabbEmpty();
        int cntR = 0;
        for (int i = BVH_SAH_BINS - 1; i > 0; i--) {
            if (bins[i].count > 0) aabbExpandBox(&curR, bins[i].box);
            cntR += bins[i].count;
            rightBox[i - 1] = curR;
            rightCount[i - 1] = cntR;
        }

        for (int i = 0; i < BVH_SAH_BINS - 1; i++) {
            if (leftCount[i] == 0 || rightCount[i] == 0) continue;
            Real cost = (Real)leftCount[i] * aabbSurfaceArea(leftBox[i]) +
                        (Real)rightCount[i] * aabbSurfaceArea(rightBox[i]);
            if (cost < bestCost) {
                bestCost = cost;
                bestAxis = axis;
                bestSplitPos = cMin + ((Real)(i + 1)) / scale;
            }
        }
    }

    int mid = start + count / 2;
    if (bestAxis < 0) {
        if (count <= 4) {
            *outIdx = start;
            *outCount = count;
            return;
        }
        // Fallback midpoint split when centroids coincide
    } else {
        int splitIdx = partitionBySplit(elems, start, end, bestAxis, bestSplitPos);
        if (splitIdx > start && splitIdx < end) {
            mid = splitIdx;
        } else {
            nthElementAxis(elems, start, mid, end, bestAxis);
        }
    }

    int nodeIdx = getSize(*nodesPtr);
    BvhNode placeholder = {0};
    pushBack(nodesPtr, placeholder, BvhNode);

    Aabb lBox, rBox;
    int lIdx = -1, lCnt = 0;
    int rIdx = -1, rCnt = 0;
    buildBvhRange(elems, start, mid, depth + 1, nodesPtr, &lBox, &lIdx, &lCnt);
    buildBvhRange(elems, mid, end, depth + 1, nodesPtr, &rBox, &rIdx, &rCnt);

    BvhNode node;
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
    (*nodesPtr)[nodeIdx] = node;

    *outIdx = nodeIdx;
    *outCount = 0;
}

static int buildBvhRoot(PrimEntry *elems, int start, int end, BvhNode **nodesPtr) {
    if (start >= end) return -1;

    Aabb rootBox;
    int rootIdx = -1;
    int rootCnt = 0;
    buildBvhRange(elems, start, end, 0, nodesPtr, &rootBox, &rootIdx, &rootCnt);

    if (rootCnt > 0) {
        // Wrap single-leaf BVH in one root node with empty right child
        int nodeIdx = getSize(*nodesPtr);
        BvhNode node;
        node.lMinX = rootBox.bmin.x;
        node.lMinY = rootBox.bmin.y;
        node.lMinZ = rootBox.bmin.z;
        node.lMaxX = rootBox.bmax.x;
        node.lMaxY = rootBox.bmax.y;
        node.lMaxZ = rootBox.bmax.z;
        node.rMinX = BVH_INF;
        node.rMinY = BVH_INF;
        node.rMinZ = BVH_INF;
        node.rMaxX = -BVH_INF;
        node.rMaxY = -BVH_INF;
        node.rMaxZ = -BVH_INF;
        node.left = rootIdx;
        node.right = -1;
        node.leftCount = rootCnt;
        node.rightCount = 0;
        pushBack(nodesPtr, node, BvhNode);
        return nodeIdx;
    }
    return rootIdx;
}

static void flattenShape(const Shape *shape, int objIdx, PrimEntry **primsPtr,
                         BvhVec2 **verts2DPtr) {
    PtShapeKind kind = ptGetShapeKind(shape);
    if (kind == PT_SHAPE_TRIANGLE) {
        Point p1, p2, p3;
        Vector normal;
        ptGetTriangleData(shape, &p1, &p2, &p3, &normal);
        BvhPrim bp = {0};
        bp.type = BVH_PRIM_TRIANGLE;
        bp.objIdx = objIdx;
        bp.a = p1;
        bp.b = vecMinus(p2, p1); // precomputed edge e1
        bp.c = vecMinus(p3, p1); // precomputed edge e2
        bp.normal = normal;
        Aabb box = computePrimAabb(&bp, *verts2DPtr);
        PrimEntry entry = {bp, box, aabbCentroid(box)};
        pushBack(primsPtr, entry, PrimEntry);
    } else if (kind == PT_SHAPE_SPHERE) {
        Point center;
        Real radius;
        ptGetSphereData(shape, &center, &radius);
        Real invR = (radius > BVH_EPS) ? ((Real)1.0 / radius) : (Real)0.0;
        BvhPrim bp = {0};
        bp.type = BVH_PRIM_SPHERE;
        bp.objIdx = objIdx;
        bp.a = center;
        bp.b = (Vector){radius, radius * radius, invR};
        Aabb box = computePrimAabb(&bp, *verts2DPtr);
        PrimEntry entry = {bp, box, aabbCentroid(box)};
        pushBack(primsPtr, entry, PrimEntry);
    } else if (kind == PT_SHAPE_CONVEX_POLYGON) {
        // Fan-triangulate convex polygons into BVH_PRIM_TRIANGLE
        const Point *verts = NULL;
        int count = 0;
        Vector normal;
        ptGetConvexPolygonData(shape, &verts, &count, &normal);
        if (count < 3) return;
        Point v0 = verts[0];
        for (int i = 1; i + 1 < count; i++) {
            Point v1 = verts[i];
            Point v2 = verts[i + 1];
            BvhPrim bp = {0};
            bp.type = BVH_PRIM_TRIANGLE;
            bp.objIdx = objIdx;
            bp.a = v0;
            bp.b = vecMinus(v1, v0);
            bp.c = vecMinus(v2, v0);
            bp.normal = normal;
            Aabb box = computePrimAabb(&bp, *verts2DPtr);
            PrimEntry entry = {bp, box, aabbCentroid(box)};
            pushBack(primsPtr, entry, PrimEntry);
        }
    } else if (kind == PT_SHAPE_POLYGON) {
        const Real *v2d = NULL;
        int count = 0;
        Point p0;
        Vector normal, axisI, axisJ;
        ptGetPolygonData(shape, &v2d, &count, &p0, &normal, &axisI, &axisJ);
        int offset = getSize(*verts2DPtr);
        for (int i = 0; i < count; i++) {
            BvhVec2 p2 = {v2d[2 * i], v2d[2 * i + 1]};
            pushBack(verts2DPtr, p2, BvhVec2);
        }
        BvhPrim bp = {0};
        bp.type = BVH_PRIM_POLYGON;
        bp.objIdx = objIdx;
        bp.a = p0;
        bp.b = axisI;
        bp.c = axisJ;
        bp.normal = normal;
        bp.vertOffset = offset;
        bp.vertCount = count;
        Aabb box = computePrimAabb(&bp, *verts2DPtr);
        PrimEntry entry = {bp, box, aabbCentroid(box)};
        pushBack(primsPtr, entry, PrimEntry);
    } else if (kind == PT_SHAPE_GROUP) {
        Shape *const *elements = NULL;
        int count = 0;
        ptGetGroupData(shape, &elements, &count);
        for (int i = 0; i < count; i++) {
            flattenShape(elements[i], objIdx, primsPtr, verts2DPtr);
        }
    } else {
        fprintf(stderr, "Unsupported shape kind in BVH build\n");
        exit(1);
    }
}

SceneBvh *buildSceneBvh(Object **objects) {
    SceneBvh *bvh = calloc(1, sizeof(*bvh));
    if (bvh == NULL) {
        fprintf(stderr, "malloc SceneBvh failed\n");
        exit(1);
    }
    bvh->root = -1;
    bvh->objects = objects;

    if (objects == NULL) return bvh;

    int objectCount = getSize(objects);
    bvh->objectCount = objectCount;
    if (objectCount == 0) return bvh;

    bvh->objSssBlasRoot = malloc((size_t)objectCount * sizeof(int));
    if (bvh->objSssBlasRoot == NULL) {
        fprintf(stderr, "malloc objSssBlasRoot failed\n");
        exit(1);
    }

    PrimEntry *sceneEntries = newDynamicArray(0, PrimEntry);
    PrimEntry *sssEntries = newDynamicArray(0, PrimEntry);
    BvhVec2 *verts2D = newDynamicArray(0, BvhVec2);
    BvhNode *nodes = newDynamicArray(0, BvhNode);
    BvhNode *sssNodes = newDynamicArray(0, BvhNode);

    for (int i = 0; i < objectCount; i++) {
        Object *obj = objects[i];
        bool needsSssBlas =
            isObjectInsideHalfTransparent(obj) || isObjectOutsideHalfTransparent(obj);

        int before = getSize(sceneEntries);
        flattenShape(ptGetObjectShape(obj), i, &sceneEntries, &verts2D);
        int after = getSize(sceneEntries);

        int sssBlasRoot = -1;
        if (needsSssBlas && after > before) {
            int sssStart = getSize(sssEntries);
            for (int k = before; k < after; k++) {
                pushBack(&sssEntries, sceneEntries[k], PrimEntry);
            }
            int sssEnd = getSize(sssEntries);
            sssBlasRoot = buildBvhRoot(sssEntries, sssStart, sssEnd, &sssNodes);
        }
        bvh->objSssBlasRoot[i] = sssBlasRoot;
    }

    bvh->root = buildBvhRoot(sceneEntries, 0, getSize(sceneEntries), &nodes);

    bvh->primCount = getSize(sceneEntries);
    if (bvh->primCount > 0) {
        bvh->prims = allocAligned64((size_t)bvh->primCount * sizeof(BvhPrim));
        for (int i = 0; i < bvh->primCount; i++) {
            bvh->prims[i] = sceneEntries[i].prim;
        }
    }

    bvh->nodeCount = getSize(nodes);
    if (bvh->nodeCount > 0) {
        bvh->nodes = allocAligned64((size_t)bvh->nodeCount * sizeof(BvhNode));
        memcpy(bvh->nodes, nodes, (size_t)bvh->nodeCount * sizeof(BvhNode));
    }

    bvh->sssPrimCount = getSize(sssEntries);
    if (bvh->sssPrimCount > 0) {
        bvh->sssPrims = allocAligned64((size_t)bvh->sssPrimCount * sizeof(BvhPrim));
        for (int i = 0; i < bvh->sssPrimCount; i++) {
            bvh->sssPrims[i] = sssEntries[i].prim;
        }
    }

    bvh->sssNodeCount = getSize(sssNodes);
    if (bvh->sssNodeCount > 0) {
        bvh->sssNodes = allocAligned64((size_t)bvh->sssNodeCount * sizeof(BvhNode));
        memcpy(bvh->sssNodes, sssNodes, (size_t)bvh->sssNodeCount * sizeof(BvhNode));
    }

    bvh->polyVertCount = getSize(verts2D);
    bvh->hasPolygons = bvh->polyVertCount > 0;
    if (bvh->polyVertCount > 0) {
        bvh->polyVerts2D = allocAligned64((size_t)bvh->polyVertCount * sizeof(BvhVec2));
        memcpy(bvh->polyVerts2D, verts2D, (size_t)bvh->polyVertCount * sizeof(BvhVec2));
    }

    freeDynamicArray(sceneEntries);
    freeDynamicArray(sssEntries);
    freeDynamicArray(verts2D);
    freeDynamicArray(nodes);
    freeDynamicArray(sssNodes);

    return bvh;
}

void destroySceneBvh(SceneBvh *bvh) {
    if (bvh == NULL) return;
    free(bvh->prims);
    free(bvh->nodes);
    free(bvh->sssPrims);
    free(bvh->sssNodes);
    free(bvh->objSssBlasRoot);
    free(bvh->polyVerts2D);
    free(bvh);
}

/* ==================== Traversal & Primitive Intersection ==================== */

static inline Real safeInv1(Real v) {
    if (rabs(v) > (Real)1e-20) return (Real)1.0 / v;
    return v >= (Real)0.0 ? (Real)1e20 : (Real)-1e20;
}

static inline Vector safeInvDir(Vector d) {
    return (Vector){safeInv1(d.x), safeInv1(d.y), safeInv1(d.z)};
}

static inline bool intersectAABB6(Real bminX, Real bminY, Real bminZ, Real bmaxX, Real bmaxY,
                                  Real bmaxZ, Point orig, Vector invDir, Real maxT, Real *tminOut) {
    Real t0x = (bminX - orig.x) * invDir.x;
    Real t1x = (bmaxX - orig.x) * invDir.x;
    Real tmin = rmin(t0x, t1x);
    Real tmax = rmax(t0x, t1x);

    Real t0y = (bminY - orig.y) * invDir.y;
    Real t1y = (bmaxY - orig.y) * invDir.y;
    tmin = rmax(tmin, rmin(t0y, t1y));
    tmax = rmin(tmax, rmax(t0y, t1y));

    Real t0z = (bminZ - orig.z) * invDir.z;
    Real t1z = (bmaxZ - orig.z) * invDir.z;
    tmin = rmax(tmin, rmin(t0z, t1z));
    tmax = rmin(tmax, rmax(t0z, t1z));

    *tminOut = tmin;
    return tmax >= rmax((Real)0.0, tmin) && tmin < maxT;
}

static inline bool intersectSphereDistanceR2(Point center, Real radius2, Point rayStart,
                                             Vector rayDir, Real maxT, Real *tOut) {
    Vector W = vecMinus(rayStart, center);
    Real a = vecDot(rayDir, rayDir);
    if (a <= BVH_EPS) return false;
    Real h = vecDot(rayDir, W);
    Real c = vecDot(W, W) - radius2;
    Real disc = h * h - a * c;
    if (disc < (Real)0.0) return false;
    Real sqrtDisc = rsqrt_(disc);
    if (h == (Real)0.0 && c == (Real)0.0) return false;
    Real q = (h >= (Real)0.0) ? (-h - sqrtDisc) : (-h + sqrtDisc);
    Real r1 = q / a;
    Real r2 = (q != (Real)0.0) ? (c / q) : BVH_INF;
    Real t1 = rmin(r1, r2);
    Real t2 = rmax(r1, r2);
    Real t = (t1 > BVH_T_EPS) ? t1 : t2;
    if (t <= BVH_T_EPS || t > maxT) return false;
    *tOut = t;
    return true;
}

static inline bool intersectPolygonPrim(const BvhVec2 *polyVerts2D, const BvhPrim *prim,
                                        Point rayStart, Vector rayDir, Real maxT, Real *tOut) {
    if (prim->vertCount < 3 || polyVerts2D == NULL) return false;
    Vector N = prim->normal;
    Real NdotD = vecDot(N, rayDir);
    if (rabs(NdotD) < BVH_EPS) return false;
    Real t = (vecDot(N, prim->a) - vecDot(N, rayStart)) / NdotD;
    if (t <= BVH_T_EPS || t > maxT) return false;
    Point collidePoint = vecAdd(rayStart, vecMultiply(t, rayDir));
    Vector disp = vecMinus(collidePoint, prim->a);
    BvhVec2 P = {vecDot(disp, prim->b), vecDot(disp, prim->c)};
    int hits = 0;
    const int vCount = prim->vertCount;
    const BvhVec2 *verts = polyVerts2D + prim->vertOffset;
    for (int i = 0; i < vCount; i++) {
        BvhVec2 A = verts[i];
        BvhVec2 B = verts[(i + 1 == vCount) ? 0 : i + 1];
        if ((P.y < A.y) != (P.y < B.y)) {
            Real xplust = lerpInterval(A.y, B.y, P.y, A.x, B.x);
            if ((xplust - P.x) >= (Real)0.0) hits++;
        }
    }
    if ((hits & 1) == 0) return false;
    *tOut = t;
    return true;
}

static inline bool intersectPrimDist(const BvhVec2 *polyVerts2D, const BvhPrim *prim,
                                     Point rayStart, Vector rayDir, Real maxT, Real *tOut,
                                     bool hasPolygons) {
    if (prim->type == BVH_PRIM_TRIANGLE) {
        // prim->a = v0, prim->b = e1, prim->c = e2
        Vector pvec = vecCross(rayDir, prim->c);
        Real det = vecDot(prim->b, pvec);
        if (rabs(det) < BVH_EPS) return false;
        Real invDet = (Real)1.0 / det;
        Vector W = vecMinus(rayStart, prim->a);
        Real u = vecDot(W, pvec) * invDet;
        if (u < (Real)0.0 || u > (Real)1.0) return false;
        Vector qvec = vecCross(W, prim->b);
        Real v = vecDot(rayDir, qvec) * invDet;
        if (v < (Real)0.0 || u + v > (Real)1.0) return false;
        Real t = vecDot(prim->c, qvec) * invDet;
        if (t <= BVH_T_EPS || t > maxT) return false;
        *tOut = t;
        return true;
    } else if (!hasPolygons || prim->type == BVH_PRIM_SPHERE) {
        return intersectSphereDistanceR2(prim->a, prim->b.y, rayStart, rayDir, maxT, tOut);
    } else {
        return intersectPolygonPrim(polyVerts2D, prim, rayStart, rayDir, maxT, tOut);
    }
}

static inline void intersectLeafClosest(const BvhPrim *prims, const BvhVec2 *polyVerts2D,
                                        int primOffset, int primCount, Point rayStart,
                                        Vector rayDir, Real *bestT, int *bestPrimIdx,
                                        bool hasPolygons) {
    for (int i = 0; i < primCount; i++) {
        int pid = primOffset + i;
        Real t;
        if (intersectPrimDist(polyVerts2D, &prims[pid], rayStart, rayDir, *bestT, &t,
                              hasPolygons)) {
            if (t <= *bestT) {
                *bestT = t;
                *bestPrimIdx = pid;
            }
        }
    }
}

static inline bool anyHitLeaf(const BvhPrim *prims, const BvhVec2 *polyVerts2D, int primOffset,
                              int primCount, Point rayStart, Vector rayDir, Real maxT,
                              bool hasPolygons) {
    for (int i = 0; i < primCount; i++) {
        Real t;
        if (intersectPrimDist(polyVerts2D, &prims[primOffset + i], rayStart, rayDir, maxT, &t,
                              hasPolygons)) {
            if (t < maxT) return true;
        }
    }
    return false;
}

static inline int traverseBvhClosestImpl(const BvhNode *nodes, const BvhPrim *prims,
                                         const BvhVec2 *polyVerts2D, int root, Point rayStart,
                                         Vector rayDir, Vector invDir, Real *bestT,
                                         bool hasPolygons) {
    int bestPrimIdx = -1;
    if (root < 0) return -1;

    int stack[BVH_STACK_SIZE];
    Real stackT[BVH_STACK_SIZE];
    int sp = 0;
    int nodeIdx = root;

    while (true) {
        const BvhNode *node = &nodes[nodeIdx];
        Real tL = BVH_INF, tR = BVH_INF;
        bool hitL = (node->left >= 0) &&
                    intersectAABB6(node->lMinX, node->lMinY, node->lMinZ, node->lMaxX, node->lMaxY,
                                   node->lMaxZ, rayStart, invDir, *bestT, &tL);
        bool hitR = (node->right >= 0) &&
                    intersectAABB6(node->rMinX, node->rMinY, node->rMinZ, node->rMaxX, node->rMaxY,
                                   node->rMaxZ, rayStart, invDir, *bestT, &tR);

        if (hitL && node->leftCount > 0) {
            intersectLeafClosest(prims, polyVerts2D, node->left, node->leftCount, rayStart, rayDir,
                                 bestT, &bestPrimIdx, hasPolygons);
            hitL = false;
            if (hitR && tR >= *bestT) hitR = false;
        }
        if (hitR && node->rightCount > 0) {
            intersectLeafClosest(prims, polyVerts2D, node->right, node->rightCount, rayStart,
                                 rayDir, bestT, &bestPrimIdx, hasPolygons);
            hitR = false;
            if (hitL && tL >= *bestT) hitL = false;
        }

        if (hitL && hitR) {
            if (tL <= tR) {
                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = node->right;
                    stackT[sp] = tR;
                    sp++;
                }
                nodeIdx = node->left;
            } else {
                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = node->left;
                    stackT[sp] = tL;
                    sp++;
                }
                nodeIdx = node->right;
            }
        } else if (hitL) {
            nodeIdx = node->left;
        } else if (hitR) {
            nodeIdx = node->right;
        } else {
            bool foundNext = false;
            while (sp > 0) {
                sp--;
                if (stackT[sp] < *bestT) {
                    nodeIdx = stack[sp];
                    foundNext = true;
                    break;
                }
            }
            if (!foundNext) break;
        }
    }
    return bestPrimIdx;
}

static inline bool traverseBvhAnyHitImpl(const BvhNode *nodes, const BvhPrim *prims,
                                         const BvhVec2 *polyVerts2D, int root, Point rayStart,
                                         Vector rayDir, Vector invDir, Real maxT,
                                         bool hasPolygons) {
    if (root < 0) return false;

    int stack[BVH_STACK_SIZE];
    int sp = 0;
    int nodeIdx = root;

    while (true) {
        const BvhNode *node = &nodes[nodeIdx];
        Real tL = BVH_INF, tR = BVH_INF;
        bool hitL = (node->left >= 0) &&
                    intersectAABB6(node->lMinX, node->lMinY, node->lMinZ, node->lMaxX, node->lMaxY,
                                   node->lMaxZ, rayStart, invDir, maxT, &tL);
        bool hitR = (node->right >= 0) &&
                    intersectAABB6(node->rMinX, node->rMinY, node->rMinZ, node->rMaxX, node->rMaxY,
                                   node->rMaxZ, rayStart, invDir, maxT, &tR);

        if (hitL && node->leftCount > 0) {
            if (anyHitLeaf(prims, polyVerts2D, node->left, node->leftCount, rayStart, rayDir, maxT,
                           hasPolygons)) {
                return true;
            }
            hitL = false;
        }
        if (hitR && node->rightCount > 0) {
            if (anyHitLeaf(prims, polyVerts2D, node->right, node->rightCount, rayStart, rayDir,
                           maxT, hasPolygons)) {
                return true;
            }
            hitR = false;
        }

        if (hitL && hitR) {
            if (sp < BVH_STACK_SIZE) stack[sp++] = node->right;
            nodeIdx = node->left;
        } else if (hitL) {
            nodeIdx = node->left;
        } else if (hitR) {
            nodeIdx = node->right;
        } else {
            if (sp == 0) break;
            nodeIdx = stack[--sp];
        }
    }
    return false;
}

BvhHitResult bvhIntersectClosest(const SceneBvh *bvh, const ReversedRay *ray) {
    BvhHitResult miss = {{false, INFINITY, {0, 0, 0}}, NULL, -1};
    if (bvh == NULL || bvh->root < 0) return miss;

    Point rayStart = ray->start;
    Vector rayDir = ray->direction;
    Vector invDir = safeInvDir(rayDir);
    Real bestT = BVH_INF;

    int bestPrimIdx = bvh->hasPolygons
                          ? traverseBvhClosestImpl(bvh->nodes, bvh->prims, bvh->polyVerts2D,
                                                   bvh->root, rayStart, rayDir, invDir, &bestT,
                                                   true)
                          : traverseBvhClosestImpl(bvh->nodes, bvh->prims, bvh->polyVerts2D,
                                                   bvh->root, rayStart, rayDir, invDir, &bestT,
                                                   false);

    if (bestPrimIdx < 0) return miss;

    const BvhPrim *prim = &bvh->prims[bestPrimIdx];
    Vector n;
    if (prim->type == BVH_PRIM_SPHERE) {
        Point p = vecAdd(rayStart, vecMultiply(bestT, rayDir));
        n = vecMultiply(prim->b.z, vecMinus(p, prim->a)); // precomputed 1 / radius
    } else {
        n = prim->normal;
    }

    BvhHitResult hit;
    hit.result = (CollideResult){true, bestT, n};
    hit.object = bvh->objects[prim->objIdx];
    hit.objIdx = prim->objIdx;
    return hit;
}

bool bvhIntersectAnyHit(const SceneBvh *bvh, const ReversedRay *ray, Real maxT) {
    if (bvh == NULL || bvh->root < 0 || maxT <= BVH_T_EPS) return false;

    Point rayStart = ray->start;
    Vector rayDir = ray->direction;
    Vector invDir = safeInvDir(rayDir);

    return bvh->hasPolygons
               ? traverseBvhAnyHitImpl(bvh->nodes, bvh->prims, bvh->polyVerts2D, bvh->root,
                                       rayStart, rayDir, invDir, maxT, true)
               : traverseBvhAnyHitImpl(bvh->nodes, bvh->prims, bvh->polyVerts2D, bvh->root,
                                       rayStart, rayDir, invDir, maxT, false);
}

bool bvhHasSssBlas(const SceneBvh *bvh, int objIdx) {
    return bvh != NULL && objIdx >= 0 && objIdx < bvh->objectCount &&
           bvh->objSssBlasRoot != NULL && bvh->objSssBlasRoot[objIdx] >= 0;
}

Real bvhIntersectSssObject(const SceneBvh *bvh, int objIdx, const ReversedRay *ray, Real maxT) {
    if (!bvhHasSssBlas(bvh, objIdx)) return INFINITY;

    int blasRoot = bvh->objSssBlasRoot[objIdx];
    Point rayStart = ray->start;
    Vector rayDir = ray->direction;
    Vector invDir = safeInvDir(rayDir);

    // The AABB entry test is strict (tmin < maxT); round a finite walkDistance limit up by
    // one representable value so a boundary right at walkDistance is still found (matches GPUbaseline).
    Real bestT = isfinite(maxT) ? rmin(bvhNextafter(maxT, BVH_INF), BVH_INF) : BVH_INF;

    int hitPrim = bvh->hasPolygons
                      ? traverseBvhClosestImpl(bvh->sssNodes, bvh->sssPrims, bvh->polyVerts2D,
                                               blasRoot, rayStart, rayDir, invDir, &bestT, true)
                      : traverseBvhClosestImpl(bvh->sssNodes, bvh->sssPrims, bvh->polyVerts2D,
                                               blasRoot, rayStart, rayDir, invDir, &bestT, false);

    return (hitPrim >= 0) ? bestT : INFINITY;
}
