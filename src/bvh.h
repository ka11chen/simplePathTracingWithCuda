#ifndef BVH_H
#define BVH_H

#include "base.h"
#include "object.h"
#include "shapes.h"
#include <stdbool.h>

typedef struct SceneBvh SceneBvh;

typedef struct {
    CollideResult result;
    Object *object;
    int objIdx;
} BvhHitResult;

// Build single-level scene BVH and per-object SSS BLASes for half-transparent objects.
// Borrows `objects`; the caller must keep `objects` alive while SceneBvh is used.
SceneBvh *buildSceneBvh(Object **objects);

void destroySceneBvh(SceneBvh *bvh);

// Closest-hit query against the scene BVH.
BvhHitResult bvhIntersectClosest(const SceneBvh *bvh, const ReversedRay *ray);

// Any-hit occlusion query against the scene BVH for hits strictly closer than `maxT`.
bool bvhIntersectAnyHit(const SceneBvh *bvh, const ReversedRay *ray, Real maxT);

// Closest-hit query against object `objIdx`'s SSS BLAS, clipped at `maxT`.
// Returns hit distance (<= maxT) if found, or INFINITY if no boundary hit within `maxT`.
Real bvhIntersectSssObject(const SceneBvh *bvh, int objIdx, const ReversedRay *ray, Real maxT);

// Returns true if object `objIdx` has a built SSS BLAS.
bool bvhHasSssBlas(const SceneBvh *bvh, int objIdx);

#endif
