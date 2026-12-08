#ifndef SCENE_INTERNAL_H
#define SCENE_INTERNAL_H

#include "base.h"
#include "object.h"
#include "shapes.h"

typedef enum {
    PT_SHAPE_UNKNOWN = 0,
    PT_SHAPE_TRIANGLE,
    PT_SHAPE_SPHERE,
    PT_SHAPE_CONVEX_POLYGON,
    PT_SHAPE_POLYGON,
    PT_SHAPE_GROUP
} PtShapeKind;

/* Shape inspection */
PtShapeKind ptGetShapeKind(const Shape *shape);
void ptGetTriangleData(const Shape *shape, Point *p1, Point *p2, Point *p3, Vector *normal);
void ptGetSphereData(const Shape *shape, Point *center, Real *radius);
void ptGetConvexPolygonData(const Shape *shape, const Point **vertexes, int *count, Vector *normal);
void ptGetPolygonData(const Shape *shape, const Real **vertexes2D, int *count, Point *p0,
                      Vector *normal, Vector *axisI, Vector *axisJ);
void ptGetGroupData(const Shape *shape, Shape *const **elements, int *count);

/* Object inspection */
const Shape *ptGetObjectShape(const Object *obj);

#endif
