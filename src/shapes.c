#include "shapes.h"
#include "base.h"
#include "dynamicArray.h"
#include "random.h"
#include "scene_internal.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/*
 * @author seaofvoices
 * @brief Gives the definition of shape and default shapes.
 */

typedef struct Shape {
    CollideResult (*detectCollide)(struct Shape *, ReversedRay *);
    void (*destroySelf)(struct Shape *);
    Point (*randomPoint)(struct Shape *, MT19937 *mt);
    Real (*PDFofPoint)(struct Shape *, Point point);
    Vector (*NormalVectorOfPoint)(struct Shape *, Point point);
} Shape;

typedef struct Triangle {
    Shape shape;
    Point p1, p2, p3;
    Vector normal;
} Triangle;

typedef struct Sphere {
    Shape shape;
    Point center;
    Real radius;
} Sphere;

typedef struct ConvexPolygon {
    Shape shape;
    Point *vertexes;
    Vector normal;
} ConvexPolygon;

typedef struct P2 {
    Real x, y;
} P2;

typedef struct Polygon {
    Shape shape;
    P2 *vertexes;
    Point p0;
    Vector normal;
    Vector i, j;
} Polygon;

typedef struct Group {
    Shape shape;
    Shape **elements;
} Group;

static inline CollideResult getCollideResult(bool collide, Real t, Vector normalVector) {
    return (CollideResult){collide, t, normalVector};
}

static inline CollideResult notCollide() {
    return (CollideResult){false, INFINITY, (Vector){0, 0, 0}};
}

static inline Shape getShape(CollideResult (*detectCollide)(Shape *, ReversedRay *),
                             void (*destroySelf)(Shape *), Point (*randomPoint)(Shape *, MT19937 *),
                             Real (*PDFofPoint)(Shape *, Point),
                             Vector (*NormalVectorOfPoint)(Shape *, Point)) {
    return (Shape){detectCollide, destroySelf, randomPoint, PDFofPoint, NormalVectorOfPoint};
}

static CollideResult detectTriangleCollide(Shape *self, ReversedRay *ray) {
    CollideResult result = {false, INFINITY};
    /*
     * Möller-Trumbore intersection algorithm
     * Parametrize the triangle with T(u, v) and the points lies in the triangle can be expressed as
     * T(u, v) = uA + vB + P, u + v <= 1, 0 <= u, v <= 1 where A, B, P represent two side vector and
     * one vertex, respectively.
     * Then, let line be L(t) = O + tD we have O + tD = uA + vB + P. Since there are three unknowns
     * and three equations t, u, v can thus be solved.
     */

    Triangle *tri = (Triangle *)self;
    Vector A = vecMinus(tri->p2, tri->p1);
    Vector B = vecMinus(tri->p3, tri->p1);
    Vector W = vecMinus(ray->start, tri->p1); // let W = O - P
    Vector D = ray->direction;

    /*
     * O.x + D.x t = A.x u + B.x v + P.x => A.x u + B.x v - D.x t = O.x - P.x = W.x
     * Similarly we have other two equations, and thus Delta
     *     | A.x B.x -D.x |       | W.x B.x -D.x |
     * D = | A.y B.y -D.y |, Du = | W.y B.y -D.y |, etc.
     *     | A.z B.z -D.z |       | W.z B.z -D.z |
     */

    Real delta = A.x * B.y * (-D.z) + A.z * B.x * (-D.y) + A.y * B.z * (-D.x) - A.z * B.y * (-D.x) -
                 A.x * B.z * (-D.y) - A.y * B.x * (-D.z);
    if (rabs(delta) < error) return result;

    Real deltaU = W.x * B.y * (-D.z) + W.z * B.x * (-D.y) + W.y * B.z * (-D.x) -
                  W.z * B.y * (-D.x) - W.x * B.z * (-D.y) - W.y * B.x * (-D.z);
    Real u = deltaU / delta;
    if (u < 0 || u > 1) return result;

    Real deltaV = A.x * W.y * (-D.z) + A.z * W.x * (-D.y) + A.y * W.z * (-D.x) -
                  A.z * W.y * (-D.x) - A.x * W.z * (-D.y) - A.y * W.x * (-D.z);
    Real v = deltaV / delta;
    if (v < 0 || v > 1 || u + v > 1) return result;

    Real deltaT = A.x * B.y * W.z + A.z * B.x * W.y + A.y * B.z * W.x - A.z * B.y * W.x -
                  A.x * B.z * W.y - A.y * B.x * W.z;
    Real t = deltaT / delta;
    if (t < 0) return result;

    result = getCollideResult(true, t, tri->normal);

    return result;
}

static void destroyTriangle(Shape *self) { free(self); }

// Triangle cannot be used as light source
Shape *newTriangle(Point p1, Point p2, Point p3) {
    Triangle *tri = malloc(sizeof(*tri));
    if (tri == NULL) {
        fprintf(stderr, "malloc tri failed\n");
        exit(1);
    }
    tri->shape = getShape(detectTriangleCollide, destroyTriangle, NULL, NULL, NULL);
    tri->p1 = p1;
    tri->p2 = p2;
    tri->p3 = p3;
    tri->normal = unitVector(vecCross(vecMinus(p2, p1), vecMinus(p3, p1)));
    return (Shape *)tri;
}

// Returns outward normal vector
static inline Vector normalVectorOfSphere(Sphere *sph, Point p) {
    return unitVector(vecMinus(p, sph->center));
}

static CollideResult detectSphereCollide(Shape *self, ReversedRay *ray) {
    /*
     * Some math.
     * Let R(t) = O + tD = <a + tx, b + ty, c + tz>, center of sphere C = <e, f, g>
     * <a + tx, b + ty, c + tz> - <e, f, g> = <a - e + tx, b - f + ty, c - g + tz>
     * Hence we solve for (a - e + tx)^2 + (b - f + ty)^2 + (c - g + tz)^2 = r^2
     * Let W = O - C = <o, p, q>
     * then (x^2 + y^2 + z^2)t^2 + 2(ox + py + qz)t + (o^2 + p^2 + q^2 - r^2) = 0
     */

    Sphere *sph = (Sphere *)self;

    Vector W = vecMinus(ray->start, sph->center);
    Real A = vecDot(ray->direction, ray->direction);
    Real B = 2 * vecDot(ray->direction, W);
    Real C = vecDot(W, W) - sph->radius * sph->radius;
    Real Delta = B * B - 4 * A * C;
    if (Delta < 0) {
        return notCollide();
    }
    Real t1 = (-B - rsqrt_(Delta)) / (2 * A), t2 = (-B + rsqrt_(Delta)) / (2 * A);
    if (t1 < 0 && t2 < 0) {
        return notCollide();
    }
    Real t = t1 < 0 ? t2 : t1;
    Point collidePoint = vecAdd(ray->start, vecMultiply(t, ray->direction));
    return getCollideResult(true, t, normalVectorOfSphere(sph, collidePoint));
}

static void destroySphere(Shape *self) { free(self); }

// choose a ramdom point on sphere
static Point randomPointOnSphere(Shape *self, MT19937 *mt) {
    Sphere *sph = (Sphere *)self;
    Real u = randomReal(mt), v = randomReal(mt);
    Real theta = 2 * M_PI * u;
    Real z = 1 - 2 * v;
    Real sinPhi = rsqrt_(1 - z * z);
    Real x = sinPhi * rcos(theta), y = sinPhi * rsin(theta);
    Vector N = (Vector){x, y, z};
    return vecAdd(sph->center, vecMultiply(sph->radius, N));
}

static Real PDFofPointOnSphere(Shape *self, Point _) {
    Sphere *sph = (Sphere *)self;
    return 1 / (4 * M_PI * sph->radius * sph->radius);
}

static Vector normalVectorOfPointOnSphere(Shape *self, Point p) {
    Sphere *sph = (Sphere *)self;
    return unitVector(vecMinus(p, sph->center));
}

// sphere can be used in light source
Shape *newSphere(Point center, Real radius) {
    Sphere *sph = malloc(sizeof(*sph));
    if (sph == NULL) {
        fprintf(stderr, "malloc sph failed\n");
        exit(1);
    }
    sph->shape = getShape(detectSphereCollide, destroySphere, randomPointOnSphere,
                          PDFofPointOnSphere, normalVectorOfPointOnSphere);
    sph->center = center;
    sph->radius = radius;
    return (Shape *)sph;
}

static CollideResult detectConvexPolygonCollide(Shape *self, ReversedRay *ray) {
    ConvexPolygon *cp = (ConvexPolygon *)self;
    int vertexesCount = getSize(cp->vertexes);
    // First we get the plane of the polygon
    // get the normal vector
    assert(vertexesCount >= 3);
    Vector N = cp->normal;

    // we want to solve the intersection of the plane and the ray
    // the plane can be written as
    // N = <a, b, c>
    // ray.direction = D = <d, e, f>
    // ray.start = O = <p, q, r>
    // N dot <x, y, z> = (ax_0 + by_0 + b_z0) = C
    // => N dot (O + tD) = C
    // N dot O + t (N dot D) = C
    // (C - N dot O) / (N dot D) = t
    // The question is, if N dot D nears 0
    // That the ray just lies on the plane or parallel to the plane
    // we simply count this situation as no collision
    Vector D = ray->direction;
    Vector O = ray->start;
    Real C = vecDot(N, cp->vertexes[0]);
    Real NdotD = vecDot(N, D);
    if (rabs(NdotD) < error) {
        return notCollide();
    }
    Real t = (C - vecDot(N, O)) / NdotD;
    if (t <= error) {
        return notCollide();
    }
    Point P = vecAdd(O, vecMultiply(t, D));
    // Now we have converted this problem into if a point is in the convex polygon
    for (int i = 0; i < vertexesCount; i++) {
        // Since it's an convex polygon, we see if the point is on the left side of every edge
        Point P1 = cp->vertexes[i];
        Point P2 = cp->vertexes[(i + 1) % vertexesCount];
        // E is the vector from start point to intersection P
        Vector E = vecMinus(P, P1);
        // E1 is the polygon's ith edge
        Vector E1 = vecMinus(P2, P1);
        Vector crossResult = vecCross(E1, E);
        if (vecDot(crossResult, N) < 0) {
            return notCollide();
        }
    }
    return getCollideResult(true, t, cp->normal);
}

static void destroyConvexPolygon(Shape *self) {
    ConvexPolygon *cp = (ConvexPolygon *)self;
    freeDynamicArray(cp->vertexes);
    free(self);
}

static Vector normalVectorOfPolygon(Point *vertexes) {
    int vertexesCount = getSize(vertexes);
    Vector N = {NAN, NAN, NAN}; // theoretically N should not be this after the loop
    // we iterate the vertexes and find the vertexes that are not in a single line
    for (int i = 0; i < vertexesCount; i++) {
        Point p1 = vertexes[i];
        Point p2 = vertexes[(i + 1) % vertexesCount];
        Point p3 = vertexes[(i + 2) % vertexesCount];
        Vector e1 = vecMinus(p2, p1);
        Vector e2 = vecMinus(p3, p1);
        N = vecCross(e1, e2);
        if (lengthOf(N) > 1e-5) break;
    }

    // For a concave polygon the three vertexes above may sit on a reflex corner, which flips N.
    // Newell's method gives the area-weighted normal, whose direction is always the one implied
    // by the vertex order (counter-clockwise = front). Use it only to fix the sign of N.
    Vector newell = {0, 0, 0};
    for (int i = 0; i < vertexesCount; i++) {
        Point a = vertexes[i];
        Point b = vertexes[(i + 1) % vertexesCount];
        newell.x += (a.y - b.y) * (a.z + b.z);
        newell.y += (a.z - b.z) * (a.x + b.x);
        newell.z += (a.x - b.x) * (a.y + b.y);
    }
    if (vecDot(N, newell) < 0) N = vecNegative(N);

    return unitVector(N);
}

// convex polygon cannot be used in light source
Shape *newConvexPolygon(Point *vertexes) {
    ConvexPolygon *cp = malloc(sizeof(*cp));
    if (cp == NULL) {
        fprintf(stderr, "malloc cp failed\n");
        exit(1);
    }
    cp->shape = getShape(detectConvexPolygonCollide, destroyConvexPolygon, NULL, NULL, NULL);
    cp->vertexes = newDynamicArray(getSize(vertexes), Point);

    int vertexesCount = getSize(cp->vertexes);
    assert(vertexesCount >= 3);
    memcpy(cp->vertexes, vertexes, sizeof(Point) * vertexesCount);

    Vector N = normalVectorOfPolygon(vertexes);
    cp->normal = N;

    return (Shape *)cp;
}

static inline bool rayXsegmentIntersection(P2 O, P2 A, P2 B) {
    // express O as <O.x, O.y> then the ray is <O.x + t, O.y>
    // we first check if y is in [A.y, B.y)
    if ((O.y < A.y) == (O.y < B.y)) return false;
    // then check if O.x + t is in [A.x, B.x)
    Real xplust = lerpInterval(A.y, B.y, O.y, A.x, B.x);
    Real t = xplust - O.x;
    if (t < 0) return false;
    return true;
}

static CollideResult detectPolygonCollide(Shape *self, ReversedRay *ray) {
    Polygon *p = (Polygon *)self;
    int vertexesCount = getSize(p->vertexes);
    // First we get the plane of the polygon
    // get the normal vector
    assert(vertexesCount >= 3);
    Vector N = p->normal;

    Vector D = ray->direction;
    Vector O = ray->start;
    Real C = vecDot(N, p->p0);
    Real NdotD = vecDot(N, D);
    if (rabs(NdotD) < error) {
        return notCollide();
    }
    Real t = (C - vecDot(N, O)) / NdotD;
    if (t <= error) {
        return notCollide();
    }

    Point collidePoint = vecAdd(O, vecMultiply(t, D));

    // Now we have converted this problem into if a point is in the polygon
    // first we convert the points into 2d
    Vector displacement = vecMinus(collidePoint, p->p0);
    P2 P = {vecDot(displacement, p->i), vecDot(displacement, p->j)};
    // then we check if this point collide with odd times of edges
    int collideTimes = 0;
    for (int i = 0; i < vertexesCount; i++) {
        P2 p1 = p->vertexes[i];
        P2 p2 = p->vertexes[(i + 1) % vertexesCount];
        bool collide = rayXsegmentIntersection(P, p1, p2);
        if (collide) collideTimes++;
    }
    if (!(collideTimes & 1)) return notCollide();

    return getCollideResult(true, t, p->normal);
}

static void destroyPolygon(Shape *self) {
    Polygon *p = (Polygon *)self;
    freeDynamicArray(p->vertexes);
    free(p);
}

Shape *newPolygon(Point *vertexes) {
    Polygon *p = malloc(sizeof(*p));
    if (p == NULL) {
        fprintf(stderr, "malloc p failed\n");
        exit(1);
    }
    int vertexesCount = getSize(vertexes);
    assert(vertexesCount >= 3);

    p->shape = getShape(detectPolygonCollide, destroyPolygon, NULL, NULL, NULL);
    p->p0 = vertexes[0];

    // note that N is normalized here
    Vector N = normalVectorOfPolygon(vertexes);
    p->normal = N;
    p->i = unitVector(vecMinus(vertexes[1], vertexes[0]));
    p->j = vecCross(N, p->i);
    p->vertexes = newDynamicArray(vertexesCount, P2);

    for (int i = 0; i < vertexesCount; i++) {
        Vector displacement = vecMinus(vertexes[i], p->p0);
        p->vertexes[i] = (P2){vecDot(displacement, p->i), vecDot(displacement, p->j)};
    }

    return (Shape *)p;
}

static CollideResult detectGroupCollide(Shape *self, ReversedRay *ray) {
    Group *group = (Group *)self;
    int shapesCount = getSize(group->elements);
    CollideResult firstCollideObjectResult = notCollide();
    for (int i = 0; i < shapesCount; i++) {
        CollideResult curResult = group->elements[i]->detectCollide(group->elements[i], ray);
        if (curResult.distance <= firstCollideObjectResult.distance) {
            firstCollideObjectResult = curResult;
        }
    }
    return firstCollideObjectResult;
}

void destroyGroup(Shape *self) {
    Group *group = (Group *)self;
    int shapesCount = getSize(group->elements);
    for (int i = 0; i < shapesCount; i++) {
        group->elements[i]->destroySelf(group->elements[i]);
    }
    freeDynamicArray(group->elements);
    free(group);
}

// group cannot be used in light source
Shape *newGroup(Shape **elements) {
    Group *group = malloc(sizeof(*group));
    if (group == NULL) {
        fprintf(stderr, "malloc group failed\n");
        exit(1);
    }
    group->elements = newDynamicArray(getSize(elements), Shape *);
    memcpy(group->elements, elements, sizeof(Shape *) * getSize(elements));
    group->shape = getShape(detectGroupCollide, destroyGroup, NULL, NULL, NULL);
    return (Shape *)group;
}

// provide a uniform api to others to detect collide
CollideResult detectCollide(Shape *self, ReversedRay *ray) {
    return self->detectCollide(self, ray);
}

// provide a uniform api to others to destroy a shape
void destroyShape(Shape *self) { self->destroySelf(self); }

// provide a uniform api to others to randomly choose a point on the surface
Point randomPoint(Shape *self, MT19937 *mt) { return self->randomPoint(self, mt); }

// provide a uniform api to others to get pdf of a point on surface from the shape
Real PDFofPoint(Shape *self, Point point) { return self->PDFofPoint(self, point); }

// provide a uniform api to others to get normal vector of a point on surface from the shape
Vector NormalVectorOfPoint(Shape *self, Point point) {
    return self->NormalVectorOfPoint(self, point);
}

PtShapeKind ptGetShapeKind(const Shape *shape) {
    if (shape == NULL) return PT_SHAPE_UNKNOWN;
    if (shape->detectCollide == detectTriangleCollide) return PT_SHAPE_TRIANGLE;
    if (shape->detectCollide == detectSphereCollide) return PT_SHAPE_SPHERE;
    if (shape->detectCollide == detectConvexPolygonCollide) return PT_SHAPE_CONVEX_POLYGON;
    if (shape->detectCollide == detectPolygonCollide) return PT_SHAPE_POLYGON;
    if (shape->detectCollide == detectGroupCollide) return PT_SHAPE_GROUP;
    return PT_SHAPE_UNKNOWN;
}

void ptGetTriangleData(const Shape *shape, Point *p1, Point *p2, Point *p3, Vector *normal) {
    const Triangle *tri = (const Triangle *)shape;
    *p1 = tri->p1;
    *p2 = tri->p2;
    *p3 = tri->p3;
    *normal = tri->normal;
}

void ptGetSphereData(const Shape *shape, Point *center, Real *radius) {
    const Sphere *sph = (const Sphere *)shape;
    *center = sph->center;
    *radius = sph->radius;
}

void ptGetConvexPolygonData(const Shape *shape, const Point **vertexes, int *count, Vector *normal) {
    const ConvexPolygon *cp = (const ConvexPolygon *)shape;
    *vertexes = cp->vertexes;
    *count = getSize(cp->vertexes);
    *normal = cp->normal;
}

void ptGetPolygonData(const Shape *shape, const Real **vertexes2D, int *count, Point *p0,
                      Vector *normal, Vector *axisI, Vector *axisJ) {
    const Polygon *p = (const Polygon *)shape;
    *vertexes2D = (const Real *)p->vertexes;
    *count = getSize(p->vertexes);
    *p0 = p->p0;
    *normal = p->normal;
    *axisI = p->i;
    *axisJ = p->j;
}

void ptGetGroupData(const Shape *shape, Shape *const **elements, int *count) {
    const Group *g = (const Group *)shape;
    *elements = g->elements;
    *count = getSize(g->elements);
}
