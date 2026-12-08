#include "render.h"
#include "base.h"
#include "lightSource.h"
#include "object.h"
#include "random.h"
#include "shapes.h"
#include <assert.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * @author seaofvoices
 * @brief The main logic to make all the things come true. Simulate the phsical world and project it
 * onto the screen.
 */

static const Real startWavelength = 390;
static const Real endWavelength = 790;

typedef struct VirtualScreen {
    ScreenColor *buffer;
    unsigned long long *renderCount;
    ColorXYZ *mean;
    int width, height;
} VirtualScreen;

static void mallocFailedExit() {
    fprintf(stderr, "malloc new screen failed\n");
    exit(1);
}

VirtualScreen *newScreen(int width, int height) {
    VirtualScreen *result = malloc(sizeof(*result));
    if (result == NULL) mallocFailedExit();

    result->width = width;
    result->height = height;

    result->buffer = calloc(width * height, sizeof(*result->buffer));
    if (result->buffer == NULL) mallocFailedExit();

    result->renderCount = calloc(width * height, sizeof(*result->renderCount));
    if (result->renderCount == NULL) mallocFailedExit();
    result->mean = calloc(width * height, sizeof(*result->mean));
    if (result->mean == NULL) mallocFailedExit();

    return result;
}

void destroyScreen(VirtualScreen *screen) {
    free(screen->buffer);
    free(screen->mean);
    free(screen->renderCount);
    free(screen);
    return;
}

int getScreenWidth(VirtualScreen *vs) { return vs->width; }

int getScreenHeight(VirtualScreen *vs) { return vs->height; }

uint32_t getPixel(VirtualScreen *vs, int i) { return vs->buffer[i].pixel; }

ColorXYZ getMeanXYZ(VirtualScreen *vs, int i) { return vs->mean[i]; }

uint32_t *getBuffer(VirtualScreen *vs) { return (uint32_t *)vs->buffer; }

int getIndex(VirtualScreen *vs, int x, int y) { return (vs->height - y - 1) * vs->width + x; }

int getX(VirtualScreen *vs, int i) { return i % vs->width; }

int getY(VirtualScreen *vs, int i) { return vs->height - (i / vs->width) - 1; }

// update the color of screen and update the error of such pixel
static inline void updateScreen(VirtualScreen *vs, int x, int y, ColorXYZ color) {
    // online mean update
    // Welford's algorithm
    int i = getIndex(vs, x, y);
    int n = ++vs->renderCount[i];

    Real dX = color.X - vs->mean[i].X;
    Real dY = color.Y - vs->mean[i].Y;
    Real dZ = color.Z - vs->mean[i].Z;
    vs->mean[i].X += dX / n;
    vs->mean[i].Y += dY / n;
    vs->mean[i].Z += dZ / n;
    vs->buffer[i] = XYZtoRGB(vs->mean[i]);
}

// to avoid collide with the same object again, we move a little from the collide point
static inline Point fixedNextStart(Point curPoint, Vector N, bool transmission) {
    static const Real moveEpsilon = 1e-4;
    if (!transmission) return (Point)vecAdd(curPoint, vecMultiply(moveEpsilon, N));
    return (Point)vecAdd(curPoint, vecMultiply(-moveEpsilon, N));
}

static inline Vector GGXVectorSample(MT19937 *mt, Real alpha) {
    Real u1 = randomReal(mt), u2 = randomReal(mt);
    Real theta = 2 * M_PI * u1;
    Real cosPhi = rsqrt_((1 - u2) / (1 + (alpha * alpha - 1) * u2));
    Real sinPhi = rsqrt_(fmax(0, 1 - cosPhi * cosPhi));
    // <cos theta sinPhi, sin theta sin phi, cos phi>
    return (Vector){rcos(theta) * sinPhi, rsin(theta) * sinPhi, cosPhi};
}

static inline Vector cosineVectorSample(MT19937 *mt) {
    // first we generate a random point within a circle (uniformly)
    // To convert this into distribution of probabilty, we find the probability near
    // center of the circle (within 0 <= d <= r): (pi*r^2) / (piR^2) we want to use a
    // uniform distributed variable u1 to decide if the point is in such area, so u =
    // (r/R)^2, r = Rrsqrt(u)
    // https://stackoverflow.com/questions/5837572/generate-a-random-point-within-a-circle-uniformly
    Real u1 = randomReal(mt), u2 = randomReal(mt);
    Real sinPhi = rsqrt_(1 - u1), theta = 2 * M_PI * u2;

    // then we shall project it onto an sphere, then we get the cosine distribution
    // normally suppose the normal vector point towards z-axis, then base on spherical
    // coordinate <1, theta, phi> <=> <rcos(theta)rsin(phi), rsin(theta)rsin(phi), rcos(phi)>
    // where rsin(phi) is rsqrt(1 - r^2), or rsqrt(1 - u1)
    Vector local = {rcos(theta) * sinPhi, rsin(theta) * sinPhi, rsqrt_(u1)};
    return local;
}

typedef struct {
    CollideResult firstCollideObjectResult;
    Object *firstCollideObject;
    int firstCollideObjIdx;
} SingleRayCollideObjectResult;

static inline SingleRayCollideObjectResult singleRayCollideObject(Object **objects,
                                                                  const SceneBvh *bvh,
                                                                  ReversedRay *ray) {
    if (bvh != NULL) {
        BvhHitResult hit = bvhIntersectClosest(bvh, ray);
        return (SingleRayCollideObjectResult){hit.result, hit.object, hit.objIdx};
    }

    // test the first object to touch, ignore light source
    int objectsCount = getSize(objects);

    CollideResult firstCollideObjectResult = {false, INFINITY};
    Object *firstCollideObject = NULL;
    int firstCollideObjIdx = -1;
    for (int i = 0; i < objectsCount; i++) {
        CollideResult collideResult = collideObject(objects[i], ray);
        if (!collideResult.collide) continue;
        if (collideResult.distance <= firstCollideObjectResult.distance) {
            firstCollideObjectResult = collideResult;
            firstCollideObject = objects[i];
            firstCollideObjIdx = i;
        }
    }

    return (SingleRayCollideObjectResult){firstCollideObjectResult, firstCollideObject,
                                          firstCollideObjIdx};
}

typedef struct {
    CollideLightSourceResult firstCollideSourceResult;
    LightSource *firstCollideSource;
} SingleRayCollideSourceResult;

static inline SingleRayCollideSourceResult singleRayCollideSource(LightSource **sources,
                                                                  ReversedRay *ray) {
    int sourcesCount = getSize(sources);
    // then we do the same on light source
    CollideLightSourceResult firstCollideSourceResult = {false, INFINITY, {0, 0, 0}, 0};
    LightSource *firstCollideSource = NULL;
    for (int i = 0; i < sourcesCount; i++) {
        CollideLightSourceResult collideResult = collideLightSource(sources[i], ray);
        if (!collideResult.collide) continue;
        if (collideResult.distance <= firstCollideSourceResult.distance) {
            firstCollideSourceResult = collideResult;
            firstCollideSource = sources[i];
        }
    }
    return (SingleRayCollideSourceResult){firstCollideSourceResult, firstCollideSource};
}

static inline Vector getRefractionDirection(Real n1R, Real n2R, Real cosTheta1, Vector I,
                                            Vector N) {
    /*
     * We simply assume that
     * >> I = <rsin(Theta1), -rcos(Theta1)>
     * >> O = <rsin(Theta2), -rcos(Theta2)>
     * >> N = <0, 1>
     *
     * Since there exist a simple rotating Jacobian that rotate these vectors to world,
     * we simply use these simplified vectors to do linear combinations and the results won't
     * change
     *
     * With snell's law, n1 rsin(Theta1) = n2 rsin(Theta2)
     *
     * Hence,
     * >> (n1/n2)rsin(Theta1) = rsin(Theta2)
     * we take relative refractivity as eta
     * >> eta * rsin(Theta1) = rsin(Theta2)
     * >> eta^2(1 - cos^2(Theta1)) = (1 - cos^2(Theta2))
     * >> rsqrt(1 - eta^2(1 - cos^2(Theta1))) = rcos(Theta2)
     *
     * We first do the cosine part
     * >> -rsqrt(1 - eta^2(1 - cos^2(Theta1))) N
     *
     * Then the sine part
     * >> eta * I + eta * rcos(Theta1) N
     * Sum up the reault
     * >> eta * I + (eta * rcos(Theta1) - rsqrt(1 - eta^2(1 - cos^2(Theta1))))N
     */
    Real eta = n1R / n2R;
    Real eta2 = eta * eta;
    Real sin2Theta1 = fmax(1 - cosTheta1 * cosTheta1, 0);
    Real coefficientOfSecondPart = eta * cosTheta1 - rsqrt_(fmax(0, 1 - eta2 * sin2Theta1));
    Vector O = vecAdd(vecMultiply(eta, I), vecMultiply(coefficientOfSecondPart, N));
    return O;
}

static inline Real getGeometryTermDenom(Real NdotL, Real NdotV, Real alpha) {
    Real alpha2 = alpha * alpha;
    Real NdotV2 = NdotV * NdotV;
    Real NdotL2 = NdotL * NdotL;
    return (NdotL * rsqrt_(alpha2 + (1 - alpha2) * NdotV2) +
            NdotV * rsqrt_(alpha2 + (1 - alpha2) * NdotL2));
}

static inline Real getGeometryTerm(Real NdotV, Real NdotL, Real alpha) {
    Real absNdotV = rabs(NdotV);
    Real absNdotL = rabs(NdotL);
    return 2 * absNdotV * absNdotL / getGeometryTermDenom(absNdotL, absNdotV, alpha);
}

typedef struct {
    Real scalingFactor;
    ReversedRay nxtRay;
    Complex n1, n2;
    Vector l, v, N;
    Point collidePoint;
    bool isSpecularBounce;
} NextSimulationData;

// Sample through BRDF
static inline NextSimulationData sampleBRDF(Vector m, Vector v, Vector N, Real alpha, Real F,
                                            Point collidePoint, ReversedRay currentRay) {
    Vector l = vecMinus(vecMultiply(2 * vecDot(v, m), m), v); // direction of reflection
    // Cook-Torrance's BRDF
    // calculate V * (v dot h) / (n dot h) part = DG / PDF
    Real NdotV = vecDot(N, v);
    Real NdotL = vecDot(N, l);
    Real NdotM = vecDot(N, m);
    Real MdotV = vecDot(m, v);

    static const Real error = 1e-6;

    // light goes below the surface is invalid
    if (NdotV <= error || NdotL <= error || NdotM <= error) {
        return (NextSimulationData){0};
    }

    // calculating 4 * Fterm * Vterm * (N dot L) * (V dot H) / (N dot H)
    // Using highly-correlated Smith's model
    Real denom = getGeometryTermDenom(NdotL, NdotV, alpha);
    Real scalingFactor = F * (2.0 * NdotL * MdotV) / (denom * NdotM);

    Vector nxtDirection = l;
    Point nxtStart = fixedNextStart(collidePoint, N, false);
    ReversedRay nxtRay = getRay(nxtStart, nxtDirection, currentRay.wavelength);

    return (NextSimulationData){scalingFactor, nxtRay};
}

// similar to sample refraction, we have to switch to this branch instead of using sampleBRDF when
// the roughness (alpha) is to small, or the surface is too smooth. In such case the PDF of ggx
// sampling will approaches to infinity.
static inline NextSimulationData sampleSpecular(Vector N, Vector v, Real F, Point collidePoint,
                                                ReversedRay currentRay) {
    Vector l = vecMinus(vecMultiply(2 * vecDot(v, N), N), v);
    Vector nxtStart = fixedNextStart(collidePoint, N, false);
    ReversedRay nxtRay = getRay(nxtStart, l, currentRay.wavelength);

    return (NextSimulationData){F, nxtRay};
}

static inline NextSimulationData sampleBTDF(Vector N, Vector v, Vector m, Real alpha, Real F,
                                            Point collidePoint, ReversedRay ray, Complex n1,
                                            Complex n2) {
    // BTDF
    // calculate (v dot m)G / ((v dot n) (n dot m))
    Vector I = ray.direction;
    Real n1R = n1.R;
    Real n2R = n2.R;

    // do not need refraction
    
    if (rabs(n1R - n2R) < error) {
        Vector nxtDirection = ray.direction;
        Point nxtStart = fixedNextStart(collidePoint, N, true);
        ReversedRay nxtRay = getRay(nxtStart, nxtDirection, ray.wavelength);
        return (NextSimulationData){1, nxtRay};
    }
    

    Real cosTheta1 = vecDot(m, v); // cosine of incident angle
    Vector l = getRefractionDirection(n1R, n2R, cosTheta1, I, m);
    Real NdotL = vecDot(N, l); // left
    Real NdotV = vecDot(N, v);
    Real NdotM = vecDot(N, m);

    // check if this refraction is valid
    // 1. n dot l must <= 0 to ensure the reversed ray goes through the macrosurface
    // 2. n dot v must >= 0 to ensure the reversed ray comes from the right direction
    // 3. n dot m must >= 0 to ensure the microsurface sampled correctly
    if (NdotL >= -error || NdotV <= error || NdotM <= error) {
        return (NextSimulationData){0};
    }

    Real MdotL = vecDot(m, l);
    Real MdotV = vecDot(m, v);

    // check the ray actually goes through the microsurface
    if (MdotL * MdotV >= -error) {
        return (NextSimulationData){0};
    }

    // N dot L is natrally negative, and we shall use its absolute value in calculation
    Real absNdotL = rabs(NdotL);
    Real absMdotV = rabs(MdotV);

    // calculate Geometry term
    Real GTermDenom = getGeometryTermDenom(absNdotL, NdotV, alpha);
    Real GTerm = (2 * NdotV * absNdotL) / GTermDenom;

    // final factor is (m dot v)G(1-F) / (n dot v * n dot m)
    Real eta = n1R / n2R;
    Real scalingFactor = (1 - F) * eta * eta * (absMdotV * GTerm) / (NdotV * NdotM);
    Point nxtStart = fixedNextStart(collidePoint, N, true);
    ReversedRay nxtRay = getRay(nxtStart, l, ray.wavelength);

    return (NextSimulationData){scalingFactor, nxtRay};
}

// sample the next direction (nxtRay) and scaling factor through regular refraction to avoid
// accuracy error in ggx and BTDF
// if roughness is exactly 0 then pdf at N = M will approaches infinity, which is the main reason we
// cannot use that method
static inline NextSimulationData sampleRefraction(Vector N, Vector v, Real F, Point collidePoint,
                                                  ReversedRay ray, Complex n1, Complex n2) {
    // get the direction of refraction ray
    Real n1R = n1.R;
    Real n2R = n2.R;
    Real cosTheta1 = vecDot(v, N);
    Vector I = ray.direction;
    Vector l = getRefractionDirection(n1R, n2R, cosTheta1, I, N);

    // we move a little bit from the surface so that the ray will not be captured by the same object
    // or surface again immediately
    Point nxtStart = fixedNextStart(collidePoint, N, true);
    ReversedRay nxtRay = getRay(nxtStart, l, ray.wavelength);

    Real eta = n1R / n2R;

    // the spherical angle of the refraction is "compressed", so we have to compensate that by
    // giving a factor eta^2
    return (NextSimulationData){eta * eta, nxtRay};
}

// calculate the F term
static inline Real getFresnelTerm(Complex n1, Complex n2, Real cosTheta) {
    Real cosThetaForF;

    // check total internal reflection
    // if this is triggered, 100% goes into branch reflection
    // metal is neglected since metals won't refract or diffuse
    if (n1.R > n2.R) {
        // TIR need n1 sinTheta >= n2
        // or squared n1^2 sin^2Theta >= n2^2
        Real n1R2 = n1.R * n1.R;
        Real n2R2 = n2.R * n2.R;
        Real sin2Theta = 1 - cosTheta * cosTheta;
        if (n1R2 * sin2Theta >= n2R2) {
            return 1; // TIR means 100% of light reflects
        }
        else {
            // use angle of refraction instead
            // ignore the imaginary part of n since metal does not have refraction
            // since n1 sinTheta1 = n2 sinTheta2 we have sinTheta2 = n1/n2 sinTheta1
            Real sin2Theta2 = n1R2 / n2R2 * sin2Theta;
            cosThetaForF = rsqrt_(fmax(0, 1 - sin2Theta2));
        }
    }
    else {
        cosThetaForF = cosTheta;
    }

    // Schlick's approximation
    // F = F0 + (1 - F0) * y^5
    Real x = cplxModulus(cplxDivide(cplxMinus(n1, n2), cplxAdd(n1, n2)));
    Real F0 = x * x;
    Real y = 1 - cosThetaForF;
    Real y2 = y * y;
    Real y5 = y2 * y2 * y;
    Real F = F0 + (1 - F0) * y5;

    return F;
}

static inline NextSimulationData sampleDiffusion(MT19937 *mt, Vector N, Real F, ReversedRay ray,
                                                 Point collidePoint, Object *firstCollideObject) {

    Vector local = cosineVectorSample(mt);
    Vector nxtDirection = toWorld(local, N);
    Point nxtStart = fixedNextStart(collidePoint, N, false);
    ReversedRay nxtRay = getRay(nxtStart, nxtDirection, ray.wavelength);

    // after diffusion the light should have the color of the material
    Real baseColor = getObjectInsideBaseColor(firstCollideObject, ray.wavelength);
    Real scalingFactor = baseColor * (1 - F);

    return (NextSimulationData){scalingFactor, nxtRay};
}

// This function detects if anything collides before the given distance
// If so, return false, vice versa.
static inline bool visibilityTest(ReversedRay *shadowRay, Real distance, Object **objects,
                                  LightSource **sources, LightSource *src, const SceneBvh *bvh) {
    // visibility test
    if (bvh != NULL) {
        if (bvhIntersectAnyHit(bvh, shadowRay, distance - error)) {
            return false;
        }
    } else {
        for (int i = 0; i < getSize(objects); i++) {
            // any object on the path of light will block the ray
            Real collideObjectDistance = collideObject(objects[i], shadowRay).distance;
            if (collideObjectDistance < distance - error) {
                return false;
            }
        }
    }

    for (int i = 0; i < getSize(sources); i++) {
        if (sources[i] == src) { // to prevent collide with source
            continue;
        }
        if (collideLightSource(sources[i], shadowRay).distance < distance - error) {
            return false;
        }
    }
    return true;
}

// How far before the boundary a random walk stops when it hands the ray back to the main loop.
// It must stay well above the `t <= error` threshold in detectPolygonCollide and
// detectConvexPolygonCollide: with a backstep of exactly `error`, rounding puts about half of the
// exit hits below that threshold, the exit face is skipped and the ray leaves the mesh without
// refraction while still being absorbed by the medium (docs/development/CPU_SSS_POLYGON_BUG.md).
static const Real sssBackstep = 10 * error;

static inline NextSimulationData sampleSSS(Object *obj, int objIdx, Complex n2, Object **objects,
                                           LightSource **sources, const SceneBvh *bvh, MT19937 *mt,
                                           ReversedRay *curRay, bool insideObject) {
    static const int maxDepth = 1e7;
    Real sigmaS = insideObject ? getObjectInsideSigmaS(obj, curRay->wavelength)
                               : getObjectOutsideSigmaS(obj, curRay->wavelength);
    Real k = n2.I;
    Real lambda = curRay->wavelength;
    Real sigmaA = (4 * M_PI * k / lambda) * 1e5; // we also convert sigma_a into 0.1 mm as unit
    Real sigmaT = sigmaA + sigmaS;
    Real albedo = sigmaT > error ? sigmaS / sigmaT : 1.0;
    ReversedRay ray = *curRay;
    Real scalingFactor = 1;
    bool useBlas = bvhHasSssBlas(bvh, objIdx);

    for (int i = 0; i < maxDepth; i++) {
        // sample walk distance first so the SSS BLAS query can be clipped at walkDistance
        Real xi = fmax(error, randomReal(mt)); // to prevent log(0)
        Real walkDistance = sigmaT < error ? INFINITY : (-rlog(xi) / sigmaT);

        Real boundaryDistance = useBlas ? bvhIntersectSssObject(bvh, objIdx, &ray, walkDistance)
                                        : collideObject(obj, &ray).distance;

        // test if this walk collides with something
        bool collideWithBoundary = walkDistance >= boundaryDistance;
        if (collideWithBoundary) {
            // if collide with something then hand it back to the main loop and let it finishes its
            // work
            // to prevent the ray just directly goes out the object, we stop a little before the
            // boundary (see sssBackstep)
            ray.start =
                vecAdd(ray.start, vecMultiply(boundaryDistance - sssBackstep, ray.direction));
            return (NextSimulationData){scalingFactor, ray};
        }

        // decide whether to kill the loop by russian roulette
        // the chance to live is dynamically adjusted
        Real q = albedo; // albedo <= 1
        if (i > 10) {
            q = fmin(albedo, 0.99); // to prevent the ray runs infinitely
        }
        if (randomReal(mt) > q) {
            return (NextSimulationData){0};
        }
        scalingFactor *= (albedo / q);

        // sample next direction through current direction by phase function
        Vector nxtDirection = insideObject
                                  ? sampleObjectInsideNextDirection(obj, ray.direction, mt)
                                  : sampleObjectOutSideNextDirection(obj, ray.direction, mt);
        Point nxtStart = vecAdd(ray.start, vecMultiply(walkDistance, ray.direction));
        ray = getRay(nxtStart, nxtDirection, lambda);
    }
    return (NextSimulationData){0}; // after bouncing maxDepth times, we could ignore that
}

static inline NextSimulationData sampleBSDF(CollideResult *firstCollideObjectResult,
                                            Object *firstCollideObject, int firstCollideObjIdx,
                                            Object **objects, LightSource **sources,
                                            const SceneBvh *bvh, Real *extinctionFactor,
                                            ReversedRay ray, MT19937 *mt) {
    static const NextSimulationData notCollideData = {0};

    Real travelingDistance = firstCollideObjectResult->distance;
    Real scalingFactor = 1;
    Vector d = ray.direction;

    Point collidePoint = vecAdd(ray.start, vecMultiply(travelingDistance, d));

    // Now the normal vector is still point toward outside
    Vector N = firstCollideObjectResult->normalVector;

    // n1 symbolizes the refractivity of the material the reversed ray is currently in
    // n2 symbolizes the refractivity of material on the other side
    bool hitFromInside = vecDot(N, d) > 0;
    Complex n1, n2;
    bool isCurrentHalfTransparent;
    bool isNextHalfTransparent;
    bool isNextFullyTransparent;
    bool isNextMetallic;

    if (hitFromInside) {
        N = vecNegative(N);
        n1 = getObjectInsideRefractiveIndex(firstCollideObject, ray.wavelength);
        n2 = getObjectOutsideRefractiveIndex(firstCollideObject, ray.wavelength);
        isCurrentHalfTransparent = isObjectInsideHalfTransparent(firstCollideObject);
        isNextHalfTransparent = isObjectOutsideHalfTransparent(firstCollideObject);
        isNextFullyTransparent = isObjectOutsideFullyTransparent(firstCollideObject);
        isNextMetallic = isObjectOutsideMetallic(firstCollideObject);
    }
    else {
        n1 = getObjectOutsideRefractiveIndex(firstCollideObject, ray.wavelength);
        n2 = getObjectInsideRefractiveIndex(firstCollideObject, ray.wavelength);
        isCurrentHalfTransparent = isObjectOutsideHalfTransparent(firstCollideObject);
        isNextHalfTransparent = isObjectInsideHalfTransparent(firstCollideObject);
        isNextFullyTransparent = isObjectInsideFullyTransparent(firstCollideObject);
        isNextMetallic = isObjectInsideMetallic(firstCollideObject);
    }

    // after the operations above, the normal vector should point on the side where reversed
    // rays come from

    Vector v = vecNegative(ray.direction); // direction from collide point to observer
    Real roughness = getObjectRoughness(firstCollideObject);
    // By Disney's guidelines we square the roughness here to get alpha
    Real alpha = roughness * roughness;

    Vector m = roughness >= error ? toWorld(GGXVectorSample(mt, alpha), N) : N;
    // calculate F part
    Real VdotM = vecDot(v, m);
    // v dot m must >= 0, or else the sample fails
    // this should not happen (or at least should not happen often) since the sample itself
    // should not sample a microfacet that is inversed
    if (VdotM <= 0) return notCollideData;
    Real cosTheta = VdotM;

    // by Fresnel's Equation, we concluded that F should reflect and 1-F should goes through the
    // surface and so refraction or diffusion
    Real F = getFresnelTerm(n1, n2, cosTheta);

    // here we implement BSDF
    NextSimulationData nxt;
    bool isSpecularBounce = false;

    if (isNextMetallic || randomReal(mt) <= F) {
        // to prevent dividing by 0 error when divided by branch PDF
        if (F < error) return notCollideData;
        if (alpha < error) {
            isSpecularBounce = true;
            nxt = sampleSpecular(N, v, F, collidePoint, ray);
        }
        else {
            nxt = sampleBRDF(m, v, N, alpha, F, collidePoint, ray);
        }

        scalingFactor *= nxt.scalingFactor;
        // since metallic texture won't go into the 1 - F branch so we do have to * F
        if (!isNextMetallic) scalingFactor /= F;
    }
    else {
        // the left branch is 1 - F
        // to prevent dividing by 0 error when divided by branch PDF
        if (1 - F < error) return notCollideData; //

        // both fully transparent and half transparent obejcts need to take BTDF once so they should
        // in the same branch
        if (isNextFullyTransparent || isNextHalfTransparent) {
            // Note that we have returned a value in reflection branch so the proabability of
            // this branch is 1 - F There is no need to * (1 - F) in the result

            if (alpha < error) {
                isSpecularBounce = true;
                nxt = sampleRefraction(N, v, F, collidePoint, ray, n1, n2);
            }
            else {
                nxt = sampleBTDF(N, v, m, alpha, F, collidePoint, ray, n1, n2);
            }

            scalingFactor *= nxt.scalingFactor / (1 - F);
        }
        else {
            // Branch Diffusion, only non-transparent materials need to do this
            nxt = sampleDiffusion(mt, N, F, ray, collidePoint, firstCollideObject);
            scalingFactor *= nxt.scalingFactor / (1 - F);
        }
    }
    if (nxt.scalingFactor == 0) return notCollideData;

    bool transmission = vecDot(N, nxt.nxtRay.direction) < 0;
    Complex IOR = transmission ? n2 : n1;
    // calculate the extinction factor for next ray
    // Beer-Lembert's Law
    // 4pi k / lambda and convert to (10^(-4)m^(-1)) or 0.1mm^(-1) as unit
    *extinctionFactor = 4 * M_PI * IOR.I / ray.wavelength * 1e5;

    bool halfTransparent = transmission ? isNextHalfTransparent : isCurrentHalfTransparent;

    if (halfTransparent) {
        bool endupInside = transmission ? (!hitFromInside) : hitFromInside;
        nxt = sampleSSS(firstCollideObject, firstCollideObjIdx, IOR, objects, sources, bvh, mt,
                        &nxt.nxtRay, endupInside);

        if (nxt.scalingFactor == 0) return notCollideData;
        scalingFactor *= nxt.scalingFactor;
    }

    ReversedRay nxtRay = nxt.nxtRay;
    Vector l = nxtRay.direction;
    return (NextSimulationData){scalingFactor, nxtRay,          n1, n2, l, v, N,
                                collidePoint,  isSpecularBounce};
}

static inline Real getNormalDistributionTerm(Real NdotM, Real alpha) {
    alpha = fmax(alpha, error);
    Real alpha2 = alpha * alpha;
    Real NdotM2 = NdotM * NdotM;
    Real denomPart = (NdotM2 * (alpha2 - 1) + 1);
    return alpha2 / (M_PI * denomPart * denomPart);
}

/*
 * A function that helps distinguish if this event is reflection or refraction, or, simply invalid
 * Return 1 for reflection, 2 for refraction, 0 for invalid
 */
static inline int distinguishReflectionOrRefraction(Vector l, Vector v, Vector N) {
    Real NdotL = vecDot(N, l);
    Real NdotV = vecDot(N, v);
    if (NdotL * NdotV > error) {
        return 1; // reflection
    }
    else if (NdotL * NdotV < -error) {
        return 2;
    }
    return 0; // invalid if the light and the surface are too close
}

static inline Real BSDF(Complex n1, Complex n2, Vector l, Vector v, Vector N, Real alpha,
                        Object *object, Real lambda, bool transmission) {
    if (rabs(n1.R - n2.R) < error) return 0;


    bool metallic = isObjectInsideMetallic(object);
    bool transparent = isObjectInsideTransparent(object);
    // we have to derive m by l, v
    // first we need to check if this is reflection (or diffusion) or refraction
    if (vecDot(N, l) < 0) {
        N = vecNegative(N);
    }
    Vector m;
    Real NdotL = vecDot(N, l);
    Real NdotV = vecDot(N, v);
    Real NdotM, MdotL, MdotV;

    if (!transmission) { // this means the light did not go through the surface
        if (NdotL * NdotV <= error) return 0;
        m = unitVector(vecAdd(l, v)); // m is parallel to l + v
        NdotM = vecDot(N, m);
        MdotL = vecDot(m, l);
        MdotV = vecDot(m, v);

        if (MdotL * MdotV <= error || NdotM <= error) {
            return 0;
        }
    }
    else {
        if (NdotL * NdotV >= -error) return 0;
        Vector n1v = vecMultiply(n1.R, v);
        Vector n2l = vecMultiply(n2.R, l);
        m = unitVector(vecAdd(n1v, n2l));
        if (vecDot(N, m) < 0) {
            m = vecNegative(m);
        }
        NdotM = vecDot(N, m);
        MdotL = vecDot(m, l);
        MdotV = vecDot(m, v);

        if (MdotL * MdotV >= -error || NdotM <= error) {
            return 0;
        }
    }

    // F term (TIR is checked so no need to check again here)
    Real F = getFresnelTerm(n1, n2, rabs(MdotV));

    // G term
    Real G = getGeometryTerm(NdotV, NdotL, alpha);

    // D term
    Real D = getNormalDistributionTerm(NdotM, alpha);

    if (transmission) {
        // this means the ray must in the BTDF branch
        Real firstTerm = rabs(MdotL * MdotV / (NdotL * NdotV));
        Real secondTermDenom = n2.R * MdotL + n1.R * MdotV;
        Real secondTerm = (n1.R * n1.R * D * (1 - F) * G) / (secondTermDenom * secondTermDenom);
        Real BTDF = firstTerm * secondTerm;
        return BTDF;
    }

    Real BRDF = D * F * G / rabs(4 * (NdotL) * (NdotV));

    if (!metallic && !transparent) {
        // the light may comes from BRDF or diffusion branch
        Real diffusion = getObjectInsideBaseColor(object, lambda) / M_PI;
        return BRDF + diffusion * (1 - F);
    }

    return BRDF;
}

// PDF of BSDF on every direction, will be called by sample NEE
static inline Real pBSDF(Complex n1, Complex n2, Object *collideObject, Vector l, Vector v,
                         Vector N, Real lambda) {

    if (rabs(n1.R - n2.R) < error) return 0;

    int distinguishRes = distinguishReflectionOrRefraction(l, v, N);
    if (distinguishRes == 0) return 0; // invalid
    bool transmission = distinguishRes - 1;
    bool transparent = isObjectInsideFullyTransparent(collideObject) ||
                       isObjectInsideHalfTransparent(collideObject);
    bool metallic = isObjectInsideMetallic(collideObject);
    Vector m;
    if (transmission) {
        if (!transparent) {
            // if the object is not transparent, then tranmission is not possible
            return 0;
        }
        Vector n1v = vecMultiply(n1.R, v);
        Vector n2l = vecMultiply(n2.R, l);
        m = unitVector(vecAdd(n1v, n2l));
    }
    else {
        m = unitVector(vecAdd(v, l));
    }
    if (vecDot(N, m) < 0) {
        m = vecNegative(m);
    }

    Real MdotL = vecDot(m, l);
    Real MdotV = vecDot(m, v);
    Real NdotM = vecDot(m, N);
    Real roughness = getObjectRoughness(collideObject);
    Real alpha = roughness * roughness;
    Real D = getNormalDistributionTerm(NdotM, alpha);
    Real F = getFresnelTerm(n1, n2, rabs(MdotV));

    if (transmission) {
        // check if the light goes through the microfacet
        if (MdotL * MdotV > -error || NdotM < error) {
            // if it did not, then reject
            return 0;
        }
        Real nom = (1 - F) * D * rabs(NdotM) * n2.R * n2.R * rabs(MdotL);
        Real denomPart = (n1.R * MdotV + n2.R * MdotL);
        return nom / (denomPart * denomPart);
    }
    else {
        // check if the light goes through the microfacet
        if (MdotL * MdotV < error || NdotM < error) {
            // if it did, then reject
            return 0;
        }
        Real pdfBranch = metallic ? 1 : F;
        Real nom = D * rabs(NdotM);
        Real denom = 4 * rabs(MdotL);
        Real pdfSpecular = nom / denom;

        // for dieletic matirials
        if (!isObjectInsideMetallic(collideObject) && !transparent) {
            Real pdfDiffuse = rabs(vecDot(N, l)) / M_PI;
            // PDF(branch specular) + PDF(branch diffuse)
            return pdfBranch * pdfSpecular + (1 - F) * pdfDiffuse;
        }

        return pdfBranch * pdfSpecular;
    }

    return 0; // should not be reached
}

static inline LightIntensity sampleNEE(Complex n1, Complex n2,
                                       CollideResult *firstCollideObjectResult,
                                       Object *firstCollideObject, Point collidePoint,
                                       Object **objects, LightSource **sources, const SceneBvh *bvh,
                                       MT19937 *mt, ReversedRay ray, Real extinctionFactor) {
    int sourcesCount = getSize(sources);
    Real scalingFactor = sourcesCount;
    // randomly choose a light source in sources
    uint32_t randomIndex = randomInt(mt, sourcesCount);
    LightSource *src = sources[randomIndex];
    LightIntensity intensity = getLightIntensity(src, ray.wavelength);

    Point point = randomPoint(src->shape, mt);
    Real randomPointPDF = PDFofPoint(src->shape, point);
    Vector lightN = NormalVectorOfPoint(src->shape, point);

    Vector v = vecNegative(ray.direction);
    Vector l = unitVector(vecMinus(point, collidePoint));
    Vector N = firstCollideObjectResult->normalVector;
    if (vecDot(N, v) < 0) {
        N = vecNegative(N);
    }
    Real roughness = getObjectRoughness(firstCollideObject);
    Real alpha = roughness * roughness;

    int distinguishRes = distinguishReflectionOrRefraction(l, v, N);
    if (distinguishRes == 0) { // invalid
        return 0;
    }
    bool transmission = distinguishRes - 1; // the light will transmission or not

    Point nxtStart = fixedNextStart(collidePoint, N, transmission);
    l = unitVector(vecMinus(point, nxtStart));

    // The point is drawn from the whole light sphere, but only the half facing us is visible: the
    // light hides its own far side. visibilityTest skips src, so reject the far side here, or the
    // light is counted about twice. The PDF stays 1 / area, the same one pNEE uses for MIS.
    if (vecDot(lightN, l) >= 0) return 0;

    Real BSDFTerm = BSDF(n1, n2, l, v, N, alpha, firstCollideObject, ray.wavelength, transmission);

    ReversedRay shadowRay = getRay(nxtStart, l, ray.wavelength);
    Real distance = lengthOf(vecMinus(point, nxtStart));
    bool reach = visibilityTest(&shadowRay, distance, objects, sources, src, bvh);
    if (!reach) return 0;
    // convert dA to d(omega) so that p(d(omega)) = p(dA) * jacobian

    Real lightCos = rabs(vecDot(lightN, l));
    if (lightCos < error) return 0;
    Real jacobian = distance * distance / lightCos; // |x|^2 / cos(theta)

    // calculate the weight of MIS in NEE branch
    Real pLightNEE = randomPointPDF * jacobian / scalingFactor;
    Real pLightNEE2 = pLightNEE * pLightNEE;
    Real pLightBSDF = pBSDF(n1, n2, firstCollideObject, l, v, N, ray.wavelength);
    Real pLightBSDF2 = pLightBSDF * pLightBSDF;
    Real weightNEE = pLightNEE2 / (pLightNEE2 + pLightBSDF2);

    Real NEEextinction = transmission ? (4 * M_PI * n2.I / ray.wavelength * 1e5) : extinctionFactor;
    Real beersLawExtinction = rexp(-NEEextinction * distance);

    return weightNEE * beersLawExtinction * intensity * BSDFTerm / pLightNEE * rabs(vecDot(N, l));
}

// PDF of NEE on every direction, will be called by trace path in next round
static inline Real pNEE(ReversedRay *shadowRay, LightSource **sources,
                        SingleRayCollideSourceResult *res) {
    int sourcesSize = getSize(sources);
    // PDF to select the specific source PDF = 1 / n
    Real selectSourceTerm = 1.0 / (Real)sourcesSize;

    LightSource *collideSource = res->firstCollideSource;
    if (collideSource == NULL) return 0;

    Real distance = res->firstCollideSourceResult.distance;
    Point collidePoint = vecAdd(shadowRay->start, vecMultiply(distance, shadowRay->direction));

    Vector lightN = NormalVectorOfPoint(collideSource->shape, collidePoint);
    Real cosineTerm = rabs(vecDot(lightN, shadowRay->direction));
    if (cosineTerm < error) return 0;

    Real surfaceTerm = PDFofPoint(collideSource->shape, collidePoint);

    return selectSourceTerm * distance * distance * surfaceTerm / cosineTerm;
}

static LightIntensity tracePath(ReversedRay initRay, Object **objects, LightSource **sources,
                                const SceneBvh *bvh, MT19937 *mt, int maxDepth,
                                Real extinctionFactor) {
    Real intensity = 0;
    Real throughput = 1;

    ReversedRay preRay = {0};
    ReversedRay curRay = initRay;
    Complex preN1 = {0};
    Complex preN2 = {0};
    Object *preCollideObject = NULL;
    Vector preL = {0}, preV = {0}, preN = {0};
    // record specular or not in previous round
    bool isSpecularBounce = true; // direct light or specular light should not apply NEE

    for (int i = 0; i < maxDepth; i++) {
        // first we see if this light first touches a light source
        // to attain that, we need to simulate both collide with sources and objects to decide which
        // is touched first.

        SingleRayCollideObjectResult collideObjectResult =
            singleRayCollideObject(objects, bvh, &curRay);
        CollideResult firstCollideObjectResult = collideObjectResult.firstCollideObjectResult;
        Object *firstCollideObject = collideObjectResult.firstCollideObject;
        int firstCollideObjIdx = collideObjectResult.firstCollideObjIdx;

        SingleRayCollideSourceResult collideSourceResult = singleRayCollideSource(sources, &curRay);
        CollideLightSourceResult firstCollideSourceResult =
            collideSourceResult.firstCollideSourceResult;
        LightSource *firstCollideSource = collideSourceResult.firstCollideSource;

        // Beer's Law
        Real travelingDistance =
            rmin(firstCollideSourceResult.distance, firstCollideObjectResult.distance);
        throughput *= rexp(-extinctionFactor * travelingDistance);

        // case 1: collide with nothing. The ray leaves the scene, but the light that NEE gathered
        // at earlier vertices stays in the result.
        if (firstCollideObject == NULL && firstCollideSource == NULL) {
            break;
        }

        // case 2: first collide with source, so we return the intensity of light source directly
        bool collideLightFirst =
            firstCollideSourceResult.distance <= firstCollideObjectResult.distance &&
            firstCollideSource != NULL;
        if (collideLightFirst) {
            LightIntensity sourceIntensity = getLightIntensity(firstCollideSource, curRay.wavelength);

            if (isSpecularBounce) {
                intensity += throughput * sourceIntensity;
                break;
            }
            // the calculation of pNEE_BSDF and pBSDF_BSDF is postponed for efficiency
            Real pNEE_BSDF = pNEE(&curRay, sources, &collideSourceResult);

            Real pBSDF_BSDF =
                pBSDF(preN1, preN2, preCollideObject, preL, preV, preN, preRay.wavelength);

            // A^2 / (A^2 + B^2) = (A/M)^2 / ((A/M)^2 + (B/M)^2)
            // which garantee the range of numbers to avoid INF and NAN
            Real M = rmax(pNEE_BSDF, pBSDF_BSDF);
            Real A = pBSDF_BSDF;
            Real B = pNEE_BSDF;
            Real AM = A / M;
            Real BM = B / M;
            Real AM2 = AM * AM;
            Real BM2 = BM * BM;

            Real weightBSDF = AM2 / (AM2 + BM2);

            intensity += throughput * weightBSDF * sourceIntensity;
            break;
        }

        // case 3: we collide with an object first
        // n1 is the medium the reversed ray is in, n2 the one on the other side (as in sampleBSDF)
        bool hitFromInside = vecDot(firstCollideObjectResult.normalVector, curRay.direction) > 0;
        Complex n1 = hitFromInside
                         ? getObjectInsideRefractiveIndex(firstCollideObject, curRay.wavelength)
                         : getObjectOutsideRefractiveIndex(firstCollideObject, curRay.wavelength);
        Complex n2 = hitFromInside
                         ? getObjectOutsideRefractiveIndex(firstCollideObject, curRay.wavelength)
                         : getObjectInsideRefractiveIndex(firstCollideObject, curRay.wavelength);

        // only smooth metal and transparent texture need not to do NEE
        Real roughness = getObjectRoughness(firstCollideObject);
        Real alpha = roughness * roughness;
        bool isPureDelta = alpha < error && (isObjectInsideFullyTransparent(firstCollideObject) ||
                                             isObjectInsideHalfTransparent(firstCollideObject) ||
                                             isObjectInsideMetallic(firstCollideObject));
        // NEE comes before sampleBSDF: the direct light at this point does not depend on the next
        // direction, so a failed BSDF sample must not drop it. It also gets the extinction of the
        // medium the ray is in now, before sampleBSDF switches it to the next ray's medium.
        if (!isPureDelta) {
            Point collidePoint = vecAdd(
                curRay.start, vecMultiply(firstCollideObjectResult.distance, curRay.direction));
            // we have multiplied the result in sampleNEE by MIS weight
            LightIntensity NEEres =
                sampleNEE(n1, n2, &firstCollideObjectResult, firstCollideObject, collidePoint,
                          objects, sources, bvh, mt, curRay, extinctionFactor);
            intensity += throughput * NEEres;
        }

        NextSimulationData BSDFnxt =
            sampleBSDF(&firstCollideObjectResult, firstCollideObject, firstCollideObjIdx, objects,
                       sources, bvh, &extinctionFactor, curRay, mt);
        if (BSDFnxt.scalingFactor < error) break;

        // this is used to inform the next loop to not calculate MIS
        isSpecularBounce = BSDFnxt.isSpecularBounce;

        throughput *= BSDFnxt.scalingFactor;
        preRay = curRay;
        curRay = BSDFnxt.nxtRay;
        preN1 = n1;
        preN2 = n2;
        preCollideObject = firstCollideObject;
        preL = BSDFnxt.l;
        preV = BSDFnxt.v;
        preN = BSDFnxt.N;

        // Russian Roulette
        // for specular bounces, they are simple and does not cause too much computation
        // however, for textures like diamond need that bounce depth to gain its beauty
        // so what we do here is to ignore the specular bounce and let it works since it won't cause
        // that much efficiency
        if (i > 3 && !isSpecularBounce) {
            Real chanceToLive = rmax(0.05, fmin(1, throughput));
            if (randomReal(mt) > chanceToLive) {
                // die
                break;
            }
            throughput /= chanceToLive;
        }
    }

    return intensity;
}

void renderPixelWithBvh(Camera *camera, VirtualScreen *vs, int x, int y, Object **objects,
                        LightSource **sources, const SceneBvh *bvh, MT19937 *mt, int maxDepth) {
    if (sources == NULL) return;

    // anti-aliasing by giving the init point a little shift
    Real fixedX = (Real)x + randomReal(mt);
    Real fixedY = (Real)y + randomReal(mt);
    /*
     * Some basic idea about this function is to generate a reversed ray start from the camera and
     * goes through a pixel, then see if it collide with an object. If it collides with an object
     * then do something consequently.
     */

    // randomly choose a wavelength from the interval
    Real intervalSize = endWavelength - startWavelength;
    ReversedRay initRay;
    LightIntensity intensityResult;
    Real randomWavelength = randomReal(mt) * intervalSize + startWavelength;

    initRay = getInitRay(camera, fixedX, fixedY, randomWavelength);

    intensityResult = tracePath(initRay, objects, sources, bvh, mt, maxDepth, 0);

    if (!isfinite(intensityResult)) return;

    intensityResult = fmin(intensityResult, 1e7);

    // here we times by interval size because of pdf
    ColorXYZ colorResult =
        colorComponent(intensityResult * intervalSize, wavelengthToXYZ(randomWavelength));

    updateScreen(vs, x, y, colorResult);
    return;
}

void renderPixel(Camera *camera, VirtualScreen *vs, int x, int y, Object **objects,
                 LightSource **sources, MT19937 *mt, int maxDepth) {
    renderPixelWithBvh(camera, vs, x, y, objects, sources, NULL, mt, maxDepth);
}
