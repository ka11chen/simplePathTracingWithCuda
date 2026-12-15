#ifndef LIGHTSOURCE_H
#define LIGHTSOURCE_H
#include "base.h"
#include "object.h"
#include "shapes.h"
#include "textures.h"
#include <stdbool.h>

typedef struct {
    Shape *shape;
    // spectrum given as a function; NULL means customSpectrum or blackbody is used
    LightIntensity (*intensity)(Real wavelength);
    // blackbody spectrum: scale * B(wavelength, T) / B(555 nm, T)
    Real blackbodyT, blackbodyNorm, blackbodyScale;
    // custom spectrum (v2): customScale * evaluateSpectrum(&customSpectrum, wavelength)
    bool hasCustomSpectrum;
    Spectrum customSpectrum;
    Real customScale;
} LightSource;

LightSource newLightSource(Shape *shape, LightIntensity (*intensity)(Real));

// light with a blackbody spectrum normalized to `scale` at 555 nm
LightSource newBlackbodyLightSource(Shape *shape, Real T, Real scale);

// light with a custom spectrum multiplied by `scale`; takes ownership of spectrum buffers
LightSource newSpectrumLightSource(Shape *shape, Spectrum spectrum, Real scale);

// release any heap memory owned by a LightSource (does not free `shape` or `source` itself)
void destroyLightSource(LightSource *source);

// spectral intensity of the light at the given wavelength (nm)
LightIntensity getLightIntensity(const LightSource *source, Real wavelength);

typedef struct {
    bool collide;
    Real distance;
    Vector normalVector;
    LightIntensity intensity;
} CollideLightSourceResult;

typedef struct {
    Real X, Y, Z;
} ColorXYZ;

void initLightIntensity();

ColorXYZ wavelengthToXYZ(Real wavelength);

ScreenColor XYZtoRGB(ColorXYZ xyz);

static inline ColorXYZ colorAdd(ColorXYZ a, ColorXYZ b) {
    return (ColorXYZ){a.X + b.X, a.Y + b.Y, a.Z + b.Z};
}

static inline ColorXYZ colorComponent(Real c, ColorXYZ color) {
    return (ColorXYZ){c * color.X, c * color.Y, c * color.Z};
}

CollideLightSourceResult collideLightSource(LightSource *source, ReversedRay *ray);

Real getBlackbodyIntensity(Real wavelength, Real T);

Real tungstenLampBase(Real wavelength);

Real sunlightBase(Real wavelength);

Real whiteLightBase(Real wavelength);

#endif