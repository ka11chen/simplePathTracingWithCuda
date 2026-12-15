#ifndef TEXTURES_H
#define TEXTURES_H
#include "base.h"
#include "random.h"
#include <stdbool.h>

typedef struct Texture Texture;

typedef struct Interface Interface;

// wrappers for Interface
void destroyInterface(Interface *interface);
Interface *newInterface(Texture *in, Texture *out, Real roughness);
void destroyTexture(Texture *tex);
Real getInterfaceRoughness(Interface *interface);
bool isInterfaceInsideHalfTransparent(Interface *interface);
bool isInterfaceOutsideHalfTransparent(Interface *interface);
bool isInterfaceInsideFullyTransparent(Interface *interface);
bool isInterfaceOutsideFullyTransparent(Interface *interface);
bool isInterfaceInsideTransparent(Interface *interface);
bool isInterfaceOutsideTransparent(Interface *interface);
bool isInterfaceInsideMetallic(Interface *interface);
bool isInterfaceOutsideMetallic(Interface *interface);
Complex getInterfaceInsideRefractiveIndex(Interface *interface, Real lambda);
Complex getInterfaceOutsideRefractiveIndex(Interface *interface, Real lambda);
Vector sampleInterfaceInsideNextDirection(Interface *interface, Vector currentDirection,
                                          MT19937 *mt);
Vector sampleInterfaceOutsideNextDirection(Interface *interface, Vector currentDirection,
                                           MT19937 *mt);
Real getInterfaceInsideSigmaS(Interface *interface, Real lambda);
Real getInterfaceOutsideSigmaS(Interface *interface, Real lambda);
Real getInterfaceInsideBaseColor(Interface *interface, Real lambda);
Real getInterfaceOutsideBaseColor(Interface *interface, Real lambda);

// read refractivity data
void initTexture();

// new Textures
Texture *newOpaqueDieletric(Complex (*refractiveIndex)(Texture *, Real), Real (*baseColor)(Real));
Texture *newTransparentDieletric(Complex (*refractiveIndex)(Texture *, Real), Real concentration);
Texture *newMetal(Complex (*refractiveIndex)(Texture *, Real));
Texture *newHalfTransparentDieletric(Complex (*refractiveIndex)(Texture *, Real),
                                     Real (*sigmaS)(Real),
                                     Vector (*sampleNextDirection)(Vector, MT19937 *));

// base colors
Real pureWhite(Real lambda);
Real pureBlack(Real lambda);
Real red(Real lambda);

// refractivities
Complex getPlasticRefractivity(Texture *, Real);
Complex getAirRefractivity(Texture *, Real);
Complex getSilverRefractivity(Texture *, Real lambda);
Complex getGoldRefractivity(Texture *, Real lambda);
Complex getCopperRefractivity(Texture *, Real lambda);
Complex getIronRefractivity(Texture *, Real lambda);
Complex getDiamondRefractivity(Texture *, Real lambda);
Complex getMarbleRefractivity(Texture *, Real lambda);
Complex getPinkMarbleRefractivity(Texture *, Real lambda);

// base materials
Texture *newAir();
Texture *newWhitePlastic();
Texture *newGold();
Texture *newSilver();
Texture *newCopper();
Texture *newIron();
Texture *newGlass();
Texture *newDiamond();
Texture *newSapphire(Real concentration);
Texture *newMarble();
Texture *newPinkMarble();
Texture *newAerogel();

// spectral data and custom materials (for scene format v2 and programmatic use)
typedef enum {
    SPECTRUM_CONSTANT = 0,
    SPECTRUM_TABLE,
    SPECTRUM_RAYLEIGH
} SpectrumKind;

typedef struct {
    SpectrumKind kind;
    Real value;        // constant value, or sigma550 for SPECTRUM_RAYLEIGH
    int count;         // number of points for SPECTRUM_TABLE (>= 2)
    Real *wavelengths; // strictly ascending wavelengths in nm (owned)
    Real *values;      // corresponding values (owned)
} Spectrum;

typedef enum {
    PHASE_HENYEY_GREENSTEIN = 0,
    PHASE_RAYLEIGH
} PhaseKind;

Spectrum makeConstantSpectrum(Real value);
Spectrum makeRayleighSpectrum(Real sigma550);
Spectrum makeTableSpectrum(const Real *wavelengths, const Real *values, int count);
Spectrum makeRgbSpectrum(Real r, Real g, Real b);
void freeSpectrum(Spectrum *spectrum);
Real evaluateSpectrum(const Spectrum *spectrum, Real lambda);

// These constructors take ownership of the passed Spectrum buffers; destroyTexture frees them.
Texture *newCustomOpaque(Spectrum n, Spectrum k, Spectrum color);
Texture *newCustomTransparent(Spectrum n, Spectrum k);
Texture *newCustomMetal(Spectrum n, Spectrum k);
Texture *newCustomScattering(Spectrum n, Spectrum k, Spectrum sigmaS, PhaseKind phase, Real g);

// base H-G sample
Vector sampleHenyeyGreenstein(Vector input, MT19937 *mt, Real g);

// Wrappers for textures
Real getInterfaceRoughness(Interface *interface);

#endif