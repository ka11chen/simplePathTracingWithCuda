#ifndef RENDER_H
#define RENDER_H
#include "base.h"
#include "bvh.h"
#include "camera.h"
#include "dynamicArray.h"
#include "lightSource.h"
#include "object.h"
#include "random.h"
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct VirtualScreen VirtualScreen;

VirtualScreen *newScreen(int width, int height);

Real getRelativeError(VirtualScreen *vs, int x, int y);

bool *accessConvergent(VirtualScreen *vs, int x, int y);

int getScreenWidth(VirtualScreen *vs);

int getScreenHeight(VirtualScreen *vs);

uint32_t getPixel(VirtualScreen *vs, int i);

// linear CIE XYZ running mean of pixel i (before clamping / gamma / tone mapping)
ColorXYZ getMeanXYZ(VirtualScreen *vs, int i);

uint32_t *getBuffer(VirtualScreen *vs);

int getX(VirtualScreen *vs, int i);

int getY(VirtualScreen *vs, int i);

int getIndex(VirtualScreen *vs, int x, int y);

void destroyScreen(VirtualScreen *screen);

void renderPixel(Camera *camera, VirtualScreen *s, int x, int y, Object **objects,
                 LightSource **sources, MT19937 *mt, int maxDepth);

void renderPixelWithBvh(Camera *camera, VirtualScreen *s, int x, int y, Object **objects,
                        LightSource **sources, const SceneBvh *bvh, MT19937 *mt, int maxDepth);

#endif