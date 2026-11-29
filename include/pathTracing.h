#ifndef PATHTRACING_H
#define PATHTRACING_H
#include "../src/camera.h"
#include "../src/dynamicArray.h"
#include "../src/frame.h"
#include "../src/lightSource.h"
#include "../src/multithreads.h"
#include "../src/object.h"
#include "../src/render.h"
#include "../src/scene.h"
#include "../src/textures.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef NO_SDL
void renderToWindow(const char *windowTitle, Object **objects, LightSource **sources,
                         Camera *camera, int width, int height, int threadCount);

#endif

void renderToPictures(const char *outputPath, Object **objects, LightSource **sources,
                           Camera *camera, int width, int height, int threadCount);

void renderBenchmark(const char *outputPath, Object **objects, LightSource **sources,
                     Camera *camera, int width, int height, int threadCount, int spp,
                     unsigned int seed, const char *xyzPath);

#ifdef __cplusplus
}
#endif

#endif