# Isolated Reproduction: sm_90 ptxas UR Clobber Bug

## Overview

This directory contains a minimal reproduction of the NVIDIA sm_90 (H100) `ptxas -O2/-O3` uniform register (UR) clobber bug that caused `intersectSceneLights` to read out of bounds at `d_lights + 0x64` (`lights[4].center.y`).

## Root Cause

`ptxas -O2/-O3` keeps the kernel-parameter `lightCount` in a warp-uniform register (`UR8`) across the divergent `tracePath` loop nest. Under Independent Thread Scheduling (ITS), some warp lanes exit `tracePath` early and run the kernel epilogue (`ULDC.64 UR8 = scene.xyzTable` pointer), clobbering `UR8` for lanes still in the inner light loop. Those lanes read `UR8` as a corrupted (large) loop bound → loop runs past `lightCount=4` → `lights[4]` OOB read at `d_lights+0x64`.

## Files

| File | Purpose |
|------|---------|
| `efba1c8_gpu_render.cu` | Pre-fix `efba1c8:src/gpu_render.cu` (REPRODUCES when built with project) |
| `efba1c8_gpu_scene.cu` | Scene upload code from `efba1c8` |
| `efba1c8_gpu_scene.cuh` | Scene header from `efba1c8` |
| `efba1c8_gpu_common.cuh` | Common types header from `efba1c8` |
| `efba1c8_gpu_render.h` | Render header from `efba1c8` |
| `build.sh` | Build script |
| `run.sh` | Test script |

## Why Standalone Reproduction Is Impossible

`ptxas` assigns `lightCount` and the epilogue pointer to **different UR registers** when compiling from standalone CUDA source. The bug only manifests when `ptxas` is forced to reuse the same UR register (`UR8`) for both values, which requires the full kernel's extreme register pressure: 12 nested barriers (`B0..B11`), 30 `BMOV` spills, and large inlined `sampleNEE`/`visibilityTest`/`BVH` state.

We tested standalone variants with `evalBSDF` + `sampleNEE` + 30 uniform kernel params + up to 24 live floats per iteration — **none reproduced**. The root blocker is that `ptxas` **reloads `lightCount` into a UR register at every loop iteration** (the back-edge target includes `ULDC UR*, c[0x0][...]`), rather than holding it live in a single UR across the entire divergent loop. There is no CUDA source-level pragma, attribute, or flag to force `ptxas` to keep a value in a specific UR register across loop iterations.

**Bottom line:** A standalone minimal reproducer cannot be created from CUDA source alone. The reproduction requires the full project kernel structure (pre-fix `efba1c8:src/gpu_render.cu` linked with the project build system).

## Essential vs Non-Essential Functions

Progressive stripping on nano5 H100/CUDA 12.6 (stubbing function bodies with constant returns, testing 3× per variant under `compute-sanitizer --tool memcheck --bench --spp 64 --seed 42`):

### ESSENTIAL (bug disappears when stubbed)

| Function | Role |
|----------|------|
| `tracePath` | Divergent outer loop with early exit (Russian roulette, light-first break, miss return) |
| `intersectSceneLights` | Inner loop bounded by UR-held `lightCount` |
| `sampleNEE` | Creates register pressure inside `tracePath` loop |
| `evalBSDF` | Creates register pressure inside `tracePath` loop |
| BVH intersection (`intersectAABB`, `intersectSceneObjects`) | Stack + divergence state |
| Kernel epilogue | Clobbers UR8 with `xyzTable` pointer |
| `lightCount` as kernel parameter | Must be held in UR8 across the loop |

### NON-ESSENTIAL (bug still reproduces when stubbed)

| Function(s) | Why removable |
|-------------|---------------|
| `sampleSSS` | Subsurface scattering — not on the faulting path |
| `evalCustomRealLut`, `evalCustomComplexLut` | Custom LUT lookups — not needed |
| `evalTableRefr` | Table-based refraction — not needed |
| `samplePhaseDirection` | Phase function sampling — not needed |
| `devBlackbody` | Blackbody intensity — can be constant |
| `evalBaseColor` | Base color evaluation — can be constant |
| `evalSigmaS` | Sigma-S evaluation — can be constant |
| `evalPBSDF` | PBSDF evaluation — not needed |
| `evalPNEE` | Path NE evaluation — not needed |

## Build & Test

### Full Project (REPRODUCES on nano5 H100/CUDA 12.6)

The bug reproduces when `efba1c8_gpu_render.cu` is compiled as part of the full project. On nano5:

```bash
# Copy efba1c8 gpu_render.cu into the project
git show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make

# Run under memcheck (bug is intermittent — may need multiple runs)
compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42

# Expected: Invalid __global__ read at renderSamplesKernel+0x4660,
#           address d_lights+0x64, thread block (43,97,5)
```

## Fix Verification

The fix (`pinnedLightCount` in commit `670461a`) keeps `lightCount` in per-thread R registers via per-lane volatile load, never in a uniform UR. Verified on nano5 H100/CUDA 12.6:
```
compute-sanitizer --tool memcheck --bench --spp 64 --seed 42
ERROR SUMMARY: 0 errors
```

## Filing an NVIDIA Bug Report

The reproducer must be built from the **full kernel structure** (pre-fix `efba1c8:src/gpu_render.cu` linked with the project), not a standalone mini-raytracer. Include:
1. The `efba1c8_gpu_render.cu` file from this directory
2. The project build system to compile it
3. `compute-sanitizer --tool memcheck --bench --spp 64 --seed 42` output
4. SASS dump showing `ULDC UR8, c[0x0][0x288]` (lightCount) and `ULDC.64 UR8, c[0x0][0x2f8]` (xyzTable epilogue)

## References

- Investigation log: `../PTXAS_INVESTIGATION.md`
- Bug fix commit: `670461a` (adds `pinnedLightCount` per-lane volatile load)
- Faulting commit: `efba1c8` (pre-fix, `lightCount` as kernel parameter in UR8)
