# Findings: stripping `isolated_repro` + isolating the `ptxas` sm_90 UR-clobber bug

Empirical results.
> Note: after producing `isolated_repro.cu`, the originally-shipped project
> files in this directory (`efba1c8_*`, `build.sh`, `run.sh`, old `README.md`)
> were **removed** (see git history); the directory now contains only this
> truly-isolated reproduction + these findings. Runtime OOB reproduction uses
> the full project separately, not files in this directory.

 Verified on **nano5 H100 (sm_90) / CUDA 12.6.85**, `nvcc -O3
-std=c++17 -arch=sm_90`, kernel `renderSamplesKernel` (pre-fix `efba1c8`) /
`reproKernel` (isolated artifact). No files in the project working tree were
modified; experiments ran in a scratch copy.

## 1. The shipped `isolated_repro/` is not self-contained

* `efba1c8_gpu_render.cu` `#include`s `gpu_render.h` / `gpu_scene.cuh`, which
  are **not** present in `isolated_repro/` (it ships `efba1c8_gpu_render.h` /
  `efba1c8_gpu_scene.cuh`); `gpu_scene.cuh` pulls in project `scene_internal.h`
  (`Object`/`LightSource`/`Camera`); `gpu_render.h` pulls in `camera.h` /
  `lightSource.h` / `object.h` / `render.h`.
* No `main`. `build.sh` only compiles an object + greps SASS. It reproduces
  **only linked into the full project** (`efba1c8` + `gpu_scene.cu` + host).
* The shipped `README.md` claim "standalone reproduction is impossible" is
  **not accurate** for the compiler bug (see §2), only for the runtime fault.

## 2. The ptxas bug itself (what "reproduction" must preserve)

`ptxas -O2/-O3` on `sm_90`:

1. loads a kernel-parameter scalar — `scene.lightCount` (renamed `itemCount`)
   here — from the constant bank into a **warp-uniform register**:
   `ULDC URx, c[0x0][...]`;
2. holds it across a **divergent** loop and uses it as the inner-loop bound:
   `ISETP.GE.AND ..., URx` (`for (i=0; i<nLights; i++)`);
3. **reuses the same `URx`** for a later 64-bit `ULDC.64 URx, c[0x0][...]`
   (pointer load; `xyzTable` epilogue `ULDC.64 UR8, c[0x0][0x2f8]`, or any
   kernel-epilogue 64-bit `ULDC.64`) **with no intervening redefinition**;
4. does **not reconverge** the warp first. Under Independent Thread Scheduling,
   lanes already exited run the epilogue and clobber `URx`, so lanes still in
   the inner loop read a corrupted (huge) loop bound → OOB read.

Unmodified `efba1c8`, verified SASS:

```
ULDC     UR8, c[0x0][0x288]      ; scene.lightCount -> UR8
ISETP.GE.AND P1, PT, R6, UR8, PT ; inner-loop bound i < nLights
ULDC.64  UR8, c[0x0][0x2f8]      ; epilogue xyzTable REUSES UR8
```

`-Xptxas -O1`/`-O0`, `--use_fast_math`, removing inner `v3Unit`, or removing
`scene.lightCount` from URx (per-lane `volatile`, fix `670461a`) remove it.

## 3. Runtime reproduction (full project, pre-fix `efba1c8`) — honest scope

Standalone single file emits the buggy SASS but does **not** trigger runtime
OOB on a clean synthetic scene; the shipped `repro.cu` also reports
`ERROR SUMMARY: 0 errors`. Runtime OOB is **intermittent** and needs full warp
divergence + scene complexity + extreme register pressure of the full kernel.

Full project on nano5 (NOT isolated):

```bash
git -C <repo> show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make
compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42
# intermittent; repeat several times in ONE srun allocation
```

Captured (`RUNTIME_BASELINE.txt`):

```
Invalid __global__ read of size 4 bytes
    at renderSamplesKernel(GpuSceneView,...)+0x4660
    by thread (1,0,1) in block (43,97,5)
    Address ...264 is out of bounds
    and is 5 bytes after the nearest allocation at ...200 of size 96 bytes
```

`96 = 4 lights * sizeof(GpuLightSource=24)`; OOB at `d_lights + 0x64`
(`lights[4].center.y`, past `lightCount=4`). Fault `+0x4660`, block `(43,97,5)`.

## 4. Truly-isolated artifact produced: `isolated_repro.cu`

Single self-contained `.cu`, **no project headers/sources/types/names**, own
minimal `Scene` + host + scene, compiles standalone, runs, prints `DONE`.
**Verified emits the UR-clobber signature** (`sass_check.py`, exit 0):

```
ULDC     UR8, c[0x0][0x280]      ; scene.itemCount -> UR8
ISETP.GE.AND P1, PT, R6, UR8, PT ; inner-loop bound
ULDC.64  UR8, c[0x0][0x2e8]      ; epilogue pointer REUSES UR8
```

### Renaming (project-context removal; verified signature preserved)

word-boundary renames incl. `renderSamplesKernel→reproKernel`,
`GpuSceneView→Scene`, `GpuLightSource→Light`, `GpuReal→RealT`,
`lightCount→itemCount`, `GpuPrim→Prim`, `GpuBvhNode→BvhNode`,
`GpuInterface→Material`, `GpuTexture→Texture`, `GpuObject→Object`,
`GpuVec3→Vec3`, `GpuVec2→Vec2`, `GpuRay→Ray`, `GpuColorXYZ→ColorXYZ`,
`GpuComplex→Complex`, `Pcg32→Rng`, `GpuHit→Hit`, `GpuLightHit→LightHit`,
`GpuNextSim→Bounce`, `GpuCamera→Camera`, `GPU_PRIM_*→PRIM_*`, drop `Gpu*`;
`scene.itemCount` read kept. Renaming + comment/blank removal does **not**
change the UR pattern (only which `URn` + constant offset `ptxas` picks).

### Line / data-structure stripping applied (verified each removal)

* strip `//` + `/* */` comments, blank lines, duplicate `#include`s;
* drop project headers/`GpuRenderSession`/`gpuUploadScene`/`gpuFreeScene`/
  `resolvePixelsKernel`/`CUDA_CHECK`/project `Real`;
* own minimal data structures; removed **unused** fields `objectCount`,
  `lightCountPtr`, unused `GpuScene`, unused `ScreenColor` paths;
* self-contained minimal scene (1 sphere `Prim`, leaf `BvhNode` BLAS/TLAS,
  1 `Object`/`Material`/`Texture`, 4 `Light`, `xyzTable`, `Camera`).

### Not stripped further (would change ptxas register allocation / kill bug)

essential funcs (`tracePath`, `intersectSceneLights`, `intersectSphereGeom`,
`sampleNEE`, `evalBSDF`, `sampleBSDF`, `visibilityTest`, `intersectAABB`,
`intersectSceneObjects`, `samplePhaseDirection`, …; shipped "Essential vs
Non-Essential" list), `#pragma unroll 1`, `__launch_bounds__(128)`, **by-value
`Scene` kernel parameter**, the `scene.itemCount` read, **divergent early exits
+ Russian-roulette `break`** in `tracePath`, multi-`atomicAdd` **epilogue with
64-bit `ULDC.64`**. Non-essential funcs are *not* removed; stubbing their
bodies also keeps the signature (user asked for line-stripping, not funcs).

## 5. Automated minimization (tested, honest caveat)

* Custom **correct** SASS matcher `sass_check.py` (32-bit `ULDC URx,c[0x0][K]`
  → inner `ISETP … URx` → later `ULDC.64 URx`, **no intervening
  redefinition**; an earlier draft false-positived, fixed).
* Automated **line-level `ddmin`** + **greedy single-line** reducers shrink
  `isolated_repro.cu` further **but only preserve the SASS signature** — they
  remove `return`s/operands; signature checking ≠ semantic correctness. A
  semantically-valid minimal artifact is shipped instead.
* **Verification = compile + SASS signature** needs **no GPU** (`nvcc` +
  `cuobjdump`); runtime needs H100 + full scene. SASS check uses ~no GPU;
  full-project repro uses one srun allocation, spp=64, `--bench --seed 42`,
  repeated runs (conservative on shared H100).

## 6. Comparison vs shipped

Shipped `isolated_repro`: ~2573 lines + project headers + incomplete +
non-compilable standalone + README "impossible". Produced `isolated_repro.cu`:
single file, renamed, comment/blank-stripped, project-context-free,
self-contained, own minimal types, unused fields removed; **ptxas bug verified
in SASS**; runtime OOB documented as full-project (not standalone).

## Artifacts

`isolated_repro.cu`, `sass_check.py`, `reproduce.sh`, `README_isolated_repro.md`,
`RUNTIME_BASELINE.txt`, `FINDINGS.md`.
