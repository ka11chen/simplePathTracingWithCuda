# Truly-isolated `ptxas` sm_90 UR-clobber reproduction

This is a **single self-contained CUDA file**, `isolated_repro.cu`, produced by
stripping `efba1c8:src/gpu_render.cu` (and its headers) down and **renaming**
everything project-specific. It is compiled alone — **no project headers, no
project sources, no project data types, no project names**.

Build & check (CUDA 12.6, `sm_90`; no GPU needed for the SASS check):

```bash
nvcc -O3 -std=c++17 -arch=sm_90 isolated_repro.cu -o isolated_repro
cuobjdump -sass isolated_repro > isolated_repro.sass
python3 sass_check.py isolated_repro.sass reproKernel
# or simply: ./reproduce.sh
```

## What is reproduced

The `ptxas -O2/-O3` compiler bug on `sm_90` (H100): `ptxas` loads a
kernel-parameter scalar — here renamed `scene.itemCount`, formerly
`scene.lightCount` — from the constant bank into a **warp-uniform register**,
holds it across a divergent loop, uses it as the inner-loop bound, and then
**reuses the same UR for a 64-bit `ULDC.64 URx, c[0x0][...]`** (a pointer load
in the kernel epilogue) **without reconverging the warp** and without any
intervening redefinition. Under Independent Thread Scheduling, lanes that have
already exited the divergent loop run the epilogue and clobber `URx`, so lanes
still in the inner loop read a corrupted (huge) loop bound.

Verified on nano5 H100 / CUDA 12.6 (`nvcc -O3 ... -arch=sm_90`), kernel
`reproKernel`, formerly `renderSamplesKernel`. Emitted SASS (UR number and
constant offsets vary with layout):

```
ULDC     UR8, c[0x0][0x280] ;    // scene.itemCount (kernel param) -> UR8
ISETP.GE.AND P1, PT, R6, UR8, PT ;   // inner-loop bound  i < itemCount
ULDC.64  UR8, c[0x0][0x2e8] ;    // epilogue pointer (xyzTable) REUSES UR8!
```

`sass_check.py` re-verifies this cleanly (no intervening redefinition, same UR)
and exits 0.

## Stripping applied (this pass)

* **Removed project context.** Single file; dropped `gpu_render.h`,
  `gpu_scene.cuh`, `gpu_common.cuh`, `scene_internal.h`, `camera.h`,
  `lightSource.h`, `object.h`, `render.h`, `base.h`, `textures.h`, `gpu_scene.*`,
  the host session (`GpuRenderSession`), `gpuUploadScene`, `gpuFreeScene`,
  `resolvePixelsKernel`, `CUDA_CHECK`, and project `Real`.
* **Own data structures**, renamed (word-boundary) project types to neutral
  names. `scene.itemCount` / `Light` / `Scene` / `BvhNode` / `Prim` / `Material`
  / `Texture` / `Ray` / `Vec3` / `Rng` …; kernel `renderSamplesKernel` →
  `reproKernel`; project `GpuReal` → `RealT`; raytracer `Gpu*` prefixes removed.
* **Line-level stripping.** Removed all `//` and `/* */` comments, blank lines,
  duplicate `#include`s, unused `ScreenColor`… paths, unused struct fields
  `objectCount`, `lightCountPtr`, and the unused `GpuScene` host struct.
  (Verified: signature still present after each removal.)
* **Renaming is safe.** Renaming identifiers and stripping comments/blank
  lines does not change the emitted UR pattern (verified `ULDC UR8 … ISETP …
  ULDC.64 UR8`, still UR8 + constant-bank offsets; only the constant offset
  and which UR number `ptxas` picks shift with layout).
* **Not stripped further (would change ptxas register allocation / the bug):**
  the essential functions (`tracePath`, `intersectSceneLights`,
  `intersectSphereGeom`, `sampleNEE`, `evalBSDF`, BVH `intersectAABB` /
  `intersectSceneObjects`, `sampleBSDF`, `visibilityTest`, …), `#pragma unroll 1`,
  `__launch_bounds__(128)`, the by-value `Scene` kernel parameter, the
  `scene.itemCount` read, the divergent early exits + Russian-roulette `break`
  in `tracePath`, and the multi-`atomicAdd` kernel epilogue with 64-bit `ULDC.64`
  pointer loads. See `../isolated_repro/README.md` → "Essential vs
  Non-Essential Functions" and the repository `repro_ptxas_ur_bug/README.md`.
* Automated line-level `ddmin`/greedy stripping *can* shrink the file further,
  **but only preserves the SASS signature** — it will happily remove `return`s /
  operands, because signature-checking does not check program semantics. We keep
  the semantically-valid minimal version here.

## Runtime out-of-bounds (honest scope)

* **This standalone file reproduces the *ptxas bug* (emitted SASS), not a
  guaranteed runtime fault.** A clean synthetic scene produces no actual
  out-of-bounds read on this H100/CUDA-12.6 box even though the buggy SASS is
  emitted, and the shipped `../repro.cu` likewise reports `ERROR SUMMARY: 0
  errors`. The runtime OOB is **intermittent** and depends on full warp
  divergence + scene complexity + the extreme register pressure of the full
  kernel.
* **Runtime reproduction (full project, pre-fix `efba1c8`, NOT this standalone
  file).** On nano5 H100 / CUDA 12.6:

```bash
git -C <repo> show efba1c8:src/gpu_render.cu > src/gpu_render.cu
make
compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42
# (bug is intermittent; repeat a few times in one srun allocation)
```

  Captured output in `RUNTIME_BASELINE.txt`:

```
Invalid __global__ read of size 4 bytes
    at renderSamplesKernel(GpuSceneView, ...)+0x4660
    by thread (1,0,1) in block (43,97,5)
    Address ...264 is out of bounds
    and is 5 bytes after the nearest allocation at ...200 of size 96 bytes
```

  `96 = 4 lights * sizeof(GpuLightSource=24)`; OOB read at `d_lights + 0x64`
  (`lights[4].center.y`, past `lightCount=4`). Fault offset `+0x4660`,
  block `(43,97,5)`.
* **The shipped README claim "A standalone minimal reproducer cannot be created
  from CUDA source alone" is not accurate** for the *compiler* bug: this
  standalone file *does* make `ptxas` emit the unsafe UR reuse (verified in
  SASS). It is accurate only insofar as the standalone file does not, on this
  machine, trigger the *runtime* out-of-bounds read. The known-good fix
  (commit `670461a`) removes `scene.itemCount`/`scene.lightCount` from `URx`:
  read `itemCount` per-lane (`volatile`), see `../repro.cu -DUSE_FIX`.

## Artifacts

| File | Purpose |
|------|---------|
| `isolated_repro.cu` | Truly-isolated, renamed, stripped standalone reproducer (SASS-level ptxas repro) |
| `sass_check.py` | Verify the sm_90 UR-clobber signature in emitted SASS |
| `reproduce.sh` | Compile + SASS check |
| `RUNTIME_BASELINE.txt` | Captured runtime OOB evidence (full-project pre-fix `efba1c8`) |
