# CUDA Runtime & Compiler Bug Postmortem (`sm_90` / H100)

Branch: `GPUbaseline`  
Target hardware / toolchain: NVIDIA H100 (`sm_90`), CUDA 12.6 (`nvcc` / `ptxas`)

This document records the CUDA runtime bugs encountered while bringing up `renderSamplesKernel` on H100, how they were diagnosed, how they were fixed, and rules to follow so we do not reintroduce them during future GPU optimizations.

---

## Summary

| # | Symptom | Root Cause | Fix | Commit |
|---|---|---|---|---|
| 1 | `CUDA error: operation not supported on global/shared address space` (`cudaErrorInvalidAddressSpace`, error 717) on kernel launch | Non-inlined device helpers + generic address-space pointer resolution across local/global/constant frames (`static __constant__ GpuSceneView`) | Mark device helpers `__device__ __forceinline__`, pass `GpuSceneView` by value (removing `static __constant__`), add `__launch_bounds__(128)` | `9a66219` |
| 2 | Intermittent `illegal memory access`; deterministic `Invalid __global__ read` at `d_lights + 0x64` (`lights[4].center.y`) under `compute-sanitizer --tool memcheck` | **`ptxas` `sm_90` backend codegen bug (`-O2`/`-O3`)** — `-Xptxas -O0` passes 10/10 on identical PTX; exact hardware state of `UR8`/`R6` still under live `cuda-gdb` verification (see [PTXAS_INVESTIGATION.md](PTXAS_INVESTIGATION.md)) | Load `lightCount` per-lane at kernel entry from a 32-element `const volatile int` device array (`d_lightCount`) into per-thread `R` registers; derive `pinnedMaxDepth` from it; split `intersectSphereDistance` to drop unused normal math inside light loops | `670461a` |

---

## Issue 1: `operation not supported on global/shared address space` (`9a66219`)

### Symptom
Running the benchmark on H100:
```bash
srun ./bin/pathTracing --bench --spp 64 --seed 42 --out out.txt --out-xyz out.xyz
```
failed immediately after launching `renderSamplesKernel` with:
```text
CUDA error at src/gpu_render.cu:1366: operation not supported on global/shared address space
```

### Root Cause
Device helper functions in `src/gpu_render.cu` were marked only `__device__` (not `__forceinline__`), and scene metadata lived in `static __constant__ GpuSceneView g_scene`. Across non-inlined ABI call boundaries with heavy reference/pointer arguments and register pressure, `ptxas` misclassified address spaces (attempting local-space operations on pointers resolved to global/shared/constant space).

### Fix
- Marked all device helpers in `src/gpu_render.cu` as `__device__ __forceinline__`.
- Added `__launch_bounds__(128)` to `renderSamplesKernel`.
- Removed `static __constant__ GpuSceneView g_scene` and `cudaMemcpyToSymbol`; pass `GpuSceneView scene` directly by value as a kernel parameter.
- Fixed an accompanying host-side material packing bug in `src/gpu_scene.cu` (`(gt.tags & 0x6U) == 0x4U` for opaque dielectrics) and added safe guards in `gcDiv`, `intersectSphereGeom`, LUT lookups, and `Pcg32::nextReal` sequencing under `-DGPU_DOUBLE`.

---

## Issue 2: Intermittent `illegal memory access` — `ptxas` `sm_90` `UR8` Bug (`670461a`)

### Symptoms
- Without `compute-sanitizer`: the program succeeded on most runs and intermittently crashed with `CUDA error: an illegal memory access was encountered`.
- With `compute-sanitizer --tool memcheck`: **deterministically** failed every run at the exact same location:
  - `Invalid __global__ read of size 4 bytes` inside `intersectSceneLights`
  - Address: `d_lights + 0x64` (`100` bytes = `lights[4].center.y`, 5 bytes past the 96-byte 4-light buffer `4 * sizeof(GpuLightSource)`)
  - Exact 10 divergent threads of block `(43, 97, 5)` on bounce 3 (after hitting `backWall` and running `sampleNEE` on bounce 2).

#### Why it was intermittent without `compute-sanitizer`
`cudaMalloc` pads small allocations like `d_lights` (96 bytes) to a 512-byte alignment block. Reading `lights[4]` (`+0x60..+0x77`) therefore did not immediately fault in hardware—it read uninitialized leftover VRAM. Only when that leftover VRAM happened to form a valid sphere intersection did `best.lightIdx` become `4`, causing `evalLightIntensity` to read a garbage `lutOffset` and crash out-of-bounds in `customLuts`.

### Diagnosis (Proving It Was a `ptxas` Bug)
1. **CPU ASan/UBSan check**: Compiling `src/gpu_scene.cu` and `src/gpu_render.cu` against a CPU mock harness with `-fsanitize=address,undefined` passed with zero out-of-bounds accesses in both FP32 and `-DGPU_DOUBLE`.
2. **Compiler optimization bisection**:
   - `nvcc -O0` **still failed** — because `nvcc -O0` only lowers host compiler optimization while leaving `ptxas` at `-O3`.
   - `nvcc -O3 -Xptxas -O2` **still failed**.
   - `nvcc -O3 -Xptxas -O0` **passed 10/10 runs** cleanly.
3. **SASS disassembly (`cuobjdump -sass /tmp/gpu_render_efba1c8.o`)**:
   In the pre-fix `-O3 -lineinfo` build (`efba1c8`), the faulting loop (`0x45c0..0x4dc0`) compiles to:
   ```sass
   /*0ef0*/   ULDC UR8, c[0x0][0x288] ;                        // BEFORE tracePath loop: UR8 = scene.lightCount (= 4)
   ...
   /*45c0*/   IMAD.MOV.U32 R6, RZ, RZ, RZ ;                    // R6 = 0
   /*4640*/   LDC.64 R2, c[0x0][0x280] ;                       // scene.lights reloaded fresh from param bank
   /*4650*/   IMAD.WIDE R2, R6, 0x18, R2 ;                     // addr = lights + R6 * 24
   /*4660*/   LDG.E R42, desc[UR6][R2.64+0x4] ;                // FAULTING PC (+0x4660): d_lights + 0x64 (R6 == 4)
   ...
   /*4d80*/   IADD3 R6, R6, 0x1, RZ ;                          // R6 += 1 (only write to R6 in loop)
   /*4da0*/   ISETP.GE.AND P1, PT, R6, UR8, PT ;               // loop exit test: i (R6) >= UR8
   /*4dc0*/   @!P1 BRA 0x4600 ;                                // only jump to 0x4600 in the entire binary
   ```
   - Follow-up static SASS checks (documented in full in [PTXAS_INVESTIGATION.md](PTXAS_INVESTIGATION.md)) ruled out both C++ UB and our initial hypothesis that epilogue `27d80` bypassed `BSYNC B9` (`0d70` is `maxDepth < 1`, never taken, and all `tracePath` exits branch to `27d40: BSYNC B9`).
   - Exact live hardware register values (`R6`, `UR8`, and warp lane PCs at `+0x4660`) can be captured directly via `repro_ptxas_ur_bug/probe_registers.sh`.

### Why Simpler Workarounds Fail
- **`#pragma unroll 1` alone**: Does not stop `ptxas` from holding `scene.lightCount` in `UR8`.
- **Empty `asm volatile("" : "+r"(nLights))` alone**: `cicc` emits `// begin inline asm` / `// end inline asm` with no instructions into the PTX, and `ptxas` still hoists the `.param` load (`c[0x0]`) into `UR8` before the loop and emits `MOV R21, UR8` right before the empty asm block.
- **Loading from a 1-element `const int *` without per-lane addressing**: All lanes read the same address, so `ptxas` can still classify the address/value as warp-uniform.
- **`-Xptxas -O0`**: Fixes the bug, but disables all backend optimizations and severely degrades GPU rendering performance.

### Fix (Keeps Full `-O3` Performance)
1. **Per-lane volatile load at kernel entry (`src/gpu_scene.cuh`, `src/gpu_scene.cu`, `src/gpu_render.cu`)**:
   - Upload a 32-element `int` array `d_lightCount` (128 bytes = 1 cache line) filled with 32 identical copies of `lightCount`, exposed via `scene.lightCountPtr`.
   - At the very start of `renderSamplesKernel` (while all 32 warp lanes are convergent, before any branch or loop):
     ```cpp
     const unsigned int laneId =
         (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31U;
     const int pinnedLightCount =
         (scene.lightCountPtr != nullptr)
             ? ((const volatile int *)scene.lightCountPtr)[laneId]
             : scene.lightCount;
     const int pinnedMaxDepth = maxDepth + (pinnedLightCount - scene.lightCount);
     ```
   - Because each lane reads from a **distinct volatile global address** (`base + laneId * 4`), neither `cicc` nor `ptxas` can fold, rematerialize from `c[0x0]`, or classify `pinnedLightCount` / `pinnedMaxDepth` as warp-uniform (`UR`). Both remain in per-thread `R` registers throughout `tracePath`, `intersectSceneLights`, `visibilityTest`, `sampleNEE`, `evalPNEE`, and `evalLightIntensity`.
   - Overhead is negligible: **one** coalesced 128-byte cache-line load per warp at kernel entry (not inside any loop).
2. **Remove unused normal calculation from light loops (`src/gpu_render.cu`)**:
   - Split `intersectSphereDistance` out of `intersectSphereGeom` so `intersectSceneLights` and `visibilityTest` skip computing the unused sphere normal (`v3Unit`) inside the loop, eliminating two of the three `CALL.REL.NOINC` + `BSSY`/`BSYNC` pairs per light iteration (`intersectSceneLights` computes `best.normal` once after the loop if a light was hit).
3. **Additional defensive fixes included**:
   - Bounds-check `lightIdx` in `evalLightIntensity`, `sampleNEE`, and `evalPNEE`.
   - Use `getLightIntensity(src, lambda)` instead of `src->intensity(lambda)` in `src/gpu_scene.cu` so `--scene` blackbody lights (where `src->intensity == NULL`) do not segfault on the host.
   - Keep `-lineinfo` in `makeMakefile.sh` `cudaFlags` (negligible runtime overhead; gives exact source lines in `compute-sanitizer`, `cuobjdump`, and `ncu`/`nsys`).

---

## Guidelines to Avoid Repeating These Issues

1. **Watch out for kernel-parameter loop bounds in heavily divergent kernels on `sm_90`**:
   Any loop whose upper bound is a uniform kernel parameter (`c[0x0]`) and whose body contains divergent control flow (`BSSY`/`BSYNC`) or IEEE FP32 slow-path calls (`sqrtf` / `/` without `--use_fast_math`) is vulnerable to `ptxas` `UR` live-range bugs at `-O2`/`-O3`. Derive such loop bounds from `pinnedLightCount` (or `pinnedLightCount - scene.lightCount` as a zero-valued per-thread offset) at the top of the kernel so they stay in per-thread `R` registers.
2. **Keep device helpers `__device__ __forceinline__` and avoid `static __constant__` structs** passed alongside complex local/global pointer graphs.
3. **Always distinguish `nvcc -O0` from `-Xptxas -O0` when debugging**:
   - `nvcc -O0` only disables host optimization (`ptxas` remains at `-O3`).
   - To test whether a GPU fault is a `ptxas` backend optimization bug, compare:
     ```bash
     nvcc -O3 -Xptxas -O0 -lineinfo ...
     ```
     against `-Xptxas -O2` / `-O3` under `compute-sanitizer --tool memcheck`.
4. **Standard verification workflow on H100 after kernel changes**:
   ```bash
   ./makeMakefile.sh example.c > Makefile
   make clean && make all
   srun compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42 --out out.txt --out-xyz out.xyz
   ```
   If `compute-sanitizer` reports an out-of-bounds read/write at a specific PC offset (e.g. `0x46d0`), inspect the surrounding SASS directly:
   ```bash
   cuobjdump -sass build/gpu_render.o | sed -n '/\/\*4600\*\//,/\/\*4e20\*\//p'
   ```
