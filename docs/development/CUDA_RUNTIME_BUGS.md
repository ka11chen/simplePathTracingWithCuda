# CUDA Runtime & Compiler Bug Postmortem (`sm_90` / H100)

Branch: `GPUbaseline`  
Target hardware / toolchain: NVIDIA H100 (`sm_90`), CUDA 12.6 (`nvcc` / `ptxas`)

This document records the CUDA runtime bugs encountered while bringing up `renderSamplesKernel` on H100, how they were diagnosed, how they were fixed, and rules to follow so we do not reintroduce them during future GPU optimizations.

---

## Summary

| # | Symptom | Root Cause | Fix | Commit |
|---|---|---|---|---|
| 1 | `CUDA error: operation not supported on global/shared address space` (`cudaErrorInvalidAddressSpace`, error 717) on kernel launch | Non-inlined device helpers + generic address-space pointer resolution across local/global/constant frames (`static __constant__ GpuSceneView`) | Mark device helpers `__device__ __forceinline__`, pass `GpuSceneView` by value (removing `static __constant__`), add `__launch_bounds__(128)` | `9a66219` |
| 2 | Intermittent `illegal memory access`; ASLR-dependent `Invalid __global__ read` at `d_lights + 0x64` (`lights[4].center.y`) under `compute-sanitizer --tool memcheck` | **Suspected convergence-barrier (`BSYNC`) issue on `sm_90` (hardware vs. `ptxas` attribution unknown)** — SASS that passes static `BSSY`/`BSYNC` checks lets 5 early-exit lanes pass the outer `BSYNC B0` early and execute epilogue `ULDC`, overwriting the warp-uniform register (`UR8`/`UR5`) holding `scene.lightCount = 4` while 27 lanes remain in `tracePath` (see [PTXAS_INVESTIGATION.md](PTXAS_INVESTIGATION.md)) | Load `lightCount` per-lane at kernel entry from a 32-element `const volatile int` device array (`d_lightCount`) into per-thread `R` registers (`670461a`, protects `lightCount` only — see risk note below); additionally avoid multi-level early `return` out of nested BVH `while`/`for` loops (`occluded = true; break;` + `if (occluded) break;` eliminates the premature `BSYNC` release itself) | `670461a` |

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

## Issue 2: Intermittent `illegal memory access` — Suspected `sm_90` `BSYNC` + `UR` Clobber (`670461a`)

### Symptoms
- Without `compute-sanitizer`: the program succeeded on most runs and intermittently crashed with `CUDA error: an illegal memory access was encountered`.
- With `compute-sanitizer --tool memcheck`: **deterministically** failed every run at the exact same location:
  - `Invalid __global__ read of size 4 bytes` inside `intersectSceneLights`
  - Address: `d_lights + 0x64` (`100` bytes = `lights[4].center.y`, 5 bytes past the 96-byte 4-light buffer `4 * sizeof(GpuLightSource)`)
  - Exact 10 divergent threads of block `(43, 97, 5)` on bounce 3 (after hitting `backWall` and running `sampleNEE` on bounce 2).

#### Why it was intermittent (~50% of runs, both natively and under `compute-sanitizer`)
In `-O3` / `-Xptxas -O1` builds, `ptxas` stores `scene.lightCount` (`= 4`) in `UR8` and reuses `UR8` in the epilogue (after the outer `BSYNC B9`) to hold a 64-bit `cudaMalloc` pointer (`scene.xyzTable` in `ptxO1`, `d_counts` in `-O3`). When other lanes of warp `z=1` escape past the outer `BSYNC` early and overwrite `UR8`, the loop exit comparison `ISETP.GE.AND P1, PT, R6, UR8, PT` performs a **signed** 32-bit comparison against `lo32(ptr)`:
- When Linux ASLR places the pointer with bit 31 = `0` (`(int32_t)lo32 > 4`, ~50% of runs): `4 >= UR8` is **false** → `i` reaches `4`, triggering an immediate `Invalid __global__ read` at `d_lights + 0x64` (`+0x60` in `ptxO1`) under `compute-sanitizer`, and walking off mapped GPU memory (`illegal memory access`) natively.
- When bit 31 = `1` (`(int32_t)lo32 < 0`, ~50% of runs): `1 >= UR8` is **true** → the light loop exits silently after 1 iteration with `0` memcheck errors (silently dropping lights 1–3 on bounce 3).
- Under `--use_fast_math`, `ptxas` holds `lightCount` in `UR5` and overwrites `UR5` in the epilogue with `blockDim.x = 8` (always positive `> 4`), making the fault 100% deterministic regardless of ASLR.

### Diagnosis (Proving Root Cause & Isolating the Exact Trigger)
1. **CPU ASan/UBSan check**: Compiling `src/gpu_scene.cu` and `src/gpu_render.cu` against a CPU mock harness with `-fsanitize=address,undefined` passed with zero out-of-bounds accesses in both FP32 and `-DGPU_DOUBLE`.
2. **Compiler optimization bisection**:
   - `nvcc -O0` **still failed** (host `-O0`, `ptxas` remains `-O3`).
   - `nvcc -O3 -Xptxas -O2` and **`-Xptxas -O1`** **still failed**.
   - `nvcc -O3 --use_fast_math` **still failed** (with `0` `CALL`s in `intersectSceneLights` and `UR5`/`B11`).
   - `nvcc -O3 -Xptxas -O0` **passed 10/10 runs** cleanly on identical `cicc -O3` PTX.
3. **Bit-level VMM proof (`ptxO1` & `efba1c8`)**:
   In `ptxO1`, `UR8` is written **only twice** in the entire 10,784-instruction binary: `00f40: ULDC UR8, c[0x0][0x288]` (`lightCount = 4`) before the loop, and `285e0: ULDC.64 UR8, c[0x0][0x2f8]` (`scene.xyzTable`) strictly **after** `28570: BSYNC B9`. Using CUDA VMM (`cuMemAddressReserve`) on the unmodified `ptxO1` binary (zero kernel changes, `d_lights` `NEG`):
   - `d_xyzTable = 0x700000000004` (`lo32 = 4`) → **`0 errors`**
   - `d_xyzTable = 0x700000000008` (`lo32 = 8`) → **`Invalid __global__ read` at `d_lights + 0x60` (`i = 4`), exact same 10 threads**
4. **Trigger isolation, standalone reproducer, and Step 20 verification (`repro_ptxas_ur_bug/repro_h100_bsync_bug.cu`)**:
   - Branchless `rayXsegmentIntersection` eliminated all `BMOV` barrier spills (`0` `BMOV`s) yet still failed identically; top-down delta debugging reduced the reproducer to a **100% standalone single-file kernel (`360` SASS insns, `B0..B4`, `0` `BMOV`, `0` `CALL`, `1` `BREAK`, 1 single 32-thread warp `dim3(8,4,1)`)** that crashes **natively** without `compute-sanitizer` (`off=4` PASS vs `off=0x10000000` `cudaErrorIllegalAddress`) under **all three `sm_90`-capable CUDA toolkits on the cluster (`12.2.91`, `12.4.99`, `12.6.85`, driver `550.127.08`)**.
   - Line-by-line `-Xptxas -O0` SASS audit confirmed `0` paths bypassing `BSYNC B0` and `0` `BREAK B0`/`BMOV B0`. Dynamic `__activemask()` verification confirmed all 32 lanes enter `BSSY B0` in lockstep (`0xffffffff`), while right after `BSYNC B0` the 5 early-exit lanes see **`0x00c18001`** (only those 5 lanes) across **`-O0`, `-O1`, and `-O3`**; attribution between `sm_90` hardware/ITS and `ptxas` remains open (no CUDA 12.8+ available on the cluster).
   - Replacing `if (anyHitObjectBlas(...)) return false;` inside `visibilityTest`'s nested TLAS `while`/`for` loop with 1-level `occluded = true; break;` + `if (occluded) break;` (`USE_FIX=1`) eliminates both the OOB fault and the early `BSYNC B0` exit (`__activemask() == 0xffffffff` for all 32 lanes).
   - **Workaround assessment (`670461a`)**: Live-`UR` SASS audit of `670461a` confirmed the **only** `UR` live across `tracePath` is `UR6` (`c[0x0][0x208]`), which is never overwritten in the epilogue, and a 4-pattern VMM determinism test (`small_pos`, `large_pos`, `small_neg`, `large_neg`) produced byte-for-byte identical RGB `.txt` outputs (`sha256 = ae3f1cc8...`, with expected FP64 `atomicAdd` order ULP variance in `.xyz`). However, `pinnedLightCount` protects only `lightCount` — applying the 1-level break fix in `visibilityTest` is still recommended so future edits cannot expose another live `UR`.
   - Full 20-step SASS audits, VMM proofs, ablation tables, and reproducer commands are documented in [PTXAS_INVESTIGATION.md](PTXAS_INVESTIGATION.md).

### Why Simpler Workarounds Fail
- **`#pragma unroll 1` alone**: Does not stop `ptxas` from holding `scene.lightCount` in `UR8`.
- **Empty `asm volatile("" : "+r"(nLights))` alone**: `cicc` emits `// begin inline asm` / `// end inline asm` with no instructions into the PTX, and `ptxas` still hoists the `.param` load (`c[0x0]`) into `UR8` before the loop and emits `MOV R21, UR8` right before the empty asm block.
- **Loading from a 1-element `const int *` without per-lane addressing**: All lanes read the same address, so `ptxas` can still classify the address/value as warp-uniform.
- **`-Xptxas -O0`**: Avoids the OOB crash (by not caching `lightCount` in a `UR`), but severely degrades GPU rendering performance (~6.3× slower), and Step 20 confirmed via audited SASS + `__activemask()` that the 5 early-exit lanes still pass `BSYNC B0` with mask `0x00c18001` at `-O0`.
- **`__syncwarp()` / `bar.warp.sync 0xffffffff` immediately after the outer loop**: `ptxas` optimizes it to a `NOP` because `ptxas` assumes the preceding `BSYNC B0` has already converged all 32 lanes.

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

1. **Watch out for kernel-parameter loop bounds & multi-level early returns in divergent loops on `sm_90`**:
   - Avoid multi-level early `return` directly out of nested BVH `while`/`for` loops (use 1-level `occluded = true; break;` + `if (occluded) break;` instead), which eliminates the observed early `BSYNC` exit itself rather than only protecting one `UR`.
   - Keep loop bounds derived from kernel parameters (`c[0x0]`) in per-thread `R` registers via `pinnedLightCount` as defense in depth, while bearing in mind that `pinnedLightCount` alone only protects `lightCount` if other `UR`s remain live across the loop.
2. **Beware ASLR false passes when testing `UR` corruption under `compute-sanitizer`**:
   When an epilogue overwrites a loop-bound `UR` with a 64-bit `cudaMalloc` pointer, ~50% of runs get `(int32_t)lo32 < 0` and silently exit the loop early with `0` memcheck errors. Always verify either via multiple runs (logging pointer `lo32` sign), via CUDA VMM fixed address placement, or with `--use_fast_math` (which reuses `UR` for `blockDim.x > 0`).
3. **Keep device helpers `__device__ __forceinline__` and avoid `static __constant__` structs** passed alongside complex local/global pointer graphs.
4. **Always distinguish `nvcc -O0` from `-Xptxas -O0` when debugging**:
   - `nvcc -O0` only disables host optimization (`ptxas` remains at `-O3`).
   - To test whether a GPU fault is a `ptxas` backend optimization bug, compare:
     ```bash
     nvcc -O3 -Xptxas -O0 -lineinfo ...
     ```
     against `-Xptxas -O1` / `-O2` / `-O3` under `compute-sanitizer --tool memcheck`.
5. **Standard verification workflow on H100 after kernel changes**:
   ```bash
   ./makeMakefile.sh example.c > Makefile
   make clean && make all
   srun compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42 --out out.txt --out-xyz out.xyz
   ```
   If `compute-sanitizer` reports an out-of-bounds read/write at a specific PC offset (e.g. `0x46d0`), inspect the surrounding SASS directly:
   ```bash
   cuobjdump -sass build/gpu_render.o | sed -n '/\/\*4600\*\//,/\/\*4e20\*\//p'
   ```
