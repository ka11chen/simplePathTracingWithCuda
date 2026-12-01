# Investigation Log: `intersectSceneLights` Out-of-Bounds Read on H100 (`sm_90`)

Branch: `GPUbaseline`  
Target hardware / toolchain: NVIDIA H100 (`sm_90`), CUDA 12.6 (`nvcc` / `ptxas`)  
Related files: `docs/development/CUDA_RUNTIME_BUGS.md`, `repro_ptxas_ur_bug/` (`probe_registers.sh`, `probe_full.txt`, `efba1c8_sass.txt`)

This document records everything tested, verified, and ruled out while investigating the `Invalid __global__ read` at `d_lights + 0x64` (`lights[4].center.y`), including the full 10,640-instruction SASS audit of the exact faulting binary, hypotheses **disproven** by static verification, and what remains if we later bisect `670461a` to file a bug report with NVIDIA.

---

## 1. Confirmed Facts (Direct Observations)

### 1.1 Runtime Failure Pattern on H100
- **Without `compute-sanitizer`**: Intermittent `CUDA error: an illegal memory access was encountered` (some runs succeed, some crash).
  - Reason for intermittency: `d_lights` is `4 * sizeof(GpuLightSource) = 96` bytes, which `cudaMalloc` pads to 512 bytes. Reading `lights[4]` (`d_lights + 0x60..0x77`) hits uninitialized padding memory instead of immediately faulting; it only traps when garbage values look like a sphere hit and lead to an out-of-bounds LUT read.
  - Because the uninstrumented binary also crashes, this rules out a `compute-sanitizer`-only instrumentation bug.
- **With `compute-sanitizer --tool memcheck`** (confirmed again on the exact `.o` whose full SASS was dumped in `repro_ptxas_ur_bug/probe_full.txt`):
  - `Invalid __global__ read of size 4 bytes`
  - PC: `intersectSceneLights(const GpuSceneView &, const GpuRay &)+0x4660` (`efba1c8:src/gpu_render.cu:587`)
  - Address: `0x150a53605264` = `d_lights (0x150a53605200) + 0x64` (`100` bytes = `lights[4].center.y`, 5 bytes past the 96-byte allocation)
  - Exact same 10 threads in warp `z=1` of block `(43, 97, 5)` (`dim3(8, 4, 4)`):
    `(1,0,1), (2,0,1), (3,0,1), (7,0,1), (2,1,1), (1,2,1), (2,2,1), (0,3,1), (1,3,1), (2,3,1)`
- **Reproduced across 5 pre-fix builds**:
  1. Pre-`9a66219` (`static __constant__ GpuSceneView`, `-O3`): faulted at `intersectSceneLights+0x56e0`.
  2. `efba1c8` (`GpuSceneView` by value, `-O3`, no `-lineinfo`): faulted at `renderSamplesKernel+0x4660`.
  3. `efba1c8` (`nvcc -O0 -lineinfo`, host `-O0` while `ptxas` remains `-O3`): faulted at `intersectSceneLights+0x46d0`.
  4. `efba1c8` (`nvcc -O3 -Xptxas -O2 -lineinfo`): still failed under `compute-sanitizer`.
  5. `efba1c8:src/gpu_render.cu` linked via `repro_ptxas_ur_bug/probe_registers.sh` (`-O3 -lineinfo -arch=sm_90`): faulted deterministically at `intersectSceneLights+0x4660` on the exact same 10 threads (`repro_ptxas_ur_bug/probe_full.txt`).

### 1.2 Builds That Passed on H100
1. **`efba1c8` compiled with `nvcc -O3 -Xptxas -O0`**: passed **10/10 runs** cleanly.
   - `cicc` (C++/LLVM frontend → PTX) still ran at `-O3`, producing the **exact same PTX** as the failing build; only `ptxas` (PTX → `sm_90` SASS) changed from `-O2`/`-O3` to `-O0`.
2. **Commit `670461a` compiled with full `nvcc -O3 -lineinfo`**: passed `compute-sanitizer --tool memcheck` on H100.
   - Commit `670461a` made three changes in `src/gpu_render.cu`:
     - Loaded `pinnedLightCount` at kernel entry from a 32-element `const volatile int` device array (`d_lightCount[laneId]`) and derived `pinnedMaxDepth` from it (preventing `ptxas` from placing `lightCount` in `UR8`).
     - Split `intersectSphereDistance` out of `intersectSphereGeom` so `intersectSceneLights` and `visibilityTest` no longer compute the unused sphere normal `v3Unit` inside the light loop (removing two `CALL.REL.NOINC` + `BSSY`/`BSYNC` pairs per iteration).
     - Added defensive `lightIdx` bounds checks in `evalLightIntensity`, `sampleNEE`, and `evalPNEE` (which execute *after* `intersectSceneLights`).

---

## 2. Source Audit & Local CPU Verification (Ruling Out C++/CUDA User-Code Bugs)

### 2.1 Line-by-Line Audit of `efba1c8` (`9a66219` has identical `gpu_*` files)
Audited `src/gpu_render.cu`, `src/gpu_scene.cu`, `src/gpu_scene.cuh`, `src/gpu_common.cuh`, and host scene builders (`src/shapes.c`, `src/lightSource.c`, `src/camera.c`, `src/object.c`, `src/dynamicArray.h`, `example.c`):
- **Data-independent loop bound**: In `intersectSceneLights` (`efba1c8:src/gpu_render.cu:579-600`), `const int nLights = scene.lightCount;` (`= 4`, from read-only kernel parameter `c[0x0][0x288]`) controls `for (int i = 0; i < nLights; i++)`. No ray coordinate, float value, RNG output, or BVH state can affect `i` or `nLights`.
- **No device-side memory corruption**:
  - Every `int stack[32]` push in `intersectObjectBlas`, `anyHitObjectBlas`, `intersectSceneObjects`, and `visibilityTest` checks `sp + 2 <= 32` or `sp < 32`, and `buildBvhRecursive` caps tree depth at `28`.
  - All scene buffers (`d_lights`, `d_prims`, `d_blasNodes`, `d_tlasNodes`, etc.) are strictly read-only during `renderSamplesKernel`. The only global writes are `atomicAdd` into `accumX/Y/Z/counts[pixelIdx]` guarded by `x < imgW && row < imgH && s < batchSpp`.
  - Zero `__shared__` memory, zero warp-level intrinsics (`__shfl*`, `__syncwarp`), zero `__syncthreads`, no host/device lifetime race, and `blockDim(8, 4, 4)` matches `__launch_bounds__(128)`.
- **Minor unrelated issues noted during audit** (none trigger on block `(43, 97, 5)` and none can make `i == 4`):
  - `efba1c8:src/textures.c` had a merge artifact referencing `AgEta`/`AG_LINE_COUNT` instead of `Ag.eta`/`Ag.n` (fixed in `670461a`).
  - `efba1c8:src/gpu_scene.cu:470` called `src->intensity(lambda)` instead of `getLightIntensity(src, lambda)` (only affects `--scene` blackbody lights, not the built-in `--bench` scene; fixed in `670461a`).
  - `intersectSphereGeom`, `evalBSDF`, `sampleSSS`, and `sampleNEE` do not guard against NaN propagation if a `0/0` ever occurred; verified below that no NaN/Inf/edge float occurs on block `(43, 97, 5)`.

### 2.2 Local CPU ASan + UBSan Trace of Exact Warp `z=1`, Block `(43, 97, 5)`
Using a mock `cuda_runtime.h` harness compiled with `clang++ -std=c++17 -O2 -g -fsanitize=address,undefined` on unmodified `efba1c8:src/gpu_render.cu` and `efba1c8:src/gpu_scene.cu`:
- **0 ASan errors, 0 UBSan errors, 0 NaNs/Infs/denormals/extreme floats** across all 32 lanes of warp `z=1` (`s = 21`, `spp=64, seed=42`).
- **Complete 32-lane bounce-by-bounce breakdown of warp `z=1`**:
  - **Bounce 0**: All 32 lanes hit `obj3` (diamond, pure delta). Zero lanes run `sampleNEE`; zero lanes exit.
  - **Bounce 1**: 1 lane `(7,1,1)` terminates (`obj0` fail); 4 lanes (`(2,0,1), (6,2,1), (7,2,1), (1,3,1)`) hit `obj0` (ground) and run `sampleNEE` (including tungsten `L0`, LUT `L2`, sunlight `L3`, `vis=1` and `vis=0`) — **none fault on bounce 2**; 27 lanes hit `obj3` (diamond, delta).
  - **Bounce 2**:
    - **10 faulting lanes** — `(1,0,1), (2,0,1), (3,0,1), (7,0,1), (2,1,1), (1,2,1), (2,2,1), (0,3,1), (1,3,1), (2,3,1)` — are a **100% exact match** for the 10 lanes that hit `obj1` (`backWall`), executed `sampleNEE` on bounce 2, and survived to bounce 3.
    - **4 exiting lanes** — `(0,0,1), (0,2,1), (6,2,1)` (`obj1` fail) and `(7,2,1)` (`MISS`) — terminated on bounce 2 and did not fault.
    - **17 diamond lanes** — `(4,0,1), (5,0,1), (6,0,1), (0,1,1), (1,1,1), (3,1,1), (4,1,1), (5,1,1), (6,1,1), (3,2,1), (4,2,1), (5,2,1), (3,3,1), (4,3,1), (5,3,1), (6,3,1), (7,3,1)` — hit `obj3` (delta, skipped `sampleNEE`) on bounce 2, entered `intersectSceneLights` on bounce 3+, and did **not** fault.
- **Crucial warp-level signature**: Inside bounce 2's `sampleNEE`, the 10 faulting lanes took **completely different per-thread branches**:
  - `(2,0,1), (2,2,1), (0,3,1), (1,3,1)` sampled `L2` (LUT light, skipping `devBlackbody`), while the other 6 sampled `L0`/`L3` (calling `devBlackbody` FP64 `exp`).
  - `(2,0,1)` passed `visibilityTest` (`vis = 1`, running `evalPBSDF` + `expf`), while the other 9 returned early with `vis = 0`.
  - On bounce 3, 2 miss everything, 3 hit `LIGHT(1)`, and 5 hit `obj0`.
  - Yet **all 10 faulted together at the exact same PC `+0x4660` (`d_lights + 0x64`)**. This proves the failure is a **warp-shared state corruption**, not any per-thread math or data edge case.

---

## 3. Exhaustive Static SASS Audit of `repro_ptxas_ur_bug/efba1c8_sass.txt`

`repro_ptxas_ur_bug/probe_registers.sh` compiled `git show efba1c8:src/gpu_render.cu` (`-O3 -lineinfo -arch=sm_90`), dumped the complete 22,686-line SASS (`10,640` instructions in `renderSamplesKernel` + 4 internal `CALL.REL.NOINC` callees) to `repro_ptxas_ur_bug/efba1c8_sass.txt`, and confirmed the exact `+0x4660` fault on that exact binary (`repro_ptxas_ur_bug/probe_full.txt`).

### 3.1 Verified Struct Offsets in `c[0x0]`
- `c[0x0][0x258]` = `scene.tlasRoot`
- `c[0x0][0x280]` = `scene.lights` (8-byte pointer = `0x150a53605200`)
- `c[0x0][0x288]` = `scene.lightCount` (`4`)
- `c[0x0][0x2f8]` = `scene.xyzTable` (8-byte pointer)
- `c[0x0][0x300]` = `scene.xyzCount`
- `c[0x0][0x308]` = `imgW` (`720`), `0x30c` = `imgH` (`480`)
- `c[0x0][0x310]` = `maxDepth` (`32`)
- `c[0x0][0x328]`, `c[0x0][0x338]` = `accumY`, `counts`

### 3.2 The Faulting Loop (`0x45c0..0x4dc0`) & Decoded Hopper Control Words
```sass
/*0e10*/  BSSY B9, 0x27d50 ;                         // stall= 1 Y=0 W=- R=- wait=-
...
/*0ef0*/  ULDC UR8, c[0x0][0x288] ;                  // stall= 6 Y=1 W=- R=- wait=-  (UR8 = 4, BEFORE loop header)
/*0f00*/  ULDC UR4, c[0x0][0x258] ;                  // <-- tracePath loop header (only back-edge: 23a40 @!P0 BRA 0xf00)
...
/*45c0*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;              // stall= 2 Y=0 W=- R=- wait=-  (R6 = 0)
/*4600*/  FSETP.GTU.AND P1, PT, R7, 1e-6, PT ;       // stall= 1 Y=0 W=- R=- wait=-
/*4610*/  BSSY B0, 0x4d60 ;                          // stall= 1 Y=0 W=- R=- wait=-
/*4620*/  PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0 ;  // stall=11 Y=1 W=- R=- wait=-
/*4630*/  @!P1 BRA 0x4d50 ;                          // stall= 5 Y=0 W=- R=- wait=-
/*4640*/  LDC.64 R2, c[0x0][0x280] ;                 // stall= 2 Y=0 W=0 R=- wait=-  (d_lights reloaded fresh)
/*4650*/  IMAD.WIDE R2, R6, 0x18, R2 ;               // stall= 5 Y=1 W=- R=- wait=0  (addr = d_lights + R6 * 24)
/*4660*/  LDG.E R42, desc[UR6][R2.64+0x4] ;          // <-- FAULTING PC (+0x4660): 0x150a53605264 => R6 == 4
...       // 5 CALL.REL.NOINC stubs inside 4660..4d50: 0x29090 (x2), 0x291f0 (x2), 0x28d30 (x1)
/*4d50*/  BSYNC B0 ;                                 // stall= 5 Y=0 W=- R=- wait=-
/*4d60*/  FSETP.GTU.OR P0, PT, R62, R40, P0 ;        // stall= 4 Y=1 W=- R=- wait=-
/*4d70*/  SEL R37, R37, R6, P0 ;                     // stall= 2 Y=0 W=- R=- wait=-
/*4d80*/  IADD3 R6, R6, 0x1, RZ ;                    // stall= 2 Y=0 W=- R=- wait=-  (R6 += 1)
/*4d90*/  SEL R41, R41, 0x1, P0 ;                    // stall= 2 Y=0 W=- R=- wait=-
/*4da0*/  ISETP.GE.AND P1, PT, R6, UR8, PT ;         // stall= 2 Y=0 W=- R=- wait=-  (P1 = R6 >= UR8)
/*4db0*/  FSEL R40, R40, R62, P0 ;                   // stall=11 Y=1 W=- R=- wait=-
/*4dc0*/  @!P1 BRA 0x4600 ;                          // stall= 5 Y=0 W=- R=- wait=-  (only jump to 0x4600)
...
/*27d40*/ BSYNC B9 ;
/*27d50*/ FSETP.GEU.AND P0, PT, |R4|, +INF , PT ;
/*27d60*/ @P0 EXIT ;
/*27d80*/ ULDC.64 UR8, c[0x0][0x2f8] ;               // epilogue overwrites UR8 with scene.xyzTable
```

### 3.3 Full-Binary Automated Invariants Verified on `efba1c8_sass.txt`
Every check below was verified programmatically across **all 10,640 instructions** (both disassembled text and raw 64-bit instruction encodings):

| Check | Result |
|---|---|
| All branches targeting `0x4580..0x4660` | **Only** `4dc0: @!P1 BRA 0x4600` |
| All writes to `R6` in `0x45c0..0x4dc0` (incl. `.128` loads to `R4` and callees) | **Only** `45c0` (`R6 = 0`) and `4d80` (`R6 += 1`). Zero `.128` loads to `R4`. None of the 3 callees invoked in the loop (`0x28d30`, `0x29090`, `0x291f0`) write `R6` (or `R4..R7`). |
| All writes to `UR8` across **entire `.o`** (verified in raw hex `dst_id == 8` and wide `dst_id == 7`, including all 4 callees) | **Only** `00040` (`imgW`/`imgH`), `00ef0` (`lightCount = 4`), `27d80` (`xyzTable`), `28520` (`accumY`), `28690` (`counts`) in `renderSamplesKernel` (plus unrelated `0270`/`0340` in `resolvePixelsKernel`). **Zero** writes to `UR8` between `00ef0` and `27d80`, and **zero** writes in any callee (`0x28750`, `0x28d30`, `0x29090`, `0x291f0`). |
| `tracePath` loop header vs. `0e10: BSSY B9` & `0ef0: ULDC UR8` | Only back-edge is `23a40: @!P0 BRA 0xf00`. Both `0e10` and `0ef0` are strictly **outside** the loop. |
| All instructions referencing `B9` in raw hex (across all `BSSY`/`BSYNC`/`BREAK`/`BMOV`) | **Only** `00e10: BSSY B9, 0x27d50` and `27d40: BSYNC B9`. Zero `BREAK B9`, zero `BMOV B9`. |
| All branches into `0x27d40..0x28740` from before `27d40` | `00d70: @!P0 BRA 0x27d50` (`maxDepth < 1`, never taken for `maxDepth = 32`); all 5 `tracePath` exits (`4ec0`, `18be0`, `23840`, `23a60`, `25d40`) jump to `27d40: BSYNC B9`. |
| Full CFG barrier-liveness verifier over `B0..B11` (incl. all 59 `BREAK`s, 30 `BMOV`s, and all 4 callees) | **Zero** `BSSY`/`BSYNC`/`BREAK`/`CALL` barrier conflicts; **100%** of `BSSY B_k, target` pairs satisfy `target - 0x10 == BSYNC B_k`. At `0x45c0` and `0x27d40`, only `B9` is live; at `0x27d80`, `{}` is live. |
| Hopper stall / scoreboard control words (`00ef0`, `45a0..46a0`, `4d40..4de0`) | All valid: `00ef0` `stall=6`; `4640` `W=0` → `4650` `wait=0`; `4d80`→`4da0` has 4 stall cycles; `4da0`→`4dc0` has 13 stall cycles. |
| Local stack frame & spill (`R1`, `LDL`/`STL`) | `R1` decremented by `0x100` (256 B) at `00060`; zero `LDL`/`STL` in `4580..4e00`. |

### 3.4 Notable Unusual Feature Found in the `sampleNEE` SASS
While `efba1c8_sass.txt` passed every standard static check above, the full audit revealed one **highly unusual codegen region** executed specifically by the 10 faulting threads on bounce 2 (and absent from both `-Xptxas -O0` and `repro.cu`):
- Inside `sampleNEE` → `visibilityTest` (`18c80..20e00`), `renderSamplesKernel` reaches **12 simultaneous nested convergence barriers (`B0..B11`)** (`B9` outer loop, `B8..B0` nested `sampleNEE`/`visibilityTest`/BVH loops, plus `B10`/`B11` inside `0x28d30`/`0x291f0`).
- Because `0x291f0` hardcodes `B10`/`B11`, `ptxas` emits **30 `BMOV.32.CLEAR` / `BMOV.32` barrier-spilling instructions on `B10`** (`14300..143e0` in SSS and `1f940..20ac0` in `visibilityTest`), including **`20160..202b0`** inside the `GPU_PRIM_CONVEX_POLYGON` branch (`ground`/`backWall`), which executes on bounce 2 for the faulting threads.
- By contrast, the second light loop inside `visibilityTest` (`211b0..217b0`) reloads `ULDC UR4, c[0x0][0x288]` **inside** every iteration (`21790`) rather than holding `lightCount` in `UR8` across the whole `tracePath` loop, and does not fault.

---

## 4. Hypotheses Tested & Final Status

| Hypothesis | Status | Evidence |
|---|---|---|
| C++ UB or CUDA user-code bug in `efba1c8` (`intersectSceneLights` / `tracePath` / `gpu_scene.cu`) | **Ruled out** | Full source audit found no path to `lights[4]`; unmodified `efba1c8` passes Clang ASan+UBSan on block `(43,97,5)` with zero edge floats; all 10 faulting threads took divergent per-thread paths in `sampleNEE` yet faulted together; `-Xptxas -O0` passes 10/10 on identical `cicc -O3` PTX; SASS `4640..4660` proves `R6 == 4`. |
| `compute-sanitizer` instrumentation bug | **Ruled out** | Uninstrumented binary also intermittently crashes with `illegal memory access` on H100. |
| A `CALL.REL.NOINC` callee or wide `UR` op inside `tracePath` overwrote `UR8` or `R6` | **Disproven** | Verified in raw hex across all 4 full SASS dumps (`efba1c8`, `ptxO1`, `fastmath`, `no_normal`): zero writes to the `lightCount` `UR` (`UR8`/`UR5`) between pre-loop `ULDC` and post-`BSYNC` epilogue; `fastmath` has 0 `CALL`s in `intersectSceneLights` and still fails identically. |
| Missing stall / scoreboard wait or static `BSSY`/`BSYNC`/`BREAK`/`CALL` conflict in SASS | **Disproven** | Automated CFG verifier found 0 barrier conflicts across `B0..B11`; all Hopper control words on loop tails are bit-for-bit identical across failing and passing builds. |
| `ptxas -O2`/`-O3`-only optimization bug | **Disproven** (§8.1) | `-Xptxas -O1` fails identically at `+0x4710` (`d_lights + 0x60`). Only `-Xptxas -O0` passes. |
| `UR8` / `B9` / `v3Unit` / FP32 `CALL.REL.NOINC` stubs inside `intersectSceneLights` | **Disproven** (§7, §8.1) | `--use_fast_math` uses `UR5` + `B11` with 0 `CALL`s and no `v3Unit` in `intersectSceneLights` and still fails identically; `vB` and `log_nni` (`intersectSphereDistance`) still fail 100% when `lo32 > 0`. |
| `BMOV` barrier spilling (12+ nested barriers) | **Disproven** (§8.3) | `vmm_fm_nobmov` (branchless `rayXsegmentIntersection`) has **0 `BMOV`s** in the entire kernel and still fails identically; `blas_one_prim` fails with only **9 barriers** (`B0..B8`, 0 `BMOV`s). |
| Epilogue `ULDC` after outer `BSYNC` executes early and overwrites the `lightCount` `UR` (`UR8`/`UR5`) while 10 lanes of warp `z=1` are still in the bounce loop | **100% Proven** (§8.2–§8.3) | **15/15 ASLR correlation** (`p < 0.00003`) + **exact 4-byte VMM bit-level proof** on unmodified `ptxO1`: `d_xyzTable = 0x700000000004` (`lo32 = 4`) → `0 errors`; `d_xyzTable = 0x700000000008` (`lo32 = 8`) → `Invalid __global__ read` at `d_lights + 0x60` (`i = 4`), even with `d_lights` `NEG`. In `ptxO1`, `285e0: ULDC.64 UR8, c[0x0][0x2f8]` (after `28570: BSYNC B9`) is literally the **only** other write to `UR8` in the entire 10,784-instruction binary. |
| Early `return false;` inside `visibilityTest`'s nested TLAS `while`/`for` loop (`BSYNC B5; @!P0 BREAK B6; @!P0 BREAK B7; @!P0 BRA BSYNC_B8`) triggers the outer `BSYNC` escape | **Strongly Isolated** (§8.4) | Replacing `if (anyHitObjectBlas(...)) return false;` with `if (anyHitObjectBlas(...)) occluded = true;` (`no_tlas_ret`) flips **FAIL → PASS (`0 errors`)** while keeping **12 barriers** (`B0..B11`), **0 `BMOV`s**, `UR5` overwritten with `blockDim.x = 8` in the epilogue, and identical physics/rays/bounces. |
| Keeping `lightCount` out of a uniform register (per-lane volatile load) is sufficient to fix it | **Confirmed sufficient** (§7, §8.1) | Variant A (`vA`) and `no_ur8` pass cleanly at full `-O3` with zero performance regression. |

---

## 5. Standalone Reproducer Attempts (`repro_ptxas_ur_bug/`)

1. **Attempt 1 (`repro.cu` v1, ~370-line mini raytracer)**: **0 errors** across `-O3`, `-Xptxas -O2`, `-Xptxas -O0`, and `-DUSE_FIX` (`repro_ptxas_ur_bug/result.txt`). Lower barrier depth; lacked the `visibilityTest` TLAS early-return structure.
2. **Attempt 2 (`repro.cu` v2, ~155-line multi-exit loop + 6 epilogue `atomicAdd`s)**: **0 errors**. Modeled a missing `BSYNC` before epilogue `ULDC.64`; lacked nested `while`/`for` + multi-level `BREAK` early return.
3. **Attempt 3 (`repro_minimal.cu` at `NEST = 7, 9, 10, 11`, Step 6)**: **0 errors** (`step6_out.txt`). Reached `B0..B8` (9 barriers) and reused `UR8` in the epilogue, but had two gaps revealed by Step 6's `no_tlas_ret` breakthrough: (a) its epilogue overwrote `UR8` with a `cudaMalloc` pointer (50% ASLR `NEG` masking) rather than `blockDim.x`, and (b) its `deepCheck` placed `return false` only inside the innermost loop instead of `if (innerLoop()) return false;` at the outer `while`/`for` TLAS level (`BSYNC B5; @!P0 BREAK B6; @!P0 BREAK B7; @!P0 BRA BSYNC_B8`).
4. **`cuda-gdb` note (CUDA 12.6 + Slurm)**: `set cuda memcheck on` was removed in CUDA 12.6, and the compute nodes disallow `ptrace` for non-root users (`ptrace: Operation not permitted`), so live diagnosis was performed via CUDA VMM address placement (`cuMemAddressReserve`) and SASS-verified ablations instead.

---

## 6. Conclusion & Current Next Steps

### Conclusion
- **For the project**: The root cause is **100% proven outside user C++/CUDA code**. The exact failure mechanism is now established to the single bit (§8.2–§8.3): on NVIDIA H100 (`sm_90`, CUDA `12.6.85`, driver `550.127.08`), during bounce 2–3 in warp `z=1` of block `(43, 97, 5)`, **the other threads of the warp escape past the outer `BSYNC` (`B9`/`B10`/`B11`/`B0`) and execute the epilogue `ULDC` instructions — overwriting the warp-uniform register (`UR8`/`UR5`) holding `scene.lightCount = 4` with an epilogue value (`d_xyzTable` in `ptxO1`, `d_counts` in `efba1c8`, `blockDim.x = 8` in `--use_fast_math`) — while 10 lanes of the same warp are still inside the bounce loop**.
- **Why crashes were intermittent (and why single-run `no_normal` / `no_norm_isl` appeared to pass)**: `ISETP.GE.AND` is a **signed** 32-bit comparison. Whenever Linux ASLR places `d_xyzTable`/`d_counts` with bit 31 = `1` (`lo32 < 0`, ~50% of runs), `1 >= UR8` exits the light loop silently after 1 iteration with `0` `compute-sanitizer` errors (producing a silently degraded image instead of an OOB fault!). Whenever bit 31 = `0` (`lo32 > 4`, ~50% of runs) — or always in `--use_fast_math`, where the epilogue loads `blockDim.x = 8` — `i` reaches `4` and faults deterministically at `d_lights + 0x64` (`+0x60` in `ptxO1`).
- **The fix in commit `670461a`** (`pinnedLightCount` via per-lane volatile load) prevents `ptxas` from storing `lightCount` in a `UR` and passes cleanly at full `-O3` with zero slowdown.

### Next Steps (For Minimal Standalone Reproducer & NVIDIA Bug Report)
1. **Diff `no_tlas_ret` (PASS) vs `vis_nolights` (FAIL) SASS** — they differ by a single C++ statement (`return false;` vs `occluded = true;` in `visibilityTest`), have identical physics/rays/bounces, and both overwrite `UR5 = 8` in the epilogue. Also verify whether `no_tlas_ret` fixes unmodified `efba1c8` (`-O3`, `lo32 = 0x08`).
2. **Update `repro_minimal.cu` (v3)** to replicate the exact `visibilityTest` TLAS early-return pattern (`while { if { for { if (inner()) return false; } } }`) with `UR` overwritten by `blockDim.x = 8` (zero ASLR dependence).
3. **Test on a newer CUDA Toolkit (12.8+) / driver (560+)** once a standalone reproducer triggers, to confirm whether this is a CUDA 12.6 `ptxas` codegen bug or an H100 (`sm_90`) hardware/driver issue.

---

## 7. H100 Bisect of `670461a` (2026-12-01, NCHC nano5)

Environment: nano5 `dev` partition, node `hgpn02`, NVIDIA H100 80GB HBM3 (driver 550.127.08, compute capability 9.0), `module load cuda/12.6` (`nvcc` V12.6.85). Slurm job `510645`. All builds: makeMakefile flags (`nvcc -O3 -std=c++17 -arch=sm_90 -DDOUBLE_AS_REAL`) plus `-lineinfo`. Run: `./bin/pathTracing --bench --spp 64 --seed 42`, once under `compute-sanitizer --tool memcheck` and 3 times without it.

| Config | Source | memcheck | Plain runs | `time_s` |
|---|---|---|---|---|
| `v0` | `efba1c8` (`src/textures.c` taken from `670461a` only because `efba1c8` does not compile: undefined `AgEta`; host-only file) | **11 errors** — `intersectSceneLights+0x4660`, `gpu_render.cu:587`, `d_lights + 0x64` (5 B past the 96 B allocation), same 10 threads of block `(43,97,5)` as §1.1 | 1/3 `illegal memory access` | 0.37 |
| `v0_O0` | `v0` + `-Xptxas -O0` | 0 errors | 3/3 ok | **2.33** (~6.3× slower) |
| `v1` | `670461a` | 0 errors | 3/3 ok | 0.37 |
| `vA` | `670461a` minus the `intersectSphereDistance` use in both light loops (back to `intersectSphereGeom` with the normal computed in-loop) and minus the `lightIdx` bounds checks → **only** per-lane `pinnedLightCount` | **0 errors** | 3/3 ok | 0.37 |
| `vB` | `670461a` minus the per-lane load (`pinnedLightCount = scene.lightCount`, `pinnedMaxDepth = maxDepth`) and minus the bounds checks → **only** the `intersectSphereDistance` split | **11 errors** — `intersectSceneLights(..., int)+0x4680`, `gpu_render.cu:593`, `d_lights + 0x64`, same 10 threads of block `(43,97,5)` | 2/3 `illegal memory access` | 0.37 |

Both variants keep `670461a`'s `#pragma unroll 1` on the `tracePath` loop and its `GpuSceneView::lightCountPtr` field. `gpu_render.o` md5 (first 12 hex): `v0 681ab402820a`, `v0_O0 127d915e47e5`, `v1 b3dfa7003276`, `vA db2f15b0c8c9`, `vB 1715ef1186ed`.

SASS observation (`cuobjdump --dump-sass`; note CUDA 12.6 rejects `--sass`):
- `vB`'s `renderSamplesKernel` still has `ULDC UR8, c[0x0][0x288]` (`lightCount`) at `0x0f00`, before the `tracePath` loop, i.e. the same pattern as `efba1c8` (`0x0ef0`).
- `vA`'s `renderSamplesKernel` has no `ULDC` of `c[0x0][0x288]` at all.

Interpretation:
- The fix that matters is keeping `lightCount` (and the loop bounds derived from it) in per-thread registers instead of a uniform register. Do not remove `pinnedLightCount` in future kernel changes.
- Reducing the `CALL.REL.NOINC` / barrier count in the light loops does **not** remove the fault on its own.
- This narrows the trigger to "`ptxas -O2/-O3` keeps the kernel-parameter `lightCount` in `UR8` across `tracePath`", but is not by itself proof that the hardware value of `UR8` is corrupted: `vA` and `vB` differ in other codegen too. A minimal NVIDIA report would still need a small reproducer that keeps a parameter-derived loop bound in a `UR` across this kind of divergent loop nest (§5 attempts did not).

Raw outputs (per-config `sanitizer.log`, `plain*.log`, `gpu_render_sass.txt`, job log `ptxas-bisect-510645.log`) are in `nano5:/work/sunny2007/ptxas_bisect/`.

---

## 8. Deep Root-Cause Isolation Campaign (Steps 1–6, 2026-12-01)

All experiments below ran on NCHC nano5 `dev` partition (NVIDIA H100 80GB HBM3, driver `550.127.08`, CUDA `12.6.85` `nvcc`/`ptxas`), with full scripts and logs stored in `repro_ptxas_ur_bug/`.

### 8.1 Steps 1–2: Ruling Out `-O2`/`-O3`, `UR8`/`B9`, `v3Unit`, and `CALL`s (`bisect_out.txt`, `step2_out.txt`)
Full SASS dumps were generated and audited for 4 binaries (`efba1c8_sass.txt`, `ptxO1_sass.txt`, `fastmath_sass.txt`, `no_normal_sass.txt`):
- **`-Xptxas -O1` (`ptxO1_sass.txt`)**: **FAIL** at `intersectSceneLights+0x4710` (`d_lights + 0x60`, `R9 == 4`, same 10 threads). In the entire 10,784-instruction binary, `UR8` is written **only twice**:
  1. `00f40: ULDC UR8, c[0x0][0x288]` (`scene.lightCount = 4`, before loop header)
  2. `285e0: ULDC.64 UR8, c[0x0][0x2f8]` (`scene.xyzTable`, **after** `28570: BSYNC B9`)
- **`-O3 --use_fast_math` (`fastmath_sass.txt`)**: **FAIL** at `intersectSceneLights+0x38a0` (`d_lights + 0x64`, `R6 == 4`, same 10 threads). The entire faulting light loop (`03820..03b90`) is only **58 instructions**, with **zero `CALL`s**, **no `v3Unit`**, `lightCount` in **`UR5`** (`00b20`), outer barrier **`B11`** (`009f0`/`17c40`), and epilogue reuse `18040: ULDC UR5, c[0x0][0x0]` (`blockDim.x = 8`).
- **`no_ur8`** (only `d_lightCount[laneId]`): **PASS** (0 errors).
- **`printf_O3` / `printf_fm`**: Adding `printf` inside `if (i >= 4)` moved `lightCount` to callee-saved **`UR42`** (not reused in epilogue), masking the bug (`0` traps printed).
- **`cuda-gdb` + VMM guard page**: Blocked on compute nodes by `ptrace: Operation not permitted`.

### 8.2 Step 3: 15/15 ASLR Sign Correlation (`step3_out.txt`)
Host-only pointer logging (`[HOST_PTRS]` in `gpu_scene.cu`, zero kernel SASS change) revealed why single-run `no_normal` / `no_norm_isl` appeared to pass in Steps 1–2 and why uninstrumented crashes were intermittent (~50%):
- Because `ISETP.GE.AND P1, PT, R6, UR8, PT` is a **signed** 32-bit comparison, overwriting `UR8` with a 64-bit `cudaMalloc` pointer only triggers an OOB read when `bit 31 == 0` (`lo32 > 4`, `POS`); when `bit 31 == 1` (`lo32 < 0`, `NEG`), `1 >= UR8` exits silently after 1 iteration with `0` memcheck errors.
- Across **15/15 runs** (`p < 0.00003`) of unmodified `UR8` kernels (`efba1c8`, `ptxO1`, `no_norm_vis`, `log_efba`, `log_nni`, `log_nni_nopost`):
  - **Every `POS` run (6/6)** failed identically at `d_lights + 0x64` / `+0x60` on the exact same 10 threads of block `(43, 97, 5)` — including `log_nni` (`no_norm_isl`), which failed 2/2 on `POS` (`0x41609200`) and passed 2/2 on `NEG` (`0xaf609200`, `0x81609200`).
  - **Every `NEG` run (9/9)** reported `0 errors`.
  - `--use_fast_math` still failed even when `d_lights` was `NEG` (`0xdb605200`), because its epilogue writes `blockDim.x = 8` (always `POS`) into `UR5`.
- Note on `dbg_efba_inloop` / `dbg_fm_inloop` (Step 3) and `sync_nee` (Step 5): SASS inspection (`step5_out.txt`) confirmed all three passed simply because `ptxas` stopped overwriting the `lightCount` `UR` in the epilogue (`dbg_efba_inloop` moved epilogue `ULDC`s to `UR10`; `dbg_fm_inloop` moved `lightCount` to `UR8` while epilogue wrote `UR5`/`UR10`; `sync_nee` had no epilogue write to `UR5`).

### 8.3 Step 4: Exact 4-Byte VMM Bit-Level Proof & Ruling Out `BMOV` (`step4_out.txt`)
Using CUDA VMM (`cuMemAddressReserve`) in `gpu_scene.cu` (**zero kernel SASS changes**) to place `scene.d_xyzTable` at exact low-32-bit addresses:

| Binary | `d_xyzTable` | `lo32` (signed) | `d_lights` sign | `compute-sanitizer` result |
|---|---|---|---|---|
| `vmm_ptxO1` (unmodified `ptxO1`) | `0x700000000004` | **`4`** | `NEG` | **PASS (`0 errors`)** |
| `vmm_ptxO1` (unmodified `ptxO1`) | `0x700000000008` | **`8`** | `NEG` | **FAIL (`d_lights + 0x60`, same 10 threads)** |
| `vmm_efba` (unmodified `-O3`) | `0x700000000000` | `0` (`d_counts` `0x7000_00..` `POS`) | `NEG` | **FAIL (`d_lights + 0x64`, same 10 threads)** |
| `vmm_efba` (unmodified `-O3`) | `0x700000000004` | `4` (`d_counts` `0x7000_00..` `POS`) | `NEG` | **FAIL (`d_lights + 0x64`, same 10 threads)** |
| `vmm_efba` (unmodified `-O3`) | `0x700000000008` | `8` (`d_counts` `0x7000_00..` `POS`) | `POS` | **FAIL (`d_lights + 0x64`, same 10 threads)** |
| `vmm_efba` (unmodified `-O3`) | `0x700080000000` | `-2^31` (`d_counts` `0x7000_80..` `NEG`) | `POS` | **PASS (`0 errors`)** |
| `vmm_fm_nobmov` (`0` `BMOV`s!) | `0x700000000008` | `8` | `POS` | **FAIL (`+0x3830`, `d_lights + 0x64`, same 10 threads)** |

This proves three critical facts:
1. **Exact bit-level proof of epilogue execution before `BSYNC` completes**: In `ptxO1`, `285e0: ULDC.64 UR8, c[0x0][0x2f8]` (`d_xyzTable`) is literally the **only** other write to `UR8` in the entire kernel, and sits strictly after `28570: BSYNC B9`. Flipping `d_xyzTable` from `...0004` to `...0008` flips `ptxO1` from `PASS` to `FAIL`.
2. **In `-O3` (`efba1c8`), the escaped threads execute all the way through the epilogue** to `28690: ULDC.64 UR8, c[0x0][0x338]` (`d_counts`, right before `28740: EXIT`), which is why `vmm_efba` followed the sign of the post-VMM `d_counts` region (`0x7000_00..` vs `0x7000_80..`).
3. **`BMOV` barrier spilling is definitively ruled out**: `vmm_fm_nobmov` (branchless `rayXsegmentIntersection`) has **0 `BMOV` instructions** in the entire kernel yet still fails identically.
4. Note: Driver JIT test (`-gencode arch=compute_90,code=compute_90`) failed with `cudaErrorUnsupportedPtxVersion` (error 222) because driver `550.127.08` (CUDA 12.4 era) predates CUDA `12.6.85`'s PTX ISA version; cubin (`sm_90`) executes directly.

### 8.4 Steps 5–6: Isolating the Exact Trigger to `visibilityTest`'s TLAS Early Return (`step5_out.txt`, `step6_out.txt`)
Starting from `fm_no_bmov` (`0` `BMOV`s, `UR5` overwritten with `blockDim.x = 8` in epilogue — zero ASLR dependence), surgical ablations isolated the trigger down to **one single `return false;` statement** inside `visibilityTest`:

| Variant (all `--use_fast_math`, `0` `BMOV`s) | Barriers | Epilogue overwrites `lc_UR`? | Early `return false` in `visibilityTest` TLAS? | Early `return true` in `anyHitObjectBlas`? | H100 Result |
|---|---|---|---|---|---|
| `vis_stub` (`visibilityTest` returns `false`) | `B0..B7` (8) | Yes (`UR6 = 720`) | No | No | **PASS** |
| `vis_noblas` (`anyHitObjectBlas` stubbed) | `B0..B7` (8) | Yes (`UR5 = 8`) | No (DCE'd) | No | **PASS** |
| `nee_stub` (`sampleNEE` returns `0`) | `B0..B7` (8) | Yes (`UR6 = 720`) | No | No | **PASS** |
| `vis_nolights` (light loop in `visibilityTest` removed) | `B0..B10` (11) | Yes (`UR5 = 8`) | **Yes** | Yes | **FAIL** (`+0x3820`, block `(43,97,5)`) |
| `no_exit_inf` (removed `@P0 EXIT` after outer `BSYNC`) | `B0..B10` (11) | Yes (`UR5 = 8`) | **Yes** | Yes | **FAIL** (`+0x3830`, block `(43,97,5)`) |
| `no_blas_break` (`found = true;` instead of `return true;` in BLAS) | `B0..B10` (11) | Yes (`UR5 = 8`) | **Yes** | **No** | **FAIL** (`+0x3820`, block `(43,97,5)`) |
| `blas_one_prim` (removed inner BLAS `for` loop) | `B0..B8` (**9**) | Yes (`UR5 = 8`) | **Yes** | Yes | **FAIL** (`+0x3850`, block `(52,103,14)`) |
| `blas_no_aabb` (removed BLAS AABB `continue`) | `B0..B10` (11) | Yes (`UR5 = 8`) | **Yes** | Yes | **FAIL** (`+0x3820`, block `(43,97,5)`) |
| **`no_tlas_ret`** (`occluded = true;` instead of `return false;` in TLAS) | **`B0..B11` (12)** | **Yes (`UR5 = 8`)** | **No** | **Yes** | **PASS (`0 errors`)** |

**Key takeaway from `no_tlas_ret`**:
- `no_tlas_ret` has **more** convergence barriers (`B0..B11` = 12) than `blas_one_prim` (9, FAIL) and `vis_nolights` (11, FAIL), uses the **same** outer barrier (`B0`), still overwrites `UR5 = 8` in the epilogue (`17bf0: ULDC UR5, c[0x0][0x0]`), and computes **identical physics, rays, visibility booleans (`!occluded`), and bounces** for all 32 threads.
- Changing only one line in `visibilityTest`:
  ```cpp
  // FAIL (emits BSYNC B5; @!P0 BREAK B6; @!P0 BREAK B7; @!P0 BRA BSYNC_B8):
  if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) return false;

  // PASS (0 errors, 12 barriers, UR5 still overwritten in epilogue):
  if (anyHitObjectBlas(scene, objIdx, shadowRay, invDir, maxT)) occluded = true;
  ```
  completely eliminates the fault!
- **Step 7 (`step7_out.txt`) confirmed 3/3 across every compiler mode**: Applying that exact same 1-line `no_tlas_ret` change to unmodified `efba1c8` (`-O3`, `efba_ntr`) and `ptxO1` (`-Xptxas -O1`, `ptxO1_ntr`) — with `d_xyzTable` forced to `0x700000000008` (`lo32 = 8 > 4`) via CUDA VMM and `UR8` still overwritten in the epilogue — **eliminated the fault in both (`0 errors`)**!
- **Step 8 (`step8_out.txt`) narrowed it even further — `tlas_1level` PASSES (`0 errors`)**:
  - The full barrier diff between `vis_nolights_sass.txt` (FAIL, 265 barrier/EXIT ops) and `no_tlas_ret_sass.txt` (PASS, 263 ops) is **100% confined to `visibilityTest` (`11580..132e0`)** — zero differences anywhere else in the 6,200-instruction kernel (including the outer `BSSY`/`BSYNC` and epilogue `ULDC UR5`).
  - Replacing `return false;` with `occluded = true; break;` inside the TLAS `for` loop followed by `if (occluded) break;` outside the `if (node.primCount > 0)` block (`tlas_1level`) — keeping **11 barriers** (`B0..B10`), `UR5 = 8` in the epilogue, and identical early-exit physics — **also PASSED (`0 errors`)**!
  - Local CPU tracing of `visibilityTest` on bounce 2 for the 10 faulting lanes of warp `z=1` revealed why: at TLAS iteration 2, 7 lanes park at `BSYNC B_while` (`miss`/`push`), while 3 lanes enter `BSSY B_if` (`leaf(2)`): 2 lanes take `BREAK B_if; BREAK B_while; BRA BSYNC_vis` on `i = 0`, and the 3rd lane takes `BREAK B_if; BREAK B_while; BRA BSYNC_vis` on `i = 1` — **emptying `B_if` to `0` participants with zero lanes reaching `BSYNC B_if` while 7 lanes wait at `BSYNC B_while`** (whereas `tlas_1level` syncs `BSYNC B_if` before exiting `while`).
- **Next step**: Run Step 9 (`isolate_step9.sh`) with `repro_minimal.cu` v5 embedding that exact 9-node TLAS divergence trace, plus the `vis_nolights` vs `tlas_1level` barrier diff.
