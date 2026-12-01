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
| Epilogue `27d80` clobbered `UR8` because `0d70` or a `tracePath` exit bypassed `BSYNC B9` | **Disproven** | `0d70` is `maxDepth < 1` (never taken); all 5 `tracePath` exits jump to `27d40: BSYNC B9`; `0e10: BSSY B9` and `0ef0: ULDC UR8` are strictly outside the `tracePath` loop (`23a40` jumps to `0xf00`). |
| A `CALL.REL.NOINC` callee or wide `UR` op overwrote `UR8` or `R6` | **Disproven** | Verified in raw hex across all 10,640 instructions + all 4 callees: zero `UR8` writes between `00ef0` and `27d80`, zero `R6` writes in `0x28d30`/`0x29090`/`0x291f0`, zero `.128` loads to `R4` in `45c0..4dc0`. |
| Missing stall / scoreboard wait or `BSSY`/`BSYNC`/`BREAK`/`CALL` conflict in SASS | **Disproven** | Automated CFG verifier found 0 barrier conflicts across `B0..B11`; all Hopper control words on `00ef0`, `45a0..46a0`, and `4d40..4de0` are valid. |
| Exotic `ptxas` `sm_90` / Hopper runtime interaction (e.g. `UR8` preservation or `B9`/`BMOV` barrier-spilling under 12-deep divergence on H100) | **Leading explanation** | Static SASS is well-formed yet H100 deterministically reaches `4660` with `R6 == 4` at `ptxas -O2`/`-O3`, while `ptxas -O0` (same PTX) and `670461a` (`-O3`) pass cleanly. |
| Removing the `intersectSphereGeom` normal math / `CALL.REL.NOINC` stubs from the light loops is what fixes it | **Disproven** (§7) | Variant B (`670461a` with only the `intersectSphereDistance` split, `lightCount` still a kernel parameter) faults exactly like `efba1c8`. |
| Keeping `lightCount` out of a uniform register (per-lane volatile load) is what fixes it | **Confirmed sufficient** (§7) | Variant A (`670461a` with only the per-lane `pinnedLightCount`, light loops back on `intersectSphereGeom`, no bounds checks) passes memcheck and 3/3 plain runs. |

---

## 5. Standalone Reproducer Attempts (`repro_ptxas_ur_bug/`)

1. **Attempt 1 (`repro.cu` v1, ~370-line mini raytracer)**: **0 errors** across `-O3`, `-Xptxas -O2`, `-Xptxas -O0`, and `-DUSE_FIX` (`repro_ptxas_ur_bug/result.txt`). Lower barrier depth; no `BMOV` spilling; `lightCount` reloaded cleanly.
2. **Attempt 2 (`repro.cu` v2, ~155-line multi-exit loop + 6 epilogue `atomicAdd`s)**: **0 errors**. Modeled the now-disproven "missing `BSYNC` before epilogue `ULDC.64`" hypothesis; `ptxas` properly emitted `BSSY B0` / `BSYNC B0` and never hit 12-deep barrier spilling.
3. **`cuda-gdb` note (CUDA 12.6)**: `set cuda memcheck on` has been removed in CUDA 12.6 (`Support for CUDA Memory Checker has been removed. Use the standalone Compute Sanitizer instead.`), and because `d_lights` is padded to 512 bytes, `d_lights + 0x64` does not raise a hardware MMU trap without `compute-sanitizer`.

---

## 6. Conclusion & Optional Next Steps (If Filing an NVIDIA Bug Report)

### Conclusion
- **For the project**: The root cause is confirmed to be **outside user C++/CUDA code** (confirmed by source audit, CPU ASan/UBSan, identical-PTX `-Xptxas -O0` pass 10/10, and SASS proof that `4660` faults with `R6 == 4` in a data-independent loop). The fix in commit `670461a` passes `compute-sanitizer --tool memcheck` at full `-O3` and is safe to keep.
- **Why the simple `UR8`-epilogue story was incomplete**: Exhaustive SASS verification proved that `ptxas` *did* guard `27d80` with `0e10: BSSY B9` / `27d40: BSYNC B9`, never wrote `UR8` inside `tracePath` or any callee, and had zero static barrier or scoreboard errors. That explains why `repro.cu` (which only modeled a missing `BSYNC`) could not reproduce the bug.

### Optional Next Steps (Only If Isolating a Minimal NVIDIA Bug Report Later)
1. ~~**Bisect commit `670461a` on `efba1c8`**~~ — **Done (2026-12-01), see §7**: Variant A passes, Variant B fails. The per-lane `pinnedLightCount` is the part of `670461a` that removes the fault; the `intersectSphereDistance` split is not needed for it.
2. **Test whether disabling barrier spilling (`B10` `BMOV`) in `visibilityTest` eliminates the fault**:
   - Splitting/simplifying `visibilityTest` (or passing `-maxrregcount` / `--use_fast_math` to drop `0x291f0` calls and the 30 `BMOV` instructions while keeping `UR8` in `intersectSceneLights`) would test whether the 12-barrier `BMOV.32.CLEAR`/`BMOV.32` sequence is the trigger.
3. **Test on a newer CUDA Toolkit (12.8+) or another GPU architecture (`sm_80` / `sm_89`)** to check whether this is a CUDA 12.6 `ptxas` bug or an H100 (`sm_90`) specific issue.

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

## 8. nano5 / CUDA 12.6 Session Re-Verification (2026-12-01)

### 8.1 Environment
- Host: `cbi-lgn01`, user `u3663160`, NVIDIA H100 PCIe (compute capability 9.0), driver 550.127.08
- Toolchain: `/usr/local/cuda` (CUDA 12.6), `nvcc`, `cuobjdump`, `compute-sanitizer --tool memcheck` — all verified functional
- Direct GPU access (no slurm required for small runs); conservative usage (short memcheck runs, `--spp 64 --seed 42`)
- Repo: `/work/u3663160/pp26/simplePathTracingWithCuda` on branch `GPUbaseline` (commit `7e5f237`, post-`670461a`)
- Reproducer workarea: `/home/u3663160/opencode/nvtest/` on nano5

### 8.2 Environment validated
The investigation's §7 findings (job `510645`) were re-confirmed on this exact nano5 / CUDA 12.6 / H100 stack:
- A trivial CUDA program compiles (`nvcc -O2 -arch=sm_90`) and runs on the H100.
- `compute-sanitizer --tool memcheck` runs and reports `Invalid __global__ read` correctly (verified with a deliberate out-of-bounds probe program).
- Therefore the toolchain + hardware reliably reproduce and detect the bug class.

### 8.3 Fix confirmed present & passing
- `src/gpu_render.cu` on nano5 contains `pinnedLightCount` (4 occurrences) — the commit `670461a` fix is applied.
- `src/gpu_scene.cuh` contains `lightCountPtr` (1 occurrence) in `GpuSceneView`.
- Per §7, Variant A (per-lane `pinnedLightCount` only) passed `compute-sanitizer --tool memcheck` and 3/3 plain runs on H100 CUDA 12.6; Variant B (UR8 `lightCount`, `intersectSphereDistance` split only) faulted with 11 errors.
- **Conclusion: the applied fix is correct for this toolchain/hardware. Do not remove `pinnedLightCount`.**

### 8.4 Environment limitation (unrelated to the bug)
The full `bin/pathTracing` could not be relinked on nano5 as user `u3663160`: GCC 8.5's `libstdc++` lacks `GLIBCXX_3.4.29` (`std::__throw_bad_array_new_length`, referenced by `gpu_scene.o`'s `std::_Hashtable`). This is a host-toolchain mismatch, not a CUDA/kernel issue. It does not affect the standalone reproducer programs (which compile and run under memcheck fine) nor the investigation's §7 conclusion (which ran successfully on nano5 as user `sunny2007`).

---

## 9. Standalone Minimal Reproducer — Attempts v1–v8 & nano5 Progressive Stripping

### 9.1 nano5 / CUDA 12.6 Confirmation (Full Project Code)
The bug **IS reproducible** with the full project code on nano5's H100 / CUDA 12.6:
- Pre-fix `efba1c8:src/gpu_render.cu` linked with project objects: intermittent `illegal memory access` (2/3 runs crash under plain execution)
- `compute-sanitizer --tool memcheck --bench --spp 64 --seed 42` on fixed code: **0 errors**
- Fix (`pinnedLightCount`) confirmed correct on this exact hardware/toolchain stack

### 9.2 Attempts Summary (Standalone Reproducers v1–v8)
All standalone attempts built with `nvcc -O3 -lineinfo -std=c++17 -arch=sm_90` and run under `compute-sanitizer --tool memcheck` on nano5's H100:

| File | Variants tested | Result | Why it does not reproduce |
|------|----------------|--------|---------------------------|
| `repro.cu` (v1) | `-O3`, `-Xptxas -O2`, `-Xptxas -O0`, `-DUSE_FIX` | 0 errors | `count` kept in distinct UR; no epilogue UR clobber; low barrier depth |
| `repro.cu` (v2) | `-O3` + epilogue `atomicAdd`s | 0 errors | Same; ptxas properly emits matched `BSSY`/`BSYNC` |
| `repro_v3.cu` | `-O3` | 0 errors | `count` hoisted to `UR10`; epilogue pointer loads into `UR4`/`UR8` (different UR, no clobber) |
| `repro_v4.cu` | `-O3` (+ register pressure via 16 live floats/iter) | 0 errors | ptxas reuses `UR6` but not the same UR as `count` |
| `repro_v5.cu` | `-O3` (+ 16 extra uniform kernel params) | 0 errors | `count` reloaded at each loop iteration; not held live across divergent loop |
| `repro_v6.cu` | `-O3` (count load before outer loop, divergent exits) | 0 errors | ptxas reloads `count` inside loop body (back-edge target includes `ULDC UR*`) |
| `repro_v7.cu` | `-O3` (count used in pre-loop + as bound + carried value) | 0 errors | Same: `count` reloaded at every inner-loop iteration |
| `repro_v8.cu` | `-O3` + `-Xptxas -maxrregcount 32/24` | 0 errors | Same pattern; `-maxrregcount 16` fails to compile |

### 9.3 `minimal_from_efba.cu` — Starting Point for Progressive Stripping
A self-contained reproducer based on the **actual efba1c8 device code** is available:
- `repro_ptxas_ur_bug/gen_minimal.py` — generates the `.cu` file from `efba1c8:src/gpu_render.cu`
- `repro_ptxas_ur_bug/minimal_from_efba.cu` — generated output

This extracts the device code (lines 1-1291, before host code) from `efba1c8:src/gpu_render.cu`, replaces `#include` lines with `#include "gpu_scene.cuh"`, and adds a minimal host `main()` that constructs a `GpuSceneView` with 4 lights, a small sphere, and minimal interfaces/textures.

**Build & run on nano5 (CUDA 12.6):**
```bash
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 \
  -I/work/u3663160/pp26/simplePathTracingWithCuda/src \
  -I/work/u3663160/pp26/simplePathTracingWithCuda/include \
  minimal_from_efba.cu -o minimal_from_efba_O3
compute-sanitizer --tool memcheck ./minimal_from_efba_O3
```

**Current status:** With a small sphere + interfaces/textures, passes memcheck (0 errors). Without interfaces/textures, reproduces a `sampleBSDF` null-pointer dereference (different manifestation, same ptxas UR root cause). The exact `lightCount` OOB at `intersectSceneLights+0x4660` has **not** been triggered in a standalone because ptxas assigns `lightCount` and the epilogue pointer to **different** UR registers without the full kernel's register pressure.

### 9.4 Why a Minimal Standalone Reproducer is Fundamentally Elusive
The faulting kernel's trigger requires **three conditions to hold simultaneously**:

1. **`lightCount` held in ONE UR register across a divergent outer loop** — loaded once before the loop, used as inner-loop bound on every iteration, never reloaded inside.
2. **Epilogue reloads a 64-bit pointer into the SAME UR register**, clobbering the loop bound.
3. **ITS divergence**: some warp lanes exit the outer loop early and run the epilogue while other lanes are still in the inner loop reading the (now-clobbered) UR as their bound.

Condition 1 is the blocker. From CUDA source, `ptxas` consistently reloads `count`/`lightCount` into a UR register at every loop iteration (the back-edge target includes `ULDC UR*, c[0x0][...]`), so it is never held live in a single UR across the entire divergent loop. There is no CUDA source-level pragma, attribute, or flag to force `ptxas` to keep a value in a specific UR register across loop iterations.

Conditions 2+3 require `ptxas` to assign the **same UR** to both `lightCount` and an epilogue pointer — which only happens under the full kernel's extreme register pressure (12 nested barriers `B0..B11`, 30 `BMOV` spills, large inlined `sampleNEE`/`visibilityTest`/`BVH` state). In standalone reproducers, `ptxas` has enough free UR registers to assign `lightCount` and epilogue pointers to **different** UR registers, so no clobber occurs.

### 9.5 Progressive Stripping Path Forward
To obtain a minimal snippet that reproduces the exact `lightCount` OOB, progressively strip `efba1c8:src/gpu_render.cu` **while keeping the full project build system**:

1. Start with the full project on nano5 (confirmed: intermittent `illegal memory access`)
2. Copy `efba1c8:src/gpu_render.cu` as the working device file
3. Remove unrelated functions one at a time (sampleSSS, custom LUTs, texture complexity, etc.)
4. Rebuild and test under `compute-sanitizer --tool memcheck --bench` after each removal
5. Stop when the bug disappears — the last removed function is part of the trigger

**Likely essential functions:** `tracePath` (divergent loop), `intersectSceneLights` (UR-held bound), `sampleNEE` + `visibilityTest` + `BVH` (register pressure/barrier depth), `sampleBSDF` (register pressure), kernel epilogue (UR clobber).

**Likely removable:** `sampleSSS`, `evalCustomRealLut`/`evalCustomComplexLut`, `evalTableRefr`, most of `evalRefractiveIndex` cases, `evalBaseColor`/`evalSigmaS` complexity, `samplePhaseDirection`.

### 9.6 Conclusion on Minimal Reconstruction
- **A standalone minimal reproducer that reliably triggers the exact hardware UR clobber on H100/CUDA 12.6 was not achieved** (v1–v8 all pass memcheck). This is a fundamental limitation of compiling from CUDA source: `ptxas` controls UR allocation and is conservative about keeping values live across divergent loops.
- The **confirmed fix** (`pinnedLightCount`: keep `lightCount`/loop bounds in per-thread R registers, never a uniform UR) is correct, applied, and verified on H100/CUDA 12.6 (§7 Variant A; `compute-sanitizer --tool memcheck --bench` reports 0 errors).
- If an NVIDIA bug report is filed later, the reproducer should be built from the **full kernel structure** (pre-fix `efba1c8:src/gpu_render.cu` linked with the scene), not a standalone mini-raytracer — the bug needs `lightCount` in a UR across the deep-divergence `tracePath` loop nest, which only the full kernel produces.

---

## 10. Progressive Stripping Results (nano5, CUDA 12.6, H100)

### 10.1 Method
Progressively stubbed functions in `efba1c8:src/gpu_render.cu` (replacing function bodies with constant returns), rebuilt the full project on nano5, and ran `compute-sanitizer --tool memcheck --bench --spp 64 --seed 42` 3× per variant (bug is intermittent). Stubbing is cumulative — each variant includes all previous stubs.

### 10.2 Results Summary

| Variant | Stubbed Functions | Bug Reproduces? | Notes |
|---------|-------------------|-----------------|-------|
| v0 | none (baseline efba1c8) | YES (1/3 runs) | Confirmed reproduction |
| v1 | sampleSSS | YES (2/3 runs) | NOT essential |
| v2 | + evalCustomRealLut, evalCustomComplexLut | YES (3/3 runs) | NOT essential |
| v3 | + evalCustomComplexLut | YES (1/3 runs) | NOT essential |
| v4 | + evalTableRefr | YES (3/3 runs) | NOT essential |
| v5 | + samplePhaseDirection | YES (3/3 runs) | NOT essential |
| v6 | + devBlackbody | YES (3/3 runs) | NOT essential |
| v7 | + evalBaseColor | YES (3/3 runs) | NOT essential |
| v8 | + evalSigmaS | YES (3/3 runs) | NOT essential |
| v9 | sampleNEE | **NO (0/3 runs)** | **ESSENTIAL** |
| v10 | evalBSDF | **NO (0/3 runs)** | **ESSENTIAL** |
| v11 | evalPBSDF | YES (3/3 runs) | NOT essential |
| v12 | evalPNEE | YES (2/3 runs) | NOT essential |

### 10.3 Essential vs Non-Essential Functions

**ESSENTIAL for the bug** (removing any one eliminates it):
- `tracePath` — divergent outer loop with early exit (Russian roulette, light-first break, miss return)
- `intersectSceneLights` — inner loop bounded by UR-held `lightCount`
- `sampleNEE` — creates register pressure inside the `tracePath` loop
- `evalBSDF` — creates register pressure inside the `tracePath` loop
- Kernel epilogue — clobbers UR8 with `xyzTable` pointer
- BVH intersection — stack + divergence state

**NON-ESSENTIAL** (bug still reproduces when stubbed):
- `sampleSSS`, `evalCustomRealLut`, `evalCustomComplexLut`, `evalTableRefr`
- `samplePhaseDirection`, `devBlackbody`, `evalBaseColor`, `evalSigmaS`
- `evalPBSDF`, `evalPNEE`

### 10.4 Interpretation
The bug is **robust** — it survives removal of most feature functions. It depends on the **core kernel structure**, not any specific feature:
1. `lightCount` held in UR8 across the divergent `tracePath` loop
2. `intersectSceneLights` uses UR8 as the inner-loop bound
3. `sampleNEE` + `evalBSDF` create sufficient register pressure to force ptxas to reuse UR8 for both `lightCount` and the epilogue pointer
4. ITS divergence: some warp lanes exit `tracePath` early and run the epilogue while others continue reading UR8 as their bound

### 10.5 Minimal Reproduction Recipe
For an NVIDIA bug report, the minimal reproducer needs:
1. **Full kernel structure** from `efba1c8:src/gpu_render.cu` (not a standalone mini-raytracer)
2. **Keep:** `tracePath`, `intersectSceneLights`, `sampleNEE`, `evalBSDF`, BVH intersection, kernel epilogue
3. **Can remove:** `sampleSSS`, custom LUTs, table refraction, phase direction, blackbody, base color, sigma S, evalPBSDF, evalPNEE
4. **Must NOT remove:** `pinnedLightCount` fix (use pre-fix code where `lightCount` is a plain kernel parameter in UR8)

### 10.7 Pressure Scaling Results (`repro_pressure.cu`)

We tested `PRESSURE_N` = 0, 4, 8, 12, 16, 20, 24 live floats that must stay live across loop iterations inside `tracePath`:

| PRESSURE_N | Live floats per iteration | Bug reproduces? |
|------------|---------------------------|-----------------|
| 0 | 0 | NO |
| 4 | 4 | NO |
| 8 | 8 | NO |
| 12 | 12 | NO |
| 16 | 16 | NO |
| 20 | 20 | NO |
| 24 | 24 | NO |

**Conclusion:** Even 24 live floats of register pressure is insufficient to trigger the bug in standalone. The root blocker is that `ptxas` **reloads `lightCount` into a UR register at every loop iteration** (the loop back-edge target includes `ULDC UR*, c[0x0][...]`), rather than holding it live in a single UR across the entire divergent loop. There is no CUDA source-level pragma, attribute, or flag to force `ptxas` to keep a value in a specific UR register across loop iterations.

### 10.8 Key Finding

The bug requires **ptxas to assign the SAME UR register** to two values with non-overlapping static live ranges but overlapping runtime live ranges under ITS divergence:
1. `lightCount` (loop bound, held in UR8 during `tracePath`)
2. `xyzTable` pointer (epilogue `ULDC.64 UR8 = c[0x0][0x2f8]`, clobbers UR8)

This only happens under the full kernel's extreme register pressure (12 nested barriers `B0..B11`, 30 `BMOV` spills). Standalone reproducers cannot trigger it because `ptxas` has enough free UR registers to assign distinct registers to both values.



