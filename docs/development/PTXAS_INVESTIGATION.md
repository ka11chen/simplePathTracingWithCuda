# Investigation Log: `intersectSceneLights` Out-of-Bounds Read on H100 (`sm_90`)

Branch: `GPUbaseline`  
Target hardware / toolchain: NVIDIA H100 (`sm_90`), CUDA 12.6 (`nvcc` / `ptxas`)  
Related files: `docs/development/CUDA_RUNTIME_BUGS.md`, `repro_ptxas_ur_bug/` (`repro_h100_bsync_bug.cu`, `probe_registers.sh`, `probe_full.txt`, `efba1c8_sass.txt`)

This document records the investigation into the `Invalid __global__ read` at `d_lights + 0x64` (`lights[4].center.y`) on NVIDIA H100 (`sm_90`, CUDA `12.6.85`, driver `550.127.08`). What is directly observed is that SASS that appears statically valid under the `BSSY`/`BSYNC` model lets a 5-lane subset pass the outer `BSYNC B0` early on H100 and overwrite a warp-uniform register (`UR8`/`UR5`) live across the loop — **attribution between `sm_90` hardware/ITS and `ptxas` remains open** (no newer CUDA toolkit is currently available on the cluster). A **100% standalone single-file reproducer** (`repro_ptxas_ur_bug/repro_h100_bsync_bug.cu`) reproduces the native uninstrumented crash without `compute-sanitizer`.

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
| `ptxas -O1/-O2/-O3`-only optimization bug vs. `sm_90` hardware/ITS / `BSYNC` contract | **Observed at `-O0`/`-O1`/`-O3` across CUDA 12.2, 12.4, 12.6; attribution open** (§8.7) | Full line-by-line `-Xptxas -O0` SASS audit (both `clk_O0` and uninstrumented `O0`) verified `0` paths escaping `B0` without `BSYNC B0`, `0` `BREAK B0`/`BMOV B0`, and `CS2R` strictly at `04440` (immediately after `04430: BSYNC B0`). Dynamic `__activemask()` verified `0xffffffff` before and inside `BSSY B0` (`b0`) and **`0x00c18001`** (the 5 `EXIT` lanes only) right after `BSYNC B0` at **`-O0`, `-O1`, and `-O3`**, while `-DUSE_FIX=1` gives **`0xffffffff`**. Reproduces identically under CUDA `12.2.91`, `12.4.99`, and `12.6.85` on driver `550.127.08`. Attribution between `sm_90` hardware/ITS and `ptxas` remains open (no CUDA 12.8+ available on the cluster). |
| Epilogue `ULDC` after outer `BSYNC` executes early and overwrites the `lightCount` `UR` (`UR8`/`UR5`) while other lanes of the warp are still in the bounce loop | **Confirmed** (§8.2–§8.7) | **15/15 ASLR correlation** (`p < 0.00003`) + **exact 4-byte VMM bit-level proof** on unmodified `ptxO1` (`d_xyzTable = 0x700000000004` → PASS vs `0x700000000008` → FAIL with identical SASS) + **native uninstrumented crash** (`repro_h100_bsync_bug.cu`: `off=4` PASS vs `off=0x10000000` `cudaErrorIllegalAddress`) + dynamic `__activemask()` (`0x00c18001` right after `BSYNC B0`) + `clock64()` timeline. |
| Suspected convergence-barrier (`BSYNC`) issue on `sm_90` triggered by multiple `BREAK` arrivals inside `visibilityTest`'s nested TLAS `while`/`for` loop | **Observed (attribution unknown)** (§8.4–§8.7) | Reproduces on a **single 32-thread warp (`dim3(8,4,1)`)**, **360 SASS insns**, **`B0..B4` (5 barriers)**, **`0` `BMOV`**, **`0` `CALL`**, **1 `BREAK` (`00ec0: @P2 BREAK B3`)**, natively without `compute-sanitizer`, and across CUDA `12.2.91`, `12.4.99`, and `12.6.85`. Changing **only 1 data bit** in `kOccMask` (`no_iter2`/`no_iter3`/`no_iter6`, **zero SASS change**) or replacing `return false;` with 1-level `occluded = true; break;` + `if (occluded) break;` (`-DUSE_FIX=1`) eliminates the fault and restores `__activemask() == 0xffffffff` at `BSYNC B0`. |
| Keeping `lightCount` out of a uniform register (`670461a` `pinnedLightCount`) fixes the OOB read, **but carries workaround risk** if other `UR`s become live across `tracePath` | **Verified safe in `670461a` today; fragility remains** (§6, §7, §8.7) | Step 20 live-`UR` SASS audit of `670461a` confirmed the **only** `UR` live across `tracePath` is `UR6` (constant-bank descriptor `c[0x0][0x208]`), which is **not** overwritten in the epilogue; 4-pattern VMM determinism test produced bit-identical RGB `.txt` outputs across `small_pos`, `large_pos`, `small_neg`, and `large_neg` (`sha256 = ae3f1cc8...`, with expected FP64 `atomicAdd` order ULP variance in `.xyz`). However, `pinnedLightCount` protects only `lightCount`; avoiding multi-level `return` out of nested BVH `while`/`for` loops (`USE_FIX=1`) fixes the `BSYNC` escape itself. |

---

## 5. Standalone Reproducer (`repro_ptxas_ur_bug/repro_h100_bsync_bug.cu`)

Early bottom-up attempts (`repro.cu` v1–v5) passed because they lacked the true 3-group warp divergence pattern and exact bounce-2 occlusion mask. Switching to **top-down delta debugging** (Steps 10–14) shrank the failing kernel from `10,640` → `3,344` → `880` → **`360` SASS instructions**, yielding a **100% self-contained single-file reproducer** (`repro_ptxas_ur_bug/repro_h100_bsync_bug.cu`, zero external includes, **1 warp = 32 threads total**):

```bash
# 1. Native uninstrumented crash (no compute-sanitizer!)
nvcc -O3 -arch=sm_90 -std=c++17 repro_ptxas_ur_bug/repro_h100_bsync_bug.cu -o repro -lcuda
./repro 4             # PASS  (epilogue overwrites UR8 with lo32=4)
./repro 0x10000000    # CRASH (CUDA error: an illegal memory access was encountered)

# 2. compute-sanitizer deterministic OOB read at lights[4]
compute-sanitizer --tool memcheck ./repro 256   # FAIL (Invalid __global__ read of size 4 bytes)

# 3. 1-level break fix (all 32 lanes converge at outer BSYNC)
nvcc -O3 -DUSE_FIX=1 -arch=sm_90 -std=c++17 repro_ptxas_ur_bug/repro_h100_bsync_bug.cu -o repro_fix -lcuda
./repro_fix 0x10000000                          # PASS
compute-sanitizer --tool memcheck ./repro_fix 256  # PASS (0 errors)

# 4. Direct clock64() convergence proof (even at -Xptxas -O0!)
nvcc -O3 -Xptxas -O0 -DPRINT_CLOCKS=1 -arch=sm_90 -std=c++17 repro_ptxas_ur_bug/repro_h100_bsync_bug.cu -o repro_clk_O0 -lcuda
./repro_clk_O0 4      # Shows EXIT lanes escaping BSYNC B0 at cycle 85,934 before b3 at 87,646!
```

*`cuda-gdb` note (CUDA 12.6 + Slurm)*: `set cuda memcheck on` was removed in CUDA 12.6, and the compute nodes disallow `ptrace` for non-root users (`ptrace: Operation not permitted`), so live diagnosis was performed via CUDA VMM address placement (`cuMemAddressReserve`), SASS verification, and native `clock64()` per-lane cycle logging.

---

## 6. Conclusion & Caveats

- **Observed Behavior (Suspected Convergence-Barrier Issue on `sm_90`, Attribution Unknown)**:
  - On NVIDIA H100 (`sm_90`, driver `550.127.08`), across **all three `sm_90`-capable CUDA toolkits available on the cluster (`12.2.91`, `12.4.99`, and `12.6.85`)** and across **`-Xptxas -O0`, `-O1`, and `-O3`**, SASS that passes exhaustive static `BSSY`/`BSYNC`/`BREAK` checks lets a 5-lane subset of early-exiting threads pass the outer `BSYNC B0` early (`__activemask() == 0x00c18001` right after `BSYNC B0`, after entering `BSSY B0` with `__activemask() == 0xffffffff` for all 32 lanes) and execute the epilogue `ULDC` instructions — overwriting the warp-uniform register (`UR8`/`UR5`) caching `scene.lightCount = 4` while 27 lanes of the same warp are still inside the loop.
  - The cleanest, uninstrumented evidence is the **exact 4-byte VMM flip** (`d_xyzTable = ...0004` PASS vs `...0008` FAIL with identical SASS) and the **native uninstrumented crash** of standalone 1-warp `repro_ptxas_ur_bug/repro_h100_bsync_bug.cu` (`off=4` PASS vs `off=0x10000000` `cudaErrorIllegalAddress`).
  - **Tested environment & limitation**: Tested with CUDA `12.2.91`, `12.4.99`, and `12.6.85` `ptxas` on H100 80GB HBM3 with driver `550.127.08` (no newer CUDA toolkit or driver is available on the cluster; `cuda/11.6` predates `sm_90`). Whether the root cause lies in `sm_90` hardware/ITS convergence tracking or an undocumented `ptxas`/`BSSY`/`BSYNC` codegen rule cannot be definitively separated from outside NVIDIA; `__syncwarp() → NOP` only confirms `ptxas` trusts `BSYNC` to have converged the warp.
- **Workaround Assessment & Recommended Mitigations**:
  1. **Assessment of `670461a` (`pinnedLightCount`)**: Step 20's live-`UR` audit of `670461a` confirmed that `UR6` (`c[0x0][0x208]`) is the **only** `UR` live across `tracePath` and is never overwritten in the epilogue, and the 4-pattern VMM determinism test produced bit-identical RGB `.txt` images across all 4 low-32-bit address patterns (`sha256 = ae3f1cc8...`; `.xyz` differs by FP64 `atomicAdd` scheduling non-associativity). Still, `pinnedLightCount` only protects `lightCount` — future compiler/code changes could hoist another variable into a `UR` across `tracePath`.
  2. **Fix the trigger itself**: Replace multi-level early `return` out of nested BVH `while`/`for` loops with 1-level `occluded = true; break;` + `if (occluded) break;` (`tlas_1level` / `USE_FIX=1`), which reconverges the inner `for` loop before breaking the outer `while` barrier and restores `__activemask() == 0xffffffff` for all 32 lanes at `BSYNC B0`.
  3. **NVIDIA bug report package**: Report as a **suspected convergence-barrier (`BSYNC`) issue on `sm_90`**; attach `repro_ptxas_ur_bug/repro_h100_bsync_bug.cu`, the audited SASS (`m0_ptxO1` and `-O0`), the VMM pass/fail table, the dynamic `__activemask()` output, and the native crash command (`./repro 4` vs `./repro 0x10000000`).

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

## 8. Deep Root-Cause Isolation Campaign (Steps 1–20, 2026-12-01 – 2026-12-03)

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
- **Step 8 (`step8_out.txt`) & Step 9 (`step9_out.txt`) — `tlas_1level` PASSES (`0 errors`)**:
  - The full barrier diff between `vis_nolights_sass.txt` (FAIL, 265 barrier/EXIT ops) and `tlas_1level_sass.txt` (PASS, 262 ops) is **100% confined to 5 lines inside `visibilityTest` (`11580..132e0`)**: `vis_nolights` breaks directly out of the inner `for` loop (`BREAK B5; BREAK B3; BRA BSYNC_B4`), whereas `tlas_1level` reconverges `BSYNC B5` first and then executes a single `BREAK B4`.

### 8.5 Steps 10–14: Top-Down Delta Debugging (`10,640` → `360` insns, Standalone Reproducer!) (`step10_out.txt` – `step14_out.txt`)
Switching to top-down delta debugging from `vis_nolights` (`6,208` insns, `0` `BMOV`) eliminated virtually the entire path tracer step by step while preserving 100% deterministic reproduction:
- **Step 10 (`step10_out.txt`)**: Stubbing `collideLightFirst` (`d1`), removing `sampleSSS` (`d2`), stubbing `evalLightIntensity`/`evalBSDF`/`evalPBSDF` in `sampleNEE` (`d3`), removing Russian Roulette (`d4`), stubbing `devBlackbody` (`d6`), and combining all four (`d5_all_stripped`: **`3,344` insns, `0` `BMOV`, `0` `CALL`**) — **all 6 still FAILED** on the exact same 10 threads!
- **Step 11 (`step11_out.txt`)**: Built on `d5_all_stripped`:
  - `s11_single_warp` (**only 1 single 32-thread warp** executes `tracePath`) → **FAIL**.
  - `s11_maxd4` (**only 4 bounces**, `i < 4`) → **FAIL**.
  - `s11_uncond_push` / `s11_uncond_blas_push` (removing `else if (sp + 2 <= 32)` barrier on internal-node push, ruling out `B5` barrier reuse across `if/else`) → **FAIL**.
  - `s11_strip_combo` (single warp + 4 bounces + linear `intersectSceneObjects`) → **FAIL** (`3,112` insns).
- **Step 12 (`step12_out.txt`)**: Replaced **both** `intersectSceneObjects` and `sampleBSDF` with bit-exact bounce `0..3` lookup tables (`s12_tables.cuh`) for block `(43,97,5)` warp `z=1`:
  - **`s12_no_obj_no_bsdf` (`880` insns, `0` `BMOV`, `0` `CALL`, `B0..B9`)** → **FAIL** (both `--use_fast_math` and plain `-O3`!).
  - **`s12_ret_to_break`** (`return 0.0` → `break`) → **FAIL**.
  - **`s12_no_delta_lanes` → PASS** and **`s12_no_early_exits` → PASS** (both with epilogue still overwriting `lightCount` `UR`!): proved **all 3 lane groups** in the warp are simultaneously required on bounce 2 (5 `EXIT` lanes parked at `BSYNC B0`, 17 `DELTA` lanes parked at `BSYNC B1`, and 10 `NEE` lanes inside `visibilityTest`).
- **Step 13 (`step13_out.txt`)**:
  - `s13_no_blas_break` (`864` insns, only **2 `BREAK`s** in the entire kernel) and `s13_ptxO1` (`880` insns, **`B0..B7`**, only **1 TLAS `BREAK`**) both **FAILED**; `s13_no_tlas_ret`, `s13_tlas_1level`, `s13_ptxO0` all **PASSED**.
  - Caught a bug in our old local `trace_vis.cpp` occlusion mask; re-tracing against `s12_tables.cuh` yielded the true bounce-2 occlusion mask (`kOccMaskB2 = {0, 0, 0x400, 0x20088, 0x1000000, 0x2040000, 0x4000002, 0}`).
- **Step 14 (`step14_out.txt`) — First 100% Standalone Reproducer (`repro_v6.cu`, zero repo dependencies!)**:
  - Using the true `kOccMaskB2` and exact 9-node TLAS, **every unfixed mode (`m0_fm`, `m0_O3`, `m0_ptxO1`, `m1_delay_fm`, `m2_loop_fm`, `m3_bvh_fm`, `m3_bvh_O3`, `m3_bvh_ptxO1`) FAILED**, while `m3_bvh_ptxO0` and `m3_bvh_fix` (`USE_FIX=1`) **PASSED (`0 errors`)**.
  - **`m0_ptxO1`** reproduces the entire failure in **only 360 SASS instructions total**, **`B0..B4` (5 barriers)**, **`0` `BMOV`**, **`0` `CALL`**, **1 `BREAK` (`00ec0: @P2 BREAK B3`)**, and **1 warp (32 threads)**.

### 8.6 Steps 15–19: Direct `clock64()` Observation of Early `BSYNC B0` Release on `sm_90` (`step15_out.txt` – `step19_out.txt`)
- **Step 15 (`step15_out.txt`)**: Complete instruction-by-instruction audit of all 360 instructions of `m0_ptxO1` confirmed **zero static SASS defects**: all 32 lanes enter `00260: BSSY B0, 0x1080` in lockstep, zero `BREAK B0`/`BMOV` exist, all loop exits target `01070: BSYNC B0`, and `UR8` is written only at `002b0` (`lightCount = 4`) and `010e0` (`d_xyzTable`, strictly after `01070: BSYNC B0`). Even adding `__syncwarp();` right after `tracePath()` still failed because `ptxas` replaced `bar.warp.sync 0xffffffff` immediately after `BSYNC B0` with a **`NOP`** (`01090: NOP`).
- **Step 16 (`step16_out.txt`)**:
  - Confirmed **1-warp CTA (`dim3(8,4,1)` = 32 threads total in entire GPU grid)** still reproduces the bug (`m0_1warp` FAIL; `m0_xyz4` PASS vs `m0_xyz8` FAIL; `m0_fix` PASS; `m0_ptxO0` PASS). Even `__syncthreads()` (`BAR.SYNC.DEFER_BLOCKING 0x0`) did not stop it in a 1-warp CTA because CTA barriers count warps rather than individual lanes within a warp.
  - Direct **`clock64()`** logging (`m0_ts`, running natively at `off=4` on the exact same binary that OOB-faults at `off=256`) captured the escape directly: the **5 `EXIT` lanes crossed `BSYNC B0` at cycle `16,007`**, **1,154 cycles before** the remaining 27 lanes even entered bounce 3 (`cycle 17,161`), and then destroyed `B0` in the epilogue (`BSSY/BSYNC B0`), causing every later group to walk straight through `BSYNC B0` unconverged (`18,310`, `18,995`, `19,662`, `24,086`).
- **Step 17 (`step17_out.txt`) — Exact Iteration Ablation (Zero SASS Change)**:
  - Knocking out occlusion 1 bit at a time in `kOccMask` (identical compiled code):
    - `full` → **FAIL**, `no_iter8` → **FAIL** (iter 8 is not needed!)
    - `no_iter6`, `no_iter3`, `no_iter2` → all **PASS**!
  - All three of `iter 2` (`i=0, i=1` breaks), `iter 3` (`i=1` break), and `iter 6` (`i=0, i=1` breaks) — **5 distinct `BREAK B3` arrivals at `BSYNC B2`** — are simultaneously required. With `USE_FIX=1`, `BSSY/BSYNC B4` reconverges the `for` loop first, merging `i=0` and `i=1` breaks per iteration, and all 32 lanes converge together at `afterTP = 21,947`.
- **Step 18 (`step18_out.txt`) — Exact 74-Cycle Window & Native Uninstrumented Crash**:
  - **Native uninstrumented crash (NO `compute-sanitizer`)** confirmed on 1-warp `repro_h100_bsync_bug.cu`:
    - `nat_O1 off=4` → `OK`; `nat_O1 off=0x10000000` → **`CUDA error: an illegal memory access was encountered`**; `nat_O3 off=0x10000000` → **`CUDA error: an illegal memory access was encountered`**; `nat_fix off=0x10000000` → `OK`.
  - Exact native `clock64()` event ordering (`off=4`):
    ```text
    [full]     after_B2=15120 -> afterTP(EXIT0)=15194 (+74 cyc!) -> after_B1=16010 (+816 cyc) -> b3=16067
    [no_iter8] after_B2=15278 -> afterTP(EXIT0)=15352 (+74 cyc!) -> after_B1=16171 (+819 cyc) -> b3=16228
    [no_iter6] after_B2=15073 -> after_B1=15159 (+86 cyc)        -> b3=15216                  -> afterTP(ALL 32)=20249
    [no_iter3] after_B2=15337 -> after_B1=15423 (+86 cyc)        -> b3=15480                  -> afterTP(ALL 32)=20507
    [no_iter2] after_B2=15095 -> after_B1=15181 (+86 cyc)        -> b3=15238                  -> afterTP(ALL 32)=20212
    [fix]      after_B2=15641 -> after_B1=15760 (+119 cyc)       -> b3=15856                  -> afterTP(ALL 32)=21117
    ```
  - This pins the premature `BSYNC B0` release to the **exact 74-cycle window** where the 10 NEE lanes arrive at `00f90: BSYNC B1`: instead of resuming `B1` first, the 5 `EXIT` lanes waiting at `01070: BSYNC B0` are released early, run through the entire epilogue (`~816` cycles) to `EXIT`, and only then do the remaining 27 lanes complete `BSYNC B1` (whether triggered by an undocumented `ptxas` `BSSY`/`BREAK`/`BSYNC` lowering rule or `sm_90` hardware/ITS behavior remains open).
- **Step 19 (`step19_out.txt`) — Final Single-File Verification & `-Xptxas -O0` Proof**:
  - Single-file `repro_ptxas_ur_bug/repro_h100_bsync_bug.cu` passed all native & `compute-sanitizer` checks (`-O3`, `--use_fast_math`, `-Xptxas -O1` crash natively at `off=0x10000000` and fail memcheck at `off=256`; `-DUSE_FIX=1` and `-Xptxas -O0` pass memcheck).
  - **Decisive `-Xptxas -O0` `clock64()` result**:
    ```text
    [clk_O3]  b2=9585  after_B2=17990 after_B1=18237 b3=18303 afterTP(EXIT0=18063, NEE2=19553, DELTA4=27494)
    [clk_O1]  b2=8862  after_B2=16638 after_B1=16896 b3=16962 afterTP(EXIT0=16711, NEE2=18219, DELTA4=25561)
    [clk_O0]  b2=41022 after_B2=85648 after_B1=87222 b3=87646 afterTP(EXIT0=85934, NEE2=97264, DELTA4=146767)
    [clk_fix] b2=9667  after_B2=17718 after_B1=17843 b3=17932 afterTP(EXIT0=24209, NEE2=24209, DELTA4=24209)
    ```
    The instrumented `-Xptxas -O0` build also showed the 5 `EXIT` lanes logging their post-loop timestamp (`85,934`) before bounce 3 (`87,646`); Step 20 audited `-O0` SASS line by line and confirmed the same behavior dynamically via `__activemask()`.

### 8.7 Step 20: `-Xptxas -O0` SASS Audit, Dynamic `__activemask()`, Multi-CUDA Matrix, and `670461a` Determinism (`step20_out.txt`)
1. **Exhaustive `-Xptxas -O0` SASS audit** (`clk_O0` [1,824 insns] and uninstrumented `O0` [1,744 insns]):
   - `clk_O0`: outer `008b0: BSSY B0, 0x4440` → `04430: BSYNC B0`; **0** `BREAK B0`, **0** `BMOV B0`, **0** paths escaping `B0` without `BSYNC B0`, **0** nested same-barrier `BSSY Bk`; post-loop `CS2R R2, SR_CLOCKLO` sits at `04440` (immediately **after** `04430: BSYNC B0`). Uninstrumented `O0` (`00940..041a0`) has the exact same `0` escaping paths and `0` nested same-barrier `BSSY`.
2. **Dynamic `__activemask()` verification** (`.tmp_s20_activemask.cu`; SASS verified `VOTE.ANY` before `BSSY B0`, inside `b0` after `BSSY B0`, and right after `BSYNC B0`; `am_O1`/`am_O3` confirmed still failing memcheck at `off=256`):
   - **All 4 builds (`-O1`, `-O3`, `-O0`, `USE_FIX=1`)** recorded **`0xffffffff`** for all 32 lanes both before `BSSY B0` and at iteration `b0` inside `BSSY B0` — dynamically proving all 32 lanes entered `BSSY B0` in lockstep.
   - Immediately after `BSYNC B0`:
     - **`-O1`, `-O3`, AND `-O0`**: `EXIT` lanes `{0,15,16,22,23}` saw **`0x00c18001`** (only those 5 lanes!), followed by separate unconverged groups `0x02000004` (`{2,25}`), `0x0400000a` (`{1,3,26}`), `{7}`, and `0xf93e7f70` (21 remaining lanes).
     - **`-DUSE_FIX=1`**: **all 32 lanes saw `0xffffffff`**.
3. **Cluster CUDA toolkit matrix** (`module avail cuda`: `cuda/11.6`, `cuda/12.2`, `cuda/12.4`, `cuda/12.6` on H100 80GB HBM3, driver `550.127.08`; no CUDA 12.8+ installed):
   - `cuda/11.6` (`V11.6.55`): predates Hopper (`sm_90` unsupported).
   - `cuda/12.2` (`V12.2.91`): `O3 off=0x10000000` → **native `illegal memory access`**; `fix` → **PASS**; `clk` → `after_B2=17186, afterTP(EXIT0)=17260, after_B1=17434, b3=17500`.
   - `cuda/12.4` (`V12.4.99`): `O3 off=0x10000000` → **native `illegal memory access`**; `fix` → **PASS**; `clk` → `after_B2=17816, afterTP(EXIT0)=17889, after_B1=18063, b3=18129`.
   - `cuda/12.6` (`V12.6.85`): `O3 off=0x10000000` → **native `illegal memory access`**; `fix` → **PASS**; `clk` → `after_B2=17788, afterTP(EXIT0)=17861, after_B1=18035, b3=18101`.
4. **Real-renderer (`670461a`) live-`UR` audit & VMM determinism check** (`--bench --spp 64 --seed 42`):
   - SASS audit of `670461a`'s `renderSamplesKernel` (`10,656` insns, outer `B9` at `00e40..27df0`): the **only** `UR` written before `tracePath`, not rewritten in `tracePath`, and read inside `tracePath` is **`UR6`** (`00120: ULDC.64 UR6, c[0x0][0x208]`), which is **not** overwritten in the epilogue.
   - Across all 4 VMM address patterns (`small_pos = 0x700000000008`, `large_pos = 0x700070000100`, `small_neg = 0x700080000008`, `large_neg = 0x7000f0000100` for `d_xyzTable`, `d_accumX/Y/Z`, and `d_counts`):
     - All 4 RGB `.txt` outputs were **100% byte-for-byte identical** (`sha256 = ae3f1cc86770d493fc0f0b6a70b0a2e805019dc72d09ed28a92b5f56b570a3f1`).
     - Raw FP64 `.xyz` outputs had distinct hashes due to normal non-associativity of concurrent FP64 `atomicAdd` across warps; `compute-sanitizer --tool memcheck` at `large_pos` reported `0 errors`.
