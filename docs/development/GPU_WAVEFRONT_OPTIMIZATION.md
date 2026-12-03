# GPU Path Tracer Optimization: Wavefront Pipeline, Single-Level BVH & Baked Spectral LUTs

Branch: `GPUbaseline`  
Date: 2026-12-02  
Target hardware / toolchain: NVIDIA H100 (`sm_90`), CUDA 12.6 (`nvcc` / `ptxas`)  
Modified files: `src/gpu_scene.cuh`, `src/gpu_scene.cu`, `src/gpu_render.cu`  
Unchanged: `example.c`, `include/pathTracing.h`, `src/*.c`, `src/gpu_render.h`, `src/gpu_common.cuh`

This document records the profiling diagnosis from `report.ncu-rep`, the optimizations applied to resolve register pressure, I-cache thrashing, warp divergence, and BVH memory overhead, the local verification results on macOS (without `nvcc`), and the validation commands to run on the remote H100 node.

---

## 1. Baseline Profiling Analysis (`report.ncu-rep`)

Baseline kernel: monolithic `renderSamplesKernel` on `scenes/mac_desktop.txt` (`960 × 600`, `64 spp`, `36,864,000` threads, `block=(8,4,4)`, `grid=(120,150,16)`, duration **561.0 ms** on H100).

| Metric | Baseline Value | Impact / Root Cause |
|---|---|---|
| `launch__registers_per_thread` | **106** (14,336 regs/block) | Limits theoretical occupancy to **25.0%** (4 warps/scheduler = 16 warps/SM; achieved **20.1%** = 12.86 warps/SM). |
| `sm__throughput` / `gpu__compute_memory_throughput` | **26.3%** / **17.2%** | Severe latency stalls due to low occupancy and I-cache misses. |
| `.text` size of `renderSamplesKernel` | **170,496 B** (`10,656` SASS instrs) | `__forceinline__` on every helper duplicated `intersectPrim` (3×), `evalRefractiveIndex` (2×), `evalPBSDF` (2×), and FP64 `devBlackbody` (2×). |
| `smsp__pcsamp_warps_issue_stalled_no_instructions` | **1,742,311 / 3,261,880 (53.4%)** | **#1 stall reason**: 170 KB megakernel constantly thrashes H100 L0/L1 I-caches across 7,132 distinct PCs. |
| Active threads / warp (`thread_inst_executed_true / inst_executed`) | **5.45 / 32 (17.0% SIMD efficiency)** | **83% of SIMD lanes idle** on average: terminated paths, deep specular/gem bounces, and multi-step SSS walks stall all other lanes in the warp. |
| Local memory instructions (`LDL` / `STL`) | **839.5M** ld / **1,253.7M** st (**5.23B** L2 sectors) | Four nested `int stack[32]` arrays (TLAS + BLAS in both `intersectSceneObjects` and `visibilityTest`) plus register spills. |
| Global memory loads & uncoalescing | **16.19B** loads; **11.10B** excessive L2 sectors (**37%**) | 40-byte unaligned `GpuBvhNode` straddling 32B sectors, redundant child AABB re-tests on pop, TLAS→BLAS indirection for 1,331 single-quad objects, and indirect `polyVerts3D` loops. |
| Hotspot PC ranges (`long_scoreboard` / `wait` stalls) | **97.6%** of `long_scoreboard`, **84.4%** of `wait` | Concentrated in the two inlined BVH traversal loops (`intersectSceneObjects` and `visibilityTest`). |

---

## 2. Design Restrictions

Per `optimization.md`:
- Pure CUDA software BVH & intersection (no hardware RT cores / OptiX).
- No third-party ray tracing libraries.
- Preserve existing program structure and C API (`example.c`, `src/pathTracing.c`, `src/multithreads.c`, `src/gpu_render.h` untouched).
- Preserve rendering output (numerical parity with CPU baseline 2.0 references in `references/*.xyz`, including FP32 default and `-DGPU_DOUBLE` support). Those references predate the NEE energy fixes and have since been replaced; see [NEE_ENERGY_BUGS.md](NEE_ENERGY_BUGS.md).
- Preserve the per-lane volatile `lightCountPtr` workaround against the CUDA 12.6 `ptxas` `sm_90` uniform-register (`UR`) bug (see [PTXAS_INVESTIGATION.md](PTXAS_INVESTIGATION.md)).

---

## 3. Optimizations Implemented

### 3.1 Wavefront Path Tracing with Continuous Regeneration (`src/gpu_render.cu`)

Replaced the monolithic `renderSamplesKernel` with a 5-kernel SoA wavefront pipeline operating on a persistent pool of `WAVE_POOL_SIZE = 524,288` paths (keeping the per-kernel active working set at ~26–44 MB so it stays resident inside H100's 50 MB L2 cache while saturating all 132 SMs at ~2× full occupancy):

| Kernel | Responsibility | `__launch_bounds__` (FP32) | Target Regs / Theo. Occupancy (`sm_90`) |
|---|---|---|---|
| `generateRaysKernel` | Seed `Pcg32` (`8×4` tiled spatial order), generate primary rays into empty pool slots | `(128, 16)` | ≤ 32 regs / **100%** |
| `intersectClosestKernel<HasPolygons>` | Single-level BVH closest-hit + light sphere intersection | `(128, 12)` | ≤ 40 regs / **75%** |
| `shadeKernel` | Light-hit MIS, BSDF sampling (zero-branch LUTs), NEE setup, RR, SSS queueing | `(128, 10)` | ≤ 48 regs / **62.5%** |
| `sampleSssKernel<HasPolygons>` | Chunked (32 steps/wave) compacted SSS random walk against per-object SSS BLAS | `(128, 10)` | ≤ 48 regs / **62.5%** |
| `intersectShadowKernel<HasPolygons>` | Early-exit any-hit BVH + light occlusion; adds NEE to surviving paths or flushes dying paths | `(128, 16)` | ≤ 32 regs / **100%** |
| `resolvePixelsKernel` | Mean XYZ and sRGB tone-mapping (unchanged) | 256 threads | ~32 regs / **100%** |

*For `-DGPU_DOUBLE`, `__launch_bounds__` automatically relaxes (`8 / 6 / 8 / 4 / 4` blocks/SM) to avoid FP64 register spilling.*

Key wavefront mechanics:
- **Continuous path regeneration**: At the start of each bounce iteration, terminated slots in the active ping-pong pool are refilled with new primary rays (`exactTiles` fast path skips device-to-host counter readbacks whenever `width % 8 == 0 && height % 4 == 0`). This eliminates tail underutilization across late bounces and removes the old `MAX_BATCH = 128` batch split.
- **Warp-aggregated stream compaction (`warpAppend`)**: Uses `__activemask()`, `__ffs()`, `__popc()`, and `__shfl_sync()` (safe under Volta/Hopper independent thread scheduling) to perform one `atomicAdd` per warp and preserve spatial coherence among surviving rays.
- **Ultra-compact 68-byte SoA path state**:
  - Precomputed scalar `prevBsdfPdf` (4 B) at the end of each non-specular bounce instead of carrying `preN1, preN2, preObjIdx, preL, preV, preN` (60 B) across bounces.
  - Vectorized 128-bit loads/stores (`GpuReal4` for `origWvl` and `dirThru`, `ulonglong2` for `Pcg32`), separate `intensity` (4 B) updated directly by `intersectShadowKernel`, `extPdf` (`GpuReal2`, 8 B), and `meta` (`uint2`, 8 B).
  - `intersectClosestKernel` reads only `32 B/ray` (`origWvl`, `dirThru`) and writes `20 B/ray` (`normDist`, `hitId`), dropping unused `lightHit.normal` computation.
- **Exact parity with `src/render.c` on misses and clamping**:
  - Surviving paths accumulate NEE into their path-local `intensity` buffer rather than directly into global `accumX/Y/Z`. If a later bounce misses everything (`hitId == -1`), `shadeKernel` discards prior `intensity` and only increments `counts[pixelIdx]`, matching `render.c:920` (`return 0.0`) and preserving the per-sample `min(intensity, 1e7)` clamp on termination.
  - Dying paths that spawned a shadow ray defer pixel flush to `intersectShadowKernel` (encoded via `dstOrNegPixel = ~pixelIdx`).
- **Isolated, chunked SSS queue**: Rays entering half-transparent media are offloaded into `sssQueue` and stepped in chunks of `SSS_STEPS_PER_WAVE = 32` with ping-pong index compaction (`activeIdxA`/`activeIdxB`), so non-SSS rays never stall for SSS and exited SSS rays never stall for long-tail random walks.
- **Fused `evalBSDFAndPDF`**: Computes half-vector `m`, Fresnel `F`, GGX `D`, and geometry term `G` once per NEE sample instead of calling `evalBSDF` and `evalPBSDF` separately.
- **Reduced device stack limit**: Lowered `cudaLimitStackSize` from `8192` to `2048` bytes (all kernels are non-recursive), saving ~1.6 GB of device stack memory at full H100 occupancy.

### 3.2 Single-Level 64-Byte Child-in-Parent BVH & Geometry Precomputation (`src/gpu_scene.cuh`, `src/gpu_scene.cu`)

- **Single-level scene BVH**: Replaced the two-level TLAS + BLAS traversal (which forced two nested `int stack[32]` arrays and redundant root AABB tests on 1,400+ single-primitive objects in `mac_desktop.txt`) with a single-level BVH over all primitives. Compact per-object BLASes (`sssBvhNodes`, `sssPrims`) are built **only** for objects whose interface references a half-transparent texture.
- **64-byte aligned child-bounds-in-parent `GpuBvhNode`**: Stores both left and right child AABBs plus child/leaf indices and counts in a single `alignas(64)` 64-byte struct (in FP32 mode = 1 cache line, `4 × LDG.E.128`), halving node count (no separate leaf nodes) and eliminating redundant AABB loads/re-tests on pop.
- **3-axis binned SAH (`12` bins, max depth `24`)**: Evaluates splits across all 3 axes instead of only the longest centroid axis, tightening bounds on thin architectural quads/slats while bounding stack depth strictly `< 24` (`int stack[28]` with push-far-only direct descent).
- **Host convex-polygon triangulation & precomputed primitive data**:
  - Fan-triangulates `PT_SHAPE_CONVEX_POLYGON` on the host into `GPU_PRIM_TRIANGLE` with the exact polygon normal, eliminating `polyVerts3D`, indirect vertex loops, and the 4-way primitive branch.
  - Precomputes triangle edges `e1 = v1 - v0`, `e2 = v2 - v0`, and sphere `r^2` and `1/r` (eliminating `sqrt`/division for sphere normals) inside a 64-byte `alignas(16)` `GpuPrim`.
  - Specializes intersection kernels on `template <bool HasPolygons>` (`scene.hasPolygons`), completely compiling out the general 2D polygon path (`GPU_PRIM_POLYGON`) when unused while preserving full support for testcases that use `newPolygon`.

### 3.3 Unified Pre-Baked Spectral LUTs (`src/gpu_scene.cu`, `src/gpu_render.cu`)

- Pre-baked all non-constant texture refractive indices (`complexLuts`), base colors, `sigmaS`, and **all** light source spectra (`realLuts`, including built-in blackbody tungsten/sunlight/white and scene blackbody lights) on `[390, 790]` nm (`801` samples, `0.5` nm step) during `gpuUploadScene`.
- Stored constant materials (`Air`, `Plastic`, `Aerogel`, `White`, `Black`, `Marble`) inline in `GpuTexture` (`lutOffset < 0`), skipping global LUT reads for the most frequent bounces.
- Eliminated the 12-way material `switch`, Sellmeier equations, 6 CSV table pointers/counts from `GpuSceneView`, and all FP64 `devBlackbody` / `exp(double)` calls from path-tracing kernels.

---

## 4. Bugs & Portability Issues Caught During Local Audit

1. **Single-leaf BVH empty right child hit by negative `invDir`** *(caught by ASan on `scenes/scattering.txt`)*:
   - `buildBvhRoot` wraps a 1-leaf BVH (e.g., a single `pinkMarble` sphere SSS BLAS) with an empty right child (`right = -1`, `rMin = +GPU_INF`, `rMax = -GPU_INF`).
   - When `invDir` has negative components, `(bmin - orig) * invDir` becomes negative and `(bmax - orig) * invDir` becomes positive, making `intersectAABB6` return `true` and dereference `nodes[-1]`.
   - **Fix**: Guard both child AABB tests with `(node.left >= 0)` and `(node.right >= 0)` in `traverseBvhClosest` and `traverseBvhAnyHit`.
2. **`__restrict__` on struct members**: Removed `__restrict__` from pointer fields inside `GpuSceneView` (kept on device/kernel function parameters) to avoid potential `nvcc`/EDG frontend diagnostics when passing `GpuSceneView` by value.
3. **Linux x86_64 `uint64_t` vs `unsigned long long`**: Added explicit `(uint64_t)` and `(unsigned long long)` casts when packing/unpacking `Pcg32` (`uint64_t`) into `ulonglong2` (`unsigned long long`) for warning-free compilation on Linux x86_64 `nvcc`.

---

## 5. Local Verification Results (macOS CPU Mock Harness + ASan/UBSan)

Since `nvcc` is not installed locally on macOS, `src/gpu_scene.cu` and `src/gpu_render.cu` were compiled against a mock `cuda_runtime.h` harness using `clang++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined` alongside all unmodified `src/*.c` and `example.c`:

- **Compilation**: 0 errors, 0 warnings in both FP32 (`GPU_DOUBLE=0`) and FP64 (`GPU_DOUBLE=1`) builds.
- **Memory & UB safety**: **0 ASan errors, 0 UBSan errors, 0 NaNs** across all 6 scenes (`diffuse`, `geometry`, `scattering`, `01`, built-in `example`, and `mac_desktop` at both aligned `160×100` and odd non-multiple-of-8 `163×101` resolutions), plus FP64 smoke runs on `mac_desktop` and `scattering`.
- **Numerical parity (`--seed 42`) vs. pre-optimization `HEAD` GPU backend and `references/*.xyz`**:

| Scene | Config | vs. CPU 8192-spp Ref (`relMAE_Y` / XYZ bias) | Direct Pixel Parity vs. `HEAD` GPU (same seed 42) |
|---|---|---|---|
| `diffuse` | 720×480, 16 spp | `relMAE_Y = 0.399`, bias `(+0.09%, +0.08%, -0.30%)` | — |
| `geometry` | 720×480, 8 spp | `relMAE_Y = 0.967`, bias `(+0.92%, +0.86%, -0.05%)` | — |
| `scattering` | 720×480, 8 spp | `relMAE_Y = 1.215`, bias `(+0.03%, +0.07%, -1.26%)` | Mean `Y` diff `+0.003%`; **98.7%** within `< 1e-4` |
| `01` | 600×400, 32 spp | `relMAE_Y = 0.7837` (`HEAD`: `0.7833`) | **94.4%** within `< 1e-4` |
| `example` | 720×480, 32 spp | `relMAE_Y = 0.761`, bias `(-0.10%, -0.25%, -1.13%)` | — |
| `mac_desktop` | 160×100, 4 spp | 0 NaNs; matches `163×101` (`mean_Y` `1.793` vs `1.807`) | **99.1%** within `< 1e-4` |

---

## 6. Remote H100 Validation & Profiling Plan

Run on the H100 node after uploading:

```bash
ml cuda/12.6
CC=gcc ./makeMakefile.sh example.c > Makefile
make clean && make all

# 1. Inspect register counts, constant/shared usage, and any local spill bytes per kernel
nvcc -O3 -std=c++17 -arch=sm_90 -DDOUBLE_AS_REAL -Xptxas -v -c src/gpu_render.cu -o build/gpu_render.o

# 2. Memory safety check (confirm no ptxas UR bug or out-of-bounds access)
compute-sanitizer --tool memcheck ./bin/pathTracing --scene scenes/mac_desktop.txt --bench --spp 16 --seed 42
compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64 --seed 42

# 3. Benchmark & accuracy validation (256 spp standard + mac_desktop 64 spp)
./bin/pathTracing --scene scenes/mac_desktop.txt --bench --spp 64 --seed 42 --out out.txt --out-xyz out.xyz
./bin/pathTracing --bench --spp 256 --seed 42 --out-xyz example_256.xyz

# 4. Nsight Compute profile
ncu --set full -o report_wavefront ./bin/pathTracing --scene scenes/mac_desktop.txt --bench --spp 64 --seed 42
```

### Follow-Up Tuning Knobs (After Observing H100 `ptxas -v` / `ncu` Numbers)
- If `ptxas -v` reports noticeable spill bytes (`lmem` / `spill stores`) in `intersectClosestKernel` or `shadeKernel`, relax `LB_ISCT` from `(128, 12)` → `(128, 10)` (48 regs, 62.5% occupancy) or `LB_SHADE` from `(128, 10)` → `(128, 8)` (64 regs, 50% occupancy).
- If `intersectClosestKernel` naturally fits ≤ 32 regs without spills, tighten `LB_ISCT` to `(128, 16)` (100% occupancy).
- Sweep `WAVE_POOL_SIZE` (`262144`, `524288`, `1048576`) to balance H100 50 MB L2 cache residency vs. host sync frequency.
