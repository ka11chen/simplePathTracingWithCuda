# Why it reproduces in SASS/`ptxas` but not at runtime — and is pressure recreated?

Honest breakdown of `isolated_repro.cu`. Verified on **nano5 H100 (sm_90) /
CUDA 12.6.85**, `nvcc -O3 -std=c++17 -arch=sm_90`, full project `efba1c8`
`renderSamplesKernel` vs standalone `reproKernel`.

## Two different things are meant by "reproduce"

**The ptxas bug is bad codegen.** `ptxas -O2/-O3` on `sm_90`, under register
pressure, rewrites a scalar into a **warp-uniform register** `URx`, holds it
across a divergent loop, uses it as the inner-loop bound (`ISETP ... URx`), and
then reuses the same `URx` for a later 64-bit `ULDC.64 URx, c[0x0][...]`
(pointer load) **without reconverging the warp and without proving no
intervening write**. This rewrite is decided **at compile time**, so you can
reproduce the bug purely in SASS. **No GPU is even needed** (`nvcc` +
`cuobjdump`):

```
ULDC     UR8, c[0x0][0x280]      ; scene.itemCount -> UR8
ISETP.GE.AND P1, PT, R6, UR8, PT ; inner-loop bound  i < itemCount
ULDC.64  UR8, c[0x0][0x2e8]      ; ...reuses UR8, no reconvergence
```

(unmodified `efba1c8`: `ULDC UR8, c[0x0][0x288]` + `ULDC.64 UR8, c[0x0][0x2f8]`.)

**The runtime OOB is a *consequence* needing extra, scheduling-dependent
conditions.** `URx` is **warp-uniform** (one value per warp, shared by all 32
lanes). Corruption becomes an observable out-of-bounds read only if, **at
runtime**, under **Independent Thread Scheduling**, **some lanes have already
exited the divergent `tracePath` and are executing the kernel epilogue**
(`ULDC.64 URx`, clobbering `URx` with `xyzTable`) **while other lanes are still
inside the inner light loop** reading `URx` as `i < itemCount`. Then `i <
(garbage)` runs past `itemCount`, and `lights[itemCount]` is read:
`d_lights + 0x64`, 4 bytes past the `4 × sizeof(GpuLightSource=24) = 96`-byte
array. Whether lanes actually overlap in that window depends on:

* warp **divergence** in `tracePath` (early `return`, light-first `break`,
  Russian-roulette `break`, miss `return 0`) — i.e. **real scene data**, not
  just SASS shape;
* warp **scheduling** (ITS), timing-dependent → fault is **intermittent**;
* a `URx` clobber value large enough to matter (here a 64-bit pointer in `UR8`
  + adjacent slot);
* enough grid/warp occupancy + spp to hit a vulnerable warp
  (full project: block `(43,97,5)`, `renderSamplesKernel+0x4660`).

**ptxas reproducibility (SASS) != runtime reproducibility.** `ptxas` can emit
the unsafe `UR` reuse in a tiny file; the observable OOB still needs full
divergent execution + timing + a real scene. That's why `repro.cu` and
`isolated_repro.cu` both emit buggy SASS yet report `ERROR SUMMARY: 0 errors`,
while full-project `efba1c8` produces `Invalid __global__ read ... d_lights
+0x64` intermittently.

## Is register pressure recreated in our reproduction? — measured: YES

`ptxas` output, `nvcc -O3 -arch=sm_90`, `cuobjdump -res-usage` + `-sass`:

| Metric | full project `efba1c8` `renderSamplesKernel` | `isolated_repro.cu` `reproKernel` |
|---|---|---|
| `REG` | 100 | 100 |
| `STACK` | 256 | 256 |
| `LOCAL` | 0 | 0 |
| `CONSTANT[0]` | 832 | 816 |
| kernel instructions (SASS) | **10640** | **10640** |
| `BMOV` (spills) | **30** | **30** |
| `BSSY` / `BSYNC` | 423 / 423 | 423 / 423 |
| nested barriers | **B0..B11 (12)** | **B0..B11 (12)** |
| `ULDC.64` / `ULDC` | 37 / 32 | 37 / 32 |
| buggy UR chain | `ULDC UR8,c[0x0][0x288] -> ISETP -> ULDC.64 UR8,c[0x0][0x2f8]` | `ULDC UR8,c[0x0][0x280] -> ISETP -> ULDC.64 UR8,c[0x0][0x2e8]` |

Instruction stream is structurally identical; a normalized diff differs only
in (a) constant-bank **offset** (scene layout: full `GpuSceneView`=832 vs
standalone=816; `xyzTable` `0x2f8`->`0x2e8`; `itemCount` `0x288`->`0x280`),
(b) mangled name (`renderSamplesKernel`->`reproKernel`, `GpuSceneView`->
`Scene`, `GpuLightSource`->`Light`...), (c) `Fatbin` header noise. This matches
the original isolated README's "extreme register pressure: 12 nested barriers
(B0..B11), 30 BMOV spills" — **now in a truly-isolated renamed standalone
file.**

## Does recreating pressure trigger runtime? — tested: NO

nano5 H100 / CUDA 12.6, `compute-sanitizer --tool memcheck`, 4 runs, standalone
binary (same SASS): **0 errors** every run. Clean synthetic scene -> no warp
reliably lands in the epilogue-clobber window while another lane is in the
light loop on a vulnerable warp.

**Still missing for standalone runtime (honest):**
* **divergent scene**: real data making some lanes hit `return 0`/light-`break`/
  roulette-`break` at different times (full project uses a rich scene;
  standalone uses one uniform sphere);
* **real warp timing**: cannot force ITS scheduling from CUDA source (same
  "no pragma to pin a UR" limitation noted in the original README);
* enough occupancy + spp + grid (full project needs block `(43,97,5)`, spp=64).

## Practical separation

* **Compiler bug, no GPU:** `nvcc -O3 -arch=sm_90 isolated_repro.cu -o r &&
  cuobjdump -sass r > r.sass && python3 sass_check.py r.sass reproKernel`.
  `sass_check.py` requires `ULDC URx,c[0x0] -> ISETP ... URx -> ULDC.64 URx`
  same `x`, **no intervening redefinition**. (`./reproduce.sh`.)
* **Runtime OOB:** full project, pre-fix `efba1c8`, real scene,
  `compute-sanitizer --tool memcheck ./bin/pathTracing --bench --spp 64
  --seed 42`, **repeat in one srun allocation** (intermittent). Evidence:
  `RUNTIME_BASELINE.txt`.
* **Pressure knobs `ptxas` responds to** (for a bug report / shrinking): keep
  by-value `Scene`, `#pragma unroll 1`, `__launch_bounds__(128)`, divergent
  exits + `break`, multi-`atomicAdd` 64-bit epilogue; do **not** strip
  essential funcs; stubbing only non-essential bodies keeps signature;
  `-Xptxas -O1/-O0`, `--use_fast_math`, or per-lane `volatile` `itemCount`
  read (fix `670461a`) removes it. **Caveat** (`FINDINGS.md`): purely syntactic
  line-minimization preserves *SASS*, not program semantics, and cannot
  synthesize real warp divergence.

## Bottom line

`isolated_repro.cu` **recreates `ptxas`'s pressure** (REG=100, stack=256, 30
`BMOV`, B0-B11, 10640 insns, identical UR reuse) in a single renamed,
project-free file — i.e. it reproduces **the ptxas bug**. It does **not**
reproduce **runtime OOB**, because that additionally needs real warp
divergence + ITS timing + a real scene. We do not claim otherwise.
