# Porting GPU_prof Optimizations into the Wavefront Renderer: SSS BLAS Clipping

Branch: `GPUbaseline-prof-opts` (from `GPUbaseline` 38f808e)  
Date: 2026-12-02  
Target hardware / toolchain: NVIDIA H100 80GB HBM3 (`sm_90`), CUDA 12.6; side checks on GB10 (`sm_121`)  
Modified file: `src/gpu_render.cu` (`sampleSssKernel`, +7 / −4 lines)

This document records which optimizations from the `GPU_prof` branch (megakernel) were tried on the
`GPUbaseline` wavefront renderer, the H100 measurements behind keeping or dropping each one, and why
scenes `01` / `02` get about 1% slower.

---

## 1. Summary

| Candidate from `GPU_prof` | Result on the wavefront renderer | Decision |
|---|---|---|
| Clip the SSS BLAS query at the sampled walk distance | `sampleSssKernel` **−39.8%** (`scattering`), **−38.5%** (`mac_desktop`); output bit-identical | **Kept** |
| `sincos` instead of separate `sin` / `cos` (5 sites) | `shadeKernel` **+2–4%** slower on every scene; no gain elsewhere | **Dropped** |

End-to-end speedup of the kept change against `GPUbaseline` (H100, render time only):

| Scene | SSS objects | Speedup |
|---|---|---:|
| `scattering` | large sphere + diamond / cube meshes | **1.44–1.46×** |
| `mac_desktop` | several marble / aerogel objects | **1.10×** (2000 spp, CV 0.1–0.2%) |
| `example` | pinkMarble sphere | ≈1.00× |
| `diffuse`, `geometry` | none (code path not executed) | 1.00× (nsys GPU time identical) |
| `01`, `02` | six small spheres only | **0.985–0.99×** (see §5) |

`GPUbaseline` was already 1.24× faster than `GPU_prof` on `scattering`, its weakest scene; with this
change the estimate is about 1.8×, so every test scene is now ≥1.8× faster than `GPU_prof`. That
figure multiplies two separate H100 jobs and is an estimate, not a direct measurement.

---

## 2. The Change

In the random walk of `sampleSssKernel`, each step used to query the object's SSS BLAS for the
closest boundary over `[0, ∞)` and only then sample the free-flight distance. Only a boundary closer
than the walk distance can end the step, so the step now samples the distance first and limits the
BVH query to it:

```cpp
GpuReal xi = g_max(GPU_EPS, rng.nextReal());
GpuReal walkDistance = (sigmaT < GPU_EPS) ? GPU_INF : (-g_log(xi) / sigmaT);

// The AABB entry test is strict (tmin < maxT); round the limit up by one representable
// value so a boundary exactly at walkDistance is still found.
GpuReal bestT = g_min(nextafter(walkDistance, GPU_INF), GPU_INF);
int hitPrim = traverseBvhClosest<HasPolygons>(..., bestT);
GpuReal boundaryDistance = (hitPrim >= 0) ? bestT : GPU_INF;
```

- BVH nodes whose entry distance exceeds `walkDistance` are skipped. For a mesh with many faces
  (`diamond.obj`), most steps now touch only a few nodes.
- The decision `walkDistance >= boundaryDistance` is unchanged: a boundary beyond the limit is
  reported as "no hit", which takes the same branch it took before.
- `nextafter` keeps the tie case `walkDistance == boundaryDistance` identical to the old code.
- The BLAS query uses no random numbers, so the RNG sequence and the image do not change.

---

## 3. Correctness

| Check | Result |
|---|---|
| `relMAE` new vs `GPUbaseline`, all 7 scenes, 256 and 2000 spp (H100) | **0.0000**; channel biases identical |
| Error against the CPU 2×4096-spp references (`01`, `diffuse`, `example`, `geometry`, `scattering`; the old set from before the NEE energy fixes) | `err_ratio` **1.000** on every scene |
| `compute-sanitizer memcheck` (`scattering` 160×96 / 163×101, `mac_desktop` 163×101, `02` 194×130, `geometry` 120×80) | 0 errors |
| GB10 local run | 99.7–100% of pixels bit-identical; the rest differ by ~1e-19 from `atomicAdd` order |

The −4.6% bias of scene `01` against the CPU reference exists in `GPUbaseline` and in `GPU_prof` as
well. This change does not cause it.

---

## 4. H100 Measurements

Jobs ran on nano5 (`dev` partition, one H100 each). Timing alternates the two versions and flips the
order on every run; the table entries are medians.

- Job **512934** (node hgpn04): `GPUbaseline` vs clipping + `sincos`. Full run: build, ptxas,
  memcheck, timing, nsys, ncu.
- Job **512997** (node hgpn18): `GPUbaseline` vs clipping only. Timing and nsys only. Short 256-spp
  runs on this node sometimes took 1.7× longer at random (CV up to 30% for both versions), so the
  conclusions below rely on nsys GPU time and the 2000-spp tier.

### 4.1 Per-kernel GPU time (nsys, 256 spp, job 512997)

| Scene | Kernel | `GPUbaseline` (ms) | clipping (ms) | Change |
|---|---|---:|---:|---:|
| `scattering` | `sampleSssKernel` | 664.9 | 400.0 | **−39.8%** |
| | all kernels | 798.7 | 533.6 | **−33.2%** |
| `mac_desktop` | `sampleSssKernel` | 182.5 | 112.3 | **−38.5%** |
| | all kernels | 700.1 | 630.5 | **−9.9%** |
| `diffuse` | all kernels | 126.5 | 126.5 | 0.0% |

All other kernels (`shadeKernel`, `intersectClosestKernel`, `intersectShadowKernel`,
`generateRaysKernel`) stay within ±0.4%.

### 4.2 End-to-end render time

| Tier | Scene | `GPUbaseline` (s) | clipping (s) | Speedup | Job |
|---|---|---:|---:|---:|---|
| 256 spp | `scattering` | 0.8469 | 0.5807 | **1.458×** | 512934 (with `sincos`) |
| 256 spp | `scattering` | 0.8598 | 0.5993 | **1.435×** | 512997 |
| 2000 spp | `mac_desktop` | 5.6544 | 5.1488 | **1.098×** | 512997 |
| 2000 spp | `02` | 8.2265 | 8.3527 | 0.985× | 512997 |
| 2000 spp | `01` | 1.2550 | 1.3119 | 0.957× (CV 2.6%; best run −1.5%) | 512997 |

### 4.3 Why `sincos` was dropped (job 512934)

| Scene | `shadeKernel` `GPUbaseline` (ms) | with `sincos` (ms) | Change |
|---|---:|---:|---:|
| `diffuse` | 70.6 | 73.5 | +4.1% |
| `mac_desktop` | 127.8 | 131.9 | +3.2% |
| `scattering` | 60.5 | 61.8 | +2.2% |

ncu on `mac_desktop` (full-pool `shadeKernel` launches): with `sincos` the kernel executes 2.3% fewer
warp instructions, yet takes 2.4% longer (147.7 → 151.3 µs). Register count stays at 48, but spills
change (414/484 → 404/492 B) and the stack frame grows (104 → 120 B). So the instruction saving is
outweighed by worse scheduling. It helped the 106-register `GPU_prof` megakernel but not this
48-register kernel. Without `sincos`, `shadeKernel` compiles exactly as in `GPUbaseline`.

### 4.4 ptxas (`sm_90`)

| Kernel | regs | spill st/ld (B), `GPUbaseline` | spill st/ld (B), clipping |
|---|---:|---:|---:|
| `sampleSssKernel<false>` | 48 | 188 / 544 | 184 / 536 |
| `sampleSssKernel<true>` | 48 | 276 / 640 | 272 / 636 |
| `shadeKernel` | 48 | 414 / 484 | 414 / 484 (unchanged) |

---

## 5. Why Scenes `01` and `02` Get Slower

The SSS objects in `01` and `02` are six spheres; each sphere's BLAS is a single leaf with one
primitive, so clipping cannot skip any node. Two variants on GB10 separate the cost of clipping from
the cost of reordering (`sampleSssKernel` GPU time, 256 spp, mean of two runs):

| Scene | `GPUbaseline` | clipping (this change) | D: sample first, no clipping | E: clipping only for multi-node BLAS |
|---|---:|---:|---:|---:|
| `01` | 79.4 ms | +4.7% | +3.9% | +5.7% |
| `02` | 536.7 ms | +3.0% | +1.7% | +4.7% |
| `scattering` | 836.9 ms | **−40.9%** | +0.8% | −40.0% |

- **D shows that the cost comes from the order, not from clipping.** In the old order the BLAS loads
  and the RNG + `logf` were independent, so their latencies overlapped. Now the query limit depends on
  `walkDistance`, so the loads wait for the `logf`.
- **E is not used.** Choosing the order per object adds a branch and keeps more values alive, which
  costs more than it saves.
- **Whole-frame effect.** `sampleSssKernel` is about 18% of GPU time in `01` / `02`, so +3–5% there
  is about 0.5–1.5% of the frame. That matches the H100 result (0.985–0.99×).

The trade is worth it: −1% on scenes whose SSS objects are only small spheres, against +10% to +45%
on scenes with SSS meshes or long walks.

---

## 6. Possible Follow-ups (not done)

1. **Prefetch the BLAS root node before computing `walkDistance`.** Its address does not depend on
   the walk distance, so the load could overlap the `logf` again.
2. **Use `__logf` for the walk distance.** It is faster, but walk distances change slightly, so the
   output would no longer be bit-identical to `GPUbaseline`.
3. **Known issue, unrelated to this change.** In `mac_desktop`, the long thin face of the lamp arm
   renders too dark. The float32 Möller–Trumbore `t` on fan-triangulated convex faces can put the hit
   point behind the face by more than `GPU_MOVE_EPS`. Computing `t` from the plane equation (as the
   CPU convex test does) fixed it in a local test, but that fix is not part of this branch.
