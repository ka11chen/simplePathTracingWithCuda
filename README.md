# Simple Path Tracing with CUDA

We parallelized [Simple Path Tracer with C](https://github.com/jojo20061222/simplePathTracingWithC) with CUDA. The renderer traces light at individual wavelengths to capture effects like the rainbow flashes in a diamond. It also simulates glossy reflections on metals, refraction through glass, and subsurface scattering in translucent materials.

<p align="center">
  <img src="example.png" width="32%" alt="Faceted gemstones and translucent spheres">
  <img src="01.png" width="32%" alt="Translucent and metallic spheres on a reflective floor">
  <img src="mac_desktop.png" width="34%" alt="A desktop computer surrounded by glass objects">
</p>

## Performance

The optimized renderer uses a bounding volume hierarchy (BVH) to speed up ray intersections, a [five-kernel wavefront pipeline](docs/development/GPU_WAVEFRONT_OPTIMIZATION.md), and precomputed spectral tables.

Across six scenes at 256 samples per pixel, the NVIDIA H100 achieved a **17.9× geometric mean speedup** over the 20-thread CPU renderer with the same BVH (FP32 on GPU, FP64 on CPU). With FP64 on both, the speedup was **13.9×**.

## Quick start

On Ubuntu, start with an NVIDIA GPU and a compatible driver. Replace `sm_90` (H100) with your GPU’s architecture.

```sh
sudo apt install build-essential nvidia-cuda-toolkit python3-venv
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

```sh
CC=gcc CUDA_ARCH=sm_90 ./makeMakefile.sh example.c > Makefile
make all
```

To render the example scene at 64 samples per pixel and save it as `render.png`:

```sh
./bin/pathTracing --bench --scene scenes/example.txt --spp 64 --out render.txt && .venv/bin/python toImg.py render.txt render.png
```

See the [benchmark guide](docs/BENCHMARK.md) for command-line options and the [scene format guide](docs/SCENE_FORMAT.md) for creating scenes.

## CPU baselines

We measure GPU speedup against two CPU implementations.

- [CPU-baseline](https://github.com/ka11chen/simplePathTracingWithCuda/tree/CPU-baseline) uses multiple CPU threads.
- [CPU-baseline-BVH](https://github.com/ka11chen/simplePathTracingWithCuda/tree/CPU-baseline-BVH) adds a bounding volume hierarchy (BVH) to accelerate ray intersections.
