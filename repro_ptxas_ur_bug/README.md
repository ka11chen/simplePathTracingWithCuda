# Standalone `ptxas` `sm_90` Uniform-Register (`UR`) Bug Reproducer

This directory contains a self-contained CUDA program (`repro.cu`) modeled after `renderSamplesKernel` / `intersectSceneLights` to reproduce the `ptxas` `-O2`/`-O3` bug on NVIDIA H100 (`sm_90`).

## How to Run on H100

```bash
cd repro_ptxas_ur_bug
chmod +x run.sh probe_registers.sh
./run.sh
```

Or run individual variants manually:

```bash
SRUN="srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1"

# Default (-O3, ptxas -O3) — expected to fail under memcheck if UR clobber triggers
nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 repro.cu -o repro_O3
$SRUN compute-sanitizer --tool memcheck ./repro_O3

# ptxas -O2
nvcc -O3 -Xptxas -O2 -lineinfo -std=c++17 -arch=sm_90 repro.cu -o repro_ptxO2
$SRUN compute-sanitizer --tool memcheck ./repro_ptxO2

# ptxas -O0 — disables UR optimization
nvcc -O3 -Xptxas -O0 -lineinfo -std=c++17 -arch=sm_90 repro.cu -o repro_ptxO0
$SRUN compute-sanitizer --tool memcheck ./repro_ptxO0

# Per-lane volatile lightCount fix at full -O3
nvcc -O3 -DUSE_FIX -lineinfo -std=c++17 -arch=sm_90 repro.cu -o repro_fixed
$SRUN compute-sanitizer --tool memcheck ./repro_fixed
```

## Notes
- `ptxas` register-allocation bugs are sensitive to exact CFG shape and register pressure. If `repro_O3` happens to pass on your driver/CUDA version, check the SASS output (`cuobjdump -sass repro_O3`) to see whether `ptxas` actually promoted `scene.lightCount` into a `UR` register across the `intersectSceneLights` loop (`MOV R*, UR*` + `CALL.REL.NOINC`), and let us know the output so we can tighten the reproducer.
