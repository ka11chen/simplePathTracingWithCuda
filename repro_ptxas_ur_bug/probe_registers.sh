#!/usr/bin/env bash
set -euo pipefail

# Compiles pre-fix efba1c8:src/gpu_render.cu (without touching build/ or bin/),
# puts the linked binary on the shared repo filesystem (not node-local /tmp),
# dumps the COMPLETE SASS of the object to efba1c8_sass.txt, and confirms the
# exact faulting PC + threads with compute-sanitizer --tool memcheck.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
TMP_CU="$SCRIPT_DIR/.tmp_gpu_render_efba1c8.cu"
TMP_O="$SCRIPT_DIR/.tmp_gpu_render_efba1c8.o"
TMP_BIN="$SCRIPT_DIR/.tmp_pathTracing_efba1c8"
SASS_OUT="$SCRIPT_DIR/efba1c8_sass.txt"

if [[ ! -f "$TMP_O" ]]; then
    echo "=== Compiling efba1c8:src/gpu_render.cu -> $TMP_O ==="
    git -C "$REPO_ROOT" show efba1c8:src/gpu_render.cu > "$TMP_CU"
    nvcc -o "$TMP_O" -c "$TMP_CU" -O3 -lineinfo -std=c++17 -arch="${CUDA_ARCH:-sm_90}" \
        -DDOUBLE_AS_REAL -I"$REPO_ROOT/src" -I"$REPO_ROOT/include"
fi

if [[ ! -f "$REPO_ROOT/build/gpu_scene.o" ]]; then
    echo "ERROR: $REPO_ROOT/build/gpu_scene.o not found; run 'make' in $REPO_ROOT first." >&2
    exit 1
fi

OBJS=()
for o in "$REPO_ROOT"/build/*.o; do
    [[ "$(basename "$o")" == "gpu_render.o" ]] && continue
    OBJS+=("$o")
done

NVCC_LINK_FLAGS=()
if command -v sdl2-config >/dev/null 2>&1; then
    for flag in $(sdl2-config --libs); do
        if [[ $flag == -Wl,* ]]; then
            NVCC_LINK_FLAGS+=(-Xlinker "${flag#-Wl,}")
        elif [[ $flag == -pthread ]]; then
            NVCC_LINK_FLAGS+=(-Xcompiler -pthread)
        else
            NVCC_LINK_FLAGS+=("$flag")
        fi
    done
fi

echo "=== Linking $TMP_BIN ==="
nvcc "${OBJS[@]}" "$TMP_O" -o "$TMP_BIN" "${NVCC_LINK_FLAGS[@]}" -lm -lpthread

echo "=== Dumping full SASS -> $SASS_OUT ==="
cuobjdump -sass "$TMP_O" > "$SASS_OUT"
echo "Wrote $SASS_OUT ($(wc -l < "$SASS_OUT") lines)"

cd "$REPO_ROOT"

echo
echo "=== Running compute-sanitizer --tool memcheck ==="
$SRUN compute-sanitizer --tool memcheck "$TMP_BIN" --bench --spp 64 --seed 42 \
    --out /tmp/efba_out.txt --out-xyz /tmp/efba_out.xyz || true
