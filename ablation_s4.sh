#!/usr/bin/env bash
# S4 Wavefront Ablation Study on NVIDIA GPU (default: H100 / sm_90)
#
# Breaks down S2 -> S4 speedup into three orthogonal components:
#   1. Kernel splitting (5-kernel SoA wavefront pipeline)
#   2. BVH & geometry layout (single-level 64B child-bounds-in-parent BVH +
#      ConvexPolygon fan triangulation + HasPolygons specialization)
#   3. Unified pre-baked spectral LUTs (801-entry 0.5 nm LUTs + inline constants)
#
# Builds 5 headless binaries into build_ablation/:
#   s2            : Exact S2 megakernel baseline (extracted from commit 293997b)
#   s4_split_only : S4 wavefront + -DABLATION_OLD_BVH -DABLATION_NO_LUT
#   s4_split_bvh  : S4 wavefront + -DABLATION_NO_LUT
#   s4_split_lut  : S4 wavefront + -DABLATION_OLD_BVH
#   s4_full       : Exact S4 wavefront (no ablation flags)
#
# Usage:
#   ./ablation_s4.sh                        # default: builds on login node, runs GPU phase via SRUN
#   RUNS=3 ./ablation_s4.sh                 # quick 3-run sweep
#   RUN_MEMCHECK=1 ./ablation_s4.sh         # also run compute-sanitizer memcheck
#   RUN_NCU=1 ./ablation_s4.sh              # also run Nsight Compute on example (8 spp)
#   SRUN="" ./ablation_s4.sh                # run GPU commands directly (no srun)
#   CUDA_ARCH=sm_89 ./ablation_s4.sh        # override GPU architecture
#   SCENES_FILTER="example mac_desktop" ./ablation_s4.sh

set -euo pipefail

GPU_ONLY=0
if [[ "${1:-}" == "--gpu-only" ]]; then
    GPU_ONLY=1
fi

CUDA_ARCH="${CUDA_ARCH:-sm_90}"
NVCC="${NVCC:-nvcc}"
SRUN="${SRUN:-srun -A ACD115218 -p dev -N1 -n1 -c8 --gpus-per-node=1}"
if [[ -z "${CC:-}" ]]; then
    if command -v gcc >/dev/null 2>&1; then
        CC="gcc"
    else
        CC="clang"
    fi
fi
RUNS="${RUNS:-5}"
SEED="${SEED:-42}"
RUN_MEMCHECK="${RUN_MEMCHECK:-0}"
RUN_NCU="${RUN_NCU:-0}"
S2_COMMIT="${S2_COMMIT:-293997b}"
SCENES_FILTER="${SCENES_FILTER:-}"
export CUDA_ARCH RUNS SEED RUN_MEMCHECK RUN_NCU SCENES_FILTER S2_COMMIT

BUILD_DIR="build_ablation"
OUT_DIR="ablation_results"
mkdir -p "$BUILD_DIR/c_obj" "$BUILD_DIR/s2_src" "$BUILD_DIR/xyz" "$OUT_DIR"

PTXAS_LOG="$OUT_DIR/ptxas.log"
CSV_FILE="$OUT_DIR/timings.csv"
SUMMARY_FILE="$OUT_DIR/summary.txt"

VARIANTS=(s2 s4_split_only s4_split_bvh s4_split_lut s4_full)

if [[ -n "${SCENES_FILTER:-}" ]]; then
    read -r -a SCENES <<< "$SCENES_FILTER"
else
    SCENES=(01 diffuse example geometry scattering mac_desktop)
fi

scene_spp() {
    case "$1" in
        mac_desktop) echo 64 ;;
        *)           echo 256 ;;
    esac
}

run_gpu_phase() {
    local gpu_info
    gpu_info="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo unknown)"
    echo "================================================================"
    echo "GPU Execution Phase"
    echo "  node      : $(hostname)"
    echo "  gpu       : $gpu_info"
    echo "  runs/seed : $RUNS interleaved runs, seed=$SEED"
    echo "  scenes    : ${SCENES[*]}"
    echo "================================================================"

    if [[ "$RUN_MEMCHECK" == "1" ]]; then
        echo "[opt] Running compute-sanitizer --tool memcheck on all 5 binaries..."
        for v in "${VARIANTS[@]}"; do
            echo "  memcheck: $v (example 4 spp + mac_desktop 2 spp)"
            compute-sanitizer --tool memcheck --error-exitcode=1 \
                "$BUILD_DIR/bin_${v}" --scene scenes/example.txt --width 180 --height 120 \
                --bench --spp 4 --seed "$SEED" >/dev/null
            compute-sanitizer --tool memcheck --error-exitcode=1 \
                "$BUILD_DIR/bin_${v}" --scene scenes/mac_desktop.txt --width 160 --height 100 \
                --bench --spp 2 --seed "$SEED" >/dev/null
        done
        echo "  all 5 binaries passed compute-sanitizer memcheck!"
        echo
    fi

    echo "[3/4] Running warm-up and $RUNS interleaved benchmark rounds per scene..."
    for v in "${VARIANTS[@]}"; do
        "$BUILD_DIR/bin_${v}" --scene scenes/01.txt --bench --spp 8 --seed "$SEED" >/dev/null
    done

    {
        echo "# $(date -Iseconds) host=$(hostname) gpu=$gpu_info arch=$CUDA_ARCH runs=$RUNS seed=$SEED"
        echo "scene,spp,variant,run,time_s,Msamples_per_s"
    } > "$CSV_FILE"

    for sc in "${SCENES[@]}"; do
        spp="$(scene_spp "$sc")"
        echo "  Scene: $sc (${spp} spp)"
        for r in $(seq 1 "$RUNS"); do
            for v in "${VARIANTS[@]}"; do
                xyz_args=()
                if [[ "$r" == "1" ]]; then
                    xyz_args=(--out-xyz "$BUILD_DIR/xyz/${sc}_${v}.xyz")
                fi
                line=$("$BUILD_DIR/bin_${v}" --scene "scenes/${sc}.txt" --bench \
                       --spp "$spp" --seed "$SEED" "${xyz_args[@]}" | grep '^BENCH')
                time_s=$(sed -n 's/.*time_s=\([^ ]*\).*/\1/p' <<< "$line")
                ms=$(sed -n 's/.*Msamples_per_s=\([^ ]*\).*/\1/p' <<< "$line")
                echo "$sc,$spp,$v,$r,$time_s,$ms" >> "$CSV_FILE"
                printf "    run %d/%d  %-14s  time=%8.4fs  %7.2f Msamp/s\n" \
                    "$r" "$RUNS" "$v" "$time_s" "$ms"
            done
        done
    done

    if [[ "$RUN_NCU" == "1" ]]; then
        echo
        echo "[opt] Running Nsight Compute on example (8 spp)..."
        NCU_DIR="$OUT_DIR/ncu"
        mkdir -p "$NCU_DIR"
        METRICS="launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,smsp__warp_issue_stalled_no_instruction_per_warp_active.pct,lts__t_sector_hit_rate.pct,gpu__time_duration.sum"
        for v in "${VARIANTS[@]}"; do
            echo "  ncu: $v"
            ncu --csv --metrics "$METRICS" \
                "$BUILD_DIR/bin_${v}" --scene scenes/example.txt --bench --spp 8 --seed "$SEED" \
                > "$NCU_DIR/${v}_example.csv" 2>&1 || echo "  WARNING: ncu failed for $v"
        done
    fi
}

if [[ "$GPU_ONLY" == "1" ]]; then
    run_gpu_phase
    exit 0
fi

echo "================================================================"
echo "S4 Ablation Benchmark (Build Phase)"
echo "  host      : $(hostname)"
echo "  nvcc      : $($NVCC --version | tail -n 1)"
echo "  arch      : $CUDA_ARCH"
echo "  cc        : $CC"
echo "  srun      : ${SRUN:-<direct>}"
echo "  runs/seed : $RUNS interleaved runs, seed=$SEED"
echo "  scenes    : ${SCENES[*]}"
echo "================================================================"

# ------------------------------------------------------------------
# 1. Compile shared C host object files (headless -DNO_SDL)
# ------------------------------------------------------------------
echo "[1/4] Compiling shared C host objects..."
C_FLAGS="-O2 -pthread -DDOUBLE_AS_REAL -DNO_SDL -Wall"
C_OBJS=()
for f in src/*.c example.c; do
    base="$(basename "$f")"
    [[ "$base" == "mainOnServer.c" ]] && continue
    obj="$BUILD_DIR/c_obj/${base%.c}.o"
    $CC -o "$obj" -c "$f" $C_FLAGS
    C_OBJS+=("$obj")
done

# ------------------------------------------------------------------
# 2. Compile the 5 CUDA variants and capture ptxas register/spill logs
# ------------------------------------------------------------------
echo "[2/4] Building 5 CUDA variants (logging ptxas stats to $PTXAS_LOG)..."
: > "$PTXAS_LOG"

# Extract exact S2 GPU sources from git commit 293997b
if ! git cat-file -e "${S2_COMMIT}:src/gpu_render.cu" 2>/dev/null; then
    echo "ERROR: git commit $S2_COMMIT not found in repository." >&2
    exit 1
fi
git show "${S2_COMMIT}:src/gpu_scene.cuh" > "$BUILD_DIR/s2_src/gpu_scene.cuh"
git show "${S2_COMMIT}:src/gpu_scene.cu"  > "$BUILD_DIR/s2_src/gpu_scene.cu"
git show "${S2_COMMIT}:src/gpu_render.cu" > "$BUILD_DIR/s2_src/gpu_render.cu"

BASE_NVCC_FLAGS=(-O3 -std=c++17 -arch="$CUDA_ARCH" -DDOUBLE_AS_REAL -Xptxas -v)

build_variant() {
    local name="$1"
    shift
    local extra_flags=("$@")
    local vdir="$BUILD_DIR/$name"
    mkdir -p "$vdir"

    echo "  -> building $name (${extra_flags[*]:-default})"
    {
        echo "==================== $name (${extra_flags[*]:-default}) ===================="
    } >> "$PTXAS_LOG"

    if [[ "$name" == "s2" ]]; then
        $NVCC "${BASE_NVCC_FLAGS[@]}" -I"$BUILD_DIR/s2_src" -Isrc -Iinclude \
            -c "$BUILD_DIR/s2_src/gpu_scene.cu" -o "$vdir/gpu_scene.o" 2>> "$PTXAS_LOG"
        $NVCC "${BASE_NVCC_FLAGS[@]}" -I"$BUILD_DIR/s2_src" -Isrc -Iinclude \
            -c "$BUILD_DIR/s2_src/gpu_render.cu" -o "$vdir/gpu_render.o" 2>> "$PTXAS_LOG"
    else
        $NVCC "${BASE_NVCC_FLAGS[@]}" "${extra_flags[@]}" -Isrc -Iinclude \
            -c src/gpu_scene.cu -o "$vdir/gpu_scene.o" 2>> "$PTXAS_LOG"
        $NVCC "${BASE_NVCC_FLAGS[@]}" "${extra_flags[@]}" -Isrc -Iinclude \
            -c src/gpu_render.cu -o "$vdir/gpu_render.o" 2>> "$PTXAS_LOG"
    fi

    $NVCC "${C_OBJS[@]}" "$vdir/gpu_scene.o" "$vdir/gpu_render.o" \
        -o "$BUILD_DIR/bin_${name}" -lm -lpthread
}

build_variant s2
build_variant s4_split_only -DABLATION_OLD_BVH -DABLATION_NO_LUT
build_variant s4_split_bvh  -DABLATION_NO_LUT
build_variant s4_split_lut  -DABLATION_OLD_BVH
build_variant s4_full

echo
echo "--- ptxas register & spill summary ---"
grep -E '^====|Compiling entry function|Used [0-9]+ registers|spill' "$PTXAS_LOG" || true
echo "--------------------------------------"
echo

# ------------------------------------------------------------------
# 3. GPU Phase (single Slurm GPU allocation via SRUN so all runs share
#    the same GPU node without per-run scheduling overhead)
# ------------------------------------------------------------------
if [[ -n "$SRUN" && -z "${SLURM_JOB_ID:-}" ]]; then
    echo "[3/4] Launching GPU phase on a single allocation via: $SRUN"
    $SRUN bash "$0" --gpu-only
else
    run_gpu_phase
fi

# ------------------------------------------------------------------
# 4. Aggregate results, check XYZ parity, and print rebuttal tables
# ------------------------------------------------------------------
echo
echo "[4/4] Analyzing results -> $SUMMARY_FILE"
python3 - "$CSV_FILE" "$BUILD_DIR/xyz" "$SUMMARY_FILE" << 'PYEOF'
import csv, math, pathlib, statistics, struct, sys

csv_path = pathlib.Path(sys.argv[1])
xyz_dir = pathlib.Path(sys.argv[2])
summary_path = pathlib.Path(sys.argv[3])

variants = ["s2", "s4_split_only", "s4_split_bvh", "s4_split_lut", "s4_full"]
labels = {
    "s2":            "S2 (megakernel)",
    "s4_split_only": "S4a (split only)",
    "s4_split_bvh":  "S4b (split+BVH)",
    "s4_split_lut":  "S4c (split+LUT)",
    "s4_full":       "S4 (full)",
}

# data[scene][variant] = [time_s, ...]
data = {}
scenes = []
with csv_path.open() as f:
    for row in csv.DictReader(line for line in f if not line.startswith("#")):
        sc = row["scene"]
        if sc not in data:
            data[sc] = {v: [] for v in variants}
            scenes.append(sc)
        data[sc][row["variant"]].append(float(row["time_s"]))

def median(xs):
    return statistics.median(xs)

def cv_pct(xs):
    if len(xs) < 2:
        return 0.0
    m = statistics.mean(xs)
    return 100.0 * statistics.stdev(xs) / m if m > 0 else 0.0

def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))

med = {sc: {v: median(data[sc][v]) for v in variants} for sc in scenes}
cv  = {sc: {v: cv_pct(data[sc][v]) for v in variants} for sc in scenes}

lines = []
def out(s=""):
    lines.append(s)

out("=== Per-Scene Median Runtime (s) and CV (%) ===")
hdr = f"{'Scene':<12} " + " ".join(f"{v:>16}" for v in variants)
out(hdr)
out("-" * len(hdr))
for sc in scenes:
    cells = [f"{med[sc][v]:8.4f}s ({cv[sc][v]:4.1f}%)" for v in variants]
    out(f"{sc:<12} " + " ".join(f"{c:>16}" for c in cells))

out()
out("=== Per-Scene & Geomean Speedup Breakdown ===")
pairs = [
    ("S2->Split",    "s2",            "s4_split_only"),
    ("Split->+BVH",  "s4_split_only", "s4_split_bvh"),
    ("+BVH->Full",   "s4_split_bvh",  "s4_full"),
    ("Split->+LUT",  "s4_split_only", "s4_split_lut"),
    ("+LUT->Full",   "s4_split_lut",  "s4_full"),
    ("S2->S4_Full",  "s2",            "s4_full"),
]

hdr2 = f"{'Scene':<12} " + " ".join(f"{lbl:>12}" for lbl, _, _ in pairs)
out(hdr2)
out("-" * len(hdr2))
col_vals = {lbl: [] for lbl, _, _ in pairs}
for sc in scenes:
    vals = []
    for lbl, a, b in pairs:
        r = med[sc][a] / med[sc][b]
        col_vals[lbl].append(r)
        vals.append(f"{r:11.2f}x")
    out(f"{sc:<12} " + " ".join(f"{x:>12}" for x in vals))

gm = {lbl: geomean(col_vals[lbl]) for lbl, _, _ in pairs}
out("-" * len(hdr2))
out(f"{'Geomean':<12} " + " ".join(f"{gm[lbl]:11.2f}x" for lbl, _, _ in pairs))

out()
out("=== Multiplicative Closure Check (Geomean) ===")
path_a = gm["S2->Split"] * gm["Split->+BVH"] * gm["+BVH->Full"]
path_b = gm["S2->Split"] * gm["Split->+LUT"] * gm["+LUT->Full"]
out(f"Path A (S2 -> Split -> +BVH -> +LUT): "
    f"{gm['S2->Split']:.3f} x {gm['Split->+BVH']:.3f} x {gm['+BVH->Full']:.3f} = {path_a:.3f}x")
out(f"Path B (S2 -> Split -> +LUT -> +BVH): "
    f"{gm['S2->Split']:.3f} x {gm['Split->+LUT']:.3f} x {gm['+LUT->Full']:.3f} = {path_b:.3f}x")
out(f"Direct (S2 -> S4_Full)              : {gm['S2->S4_Full']:.3f}x")

# XYZ parity check vs s4_full
def load_xyz(p):
    raw = p.read_bytes()
    w, h = struct.unpack("<II", raw[:8])
    vals = struct.unpack(f"<{w*h*3}d", raw[8:])
    return w, h, vals

out()
out("=== Numerical Parity Check (Run 1 XYZ vs S4_full: relMAE & MeanY) ===")
hdr3 = f"{'Scene':<12} " + " ".join(f"{v:>15}" for v in variants)
out(hdr3)
out("-" * len(hdr3))
for sc in scenes:
    ref_p = xyz_dir / f"{sc}_s4_full.xyz"
    if not ref_p.exists():
        continue
    w, h, ref = load_xyz(ref_p)
    ref_l1 = sum(abs(x) for x in ref) / len(ref)
    cells = []
    for v in variants:
        p = xyz_dir / f"{sc}_{v}.xyz"
        if not p.exists():
            cells.append("n/a")
            continue
        _, _, cur = load_xyz(p)
        nans = sum(1 for x in cur if not math.isfinite(x))
        if nans > 0:
            cells.append(f"NaN({nans})")
        else:
            mae = sum(abs(a - b) for a, b in zip(cur, ref)) / len(ref)
            rel = mae / ref_l1 if ref_l1 > 0 else 0.0
            cells.append(f"{rel:14.2e}")
    out(f"{sc:<12} " + " ".join(f"{c:>15}" for c in cells))

out()
out("=== Markdown Table (Ready for Rebuttal) ===")
out("| Scene | S2 (s) | S4a Split (s) | S4b +BVH (s) | S4c +LUT (s) | S4 Full (s) | S2->Split | Split->+BVH | +BVH->Full | Split->+LUT | +LUT->Full | S2->S4 |")
out("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for sc in scenes:
    m = med[sc]
    out(f"| `{sc}` | {m['s2']:.3f} | {m['s4_split_only']:.3f} | {m['s4_split_bvh']:.3f} | {m['s4_split_lut']:.3f} | {m['s4_full']:.3f} "
        f"| {m['s2']/m['s4_split_only']:.2f}x | {m['s4_split_only']/m['s4_split_bvh']:.2f}x | {m['s4_split_bvh']/m['s4_full']:.2f}x "
        f"| {m['s4_split_only']/m['s4_split_lut']:.2f}x | {m['s4_split_lut']/m['s4_full']:.2f}x | {m['s2']/m['s4_full']:.2f}x |")
out(f"| **Geomean** | — | — | — | — | — "
    f"| **{gm['S2->Split']:.2f}x** | **{gm['Split->+BVH']:.2f}x** | **{gm['+BVH->Full']:.2f}x** "
    f"| **{gm['Split->+LUT']:.2f}x** | **{gm['+LUT->Full']:.2f}x** | **{gm['S2->S4_Full']:.2f}x** |")

text = "\n".join(lines) + "\n"
summary_path.write_text(text)
print(text)
PYEOF
