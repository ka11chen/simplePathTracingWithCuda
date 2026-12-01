#!/bin/bash
# Baseline benchmark over scene files: fixed workload (--bench), repeated runs, results + metadata
# saved together so a measurement can be traced back to the exact build and machine state.
#
# Usage (from the project root, after building):
#   ./benchBaseline.sh                      # every scenes/*.txt
#   ./benchBaseline.sh example scattering   # scenes/example.txt, scenes/scattering.txt
#   ./benchBaseline.sh path/to/other.txt    # any scene file
#
# Settings (environment variables):
#   BIN          binary to time                                   (default ./bin/pathTracing)
#   SPP          samples per pixel                                (default 256)
#   SEED         seed                                             (default 42)
#   THREADS      thread counts timed RUNS times each              (default "<nproc>")
#   RUNS         runs per thread count in THREADS                 (default 5)
#   SINGLE_RUNS  runs with 1 thread; 0 = skip                     (default 1)
#   PIN_SINGLE   1 = pin 1-thread runs to the fastest core        (default 1)
#                (this CPU mixes 3.9 GHz and 2.8 GHz cores; an unpinned run could land on either)
#   MAX_BUSY     warn when other processes keep more than this % of all cores busy right before
#                a run (measured over 1 s while nothing of ours runs)                (default 5)
#   OUTDIR       output directory          (default benchResults/<date>_<commit>_spp<SPP>)
#
# Output in OUTDIR:
#   info.txt     date, host, CPU, load, git commit, compiler, build flags, binary checksum
#   results.csv  scene,threads,run,time_s,Msamples_per_s,busy_pct_before
#   summary.txt  median / min / max time per scene and thread count, 1-thread / N-thread speedup
#   <scene>_t<threads>.xyz  image of the first run per thread count (for correctness checks)
#
# The image depends only on the scene, SPP and SEED, not on the thread count, so the script also
# checks that the 1-thread and N-thread images are byte-identical.
#
# Example: a quick check that everything runs
#   SPP=1 RUNS=1 ./benchBaseline.sh
set -uo pipefail

BIN=${BIN:-./bin/pathTracing}
SPP=${SPP:-256}
SEED=${SEED:-42}
MAXT=$(nproc)
THREADS=${THREADS:-"$MAXT"}
RUNS=${RUNS:-5}
SINGLE_RUNS=${SINGLE_RUNS:-1}
PIN_SINGLE=${PIN_SINGLE:-1}
MAX_BUSY=${MAX_BUSY:-5}

if [[ ! -x $BIN ]]; then
    echo "$BIN not found: build first (CC=gcc ./makeMakefile.sh example.c > Makefile && make all)" >&2
    exit 1
fi

# ---------------------------------------------------------------- scenes
scenes=()
if [[ $# -eq 0 ]]; then
    scenes=(scenes/*.txt)
else
    for s in "$@"; do
        if [[ -f $s ]]; then scenes+=("$s")
        elif [[ -f scenes/$s.txt ]]; then scenes+=("scenes/$s.txt")
        else echo "scene not found: $s" >&2; exit 1; fi
    done
fi
[[ -f ${scenes[0]} ]] || { echo "no scene files found" >&2; exit 1; }

commit=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
OUTDIR=${OUTDIR:-benchResults/$(date +%Y%m%d-%H%M%S)_${commit}_spp${SPP}}
mkdir -p "$OUTDIR"

FASTCPU=$(lscpu -e=CPU,MAXMHZ | awk 'NR > 1 && $2 > best { best = $2; cpu = $1 } END { print cpu }')
# % of all cores busy over 1 s (from /proc/stat). Called while none of our runs is active, so it
# measures other users; the load average cannot be used for this because it still contains our
# previous run for about a minute.
cpu_busy() {
    local c u n s i w q sq st r t1 i1 t2 i2
    read -r c u n s i w q sq st r < /proc/stat; t1=$((u + n + s + i + w + q + sq + st)); i1=$((i + w))
    sleep 1
    read -r c u n s i w q sq st r < /proc/stat; t2=$((u + n + s + i + w + q + sq + st)); i2=$((i + w))
    echo $(( (100 * ((t2 - t1) - (i2 - i1))) / (t2 - t1 > 0 ? t2 - t1 : 1) ))
}
field() { sed -n "s/.*$1=\([^ ]*\).*/\1/p" <<< "$2"; }

# ---------------------------------------------------------------- metadata
{
    echo "date:        $(date -Iseconds)"
    echo "host:        $(hostname)"
    echo "cpu:         $(lscpu | sed -n 's/^Model name: *//p' | paste -sd+)"
    echo "nproc:       $MAXT   (fastest core for 1-thread runs: $FASTCPU, pinned=$PIN_SINGLE)"
    echo "load avg:    $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "git commit:  $(git rev-parse HEAD 2>/dev/null || echo nogit)"
    echo "git branch:  $(git branch --show-current 2>/dev/null)"
    if ! git rev-parse --git-dir > /dev/null 2>&1; then
        echo "git dirty:   unknown (not a git checkout)"
    elif [[ -n $(git status --porcelain --untracked-files=no 2>/dev/null) ]]; then
        echo "git dirty:   YES (tracked files modified; results may not match the commit)"
        git status --porcelain --untracked-files=no | sed 's/^/             /'
    else
        echo "git dirty:   no"
    fi
    echo "compiler:    $(${CC:-gcc} --version 2>/dev/null | head -n 1)"
    if command -v nvcc > /dev/null; then echo "nvcc:        $(nvcc --version | grep -m1 release)"; fi
    if [[ -f Makefile ]]; then
        echo "build flags (Makefile):"
        grep -E '^\s+(\$\(CC\)|gcc|clang|nvcc|\$\(NVCC\))|FLAGS *=' Makefile | sort -u | sed 's/^\s*/             /'
    fi
    echo "binary:      $BIN  sha256=$(sha256sum "$BIN" | cut -c1-16)"
    echo "settings:    SPP=$SPP SEED=$SEED THREADS=\"$THREADS\" RUNS=$RUNS SINGLE_RUNS=$SINGLE_RUNS"
    echo "scenes:      ${scenes[*]}"
} > "$OUTDIR/info.txt"
cat "$OUTDIR/info.txt"
echo

csv=$OUTDIR/results.csv
echo "scene,threads,run,time_s,Msamples_per_s,busy_pct_before" > "$csv"

# ---------------------------------------------------------------- runs
# run <scene file> <threads> <run number> [extra args]
run() {
    local scene=$1 t=$2 r=$3; shift 3
    local name pre line time_s ms
    name=$(basename "$scene" .txt)
    pre=$(cpu_busy)
    if (( pre > MAX_BUSY )); then
        echo "  WARNING: other processes use ${pre}% of the CPU before $name threads=$t run=$r"
    fi
    local cmd=("$BIN" --bench --scene "$scene" --spp "$SPP" --threads "$t" --seed "$SEED" "$@")
    [[ $PIN_SINGLE == 1 && $t == 1 ]] && cmd=(taskset -c "$FASTCPU" "${cmd[@]}")
    line=$("${cmd[@]}" 2>&1 | grep '^BENCH')
    if [[ -z $line ]]; then
        echo "  FAIL: $name threads=$t run=$r produced no BENCH line" >&2
        return 1
    fi
    time_s=$(field time_s "$line"); ms=$(field Msamples_per_s "$line")
    echo "$name,$t,$r,$time_s,$ms,$pre" >> "$csv"
    printf '  %-12s threads=%-3s run=%s  time_s=%-10s Msamples/s=%-9s busy=%s%%\n' \
        "$name" "$t" "$r" "$time_s" "$ms" "$pre"
}

for scene in "${scenes[@]}"; do
    name=$(basename "$scene" .txt)
    echo "== $name"
    # warm-up (also checks the scene loads); not recorded
    if ! "$BIN" --bench --scene "$scene" --spp 1 --threads "$MAXT" --seed "$SEED" > /dev/null 2>&1; then
        echo "  FAIL: warm-up failed, skipping $name" >&2
        continue
    fi
    for t in $THREADS; do
        for r in $(seq 1 "$RUNS"); do
            if [[ $r == 1 ]]; then run "$scene" "$t" "$r" --out-xyz "$OUTDIR/${name}_t$t.xyz"
            else run "$scene" "$t" "$r"; fi
        done
    done
    for r in $(seq 1 "$SINGLE_RUNS"); do
        if [[ $r == 1 ]]; then run "$scene" 1 "$r" --out-xyz "$OUTDIR/${name}_t1.xyz"
        else run "$scene" 1 "$r"; fi
    done
    # same seed + spp must give the same image whatever the thread count
    for t in $THREADS; do
        a=$OUTDIR/${name}_t1.xyz b=$OUTDIR/${name}_t$t.xyz
        if [[ $t != 1 && -f $a && -f $b ]]; then
            if cmp -s "$a" "$b"; then echo "  image identical for 1 and $t threads: OK"
            else echo "  WARNING: image differs between 1 and $t threads"; fi
        fi
    done
done

# ---------------------------------------------------------------- summary
{
    echo "# $(head -n 1 "$OUTDIR/info.txt")   commit $commit   spp=$SPP seed=$SEED"
    # rows sorted by scene, threads, time, so each (scene, threads) group arrives in time order
    # (plain POSIX awk: no gawk needed)
    tail -n +2 "$csv" | sort -t, -k1,1 -k2,2n -k4,4g | awk -F, '
        function flush() {
            if (n == 0) return
            med = (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
            printf "%-12s %7s %5d %12.4f %12.4f %12.4f\n", s, t, n, med, a[1], a[n]
            if (t == 1) one[s] = med
            if (t + 0 > maxt[s] + 0) { maxt[s] = t; top[s] = med }
            if (!(s in seen)) { seen[s] = 1; order[++ns] = s }
            n = 0
        }
        BEGIN { printf "%-12s %7s %5s %12s %12s %12s\n", "scene", "threads", "runs", "median_s", "min_s", "max_s" }
        $1 != s || $2 != t { flush(); s = $1; t = $2 }
        { a[++n] = $4 }
        END {
            flush()
            print ""
            printf "%-12s %14s %14s %9s\n", "scene", "1-thread_s", "N-thread_s", "speedup"
            for (i = 1; i <= ns; i++) {
                x = order[i]
                if ((x in one) && maxt[x] > 1)
                    printf "%-12s %14.4f %14.4f %8.2fx  (N=%d)\n", x, one[x], top[x], one[x] / top[x], maxt[x]
            }
        }'
} > "$OUTDIR/summary.txt"
echo
cat "$OUTDIR/summary.txt"
echo
echo "results in $OUTDIR"
