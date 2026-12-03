#!/bin/bash
# Reference images for CPU baseline 2.0: every scene at REF_SPP with two seeds (their average is
# the 2 x REF_SPP reference). Run from the project root after building.
set -uo pipefail

BIN=${BIN:-./bin/pathTracing}
REF_SPP=${REF_SPP:-4096}
SEEDS=${SEEDS:-"999"}
THREADS=${THREADS:-30}
OUTDIR=${OUTDIR:-references}
SCENES=${SCENES:-"01 diffuse scattering example geometry mac_desktop"}   # cheapest first

mkdir -p "$OUTDIR"
cp "$0" "$OUTDIR/makeRefs.sh"
{
    echo "date:        $(date -Iseconds)"
    echo "host:        $(hostname)"
    echo "git commit:  $(git rev-parse HEAD) ($(git branch --show-current))"
    if [[ -n $(git status --porcelain --untracked-files=no) ]]; then echo "git dirty:   YES"; else echo "git dirty:   no"; fi
    echo "binary:      $BIN  sha256=$(sha256sum "$BIN" | cut -c1-16)"
    echo "settings:    REF_SPP=$REF_SPP SEEDS=\"$SEEDS\" THREADS=$THREADS"
    echo "scenes:      $SCENES"
} > "$OUTDIR/info.txt"
cat "$OUTDIR/info.txt"

for s in $SCENES; do
    for seed in $SEEDS; do
        out=$OUTDIR/${s}_s${seed}
        echo "== $s seed=$seed start $(date +%T)"
        line=$("$BIN" --bench --scene "scenes/$s.txt" --spp "$REF_SPP" --threads "$THREADS" \
            --seed "$seed" --out "$out.txt" --out-xyz "$out.xyz" 2>&1 | grep '^BENCH')
        if [[ -z $line ]]; then echo "  FAIL: $s seed=$seed" >&2; continue; fi
        echo "$s seed=$seed $line" | tee -a "$OUTDIR/runs.txt"
    done
done
( cd "$OUTDIR" && sha256sum *.xyz > sha256.txt )
echo "done. $(date +%T)"
