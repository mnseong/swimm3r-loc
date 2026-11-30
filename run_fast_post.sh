#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
MODELS="${RUN_MODELS:-v27post s3rws}"
VIDEOS="${VIDEOS:-video1 video2 video3 video4}"
outdir() { case "$1" in v27post) echo out_v27 ;; s3rws) echo out_s3rws ;; *) echo "out_$1" ;; esac; }
tagof() { [ "$1" = video1 ] && echo "" || echo "_$1"; }
for M in $MODELS; do
  O=$(outdir "$M")
  for V in $VIDEOS; do
    MP="$O/map_${M}$(tagof "$V")_hold12b3w5"
    [ -f "$MP/mapping_seconds" ] || bash fetch_maps.sh "$(basename "$O")__$(basename "$MP")" || echo "[fast] $M $V: the map $MP could not be fetched"
  done
done
for V in $VIDEOS; do
  for M in $MODELS; do
    O=$(outdir "$M")
    MP="$O/map_${M}$(tagof "$V")_hold12b3w5"
    [ -f "data/$V/ref.json" ] || { echo "[fast] no data/$V/ref.json, $V skipped"; continue; }
    [ -f "$MP/mapping_seconds" ] || { echo "[fast] $M $V: no map at $MP, skipped"; continue; }
    LG="$O/log_${M}_${V}_fast.txt"
    echo "[fast] $M $V start $(date +%T)"
    SCENE="data/$V" HOLD=12 BLOCK=3 HOLD_MAP=moved REF="data/$V/ref.json" REF_LOCAL="${REF_LOCAL:-10}" TRT="${TRT:-1}" \
      bash run.sh "$M" "$O" --gscpe --gscpe_no_ablation --gscpe_rows fast > "$LG" 2>&1
    rc=$?
    echo "[fast] $M $V exit $rc $(date +%T) | $(grep -a -E '^ +fast \+ check' "$LG" | tail -n 1 | tr -s ' ' | cut -c1-200)"
    [ $rc -eq 0 ] || echo "[fast] see $LG: $(grep -a -E 'Error|Traceback' "$LG" | tail -n 1 | cut -c1-200)"
  done
done
python tools/fast_table.py $MODELS
