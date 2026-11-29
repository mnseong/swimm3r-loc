#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
OUT="${1:-out_v20}"
POUT="${PAMIR_OUT:-out_pamir_v2}"
P="$D/.cache/wat3r"
[ -f "$P/weights_path.txt" ] && [ -d "$P/Wat3R/wat3r" ] || { echo "[wat3r] Wat3R is not set up: bash setup_wat3r.sh"; exit 1; }
mkdir -p "$D/.cache/torch" "$D/.cache/tmp"
export TORCH_HOME="$D/.cache/torch" TMPDIR="$D/.cache/tmp" HF_HOME="$P/hf" HF_HUB_OFFLINE=1
export WAT3R_ROOT="$P/Wat3R" WAT3R_WEIGHTS="$(tail -n 1 "$P/weights_path.txt")" PYTHONPATH="$P/pylib:$P/Wat3R:${PYTHONPATH:-}"
echo "[wat3r] localization with Wat3R on $(hostname): retrieval by its patch token descriptor, one Wat3R pass over the query and the 10 retrieved map frames, similarity of their predicted poses onto the map, batch 1"
for V in ${VIDEOS:-video1 video2 video3 video4}; do
  T=""
  [ "$V" = video1 ] || T="_$V"
  M="$OUT/wat3r${T}_hold12b3w5_moved/wat3r/map.npz"
  [ -f "$M" ] || { echo "[wat3r] $V: no Wat3R map at $M, first: bash fetch_maps.sh \"${OUT}__wat3r*\""; continue; }
  echo "[wat3r] $V start $(date +%T)"
  python tools/wat3r_baseline.py --scene "data/$V" --out "$OUT" --stage loc > "$OUT/log_wat3r_${V}_moved.txt" 2>&1
  rc=$?
  echo "[wat3r] $V exit $rc $(date +%T) | $(grep -a -E '^\[wat3r\] (localized|video|.*reference check)' "$OUT/log_wat3r_${V}_moved.txt" | tail -n 2 | tr -s ' ' | tr '\n' ';' | cut -c1-500)"
  [ $rc -eq 0 ] || echo "[wat3r] see $OUT/log_wat3r_${V}_moved.txt: $(grep -a -E 'Error|Traceback' "$OUT/log_wat3r_${V}_moved.txt" | tail -n 1 | cut -c1-200)"
done
if [ "${PAMIR:-1}" = 1 ]; then
  M="$POUT/wat3r_pamir_a_fixed_moved/wat3r/map.npz"
  if [ -f "$M" ]; then
    echo "[wat3r] pamir_a start $(date +%T)"
    python tools/wat3r_baseline.py --scene data/pamir_a --out "$POUT" --stage loc --fixed_split > "$POUT/log_wat3r_pamir_a.txt" 2>&1
    rc=$?
    echo "[wat3r] pamir_a exit $rc $(date +%T) | $(grep -a -E '^\[wat3r\] (localized|pamir_a)' "$POUT/log_wat3r_pamir_a.txt" | tail -n 2 | tr -s ' ' | tr '\n' ';' | cut -c1-500)"
    [ $rc -eq 0 ] || echo "[wat3r] see $POUT/log_wat3r_pamir_a.txt: $(grep -a -E 'Error|Traceback' "$POUT/log_wat3r_pamir_a.txt" | tail -n 1 | cut -c1-200)"
  else
    echo "[wat3r] pamir_a: no Wat3R map at $M, first: bash fetch_maps.sh \"${POUT}__wat3r*\""
  fi
fi
MODELS="${MODELS:-v20 v20post splatt3r wat3r}" python tools/paper_table.py "$OUT" moved
