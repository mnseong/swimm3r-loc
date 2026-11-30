#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
OUT="${1:-out_pamir}"
SC="${PAMIR_SCENE:-data/pamir_a}"
[ -f "$SC/ref.json" ] && [ -f "$SC/train_files.txt" ] && [ -f "$SC/split.json" ] || { echo "$SC is not a complete scene (ref.json, train_files.txt, split.json)"; exit 1; }
mkdir -p "$OUT"
N="$(basename "$SC")"
for M in ${RUN_MODELS:-${OURS:-v27} splatt3r_ft splatt3r}; do
  echo "[pamir] $M start $(date +%T)"
  SCENE="$SC" HOLD=0 EVERY=0 FIXED_SPLIT=1 HOLD_MAP=moved REF="$SC/ref.json" REF_LOCAL="${REF_LOCAL:-10}" WIN="${WIN:-10}" TRT="${TRT:-1}" \
    bash run.sh "$M" "$OUT" --gscpe --gscpe_no_ablation --gscpe_rows "${ROWS:-paper}" "${@:2}" > "$OUT/log_${M}_${N}.txt" 2>&1
  rc=$?
  echo "[pamir] $M exit $rc $(date +%T) | $(grep -a -E 'one denominator|reference check on held out|query by query|\[gscpe\] queries' "$OUT/log_${M}_${N}.txt" | cut -c1-200 | tr '\n' ' ')"
  [ $rc -eq 0 ] || echo "[pamir] see $OUT/log_${M}_${N}.txt: $(grep -a -E 'Error|Traceback' "$OUT/log_${M}_${N}.txt" | tail -n 1 | cut -c1-200)"
done
python tools/split_scores.py $(for M in ${OURS:-v27} splatt3r_ft splatt3r; do [ -f "$OUT/${M}_${N}_fixed_moved/loc/scores.json" ] && echo "$OUT/${M}_${N}_fixed_moved/loc/scores.json"; done) > "$OUT/pamir_split_scores.txt"
echo "[pamir] scores by session: $OUT/pamir_split_scores.txt"
MODELS="${MODELS:-${OURS:-v27} v20post splatt3r wat3r}" python tools/final_table.py --pamir "$OUT"
