#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
OUT="${1:-out}"
mkdir -p "$OUT"
if ! python -c "import hloc, pycolmap, lightglue, h5py" 2>/dev/null; then
  echo "[hloc] hloc, pycolmap, lightglue or h5py is missing in this environment. Install into the swimm3r environment only, keeping its torch:"
  echo "  pip install pycolmap h5py kornia gdown plotly"
  echo "  pip install --no-deps git+https://github.com/cvg/LightGlue git+https://github.com/cvg/Hierarchical-Localization"
  exit 1
fi
mkdir -p "$D/.cache/torch" "$D/.cache/tmp" "$D/.cache/nv"
export TORCH_HOME="$D/.cache/torch" TMPDIR="$D/.cache/tmp" CUDA_CACHE_PATH="$D/.cache/nv"
for V in ${VIDEOS:-video1 video2 video3 video4}; do
  echo "[hloc] $V start $(date +%T)"
  python tools/hloc_baseline.py --scene "data/$V" --out "$OUT" "${@:2}" > "$OUT/log_hloc_${V}_moved.txt" 2>&1
  rc=$?
  echo "[hloc] $V exit $rc $(date +%T) | $(grep -a -E '^\[hloc\] (map|localized|video)' "$OUT/log_hloc_${V}_moved.txt" | tail -n 3 | tr -s ' ' | tr '\n' ';' | cut -c1-400)"
  [ $rc -eq 0 ] || echo "[hloc] see $OUT/log_hloc_${V}_moved.txt: $(grep -a -E 'Error|Traceback' "$OUT/log_hloc_${V}_moved.txt" | tail -n 1 | cut -c1-200)"
done
MODELS="${MODELS:-${OURS:-v20} splatt3r_ft splatt3r hloc}" python tools/paper_table.py "$OUT" moved
