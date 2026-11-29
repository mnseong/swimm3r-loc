#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
OUT="${1:-out}"
mkdir -p "$OUT" "$D/.cache/torch" "$D/.cache/tmp" "$D/.cache/nv"
export TORCH_HOME="$D/.cache/torch" TMPDIR="$D/.cache/tmp" CUDA_CACHE_PATH="$D/.cache/nv"
P="$D/.cache/hloc"
[ -d "$P/Hierarchical-Localization" ] && export PYTHONPATH="$P/pylib:$P/Hierarchical-Localization:$P/LightGlue:${PYTHONPATH:-}"
if [ -z "${STAGE:-}" ]; then
  if python -c "import pycolmap" 2>/dev/null; then STAGE=all; else STAGE=loc; fi
fi
case "$STAGE" in all|map|loc) ;; *) echo "[hloc] STAGE must be all, map or loc"; exit 1 ;; esac
if [ "$STAGE" = loc ]; then
  CHECK="import sys; sys.path.insert(0, 'tools'); import hloc_baseline as H; H.colmap_stub(); import hloc.extract_features, hloc.extractors.superpoint, lightglue, h5py, kornia, cv2"
else
  CHECK="import hloc.extract_features, hloc.extractors.superpoint, pycolmap, lightglue, h5py"
fi
if ! python -c "$CHECK" 2>/dev/null; then
  echo "[hloc] hloc, LightGlue, h5py or kornia is missing: bash setup_hloc.sh (installs below .cache/hloc only, the environment and its torch stay as they are)"
  exit 1
fi
echo "[hloc] stage $STAGE on $(hostname): $([ "$STAGE" = loc ] && echo "localization of the exported hloc maps, batch 1, PnP with OpenCV" || echo "hloc SfM map and localization with pycolmap")"
for V in ${VIDEOS:-video1 video2 video3 video4}; do
  T=""
  [ "$V" = video1 ] || T="_$V"
  if [ "$STAGE" = loc ] && [ ! -f "$OUT/hloc${T}_hold12b3w5_moved/hloc/map_export.npz" ]; then
    echo "[hloc] $V: no exported hloc map in $OUT/hloc${T}_hold12b3w5_moved/hloc, first: bash fetch_maps.sh \"${OUT}__hloc*\""
    continue
  fi
  echo "[hloc] $V start $(date +%T)"
  python tools/hloc_baseline.py --scene "data/$V" --out "$OUT" --stage "$STAGE" "${@:2}" > "$OUT/log_hloc_${V}_moved.txt" 2>&1
  rc=$?
  echo "[hloc] $V exit $rc $(date +%T) | $(grep -a -E '^\[hloc\] (map|export|localized|video)' "$OUT/log_hloc_${V}_moved.txt" | tail -n 3 | tr -s ' ' | tr '\n' ';' | cut -c1-500)"
  [ $rc -eq 0 ] || echo "[hloc] see $OUT/log_hloc_${V}_moved.txt: $(grep -a -E 'Error|Traceback' "$OUT/log_hloc_${V}_moved.txt" | tail -n 1 | cut -c1-200)"
done
[ "$STAGE" = map ] || MODELS="${MODELS:-${OURS:-v20} splatt3r_v20map splatt3r_ft splatt3r hloc}" python tools/paper_table.py "$OUT" moved
