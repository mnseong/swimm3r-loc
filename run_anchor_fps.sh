#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
VIDEOS="${VIDEOS:-video1 video2 video3 video4}"
METHODS="${RUN_METHODS:-swimm3r splatt3r_ws 3rgs_ws}"
tagof() { [ "$1" = video1 ] && echo "" || echo "_$1"; }
export TRT_MODES="${TRT_MODES:-fp16,fp32}"
echo "[anchor] TensorRT precision for every map: the first of $TRT_MODES whose tokens match PyTorch (the same rule for all methods)"
python tools/integrity.py tree --fix || { echo "[anchor] the code of this clone differs from its commit, stopped"; exit 1; }
python tools/integrity.py hf || { echo "[anchor] the Hugging Face cache holds blobs that differ from their names, stopped"; exit 1; }
STEMS="assets_v27 overrides_anchor"
for V in $VIDEOS; do
  for B in "out_v27 v27post" "out_s3rws s3rws"; do
    set -- $B
    STEMS="$STEMS $1__map_$2$(tagof "$V")_hold12b3w5"
  done
done
python tools/integrity.py maps $STEMS || { echo "[anchor] some maps could not be fetched and checked, stopped"; exit 1; }
for V in $VIDEOS; do
  [ -f "data/$V/ref.json" ] || { echo "[anchor] no data/$V/ref.json, $V skipped"; continue; }
  for K in $METHODS; do
    case "$K" in
      swimm3r) M=v27post; O=out_v27; OVD=lbtopa; CK="ckpt/joint_s3r_v27 ckpt/head_s3r_v27"; ENVS=(POSTHOC_MAP="overrides/lbtopa/$V/map_trained.npz" POSTHOC_FIELD="overrides/lbtopa/$V/medium_field_trained.pt" OUT_TAG=anchor) ;;
      splatt3r_ws) M=s3rws; O=out_s3rws; OVD=s3rff; CK="ckpt/splatt3r"; ENVS=(POSTHOC_MAP="overrides/s3rff/$V/map_trained.npz" POSTHOC_WS_MEDIUM="overrides/s3rff/$V/ws_medium.npz" OUT_TAG=anchor_s3rff) ;;
      3rgs_ws) M=s3rws; O=out_s3rws; OVD=r3ws; CK="ckpt/splatt3r"; ENVS=(POSTHOC_MAP="overrides/r3ws/$V/map_trained.npz" POSTHOC_WS_MEDIUM="overrides/r3ws/$V/ws_medium.npz" MAP_POSES="overrides/r3ws/$V/poses.json" OUT_TAG=anchor_r3ws) ;;
      *) echo "[anchor] unknown method $K"; continue ;;
    esac
    LG="$O/log_${K}_${V}_anchor.txt"
    MPATH="$O/map_${M}$(tagof "$V")_hold12b3w5"
    python tools/integrity.py files "$MPATH/scene_lite.npz" "$MPATH/mapping_seconds" "$MPATH/posthoc" "overrides/$OVD/$V" $CK "data/$V" \
      || { echo "[anchor] $K $V: map files still differ from the dataset after a new fetch, skipped"; continue; }
    echo "[anchor] $K $V start $(date +%T)"
    env "${ENVS[@]}" SCENE="data/$V" HOLD=12 BLOCK=3 HOLD_MAP=moved REF="data/$V/ref.json" REF_LOCAL="${REF_LOCAL:-10}" TRT="${TRT:-1}" \
      bash run.sh "$M" "$O" --gscpe --gscpe_no_ablation --gscpe_rows anchors > "$LG" 2>&1
    rc=$?
    echo "[anchor] $K $V exit $rc $(date +%T) | $(grep -a -E '^ +anchors, PnP only' "$LG" | tail -n 2 | tr -s ' ' | tr '\n' ' ' | cut -c1-260)"
    [ $rc -eq 0 ] || echo "[anchor] see $LG: $(grep -a -E 'Error|Traceback' "$LG" | tail -n 1 | cut -c1-200)"
  done
done
python tools/anchor_table.py $METHODS
