#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
P="$D/.cache/hloc"
HLOC_COMMIT="${HLOC_COMMIT:-c13273bd0ecc2917a35910fd843712a1c6243193}"
LG_COMMIT="${LG_COMMIT:-5a650c444718caffc2669dc0094cde908f42dd73}"
mkdir -p "$P/pylib" "$D/.cache/torch" "$D/.cache/tmp"
export TORCH_HOME="$D/.cache/torch" TMPDIR="$D/.cache/tmp"
echo "[setup] hloc for run_hloc.sh, everything below $P, the python environment itself stays untouched ($(command -v python))"
python - <<'PY' || exit 1
import importlib.util
missing = [m for m in ("torch", "torchvision", "cv2", "numpy", "scipy", "PIL", "tqdm", "packaging") if importlib.util.find_spec(m) is None]
if missing:
    print("[setup] missing in this environment: %s. torch and torchvision must be the Jetson builds (https://pypi.jetson-ai-lab.io/jp6/cu126),"
          " install nothing from PyPI that would replace them" % ", ".join(missing))
    raise SystemExit(1)
import torch, torchvision
print("[setup] torch %s (cuda %s), torchvision %s" % (torch.__version__, torch.cuda.is_available(), torchvision.__version__))
PY
TV="$(python -c 'import torch; print(torch.__version__)')"
if [ ! -d "$P/Hierarchical-Localization/.git" ]; then
  git clone -q https://github.com/cvg/Hierarchical-Localization "$P/Hierarchical-Localization"
fi
git -C "$P/Hierarchical-Localization" fetch -q origin
git -C "$P/Hierarchical-Localization" checkout -q "$HLOC_COMMIT"
git -C "$P/Hierarchical-Localization" submodule update -q --init third_party/SuperGluePretrainedNetwork
if [ ! -d "$P/LightGlue/.git" ]; then
  git clone -q https://github.com/cvg/LightGlue "$P/LightGlue"
fi
git -C "$P/LightGlue" fetch -q origin
git -C "$P/LightGlue" checkout -q "$LG_COMMIT"
export PYTHONPATH="$P/pylib:$P/Hierarchical-Localization:$P/LightGlue:${PYTHONPATH:-}"
for m in h5py kornia_rs kornia; do
  if ! python -c "import $m" 2>/dev/null; then
    python -m pip install -q --no-deps --target "$P/pylib" "$m"
    echo "[setup] $m installed into $P/pylib"
  fi
done
python - <<'PY'
import sys
import torch
sys.path.insert(0, "tools")
import hloc_baseline as H
H.colmap_stub()
from hloc import extract_features, extractors, match_features, matchers
from hloc.utils.base_model import dynamic_load
for conf in (extract_features.confs["superpoint_max"]["model"], extract_features.confs["netvlad"]["model"]):
    dynamic_load(extractors, conf["name"])(conf)
dynamic_load(matchers, "lightglue")(match_features.confs["superpoint+lightglue"]["model"])
import h5py, kornia, lightglue
print("[setup] hloc, LightGlue, NetVLAD and SuperPoint weights ready (h5py %s, kornia %s, torch %s, cuda %s)" % (
    h5py.__version__, kornia.__version__, torch.__version__, torch.cuda.is_available()))
PY
[ "$(python -c 'import torch; print(torch.__version__)')" = "$TV" ] || { echo "[setup] torch changed, stop and report"; exit 1; }
echo "[setup] done: bash fetch_maps.sh \"out_v20__hloc*\", then bash run_hloc.sh out_v20"
