#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
P="$D/.cache/wat3r"
WAT3R_COMMIT="${WAT3R_COMMIT:-e81380d}"
mkdir -p "$P/pylib" "$P/hf"
echo "[setup] Wat3R for run_wat3r.sh, everything below $P, the python environment itself stays untouched ($(command -v python))"
python - <<'PY' || exit 1
import importlib.util
missing = [m for m in ("torch", "torchvision", "numpy", "PIL") if importlib.util.find_spec(m) is None]
if missing:
    print("[setup] missing in this environment: %s. torch and torchvision must be the Jetson builds (https://pypi.jetson-ai-lab.io/jp6/cu126),"
          " install nothing from PyPI that would replace them" % ", ".join(missing))
    raise SystemExit(1)
import torch, torchvision
print("[setup] torch %s (cuda %s), torchvision %s" % (torch.__version__, torch.cuda.is_available(), torchvision.__version__))
PY
if [ ! -d "$P/Wat3R/.git" ]; then
  git clone -q https://github.com/LSXI7/Wat3R "$P/Wat3R"
fi
git -C "$P/Wat3R" fetch -q origin
git -C "$P/Wat3R" checkout -q "$WAT3R_COMMIT"
echo "[setup] Wat3R code $(git -C "$P/Wat3R" log --oneline -1 | cut -c1-60)"
export PYTHONPATH="$P/pylib:$P/Wat3R:${PYTHONPATH:-}"
for m in einops safetensors huggingface_hub; do
  if ! python -c "import $m" 2>/dev/null; then
    python -m pip install -q --no-deps --target "$P/pylib" "$m"
    echo "[setup] $m installed into $P/pylib"
  fi
done
HF_HOME="$P/hf" python - "$P" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download("lsxi77777/Wat3R", allow_patterns=["config.json", "model.safetensors", "README.md"])
open(os.path.join(sys.argv[1], "weights_path.txt"), "w").write(p + "\n")
size = sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))
print("[setup] Wat3R weights in %s (%.1f GB)" % (p, size / 1e9))
PY
python -c "import sys; sys.path.insert(0, 'tools'); import wat3r_baseline as W; W.wat3r_paths(); from wat3r.models.wat3r import Wat3R; from wat3r.utils.load_fn import load_and_preprocess_images; print('[setup] imports ok')"
echo "[setup] done. Next: bash fetch_maps.sh \"out_v20__wat3r*\" && bash fetch_maps.sh \"out_pamir_v2__wat3r*\" && bash run_wat3r.sh"
