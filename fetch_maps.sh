#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
REPO="${MAPS_REPO:-mskweon/swimm3r-loc-maps}"
export HF_HOME="${HF_HOME:-$D/.cache/hf}"
PAT="${1:-*}"
python -c "import huggingface_hub" 2>/dev/null || { echo "python -m pip install huggingface_hub first (swimm3r environment only)"; exit 1; }
[ -f "$HF_HOME/token" ] || { echo "no token in $HF_HOME: HF_HOME=$HF_HOME python -c \"from huggingface_hub import login; login()\" with a read token"; exit 1; }
mkdir -p .cache/maps
python - "$REPO" "$PAT" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, pat = sys.argv[1], sys.argv[2]
p = snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=["maps/%s.tar" % pat], local_dir=".cache/maps")
print("[maps] downloaded into", p)
PY
for t in .cache/maps/maps/*.tar; do
  [ -f "$t" ] || continue
  tar -xf "$t" && echo "[maps] $(basename "$t" .tar | sed 's#__#/#') ready" && rm -f "$t"
done
