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
python tools/integrity.py maps "$PAT"
