#!/usr/bin/env bash
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D"
SG=.cache/splitgs/SplitGS-Loc
COMMIT=5f1a2a71e6937589d2401a0825a3bcf0d32098f7
CONDA="${CONDA_EXE:-conda}"
mkdir -p out_splitgs
export INTEGRITY_WARM=1
export MAPS_NO_XET=1
echo "[splitgs] this SD card returns different bytes once a file leaves the page cache, so files are checked as the run reads them (page cache kept), every input is checked again by sha256 inside the run, and every pose is compared with the Ada run"
echo "[splitgs] SplitGS-Loc on this device exactly as the RTX 6000 Ada run of the relocalization table (same landmarks, queries, settings and timing)"
python tools/integrity.py tree --fix || { echo "[splitgs] the code of this clone differs from its commit, stopped"; exit 1; }
RT="$D/.cache/splitgs/rt"
[ -f "$RT/lib/libstdc++.so.6" ] && export LD_PRELOAD="$RT/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
if ! python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('poselib') else 1)"; then
  [ -n "${CONDA_PREFIX:-}" ] || { echo "[splitgs] activate the swimm3r environment first (conda activate swimm3r)"; exit 1; }
  echo "[splitgs] installing poselib 2.0.4 (conda-forge build for Python 3.10 on aarch64) into $CONDA_PREFIX only, without changing other packages"
  "$CONDA" install -y -q -p "$CONDA_PREFIX" -c conda-forge --no-deps "poselib=2.0.4=py310he30c3ed_2" || { echo "[splitgs] poselib could not be installed, stopped"; exit 1; }
fi
PERR="$(python -c "import poselib" 2>&1 || true)"
if [ -n "$PERR" ] && [ "${PERR#*GLIBCXX}" != "$PERR" ]; then
  if [ ! -f "$RT/lib/libstdc++.so.6" ]; then
    echo "[splitgs] poselib needs a newer C++ runtime than the system one: conda-forge libstdcxx and libgcc go into $RT (this folder only, the environment is left as it is) and are preloaded for this run only"
    "$CONDA" create -y -q -p "$RT" -c conda-forge --no-deps "libstdcxx>=13" "libgcc>=13" || { echo "[splitgs] the C++ runtime could not be fetched, stopped"; exit 1; }
  fi
  export LD_PRELOAD="$RT/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi
[ -n "${LD_PRELOAD:-}" ] && echo "[splitgs] preloaded for this run: $LD_PRELOAD"
python -c "import poselib, cv2, yaml, matplotlib, torchvision, torch; assert torch.cuda.is_available(); print('[splitgs] modules ok, poselib', getattr(poselib, '__version__', '?'), 'torch', torch.__version__, torch.cuda.get_device_name(0))" \
  || { echo "[splitgs] a module above does not load in this environment, stopped"; exit 1; }
if [ ! -d "$SG/.git" ]; then
  mkdir -p "$(dirname "$SG")"
  git clone -q https://github.com/misoleekr/SplitGS-Loc.git "$SG" || { echo "[splitgs] the SplitGS-Loc repository could not be cloned, stopped"; exit 1; }
fi
git -C "$SG" checkout -q "$COMMIT" || { echo "[splitgs] commit $COMMIT is not in $SG, stopped"; exit 1; }
python tools/integrity.py tree --fix --repo "$SG" || { echo "[splitgs] the SplitGS-Loc clone differs from its commit, stopped"; exit 1; }
python tools/integrity.py maps splitgs_orin || { echo "[splitgs] the SplitGS-Loc data could not be fetched and checked, stopped"; exit 1; }
for N in $(python tools/splitgs_orin.py --list); do
  python tools/integrity.py files "splitgs_orin/landmarks/$N.npz" splitgs_orin/manifest.json splitgs_orin/superpoint_v1.pth \
    || { echo "[splitgs] $N: files still differ from the dataset after a new fetch, skipped"; continue; }
  echo "[splitgs] $N start $(date +%T)"
  python tools/splitgs_orin.py --run "$N" > "out_splitgs/$N.log" 2>&1
  echo "[splitgs] $N exit $? $(date +%T) | $(grep -a -E 'done|stopped|Error' "out_splitgs/$N.log" | tail -n 1 | cut -c1-200)"
done
python tools/splitgs_orin.py --table
