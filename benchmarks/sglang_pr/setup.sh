#!/usr/bin/env bash
# A fresh env with sglang's peek-lpm branch (sgl-project/sglang#54988) and
# peek-kv. Use a clean env: scripts/install_peek_sglang.sh's peek_sglang.pth
# monkey-patches sglang and would confound the native policy.
#
#   bash benchmarks/sglang_pr/setup.sh                 # peek-kv from PyPI
#   PEEK_KV=local bash benchmarks/sglang_pr/setup.sh   # build it from this repo (needs cargo)
#   conda activate "$ENV_DIR"
set -euo pipefail
WS="${WS:-/workspace}"
ENV_DIR="${ENV_DIR:-$WS/peek-env-sglmain}"
SGL="${SGL:-$WS/sglang-pending-tree}"
SGL_BRANCH="${SGL_BRANCH:-peek-lpm}"
PEEK="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

source "${CONDA_SH:-$WS/miniconda3/etc/profile.d/conda.sh}"
[[ -d "$ENV_DIR" ]] || conda create -y -p "$ENV_DIR" python=3.12
conda activate "$ENV_DIR"

if [[ ! -d "$SGL/.git" ]]; then
  git clone -b "$SGL_BRANCH" https://github.com/xiexbing/sglang.git "$SGL"
  git -C "$SGL" remote add upstream https://github.com/sgl-project/sglang.git
fi
git -C "$SGL" fetch -q origin "$SGL_BRANCH"
git -C "$SGL" checkout -q "$SGL_BRANCH"
git -C "$SGL" merge -q --ff-only "origin/$SGL_BRANCH"

pip install pytest
if [[ "${PEEK_KV:-pypi}" == local ]]; then
  pip install -e "$SGL/python" maturin
  export PATH="$HOME/.cargo/bin:$PATH"
  (cd "$PEEK/packaging/peek-kv" && maturin develop --release)
else
  pip install -e "$SGL/python[peek]"
fi

if ls "$(python -c 'import site; print(site.getsitepackages()[0])')"/peek_sglang.pth >/dev/null 2>&1; then
  echo "ERROR: peek_sglang.pth found in this env; remove it (it monkey-patches sglang)." >&2
  exit 1
fi

python - <<'PY'
from peek_kv import CacheMirror, PendingTree
from sglang.srt.managers import pending_tree
import sglang
assert hasattr(PendingTree(), "compute_main_hits_mirror")
print("ok: sglang", sglang.__version__, "| peek-kv present")
PY
echo "sglang @ $(git -C "$SGL" rev-parse --short HEAD) ($SGL_BRANCH)"
