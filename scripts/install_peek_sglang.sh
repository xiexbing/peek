#!/bin/bash
# Copyright 2026 Bing Xie
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Install peek + sglang 1.0.1 (CUDA 13; needs an NVIDIA driver >= ~580).
# The paper's evaluation ran on sglang 0.5.9: check out tag v0.1.0-sglang0.5.9
# for that setup (it also carries peek.offline's 0.5.9 source patches).
# Idempotent: re-running is safe. Each step skips if already satisfied.
#
# Usage:
#   bash scripts/install_peek_sglang.sh                    # peek + sglang + bench deps
#   SKIP_BENCH=1 bash scripts/install_peek_sglang.sh       # peek + sglang only
#
# Env knobs:
#   PY                 Python interpreter (default: python3 from PATH). If PY
#                      points at a venv python (i.e. <venv>/bin/python with
#                      <venv>/pyvenv.cfg present), VIRTUAL_ENV is auto-set so
#                      maturin can find the env without a prior `activate`.
#   CARGO_HOME         Where rustup installs (default: $HOME/.cargo)
#   SKIP_RUST=1        Don't try to install Rust -- assume cargo is on PATH
#   SKIP_BUILD=1       Skip the maturin build (already-built peek)
#   FORCE_BUILD=1      Rebuild even if `from peek import PendingTree` works
#                      (default: auto-skip when peek already imports cleanly)
#   SKIP_SGLANG=1      Don't install sglang (already installed)
#   SKIP_BENCH=1       Don't install bench deps
#   SKIP_LIBNUMA=1     Don't apt-install libnuma-dev (already present)
#   SGLANG_VERSION     Override pinned sglang version (default 1.0.1). peek's
#                      online hook targets 1.0.1's scheduler/UnifiedRadixCache.
#   SKIP_CUDA13=1      Don't install the env-local CUDA 13 toolkit wheels
#   NVCC_VER           Pinned cu13 nvcc/nvvm/crt wheel version (default 13.2.86)
#   LOCK_FILE          pip constraints for sglang's dependency set (default
#                      scripts/requirements-sglang-1.0.1-cu13.lock; empty = none)
#
# Engine-coexistence note: sglang and vllm pin incompatible torch versions
# and CANNOT share one Python env. Use install_peek_vllm.sh in a separate
# env if you also need vllm.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${PY:-python3}"
CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
SKIP_RUST="${SKIP_RUST:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_SGLANG="${SKIP_SGLANG:-0}"
SKIP_BENCH="${SKIP_BENCH:-0}"
SKIP_LIBNUMA="${SKIP_LIBNUMA:-0}"
SGLANG_VERSION="${SGLANG_VERSION:-1.0.1}"
NVCC_VER="${NVCC_VER:-13.2.86}"
LOCK_FILE="${LOCK_FILE-$REPO_ROOT/scripts/requirements-sglang-1.0.1-cu13.lock}"

echo "[peek+sglang] repo=$REPO_ROOT"
echo "[peek+sglang] python=$($PY --version 2>&1)  ($(command -v "$PY"))"

# Auto-derive VIRTUAL_ENV from $PY when the user pointed PY at a venv
# python but didn't `source <venv>/bin/activate`. maturin requires
# VIRTUAL_ENV (or CONDA_PREFIX) to be set; this lets the PY=... knob
# work standalone.
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
  PY_BIN="$(command -v "$PY" 2>/dev/null || true)"
  if [[ -n "$PY_BIN" ]]; then
    PY_VENV_GUESS="$(dirname "$(dirname "$PY_BIN")")"
    if [[ -f "$PY_VENV_GUESS/pyvenv.cfg" ]]; then
      export VIRTUAL_ENV="$PY_VENV_GUESS"
      export PATH="$PY_VENV_GUESS/bin:$PATH"
      echo "[peek+sglang] auto-activated venv at $VIRTUAL_ENV (derived from PY)"
    fi
  fi
fi

# ---------- 0. libnuma (sglang/torch runtime requirement) ----------------
# sglang's torch build links libnuma; without it the engine fails to import.
if [[ "$SKIP_LIBNUMA" != "1" ]]; then
  if ! ldconfig -p 2>/dev/null | grep -q libnuma; then
    if command -v apt-get >/dev/null 2>&1; then
      echo "[peek+sglang] installing libnuma-dev (apt)"
      apt-get update -qq && apt-get install -y libnuma-dev
    else
      echo "[peek+sglang] WARNING: libnuma not found and apt-get unavailable. " \
           "Install libnuma-dev (or your distro's equivalent) before importing sglang." >&2
    fi
  fi
fi

# ---------- 0b. ninja (sglang JIT-kernel build tool) ---------------------
# sglang JIT-compiles CUDA kernels (e.g. rope via tvm_ffi) at server startup
# and shells out to `ninja`; without it the scheduler subprocess dies with
# `FileNotFoundError: 'ninja'`. Install system-wide (apt) rather than into the
# venv so it lands on PATH for the spawned scheduler process, not just the
# launching shell. Falls back to `pip install ninja` if apt is unavailable.
if [[ "${SKIP_NINJA:-0}" != "1" ]]; then
  if ! command -v ninja >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
      echo "[peek+sglang] installing ninja-build (apt)"
      apt-get update -qq && apt-get install -y ninja-build
    else
      echo "[peek+sglang] apt-get unavailable; installing ninja via pip"
      "$PY" -m pip install --quiet ninja
    fi
  fi
  echo "[peek+sglang] ninja: $(command -v ninja || echo 'NOT FOUND')"
fi

# ---------- 1. Rust toolchain (cargo) ------------------------------------
if [[ "$SKIP_RUST" != "1" ]]; then
  if ! command -v cargo >/dev/null 2>&1; then
    if [[ -x "$CARGO_HOME/bin/cargo" ]]; then
      echo "[peek+sglang] cargo found at $CARGO_HOME/bin/cargo (sourcing env)"
      # shellcheck disable=SC1090
      . "$CARGO_HOME/env"
    else
      echo "[peek+sglang] installing Rust via rustup (minimal profile)"
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain stable --profile minimal
      # shellcheck disable=SC1090
      . "$CARGO_HOME/env"
    fi
  fi
  echo "[peek+sglang] cargo: $(cargo --version)"
fi

# ---------- 2. maturin (build backend) -----------------------------------
if ! "$PY" -m pip show maturin >/dev/null 2>&1; then
  echo "[peek+sglang] installing maturin"
  "$PY" -m pip install --quiet maturin
fi
echo "[peek+sglang] maturin: $("$PY" -m maturin --version 2>&1 || maturin --version)"

# ---------- 3. Build + install peek (Rust + Python wheel) ----------------
SKIP_BUILD_AUTO=0
if [[ "$SKIP_BUILD" != "1" && "${FORCE_BUILD:-0}" != "1" ]]; then
  # min_cluster_depth is the newest native argument: an older build lacks it and must be rebuilt.
  if "$PY" -c "from peek._core import PendingTree; PendingTree().all_cluster_info(min_depth=0)" 2>/dev/null; then
    echo "[peek+sglang] peek already built and importable; skipping maturin (FORCE_BUILD=1 to rebuild)"
    SKIP_BUILD_AUTO=1
  fi
fi
if [[ "$SKIP_BUILD" != "1" && "$SKIP_BUILD_AUTO" != "1" ]]; then
  echo "[peek+sglang] building peek native module via 'maturin develop --release'"
  ( cd "$REPO_ROOT" && "$PY" -m maturin develop --release )
fi

if "$PY" -c "import peek; from peek import PendingTree; PendingTree()" 2>/dev/null; then
  echo "[peek+sglang] peek import OK"
else
  echo "[peek+sglang] ERROR: peek failed to import after build" >&2
  exit 1
fi

# ---------- 4. CUDA 13 toolkit (env-local) + sglang engine ----------------
# sglang 1.0.1 ships torch 2.15 / CUDA 13 wheels and JIT-compiles kernels at
# server start (tvm_ffi -> nvcc). Install the cu13 toolkit as wheels inside the
# env so nvcc is 13.x regardless of the box's system CUDA; nvidia-cuda-cccl is
# required (cuda_fp16.h pulls <nv/target> from the CCCL headers).
if [[ "$SKIP_SGLANG" != "1" ]]; then
  DRV_CUDA="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]*\).*/\1/p' | head -1)"
  if [[ "${DRV_CUDA%%.*}" -lt 13 ]] 2>/dev/null; then
    echo "[peek+sglang] ERROR: sglang $SGLANG_VERSION needs a CUDA 13 driver (>= ~580); this box reports CUDA ${DRV_CUDA:-unknown}." >&2
    exit 1
  fi
  PIP=("$PY" -m pip install --quiet)
  command -v uv >/dev/null 2>&1 && PIP=(uv pip install --python "$PY" --prerelease=allow)
  CU13_DIR="$("$PY" -c 'import site; print(site.getsitepackages()[0])')/nvidia/cu13"
  if [[ "${SKIP_CUDA13:-0}" != "1" ]]; then
    echo "[peek+sglang] installing CUDA 13 toolkit wheels (nvcc $NVCC_VER)"
    "${PIP[@]}" cuda-toolkit nvidia-cuda-runtime nvidia-cuda-nvrtc \
      "nvidia-cuda-nvcc==$NVCC_VER" "nvidia-nvvm==$NVCC_VER" \
      "nvidia-cuda-crt==$NVCC_VER" nvidia-cuda-cccl
    # The wheels ship a runtime layout (lib/, versioned libcudart.so.13 only);
    # sglang's JIT link step uses -L$CUDA_HOME/lib64 -lcudart.
    ln -sfn lib "$CU13_DIR/lib64"
    ln -sfn libcudart.so.13 "$CU13_DIR/lib/libcudart.so"
  fi
  if ! "$PY" -c "import sglang" 2>/dev/null; then
    echo "[peek+sglang] installing sglang[all]==$SGLANG_VERSION (large download -- be patient)"
    CONSTRAINT=()
    [[ -n "$LOCK_FILE" && -s "$LOCK_FILE" ]] && CONSTRAINT=(--constraint "$LOCK_FILE")
    "${PIP[@]}" "${CONSTRAINT[@]}" "sglang[all]==$SGLANG_VERSION"
  fi
  echo "[peek+sglang] sglang: $("$PY" -c 'import sglang; print(sglang.__version__)')"
  if "$PY" -c "import peek.online.engines.sglang.patch_hook" 2>/dev/null; then
    echo "[peek+sglang] peek.online.engines.sglang.patch_hook import OK"
  else
    echo "[peek+sglang] ERROR: peek.online.engines.sglang.patch_hook import failed" >&2
    exit 1
  fi
fi

# ---------- 5. bench/test deps -------------------------------------------
if [[ "$SKIP_BENCH" != "1" ]]; then
  if "$PY" -c "import aiohttp, transformers, datasets" 2>/dev/null; then
    echo "[peek+sglang] bench deps already present"
  else
    echo "[peek+sglang] installing bench deps (aiohttp, transformers, datasets)"
    "$PY" -m pip install --quiet aiohttp transformers datasets
    echo "[peek+sglang] bench deps installed"
  fi
fi

# ---------- 6. (optional) apply offline source-level patches -------------
if [[ "${APPLY_OFFLINE_PATCHES:-0}" == "1" ]]; then
  if [[ "$SGLANG_VERSION" != "0.5.9" ]]; then
    echo "[peek+sglang] ERROR: peek.offline's source patches target sglang 0.5.9 only;" \
         "use tag v0.1.0-sglang0.5.9 with SGLANG_VERSION=0.5.9." >&2
    exit 1
  fi
  echo "[peek+sglang] applying offline source-level patches to sglang"
  "$PY" -m peek.offline.install sglang
fi

echo
echo "[peek+sglang] done."
echo
echo "[peek+sglang] In every shell that launches sglang, put the env-local CUDA 13 first:"
echo "  CU13=\"\$(python -c 'import site; print(site.getsitepackages()[0])')/nvidia/cu13\""
echo "  export CUDA_HOME=\"\$CU13\" PATH=\"\$CU13/bin:\$PATH\" LD_LIBRARY_PATH=\"\$CU13/lib:\${LD_LIBRARY_PATH:-}\""
echo
echo "[peek+sglang] To run with PEEK ONLINE (cluster-LPM scheduler + queue-aware eviction):"
echo "  export PYTHONPATH=\"\$(pwd)/scripts/peek_sitecustomize:\${PYTHONPATH:-}\""
echo "  PEEK_ONLINE_SCHEDULER=1 PEEK_ONLINE_EVICTION=1 PEEK_ONLINE_CLPM=1 \\"
echo "  python -m sglang.launch_server \\"
echo "    --model <hf-id> \\"
echo "    --schedule-policy lpm \\"
echo "    --enable-cache-report"
echo "  # peek_sitecustomize on PYTHONPATH is REQUIRED -- it imports peek's"
echo "  # sglang patch_hook before sglang.launch_server runs. Without it, the"
echo "  # PEEK_ONLINE_* flags install but produce no behavior change."
echo
echo "  # peek pins sglang's Python radix-tree core (SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python):"
echo "  # only that core exposes the eviction hook and the structure peek mirrors."
echo
echo "[peek+sglang] PEEK OFFLINE (DFS reorder + queue-aware eviction) needs sglang 0.5.9:"
echo "  git checkout v0.1.0-sglang0.5.9 && SGLANG_VERSION=0.5.9 APPLY_OFFLINE_PATCHES=1 bash scripts/install_peek_sglang.sh"
echo "  python -m sglang.launch_server \\"
echo "    --model <hf-id> \\"
echo "    --radix-eviction-policy queue-aware"
echo
echo "[peek+sglang] To run baseline (no PEEK):"
echo "  python -m sglang.launch_server --model <hf-id>"
