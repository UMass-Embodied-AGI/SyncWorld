#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Create the Isaac env of the RoboLab evaluation: a conda Python 3.11 env with Isaac Sim 5.1, Isaac Lab 2.3.2.post1,
# torch 2.7.0 (CUDA 12.8), RoboLab at the evaluated commit (with its LFS assets) and the packages the policy harness
# and the orchestrator import. The harness itself needs no install (the entry scripts import it by path).
#
# Usage:
#   bash examples/robolab_eval/setup/install_isaac_env.sh [--env NAME] [--robolab-dir DIR]
#
#   --env NAME          conda env name (default: robolab_eval)
#   --robolab-dir DIR   where RoboLab is cloned, or an existing clone (default: ~/RoboLab); keep it outside this
#                       repository (the clone is about 10 GB with its LFS assets)
#
# Needs: conda, git with git-lfs, network access to pypi.org, pypi.nvidia.com, download.pytorch.org and
# github.com, glibc 2.35 or newer (Ubuntu 22.04+), an NVIDIA driver for RTX rendering. Kit also loads these Ubuntu
# packages at runtime: libglu1-mesa libegl1 libopengl0 libxt6 libxinerama1 libcrypt1 libxcb-icccm4 libxcb-image0
# libxcb-keysyms1 libxcb-render-util0 libxcb-util1.
#
# Isaac Sim's EULA must be accepted: the evaluation exports OMNI_KIT_ACCEPT_EULA=YES for its workers; export it in
# your shell too before running Isaac Sim by hand.

set -euo pipefail

COMPONENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$COMPONENT_DIR/../.." && pwd)"
ENV_NAME="robolab_eval"
ROBOLAB_DIR="$HOME/RoboLab"
ROBOLAB_URL="https://github.com/NVlabs/RoboLab"
ROBOLAB_COMMIT="ad45d4f974725d020f82c2b0d77d78533aeba2b3"  # keep in sync with robolab_eval/envcheck.py

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_NAME="$2"; shift 2 ;;
    --robolab-dir) ROBOLAB_DIR="$2"; shift 2 ;;
    -h | --help) sed -n '5,22p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
ROBOLAB_DIR="$(realpath -m "$ROBOLAB_DIR")"
if [[ "$ROBOLAB_DIR/" == "$REPO_DIR/"* ]]; then
  echo "warning: $ROBOLAB_DIR is inside this repository: git and the repository's tests would see the RoboLab clone" >&2
fi

ldd_version="$(ldd --version 2>/dev/null | head -n1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
if [[ -n "$ldd_version" ]] && [[ "$(printf '%s\n2.35\n' "$ldd_version" | sort -V | head -n1)" != "2.35" ]]; then
  echo "glibc $ldd_version found; Isaac Sim 5.1 wheels need glibc 2.35 or newer" >&2
  exit 1
fi
git lfs version >/dev/null 2>&1 || { echo "git-lfs is required (RoboLab stores its assets in LFS)" >&2; exit 1; }

# 1. conda env: Python 3.11, a recent libstdc++ (Kit's extensions need GLIBCXX_3.4.30+) and ffmpeg.
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.11 "libstdcxx-ng>=13" ffmpeg
fi
PY="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
"$PY" -m pip install -U uv
UV=("$PY" -m uv pip install --python "$PY")
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
# isaacsim-kernel requires websockets==12.0, but Kit only uses it for livestreaming and the policy clients need 14+.
echo "websockets>=14" >"$WORK_DIR/overrides.txt"
# Isaac Lab's flatdict==4.0.1 is an sdist whose setup.py imports pkg_resources, which setuptools 81 removed.
echo "setuptools<81" >"$WORK_DIR/build-constraints.txt"

# 2. torch, then Isaac Sim / Isaac Lab (pinned versions of the reference runs).
"${UV[@]}" --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple torch==2.7.0 torchvision==0.22.0
"${UV[@]}" --index-strategy unsafe-best-match --index-url https://pypi.org/simple \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 \
  --override "$WORK_DIR/overrides.txt" --build-constraint "$WORK_DIR/build-constraints.txt" \
  "isaacsim[all,extscache]==5.1.0" "isaaclab==2.3.2.post1" "warp-lang==1.8.1" "setuptools<81" \
  torch==2.7.0 torchvision==0.22.0

# 3. RoboLab at the evaluated commit, with its LFS assets, installed without touching the pins above.
if [[ ! -d "$ROBOLAB_DIR/.git" ]]; then
  git clone "$ROBOLAB_URL" "$ROBOLAB_DIR"
fi
git -C "$ROBOLAB_DIR" fetch --quiet origin || true
git -C "$ROBOLAB_DIR" checkout --quiet "$ROBOLAB_COMMIT"
git -C "$ROBOLAB_DIR" lfs install --local
git -C "$ROBOLAB_DIR" lfs pull
"${UV[@]}" --no-deps -e "$ROBOLAB_DIR"

# 4. What RoboLab, the policy harness and the orchestrator import besides the above, without changing a version
#    installed so far (an unconstrained opencv-python would pull numpy 2, which Isaac Sim does not support).
"$PY" -m uv pip freeze --python "$PY" --exclude-editable >"$WORK_DIR/installed.txt"
"${UV[@]}" --constraint "$WORK_DIR/installed.txt" json_numpy pyzmq msgpack msgpack-numpy tyro pandas pyarrow imageio \
  imageio-ffmpeg av scipy pillow opencv-python pytest

# 5. Installed versions (no Kit boot).
"$PY" -c "import importlib.metadata as m; print({p: m.version(p) for p in ('isaacsim', 'isaaclab', 'torch', 'robolab')})"

cat <<EOF

Isaac env ready: $PY
RoboLab:         $ROBOLAB_DIR @ ${ROBOLAB_COMMIT:0:7}
Next:
  bash $COMPONENT_DIR/setup/download_assets.sh --dir <assets dir>    # in the SyncWorld env (Python 3.11+)
  conda activate $ENV_NAME and install the policy CLIs (examples/robolab_eval/README.md, Setup step 3)
  fill in $COMPONENT_DIR/site.local.toml (isaac_python = "$PY", robolab_dir = "$ROBOLAB_DIR")
  $PY $COMPONENT_DIR/run_eval.py check
EOF
