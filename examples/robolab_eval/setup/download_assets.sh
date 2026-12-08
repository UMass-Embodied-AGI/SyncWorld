#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Download the world-model assets of the RoboLab evaluation from Hugging Face and write a site config skeleton.
#
# Usage:
#   bash examples/robolab_eval/setup/download_assets.sh --dir DIR [--site FILE] [--skip-checkpoint]
#
#   --dir DIR           where the assets go (created):
#                         DIR/checkpoints/SyncWorld/         the released checkpoint (HF yyuncong/SyncWorld @ v2, ~31 GB)
#                         DIR/Wan2.2-TI2V-5B/Wan2.2_VAE.pth  the video VAE (HF Wan-AI/Wan2.2-TI2V-5B, 2.8 GB)
#                         DIR/Cosmos3-Nano/                  processor/tokenizer files only (HF nvidia/Cosmos3-Nano)
#   --site FILE         site config to write (default: examples/robolab_eval/site.local.toml); an existing file is
#                       left alone and the skeleton goes to FILE.new
#   --skip-checkpoint   everything but the checkpoint
#
# Needs the Hugging Face CLI (`hf`, from huggingface_hub; e.g. `pip install -U huggingface_hub`) and Python 3.11+ as
# `python3` to read configs/models.toml: run it inside the SyncWorld env, or set PYTHON=<python 3.11+>. Downloads
# resume when rerun. Verify afterwards with `run_eval.py check --hash`.

set -euo pipefail

COMPONENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS_DIR=""
SITE_FILE="$COMPONENT_DIR/site.local.toml"
SKIP_CHECKPOINT=0
PYTHON="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) ASSETS_DIR="$2"; shift 2 ;;
    --site) SITE_FILE="$2"; shift 2 ;;
    --skip-checkpoint) SKIP_CHECKPOINT=1; shift ;;
    -h | --help) sed -n '5,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$ASSETS_DIR" ]] || { echo "--dir is required" >&2; exit 2; }
command -v hf >/dev/null || { echo "the Hugging Face CLI 'hf' is required (pip install -U huggingface_hub)" >&2; exit 1; }
"$PYTHON" -c 'import tomllib' 2>/dev/null || {
  echo "$PYTHON cannot read configs/models.toml: Python 3.11+ is required (run inside the SyncWorld env or set" \
    "PYTHON=<python 3.11+>)" >&2
  exit 1
}
mkdir -p "$ASSETS_DIR"
ASSETS_DIR="$(cd "$ASSETS_DIR" && pwd)"

# Names from configs/models.toml, so this script and `run_eval.py check` agree.
read_models() {
  "$PYTHON" - "$COMPONENT_DIR/configs/models.toml" "$1" <<'PY'
import sys
import tomllib

data = tomllib.load(open(sys.argv[1], "rb"))
if sys.argv[2] == "qwen":
    print(" ".join(entry["path"] for entry in data["assets"]["qwen"]["files"]))
else:
    model = next(iter(data["model"].values()))
    repo, _, revision = model["checkpoint"]["source"].removeprefix("hf://").partition("@")
    print(model["checkpoint_dirname"], repo, revision or "main")
PY
}
# Plain assignments, so that `set -e` stops the script when the Python fails (a here-string would hide it).
qwen_line="$(read_models qwen)"
checkpoint_line="$(read_models checkpoint)"
read -r -a QWEN_FILES <<<"$qwen_line"
read -r CHECKPOINT_DIRNAME CHECKPOINT_REPO CHECKPOINT_REVISION <<<"$checkpoint_line"
if [[ ${#QWEN_FILES[@]} -eq 0 || -z "${CHECKPOINT_DIRNAME:-}" || -z "${CHECKPOINT_REPO:-}" ]]; then
  echo "configs/models.toml gave no processor file list or checkpoint repository" >&2
  exit 1
fi

hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$ASSETS_DIR/Wan2.2-TI2V-5B"
hf download nvidia/Cosmos3-Nano "${QWEN_FILES[@]}" --local-dir "$ASSETS_DIR/Cosmos3-Nano"
if [[ "$SKIP_CHECKPOINT" == 0 ]]; then
  hf download "$CHECKPOINT_REPO" --revision "$CHECKPOINT_REVISION" --local-dir "$ASSETS_DIR/checkpoints/$CHECKPOINT_DIRNAME"
fi

if [[ -e "$SITE_FILE" ]]; then
  SITE_FILE="$SITE_FILE.new"
fi
cat >"$SITE_FILE" <<EOF
# Site configuration of the RoboLab evaluation (see configs/site.example.toml for every key).
# Fill in the TODO values. runs_root must lie outside this repository and must not contain condition-revealing words.

isaac_python = "TODO/envs/robolab_eval/bin/python"     # setup/install_isaac_env.sh prints it
syncworld_python = "TODO/envs/syncworld/bin/python"    # the SyncWorld env (top-level README)
robolab_dir = "~/RoboLab"                              # install_isaac_env.sh's default clone (--robolab-dir)

checkpoints_dir = "$ASSETS_DIR/checkpoints"
vae_path = "$ASSETS_DIR/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
qwen_assets_dir = "$ASSETS_DIR/Cosmos3-Nano"

calibration_root = "TODO/robolab_clips"
runs_root = "TODO/robolab_runs"

server_gpus = [0]
worker_gpus = [0]
workers_per_gpu = 1
EOF
echo "assets in $ASSETS_DIR; site config skeleton: $SITE_FILE"
