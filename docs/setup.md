# Setup Guide

<!--TOC-->

______________________________________________________________________

**Table of Contents**

- [System Requirements](#system-requirements)
  - [Recommended Base Image](#recommended-base-image)
- [Installation](#installation)
  - [CUDA Variants](#cuda-variants)
  - [Package Extras](#package-extras)
- [Checkpoints and Assets](#checkpoints-and-assets)
- [Environment Variables](#environment-variables)
- [Troubleshooting](#troubleshooting)
  - [PyTorch Import Issue](#pytorch-import-issue)
  - [Dependency Issue](#dependency-issue)
  - [CUDA Issue](#cuda-issue)

______________________________________________________________________

<!--TOC-->

## System Requirements

- NVIDIA GPU of Ampere architecture (RTX 30 series, A100) or newer; Hopper (H100) or Blackwell (B200) for full training throughput
- NVIDIA driver for CUDA ≥ 12.8 (CUDA 13.0 recommended); PyTorch and the CUDA libraries it uses come from the locked wheels
- Linux x86-64 or aarch64 with glibc ≥ 2.35 (e.g. Ubuntu ≥ 22.04)
- conda, which provides the pinned Python 3.13 interpreter ([`environment.yml`](../environment.yml))
- ~60 GB of free disk for the environment, plus room for checkpoints, evaluation sets and run outputs (see [Disk space](./environment_variables.md#disk-space))
- Multi-node training additionally needs a working NCCL setup (IB/RoCE recommended) and a filesystem shared by all ranks for checkpoint I/O

### Recommended Base Image

The [NVIDIA NGC PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) is a convenient
base image: it brings a CUDA 13 user space and NCCL tuned for NVIDIA hardware. [`pyproject.toml`](../pyproject.toml)
notes that its CUDA dependency groups were matched to this release:

```dockerfile
FROM nvcr.io/nvidia/pytorch:25.11-py3
```

Inside the container, either install conda and follow [README → Installation](../README.md#installation) unchanged,
or skip conda and run its step 4 against the container's own Python by pointing `UV_PROJECT_ENVIRONMENT` at that
environment's prefix instead of `$CONDA_PREFIX`. The second route has two consequences: the container's PyTorch
build is replaced by the locked `torch==2.10.0`, and `uv sync` removes every package of that environment that is not
in `uv.lock` (add `--inexact` to keep them). If imports then fail with `_functionalization`, clear `LD_LIBRARY_PATH`
([PyTorch Import Issue](#pytorch-import-issue)).

## Installation

[README → Installation](../README.md#installation) is the procedure. In short, after the system packages and
[uv](https://docs.astral.sh/uv/getting-started/installation/) are installed:

```shell
conda env create -f environment.yml
conda activate syncworld
# CUDA 13.0 (recommended); for CUDA 12.8 use --group=cu128-train
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --frozen --extra train --group=cu130-train
```

- conda pins only the interpreter. Every Python package comes from the committed `uv.lock` (exact versions,
  including git commits), because PyTorch + CUDA, flash-attn, NATTEN, Transformer Engine and Megatron-Core are
  published as wheels on PyPI, `download.pytorch.org` and NVIDIA's package index, not on conda channels.
- `--frozen` replays `uv.lock` without re-resolving, which is what makes the install reproducible; drop it only
  when you intend to update the lockfile.
- `UV_PROJECT_ENVIRONMENT` makes uv install into the active conda environment instead of creating its own `.venv`.
- The command also installs `cosmos_framework` itself in editable mode, so no separate `pip install -e .` is needed.
- Install uv with the standalone installer, **outside** the environment. uv is itself a pinned dependency
  (`uv==0.10.8` in `uv.lock`): a copy installed into the environment is downgraded to that version by the next sync,
  which is older than the `required-version = ">=0.11.3"` the project declares and cannot read the project's
  `[tool.uv]` settings.

Verify:

```shell
python -c "import torch, cosmos_framework; print(torch.__version__, torch.cuda.is_available())"
# 2.10.0+cu130 True
```

### CUDA Variants

| CUDA version                | dependency group      | driver requirements                                                                                                                                |
| --------------------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **CUDA 13.0 (recommended)** | `--group=cu130-train` | [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-component-versions) |
| CUDA 12.8                   | `--group=cu128-train` | [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-component-versions) |

On aarch64, use `cu130-train`: the `cu128` groups pin NATTEN, flash-attn and torchao for x86-64 only.

### Package Extras

`train` is the only extra SyncWorld needs: the training infrastructure (FSDP, checkpointing, datasets) and the
evaluation dependencies, including LPIPS. The other extras in `pyproject.toml` (`guardrail`, `serve`) belong to the
upstream Cosmos3 inference CLI.

## Checkpoints and Assets

Everything is downloaded from the Hugging Face Hub, with the `hf` CLI that the environment provides:

| asset                                                                  | used for                                                      | how to get it                                                                                                                                                          |
| ---------------------------------------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Released checkpoint `yyuncong/SyncWorld` (`config.json` + safetensors) | evaluation; warm-starting a training run after DCP conversion | [README → Evaluation](../README.md#1-prepare-the-checkpoint), [README → Continuing from the released checkpoint](../README.md#continuing-from-the-released-checkpoint) |
| Wan2.2 VAE `Wan2.2_VAE.pth` (`Wan-AI/Wan2.2-TI2V-5B`, ~2.8 GB)         | training and evaluation (`WAN_VAE_PATH`)                      | [README → Evaluation](../README.md#1-prepare-the-checkpoint)                                                                                                           |
| Cosmos3-Nano processor files (`nvidia/Cosmos3-Nano`, ~12 MB)           | offline text tokenizer (`QWEN3VL_ASSETS`)                     | [README → Evaluation](../README.md#1-prepare-the-checkpoint)                                                                                                           |
| Evaluation sets `yyuncong/SyncWorld-Evaluation` (~180 MB)              | video evaluation                                              | [README → Evaluation](../README.md#2-prepare-the-evaluation-set)                                                                                                       |
| Cosmos3-Nano base, converted to DCP                                    | training from the base (`BASE_CHECKPOINT_PATH`)               | `python -m cosmos_framework.scripts.convert_model_to_dcp --checkpoint-path Cosmos3-Nano -o <dir>`                                                                      |

If a download fails with an authentication error, log in with `hf auth login` or export `HF_TOKEN`
([Environment Variables](./environment_variables.md#downloads-and-caches)); `printenv | grep HF_` shows whether an
`HF_TOKEN` different from the cached login is set.

## Environment Variables

[Environment Variables](./environment_variables.md) lists the paths the recipe and the evaluation script read, the
output root (`IMAGINAIRE_OUTPUT_ROOT`, which defaults to `/tmp/imaginaire4-output`), the Hugging Face and uv caches,
and the runtime switches.

## Troubleshooting

### PyTorch Import Issue

Error:

- `ImportError: cannot import name '_functionalization' from 'torch._C'`

Libraries on `LD_LIBRARY_PATH` (typically those of an NGC container) shadow the ones installed in the environment.
Clear the variable in the current shell, and add the line to `~/.bashrc` to make it permanent:

```shell
export LD_LIBRARY_PATH=
```

### Dependency Issue

Error:

- `ModuleNotFoundError: No module named <module_name>`

Make sure the environment is active (`conda activate syncworld`), then reinstall the locked packages:

```shell
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --frozen --extra train --group=cu130-train --reinstall
```

### CUDA Issue

Errors:

- `The NVIDIA driver on your system is too old`
- `OSError: libcudart.so.<version>: cannot open shared object file: No such file or directory`
- `CUDA error: no kernel image is available for execution on the device`

The installed CUDA build does not match the driver or the GPU. `nvidia-smi` shows the newest CUDA version the driver
supports (top right) and `python -c "import torch; print(torch.version.cuda)"` the installed build; the GPU must be
Ampere or newer. Re-sync with the group the driver supports ([CUDA Variants](#cuda-variants)), for example:

```shell
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --frozen --extra train --group=cu128-train --reinstall
```
