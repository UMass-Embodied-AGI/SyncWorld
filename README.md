<div align="center">

# SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators

[Yuncong Yang](https://yyuncong.github.io/),
[Zhengtao Han](https://www.hanzht.com/),
[Furkan Özyurt](https://www.linkedin.com/in/ozyurtf/),
[Zeyuan Yang](https://miicheyang.github.io/),
[Han Yang](https://hanyangclarence.github.io/),
[Junyi Cao](https://xjay18.github.io/),
[Haoyu Zhen](https://haoyuzhen.com/),
[Yilun Du](https://yilundu.github.io/),
[Chuang Gan](https://people.csail.mit.edu/ganchuang/)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red)](https://arxiv.org/abs/2609.09155)
[![Project Page](https://img.shields.io/badge/Project-Page-blue?style=flat&logo=Google%20chrome&logoColor=blue)](https://umass-embodied-agi.github.io/SyncWorld/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-SyncWorld-yellow?style=flat)](https://huggingface.co/yyuncong/SyncWorld)

</div>

<p align="center">
  <img src="teaser.png" width="100%" alt="SyncWorld teaser">
</p>

## Introduction

**Actions are not a universal language in pixel space.** Change the camera, the robot placement or
the embodiment, and the same numerical action produces a different visual effect — which is why
action-conditioned world models trained on mixed data generalize badly to a new setup.

**SyncWorld brings in-context learning to this problem.** Instead of fine-tuning per deployment, it
reads a short [**visual calibration**](./docs/visual_calibration.md) episode — paired frames and
actions exercising every controllable degree of freedom — as a *prompt* that demonstrates the
setup-specific Action–Visual Mapping. The mapping is inferred at inference time from that
demonstration rather than baked into the weights, so a single checkpoint acts as a **zero-shot
simulator** in unseen environments with no additional training. Training with calibration contexts
also teaches the model to fall back on interaction history when no calibration is available.

This repository contains the full training and evaluation code:

- **[Evaluation](#evaluation)** — full-episode video prediction scored with PSNR / SSIM / LPIPS,
  data-parallel over episodes. Entry point: `examples/eval_gripperhead_fdm_rollout.py`.
- **[RoboLab closed-loop evaluation](#robolab-closed-loop-evaluation)** — the model previews candidate
  actions for an LLM robot policy acting in [RoboLab](https://github.com/NVlabs/RoboLab) (Isaac Sim).
  Entry point: `examples/robolab_eval/run_eval.py`.
- **[Training](#training)** — distributed FSDP trainer, typed TOML recipes, native DCP checkpoints
  with HuggingFace `safetensors` import/export. Entry point: `cosmos_framework.scripts.train`.

## News

- **[2026-12]** Second release: a three-camera model, its smaller
  [Cosmos3-Edge version](https://huggingface.co/yyuncong/SyncWorld-Edge), a real-robot evaluation set and a
  [closed-loop RoboLab evaluation](#robolab-closed-loop-evaluation).
- **[2026-09]** Code, model weights and evaluation sets released.
- **[2026-09]** Paper released on [arXiv](https://arxiv.org/abs/2609.09155).

> **Provenance.** SyncWorld is derived from
> [NVIDIA Cosmos-Framework](https://github.com/NVIDIA/Cosmos) and is distributed under the same
> [OpenMDW-1.1](./LICENSE) license. NVIDIA's copyright notices, [`NOTICE`](./NOTICE) and
> [`ATTRIBUTIONS.md`](./ATTRIBUTIONS.md) are retained as that license requires. The Python package
> is still imported as `cosmos_framework`, and models are trained from the public **Cosmos3-Nano**
> checkpoint — both names refer to upstream artifacts and are kept so the code and the docs match.

## Documentation

- [Installation](#installation)
  - [Setup reference](./docs/setup.md)
- [Evaluation](#evaluation)
- [RoboLab closed-loop evaluation](#robolab-closed-loop-evaluation)
  - [RoboLab evaluation guide](./examples/robolab_eval/README.md)
- [Training](#training)
  - [Training reference](./docs/training.md) · [Episode format](./docs/dataset_gripperhead.md)
- Reference
  - [Visual Calibration](./docs/visual_calibration.md)
  - [SFT Config Schema](./docs/sft_config.md)
  - [Code Structure](./docs/code_structure.md)
  - [Environment Variables](./docs/environment_variables.md)
  - [FAQ](./docs/faq.md)

## Installation

**Requirements:** Linux x86-64 (or aarch64), glibc ≥ 2.35, an NVIDIA GPU of Ampere generation or
newer with a driver for CUDA ≥ 12.8, and ~60 GB of free disk for the environment. See
[System Requirements](./docs/setup.md#system-requirements) for the full list.

The environment is built in two layers, and **both are pinned**:

| layer | provides                                                                                       | pinned by                                              |
| ----- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| conda | the Python interpreter                                                                         | [`environment.yml`](./environment.yml) (exact version) |
| uv    | ~400 Python packages: PyTorch + CUDA, flash-attn, NATTEN, Transformer Engine, Megatron-Core, … | [`uv.lock`](./uv.lock) (exact versions + git commits)  |

conda handles only the interpreter because everything else is published as wheels on PyPI,
`download.pytorch.org` and NVIDIA's package index — none of it exists on conda channels. `uv sync
--frozen` resolves nothing at install time; it replays the committed lockfile, so two machines get
byte-identical package sets.

### 1. System dependencies

```shell
sudo apt-get install -y --no-install-recommends curl ffmpeg git-lfs tree wget
```

### 2. Clone

```shell
git clone https://github.com/UMass-Embodied-AGI/SyncWorld.git && cd SyncWorld
```

### 3. Create the conda environment

```shell
conda env create -f environment.yml
conda activate syncworld
```

### 4. Install the Python packages

Install `uv` with the standalone installer, which keeps it outside the environment (`uv` is itself
a pinned project dependency, so a copy installed *into* the environment gets downgraded by the sync):

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

`UV_PROJECT_ENVIRONMENT` points uv at the conda prefix instead of creating its own `.venv`:

```shell
# CUDA 13.0 (recommended). For CUDA 12.8, use --group=cu128-train.
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --frozen --extra train --group=cu130-train
```

This installs the training and evaluation stack plus the `cosmos_framework` package itself
(editable). Verify:

```shell
python -c "import torch, cosmos_framework; print(torch.__version__, torch.cuda.is_available())"
# 2.10.0+cu130 True
```

### Alternatives

Inside the [NVIDIA NGC PyTorch container](./docs/setup.md#recommended-base-image) you can skip conda and run step 4
against the container's own Python; [Setup](./docs/setup.md#recommended-base-image) lists what that changes.

## Evaluation

[`examples/eval_gripperhead_fdm_rollout.py`](./examples/eval_gripperhead_fdm_rollout.py) rolls each
episode out end-to-end, 16 predicted frames at a time, and scores it against ground truth with
PSNR / SSIM / LPIPS. Its defaults are the shipped recipe, so a released checkpoint needs no tuning
flags. The model sees three cameras tiled into one frame; the evaluated camera fills the first slot,
the other two are left black, and the scores are computed on that camera's 512×384 cell.

### 1. Prepare the checkpoint

```shell
hf download yyuncong/SyncWorld --local-dir ./SyncWorld-ckpt
```

The checkpoint ships `config.json`, so it is read directly with no conversion.

The Wan2.2 VAE is not redistributed with it and has to be fetched separately (~2.8 GB, Apache-2.0), and so
do the Cosmos3-Nano processor files (~12 MB; without them the script downloads the whole `nvidia/Cosmos3-Nano`
repository just to build the tokenizer):

```shell
hf download Wan-AI/Wan2.2-TI2V-5B --include Wan2.2_VAE.pth --local-dir ./wan22-vae
export WAN_VAE_PATH=$PWD/wan22-vae/Wan2.2_VAE.pth

hf download nvidia/Cosmos3-Nano chat_template.json config.json generation_config.json merges.txt \
    preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json vocab.json \
    --local-dir ./cosmos3-nano-processor
export QWEN3VL_ASSETS=$PWD/cosmos3-nano-processor
```

[`yyuncong/SyncWorld-Edge`](https://huggingface.co/yyuncong/SyncWorld-Edge) is a smaller SyncWorld model built on
the [Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) backbone. Pass its directory as `--checkpoint`; it
needs the Wan2.2 VAE but not the Cosmos3-Nano processor files, as its text tokenizer is read from
`nvidia/Cosmos3-Edge` on the HuggingFace Hub (~17 MB):

```shell
hf download yyuncong/SyncWorld-Edge --local-dir ./SyncWorld-Edge-ckpt
```

### 2. Prepare the evaluation set

[`yyuncong/SyncWorld-Evaluation`](https://huggingface.co/datasets/yyuncong/SyncWorld-Evaluation)
ships the three sets the model was evaluated on (~180 MB):

```shell
hf download yyuncong/SyncWorld-Evaluation --repo-type dataset --local-dir ./SyncWorld-Evaluation
```

| set                    | source     | episodes | leaves | view to pass                               |
| ---------------------- | ---------- | -------: | -----: | ------------------------------------------ |
| `evaluation_maniskill` | ManiSkill  |       50 |     50 | `render_camera_rgb` (or `base_camera_rgb`) |
| `evaluation_libero`    | LIBERO     |       50 |     50 | `side_rgb` (or `agentview_rgb`)            |
| `evaluation_real`      | real robot |        5 |     30 | `left_rgb` (or `side_rgb`)                 |

Each real episode was recorded from the same start with six different action sequences, so it has six
leaves.

`--eval-set` is searched recursively for **episode leaves** — any directory holding
`<view>/video.mp4` plus `actions.npz` — with a sibling `calibration/` sweep that is never scored itself:

```
eval_set/
└── PushCube-v1/                          # task
    └── episode_0/
        └── camera_poses_0/
            ├── expert/                   # <- the episode leaf
            │   ├── render_camera_rgb/video.mp4
            │   └── actions.npz
            └── calibration/
                ├── render_camera_rgb/video.mp4
                └── actions.npz
```

`actions.npz` holds one end-effector command per frame, the one that moved the robot into it (for the
three sets above derived from the recorded end-effector poses), and for a calibration sweep also the
frames of its calibration slots (12 slots of 5 frames, what the released model takes). For your own data,
record each episode in the [training layout](./docs/dataset_gripperhead.md) (`pose.pkl`, plus
`physical_state.npz` where the controller's commands were kept), then write the `actions.npz` files with
`PYTHONPATH=. python examples/prepare_eval_actions.py --eval-set <dir>` (`--calib-segments` /
`--calib-seg-len` choose another slot layout).

### 3. Run it

```shell
PYTHONPATH=. torchrun --nproc_per_node=1 examples/eval_gripperhead_fdm_rollout.py \
    --checkpoint ./SyncWorld-ckpt \
    --eval-set ./SyncWorld-Evaluation/evaluation_maniskill \
    --camera-views render_camera_rgb \
    --tag maniskill
```

Swap `--eval-set` and `--camera-views` per the table above for the other sets. Evaluation is
data-parallel over episodes, so raising `--nproc_per_node` is all multi-GPU needs; results are
written per episode as they complete, so rerunning the same command resumes where it stopped.

Two settings worth running beyond the defaults:

- **History-only, no calibration** — add `--calib-null`. As reported in the paper the model stays
  useful conditioned on history alone, and this is the setting that measures it: the calibration
  slots are kept but zeroed, the in-distribution "calibration dropped" case seen during training.
- **Longer generation horizon** — raise `--num-rollout-rounds` (default 1: every 16-frame segment is
  predicted from ground-truth history). Each round after the first feeds the model's own frames back,
  so each extra round extends the generated video by another 16 frames and shows how error
  accumulates.

### Output

```
<out>/<tag>/<view>/
├── episode_0000/seg0000_start000000.mp4    # [GT | prediction] side-by-side
├── metrics_full_episode.csv                # per-segment rows + a final "average" row
└── summary.json                            # averages + the run's settings
```

CSV columns: `episode, leaf, segment_index, start_frame, num_frames_eval, psnr, ssim, lpips, psnr_fov,
ssim_fov, lpips_fov, action_source, calib_source`. `leaf` is the episode directory; `psnr`/`ssim`/`lpips`
score the evaluated camera's 512×384 cell; the `_fov` columns score its central 4:3 field of view resized
to 256×192; `action_source`/`calib_source` say whether controller commands, pose-derived pseudo-commands or
(with `--calib-null`) the null calibration were used. Pass `--no-side-by-side` for metrics only, or `--no-lpips` to skip the LPIPS network. Run
`python examples/eval_gripperhead_fdm_rollout.py --help` for the full grouped flag list.

## RoboLab closed-loop evaluation

[`examples/robolab_eval/`](./examples/robolab_eval/) measures what the world model is worth to a robot
policy. An LLM policy (GPT through the Codex CLI, or Claude through Claude Code) controls a Franka arm
in [RoboLab](https://github.com/NVlabs/RoboLab) (Isaac Sim); before committing to an action chunk it
can ask SyncWorld for a short video preview of candidate chunks. The task set (15 RoboLab tasks × 10
episodes), the arms (policy, reasoning effort, with or without previews) and the world-model settings
are pinned in TOML configs, and success rates are compared against a no-preview control run on the
same machine.

It needs a second Python environment with Isaac Sim, created by a script; the SyncWorld environment
from [Installation](#installation) serves the world model. Calibration clips are recorded
automatically in the simulator before the first episode of each task.

```shell
cd examples/robolab_eval
bash setup/install_isaac_env.sh --env robolab_eval        # Isaac Sim 5.1, Isaac Lab, RoboLab (in ~/RoboLab)
bash setup/download_assets.sh --dir ~/syncworld_assets   # checkpoint, VAE, processor files (SyncWorld env active)
# install the Codex CLI (guide, Setup step 3) and fill in the TODO values of site.local.toml, then:
conda activate robolab_eval
python run_eval.py check --arm preview-gpt-low --arm nopreview-gpt-low
python run_eval.py run --arm preview-gpt-low --arm nopreview-gpt-low --run-dir round_a
python run_eval.py summarize --run-dir round_a
```

See the [RoboLab evaluation guide](./examples/robolab_eval/README.md) for GPU sizing, the arms, the
calibration clips, the world-model server, outputs and reference results.

## Training

Every recipe is launched the same way: `torchrun` on `cosmos_framework.scripts.train` with one
`--sft-toml` file, plus optional `key=value` overrides after a bare `--`.

```shell
torchrun --nproc_per_node=<GPUS> -m cosmos_framework.scripts.train \
    --sft-toml=<recipe>.toml \
    -- <dotted.key>=<value> ...
```

The TOML is the whole configuration, validated against a typed schema
([`sft_config.py`](./cosmos_framework/configs/toml_config/sft_config.py)), so a misspelled key is a
startup error rather than a silently ignored setting. Nothing in the training path reads a
configuration value from the environment — only filesystem paths — so a run is reproducible from its
recorded `config.yaml`. See [Training](./docs/training.md) for parallelism and resuming, and
[SFT config](./docs/sft_config.md) for the schema.

### Gripperhead pretraining

The flagship recipe learns a robot world model from gripper-pose-annotated video: given past frames
and future actions, it predicts the future frames. Training is **instruction-free** — every sample
carries a fixed task-neutral caption, leaving the text channel for a downstream instruction-conditioned
finetune. Each sample tiles two third-person cameras and the wrist camera into one 1536×384 frame,
and its actions are end-effector deltas, read from an episode's `physical_state.npz` where one exists
and converted from the recorded gripper poses otherwise. The recipe is
[`examples/toml/sft_config/gripperhead_fdm_nano.toml`](./examples/toml/sft_config/gripperhead_fdm_nano.toml),
every knob is documented in `GripperheadConfig`, and the episode layout it reads is described in
[Gripperhead data](./docs/dataset_gripperhead.md).

```shell
export GRIPPERHEAD_DATA_ROOTS=/path/to/gripperhead_set   # comma-separated roots
export BASE_CHECKPOINT_PATH=/path/to/Cosmos3-Nano        # DCP dir
export WAN_VAE_PATH=/path/to/Wan2.2_VAE.pth
export QWEN3VL_ASSETS=/path/to/cosmos3-nano-processor    # optional, offline tokenizer (see Evaluation)
```

**Single GPU (smoke test).** The full recipe is sized for a 32-GPU run, so shrink it to fit one
device:

```shell
IMAGINAIRE_OUTPUT_ROOT=outputs/train \
torchrun --nproc_per_node=1 -m cosmos_framework.scripts.train \
    --sft-toml=examples/toml/sft_config/gripperhead_fdm_nano.toml \
    -- trainer.max_iter=2 \
       dataloader_train.max_samples_per_batch=1 \
       job.name=gripperhead-smoke
```

**One node, 8 GPUs.**

```shell
IMAGINAIRE_OUTPUT_ROOT=outputs/train \
torchrun --nproc_per_node=8 -m cosmos_framework.scripts.train \
    --sft-toml=examples/toml/sft_config/gripperhead_fdm_nano.toml \
    -- model.config.parallelism.data_parallel_shard_degree=8
```

**Multi-node (4 nodes × 8 GPUs, the size the recipe is set up for).** Run on every node with a distinct
`--node_rank`; `data_parallel_shard_degree` is the *total* GPU count:

```shell
IMAGINAIRE_OUTPUT_ROOT=outputs/train \
torchrun --nnodes=4 --node_rank=$NODE_RANK --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR --master_port=29500 \
    -m cosmos_framework.scripts.train \
    --sft-toml=examples/toml/sft_config/gripperhead_fdm_nano.toml \
    -- model.config.parallelism.data_parallel_shard_degree=32 \
       job.name=gripperhead-fdm-4x8 \
       job.wandb_mode=online
```

**Tuning.** Override any `[gripperhead]` field on the command line; coupled values are recomputed,
so changing the horizon also moves the VAE's encode lengths:

```shell
-- gripperhead.num_history=9 gripperhead.use_calibration=false gripperhead.p_pose_axis_aug=0
```

Three settings deserve a decision before a real run:

| Setting                           | When to change it                                                                                                                                                                                                                                    |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gripperhead.resume_action_heads` | `false` (default) initializes the action heads fresh, for starting from the Cosmos3-Nano base. Set **`true` when continuing a gripperhead checkpoint** (such as the released one), so the trained heads are kept.                                    |
| `gripperhead.use_calibration`     | `true` (default) prepends 12 calibration slots from each episode's `calibration/` sweep; episodes without one get the null calibration (black slots, zero actions). `false` drops the slots; evaluate such a checkpoint with `--no-use-calibration`. |
| `gripperhead.action_source`       | `command` (default) trains on commanded end-effector deltas, converting poses where no `physical_state.npz` exists. `pose` trains on measured end-effector deltas; the video evaluation script builds command actions only.                          |

### Continuing from the released checkpoint

Training reads **DCP** while the release ships safetensors, so convert it first (~4 min, ~30 GB):

```shell
python -m cosmos_framework.scripts.convert_model_to_dcp \
    --checkpoint-path ./SyncWorld-ckpt -o ./SyncWorld-dcp
export BASE_CHECKPOINT_PATH=$PWD/SyncWorld-dcp
```

This is a **warm start, not a resume**: the release carries model weights only, so the iteration
counter restarts at 0 with a fresh optimizer state. Pass `gripperhead.resume_action_heads=true` when
warm-starting from this model or any other gripperhead checkpoint, so its trained action heads are kept.
To resume your own interrupted run exactly, rerun the same command with the same `IMAGINAIRE_OUTPUT_ROOT`
and `job.name`: the trainer finds `checkpoints/latest_checkpoint.txt` in the job directory and restores
the weights, optimizer, scheduler and iteration (`BASE_CHECKPOINT_PATH` must still exist but is not loaded).
Any launch into a job directory that already holds `checkpoints/latest_checkpoint.txt` resumes it, so give
each new run its own `job.name` (or output root).

To train from the base instead, convert it the same way — `--checkpoint-path Cosmos3-Nano` resolves
it from HuggingFace.

## Citation

If you find SyncWorld useful, please consider citing:

```bibtex
@article{yang2026syncworld,
  title   = {SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators},
  author  = {Yang, Yuncong and Han, Zhengtao and {\"O}zyurt, Furkan and Yang, Zeyuan and
             Yang, Han and Cao, Junyi and Zhen, Haoyu and Du, Yilun and Gan, Chuang},
  journal = {arXiv preprint arXiv:2609.09155},
  year    = {2026}
}
```

## License

[OpenMDW-1.1](./LICENSE), inherited from [NVIDIA Cosmos-Framework](https://github.com/NVIDIA/Cosmos),
which this repository is derived from. Third-party notices are in [`NOTICE`](./NOTICE) (vendored and
adapted source) and [`ATTRIBUTIONS.md`](./ATTRIBUTIONS.md) (dependencies).
