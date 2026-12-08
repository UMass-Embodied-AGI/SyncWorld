# Code Structure

<!--TOC-->

______________________________________________________________________

**Table of Contents**

- [Repository Layout](#repository-layout)
- [The `cosmos_framework/` Package](#the-cosmos_framework-package)
  - [`cosmos_framework/callbacks/`](#cosmos_frameworkcallbacks)
  - [`cosmos_framework/checkpoint/`](#cosmos_frameworkcheckpoint)
  - [`cosmos_framework/configs/`](#cosmos_frameworkconfigs)
  - [`cosmos_framework/data/`](#cosmos_frameworkdata)
  - [`cosmos_framework/inference/`](#cosmos_frameworkinference)
  - [`cosmos_framework/model/`](#cosmos_frameworkmodel)
  - [`cosmos_framework/tools/`](#cosmos_frameworktools)
  - [`cosmos_framework/trainer/`](#cosmos_frameworktrainer)
  - [`cosmos_framework/utils/`](#cosmos_frameworkutils)
- [Supporting Directories](#supporting-directories)
- [Where to Add New Code](#where-to-add-new-code)

______________________________________________________________________

<!--TOC-->

## Repository Layout

```text
SyncWorld/
├── cosmos_framework/   # The Python package: training, data, models, the inference engine the evaluation uses
│   └── scripts/        # CLI entry points: train.py, convert_model_to_dcp.py, export_model.py, …
├── docs/               # User documentation (you are here)
├── examples/           # Video and RoboLab evaluation, the training recipe and its launch script
├── packages/           # diffusers-cosmos3: diffusers plugin, a locked dependency of the `train` extra
├── inputs/             # Sample-argument files of the upstream inference CLI and its tests
├── ci/                 # Pre-commit and lockfile helper scripts
├── environment.yml     # conda environment: pins the Python interpreter
├── pyproject.toml      # uv-managed dependency manifest
├── uv.lock             # Pinned dependency graph (do not edit by hand)
└── .python-version     # Python version pin (used by uv)
```

`cosmos_framework/` is the single Python package; it keeps its upstream name (see the provenance note in the
README). Training infrastructure (data, model, trainer, callbacks, checkpoint, utils, …) lives in top-level
subpackages. `cosmos_framework/inference/` holds the inference engine, per-modality defaults and Ray serving of the
upstream Cosmos3 models; the SyncWorld evaluation builds its model through the same `Cosmos3OmniModel` wrapper.

## The `cosmos_framework/` Package

```text
cosmos_framework/
├── auxiliary/      # Content-safety guardrail models of the upstream inference CLI
├── callbacks/      # Lifecycle hooks (logging, monitoring, gradient clipping, dataloader-state checkpointing)
├── checkpoint/     # DCP save/load, resume vs warm start, S3 storage backend
├── configs/        # Pydantic-validated TOML schema + LazyConfig experiments
│   ├── base/       # config.py, experiment/{action,sft,posttrain_video}/, vlm/, defaults/
│   └── toml_config/# sft_config.py (pydantic schema), toml_config_helper.py
├── data/           # Dataset loading, batching, augmentation, sharding
├── inference/      # Inference engine + modality defaults + Ray serving + shared helpers
├── model/          # Model definitions and their FSDP / context-parallel wrappers
├── scripts/        # CLI entry points (python -m cosmos_framework.scripts.<name>)
├── tools/          # In-package CLI utilities (flops/, visualize/)
├── trainer/        # Training loop, optimizer step, gradient accumulation
└── utils/          # Shared low-level utilities (logging, config, distributed helpers, vfm/, vlm/)
```

### `cosmos_framework/callbacks/`

Pluggable lifecycle hooks invoked by the trainer at well-defined points (step begin/end, save, exception). Use
callbacks for cross-cutting concerns such as W&B logging, gradient clipping, device and norm monitoring,
dataloader-state checkpointing, and learning-rate logging.

### `cosmos_framework/checkpoint/`

Checkpoint I/O of the trainer:

- DCP (PyTorch Distributed Checkpoint) save/load (`dcp.py`), with an S3 storage backend (`s3_filesystem.py`)
- The choice between resuming a job directory and warm-starting from `[checkpoint].load_path`
  ([Training → Resuming and Warm-Starting](./training.md#resuming-and-warm-starting))

Conversion between Hugging Face safetensors and DCP lives in `scripts/convert_model_to_dcp.py` and
`scripts/export_model.py`.

### `cosmos_framework/configs/`

Configuration system for training runs:

- `configs/toml_config/` — the user-facing pydantic schema for the structured TOML interface consumed by
  `cosmos_framework.scripts.train --sft-toml=…`. `sft_config.py` defines `SFTExperimentConfig` (with `extra="forbid"`
  on every sub-model) and `GripperheadConfig`; `toml_config_helper.py` routes TOML keys to Hydra paths.
- `configs/base/` — LazyConfig experiments registered in Hydra's `ConfigStore`. The gripperhead recipe is
  `base/experiment/action/posttrain_config/gripperhead_fdm_nano.py`; it builds on the Cosmos3-Nano model config in
  `base/experiment/sft/models/`. `base/experiment/sft/` also registers the upstream vision SFT experiments, and
  `base/vlm/` is the VLM-side analogue with its own `config.py`, `experiment/`, `defaults/`, and `freeze_config.py`.

See [`docs/sft_config.md`](./sft_config.md) for the full field-by-field TOML reference.

### `cosmos_framework/data/`

Datasets, samplers, collators, augmentations, and data-side parallelism (e.g. sequence packing, multi-aspect
batching). New dataset formats and new augmentations both live here.

The SyncWorld gripperhead recipe lives under `data/vfm/action/` (episode format:
[Gripperhead episode format](./dataset_gripperhead.md)):

- `datasets/gripperhead_fdm_dataset.py` — the gripperhead dataset: episode discovery, calibration, history and current+future items, augmentation, and the factory the recipe instantiates.
- `view_tiling.py` — multi-camera canvas geometry (slot layouts, 4:3 crops, view shuffle and dropout plans) and the `mv_*` resolution tiers; torch-free.
- `command_actions.py` — controller commands to `[cm, euler_xyz deg, gripper_open]` action rows: `OSC_POSE` layouts and units, rollout alignment, per-item aggregation, pose-derived pseudo-commands, calibration command strokes, axis-augmentation conjugation; NumPy/SciPy only. The RoboLab world-model server converts the policy's rows with it too.
- `calib_segments.py` — calibration segments detected from a sweep's poses (monotone runs per DoF and direction).
- `eval_actions.py` — the `actions.npz` of an evaluation leaf: per-frame command rows (and a calibration clip's slots), read by the evaluation script and written by `examples/prepare_eval_actions.py`.
- `multiview_eval.py` — deterministic evaluation canvases (fixed slots and crops, pinned `tp0` camera, dropped roles), byte-identical to the training items; used by the evaluation script and the RoboLab world-model server.

### `cosmos_framework/inference/`

The inference subpackage of the upstream Cosmos3 models; the SyncWorld evaluation uses its model wrapper
(`model.py`) and script initialization (`common/`):

- `args.py` — sampling/setup args (`SamplingArgs`, `SamplingOverrides`, `OmniSetupArgs`, `OmniSetupOverrides`, `OmniSampleOverrides`), plus the modality-defaults loader and the `_RESOLUTION_SHIFT_DEFAULTS` table.
- `model.py`, `inference.py` — model wrapper (`Cosmos3OmniModel`) and inference engine used by `cosmos_framework/scripts/inference.py`.
- `common/` — shared helpers for args, init, config, checkpoints (used by both training and inference scripts).
- `defaults/<mode>/sample_args.json` — per-modality default sample arguments (text2image, text2video, image2video, image2image, video2video, forward_dynamics, inverse_dynamics, policy, reasoner) plus `prompt_upsampler.txt` and `video_captioner.txt` system prompts.
- `ray/` — Ray Serve / Submit / Gradio entry points (`cosmos_framework.inference.ray.serve`, `cosmos_framework.inference.ray.submit`, `cosmos_framework.inference.ray.gradio`) and their YAML configs under `ray/configs/`.
- `configs/{checkpoint,model}/` — per-checkpoint and per-model inference configs.
- Modality entry points: `vision.py`, `action.py`, `sound.py`, `transfer.py`, `prompt_upsampling.py`, `dataset.py`.

### `cosmos_framework/model/`

Model architectures and the parallelism wrappers around them. The trainer is model-agnostic; everything the trainer
touches goes through this layer.

- `vfm/omni_mot_model.py` — `OmniMoTModel`, the model the gripperhead recipe trains; it builds the device mesh
  (`ParallelDims` from `utils/vfm/parallelism.py`: FSDP/HSDP plus the context-parallel and CFG-parallel overlay axes).
- `vfm/mot/parallelize_unified_mot.py`, `vfm/mot/context_parallel_utils.py` — FSDP wrapping and context-parallel
  helpers.
- `vfm/utils/motion_loss_weight.py` — per-token video loss weights from ground-truth and predicted motion (`video_motion_weight*` fields of `rectified_flow_training_config`), with per-camera normalization on multi-camera canvases.

### `cosmos_framework/tools/`

In-package CLI utilities (`flops/`, `visualize/`) that import `cosmos_framework.*` internals.

### `cosmos_framework/trainer/`

The training loop itself — gradient accumulation, optimizer step, scheduler step, mixed-precision policy, and the
dispatcher that fires callbacks. Stays narrow on purpose: model details live in `model/`.

### `cosmos_framework/utils/`

Shared low-level helpers (logging, config loading, distributed setup, profiling). Keep this folder *thin* — anything
substantial should grow into its own subpackage.

## Supporting Directories

- `examples/` — runnable end-to-end examples; see `examples/README.md`.
  - `examples/eval_gripperhead_fdm_rollout.py` — open-loop video evaluation of a gripperhead checkpoint (PSNR / SSIM / LPIPS on the `tp0` cell), data-parallel over episodes.
  - `examples/prepare_eval_actions.py` — writes the `actions.npz` the evaluation reads into the leaves of an evaluation set in the training layout.
  - `examples/toml/sft_config/gripperhead_fdm_nano.toml` and `examples/launch_sft_gripperhead_fdm.sh` — the training recipe and its single-node launch script ([Training](./training.md#launch-script)).
  - `examples/robolab_eval/` — RoboLab closed-loop evaluation with world-model previews ([README](../examples/robolab_eval/README.md)):
    - `run_eval.py`, `robolab_eval/` — orchestrator (`check`, `plan`, `calibrate`, `serve`, `stop-servers`, `run`, `status`, `summarize`, `compare`, `archive`);
    - `serve_world_model.py`, `syncworld_server/` — world-model HTTP server (canvas, RoboLab target-to-command conversion, rollout);
    - `policy_harness/` — policy harness: policy interface, world-model client, RoboLab bridge (including the calibration recorder);
    - `scripts/` — harness entry points: episode worker, single run, queue client, calibration recorder;
    - `setup/` — Isaac Sim environment installer and asset download;
    - `configs/` — task set, arms, model, pricing, reference results, site template.
- `cosmos_framework/scripts/` — CLI entry-point scripts (`train.py`, `convert_model_to_dcp.py`, `export_model.py`, `inference.py`, …); invoke as `python -m cosmos_framework.scripts.<name>`. Primary training entry point: `cosmos_framework.scripts.train` driven by a structured, pydantic-validated TOML interface (`--sft-toml=<recipe-toml>`); the recipe lives under [`examples/toml/sft_config/`](../examples/toml/sft_config/) and the schema is defined in [`cosmos_framework/configs/toml_config/sft_config.py`](../cosmos_framework/configs/toml_config/sft_config.py) — see [`docs/training.md`](./training.md).
- `packages/diffusers-cosmos3/` — diffusers plugin that loads Cosmos3 checkpoints; a path dependency of the `train` extra (`pyproject.toml`), used by `cosmos_framework/scripts/convert_model_to_diffusers.py`.
- `inputs/` — sample-argument files (`omni/`, `reasoner/`, `prompt_upsampler/`) of the upstream inference CLI, read by its tests and the Gradio demo.

## Where to Add New Code

| You want to add…                     | Put it in…                                                                                                 |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| A new model architecture             | `cosmos_framework/model/`                                                                                  |
| A new dataset format / augmentation  | `cosmos_framework/data/`                                                                                   |
| A new training recipe                | a TOML under `examples/toml/sft_config/` + an experiment under `cosmos_framework/configs/base/experiment/` |
| A new TOML knob                      | `cosmos_framework/configs/toml_config/sft_config.py` ([how](./sft_config.md#extending-the-schema))         |
| A new training callback              | `cosmos_framework/callbacks/`                                                                              |
| A new checkpoint format or converter | `cosmos_framework/checkpoint/`, or a CLI in `cosmos_framework/scripts/`                                    |
| A new runnable example               | `examples/`                                                                                                |
| A new CLI tool                       | `cosmos_framework/scripts/` (entry points) or `cosmos_framework/tools/` (utilities)                        |
| A new test                           | next to the module, as `<module>_test.py` (pytest collects `*_test.py`, see `.pytest.toml`)                |
