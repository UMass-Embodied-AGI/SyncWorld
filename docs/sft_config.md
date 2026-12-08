# SFT Structured-TOML Config Reference

<!--TOC-->

______________________________________________________________________

**Table of Contents**

- [Overview](#overview)
- [TOML at a glance](#toml-at-a-glance)
- [`[job]`](#job)
- [`[model]`](#model)
  - [`[model.ema]`](#modelema)
  - [`[model.parallelism]`](#modelparallelism)
  - [`[model.compile]`](#modelcompile)
  - [`[model.activation_checkpointing]`](#modelactivation_checkpointing)
  - [`[model.tokenizer]` (VFM only)](#modeltokenizer-vfm-only)
  - [`[model.text_tokenizer]` (VFM only)](#modeltext_tokenizer-vfm-only)
  - [`[model.backbone]` (VLM only)](#modelbackbone-vlm-only)
- [`[optimizer]`](#optimizer)
- [`[scheduler]`](#scheduler)
- [`[trainer]`](#trainer)
  - [`[trainer.callbacks.compile_tokenizer]` (VFM only)](#trainercallbackscompile_tokenizer-vfm-only)
  - [`[trainer.callbacks.grad_clip]`](#trainercallbacksgrad_clip)
- [`[checkpoint]`](#checkpoint)
- [`[dataloader_train]`](#dataloader_train)
- [`[gripperhead]` (VFM only)](#gripperhead-vfm-only)
- [Cross-cutting behaviors](#cross-cutting-behaviors)
  - [`"???"` (MISSING) sentinel](#-missing-sentinel)
  - [Env interpolation](#env-interpolation)
  - [VFM ↔ VLM path remaps](#vfm--vlm-path-remaps)
  - [Out-of-schema knobs (Hydra tail overrides)](#out-of-schema-knobs-hydra-tail-overrides)
  - [Loading flow](#loading-flow)
- [Extending the schema](#extending-the-schema)

______________________________________________________________________

<!--TOC-->

## Overview

The shipped recipe, [`examples/toml/sft_config/gripperhead_fdm_nano.toml`](../examples/toml/sft_config/gripperhead_fdm_nano.toml), and any other file passed to `--sft-toml` is parsed against the pydantic schema [`SFTExperimentConfig`](../cosmos_framework/configs/toml_config/sft_config.py). Each top-level TOML section (`[job]`, `[model]`, …) maps to one sub-model in that file. The schema is strict — every sub-model sets `extra="forbid"`, so an unknown key raises `ValidationError` before training starts (typo guard).

After validation, the TOML dict is converted to a Hydra override list by [`build_hydra_overrides`](../cosmos_framework/configs/toml_config/toml_config_helper.py) (see [VFM ↔ VLM path remaps](#vfm--vlm-path-remaps)), and `load_experiment_from_toml(...)` loads the base config (chosen by `[job].task`) and applies the overrides via Hydra. Trailing CLI overrides passed after `--` to `cosmos_framework.scripts.train` are appended after the TOML values, so they win over them.

Only the keys a TOML actually contains become overrides: a key it omits keeps the value set by the experiment Python, so the *default* columns below are the schema's defaults, not necessarily what a run uses. `[gripperhead]` is the exception — its schema defaults are the shipped recipe and the whole block is always emitted, apart from empty path fields (see [Loading flow](#loading-flow)).

## TOML at a glance

```toml
[job]                                # run identity + base-config / experiment selector
[model]                              # top-level model knobs
[model.ema]                          # EMA tracking of generation-pathway weights
[model.parallelism]                  # FSDP / context-parallel / CFG-parallel topology
[model.compile]                      # torch.compile knobs
[model.activation_checkpointing]     # AC mode + recompute knobs
[model.tokenizer]                    # VFM only: Wan VAE
[model.text_tokenizer]               # VFM only: text tokenizer / processor assets
[model.backbone]                     # VLM only: backbone HF id + optional safetensors path
[optimizer]                          # AdamW
[optimizer.lr_multipliers]           # optional per-substring lr multipliers
[scheduler]                          # LambdaLinear / LambdaCosine
[trainer]                            # max_iter, grad_accum, logging
[trainer.callbacks.compile_tokenizer]  # VFM only
[trainer.callbacks.grad_clip]        # clip_norm + force_finite
[checkpoint]                         # load_path, save_iter, key-skip blocklist
[dataloader_train]                   # top-level scalars only
[gripperhead]                        # VFM only: gripperhead recipe (defaults = shipped recipe)
```

The full pipeline (dataloader class, dataset wiring, model_instance LazyCall, etc.) lives in the experiment Python module that `[job].experiment` names — for the shipped recipe [`cosmos_framework/configs/base/experiment/action/posttrain_config/gripperhead_fdm_nano.py`](../cosmos_framework/configs/base/experiment/action/posttrain_config/gripperhead_fdm_nano.py). (The upstream vision SFT experiments are under `configs/base/experiment/sft/`, the VLM ones under `configs/base/vlm/experiment/`.) The TOML only surfaces values the recipe author wants users to tune.

## `[job]`

Run identity + meta-fields that pick the Hydra config tree to load.

| field        | default      | description                                                                                                                                                                                                                          |
| ------------ | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `task`       | `"vfm"`      | **META** — chooses which `make_config()` to call: `"vfm"` → `cosmos_framework/configs/base/config.py`, `"vlm"` → `cosmos_framework/configs/base/vlm/config.py`. Also picks the path-remap rules in `toml_config_helper.PATH_REMAPS`. |
| `experiment` | `""`         | **META** — names the Hydra experiment LazyDict registered in `ConfigStore` under `experiment/<name>`. Resolved at load time via `experiment=<name>` (e.g. `gripperhead_fdm_nano`).                                                   |
| `project`    | `""`         | W&B project (team-level bucket). Flows to `config.job.project`.                                                                                                                                                                      |
| `group`      | `""`         | W&B sub-label for clustering related runs (e.g. `"gripperhead_fdm"`). Flows to `config.job.group`.                                                                                                                                   |
| `name`       | `""`         | W&B run name; forms part of the output dir `$IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<name>/`. Leave empty (or use `${now:%Y-%m-%d}_${now:%H-%M-%S}`) for auto-timestamped subdir.                                                  |
| `wandb_mode` | `"disabled"` | `"online"` (real-time, needs `WANDB_API_KEY`), `"offline"` (log locally, sync later via `wandb sync`), or `"disabled"`.                                                                                                              |

## `[model]`

Top-level model knobs. Lands at `model.config.*` on VFM and on VLM; sub-tree paths are remapped per the [VFM ↔ VLM path remaps](#vfm--vlm-path-remaps).

| field                          | default                                                         | description                                                                                                                                                                                                                            |
| ------------------------------ | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_num_tokens_after_packing` | `13312`                                                         | Token-packing target: max tokens after sequence packing. `-1` disables the cap. **VFM only** — VLM uses `data_setting.max_tokens` (tail override).                                                                                     |
| `joint_attn_implementation`    | `"two_way"`                                                     | VFM attention layout: `"two_way"` (U/G blocks with cross-attention), `"three_way"` (adds sparsity-aware third block — NATTEN), or `"flex"` (legacy). **VFM only.**                                                                     |
| `attn_implementation`          | `"cosmos"`                                                      | VLM HF attention impl: `"cosmos"` (NATTEN/Blackwell-FMHA wrapper), `"flash_attention_2"`, `"sdpa"`, or `"eager"`. **VLM only.**                                                                                                        |
| `lora_enabled`                 | `false`                                                         | Inject LoRA adapters into the generation pathway BEFORE FSDP wraps the network. Pair with `optimizer.keys_to_select=["lora_"]` and `checkpoint.keys_to_skip_loading=[…, "lora_"]`. The gripperhead recipe leaves it off. **VFM only.** |
| `lora_rank`                    | `16`                                                            | LoRA rank `r`. Adapter shape is (rank × hidden_dim) per target module. Typical: 4 / 8 / 16 / 32.                                                                                                                                       |
| `lora_alpha`                   | `32`                                                            | LoRA scaling factor. Effective magnitude is `alpha / rank`; rank=16 alpha=32 → 2× scale.                                                                                                                                               |
| `lora_target_modules`          | `"q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen"` | Comma-separated substrings of param names that receive an adapter. Default targets the four MoE-gen projection matrices.                                                                                                               |
| `precision`                    | `"bfloat16"`                                                    | Compute dtype for forward/backward (`MixedPrecisionPolicy.param_dtype`). `"bfloat16"` is standard for Hopper/Blackwell. (Was `[model.parallelism].precision` before the `ParallelismConfig` split.)                                    |

### `[model.ema]`

Exponential Moving Average of generation-pathway weights. Lands at `model.config.ema.*` on both VFM and VLM. When enabled, the trainer keeps a second fp32 copy of trainable params updated as `ema_w = (1 - rate^k) · w_curr + rate^k · ema_w_prev`. EMA weights are used for inference; live weights keep training.

| field             | default | description                                                                                                                                                         |
| ----------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `enabled`         | `true`  | Turn EMA tracking on/off. Full fine-tunes typically enable it; LoRA recipes leave it off because the adapter weights are tiny. The gripperhead recipe sets `false`. |
| `rate`            | `0.1`   | Base EMA decay. Lower = slower decay = EMA tracks live weights more tightly. Per-step rate is ramped by the iteration counter so the EMA "warms up" from init.      |
| `iteration_shift` | `0`     | Step offset added before computing the warmup ramp. Use a positive value when resuming so the EMA doesn't reset to "early-iter" decay strength.                     |

### `[model.parallelism]`

FSDP / context-parallel / classifier-free-guidance topology. Lands at `model.config.parallelism.*` on both VFM and VLM.

| field                            | default | description                                                                                                                                                                                                       |
| -------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data_parallel_shard_degree`     | `-1`    | FSDP shard degree. `-1` = `WORLD_SIZE`; must divide `WORLD_SIZE`; a larger value is clamped to `WORLD_SIZE` with a warning. The gripperhead recipe sets `1` (single GPU) — pass the GPU count for multi-GPU runs. |
| `data_parallel_replicate_degree` | `1`     | HSDP outer replicate degree. Read by the VLM model only: the VFM model (`OmniMoTModel`, used by the gripperhead recipe) derives it as `WORLD_SIZE ÷ data_parallel_shard_degree`.                                  |
| `context_parallel_shard_degree`  | `1`     | Splits the sequence dimension across this many ranks so long-context models fit in memory. Overlay axis (see below).                                                                                              |
| `cfg_parallel_shard_degree`      | `1`     | Splits the duplicated conditional/unconditional CFG forward across ranks. Inference-time axis: must be `1` for training.                                                                                          |

The data-parallel axes partition the ranks: `data_parallel_replicate_degree × data_parallel_shard_degree = WORLD_SIZE`. Context parallelism and CFG parallelism are overlay axes that reuse the same ranks instead of consuming FSDP slots; `context_parallel_shard_degree × cfg_parallel_shard_degree` only has to divide `WORLD_SIZE` ([`ParallelDims`](../cosmos_framework/utils/vfm/parallelism.py); see also [Training → Parallelism](./training.md#parallelism)).

### `[model.compile]`

`torch.compile` knobs. Lands at `model.config.compile.*` on both VFM and VLM. Both fields used to live on `[model.parallelism]` — the rename is the only behavior change.

| field             | default | description                                                                                                                                                                |
| ----------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `enabled`         | `false` | `torch.compile` the network. (Was `[model.parallelism].use_torch_compile`.) Big speedup on stable shapes; conflicts with some custom CUDA kernels and deterministic modes. |
| `compile_dynamic` | `true`  | When `enabled=true`, recompile per-shape rather than specializing for a single static shape. Required for the `compile_tokenizer` callback's progressive warmup.           |

### `[model.activation_checkpointing]`

Recompute activations during backward to trade FLOPs for memory. Lands at `model.config.activation_checkpointing.*` on both VFM and VLM.

| field                | default     | description                                                                                                                                                                                      |
| -------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mode`               | `"full"`    | `"selective"` (per-op SAC — keep matmuls/FMHA, recompute the rest; MoT path only), `"full"` (checkpoint each whole transformer block), or `"none"` (no checkpointing — fastest, highest memory). |
| `save_ops_regex`     | `["fmha"]`  | Regex patterns for ops to KEEP saved under `mode="selective"`. Ignored in `"full"`/`"none"`. Default keeps flash/multi-head-attention outputs.                                                   |
| `preserve_rng_state` | `true`      | Stash + restore CUDA RNG across recompute boundaries. Required for deterministic equivalence with the non-checkpointed path; small slowdown.                                                     |
| `determinism_check`  | `"default"` | Forwarded to `torch.utils.checkpoint`. `"default"` disables the extra determinism check; `"match"` cross-checks recomputed activations against the original (debug-only, very slow).             |

### `[model.tokenizer]` (VFM only)

Video tokenizer (VAE) settings. **VLM skips this sub-tree** (path-remap blocks it).

| field      | default                                                | description                                                                                                             |
| ---------- | ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `vae_path` | `"pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth"` | Path to `Wan2.2_VAE.pth`. SFT recipes typically pass this via env interpolation: `vae_path = "${oc.env:WAN_VAE_PATH}"`. |

### `[model.text_tokenizer]` (VFM only)

Text tokenizer / processor of the VLM backbone — a different node from the video tokenizer above. Lands at `model.config.vlm_config.tokenizer.*` on VFM; **VLM skips this sub-tree**.

| field                   | default | description                                                                                                                                                                                                                                                                 |
| ----------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pretrained_model_name` | `null`  | Hugging Face repo id or local directory holding the text-tokenizer / processor files; omitted = keep the experiment's tokenizer. The gripperhead recipe sets `"${oc.env:QWEN3VL_ASSETS,Qwen/Qwen3-VL-8B-Instruct}"`: a local copy for offline runs, otherwise the Hub repo. |

### `[model.backbone]` (VLM only)

Foundation backbone settings. **VFM skips this sub-tree** — VFM keeps its backbone wiring inline in the experiment Python (`vlm_config.model_instance`).

| field              | default           | description                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------ | ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_name`       | `"???"` (MISSING) | HF repo ID or local snapshot path of the VLM backbone (e.g. `"Qwen/Qwen3-VL-8B-Instruct"`). Drives `AutoConfig` + `AutoModel` selection (architecture). Remapped to `model.config.policy.backbone.model_name`.                                                                                                                                                                                                  |
| `safetensors_path` | `"???"` (MISSING) | Optional local path to a `.safetensors` file (or directory) used for weight loading. When set, overrides the auto-downloaded snapshot under `model_name`; the architecture is still driven by `model_name`. Useful for pointing at a converted/finetuned checkpoint while keeping the public HF `model_name` for tokenizer/architecture discovery. Remapped to `model.config.policy.backbone.safetensors_path`. |

## `[optimizer]`

AdamW-family optimizer parameters. Same shape on VFM and VLM (`eps` skipped on VLM).

| field            | default       | description                                                                                                                                                                           |
| ---------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `betas`          | `[0.9, 0.99]` | Adam β1, β2 — gradient and squared-gradient EMAs. Standard pair is `(0.9, 0.999)`; SFT recipes commonly use `(0.9, 0.99)` or `(0.9, 0.95)` for tighter tracking of recent gradients.  |
| `eps`            | `1.0e-8`      | Adam numerical-stability epsilon. `1e-8` is PyTorch default; `1e-6` is sometimes used in bf16 to avoid underflow in the squared-gradient denominator. **VFM only.**                   |
| `fused`          | `true`        | Use the fused AdamW kernel. Faster on modern GPUs; slightly different numerical behavior vs the foreach implementation.                                                               |
| `keys_to_select` | `[]`          | Substring allowlist for params that the optimizer trains. Empty = train everything. `["lora_"]` = LoRA-only fine-tune (freezes everything except adapters).                           |
| `lr`             | `2.0e-4`      | Base learning rate.                                                                                                                                                                   |
| `lr_multipliers` | `{}`          | Per-param-group LR multipliers (`<substring> = <multiplier>`). E.g. `action_modality_embed = 5.0` gives that param group 5× the base lr. Substrings not in the dict default to `1.0`. |
| `weight_decay`   | `0.0`         | AdamW decoupled weight decay. `0` disables.                                                                                                                                           |

## `[scheduler]`

LambdaLinear / LambdaCosine LR scheduler. All four `f_*` values are **ratios of `optimizer.lr`** — effective LR at the corresponding milestone = `lr × f_x`. Each list has one entry per scheduler cycle.

| field                | default    | description                                                                                                                                   |
| -------------------- | ---------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `cycle_lengths`      | `[20000]`  | Length of each cycle in optimizer steps. With one entry, the scheduler completes one full warmup→peak→trough cycle over that many iterations. |
| `f_max`              | `[1.0]`    | Peak LR multiplier reached at the end of warmup.                                                                                              |
| `f_min`              | `[0.0]`    | Final LR multiplier at the end of each cycle (the "floor"). For LambdaCosine the LR decays toward `lr × f_min`.                               |
| `f_start`            | `[1.0e-6]` | Initial LR multiplier at step 0, before warmup ramps up.                                                                                      |
| `verbosity_interval` | `0`        | How often the scheduler logs current LR (in optimizer steps). `0` = silent. **VFM only.**                                                     |
| `warm_up_steps`      | `[100]`    | Linear warmup duration in optimizer steps. LR ramps from `lr × f_start` to `lr × f_max` linearly before cosine/linear decay begins.           |

## `[trainer]`

| field                     | default  | description                                                                                                                         |
| ------------------------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `distributed_parallelism` | `"fsdp"` | Distributed strategy. `"fsdp"` is the only supported value today.                                                                   |
| `grad_accum_iter`         | `1`      | Micro-batches accumulated before each `optimizer.step()`. Effective global batch = `grad_accum_iter × per-rank batch × world_size`. |
| `logging_iter`            | `50`     | Console / W&B log frequency (in optimizer steps).                                                                                   |
| `max_iter`                | `500`    | Total number of optimizer steps the run will execute.                                                                               |

### `[trainer.callbacks.compile_tokenizer]` (VFM only)

Lazy `torch.compile` of the VAE tokenizer once shapes stabilize. **VLM skips this** — no tokenizer to compile.

| field                      | default | description                                                                                                                                                                                                                                               |
| -------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `enabled`                  | `true`  | Master switch for the callback.                                                                                                                                                                                                                           |
| `compile_after_iterations` | `3`     | Wait this many training iterations after start before triggering the compile (lets one-shot init / dataloader settle).                                                                                                                                    |
| `warmup_resolutions`       | `null`  | Resolutions to "prime" the compile cache with. The callback runs the tokenizer once per listed resolution so the compiled graph for each is ready before training hits it. `null` = use whatever resolutions the tokenizer's `encode_chunk_frames` knows. |

### `[trainer.callbacks.grad_clip]`

| field          | default | description                                                                                                                                        |
| -------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `clip_norm`    | `1.0`   | Maximum global L2 norm of the gradient. Steps with a larger norm are rescaled so `‖grad‖ ≤ clip_norm`.                                             |
| `force_finite` | `true`  | When `true`, replace NaN/Inf grads with zero before the step (treats them as no-op rather than crashing). VFM default `true`; VLM default `false`. |

## `[checkpoint]`

Resume + save policy. Lands at `config.checkpoint.*`.

| field                  | default           | description                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ---------------------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `keys_to_skip_loading` | `[]`              | Substring blocklist applied on a warm start. Any tensor whose FQN contains one of these substrings is skipped (kept at fresh init). Used to mask EMA / LoRA / action tensors when warm-starting from a checkpoint that doesn't have them. For the gripperhead recipe it is derived from `[gripperhead].resume_action_heads` and appended last, so a value set here or on the command line is replaced.                                                                                 |
| `load_path`            | `"???"` (MISSING) | Directory a new run warm-starts from; it holds a `model/` subdirectory (a checkpoint converted with `convert_model_to_dcp`, or another run's `checkpoints/iter_XXXXXXXXX/`). Not loaded when the job directory already has `checkpoints/latest_checkpoint.txt` — the run then resumes ([Training → Resuming and Warm-Starting](./training.md#resuming-and-warm-starting)). Typically set via env interpolation `"${oc.env:BASE_CHECKPOINT_PATH}"` in the TOML, or a CLI tail override. |
| `save_iter`            | `100`             | Save a new checkpoint every N optimizer steps (`500` in the gripperhead recipe).                                                                                                                                                                                                                                                                                                                                                                                                       |

## `[dataloader_train]`

Top-level dataloader scalars only. The dataloader's class (LazyCall) and full pipeline wiring (datasets, packers, …) stay in the experiment Python — they vary too much between VFM `IterativeJointDataLoader`, `PackingDataLoader`, and VLM `DataPackerDataLoader` to model uniformly.

| field                   | default | description                                                                                                                                                                                                                                 |
| ----------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_samples_per_batch` | `null`  | Cap on samples per micro-batch. Remapped to `max_batch_size` on the VLM `DataPackerDataLoader`. `null` = no per-count cap (the packer's token budget is what limits batch size).                                                            |
| `max_sequence_length`   | `null`  | Cap on tokens per packed sequence. Remapped to `max_tokens` on the VLM `DataPackerDataLoader`. `null` = no per-token cap.                                                                                                                   |
| `max_caption_tokens`    | `null`  | Per-caption token cap of the upstream vision SFT experiments: routed to their caption dataset node `dataloader_train.dataloader.datasets.video.dataset.max_caption_tokens`, which the gripperhead dataloader does not have. Skipped on VLM. |
| `seed`                  | `42`    | Dataloader RNG seed. **VFM only** — skipped on VLM (DataPackerDataLoader has no `seed` ctor kwarg).                                                                                                                                         |

## `[gripperhead]` (VFM only)

The gripperhead recipe ([`GripperheadConfig`](../cosmos_framework/configs/toml_config/sft_config.py), used by the `gripperhead_fdm_nano` experiment). Unlike the other sections, **the schema defaults are the shipped recipe**: `load_experiment_from_toml` emits the fully populated block (TOML values merged over the defaults), so a partial TOML still trains the reference recipe, and `gripperhead.<field>=<value>` CLI overrides go through the same routing and derived values. [`gripperhead_fdm_nano.toml`](../examples/toml/sft_config/gripperhead_fdm_nano.toml) spells every field out; `gripperhead_recipe_defaults_test.py` pins schema == dataset factory defaults == TOML.

The shipped defaults train from the public Cosmos3-Nano base (fresh action heads, EMA off via `[model.ema] enabled = false`) on a three-camera strip canvas with command actions:

| group        | fields (default)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| data         | `roots` (`${oc.env:GRIPPERHEAD_DATA_ROOTS}`), `resolution` (`512`; single-camera layouts or `multiview_cell_size = 0` only), `episodes_cache_path` (`null`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| task         | `task_mode` (`"forward_dynamics"` \| `"inverse_dynamics"` \| `"joint"`), `joint_p_inverse` (`0.5`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| horizon      | `num_history` (`25`, 1 or 4n+1), `history_stride` (`3`), `num_pred` (`16`, 4n), `history_min` (`9`), `future_min` (`5`), `p_include_history` (`0.75`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| views        | `multiview_layout` (`"strip"`; `"none"` = single camera), `multiview_cell_size` (`512`), `multiview_cell_aspect` (`"4x3"`) → 1536x384 canvas of [third-person, third-person, wrist]; `multiview_max_third_person` (`2`), `multiview_shuffle` (`"third_person"`), `multiview_p_drop1` / `_p_drop2` (`0.1` / `0.05`), `multiview_random_crop_y` (`true`), `multiview_crop_y_range_third_person` (`[0.3, 0.65]`), `multiview_crop_y_range_wrist` (`[0.5, 1.0]`), `multiview_wrist_crop_y` (`1.0`), `use_wrist` (`false`; single-view `[main \| wrist]`, needs `multiview_layout = "none"`). Single-camera layouts also need `video_motion_weight_norm = "item"`, and the shipped evaluation script scores the three-camera canvas only |
| actions      | `action_source` (`"command"`: controller commands from `physical_state.npz`, else pose-derived pseudo-commands; `"pose"`: realized pose deltas), `action_pose_convention` (`"backward_framewise"`), `action_rotation_format` (`"euler_xyz"`), `action_translation_scale` (`100.0`, m → cm), `action_rotation_scale` (`57.2958`, rad → deg), `p_null_action` (`0.1`)                                                                                                                                                                                                                                                                                                                                                                 |
| calibration  | `use_calibration` (`true`), `calib_segments` (`12`), `calib_seg_len` (`5`), `calib_frame_interval` (`3`), `p_include_calibration` (`0.9`), `calib_positive_body_actions` (`false`; the evaluation script always uses `false`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| augmentation | `p_pose_axis_aug` (`0.9`), `axis_aug_mode` (`"all"`), `photometric_aug` (`true`), `contact_bias_prob` (`0.5`), `include_counterfactual` (`true`), `include_perturb` (`true`), `cf_breakpoint_anchor` (`true`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| distillation | `p_mask_history` (`0.0`), `lambda_cons` (`0.0`, off), `p_cons` (`0.5`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| losses       | `action_loss_weight` (`0.05`), `gripper_loss_weight` (`1.0`), `video_motion_weight` (`"anchor_pixel_diff_union_pred"`; `"none"` = unweighted), `video_motion_weight_norm` (`"view"`), `video_motion_weight_floor` (`0.2`), `video_motion_weight_threshold` (`0.05`), `video_motion_weight_pred_threshold` (`0.4`)                                                                                                                                                                                                                                                                                                                                                                                                                   |
| checkpoint   | `resume_action_heads` (`false`; `true` inherits the action heads from `checkpoint.load_path`, e.g. when continuing from the released checkpoint)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

Routing (`PATH_REMAPS`): fields land on the dataset node `dataloader_train.dataloader.datasets.gripperhead.dataset.*`; short names map to the dataset kwargs (`num_history` → `num_history_frames`, `num_pred` → `num_pred_frames`, `history_stride` → `history_frame_stride`, `history_min` / `future_min` → `*_frames`, `calib_segments` → `calib_num_segments`, `photometric_aug` → `photometric_aug_enabled`). The loss fields go to `model.config.rectified_flow_training_config.*` (`lambda_cons` / `p_cons` → `distill_lambda_cons` / `distill_p_cons`, `video_motion_weight*` unchanged).

Derived values (`gripperhead_derived_overrides`, appended after the TOML and CLI overrides):

- dataset `axis_aug_enabled` ← `p_pose_axis_aug > 0`;
- `model.config.tokenizer.encode_exact_durations` ← `num_pred + 1`, `num_history`, `calib_seg_len` (`[5,17,25]`);
- `checkpoint.keys_to_skip_loading` ← `resume_action_heads` (`net_ema.` always, plus the action heads when `false`);
- `video_motion_weight_view_{layout,slots,cell_aspect}` ← `multiview_layout`, `multiview_max_third_person`, `multiview_cell_aspect` (`"strip"`, `3`, `"4x3"`), so per-view loss normalization always matches the tiled canvas. `video_motion_weight_norm = "view"` therefore needs a multiview layout; use `"item"` with `multiview_layout = "none"`.

## Cross-cutting behaviors

### `"???"` (MISSING) sentinel

A value equal to the literal string `"???"` — the OmegaConf MISSING sentinel — is never emitted as an override (see `_emit_with_remap` in `toml_config_helper.py`), so the experiment Python's value (or its Hydra base config's) stands instead of being overwritten. The schema uses it as the default of fields the user has to supply, typically through env interpolation:

- `[checkpoint].load_path`
- `[model.backbone].model_name`
- `[model.backbone].safetensors_path`

### Env interpolation

The gripperhead recipe takes its paths — and only its paths — from the environment, so the same TOML works across filesystems ([Environment Variables](./environment_variables.md)):

```toml
[model.tokenizer]
vae_path = "${oc.env:WAN_VAE_PATH}"

[model.text_tokenizer]
pretrained_model_name = "${oc.env:QWEN3VL_ASSETS,Qwen/Qwen3-VL-8B-Instruct}"   # default after the comma

[checkpoint]
load_path = "${oc.env:BASE_CHECKPOINT_PATH}"

[gripperhead]
roots = "${oc.env:GRIPPERHEAD_DATA_ROOTS}"
```

### VFM ↔ VLM path remaps

The same TOML key lands at different Hydra paths depending on `[job].task`:

| TOML path                                                                                | VFM (`task="vfm"`) Hydra path                                           | VLM (`task="vlm"`) Hydra path             |
| ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ----------------------------------------- |
| `model.<X>`                                                                              | `model.config.<X>`                                                      | `model.config.<X>`                        |
| `model.parallelism.*`                                                                    | `model.config.parallelism.*`                                            | `model.config.parallelism.*`              |
| `model.compile.*`                                                                        | `model.config.compile.*`                                                | `model.config.compile.*`                  |
| `model.activation_checkpointing.*`                                                       | `model.config.activation_checkpointing.*`                               | `model.config.activation_checkpointing.*` |
| `model.precision`                                                                        | `model.config.precision`                                                | `model.config.precision`                  |
| `model.attn_implementation`                                                              | *(skipped — VLM-only)*                                                  | `model.config.policy.attn_implementation` |
| `model.backbone.*`                                                                       | *(skipped — VLM-only)*                                                  | `model.config.policy.backbone.*`          |
| `model.ema.*`                                                                            | `model.config.ema.*`                                                    | `model.config.ema.*`                      |
| `model.tokenizer.*`                                                                      | `model.config.tokenizer.*`                                              | *(skipped — VFM-only)*                    |
| `model.text_tokenizer.*`                                                                 | `model.config.vlm_config.tokenizer.*`                                   | *(skipped — VFM-only)*                    |
| `model.{max_num_tokens_after_packing, joint_attn_implementation, lora_*}`                | passes through                                                          | *(skipped — VFM-only)*                    |
| `dataloader_train.max_samples_per_batch`                                                 | passes through                                                          | `dataloader_train.max_batch_size`         |
| `dataloader_train.max_sequence_length`                                                   | passes through                                                          | `dataloader_train.max_tokens`             |
| `dataloader_train.max_caption_tokens`                                                    | `dataloader_train.dataloader.datasets.video.dataset.max_caption_tokens` | *(skipped — VFM-only)*                    |
| `dataloader_train.seed`                                                                  | passes through                                                          | *(skipped — VLM has no seed kwarg)*       |
| `optimizer.eps`, `scheduler.verbosity_interval`, `trainer.callbacks.compile_tokenizer.*` | passes through                                                          | *(skipped — VLM has no analog)*           |
| `gripperhead.*`                                                                          | the gripperhead dataset / loss nodes ([routing](#gripperhead-vfm-only)) | *(skipped — VFM-only recipe)*             |

Authoritative source: `PATH_REMAPS` in [`toml_config_helper.py`](../cosmos_framework/configs/toml_config/toml_config_helper.py).

### Out-of-schema knobs (Hydra tail overrides)

A few useful knobs aren't currently modeled by `SFTExperimentConfig` because they're either niche or experiment-specific. Pass them as trailing `key.path=value` positionals after `--`:

| key                       | purpose                                                                             | used by                                                                   |
| ------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `data_setting.max_tokens` | VLM token-packing cap (the VLM analogue of `[model].max_num_tokens_after_packing`). | the VLM experiments under `cosmos_framework/configs/base/vlm/experiment/` |

### Loading flow

`load_experiment_from_toml(toml_path, extra_overrides)` (in `sft_config.py`) is the end-to-end loader. It:

1. Reads the TOML with `tomllib`.
2. Validates the parsed dict against `SFTExperimentConfig` (raises `ValidationError` on unknown keys).
3. Picks the base config from `[job].task`: `TASK_TO_BASE_CONFIG["vfm"|"vlm"]`.
4. Splits `extra_overrides` (the CLI tail): `gripperhead.<field>=<value>` entries are validated against `GripperheadConfig` and folded into the recipe; the rest are kept as they are.
5. For a gripperhead recipe, replaces `[gripperhead]` with the fully populated, validated block (TOML values and the folded CLI values over the schema defaults).
6. Calls `build_hydra_overrides(raw)` to produce a `["--", "experiment=<name>", "k.p=v", …]` list from the keys present in the TOML, with per-task remaps applied and MISSING values filtered.
7. Appends the remaining CLI overrides, so they take precedence over the TOML.
8. For a gripperhead recipe, appends `gripperhead_derived_overrides(...)` last, so the derived values always follow the final recipe.
9. Calls `cosmos_framework.utils.config.load_config(base_config_path, overrides)`, which imports the base config module (running `make_config()` to register every config group and import every experiment module's `cs.store(group="experiment", …)`), then runs `override(config, overrides)` — Hydra `compose` resolves the `experiment=<name>` selector against `ConfigStore` and applies the dotted-path overrides.

The returned `Config` is ready for `launch()`.

## Extending the schema

To surface a new knob in the TOML:

1. **Add a `Field(default=…, description="…")` line** to the relevant sub-model in `cosmos_framework/configs/toml_config/sft_config.py`. Outside `[gripperhead]` the default only documents the field — a key the TOML omits is not emitted. Inside `[gripperhead]` the default *is* the recipe; use `"???"` there for a value that must fall through to the experiment Python.
2. **(Per-task wiring only)** If the new key needs to land at a different Hydra path on VFM vs VLM, or should be skipped on one task, add an entry to `PATH_REMAPS` in `cosmos_framework/configs/toml_config/toml_config_helper.py`. Plain pass-through doesn't need a remap.
3. **(`[gripperhead]` fields)** Spell the field out in [`gripperhead_fdm_nano.toml`](../examples/toml/sft_config/gripperhead_fdm_nano.toml) and give the dataset factory the same default: `gripperhead_recipe_defaults_test.py` fails if the schema, the factory and the TOML disagree.

`extra="forbid"` on every sub-model means **forgetting step 1 will make any TOML that uses the new key fail validation with a clear error**, so the schema can't silently diverge from real usage.
