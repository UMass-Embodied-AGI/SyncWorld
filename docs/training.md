# Training Reference

<!--TOC-->

______________________________________________________________________

**Table of Contents**

- [Launch Script](#launch-script)
- [Outputs](#outputs)
- [Parallelism](#parallelism)
- [Resuming and Warm-Starting](#resuming-and-warm-starting)
- [Evaluating Your Own Run](#evaluating-your-own-run)

______________________________________________________________________

<!--TOC-->

[README → Training](../README.md#training) has the launch commands (one GPU, one node, several nodes), the
environment variables and the recipe settings worth deciding on. This page covers what surrounds a run of the
gripperhead recipe, [`gripperhead_fdm_nano.toml`](../examples/toml/sft_config/gripperhead_fdm_nano.toml): the launch
script, the run directory, parallelism, resuming versus warm-starting, and evaluating your own checkpoints. Every
TOML key is documented in [SFT Config Schema](./sft_config.md).

## Launch Script

[`examples/launch_sft_gripperhead_fdm.sh`](../examples/launch_sft_gripperhead_fdm.sh) runs the README's single-node
`torchrun` command. It requires `GRIPPERHEAD_DATA_ROOTS`, `BASE_CHECKPOINT_PATH` and `WAN_VAE_PATH`
([Environment Variables](./environment_variables.md)), passes its arguments through as overrides after `--`, and
reads:

| variable         | default                | meaning                                                                                       |
| ---------------- | ---------------------- | --------------------------------------------------------------------------------------------- |
| `NPROC_PER_NODE` | `1`                    | GPUs on this node                                                                             |
| `SHARD_DEGREE`   | `NPROC_PER_NODE`       | `model.config.parallelism.data_parallel_shard_degree`                                         |
| `OUTPUT_ROOT`    | `<repo>/outputs/train` | run output root; the script sets `IMAGINAIRE_OUTPUT_ROOT` from it and ignores an exported one |
| `MASTER_PORT`    | `29500`                | `torchrun` rendezvous port                                                                    |

```shell
NPROC_PER_NODE=8 ./examples/launch_sft_gripperhead_fdm.sh job.name=gripperhead-8gpu
```

The script starts a single node; for several nodes use the README's `torchrun --nnodes` command.

## Outputs

A run writes to `$IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<name>/`, built from `[job]`. With the README's
`IMAGINAIRE_OUTPUT_ROOT=outputs/train` and the shipped TOML that is
`outputs/train/cosmos3/gripperhead_fdm/gripperhead_fdm_nano/`; `job.name=<name>` replaces the last part. If
`IMAGINAIRE_OUTPUT_ROOT` is unset, runs go to `/tmp/imaginaire4-output`.

```text
<run>/
├── config.yaml, config.pkl         # resolved config: YAML to read, pickle to re-instantiate
├── launch_info.yaml, job_env.yaml  # command line and launch environment
├── checkpoints/
│   ├── latest_checkpoint.txt       # name of the newest checkpoint directory, e.g. iter_000001000
│   └── iter_000000500/             # a DCP checkpoint every [checkpoint].save_iter iterations (500 in the recipe)
│       ├── model/                  # sharded weights (.distcp)
│       ├── optim/  scheduler/  trainer/
│       └── dataloader/             # per-rank dataloader state, when the dataloader keeps any
├── wandb/, wandb_id.txt            # only with job.wandb_mode = "online" or "offline"
└── <callback>/                     # files saved by callbacks that write any
```

No checkpoint is deleted automatically; remove old `iter_*` directories yourself when disk runs short.

## Parallelism

The model is sharded with FSDP over `data_parallel_shard_degree` ranks, and the shard groups are replicated to fill
the job:

```text
data_parallel_replicate_degree × data_parallel_shard_degree = WORLD_SIZE
```

- The shipped TOML sets `data_parallel_shard_degree = 1` for a single GPU. On more GPUs pass the total GPU count, as
  the README commands do (`model.config.parallelism.data_parallel_shard_degree=8` on one node, `=32` on 4 × 8 GPUs);
  `-1` also means `WORLD_SIZE`. Left at `1` on N GPUs, the model and its optimizer state are replicated N times
  instead of sharded.
- The replicate degree is derived, not read from the TOML: the model builds its device mesh with
  replicate = `WORLD_SIZE` ÷ shard degree (`OmniMoTModel.set_up_parallelism`), so the shard degree has to divide
  `WORLD_SIZE`. For example `data_parallel_shard_degree=8` on 32 GPUs gives 4 replicas of an 8-way shard. A shard
  degree larger than `WORLD_SIZE` is clamped to it with a warning.
- `context_parallel_shard_degree` (cp) and `cfg_parallel_shard_degree` (cfgp) are overlay axes: they reuse the same
  ranks instead of taking FSDP slots, and `cp × cfgp` only has to divide `WORLD_SIZE`. cfgp is an inference-time axis
  and must stay `1` in training; the recipe also keeps cp at `1`.
- Compute runs in `[model].precision` (`"bfloat16"` in the recipe).

## Resuming and Warm-Starting

At startup the trainer first looks for `checkpoints/latest_checkpoint.txt` in the job directory
(`$IMAGINAIRE_OUTPUT_ROOT/<project>/<group>/<name>/`):

- **Resume** — the file exists. The run continues from that checkpoint with its weights, optimizer, scheduler and
  iteration. `[checkpoint].load_path` (`BASE_CHECKPOINT_PATH`) is not loaded, but the variable must still point to
  an existing directory. To resume, rerun the same command with the same output root and `job.name`. Any launch into
  a job directory that already holds the file resumes it, so give each new run its own `job.name`.
- **Warm start** — no such file. Only the model weights are loaded from `[checkpoint].load_path`, a directory that
  contains a `model/` subdirectory: the Cosmos3-Nano base or the released checkpoint converted with
  `convert_model_to_dcp` (README → [Continuing from the released checkpoint](../README.md#continuing-from-the-released-checkpoint)),
  or another run's `checkpoints/iter_XXXXXXXXX/`. The iteration counter restarts at 0 with a fresh optimizer and
  scheduler.

A warm start skips the `net_ema.` weights and, unless `gripperhead.resume_action_heads=true`, the action heads, which
then start from a fresh initialization. Set `gripperhead.resume_action_heads=true` whenever `load_path` is a
gripperhead checkpoint (the release or one of your runs), and leave it `false` for the Cosmos3-Nano base. The skip
list is derived from that field after all other overrides, so setting `checkpoint.keys_to_skip_loading` yourself has
no effect on this recipe.

## Evaluating Your Own Run

Export a checkpoint to the same safetensors layout as the release:

```shell
RUN_DIR=outputs/train/cosmos3/gripperhead_fdm/<job.name>
ITER=$(cat $RUN_DIR/checkpoints/latest_checkpoint.txt)

python -m cosmos_framework.scripts.export_model \
    --checkpoint-path $RUN_DIR/checkpoints/$ITER \
    --config-file $RUN_DIR/config.yaml \
    -o $RUN_DIR/model
```

`$RUN_DIR/model` then holds `config.json` and the weights, and the evaluation script reads it like the released
checkpoint ([README → Evaluation](../README.md#evaluation)):

```shell
PYTHONPATH=. torchrun --nproc_per_node=1 examples/eval_gripperhead_fdm_rollout.py \
    --checkpoint $RUN_DIR/model \
    --eval-set ./SyncWorld-Evaluation/evaluation_maniskill \
    --camera-views render_camera_rgb \
    --tag my-run
```

The script also takes a raw iteration directory (`--checkpoint $RUN_DIR/checkpoints/$ITER`) together with
`--base-config-dir`, the directory that holds the base model's `config.json`. The weights are then loaded partially,
because a training checkpoint does not store the frozen vision tower. A run trained with
`gripperhead.use_calibration=false` is evaluated with `--no-use-calibration`.
