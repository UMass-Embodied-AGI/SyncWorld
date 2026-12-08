# FAQ

Answers to recurring questions about installing SyncWorld and running it. Installation errors are covered in
[Setup → Troubleshooting](./setup.md#troubleshooting).

---

## Table of Contents

- [Setup and Installation](#setup-and-installation)
- [Disk Space](#disk-space)
- [Launching](#launching)
- [Training](#training)

---

## Setup and Installation

### Q: Which CUDA build should I install?

CUDA 13.0 (`--group=cu130-train`) is recommended; use `--group=cu128-train` if the driver supports CUDA 12.8 but not
13.0. On aarch64, use `cu130-train` ([Setup → CUDA Variants](./setup.md#cuda-variants)). `nvidia-smi` shows the newest
CUDA version the driver supports (top right); `python -c "import torch; print(torch.version.cuda)"` shows the
installed build. Switching builds is the install command with the other group:

```shell
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --frozen --extra train --group=cu128-train
```

### Q: The install or the first import fails

[Setup → Troubleshooting](./setup.md#troubleshooting) covers the common cases:

- `ImportError: cannot import name '_functionalization' from 'torch._C'`: clear `LD_LIBRARY_PATH`.
- `ModuleNotFoundError`: activate the environment and re-sync with `--reinstall`.
- Driver/CUDA mismatch errors: re-sync with the group the driver supports.

---

## Disk Space

### Q: How much disk space do I need?

About 60 GB for the environment, plus what you download and write:

- **Evaluation:** the released checkpoint, the Wan2.2 VAE (~2.8 GB), the Cosmos3-Nano processor files (~12 MB) and
  the evaluation sets (~180 MB).
- **Training:** the starting checkpoint converted to DCP (~30 GB for the release) and, under
  `IMAGINAIRE_OUTPUT_ROOT`, one DCP checkpoint every `[checkpoint].save_iter` iterations (500 in the recipe). None of
  them is deleted automatically.

Downloads made without `--local-dir` go to the Hugging Face cache (`HF_HOME`, default `~/.cache/huggingface`): for
example the Qwen3-VL tokenizer when `QWEN3VL_ASSETS` is unset, or Cosmos3-Nano when you convert the base. uv keeps the
wheels it downloads in `UV_CACHE_DIR` (default `~/.cache/uv`). Point these variables, and `IMAGINAIRE_OUTPUT_ROOT`, at
a disk with room ([Environment Variables](./environment_variables.md)).

---

## Launching

### Q: I get `torch.distributed.DistNetworkError: ... port: 29500 ... EADDRINUSE, address already in use`

`torchrun` uses port 29500 for its rendezvous unless told otherwise, so a second job on the same node collides with
the first. Pass a free port with `--master_port`, placed before `-m` or the script path (it is a `torchrun` option):

```shell
IMAGINAIRE_OUTPUT_ROOT=outputs/train \
torchrun --nproc_per_node=8 --master_port=29501 -m cosmos_framework.scripts.train \
    --sft-toml=examples/toml/sft_config/gripperhead_fdm_nano.toml \
    -- model.config.parallelism.data_parallel_shard_degree=8 \
       job.name=gripperhead-second-run
```

The evaluation script takes the same `torchrun` option, and the launch script reads `MASTER_PORT`:

```shell
PYTHONPATH=. torchrun --nproc_per_node=1 --master_port=29502 examples/eval_gripperhead_fdm_rollout.py ...
MASTER_PORT=29501 ./examples/launch_sft_gripperhead_fdm.sh
```

Give each concurrent job on a node its own port. For a single-node job, `torchrun --standalone` picks a free port by
itself.

---

## Training

### Q: `torch.cuda.OutOfMemoryError` during training

Try, in order:

1. **Reduce allocator fragmentation** — usually the cheapest fix:

   ```shell
   export PYTORCH_ALLOC_CONF=expandable_segments:True
   ```

2. **Shard across all GPUs.** The recipe ships with `data_parallel_shard_degree = 1`, so on several GPUs without an
   override every GPU holds the whole model and optimizer state. Pass the total GPU count, as the README commands do
   (`-- model.config.parallelism.data_parallel_shard_degree=8`); see [Training → Parallelism](./training.md#parallelism).

3. **Fewer samples per micro-batch.** Lower `dataloader_train.max_samples_per_batch` (4 per GPU in the recipe; the
   README's single-GPU smoke test uses 1). The global batch is
   `max_samples_per_batch × WORLD_SIZE × trainer.grad_accum_iter`, so raise `trainer.grad_accum_iter` by the same
   factor to keep it.

4. **Keep activation checkpointing on.** The recipe already sets `[model.activation_checkpointing] mode = "full"`;
   make sure no override turned it off.
