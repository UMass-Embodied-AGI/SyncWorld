# Environment Variables

## Recipe and Evaluation Paths

Read by the recipe ([`gripperhead_fdm_nano.toml`](../examples/toml/sft_config/gripperhead_fdm_nano.toml)) and the
evaluation script:

- `GRIPPERHEAD_DATA_ROOTS`: Comma-separated training data roots (`[gripperhead].roots`); see [Gripperhead episode format](./dataset_gripperhead.md).
- `BASE_CHECKPOINT_PATH`: DCP checkpoint a new run warm-starts from (`[checkpoint].load_path`): the Cosmos3-Nano base, the converted release, or another run's `checkpoints/iter_XXXXXXXXX/` ([Training → Resuming and Warm-Starting](./training.md#resuming-and-warm-starting)).
- `WAN_VAE_PATH`: Path to `Wan2.2_VAE.pth` (`[model.tokenizer].vae_path`; default of the evaluation script's `--vae-path`).
- `QWEN3VL_ASSETS`: Optional local copy of the Cosmos3-Nano processor files (`[model.text_tokenizer].pretrained_model_name`; default of the evaluation script's `--qwen-assets`). Unset, training fetches the `Qwen/Qwen3-VL-8B-Instruct` tokenizer and the evaluation script downloads the whole `nvidia/Cosmos3-Nano` repository; the README's [Evaluation](../README.md#1-prepare-the-checkpoint) section shows how to fetch only the processor files.

## Outputs and Logging

- `IMAGINAIRE_OUTPUT_ROOT`: Root of the run directories (`<root>/<project>/<group>/<name>/`, see [Training → Outputs](./training.md#outputs)). **Set it:** unset, runs are written to `/tmp/imaginaire4-output`. The README commands use `IMAGINAIRE_OUTPUT_ROOT=outputs/train`; `examples/launch_sft_gripperhead_fdm.sh` sets it from its own `OUTPUT_ROOT` (default `<repo>/outputs/train`) and ignores an exported value.
- `WANDB_API_KEY`: Required when `job.wandb_mode = "online"`. The recipe defaults to `wandb_mode = "disabled"`; set `job.wandb_mode=online` (in the TOML or as an override) and export this key to log to [Weights & Biases](https://wandb.ai/).
- `COSMOS_VERBOSE=1`: Full console logging for scripts that start through `init_script`, such as the evaluation script; by default library logs and warnings are filtered.

## Downloads and Caches

- `HF_TOKEN`: Hugging Face access token for authenticated downloads; an alternative to `hf auth login` (do not set both with different tokens).
- `HF_HOME`: Cache directory for Hugging Face downloads made without `--local-dir` (default `~/.cache/huggingface`); see the [Hugging Face documentation](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhome).
- `UV_CACHE_DIR`: Cache directory for the wheels uv downloads (default `~/.cache/uv`); see the [uv documentation](https://docs.astral.sh/uv/reference/environment/).
- `UV_PROJECT_ENVIRONMENT`: Environment that `uv sync` installs into; the install command sets it to `$CONDA_PREFIX` so uv installs into the conda environment instead of creating `.venv` ([Setup → Installation](./setup.md#installation)).

## Runtime

- `LD_LIBRARY_PATH`: Clear it (`export LD_LIBRARY_PATH=`) when host or container libraries shadow the ones installed in the environment; the symptom is `ImportError: cannot import name '_functionalization' from 'torch._C'` ([Setup → Troubleshooting](./setup.md#pytorch-import-issue)).
- `PYTORCH_ALLOC_CONF=expandable_segments:True`: Reduces CUDA memory fragmentation; the first thing to try on out-of-memory errors ([FAQ](./faq.md#q-torchcudaoutofmemoryerror-during-training)).
- `COSMOS_DISABLE_CUDNN`: aarch64 only. `cosmos_framework.scripts.train` disables cuDNN on aarch64 unless this is set to `0`, working around a cuDNN convolution-engine failure on GB300; convolutions then use PyTorch's native kernels. Set it to `0` once your cuDNN build works on your GPU.

## Disk Space

About 60 GB for the environment. Checkpoints and outputs come on top of that: the released checkpoint converted to
DCP takes ~30 GB, and a training run writes a DCP checkpoint every `[checkpoint].save_iter` iterations (500 in the
recipe) and deletes none of them. Put `HF_HOME`, `UV_CACHE_DIR` and `IMAGINAIRE_OUTPUT_ROOT` on a disk with room for
them.
