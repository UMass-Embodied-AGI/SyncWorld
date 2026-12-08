# Examples

- [`eval_gripperhead_fdm_rollout.py`](./eval_gripperhead_fdm_rollout.py) — open-loop video evaluation of a SyncWorld
  checkpoint on episode leaves; see the [Evaluation](../README.md#evaluation) section of the top-level README.
- [`prepare_eval_actions.py`](./prepare_eval_actions.py) — writes the `actions.npz` files (per-frame command actions,
  calibration slots) that the evaluation reads, for an evaluation set recorded in the
  [training layout](../docs/dataset_gripperhead.md).
- [`robolab_eval/`](./robolab_eval/) — RoboLab closed-loop evaluation of a robot policy with and without SyncWorld
  previews (orchestrator, world-model server, policy harness); see [robolab_eval/README.md](./robolab_eval/README.md).
- [`toml/sft_config/gripperhead_fdm_nano.toml`](./toml/sft_config/gripperhead_fdm_nano.toml) — the training recipe,
  validated at load time against the schema in
  [`sft_config.py`](../cosmos_framework/configs/toml_config/sft_config.py); see the
  [Training](../README.md#training) section of the top-level README.
- [`launch_sft_gripperhead_fdm.sh`](./launch_sft_gripperhead_fdm.sh) — launches that recipe with `torchrun`; it
  requires `GRIPPERHEAD_DATA_ROOTS`, `BASE_CHECKPOINT_PATH` and `WAN_VAE_PATH` (see its header).
