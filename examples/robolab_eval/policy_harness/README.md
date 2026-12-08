# policy_harness

The agent harness that runs a language-model robot policy (GPT through the Codex CLI, or Claude through Claude Code)
on RoboLab tasks in Isaac Lab. The policy can preview candidate action chunks with a video world model (SyncWorld)
before executing them. The package provides the policy agent (`astra.py`), the world-model client (registry protocol
`syncworld_imagine_v2`, command action source), the calibration-clip recorder and the file-based episode queue.

## Entry points

Everything runs under the Python of an Isaac Lab + RoboLab installation (the "Isaac env"). There is no install step:
each entry script in `scripts/` puts the component root first on `sys.path`, so `import policy_harness` resolves to
this package.

| entry point                     | role in the component                                                             |
| ------------------------------- | --------------------------------------------------------------------------------- |
| `scripts/serve_robolab.py`      | episode worker: boots Isaac Sim once, then runs queued requests (exit 0 / 75 / 3) |
| `scripts/run_robolab.py`        | one standalone harness run (same code path as a served request)                   |
| `scripts/record_calibration.py` | records a task's world-model calibration clip (`<root>/<Task>/pose.pkl`, videos)  |
| `scripts/robolab_queue.py`      | queue client: `submit`, `status`, `wait`, `stop`, `cancel`, `retry`               |

The orchestrator (`examples/robolab_eval/run_eval.py`) starts the workers and submits the requests; `run_eval.py plan`
writes every episode's harness argv to `<run>/plan.json`.

## Policy interface and options

The policy follows the Direct Policy setting of the Astra report (*Astranomy: An empirical study of GPT-6 Astra as a
native robot policy*, NVIDIA, 2026; details in `astra.py`): it replies with 3-15 absolute end-effector rows per call,
sees three views (`--cameras over_shoulder_left_camera over_shoulder_right_camera wrist_cam`, the default) at t-14, t-7
and t, and starts a new model thread every decision. The `--astra-*` options adjust its previews and prompt.
`--imagination` is `world_model` (previews from a server in `--world-model-registry`) or `none` (the default). The
package also offers simulator previews (`--imagination oracle`), which the evaluation's arms do not use.
`robolab_bridge/options.py` documents every flag and rejects inconsistent combinations (`check_harness_args`).

## Policy backends

- Codex (`--backend codex`, default): needs a Codex CLI and a file credential at `~/.codex/auth.json` (`codex login`),
  which is linked into a fresh `CODEX_HOME` per episode. `POLICY_HARNESS_CODEX_BIN` selects the executable;
  `POLICY_HARNESS_CODEX_AUTH` names another credential file, or `none` for a Codex executable that manages its own
  credentials.
- Claude (`--backend claude`): needs Claude Code with an existing login or `ANTHROPIC_API_KEY`;
  `POLICY_HARNESS_CLAUDE_BIN` or `--claude-bin` selects the executable.

## Tests

See [Tests](../README.md#tests) in the component README.
