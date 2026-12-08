# RoboLab Closed-Loop Evaluation with SyncWorld Previews

This example evaluates a language-model robot policy in [RoboLab](https://github.com/NVlabs/RoboLab) (Isaac Sim) with
and without SyncWorld previews. The policy is GPT through the Codex CLI or Claude through Claude Code. It sees three
camera views and the proprioception and replies with 3–15 absolute end-effector rows per call. In the preview arms it
can first send up to two candidate chunks per decision to a SyncWorld world model, look at the predicted frames, and
then execute or revise the chunk. The no-preview arms are the same policy without that tool.

The shipped configuration evaluates the released checkpoint
([`yyuncong/SyncWorld`](https://huggingface.co/yyuncong/SyncWorld), revision `v2`), which conditions on command actions:

- task set S15: 15 RoboLab tasks, episodes ep01..ep10 each (150 episodes per arm);
- six arms: three policy settings, each with and without previews;
- previews of 16 rows, at most 2 per decision and 8 per gripper phase, conditioned on a per-task calibration clip.

## Contents

| path                                        | runs in   | role                                                                     |
| ------------------------------------------- | --------- | ------------------------------------------------------------------------ |
| `run_eval.py`, `robolab_eval/`              | Isaac env | orchestrator (check, plan, calibrate, serve, run, summarize, ...)        |
| `configs/`                                  | -         | task set, arms, model, pricing, reference results, site example          |
| `serve_world_model.py`, `syncworld_server/` | SyncWorld | world-model HTTP server                                                  |
| `policy_harness/`                           | Isaac env | policy harness: policy interface, world-model client, RoboLab bridge     |
| `scripts/`                                  | Isaac env | harness entry points: episode worker, single run, queue client, recorder |
| `setup/`                                    | -         | Isaac env installer and asset download                                   |

A run looks like this:

```text
run_eval.py run  (Isaac env Python)
  calibrate  validate <calibration_root>/<Task>/; record the missing clips (one Isaac Sim per GPU)
  plan       arms x tasks x episodes -> one harness argv per episode
  serve      one world-model server per server GPU -> <run>/registry/*.json
  submit     file queue <run>/queue, longest tasks first
  workers    Isaac Sim workers (scripts/serve_robolab.py); restarted on exit, watchdog for hung episodes
  summarize  <run>/summary/{summary.json, summary.md, episodes.csv, per_task.csv}
```

Servers and workers run on the same host: the harness passes calibration clips to the server as file paths and talks
to it over localhost.

## Requirements

- **GPUs.** RTX-capable data-center GPUs (Isaac Sim renders the cameras). A world-model server needs about 47 GiB; an
  Isaac Sim worker about 11.6 GiB. The orchestrator checks per GPU: 47 GiB per server + workers x 11.6 GiB + 15 GiB
  headroom. By this rule an 80 GB GPU fits one server and one worker, and a 94–96 GB GPU one server and two workers.
  Plan for at most 2–3 concurrent episodes per server: the reference runs used one server and two workers per 180 GB
  GPU.
- **Driver.** 580 or newer (the SyncWorld env uses CUDA 13). The renderer must find the NGX (DLSS) library;
  without it Kit picks another denoiser and the frames change.
- **OS.** Linux with glibc 2.35 or newer (the Isaac Sim wheels target Ubuntu 22.04).
- **Two Python environments on the host:**
  - the SyncWorld env (the install of this repository) runs the world-model servers;
  - the Isaac env (Python 3.11, Isaac Sim 5.1, Isaac Lab 2.3.2.post1, torch 2.7.0+cu128, RoboLab) runs everything
    else.
- **Policy CLIs:** the [Codex CLI](https://github.com/openai/codex) for the GPT arms and
  [Claude Code](https://docs.claude.com/en/docs/claude-code) for the Claude arms, with an account that serves
  `gpt-6.1-sol` and `claude-opus-5-5`.
- **Disk.** About 33 GB of model files (checkpoint 30 GB, VAE 2.7 GB), about 2 GB of calibration clips, and
  space for the run outputs (per-step images, preview videos and RoboLab recordings of every episode).
- **Time.** Episodes take from tens of minutes (300-step tasks) to a few hours (900-step tasks); a full arm is 150
  episodes. `summarize` also reports the API-equivalent cost (prices in `configs/pricing.toml`).

## Setup

1. **SyncWorld env.** Install this repository as described in the top-level [README](../../README.md).
2. **Isaac env.** `setup/install_isaac_env.sh` creates it: a conda Python 3.11 env with torch 2.7.0+cu128,
   Isaac Sim 5.1.0, Isaac Lab 2.3.2.post1 and RoboLab at commit `ad45d4f` (cloned, LFS assets pulled, installed
   editable). `--env NAME` chooses the env name (default `robolab_eval`) and `--robolab-dir DIR` the RoboLab
   checkout (default `~/RoboLab`; about 10 GB, keep it outside this repository). It ends by printing the env's
   Python and the next commands with absolute paths. Kit also needs these Ubuntu packages: `libglu1-mesa libegl1
   libopengl0 libxt6 libxinerama1 libcrypt1 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0
   libxcb-util1`. The harness itself needs no install: the orchestrator and the entry scripts import
   `policy_harness/` from this directory.
3. **Policy CLIs.** Install them with the Isaac env active (`conda activate robolab_eval`), so that they land on its
   `PATH`. npm needs a recent Node.js, newer than Ubuntu 22.04's `nodejs` package:
   `conda install -y --override-channels -c conda-forge nodejs`.
   - Codex: `npm i -g @openai/codex@0.174.0` (the version the harness's Codex flags were checked against), then
     `codex login` (`codex login --device-auth` on a machine without a browser). Each episode gets its own Codex
     home with a link to `~/.codex/auth.json` (or to the file `POLICY_HARNESS_CODEX_AUTH` names).
   - Claude Code: `npm i -g @anthropic-ai/claude-code`, then log in (`claude`), or set `ANTHROPIC_API_KEY`.
4. **Model files.** `setup/download_assets.sh --dir DIR` downloads them from Hugging Face and writes a
   `site.local.toml` skeleton. It needs the Hugging Face CLI `hf` and Python 3.11+ as `python3`: run it with the
   SyncWorld env active, or set `PYTHON=<python 3.11+>`.

   | asset            | source                                                      | checked by `check --hash`          |
   | ---------------- | ----------------------------------------------------------- | ---------------------------------- |
   | `SyncWorld/`     | `yyuncong/SyncWorld`, revision `v2` (all files)             | file list in `configs/models.toml` |
   | `Wan2.2_VAE.pth` | `Wan-AI/Wan2.2-TI2V-5B`                                     | sha256 in `configs/models.toml`    |
   | `Cosmos3-Nano/`  | `nvidia/Cosmos3-Nano`: 9 processor and tokenizer files only | md5 in `configs/models.toml`       |

   Keep the checkpoint directory name `SyncWorld`: the server reports it as `model_name` and the summary checks it.
5. **Site config.** Fill in the TODO values of the `site.local.toml` that step 4 wrote in this directory (ignored
   by git; `configs/site.example.toml` documents every key), or pass `--site FILE`. It holds the two Python
   executables, the RoboLab checkout, the model files, `calibration_root`, `runs_root` and the GPU layout
   (`server_gpus`, `worker_gpus`, `workers_per_gpu`). Every key can be overridden on the command line
   (`--isaac-python`, `--server-gpus 0,1`, ...).

   The policy sees the full path of every image it is shown, so `runs_root`, run names and arm labels must not reveal
   the condition: paths containing words such as `world`, `preview`, `wm`, `none`, `oracle` or `syncworld` are
   refused. Keep `runs_root` outside the repository.

## Quick Start

```bash
cd examples/robolab_eval
conda activate robolab_eval   # the orchestrator runs under the Isaac env and finds the policy CLIs on its PATH
PY=python

# 1. Read-only checks: envs, RoboLab commit and assets, GPUs and memory fit, model files, clips, policy CLIs.
$PY run_eval.py check --arm preview-gpt-low --arm nopreview-gpt-low
# 2. Calibration clips: list what is missing, then record it (also done automatically by `run`).
$PY run_eval.py calibrate --dry-run
$PY run_eval.py calibrate
# 3. Smoke test: one episode of the shortest task per arm.
$PY run_eval.py run --arm preview-gpt-low --arm nopreview-gpt-low \
    --tasks BowlStackingLeftOnRightTask --episodes smoke --run-dir smoke1
# 4. Full evaluation of one preview arm and its same-machine no-preview control (2 x 150 episodes).
$PY run_eval.py run --arm preview-gpt-low --arm nopreview-gpt-low --run-dir round1
# 5. Follow, summarize, compare, archive.
$PY run_eval.py status --run-dir round1
$PY run_eval.py summarize --run-dir round1
$PY run_eval.py compare --run-dir round1 --arm preview-gpt-low --arm nopreview-gpt-low
$PY run_eval.py archive --run-dir round1 --out round1.tar
```

- `run` is resumable: rerunning it with the same `--run-dir` skips keys that already have a result and keys that
  used up their attempts (`max_attempts = 2` in `configs/s15.toml`). An episode stopped by the watchdog counts as an
  attempt, also while the run is already stopping (e.g. after `--max-cost-usd`); one stopped because the run is shut
  down (Ctrl-C, a signal, or `robolab_queue.py stop` followed by `kill -TERM`) does not. `--retry-failed` gives failed
  keys one more.
- `run` stops its servers when it finishes (`--keep-servers` keeps them). `serve` / `stop-servers` start and stop
  servers by hand; `run --registry DIR` uses servers that are already running.
- Stopping a run: Ctrl-C, SIGTERM (`kill <pid>`) or closing its terminal (SIGHUP) stops the workers (their running
  episodes go back to the queue) and the servers. To keep a run going after you log out, start it under `nohup`,
  `tmux` or `screen`.
- After an abnormal exit (SIGKILL, a crash, a reboot), see [Troubleshooting](#troubleshooting).
- Useful flags of `run`: `--episode-timeout-min` (watchdog, default 180), `--max-cost-usd` (no new claims once the
  estimated spend exceeds it), `--retry-failed`, `--calibration-override {config,clip,null}`, `--force-layout`.
- `plan` writes the plan (every episode's harness argv) to `<run>/plan.json` and prints a summary and the first
  argv, without running anything.
- Run names are bare names below `runs_root`.

## Configuration

- **Task set (`configs/s15.toml`).** The 15 tasks with their step budget (RoboLab `episode_length_s` x 15 Hz:
  900, 600, 450 or 300 steps), a claim limit (`max_minutes`; only workers started by hand with `--deadline` use it),
  the calibration mode and the subset (`short`: the 10 tasks of 300–600 steps, `long`: the 5 tasks of 900 steps; the
  summary gives a subtotal per subset); episodes 1–10 and the smoke episode 172. `RubiksCubeAndBananaTask` has
  `calibration = "null"` because the reference arms ran it without a clip; setting it to `"clip"` records one, which
  is a different setting from the reference.
- **Arms (`configs/arms.toml`).** Each arm is a harness argv template plus backend, model and effort. The policy sees
  the label in its image paths, so labels are neutral. Every arm pins the sha256 prefix of its developer prompt
  (`expected_prompt_sha256_prefix`), and the summary flags any episode whose prompt does not match it.

  | key                     | label   | policy                                | previews       |
  | ----------------------- | ------- | ------------------------------------- | -------------- |
  | `preview-gpt-low`       | `arm_a` | Codex `gpt-6.1-sol`, effort low       | `syncworld-v2` |
  | `preview-opus-medium`   | `arm_b` | Claude Code `claude-opus-5-5`, medium | `syncworld-v2` |
  | `preview-gpt-medium`    | `arm_c` | Codex `gpt-6.1-sol`, effort medium    | `syncworld-v2` |
  | `nopreview-gpt-low`     | `arm_d` | Codex `gpt-6.1-sol`, effort low       | -              |
  | `nopreview-gpt-medium`  | `arm_e` | Codex `gpt-6.1-sol`, effort medium    | -              |
  | `nopreview-opus-medium` | `arm_f` | Claude Code `claude-opus-5-5`, medium | -              |

- **Model (`configs/models.toml`).** The checkpoint directory and file list, the server settings (command actions,
  clip calibration, 20 UniPC steps, action guidance 5 with null scope `last`, shift 5, seed 0), the expected
  conditioning record and the asset checksums. Every server's `/info` and every episode's
  `world_model_server.json` are compared with the expected conditioning.
- **Site (`site.local.toml`).** See [Setup](#setup) and `configs/site.example.toml`. Optional keys:
  `omni_config_path` (Omniverse config for workers and recorder), `codex_bin`, `claude_bin`.

## Calibration Clips

The world model reads a short calibration clip of the same scene, with the commands that produced it, to learn the
camera-to-action mapping. One clip per task is recorded in the task's default scene and serves every episode of that
task. A clip is `<calibration_root>/<Task>/` with:

- `over_shoulder_left_camera/video.mp4`, `over_shoulder_right_camera/video.mp4`, `wrist_cam/video.mp4` (720x1280,
  15 fps);
- `pose.pkl` (`gripper_pose`, `gripper_matrix`, `gripper_open`, `save_stride`): measured end-effector poses;
- `commanded_matrix.npy`: the commanded targets (the world model reads them), written last;
- `move_range.pkl`, `calibration.json` (the sweep), and `provenance.json` when recorded by the orchestrator.

The sweep starts at the reset pose with the gripper open: x, y and z by 3–5 cm in a shuffled order, then pitch, yaw
and roll by 20–30°, 18–27° and 12–16°, each out, pause, back, pause (12 strokes). The order, signs and magnitudes
are drawn from a seed of the task name, so the sweep of a task is fixed: every recording commands the same one, and
for the 14 clip tasks of S15 it is the sweep of the clips behind the reference results
(`policy_harness/tests/calibration_sweep_test.py` pins them). `calibrate` and `run` validate every
clip (files, shapes, decoded frame counts, the 12 command strokes). A missing clip is recorded by
`scripts/record_calibration.py` into a staging directory under a per-task lock, validated, given `provenance.json`
and renamed into place; no episode of a task is submitted before its clip validates. To record by hand:

```bash
OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 $PY scripts/record_calibration.py --headless \
    --task BowlStackingLeftOnRightTask --output-root <calibration_root>
```

A re-recorded clip therefore makes the same motion; its measured poses can differ slightly across simulator versions
and GPU types, and its rendered pixels between recordings.

## World-Model Server

The orchestrator starts one server per server GPU with the SyncWorld env. To run one by hand (then pass
`run --registry DIR`):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<repo root> <syncworld python> serve_world_model.py --registry DIR \
    --checkpoint <checkpoints_dir>/SyncWorld --vae-path <vae_path> --qwen-assets <qwen_assets_dir>
```

`--check-only` prints the resolved configuration and the expected conditioning and exits. The server loads the
checkpoint through the evaluation code of this repository (`examples/eval_gripperhead_fdm_rollout.py`) and refuses
to start without `--qwen-assets` rather than download the processor files. It builds its inputs with the training
code: the canvas with the training tiler (`cosmos_framework/data/vfm/action/multiview_eval.py`), the command rows
with the training conversion (`cosmos_framework/data/vfm/action/command_actions.py`), and the history indices and
caption with the evaluation script's helpers.

**Protocol (`syncworld_imagine_v2`).** A server publishes `<registry>/<name>.json` (mode 0600) with its address, the
cameras and window it reads, its action source (`command`) and a token. `GET /info` returns the conditioning record;
`POST /imagine` takes an npz request (the episode's real frames in the history window with their measured poses,
commanded targets and gripper states, the plan rows' targets and gripper states, the calibration clip path) and
returns the predicted frames as npz. Both need the `X-Token` header. The harness spreads requests over all servers
of the registry by reported load and refuses a registry entry with another action source.

**Conditioning.** A `tp0 | tp1 | wrist` canvas of three 512x384 cells (each camera cropped to its central 4:3), the
training caption, 12 calibration command slots from the clip, 25 history frames at stride 3 padded as in training,
and 16 predicted frames per round; longer plans run several closed-loop rounds.
`syncworld_server/testdata/goldens.json` pins the canvases, history indices, command rows and calibration slots of
synthetic inputs.

## Outputs

```text
<runs_root>/<run>/
  plan.json  run.json                       # resolved plan; provenance (envs, GPUs, servers, timestamps)
  queue/  registry/  logs/{servers,workers,calibration}/
  episodes/<label>/<Task>/epNN/             # harness output: episode_results.jsonl, harness_args.json,
                                            #   <Task>/world_model_server.json, <Task>/harness/<trace>/trace.jsonl,
                                            #   images, preview videos, RoboLab recordings
  summary/summary.json  summary.md  episodes.csv  per_task.csv
```

- **Counting.** Per key the last line of `episode_results.jsonl` is read and the first finished attempt counts;
  `success: null` is invalid, not a failure. `summarize` reports success per task and arm with confidence intervals,
  preview statistics, cost and integrity checks (planned argv, prompt hash, model name, conditioning).
- **Comparison.** `compare` pairs the first `--arm` with each other one, per task and episode: Mantel-Haenszel risk
  difference with a Sato 95 % CI, an exact stratified p-value and, for several comparisons, Holm correction.
- **Cost.** Codex usage is cumulative per session, so the last usage of each session is priced; Claude usage is per
  turn (`configs/pricing.toml`). The reference runs' Claude cache writes are priced at the 5-minute rate; the public
  Claude Code CLI writes 1-hour entries, so local Opus costs come out higher for the same tokens.
- **Secrets.** Each episode directory holds `codex_home/auth.json`, a link to your credentials, and registries hold
  tokens. `archive` leaves both out; do not share them.

## Reference Results

Successes out of 150 (15 tasks x 10 episodes) of the reference runs; per-task counts are in
`configs/reference_results.toml`.

| arm                     | successes | GPUs            |
| ----------------------- | --------- | --------------- |
| `preview-gpt-low`       | 77/149    | B200 (x86_64)   |
| `preview-opus-medium`   | 59/150    | B200 (x86_64)   |
| `preview-gpt-medium`    | 101/150   | B200 (x86_64)   |
| `nopreview-gpt-low`     | 63/150    | GB300 (aarch64) |
| `nopreview-gpt-medium`  | 106/150   | GB300 (aarch64) |
| `nopreview-opus-medium` | 28/150    | GB300 (aarch64) |

These are sanity targets, not numbers a new run must reproduce:

- PhysX is deterministic only within a GPU type; across types about a quarter of the episodes change outcome with
  identical policy replies. World-model inference is likewise bit-identical only within a GPU type.
- The preview and no-preview arms above ran on different GPU types, so they are not a paired comparison.
- The reference runs used a different API client than the public CLIs (a leaner request context and, for Claude, a
  different structured-output mechanism).
- The Opus preview arm ran under a 91-minute wall-clock cap (14 episodes cut and counted as failures); one
  `preview-gpt-low` episode was excluded by the integrity rule.

Draw conclusions only from arms run on the same machine with the same backend, e.g. a preview arm and its no-preview
control in one run directory.

## Troubleshooting

- **`check` fails.** Each failed line names the problem (missing file, checksum, RoboLab commit, unresolved LFS
  pointers, GPU memory fit, CLI not logged in, a Codex CLI that lacks a feature the harness disables). `--no-gpu`,
  `--skip-cli-version` and `--fast-clips` skip the slow or host-specific checks. An Isaac env with other Isaac Sim, Isaac Lab or torch versions than the evaluated ones is a
  warning: it runs, but its results may differ from the reference runs.
- **After an abnormal exit** (SIGKILL, a crash, a reboot). `$PY run_eval.py status --run-dir <run>` lists the
  workers that still heartbeat (with their pids) and the recorded servers. `$PY run_eval.py stop-servers --run-dir
  <run>` stops the servers, `$PY scripts/robolab_queue.py stop --queue <runs_root>/<run>/queue` makes the workers exit
  after their current episode, and `kill -TERM -<pid>` stops a worker at once (its episode goes back to the queue).
  Before running `run` on that run directory again, wait until `status` shows no worker still heartbeating (every
  30 s): `run` clears the STOP file and starts new workers.
- **GPU selection.** Kit only supports `cuda:0`; the orchestrator pins every server, worker and recorder with
  `CUDA_VISIBLE_DEVICES`.
- **Hung episodes.** A hung Isaac Sim keeps heartbeating; the watchdog stops a worker whose episode runs longer than
  `--episode-timeout-min` and the worker is restarted.
- **A preview failed.** The episode continues without it and `imagination_failures` counts it; see
  `logs/servers/`.
- **Codex CLI.** `POLICY_HARNESS_CODEX_BIN` (site key `codex_bin`) selects the binary; set it explicitly on aarch64.
  `POLICY_HARNESS_CODEX_AUTH` names another credential file instead of `~/.codex/auth.json`, or `none` to skip the
  link for setups where the CLI authenticates itself; `check` tests the same file.
  `POLICY_HARNESS_CLAUDE_BIN` (site key `claude_bin`) selects Claude Code.
- **Paths refused.** A run directory, `runs_root` or label containing a condition-revealing word is refused (see
  [Setup](#setup)); `--allow-non-neutral-paths` overrides this for debugging only.

## Tests

The orchestrator and server tests run in the SyncWorld env, the harness tests in either env (tests that need RoboLab
skip without it). None needs a GPU, a checkpoint or a policy CLI. From the repository root:

```bash
python -m pytest examples/robolab_eval -q
```

In the Isaac env (without the repository's test dependencies), from this directory:

```bash
OMNI_KIT_ACCEPT_EULA=YES $PY -m pytest -p no:cacheprovider -o addopts= --confcutdir policy_harness/tests \
    policy_harness/tests -q
```
