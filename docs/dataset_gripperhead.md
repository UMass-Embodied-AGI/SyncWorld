# Gripperhead episode format

The gripperhead recipe
([`gripperhead_fdm_nano.toml`](../examples/toml/sft_config/gripperhead_fdm_nano.toml)) reads the on-disk
episode format this page describes: which directories are episodes, which files each one needs, and what happens
when a file is missing. The video evaluation
([`eval_gripperhead_fdm_rollout.py`](../examples/eval_gripperhead_fdm_rollout.py)) reads the same directories
once [`prepare_eval_actions.py`](../examples/prepare_eval_actions.py) has written each leaf's `actions.npz`:
the per-frame command actions (and a calibration clip's slots) built exactly as described here. The reader is
[`gripperhead_fdm_dataset.py`](../cosmos_framework/data/vfm/action/datasets/gripperhead_fdm_dataset.py);
the action and calibration conventions are in
[`command_actions.py`](../cosmos_framework/data/vfm/action/command_actions.py) and
[`calib_segments.py`](../cosmos_framework/data/vfm/action/calib_segments.py).

## Directory tree

```text
<root>/
├── episodes_cache.json                 # written by the first training start-up (see below)
└── <task>/
    └── episode_0/
        └── camera_poses_0/
            ├── expert/                 # episode leaf
            │   ├── agentview_rgb/video.mp4     # tp0: main third-person camera
            │   ├── agentview_rgb_1/video.mp4   # tp1: second third-person camera
            │   ├── wrist_rgb/video.mp4         # wrist camera
            │   ├── pose.pkl                    # required
            │   ├── physical_state.npz          # optional: recorded controller commands
            │   ├── metadata.json               # optional
            │   └── contacts.json               # optional
            ├── counterfactual_000/     # episode leaf (same files)
            ├── perturb_000/            # episode leaf (same files)
            └── calibration/            # calibration sweep, shared by the leaves next to it
                ├── agentview_rgb/video.mp4
                ├── agentview_rgb_1/video.mp4
                ├── wrist_rgb/video.mp4
                ├── pose.pkl
                ├── physical_state.npz          # optional: the sweep's commands
                └── move_range.pkl              # optional: realized sweep directions
```

The `<task>/episode_k/camera_poses_m/` levels are only a convention; discovery is recursive.

## Roots and episode discovery

- **Training.** `gripperhead.roots` holds one or more comma-separated roots; the shipped TOML reads them from
  `GRIPPERHEAD_DATA_ROOTS`. Each root is walked for directories named `expert`, `counterfactual*`
  (`include_counterfactual`, default on) or `perturb*` (`include_perturb`, default on). A directory is an
  episode leaf when it holds a main RGB camera (`<name>/video.mp4`, see below) and `pose.pkl`.
- **Discovery cache.** The first walk of a root writes `<root>/episodes_cache.json`, a flat list of
  `{"path": <leaf>, "episode": <dir name>}` of every candidate leaf; later start-ups read it instead of walking and
  apply the `include_*` filters to it. Delete it after adding or removing episodes. `gripperhead.episodes_cache_path`
  points at one cache file in the same format that replaces the per-root caches and the walk (leaves that no longer
  exist are dropped).
- **Evaluation.** `--eval-set` is walked for any directory with `actions.npz` and a camera directory holding
  `video.mp4`: one named in `--camera-views`, or, without that flag, any `rgb` / `*_rgb` directory. Directories
  named `calibration` (`--calib-dirname`) are never scored. `--episode-list` replaces the walk with an explicit
  list of leaves.

## Cameras

Camera directories are named by role. Each holds one `video.mp4` with one frame per `pose.pkl` row.

| role    | directory name                                                                                                        |
| ------- | --------------------------------------------------------------------------------------------------------------------- |
| `tp0`   | first existing of `agentview_rgb`, `front_rgb`, `base_camera_rgb`, `render_camera_rgb`, `left_rgb`, `side_rgb`, `rgb` |
| `tp1`   | `<tp0 name>_1` (for example `agentview_rgb_1`)                                                                        |
| `wrist` | first existing of `wrist_rgb`, `eye_in_hand_rgb`, `hand_rgb`                                                          |

Training tiles the leaf's cameras into one 1536x384 frame per time step, `tp0 | tp1 | wrist`, each a 512x384
4:3 crop of its camera, centred horizontally; the vertical position is drawn per sample from U[0.3, 0.65] for
third-person cameras and U[0.5, 1.0] for the wrist (0.5 and 1.0 at evaluation). The two third-person cameras are
shuffled over the first two slots; a missing role leaves its slot black. The evaluation shows the camera passed in
`--camera-views` in the `tp0` slot (any directory name works there) and leaves the other two slots black. The calibration sweep is tiled with
the same slot assignment as its episode, so it needs the same camera directory names.

## `pose.pkl`

A pickled dict, one row per video frame:

| key              | shape       | read | meaning                                                |
| ---------------- | ----------- | ---- | ------------------------------------------------------ |
| `gripper_matrix` | `(T, 4, 4)` | yes  | end-effector pose; required                            |
| `gripper_open`   | `(T,)`      | yes  | gripper state, open when `> 0.6`; all-open when absent |
| `gripper_pose`   | `(T, 7)`    | no   | `[x, y, z, qx, qy, qz, qw]`, written by the generators |
| `save_stride`    | scalar      | no   | simulator steps per recorded frame                     |

Express `gripper_matrix` in the robot base frame (or a world frame whose axes are the base's): the actions are
base-frame quantities. Training draws no samples from a leaf whose video and pose lengths differ or which is
shorter than one training window; the evaluation cuts it to the shorter length and scores it (see the table at the
end).

## Actions: `physical_state.npz`

With the default `action_source = "command"` every action block is the rollout's controller command,
converted to `[dx, dy, dz cm, roll, pitch, yaw deg (extrinsic xyz), gripper_open]` per step in the robot base
frame.

- **Recorded commands.** `physical_state.npz` member `action`, shape `(T, width)`, holds normalized robosuite
  `OSC_POSE` rows (arm values in `[-1, 1]`; one unit = 5 cm or 0.5 rad, rotation as an axis-angle vector;
  gripper `-1` open / `+1` close, `0` = hold). `width` is 7 (Panda: 6 arm + gripper) or 12 (PandaOmron: 6 arm,
  gripper, base 3, torso 1, mode 1; base and torso must be 0 and mode -1, otherwise the leaf is rejected). An
  optional `registry_json` member (JSON bytes) with `robot.action_split_indexes` selects the layout explicitly.
  The row count must equal the frame count.
- **Alignment.** An expert replay (`metadata.json` `episode_type = "expert_replay"`, or a dir named `expert`
  without that field) records frame `t` *before* command `t`. Counterfactual, perturb and calibration rollouts
  (`episode_type = "counterfactual"` or the dir name) record frame `t` *after* command `t`. The reader shifts
  the rows accordingly.
- **No `physical_state.npz`.** The actions are pose-derived pseudo-commands: the base-frame end-effector delta
  between consecutive frames, times 3.85 (translation) and 4.25 (rotation), clipped to +-5 cm / +-0.5 rad, in the
  same units. The public evaluation sets work this way: their `actions.npz` hold these pseudo-commands.

`action_source = "pose"` uses the measured body-frame pose deltas instead and never reads
`physical_state.npz`.

## `metadata.json`

Optional. The fields that change how a leaf is read:

| field                                  | effect                                                                             |
| -------------------------------------- | ---------------------------------------------------------------------------------- |
| `episode_type`                         | `"expert_replay"` or `"counterfactual"`: command alignment (above)                 |
| `stride`                               | control steps per saved frame; must be 1 (or absent) with `physical_state.npz`     |
| `counterfactual_mode`                  | `"scripted_diverge"` marks a counterfactual that leaves the expert at a breakpoint |
| `breakpoint_step`, `record_start_step` | breakpoint frame = `breakpoint_step - record_start_step`                           |

A leaf with recorded commands and `stride != 1` is skipped (one row per saved frame would then cover several
control steps). For a scripted-divergence counterfactual (`episode_type = "counterfactual"`,
`counterfactual_mode = "scripted_diverge"`) training anchors the window at the breakpoint, so the history shows
the expert trajectory and the predicted frames show the divergence (`cf_breakpoint_anchor`, default on). The
recipe is instruction-free: language fields such as `lang` are not used.

## `contacts.json`

Optional. With `contact_bias_prob` (default 0.5) the training window is shifted to contain a robot-object contact
onset or release, read from `per_frame_contacts`: a list with one entry per frame, each a list of records; a frame
is in contact when any record has `"robot_object": true`. Without the file, windows are sampled uniformly.

## Calibration directory

The calibration sweep is looked up as `<leaf>/calibration/` first, then as a sibling `<leaf>/../calibration/`
(the layout above). It needs the same camera directories and a `pose.pkl`; see
[Visual calibration](./visual_calibration.md) for how the sweep is recorded.

- **With `physical_state.npz`.** Its `action` rows must contain exactly 12 constant single-DoF command strokes,
  each of the 6 DoFs once out and once back. Each stroke becomes one 5-frame segment, in the order
  `x+ x- y+ y- z+ z- yaw+ yaw- pitch+ pitch- roll+ roll-`, with the stroke's commands as its action.
- **Without it.** The sweep's poses, subsampled every `calib_frame_interval` (3) frames, are searched for one
  monotone run per DoF and direction (12 segments of 5 frames, same order), with pose-derived pseudo-commands as
  actions. `move_range.pkl` (a dict whose `movement_order` lists the realized directions, for example
  `["Z-", "X+", "Y-", "Pitch+", "Yaw-", "Roll+"]`) is read on this path; it only matters for the 6-segment option.

## Missing or invalid files

| situation                                                     | training                                        | evaluation                                 |
| ------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------ |
| no `physical_state.npz`                                       | pseudo-commands from `pose.pkl`                 | same                                       |
| `physical_state.npz` with a wrong row count, layout or stride | sample skipped, another one drawn               | no `actions.npz` written (error listed)    |
| no main camera or no `pose.pkl` (evaluation: `actions.npz`)   | not an episode leaf                             | not an episode leaf                        |
| missing `tp1` / `wrist` camera                                | its slot stays black                            | not used (only `tp0` is shown)             |
| video / pose length mismatch, too short                       | sample skipped                                  | cut to the shorter of the two; evaluated   |
| no calibration directory                                      | null calibration (black segments, zero actions) | episode skipped, unless `--calib-null`     |
| calibration commands that are not 12 strokes                  | null calibration                                | episode skipped, unless `--calib-null`     |
| `actions.npz` calibration slots that do not match the model   | —                                               | episode skipped, unless `--calib-null`     |
| no `metadata.json` / `contacts.json` / `move_range.pkl`       | defaults described above                        | same                                       |

Training also drops the calibration on purpose (`p_include_calibration = 0.9`), and a sample without
calibration always gets its history item. `--calib-null` evaluates with the same null calibration and does not
read the calibration clip. Frames past the end of an episode repeat its last frame, so the last 16-frame segment
is padded that way and scored with the padding.
