# Visual calibration

SyncWorld conditions on a short **calibration sweep**: a clip of the arm exercising each
end-effector DoF, filmed from the same camera as the episode. The model reads it to work out what
"+x" or "+yaw" *look like* in this particular view, instead of having one action frame baked into
the weights. That is what lets a single checkpoint be evaluated across RoboCasa, ManiSkill, LIBERO
and a real arm, whose camera placements and action conventions all differ.

One clip sits next to each episode:

```text
episode_0/camera_poses_0/
├── expert/                   # the episode itself
└── calibration/
    ├── <view>/video.mp4      # the sweep, one video per camera view
    ├── pose.pkl              # per-frame ground-truth EE pose + gripper state
    ├── physical_state.npz    # optional: the commands that drove the sweep
    └── move_range.pkl        # which direction each DoF was swept
```

The full episode format is in [Gripperhead episode format](./dataset_gripperhead.md).

## 1. Open the gripper off-camera

The gripper is opened during an **unrecorded** warmup, so the sweep never shows it moving. A
calibration clip is about the arm's coordinate frame, not about grasping, and a visible open/close
would be a spurious cue.

```python
def base_template(grip=gripper_open_cmd):
    a = np.asarray(template_action, dtype=np.float32).copy()
    a[es:es + 6] = 0.0                 # zero EE delta
    a[gripper_slice] = grip            # explicit gripper command (negative = open)
    return a

# ---- UNRECORDED warmup: open the gripper + let physics settle ----
for _ in range(int(warmup_steps)):
    env.step(base_template())
```

## 2. Randomize the sweep

Every DoF gets a random sign and magnitude, and the three translation axes are swept in random
order. This is deliberate: an identical sweep every time could be memorized, so randomizing forces
the model to actually read the motion it observes.

```python
x_sign, y_sign, z_sign = (1 if rng_py.random() < 0.5 else -1 for _ in range(3))
roll_sign  = 1 if rng_py.random() < 0.5 else -1
pitch_sign = 1 if rng_py.random() < 0.5 else -1
yaw_sign   = 1 if rng_py.random() < 0.5 else -1

x_mv = x_sign * rng_py.uniform(0.15, 0.25) * magnitude_scale      # metres
y_mv = y_sign * rng_py.uniform(0.15, 0.25) * magnitude_scale
z_mv = z_sign * rng_py.uniform(0.15, 0.25) * magnitude_scale
roll_ang  = roll_sign  * rng_py.uniform(5, 10)  * magnitude_scale  # degrees
pitch_ang = pitch_sign * rng_py.uniform(10, 15) * magnitude_scale
yaw_ang   = yaw_sign   * rng_py.uniform(10, 15) * magnitude_scale

pos_moves = [("X", np.array([x_mv, 0, 0])), ("Y", np.array([0, y_mv, 0])),
             ("Z", np.array([0, 0, z_mv]))]
rng_py.shuffle(pos_moves)                    # translation order is randomized
```

Rotations are always swept Pitch → Yaw → Roll; only the translation order is shuffled.

Because the signs are random the clip alone is ambiguous — a sweep along `-x` looks like `+x` played
backwards — so the realized directions are saved to `move_range.pkl` as
`movement_order`, e.g. `["Z-", "X+", "Y-", "Pitch+", "Yaw-", "Roll+"]`.

## 3. Sweep each DoF out and back

Each axis moves out, pauses, returns, pauses. The pauses leave a clean boundary between axes, which
is what lets the consumer find one contiguous run of monotone motion per DoF.

```python
for name, vec in pos_moves:
    a = base_template(); a[es:es + 3] = vec
    for _ in range(pos_steps):
        step_record(a)                       # move out
    for _ in range(pause):
        step_record(base_template())         # hold
    a = base_template(); a[es:es + 3] = -vec
    for _ in range(pos_steps):
        step_record(a)                       # move back
    for _ in range(pause):
        step_record(base_template())
```

`step_record` advances the sim and, every `stride` steps, captures one frame per camera view
alongside the ground-truth pose:

```python
def step_record(a):
    env.step(np.asarray(a))
    prev_open[0] = _compute_gripper_open_state_from_action(a, gripper_slice, prev_open[0])
    if step_idx[0] % stride == 0:
        for v, cam in enumerate(agent_cams):
            agent_frames[v].append(_render(env, cam, H, W))
        p7, m = capture_ee_pose(env, esid)   # site_xpos / site_xmat -> 7-vec + 4x4
        poses7.append(p7); mats.append(m); gopen.append(prev_open[0])
    step_idx[0] += 1
```

That produces `pose.pkl`:

| key              | shape       | meaning                                                          |
| ---------------- | ----------- | ---------------------------------------------------------------- |
| `gripper_pose`   | `(T, 7)`    | EE position + quaternion `[x,y,z, qx,qy,qz,qw]`                  |
| `gripper_matrix` | `(T, 4, 4)` | the same pose as a homogeneous transform                         |
| `gripper_open`   | `(T,)`      | 1.0 open / 0.0 closed, from the commanded action with hysteresis |
| `save_stride`    | scalar      | sim steps per recorded frame                                     |

## How the model consumes it

The released model conditions on **12** calibration items: one 5-frame segment for each DoF and direction,
always in the canonical order `x+ x- y+ y- z+ z- yaw+ yaw- pitch+ pitch- roll+ roll-`, whatever order the sweep
was recorded in. The items are prepended to the sample, ahead of the history and the current+future clip, as
fully-conditioning context. Each item is a video segment tiled like the episode (same cameras in the same
slots) plus its action block, in the same command units as the episode's actions
(`[dx, dy, dz cm, roll, pitch, yaw deg, gripper_open]`, robot base frame). How the segments are cut depends on
what the clip carries.

**With recorded commands** (`calibration/physical_state.npz`, written by the simulated sweeps). The `action`
rows hold the sweep's normalized `OSC_POSE` commands; the out-and-back loop above produces exactly 12 constant
single-DoF strokes, and
[`calib_command_segments`](../cosmos_framework/data/vfm/action/command_actions.py) turns each into one slot:

```python
segments = calib_command_segments(
    cal_action,            # (Tc, 7 or 12) normalized OSC_POSE rows of the sweep
    seg_len=5,             # frames per segment
)                          # -> 12 frame lists; raises unless every (DoF, sign) has exactly one stroke
```

A stroke over command rows `r0..r1` moves frames `r0-1 .. r1` (frames are recorded after their command) and the
controller settles about 2 frames later, so the slot samples 5 frames evenly over `r0-1 .. r1+2`. Its action is
the stroke's commands summed (translation) and composed (rotation).

**Poses only** (the public ManiSkill and LIBERO sets, real-arm clips).
[`calib_segments.py`](../cosmos_framework/data/vfm/action/calib_segments.py) re-detects every stroke from the
pose trajectory: on the poses subsampled every `calib_frame_interval` (3) frames, it finds the best contiguous
run of monotone motion along each DoF in each direction.

```python
seg_lists = build_calib_segment_indices(
    mats[sub],                    # (T',4,4) calibration poses, every 3rd frame
    5,                            # frames per segment
    efficient=False,              # False -> 12 segments (both directions per DoF)
    movement_order=move_order,    # from move_range.pkl (only read by the 6-segment option)
    positive_body_actions=False,
)
```

The actions of these slots are pose-derived pseudo-commands (the base-frame end-effector delta between frames,
times 3.85 for translation and 4.25 for rotation, clipped to ±5 cm / ±0.5 rad).

**When the clip cannot be used** (no calibration directory, a command sweep that is not 12 strokes, unreadable
files) training substitutes a null calibration: 12 black segments with zero actions, the same input the model
sees when calibration is dropped (10% of training samples). The evaluation script skips such episodes unless
`--calib-null` asks for the null calibration.

`move_range.pkl` is optional, and so is `physical_state.npz`. The published evaluation sets ship neither: each
clip's `actions.npz` holds the slots and pseudo-commands computed this way from its poses
(`examples/prepare_eval_actions.py`).

## RoboLab sweeps

The RoboLab closed-loop evaluation records its own sweep per task with
[`examples/robolab_eval/scripts/record_calibration.py`](../examples/robolab_eval/scripts/record_calibration.py)
(implementation in `examples/robolab_eval/policy_harness/robolab_bridge/calibration.py`). It follows the recipe
above in the task's default scene: an unrecorded 10-step settle, the gripper open throughout, the three
translations in a random order and then pitch, yaw and roll about the world axes, each with a random sign and
magnitude (3-5 cm; pitch 20-30°, yaw 18-27°, roll 12-16°), out at constant speed, a 9-step pause, back and a
9-step pause. The order, signs and magnitudes are drawn from a seed of the task name, so every recording of a
task commands the same sweep; only the measured poses (across simulator versions and GPU types) and the rendered
frames can differ slightly.

Each clip is `<root>/<task>/` with one `video.mp4` per camera (`over_shoulder_left_camera`,
`over_shoulder_right_camera`, `wrist_cam` by default), `pose.pkl` (measured poses), `move_range.pkl`,
`calibration.json` and, written last as the completion marker, `commanded_matrix.npy`: the absolute
end-effector target of every frame. RoboLab has no `OSC_POSE` commands, so the world-model server converts
those targets and the measured poses into the equivalent delta commands and cuts the 12 strokes from the target
schedule, the counterpart of the `physical_state.npz` path above. See the
[RoboLab evaluation README](../examples/robolab_eval/README.md).

See [Evaluation](../README.md#2-prepare-the-evaluation-set) for the evaluation-set layout, and
`--calib-null` for evaluating without calibration at all.
