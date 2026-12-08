# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native robot action COMMANDS -> the gripperhead 7D action convention, by a pure UNIT change.

Output row (one per control step, float32)::

    [dx_cm, dy_cm, dz_cm, roll_deg, pitch_deg, yaw_deg, gripper_open]

The command keeps its NATIVE frame. robosuite OSC_POSE deltas live in the robot base frame (robocasa PandaOmron
``input_ref_frame=base``; robosuite 1.4 robomimic Panda uses the world frame, whose axes are the fixed Panda base's).
Nothing is re-expressed in the body frame and nothing is integrated.

* Translation: robosuite clips a normalized command ``v`` to [-1, 1] and moves the goal by ``v * 0.05`` m
  (base_controller.scale_action, osc.py output_max). The raw ``physical_state.npz`` ``action`` is the NORMALIZED
  command (|arm| <= 1), so one unit is 5 cm.
* Rotation: dims 3:6 are an axis-angle vector ``v * 0.5`` rad, applied in the reference frame as
  ``R_goal = R(rotvec) @ R_cur`` (control_utils.set_goal_orientation). The SAME rotation is re-expressed exactly
  (rotvec -> matrix -> euler) in degrees with the dataset's ``euler_xyz`` convention: SciPy lowercase "xyz" =
  EXTRINSIC x, y, z, i.e. ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (pose_utils.convert_rotation behind
  ``Rot("euler_xyz")``). One clipped step turns at most 0.5*sqrt(3) rad = 49.6 deg < 90 deg, so the decomposition is
  unique (no gimbal lock). Exact degrees (180/pi); the configs' rad->deg scale 57.2958 differs by 3.6e-7 relative.
* Gripper: robosuite reads only ``sign(command)``: -1 = open, +1 = close, 0 = hold the current finger target (the
  LIBERO / robomimic scripted 'freeze' suffix). Our channel is the dataset's ``gripper_open``: 1 = open, 0 = closed.
  The meaning moves from the REALIZED state (pose.pkl gripper_open > 0.6, which lags) to the COMMAND (which leads by
  the ~8-step finger travel).

Alignment: an EXPERT replay is recorded BEFORE stepping action t, and every action rollout (counterfactual_*,
perturb_*, calibration) is recorded AFTER stepping it. So the command that moves frame f-1 -> f is
``action[f - 1 + off]`` with off = 0 (expert) / 1 (counterfactual, calibration). The command conditioning future
frame t0+k is A[k]: expert ``action[t0+k-1]``, counterfactual ``action[t0+k]``.

Other sources, same 7D convention (all base frame, per-step rows, aggregated per item by ``action7_for_frames``):

* Every native row is clipped elementwise to +-1 normalized (+-5 cm, +-0.5 rad rotation vector) before the unit law,
  like robosuite (``clip=True`` everywhere).
* No commands (RLBench, pose-only eval sets; ``pose_fallback_steps``): pose-derived pseudo-commands, the realized
  base(=world)-frame deltas between consecutive frames times a sim-convention gain (x3.85 translation, x4.25
  rotation), clipped per axis to the command range (+-5 cm, +-0.5 rad). Expert alignment (off 0).
* Calibration clips (``calib_command_segments``): every sim clip is 12 single-dimension constant strokes (out and back
  per DoF); each stroke fills one calibration slot.

Axis augmentation acts on the command VECTORS (``conjugate_steps``: t' = s S^T t, w' = S^T w), never on euler angles.

NumPy + SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Literal, Mapping, NamedTuple, Sequence, Union

import numpy as np
from scipy.spatial.transform import Rotation

HoldPolicy = Union[Literal["carry", "open"], float]
RolloutKind = Literal["expert", "counterfactual", "calibration"]

OSC_POS_M_PER_UNIT = 0.05  # robosuite OSC_POSE output_max[0:3]: metres per normalized unit
OSC_ROT_RAD_PER_UNIT = 0.5  # output_max[3:6]: radians per normalized unit
CM_PER_NORMALIZED = OSC_POS_M_PER_UNIT * 100.0  # 5 cm per normalized unit
DEG_PER_RAD = 180.0 / np.pi


# ----------------------------------------------------------------------------------------------- raw layouts
@dataclass(frozen=True)
class CommandLayout:
    """Where the 6-D arm OSC_POSE delta and the gripper sit in one raw command row."""

    name: str
    width: int
    arm_start: int
    gripper: int
    constant_dims: tuple[tuple[int, float], ...] = ()  # (dim, value) an arm-only rollout must hold

    @property
    def arm(self) -> slice:
        return slice(self.arm_start, self.arm_start + 6)


# robocasa PandaOmron (HYBRID_MOBILE_BASE): [0:6] arm delta, [6] gripper, [7:10] base, [10] torso, [11] base mode
# (-1 = arm). Registry action_split_indexes {right: [0, 6], right_gripper: [6, 7], base: [7, 10], torso: [10, 11]};
# dim 11 is the composite controller's mode flag (not in the split). Arm-only rollouts hold base / torso = 0,
# mode = -1.
ROBOCASA_PANDA_OMRON = CommandLayout(
    "robocasa_panda_omron_12", 12, 0, 6, ((7, 0.0), (8, 0.0), (9, 0.0), (10, 0.0), (11, -1.0))
)
# robomimic / LIBERO Panda OSC_POSE: [0:6] arm delta, [6] gripper.
ROBOMIMIC_PANDA = CommandLayout("robomimic_panda_7", 7, 0, 6)

_LAYOUTS_BY_WIDTH = {12: ROBOCASA_PANDA_OMRON, 7: ROBOMIMIC_PANDA}
_SPLITS = {
    ROBOCASA_PANDA_OMRON: {"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11)},
    ROBOMIMIC_PANDA: {"right": (0, 6), "right_gripper": (6, 7)},
}


def layout_for_width(width: int) -> CommandLayout:
    """12 -> robocasa PandaOmron, 7 -> robomimic Panda; anything else raises."""
    try:
        return _LAYOUTS_BY_WIDTH[int(width)]
    except KeyError:
        raise ValueError(f"no known native command layout has width {width} (12 = PandaOmron, 7 = Panda)") from None


def layout_from_split_indexes(split: Mapping[str, Sequence[int]] | None, width: int) -> CommandLayout:
    """The layout from the physical_state.npz registry's ``robot.action_split_indexes`` and the action width.

    An empty split (robosuite 1.4 robots have no ``_action_split_indexes``) falls back to the width; a split that is
    not exactly a known layout raises instead of guessing.
    """
    norm = {str(k): tuple(int(x) for x in v) for k, v in dict(split or {}).items()}
    if not norm:
        return layout_for_width(width)
    for layout, expected in _SPLITS.items():
        if layout.width == int(width) and norm == expected:
            return layout
    raise ValueError(f"unknown native command layout: width={width}, action_split_indexes={norm}")


def _as_rows(action) -> np.ndarray:
    a = np.asarray(action, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"command rows must be 2-D [T, D], got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("command rows contain non-finite values")
    return a


def _resolve_layout(rows: np.ndarray, layout: CommandLayout | None) -> CommandLayout:
    if layout is None:
        return layout_for_width(rows.shape[1])
    if rows.shape[1] != layout.width:
        raise ValueError(f"{layout.name} rows have width {layout.width}, got {rows.shape[1]}")
    return layout


def constant_dim_violations(action, layout: CommandLayout | None = None, *, atol: float = 1e-6) -> np.ndarray:
    """[T] mask of rows whose non-arm dims leave their arm-only value (PandaOmron base / torso motion or a mode
    switch): motion a 7D arm command cannot express. Use it to drop windows instead of failing a whole rollout."""
    rows = _as_rows(action)
    lay = _resolve_layout(rows, layout)
    bad = np.zeros(len(rows), dtype=bool)
    for dim, value in lay.constant_dims:
        bad |= np.abs(rows[:, dim] - value) > atol
    return bad


def split_command(
    action, layout: CommandLayout | None = None, *, strict: bool = True, atol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """[T, width] raw command rows -> (arm [T, 6], gripper [T]) float64, still in the input's units.

    strict: raise if any row carries base / torso / mode commands (see constant_dim_violations).
    """
    rows = _as_rows(action)
    lay = _resolve_layout(rows, layout)
    if strict:
        bad = constant_dim_violations(rows, lay, atol=atol)
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())}/{len(rows)} {lay.name} rows carry base/torso/mode commands (first at row "
                f"{int(np.argmax(bad))}); a 7D arm command cannot express them -- drop those windows "
                "(constant_dim_violations) or pass strict=False"
            )
    return rows[:, lay.arm].copy(), rows[:, lay.gripper].copy()


# ----------------------------------------------------------------------------------------------- unit conversion
def _to_normalized(values, clip: bool) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim < 1 or v.shape[-1] != 3:
        raise ValueError(f"expected (..., 3) command components, got shape {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError("command components contain non-finite values")
    return np.clip(v, -1.0, 1.0) if clip else v


def translation_command_to_cm(translation, *, clip: bool = True) -> np.ndarray:
    """Normalized OSC_POSE position delta (..., 3) -> cm (float64). clip mirrors robosuite's input clip to [-1, 1]."""
    return _to_normalized(translation, clip) * CM_PER_NORMALIZED


def rotation_command_to_rotvec(rotation, *, clip: bool = True) -> np.ndarray:
    """Normalized OSC_POSE orientation delta (..., 3) -> the axis-angle vector robosuite applies, in rad (float64)."""
    return _to_normalized(rotation, clip) * OSC_ROT_RAD_PER_UNIT


def rotvec_to_euler_xyz_deg(rotvec_rad) -> np.ndarray:
    """Exact re-expression: rotvec (rad) -> rotation matrix -> extrinsic euler "xyz" in degrees (float64)."""
    rv = np.asarray(rotvec_rad, dtype=np.float64)
    if rv.ndim < 1 or rv.shape[-1] != 3:
        raise ValueError(f"rotvec must have shape (..., 3), got {rv.shape}")
    return Rotation.from_rotvec(rv.reshape(-1, 3)).as_euler("xyz", degrees=True).reshape(rv.shape)


def rotation_command_to_euler_xyz_deg(rotation, *, clip: bool = True) -> np.ndarray:
    """Normalized OSC_POSE orientation delta (..., 3) -> euler_xyz degrees of the same base-frame rotation."""
    return rotvec_to_euler_xyz_deg(rotation_command_to_rotvec(rotation, clip=clip))


def _check_hold(hold) -> None:
    if isinstance(hold, str):
        if hold not in ("carry", "open"):
            raise ValueError(f"hold must be 'carry', 'open' or a float, got {hold!r}")
    elif isinstance(hold, bool) or not isinstance(hold, (int, float)):
        raise ValueError(f"hold must be 'carry', 'open' or a float, got {hold!r}")


def gripper_command_to_open(values, *, hold: HoldPolicy = "carry", initial_open: float = 1.0) -> np.ndarray:
    """robosuite gripper commands [T] -> the dataset's ``gripper_open`` channel [T] float32 (1 = open, 0 = closed).

    Only the sign is read (robosuite PandaGripper.format_action): <0 open, >0 close, 0 hold.
    hold (hold rows only): "carry" keeps the last open / close state (robosuite keeps the finger target, so this is
    the physical reading). Call it on the FULL rollout and slice afterwards, so a window that opens on a hold
    inherits its pre-window state; leading holds take ``initial_open``. "open" writes 1 for every hold. A float is
    written verbatim (e.g. 0.5 for a distinct hold value).
    """
    _check_hold(hold)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"gripper commands must be 1-D [T], got shape {arr.shape}")
    v = arr.astype(np.float64)
    if not np.isfinite(v).all():
        raise ValueError("gripper commands contain non-finite values")
    state = np.where(v > 0, 0.0, np.where(v < 0, 1.0, np.nan))

    held = np.isnan(state)
    if held.any():
        if hold == "carry":
            last = np.maximum.accumulate(np.where(held, -1, np.arange(len(state))))
            state = np.where(last >= 0, state[np.maximum(last, 0)], float(initial_open))
        elif hold == "open":
            state[held] = 1.0
        else:
            state[held] = float(hold)
    return state.astype(np.float32)


# ----------------------------------------------------------------------------------------------- per rollout
@dataclass(frozen=True)
class CommandSteps:
    """One rollout's commands converted per control step (row i = action[i]); build once, slice per item."""

    translation_cm: np.ndarray  # (T, 3) float64, command frame
    rotvec_rad: np.ndarray  # (T, 3) float64, command-frame axis-angle
    euler_xyz_deg: np.ndarray  # (T, 3) float64, the same rotations as euler_xyz
    gripper_open: np.ndarray  # (T,) float32, holds resolved over the whole rollout

    def __len__(self) -> int:
        return len(self.translation_cm)

    @cached_property
    def rotation_matrices(self) -> np.ndarray:
        """(T, 3, 3) float64 per-step rotation matrices (computed once, used to compose multi-step items)."""
        if len(self.rotvec_rad) == 0:
            return np.zeros((0, 3, 3), dtype=np.float64)
        return Rotation.from_rotvec(self.rotvec_rad).as_matrix()

    @property
    def action7(self) -> np.ndarray:
        """(T, 7) float32 rows [cm (3), euler_xyz deg (3), gripper_open]."""
        grip = self.gripper_open.astype(np.float64)[:, None]
        return np.concatenate([self.translation_cm, self.euler_xyz_deg, grip], axis=1).astype(np.float32)


def arm_gripper_to_steps(
    arm, gripper, *, hold: HoldPolicy = "carry", initial_open: float = 1.0, clip: bool = True
) -> CommandSteps:
    """Normalized arm OSC_POSE deltas [T, 6] (dx dy dz drx dry drz) + gripper commands [T] -> CommandSteps."""
    arm = np.asarray(arm, dtype=np.float64)
    if arm.ndim != 2 or arm.shape[1] != 6:
        raise ValueError(f"arm commands must have shape (T, 6), got {arm.shape}")
    grip = np.asarray(gripper)
    if grip.shape != (len(arm),):
        raise ValueError(f"gripper commands must have shape ({len(arm)},), got {grip.shape}")
    rotvec = rotation_command_to_rotvec(arm[:, 3:6], clip=clip)
    return CommandSteps(
        translation_cm=translation_command_to_cm(arm[:, :3], clip=clip),
        rotvec_rad=rotvec,
        euler_xyz_deg=rotvec_to_euler_xyz_deg(rotvec),
        gripper_open=gripper_command_to_open(grip, hold=hold, initial_open=initial_open),
    )


def command_steps(
    action,
    layout: CommandLayout | None = None,
    *,
    hold: HoldPolicy = "carry",
    initial_open: float = 1.0,
    clip: bool = True,
    strict: bool = True,
) -> CommandSteps:
    """Raw sim command rows (physical_state.npz ``action``: [T, 12] PandaOmron / [T, 7] Panda) -> CommandSteps."""
    arm, grip = split_command(action, layout, strict=strict)
    return arm_gripper_to_steps(arm, grip, hold=hold, initial_open=initial_open, clip=clip)


def commands_to_action7(action, layout: CommandLayout | None = None, **kwargs) -> np.ndarray:
    """Per-step conversion of a whole rollout: [T, width] -> [T, 7] float32 (row i = action[i])."""
    return command_steps(action, layout, **kwargs).action7


def action7_to_command7(action7, *, clip: bool = True) -> np.ndarray:
    """Inverse of the per-step conversion (e.g. a policy server emitting native commands).

    [..., 7] (cm, euler_xyz deg, gripper_open) -> [..., 7] (normalized arm OSC_POSE delta (6), gripper -1 open /
    +1 close). Exact for rotations below 180 deg; clip=True keeps the result a valid controller input.
    """
    a = np.asarray(action7, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != 7:
        raise ValueError(f"action7 must have shape (..., 7), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("action7 contains non-finite values")
    flat = a.reshape(-1, 7)
    rot = Rotation.from_euler("xyz", flat[:, 3:6], degrees=True).as_rotvec() / OSC_ROT_RAD_PER_UNIT
    arm = np.concatenate([flat[:, :3] / CM_PER_NORMALIZED, rot], axis=1)
    if clip:
        arm = np.clip(arm, -1.0, 1.0)
    grip = np.where(flat[:, 6:7] >= 0.5, -1.0, 1.0)
    out = np.concatenate([arm, grip], axis=1)
    return out.reshape(a.shape).astype(np.float32)


# ----------------------------------------------------------------------------------------------- alignment
_KIND_ALIASES: dict[str, RolloutKind] = {
    "expert": "expert",
    "expert_replay": "expert",
    "calibration": "calibration",
    "counterfactual": "counterfactual",
}


def rollout_kind(name: str, *, strict: bool = True) -> RolloutKind:
    """Rollout dir name or metadata.json ``episode_type`` -> the alignment kind.

    Dir names: ``expert``, ``counterfactual_003``, ``counterfactual_001_00``, ``calibration`` (a trailing path is
    fine). Episode types: ``expert_replay`` / ``counterfactual``. Only ``expert_replay`` (a state replay) is the
    expert and every other rollout is an action rollout; strict=False applies that rule to unrecognized names
    instead of raising.
    """
    s = str(name).strip().rstrip("/").rsplit("/", 1)[-1].strip().lower()
    if s in _KIND_ALIASES:
        return _KIND_ALIASES[s]
    if s.startswith(("counterfactual", "perturb")):
        return "counterfactual"
    if s and not strict:
        return "counterfactual"
    raise ValueError(
        f"unrecognized rollout kind {name!r} (expected expert / expert_replay / calibration / counterfactual*)"
    )


def action_offset(kind: str) -> int:
    """0 for the expert (frame t recorded BEFORE action t), 1 for action rollouts (recorded AFTER action t)."""
    return 0 if rollout_kind(kind) == "expert" else 1


def incoming_action_indices(frames, kind: str, num_actions: int) -> tuple[np.ndarray, np.ndarray]:
    """Per frame f: the index of the command that moved frame f-1 -> f (``f - 1 + off``), and whether it exists
    (0 <= idx < num_actions; the expert's frame 0 has none)."""
    f = np.asarray(frames, dtype=np.int64).reshape(-1)
    idx = f - 1 + action_offset(kind)
    return idx, (idx >= 0) & (idx < int(num_actions))


def future_action_indices(t0: int, n: int, kind: str, num_actions: int | None = None) -> np.ndarray:
    """A[1..n]: the command conditioning future frame t0 + k is ``action[t0 + k - 1 + off]``."""
    if int(n) < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    idx = int(t0) + np.arange(int(n), dtype=np.int64) + action_offset(kind)
    if idx[0] < 0 or (num_actions is not None and idx[-1] >= int(num_actions)):
        raise ValueError(f"window t0={t0} n={n} ({kind}) needs commands {idx[0]}..{idx[-1]}, rollout has {num_actions}")
    return idx


def interval_action_indices(frame_from: int, frame_to: int, kind: str) -> np.ndarray:
    """The commands that move frame ``frame_from`` -> ``frame_to`` (frame_from <= frame_to), in execution order."""
    if int(frame_to) < int(frame_from):
        raise ValueError(f"frame_to ({frame_to}) < frame_from ({frame_from})")
    off = action_offset(kind)
    return np.arange(int(frame_from) + off, int(frame_to) + off, dtype=np.int64)


def future_action7(steps: CommandSteps, t0: int, n: int, kind: str) -> np.ndarray:
    """[n, 7] command rows A[1..n] conditioning future frames t0+1 .. t0+n."""
    return steps.action7[future_action_indices(t0, n, kind, len(steps))]


def action7_for_frames(steps: CommandSteps, frames, kind: str, *, initial_open: float = 1.0) -> np.ndarray:
    """One item's command action, shaped like ``GripperheadFDMDataset._action_from_poses``: L frames -> [L-1, 7].

    Row j drives frames[j] -> frames[j+1], so the current+future clip [t0 .. t0+n] gives exactly A[1..n] and a strided
    history list gives one row per stride. Row j aggregates interval_action_indices(frames[j], frames[j+1]) in the
    command's own frame:
      * translation is SUMMED (cm add up);
      * rotation is COMPOSED in execution order ``R_m @ ... @ R_1`` (OSC applies each delta on the left of the
        achieved orientation) and re-expressed as euler_xyz degrees;
      * gripper is the state after the interval's LAST command.
    A one-command interval is the per-step row verbatim. A repeated frame (last-frame tail padding) is an empty
    interval: zero motion, and the gripper is the state after the command INTO that frame (the expert's frame 0 has
    none, so it takes ``initial_open``). Frames must be non-decreasing and covered by the rollout's commands.
    """
    f = np.asarray(frames, dtype=np.int64).reshape(-1)
    if len(f) == 0:
        raise ValueError("frames is empty")
    if f[0] < 0 or np.any(np.diff(f) < 0):
        raise ValueError(f"frames must be non-negative and non-decreasing, got {f.tolist()}")
    T, off = len(steps), action_offset(kind)
    out = np.zeros((len(f) - 1, 7), dtype=np.float64)
    composed_rows: list[int] = []
    composed: list[np.ndarray] = []
    for j in range(len(f) - 1):
        a, b = int(f[j]), int(f[j + 1])
        if a == b:
            g = b - 1 + off
            if g >= T:
                raise ValueError(f"frame {b} ({kind}) needs command {g}, rollout has {T}")
            out[j, 6] = steps.gripper_open[g] if g >= 0 else float(initial_open)
            continue
        lo, hi = a + off, b + off  # commands lo .. hi-1, in execution order
        if hi - 1 >= T:
            raise ValueError(f"frames {a}->{b} ({kind}) need commands {lo}..{hi - 1}, rollout has {T}")
        out[j, :3] = steps.translation_cm[lo:hi].sum(axis=0)
        if hi - lo == 1:
            out[j, 3:6] = steps.euler_xyz_deg[lo]
        else:
            mats = steps.rotation_matrices
            total = mats[lo]
            for i in range(lo + 1, hi):
                total = mats[i] @ total  # a later command acts on the LEFT, like OSC's goal update
            composed_rows.append(j)
            composed.append(total)
        out[j, 6] = steps.gripper_open[hi - 1]
    if composed_rows:
        out[composed_rows, 3:6] = Rotation.from_matrix(np.stack(composed)).as_euler("xyz", degrees=True)
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------------- axis augmentation
def _proper_rotation(S) -> np.ndarray:
    m = np.asarray(S, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError(f"S must be a finite 3x3 matrix, got shape {m.shape}")
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-6) or abs(float(np.linalg.det(m)) - 1.0) > 1e-6:
        raise ValueError("S must be a proper rotation (orthonormal, det +1); an improper S would mirror the scene")
    return m


def conjugate_steps(steps: CommandSteps, S, s: float = 1.0) -> CommandSteps:
    """One sample's axis augmentation applied to COMMAND steps: ``t' = s S^T t`` and ``w' = S^T w`` per row.

    This is the base-frame basis change ``R' = S^T R``, ``t' = s S^T t`` of the whole scene, seen through the
    command: every rotation becomes ``R(S^T w) = S^T R(w) S`` exactly (rotation vectors transform like vectors under a
    proper S), so composing rows commutes with it and ``action7_for_frames`` of the result is the relabeled item. The
    euler angles are recomputed from ``w'`` -- they are never permuted or sign-flipped (euler angles are not a vector).
    Unlike the pose path's ``R @ S`` relabel (which only works on BODY-frame deltas and is a no-op on base-frame ones),
    this acts on the command itself. ``S`` must be a proper rotation (the dataset draws signed permutations with
    det +1); ``s`` scales the translation only. The gripper channel is unchanged. ``S = I, s = 1`` returns ``steps``.
    """
    m = _proper_rotation(S)
    s = float(s)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"translation scale s must be finite and > 0, got {s}")
    if s == 1.0 and np.array_equal(m, np.eye(3)):
        return steps
    rotvec = steps.rotvec_rad @ m  # row form of S^T w
    return CommandSteps(
        translation_cm=s * (steps.translation_cm @ m),
        rotvec_rad=rotvec,
        euler_xyz_deg=rotvec_to_euler_xyz_deg(rotvec) if len(rotvec) else rotvec.copy(),
        gripper_open=steps.gripper_open,
    )


# ----------------------------------------------------------------------------------------------- pose fallback
# Pose-derived pseudo-commands use the sim command convention: an OSC command moves ~77 normalized units per metre and
# ~8.5 units per radian per step, i.e. x3.85 on a cm delta (77 * 0.05 m) and x4.25 on a rotation vector
# (8.5 * 0.5 rad), clipped to the +-1 unit range.
POSE_FALLBACK_TRANS_GAIN = 3.85
POSE_FALLBACK_ROT_GAIN = 4.25


def pose_fallback_steps(
    mats,
    gopen,
    *,
    trans_gain: float = POSE_FALLBACK_TRANS_GAIN,
    rot_gain: float = POSE_FALLBACK_ROT_GAIN,
    clip: bool = True,
    open_threshold: float = 0.6,
) -> CommandSteps:
    """Pseudo-command steps from REALIZED poses, for rollouts without native commands (RLBench, pose-only eval sets).

    mats (T, 4, 4): world-frame gripper poses, whose axes are the (fixed, axis-aligned) robot base's for RLBench.
    Row i < T-1 is the realized base-frame delta frame i -> i+1 -- ``t_{i+1} - t_i`` and ``rotvec(R_{i+1} R_i^T)``, the
    same space-frame, left-composed delta an OSC command is -- times ``trans_gain`` / ``rot_gain`` (3.85 / 4.25), then
    with ``clip`` limited per axis to the command range (+-5 cm, +-0.5 rad). The last row has no next frame and stays
    zero. So the alignment is the expert's (off 0): the step into frame f is row f-1. Gripper: row i carries the state
    of frame i+1 (``gopen > open_threshold``), the frame it moves into -- exactly what the pose path puts on that
    delta; pass ``initial_open = state of frame 0`` to ``action7_for_frames`` for frame-0 pads.
    """
    m = np.asarray(mats, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (4, 4):
        raise ValueError(f"mats must have shape (T, 4, 4), got {m.shape}")
    if not np.isfinite(m).all():
        raise ValueError("mats contain non-finite values")
    g = np.asarray(gopen, dtype=np.float64).reshape(-1)
    if g.shape != (len(m),):
        raise ValueError(f"gopen must have shape ({len(m)},), got {g.shape}")
    T = len(m)
    trans = np.zeros((T, 3), dtype=np.float64)
    rotvec = np.zeros((T, 3), dtype=np.float64)
    if T > 1:
        trans[:-1] = (m[1:, :3, 3] - m[:-1, :3, 3]) * 100.0 * float(trans_gain)
        rel = np.einsum("tij,tkj->tik", m[1:, :3, :3], m[:-1, :3, :3])  # R_{i+1} R_i^T
        rotvec[:-1] = Rotation.from_matrix(rel).as_rotvec() * float(rot_gain)
    if clip:
        trans = np.clip(trans, -CM_PER_NORMALIZED, CM_PER_NORMALIZED)
        rotvec = np.clip(rotvec, -OSC_ROT_RAD_PER_UNIT, OSC_ROT_RAD_PER_UNIT)
    state = (g > float(open_threshold)).astype(np.float32)
    grip = np.concatenate([state[1:], state[-1:]]) if T else state
    return CommandSteps(
        translation_cm=trans,
        rotvec_rad=rotvec,
        euler_xyz_deg=rotvec_to_euler_xyz_deg(rotvec) if T else rotvec.copy(),
        gripper_open=grip.astype(np.float32),
    )


# ----------------------------------------------------------------------------------------------- calibration
# Calibration slot of each (command dim, sign), in calib_segments.FULL_SEGMENT_NAMES order x+-, y+-, z+-, yaw+-,
# pitch+-, roll+-. The command's rotation dims are drx (3) = roll, dry (4) = pitch, drz (5) = yaw: move_range.pkl's
# movement_order 'Pitch+' sweeps dim 4, 'Yaw-' dim 5 and 'Roll-' dim 3.
CALIB_STROKE_SLOTS: tuple[tuple[int, int], ...] = (
    (0, 1),  # 0  x_pos
    (0, -1),  # 1  x_neg
    (1, 1),  # 2  y_pos
    (1, -1),  # 3  y_neg
    (2, 1),  # 4  z_pos
    (2, -1),  # 5  z_neg
    (5, 1),  # 6  yaw_pos   (drz)
    (5, -1),  # 7  yaw_neg
    (4, 1),  # 8  pitch_pos (dry)
    (4, -1),  # 9  pitch_neg
    (3, 1),  # 10 roll_pos  (drx)
    (3, -1),  # 11 roll_neg
)
CALIB_EFFICIENT_DIMS: tuple[int, ...] = (0, 1, 2, 5, 4, 3)  # EFFICIENT_SEGMENT_NAMES x, y, z, yaw, pitch, roll


class CalibStroke(NamedTuple):
    dim: int  # arm command dim 0..5 (dx dy dz drx dry drz)
    value: float  # the constant per-step command (input units)
    n: int  # number of commands
    first: int  # first command row
    last: int  # last command row (inclusive)


def calib_strokes(cal_action, *, atol: float = 1e-6) -> tuple[list[CalibStroke], list[int]]:
    """The calibration clip's maximal constant single-dimension command runs.

    cal_action [Tc, >=6] (frame t = the state AFTER action t; the clip starts moving at action 0, so frame 0 is already
    one step into the first stroke). Returns (strokes, settle): strokes in time order, settle = the last row of every
    pause. Raises ValueError when a moving row commands more than one arm dim.
    """
    a = np.asarray(cal_action, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] < 6:
        raise ValueError(f"calibration commands must be [Tc, >=6], got shape {a.shape}")
    a = a[:, :6]
    T = len(a)
    moving = (np.abs(a) > atol).any(1)
    strokes: list[CalibStroke] = []
    settle: list[int] = []
    t = 0
    while t < T:
        j = t
        if moving[t]:
            while j + 1 < T and moving[j + 1] and np.array_equal(a[j + 1], a[t]):
                j += 1
            nz = np.flatnonzero(np.abs(a[t]) > atol)
            if len(nz) != 1:
                raise ValueError(f"calibration stroke at row {t} moves {len(nz)} action dims (expected exactly one)")
            strokes.append(CalibStroke(int(nz[0]), float(a[t, nz[0]]), j - t + 1, t, j))
        else:
            while j + 1 < T and not moving[j + 1]:
                j += 1
            settle.append(j)
        t = j + 1
    return strokes, settle


def calib_command_segments(cal_action, seg_len: int = 5, *, efficient: bool = False) -> list[list[int]]:
    """Calibration slots from the clip's COMMAND strokes -> one frame-index list (length ``seg_len``) per slot.

    Requires exactly 12 strokes covering every (dim, sign) once -- 6 DoF x out-and-back, which every sim clip is --
    and raises ValueError otherwise (the caller then uses the null calibration). ``efficient=False``: 12 slots in
    ``CALIB_STROKE_SLOTS`` order; ``efficient=True``: 6 slots (x, y, z, yaw, pitch, roll), each the DoF's OUT stroke
    (its first in time = move_range movement_order's sign, like the pose path's efficient mode). A stroke over rows
    r0..r1 moves frames r0-1 .. r1 (calibration frames are recorded after their action) and the OSC response settles
    ~2 frames later, so the slot's frames are ``round(linspace(max(0, r0 - 1), min(Tc - 1, r1 + 2), seg_len))``. Its
    action is ``action7_for_frames(steps, frames, "calibration")``: the stroke's commands summed / composed (a stroke
    starting at row 0 keeps 11 of 12 rows, since frame 0 is already one step in).
    """
    seg_len = int(seg_len)
    if seg_len < 2:
        raise ValueError(f"seg_len must be >= 2, got {seg_len}")
    strokes, _ = calib_strokes(cal_action)
    if len(strokes) != len(CALIB_STROKE_SLOTS):
        raise ValueError(f"calibration clip has {len(strokes)} command strokes, expected {len(CALIB_STROKE_SLOTS)}")
    by_key: dict[tuple[int, int], CalibStroke] = {}
    for st in strokes:
        key = (st.dim, 1 if st.value > 0 else -1)
        if key in by_key:
            raise ValueError(f"calibration clip has two strokes on dim {key[0]} sign {key[1]:+d}")
        by_key[key] = st
    Tc = len(np.asarray(cal_action))

    def _frames(st: CalibStroke) -> list[int]:
        lo, hi = max(0, st.first - 1), min(Tc - 1, st.last + 2)
        return np.round(np.linspace(lo, hi, seg_len)).astype(np.int64).tolist()

    if not efficient:
        return [_frames(by_key[k]) for k in CALIB_STROKE_SLOTS]
    out = []
    for dim in CALIB_EFFICIENT_DIMS:
        out.append(_frames(min((by_key[(dim, 1)], by_key[(dim, -1)]), key=lambda st: st.first)))
    return out
