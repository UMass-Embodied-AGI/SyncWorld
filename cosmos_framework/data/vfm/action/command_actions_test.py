# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cosmos_framework.data.vfm.action import command_actions as ca

_SPLIT_OMRON = {"right": [0, 6], "right_gripper": [6, 7], "base": [7, 10], "torso": [10, 11]}  # real registry value


def _omron_rows(rng: np.random.Generator, T: int, grip=None) -> np.ndarray:
    rows = np.zeros((T, 12), dtype=np.float32)
    rows[:, :6] = rng.uniform(-1.0, 1.0, size=(T, 6))
    rows[:, 6] = rng.choice([-1.0, 1.0], size=T) if grip is None else grip
    rows[:, 11] = -1.0
    return rows


# ------------------------------------------------------------------------------------------------ units
@pytest.mark.L0
def test_translation_units_and_clip():
    np.testing.assert_allclose(ca.translation_command_to_cm([1.0, -1.0, 0.5]), [5.0, -5.0, 2.5])
    v = np.random.default_rng(0).uniform(-1, 1, size=(50, 3))
    np.testing.assert_allclose(ca.translation_command_to_cm(v), v * 5.0, atol=1e-12)
    # robosuite clips the controller input to [-1, 1] before scaling (base_controller.scale_action)
    np.testing.assert_allclose(ca.translation_command_to_cm([1.7, -3.0, 0.0]), [5.0, -5.0, 0.0])
    np.testing.assert_allclose(ca.translation_command_to_cm([1.7, 0, 0], clip=False), [8.5, 0, 0])
    with pytest.raises(ValueError, match="non-finite"):
        ca.translation_command_to_cm([np.nan, 0, 0])


@pytest.mark.L0
def test_rotvec_to_euler_is_exact_scipy_extrinsic_xyz():
    rng = np.random.default_rng(1)
    v = rng.uniform(-1, 1, size=(200, 3))
    ours = ca.rotation_command_to_euler_xyz_deg(v)
    ref = Rotation.from_rotvec(v * 0.5).as_euler("xyz", degrees=True)
    np.testing.assert_array_equal(ours, ref)
    # extrinsic x, y, z == Rz(yaw) @ Ry(pitch) @ Rx(roll), the same matrix robosuite applies
    for (r, p, y), rv in zip(np.deg2rad(ours[:20]), v[:20] * 0.5):
        m = (
            Rotation.from_rotvec([0, 0, y]).as_matrix()
            @ Rotation.from_rotvec([0, p, 0]).as_matrix()
            @ Rotation.from_rotvec([r, 0, 0]).as_matrix()
        )
        np.testing.assert_allclose(m, Rotation.from_rotvec(rv).as_matrix(), atol=1e-12)
    # leading shape is preserved
    assert ca.rotation_command_to_euler_xyz_deg(rng.uniform(-1, 1, size=(2, 4, 3))).shape == (2, 4, 3)


@pytest.mark.L0
def test_euler_convention_matches_dataset_pose_utils():
    from cosmos_framework.data.vfm.action.pose_utils import convert_rotation

    rv = np.random.default_rng(2).uniform(-0.5, 0.5, size=(100, 3))
    dataset = convert_rotation(rv.astype(np.float32), "axisangle", "euler_xyz") * ca.DEG_PER_RAD
    np.testing.assert_allclose(ca.rotvec_to_euler_xyz_deg(rv), dataset, atol=1e-4)


@pytest.mark.L0
def test_single_axis_and_small_angle_sanity():
    one_unit_deg = np.degrees(0.005)  # 0.01 normalized units = 0.005 rad
    for axis in range(3):
        u = np.zeros(3)
        u[axis] = 1.0
        e = ca.rotation_command_to_euler_xyz_deg(u / 100)
        expect = np.zeros(3)
        expect[axis] = one_unit_deg
        np.testing.assert_allclose(e, expect, atol=1e-12)
        e = ca.rotation_command_to_euler_xyz_deg(-u)  # -0.5 rad on one axis
        expect[axis] = -np.degrees(0.5)
        np.testing.assert_allclose(e, expect, atol=1e-10)
    # small angles: euler ~= rotvec to second order
    u = np.random.default_rng(3).uniform(-2, 2, size=(100, 3))  # <= 0.01 rad per axis
    e = ca.rotation_command_to_euler_xyz_deg(u / 100)
    np.testing.assert_allclose(e, np.degrees(u * 0.005), atol=1e-2)


@pytest.mark.L0
def test_extreme_corners_have_no_gimbal_lock_and_round_trip():
    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T.astype(np.float64)
    e = ca.rotation_command_to_euler_xyz_deg(corners)
    assert np.abs(e[:, 1]).max() < 60.0
    back = Rotation.from_euler("xyz", e, degrees=True).as_rotvec() / 0.5
    np.testing.assert_allclose(back, corners, atol=1e-12)


@pytest.mark.L0
def test_action7_round_trip():
    rng = np.random.default_rng(4)
    rows = _omron_rows(rng, 64)
    a7 = ca.commands_to_action7(rows)
    assert a7.shape == (64, 7) and a7.dtype == np.float32
    back = ca.action7_to_command7(a7)
    np.testing.assert_allclose(back[:, :6], rows[:, :6], atol=1e-5)
    np.testing.assert_array_equal(back[:, 6], rows[:, 6])
    np.testing.assert_array_equal(a7[:, 6], (rows[:, 6] < 0).astype(np.float32))


# ------------------------------------------------------------------------------------------------ gripper
@pytest.mark.L0
def test_gripper_mapping():
    g = ca.gripper_command_to_open
    np.testing.assert_array_equal(g([-1, 1, 1, -1]), [1, 0, 0, 1])
    np.testing.assert_array_equal(g([-0.05, 0.3]), [1, 0])  # sign only
    holds = [0, -1, 1, 0, 0, -1, 0]
    np.testing.assert_array_equal(g(holds), [1, 1, 0, 0, 0, 1, 1])  # carry, leading hold = initial_open
    np.testing.assert_array_equal(g(holds, initial_open=0.0), [0, 1, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(g(holds, hold="open"), [1, 1, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(g(holds, hold=0.5), [0.5, 1, 0, 0.5, 0.5, 1, 0.5])
    assert g([-1, 1]).dtype == np.float32
    with pytest.raises(ValueError, match="hold"):
        g([0, 1], hold="closed")
    with pytest.raises(ValueError, match="non-finite"):
        g([0, np.nan])


# ------------------------------------------------------------------------------------------------ layouts
@pytest.mark.L0
def test_layout_slicing():
    rng = np.random.default_rng(5)
    rows = _omron_rows(rng, 10)
    arm, grip = ca.split_command(rows)
    np.testing.assert_array_equal(arm, rows[:, :6])
    np.testing.assert_array_equal(grip, rows[:, 6])
    assert not ca.constant_dim_violations(rows).any()
    moving = rows.copy()
    moving[3, 8] = 0.4  # base y velocity
    moving[7, 11] = 1.0  # base mode
    np.testing.assert_array_equal(np.flatnonzero(ca.constant_dim_violations(moving)), [3, 7])
    with pytest.raises(ValueError, match="base/torso/mode"):
        ca.split_command(moving)
    ca.split_command(moving, strict=False)
    panda = rows[:, :7]
    arm7, grip7 = ca.split_command(panda)
    np.testing.assert_array_equal(arm7, rows[:, :6])
    np.testing.assert_array_equal(grip7, rows[:, 6])

    assert ca.layout_from_split_indexes(_SPLIT_OMRON, 12) is ca.ROBOCASA_PANDA_OMRON
    assert ca.layout_from_split_indexes({"right": [0, 6], "right_gripper": [6, 7]}, 7) is ca.ROBOMIMIC_PANDA
    assert ca.layout_from_split_indexes({}, 7) is ca.ROBOMIMIC_PANDA  # robosuite 1.4: no split recorded
    with pytest.raises(ValueError, match="unknown"):
        ca.layout_from_split_indexes({"right": [0, 6], "right_gripper": [7, 8]}, 12)
    with pytest.raises(ValueError, match="width 9"):
        ca.split_command(np.zeros((4, 9)))
    with pytest.raises(ValueError, match="width"):
        ca.split_command(rows, ca.ROBOMIMIC_PANDA)


# ------------------------------------------------------------------------------------------------ alignment
@pytest.mark.L0
def test_rollout_kind_and_offset():
    for name, kind in [
        ("expert", "expert"),
        ("expert_replay", "expert"),
        ("/u/set_0/T/episode_4/camera_poses_0/expert/", "expert"),
        ("counterfactual_001_00", "counterfactual"),
        ("counterfactual_105", "counterfactual"),
        ("counterfactual", "counterfactual"),
        ("perturb_003", "counterfactual"),
        ("calibration", "calibration"),
    ]:
        assert ca.rollout_kind(name) == kind, name
    assert [ca.action_offset(k) for k in ("expert", "counterfactual", "calibration")] == [0, 1, 1]
    with pytest.raises(ValueError, match="unrecognized"):
        ca.rollout_kind("scripted_thing")
    assert ca.rollout_kind("scripted_thing", strict=False) == "counterfactual"


@pytest.mark.L0
def test_future_indices_by_rollout_type():
    np.testing.assert_array_equal(ca.future_action_indices(10, 16, "expert"), np.arange(10, 26))  # action[t0+k-1]
    np.testing.assert_array_equal(ca.future_action_indices(10, 16, "counterfactual"), np.arange(11, 27))  # [t0+k]
    np.testing.assert_array_equal(ca.future_action_indices(10, 16, "calibration"), np.arange(11, 27))
    T = 100  # the last valid window start is T - 1 - n for both kinds
    ca.future_action_indices(T - 1 - 16, 16, "counterfactual", T)
    ca.future_action_indices(T - 1 - 16, 16, "expert", T)
    with pytest.raises(ValueError, match="rollout has 100"):
        ca.future_action_indices(T - 16, 16, "counterfactual", T)
    idx, ok = ca.incoming_action_indices([0, 1, 5], "expert", T)
    np.testing.assert_array_equal(idx, [-1, 0, 4])
    np.testing.assert_array_equal(ok, [False, True, True])
    idx, ok = ca.incoming_action_indices([0, 1, 99], "counterfactual", T)
    np.testing.assert_array_equal(idx, [0, 1, 99])
    assert ok.all()
    np.testing.assert_array_equal(ca.interval_action_indices(3, 6, "expert"), [3, 4, 5])
    np.testing.assert_array_equal(ca.interval_action_indices(3, 6, "counterfactual"), [4, 5, 6])
    assert len(ca.interval_action_indices(4, 4, "expert")) == 0


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["expert", "counterfactual"])
def test_stride1_clip_equals_future_rows(kind):
    steps = ca.command_steps(_omron_rows(np.random.default_rng(6), 60))
    t0 = 20
    got = ca.action7_for_frames(steps, range(t0, t0 + 17), kind)
    ref = steps.action7[ca.future_action_indices(t0, 16, kind)]
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(ca.future_action7(steps, t0, 16, kind), ref)


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["expert", "counterfactual"])
def test_strided_history_aggregates_and_pads(kind):
    rng = np.random.default_rng(7)
    steps = ca.command_steps(_omron_rows(rng, 40))
    off = ca.action_offset(kind)
    frames = [3, 6, 9, 9, 9]  # stride 3, two last-frame pads
    got = ca.action7_for_frames(steps, frames, kind)
    assert got.shape == (4, 7)
    for j, (a, b) in enumerate([(3, 6), (6, 9)]):
        idx = np.arange(a + off, b + off)
        np.testing.assert_allclose(got[j, :3], steps.translation_cm[idx].sum(0), atol=1e-5)
        total = np.eye(3)
        for i in idx:  # later commands on the LEFT, like OSC's goal update
            total = Rotation.from_rotvec(steps.rotvec_rad[i]).as_matrix() @ total
        np.testing.assert_allclose(
            Rotation.from_euler("xyz", got[j, 3:6].astype(np.float64), degrees=True).as_matrix(), total, atol=1e-5
        )
        assert got[j, 6] == steps.gripper_open[idx[-1]]
    np.testing.assert_array_equal(got[2:, :6], 0.0)
    assert (got[2:, 6] == steps.gripper_open[9 - 1 + off]).all()
    # frame-0 pad: the expert has no incoming command (initial_open), an action rollout's frame 0 follows action 0
    pad0 = ca.action7_for_frames(steps, [0, 0], kind, initial_open=0.25)
    assert pad0[0, 6] == (0.25 if kind == "expert" else steps.gripper_open[0])


@pytest.mark.L0
def test_frames_validation_and_hold_carry_across_window():
    steps = ca.command_steps(_omron_rows(np.random.default_rng(8), 20))
    with pytest.raises(ValueError, match="non-decreasing"):
        ca.action7_for_frames(steps, [5, 4], "expert")
    with pytest.raises(ValueError, match="non-negative"):
        ca.action7_for_frames(steps, [-1, 2], "expert")
    with pytest.raises(ValueError, match="rollout has 20"):
        ca.action7_for_frames(steps, [10, 20], "counterfactual")  # needs action[20]
    assert ca.action7_for_frames(steps, [10, 20], "expert").shape == (1, 7)  # expert stops at action[19]
    # a window opening on a hold inherits the pre-window close (carry runs over the whole rollout)
    grip = np.array([-1, 1, 0, 0, 0, 0], dtype=np.float32)
    rows = _omron_rows(np.random.default_rng(9), 6, grip=grip)
    steps = ca.command_steps(rows)
    np.testing.assert_array_equal(steps.gripper_open, [1, 0, 0, 0, 0, 0])
    assert (ca.action7_for_frames(steps, [3, 4, 5], "counterfactual")[:, 6] == 0).all()


# ------------------------------------------------------------------------------------------------ axis conjugation
def _signed_permutations() -> list[np.ndarray]:
    """All 24 proper signed permutation matrices (the dataset's axis-aug draws, mode "all")."""
    import itertools

    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            S = np.zeros((3, 3))
            for j, ax in enumerate(perm):
                S[ax, j] = signs[j]
            if np.linalg.det(S) > 0:
                out.append(S)
    assert len(out) == 24
    return out


def _euler_to_matrix(e_deg) -> np.ndarray:
    return Rotation.from_euler("xyz", np.asarray(e_deg, np.float64), degrees=True).as_matrix()


@pytest.mark.L0
def test_conjugate_steps_is_exact_matrix_conjugation():
    rng = np.random.default_rng(10)
    steps = ca.command_steps(_omron_rows(rng, 50))
    rotations = _signed_permutations() + [Rotation.random(random_state=k).as_matrix() for k in range(4)]
    for S in rotations:
        s = float(rng.uniform(0.7, 1.5))
        out = ca.conjugate_steps(steps, S, s)
        np.testing.assert_allclose(out.translation_cm, s * (S.T @ steps.translation_cm.T).T, atol=1e-12)
        np.testing.assert_allclose(out.rotvec_rad, (S.T @ steps.rotvec_rad.T).T, atol=1e-12)
        for i in range(0, 50, 7):  # R(S^T w) == S^T R(w) S, and the euler angles are those of that rotation
            want = S.T @ Rotation.from_rotvec(steps.rotvec_rad[i]).as_matrix() @ S
            np.testing.assert_allclose(Rotation.from_rotvec(out.rotvec_rad[i]).as_matrix(), want, atol=1e-12)
            np.testing.assert_allclose(_euler_to_matrix(out.euler_xyz_deg[i]), want, atol=1e-12)
        np.testing.assert_array_equal(out.gripper_open, steps.gripper_open)
    # identity is a no-op (the same object); a reflection or a non-rotation is refused
    assert ca.conjugate_steps(steps, np.eye(3, dtype=np.float32), 1.0) is steps
    with pytest.raises(ValueError, match="proper rotation"):
        ca.conjugate_steps(steps, np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="proper rotation"):
        ca.conjugate_steps(steps, 2 * np.eye(3))
    with pytest.raises(ValueError, match="> 0"):
        ca.conjugate_steps(steps, np.eye(3), 0.0)


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["expert", "counterfactual"])
def test_conjugation_commutes_with_item_composition(kind):
    """Conjugating the per-step commands, then composing an item, equals conjugating the composed item: the history's
    3-row composites and the calibration sums are relabeled exactly like a single step."""
    rng = np.random.default_rng(11)
    steps = ca.command_steps(_omron_rows(rng, 60))
    frames = [3, 6, 9, 12, 12, 30, 31]
    plain = ca.action7_for_frames(steps, frames, kind).astype(np.float64)
    for S in _signed_permutations()[::5]:
        s = 1.3
        aug = ca.action7_for_frames(ca.conjugate_steps(steps, S, s), frames, kind).astype(np.float64)
        np.testing.assert_allclose(aug[:, :3], s * plain[:, :3] @ S, atol=1e-4)
        for j in range(len(plain)):
            np.testing.assert_allclose(
                _euler_to_matrix(aug[j, 3:6]), S.T @ _euler_to_matrix(plain[j, 3:6]) @ S, atol=1e-5
            )
        np.testing.assert_array_equal(aug[:, 6], plain[:, 6])


def _random_poses(rng: np.random.Generator, T: int, step_cm: float = 1.0, step_rad: float = 0.03) -> np.ndarray:
    mats = np.tile(np.eye(4), (T, 1, 1))
    R = Rotation.identity()
    t = np.zeros(3)
    for i in range(T):
        mats[i, :3, :3] = R.as_matrix()
        mats[i, :3, 3] = t
        R = Rotation.from_rotvec(rng.normal(size=3) * step_rad) * R
        t = t + rng.normal(size=3) * step_cm / 100.0
    return mats


@pytest.mark.L0
def test_conjugation_is_the_base_frame_relabel_of_the_scene():
    """t' = s S^T t, w' = S^T w on the commands == the deltas of the poses relabeled in the BASE frame
    (R' = S^T R, t' = s S^T t). With the default pose-fallback gains (x3.85 / x4.25) + per-axis clip it still
    holds for the signed permutations at s = 1 (they map axes onto axes, and the clip range is the same on every
    axis)."""
    rng = np.random.default_rng(12)
    mats = _random_poses(rng, 40, step_cm=2.0, step_rad=0.15)  # x3.85 / x4.25 saturates some axes
    gopen = (rng.uniform(size=40) > 0.3).astype(np.float32)

    def relabel(S, s):
        out = mats.copy()
        out[:, :3, :3] = np.einsum("ji,tjk->tik", S, mats[:, :3, :3])
        out[:, :3, 3] = s * mats[:, :3, 3] @ S
        return out

    for S in _signed_permutations()[::3] + [Rotation.random(random_state=5).as_matrix()]:
        raw = ca.pose_fallback_steps(mats, gopen, trans_gain=1.0, rot_gain=1.0, clip=False)
        want = ca.pose_fallback_steps(relabel(S, 1.4), gopen, trans_gain=1.0, rot_gain=1.0, clip=False)
        got = ca.conjugate_steps(raw, S, 1.4)
        np.testing.assert_allclose(got.translation_cm, want.translation_cm, atol=1e-9)
        np.testing.assert_allclose(got.rotvec_rad, want.rotvec_rad, atol=1e-9)
    clipped = ca.pose_fallback_steps(mats, gopen)
    assert (np.abs(clipped.rotvec_rad) >= 0.5 - 1e-12).any() and (np.abs(clipped.translation_cm) >= 5 - 1e-12).any()
    for S in _signed_permutations():
        want = ca.pose_fallback_steps(relabel(S, 1.0), gopen)
        got = ca.conjugate_steps(clipped, S, 1.0)
        np.testing.assert_allclose(got.translation_cm, want.translation_cm, atol=1e-9)
        np.testing.assert_allclose(got.rotvec_rad, want.rotvec_rad, atol=1e-9)


# ------------------------------------------------------------------------------------------------ pose fallback
@pytest.mark.L0
def test_pose_fallback_gains_clip_alignment_and_gripper():
    T = 6
    mats = np.tile(np.eye(4), (T, 1, 1))
    mats[:, 0, 3] = [0.0, 0.01, 0.02, 0.05, 0.05, 0.05]  # +1 cm, +1 cm, +3 cm (clipped at x3.85), 0, 0
    yaw = np.radians([0, 2, 4, 14, 14, 14])  # +2 deg, +2 deg, +10 deg (clipped at 0.5 rad), 0, 0
    mats[:, :3, :3] = Rotation.from_euler("z", yaw[:, None]).as_matrix()
    gopen = np.array([0.9, 0.9, 0.2, 0.2, 0.8, 0.8])
    st = ca.pose_fallback_steps(mats, gopen)
    np.testing.assert_allclose(st.translation_cm[:, 0], [3.85, 3.85, 5.0, 0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(st.rotvec_rad[:, 2], [np.radians(2) * 4.25] * 2 + [0.5, 0, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(st.gripper_open, [1, 0, 0, 1, 1, 1])  # row i = state of frame i+1
    real = ca.pose_fallback_steps(mats, gopen, trans_gain=1.0, rot_gain=1.0, clip=False)
    np.testing.assert_allclose(real.translation_cm[:, 0], [1, 1, 3, 0, 0, 0], atol=1e-9)
    # expert alignment: the item over frames f..g is rows f..g-1; the pose path's gripper sits on the target frame
    a7 = ca.action7_for_frames(st, [0, 1, 3, 3], "expert", initial_open=1.0)
    np.testing.assert_allclose(a7[0, :3], [3.85, 0, 0], atol=1e-5)
    np.testing.assert_allclose(a7[1, :3], [3.85 + 5.0, 0, 0], atol=1e-5)
    assert a7[2, :6].tolist() == [0.0] * 6 and a7[2, 6] == 0.0  # pad: zero motion, gripper of frame 3
    assert ca.action7_for_frames(st, [0, 0], "expert", initial_open=1.0)[0, 6] == 1.0
    with pytest.raises(ValueError, match="gopen"):
        ca.pose_fallback_steps(mats, gopen[:-1])


# ------------------------------------------------------------------------------------------------ calibration strokes
def _calib_clip(
    order=("Z-", "X-", "Y-", "Pitch+", "Yaw-", "Roll-"),
    n_pos=12,
    n_rot=19,
    v_pos=0.19,
    v_rot=0.22,
    pause=10,
    gripper=-1.0,
    width=12,
) -> np.ndarray:
    """A synthetic clip shaped like the real ones: per DoF an out stroke, a pause, the back stroke, a pause."""
    dim_of = {"X": 0, "Y": 1, "Z": 2, "ROLL": 3, "PITCH": 4, "YAW": 5}
    rows = []
    for tok in order:
        d, sign = dim_of[tok[:-1].upper()], (1.0 if tok[-1] == "+" else -1.0)
        n, v = (n_pos, v_pos) if d < 3 else (n_rot, v_rot)
        for sgn in (sign, -sign):
            r = np.zeros(width, np.float32)
            r[d] = sgn * v
            rows += [r] * n + [np.zeros(width, np.float32)] * pause
    a = np.stack(rows)
    a[:, 6] = gripper
    if width == 12:
        a[:, 11] = -1.0
    return a


@pytest.mark.L0
def test_calib_command_segments_slot_mapping_and_frames():
    a = _calib_clip()
    strokes, settle = ca.calib_strokes(a)
    assert [(s.dim, int(np.sign(s.value))) for s in strokes] == [
        (2, -1),
        (2, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 1),
        (4, 1),
        (4, -1),
        (5, -1),
        (5, 1),
        (3, -1),
        (3, 1),
    ]
    assert len(settle) == 12
    segs = ca.calib_command_segments(a, 5)
    assert len(segs) == 12 and all(len(s) == 5 for s in segs)
    by_key = {(s.dim, 1 if s.value > 0 else -1): s for s in strokes}
    steps = ca.command_steps(a)
    for slot, (dim, sign) in enumerate(ca.CALIB_STROKE_SLOTS):
        st = by_key[(dim, sign)]
        lo, hi = max(0, st.first - 1), min(len(a) - 1, st.last + 2)
        assert segs[slot] == np.round(np.linspace(lo, hi, 5)).astype(int).tolist()
        act = ca.action7_for_frames(steps, segs[slot], "calibration").astype(np.float64)
        n_kept = st.n - (1 if st.first == 0 else 0)  # frame 0 is already one step into a stroke at row 0
        if dim < 3:
            want = np.zeros(3)
            want[dim] = sign * n_kept * abs(st.value) * 5.0
            np.testing.assert_allclose(act[:, :3].sum(0), want, atol=1e-4)
            assert np.abs(act[:, 3:6]).max() == 0
        else:
            total = np.eye(3)
            for row in act:
                total = _euler_to_matrix(row[3:6]) @ total
            rv = Rotation.from_matrix(total).as_rotvec()
            want = np.zeros(3)
            want[dim - 3] = sign * n_kept * abs(st.value) * 0.5
            np.testing.assert_allclose(rv, want, atol=1e-5)
            assert np.abs(act[:, :3]).max() == 0
        assert (act[:, 6] == 1.0).all()  # robocasa calibration gripper -1 = open
    # efficient: the OUT stroke of each DoF (movement_order's sign), slots x, y, z, yaw, pitch, roll
    eff = ca.calib_command_segments(a, 5, efficient=True)
    outs = {2: (2, -1), 0: (0, -1), 1: (1, -1), 4: (4, 1), 5: (5, -1), 3: (3, -1)}
    assert eff == [segs[ca.CALIB_STROKE_SLOTS.index(outs[d])] for d in ca.CALIB_EFFICIENT_DIMS]


@pytest.mark.L0
def test_calib_command_segments_refuse_malformed_clips():
    a = _calib_clip()
    with pytest.raises(ValueError, match="11 command strokes"):
        ca.calib_command_segments(a[: np.flatnonzero(np.abs(a[:, :6]).sum(1))[-1] - 30])
    two = a.copy()
    two[5, 1] = 0.1  # a row commanding two dims
    with pytest.raises(ValueError, match="2 action dims"):
        ca.calib_command_segments(two)
    dup = _calib_clip(order=("Z-", "Z-", "Y-", "Pitch+", "Yaw-", "Roll-"))
    with pytest.raises(ValueError, match="two strokes"):
        ca.calib_command_segments(dup)
    split = a.copy()
    first = np.flatnonzero(np.abs(split[:, :6]).sum(1))[0]
    split[first + 3, 2] *= 0.5  # one stroke broken in three runs -> 14 strokes
    with pytest.raises(ValueError, match="14 command strokes"):
        ca.calib_command_segments(split)


# ------------------------------------------------------------------------------------------------ gripper init
@pytest.mark.L0
def test_leading_holds_take_the_frame0_pose_state():
    rows = _omron_rows(np.random.default_rng(15), 8, grip=np.array([0, 0, 1, 0, -1, 0, 0, 0], np.float32))
    np.testing.assert_array_equal(ca.command_steps(rows, initial_open=0.0).gripper_open, [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(ca.command_steps(rows, initial_open=1.0).gripper_open, [1, 1, 0, 0, 1, 1, 1, 1])
    # a robomimic calibration clip is all holds: it reads the pose's frame-0 state throughout
    hold = _calib_clip(gripper=0.0, width=7)
    assert set(ca.command_steps(hold, initial_open=1.0).gripper_open.tolist()) == {1.0}
    assert set(ca.command_steps(hold, initial_open=0.0).gripper_open.tolist()) == {0.0}
