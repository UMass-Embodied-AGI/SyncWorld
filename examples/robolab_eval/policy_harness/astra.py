# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The policy interface, aligned with the Astra report's Direct Policy defaults.

"Astranomy: An empirical study of GPT-6 Astra as a native robot policy" (NVIDIA, 2026), Table 2 Direct Policy: absolute
end-effector poses, dynamic chunks of 3-15 actions, three observations at t-14, t-7 and t with no persistent
conversation, gripper and camera geometry in the prompt, observation-to-action calls; three camera views at 384x216 and
15 Hz control. Here:

- Every decision is a new thread (no conversation across decisions). Its first message carries the task and the three
  observations, each with the left shoulder, right shoulder and wrist images (384x216) and RoboLab's proprioception.
- The developer prompt is the report's Direct base prompt plus its gripper-geometry and camera-calibration sections,
  verbatim except that the reply is a JSON object (``actions``) instead of an ``emit_eef_actions`` tool call. The
  report's camera table equals RoboLab's camera configuration.
- A reply holds 3-15 absolute rows ``[x, y, z, qw, qx, qy, qz, gripper]`` of the Robotiq base_link in the robot-root
  frame, one control step each. The client normalises quaternions and limits each row to 0.02 m and 0.1 rad from the
  previous one (the first from the measured pose), as the report's client does; the gripper is closed for values
  >= 0.5. There are no text fields, no task-success feedback and no step budget in the prompt.

Preview arms (oracle, world model) add only what previews need: ``decision`` (imagine / execute) and ``candidate_id``.
A preview shows the predicted three views after the middle and the last row of the proposed chunk, imagined exactly as
the chunk would execute (for a world model padded with a hold of the last row to whole 16-step rounds; the padded
frames are not shown). Previews are budgeted per decision and per gripper phase, and while previews remain a decision
with candidates executes one of them unchanged.

The ``--astra-*`` options (``AstraConfig``) add fixed-length previews with prefix execution (``execute_steps``),
alignment-only world-model previews cut before the gripper change, enlarged views, a preview-budget line and a
gripper-command line.
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from policy_harness.geometry import quat_from_rotvec_wxyz, quat_mul_wxyz, rotvec_from_quat_wxyz
from policy_harness.imagination import Imagination, ImaginationError, Imaginer
from policy_harness.llm import PolicyModel, PolicyOutputError
from policy_harness.trace import EpisodeTrace, resize_for_model

CONTRACT = "astra_direct_v1"
CAMERAS = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")
CAMERA_LABELS = {
    "over_shoulder_left_camera": "left shoulder",
    "over_shoulder_right_camera": "right shoulder",
    "wrist_cam": "wrist",
}
# RoboLab's proprioception terms, in the order they are listed to the policy.
PROPRIO_KEYS = ("ee_pos", "ee_quat", "eef_pos", "eef_quat", "gripper_pos", "arm_joint_pos")

BASE_PROMPT = """\
You control a simulated DROID robot, which is a Franka Panda arm with a Robotiq 2F-85 gripper. Work toward the user's \
manipulation goal using the chronological RGB frames and synchronized proprioception in each observation. Re-check the \
left shoulder, right shoulder, and wrist views after every motion. Prefer small, deliberate motions. Avoid \
self-collision, the table, and unrelated objects.

DROID uses a fixed robot-root Cartesian frame: +x points forward from the robot base across the tabletop, +y points to \
the robot's left, and +z points upward away from the tabletop. EEF position coordinates and Cartesian motion targets \
use these fixed axes; they do not rotate with the gripper. The ee_pos/ee_quat fields and EEF action poses describe the \
Robotiq base_link at the gripper mount flange, not the fingertip center. The eef_pos/eef_quat fields describe a \
separate rotated compatibility frame and are not the EEF action-pose convention. Quaternions describe the orientation \
of the local base_link axes in the robot-root frame. Positive roll, pitch, and yaw follow the right-hand rule about the \
fixed robot-root +x, +y, and +z axes.

Each EEF action is an ABSOLUTE pose of the Robotiq base_link in the DROID robot root frame: [x, y, z, qw, qx, qy, qz, \
gripper]. Positions are metres, quaternions use unit wxyz order, and gripper is 0=open or 1=closed. The client \
normalizes quaternions and enforces sequential Cartesian step limits, but those checks do not replace careful planning.

EXECUTION TIMING
Each action row runs for one control interval: 0.066666667 seconds (15 Hz) in this environment. A row specifies a \
target; it does not wait until that target is reached. API response time does not advance simulation.

Translation targets are limited to 0.02 m per row and rotation changes to 0.1 rad per row. Actual movement may be \
smaller. The gripper command still executes even when the requested arm movement is shortened. Use measured \
ee_pos/ee_quat to assess arrival.

Respond with exactly one JSON object matching the schema whose actions field contains between {min_rows} and \
{max_rows} consecutive absolute 8D EEF actions. Each action is [x, y, z, qw, qx, qy, qz, gripper] for the Robotiq \
base_link in the DROID robot-root frame. Specify every executed control target explicitly; the client does not \
interpolate between model-emitted actions. Choose the number of actions needed before the next visual replan."""

GRIPPER_GEOMETRY = """\
GRIPPER GEOMETRY
The action pose and ee_pos/ee_quat locate the Robotiq base_link mounting flange. The finger pads extend along \
flange-local +X. The two opposing pads are separated along flange-local Y; closing reduces this separation. These \
local directions rotate with ee_quat, while action x/y/z remain robot-root axes.

The following approximate linkage geometry gives the midpoint between the pad centers, t_pad=[d,0,0] metres in the \
flange frame, and the inner-face gap. g is measured gripper_pos[0], normalized closure (0=open, 1=fully closed). It is \
different from the binary gripper action requesting open or closed.
g d (metres) inner-face gap (metres)
0.00 0.13010 0.0850
0.25 0.13651 0.0666
0.50 0.14101 0.0461
0.75 0.14343 0.0242
1.00 0.14366 0.0018
Interpolate for intermediate openings. Contact can deflect the linkage; these are geometric reference values, not \
exact contact locations or a grasp detector.

Use p_pad = p_flange + R(ee_quat) * t_pad, and choose a flange target with p_flange_target = desired_pad_position - \
R(target_quaternion) * t_pad. For the downward wxyz quaternion [0.7071,0,0.7071,0], local +X points downward and local \
Y points along robot-root +Y. With open fingers, the pads are about 0.13010 m below the flange and have essentially the \
same robot-root x/y. For example, an illustrative desired pad midpoint [0.40,0.10,0.05] m requires a flange target near \
[0.40,0.10,0.18010] m at that orientation and opening. At identity quaternion [1,0,0,0], the same local offset points \
along robot-root +X instead: the flange target for that illustrative pad position is [0.26990,0.10,0.05] m. Use the \
rotation for other orientations. These examples describe coordinate conversion, not the current object's pose."""

CAMERA_CALIBRATION = """\
CAMERA CALIBRATION AND TILT
These are the nominal fixed DROID RGB camera extrinsics. p_parent = t + R(q)*p_camera; each t is in metres, and each q \
is wxyz (normalize before computing R). OpenGL camera coordinates have +X image-right, +Y image-up, and -Z \
viewing-forward. Do not treat camera/image axes as robot-root action axes.

Camera Parent t q (wxyz)
wrist_cam flange [0.011,-0.031,-0.074] [-0.420,0.570,0.576,-0.409]
over_shoulder_left_camera robot_root [0.05,0.57,0.66] [-0.393,-0.195,0.399,0.805]
over_shoulder_right_camera robot_root [0.05,-0.57,0.66] [0.805,0.399,-0.195,-0.393]

For wrist_cam: p_camera_root = ee_pos + R(ee_quat)*t; R_camera_root = R(ee_quat)*R(q). Its pose relative to the flange \
stays fixed. The shoulder cameras stay fixed in robot-root space, so their flange-relative extrinsics change with the \
arm: t_camera_flange = R(ee_quat)^T*(t_camera_root-ee_pos), R_camera_flange = R(ee_quat)^T*R(q_camera_root). Use the \
pose from the same image's observation, not a newer pose when interpreting a historical image.

The wrist viewing direction in flange coordinates is approximately [0.94976,-0.00763,0.31288]: 18.24 degrees away from \
flange-local +X axis. At the downward gripper quaternion [0.7071,0,0.7071,0], this viewing direction is approximately \
[0.31288,-0.00763,-0.94976] in robot-root coordinates. It looks forward as well as down; the camera also has a lateral \
mounting offset.

Projection uses normalized image coordinates u=0 at left, v=0 at top; the optical center is (0.5,0.5). For a point \
[X,Y,Z] in OpenGL camera coordinates with Z<0: u = 0.5 + fx_norm*X/(-Z); v = 0.5 - fy_norm*Y/(-Z). wrist_cam: \
fx_norm=0.520833333, fy_norm=0.925925926. Both shoulder cameras: fx_norm=0.390625, fy_norm=0.694444444. These \
normalized intrinsics apply to the full uncropped RGB images at any aspect-preserving resize. They use each individual \
camera image, not the video mosaic.

The relation between image coordinates and robot-root coordinates depends on depth and orientation. A pixel alone gives \
a ray, not a unique 3D position."""

PREVIEW_RULES = """\
PREVIEWS
Before executing, you may preview a proposed chunk: reply with decision "imagine", the actions, and candidate_id null. \
The robot does not move and no control steps are used; the preview gets an id (c1, c2, ...) and shows the left \
shoulder, right shoulder, and wrist views predicted after the middle row and after the last row of the chunk. Then \
either execute a previewed chunk unchanged (decision "execute", its candidate_id, actions []) or revise the chunk and \
preview the revision. A decision allows at most {per_decision} previews, counting the first{phase_clause}. Once a \
decision has a preview, every changed chunk must be previewed while previews remain; when none remain, execute the best \
previewed chunk or, if you expect every previewed chunk to fail, new actions written from the current real state \
(decision "execute", candidate_id null). Without any preview, execute your actions directly (decision "execute", \
candidate_id null). Spend previews on decisive contact moments such as closing on, releasing, or rotating an object.{source}"""

# --astra-preview-rows N: previews of exactly N rows; executing a previewed chunk runs its first execute_steps rows.
PREVIEW_RULES_PREFIX = """\
PREVIEWS
Before executing, you may preview a chunk: reply with decision "imagine", exactly {preview_rows} rows of actions (the \
one exception to the {min_rows}-{max_rows} rows above), candidate_id null and execute_steps null. {plan_clause} The \
robot does not move and no control steps are used; the preview gets an id (c1, c2, ...) and shows the left shoulder, \
right shoulder, and wrist views predicted after rows {frames}{frames_clause}. Then either execute the first \
{min_rows} to {max_rows} rows of a previewed chunk (decision "execute", its candidate_id, actions [], execute_steps = \
how many of its first rows to execute) or revise the chunk and preview the revision. The rest of a previewed chunk is \
never executed; the next decision starts from the real state after the executed rows. A decision allows at most \
{per_decision} previews, counting the first{phase_clause}. Once a decision has a preview, every changed chunk must be \
previewed while previews remain; when none remain, execute the first rows of the best previewed chunk or, if you \
expect every previewed chunk to fail, {min_rows} to {max_rows} new rows written from the current real state (decision \
"execute", candidate_id null, execute_steps null). Without any preview, execute {min_rows} to {max_rows} rows \
directly (decision "execute", candidate_id null, execute_steps null). {spend_clause}{source}"""


PLAN_OUTCOME = (
    "Plan the {preview_rows} rows past the decisive moment so that the preview shows its result: after closing on an "
    "object, continue until the preview shows whether the object comes up with the gripper; after opening, until it "
    "shows where the object ends up."
)
PLAN_AS_EXECUTED = (
    "Plan all {preview_rows} rows as you mean to execute them; the preview stops before the gripper command changes, "
    "so the change and the rows after it run unseen."
)
FRAMES_UNTIL_CHANGE = (
    " - but only up to the last row before the chunk closes the gripper (before it opens the gripper if it does not "
    "close it): the views after the listed rows before that row, and after that row"
)
SPEND_CONTACT = "Spend previews on decisive contact moments such as closing on, releasing, or rotating an object."
SPEND_ALIGNMENT = (
    "Preview only chunks that close or open the gripper (grasps and releases) and execute every other move directly. A "
    "chunk whose gripper command changes at its first row cannot be previewed: the current images already show the "
    "alignment, so execute it directly, even when previews remain.{reposition}"
)
REPOSITION_RULE = (
    " If you reject every previewed chunk of a decision, the new rows you execute instead must neither open nor close "
    "the gripper: move to where the previews suggest and preview the grasp again in the next decision."
)
# --astra-wm-alignment: the world-model note for previews that stop before the gripper command changes; the policy
# judges only the alignment in the last frame before the change.
WORLD_MODEL_NOTE_ALIGN = (
    "Previews come from a video world model, not the simulator. Each preview image is the central 4:3 part of that "
    "camera's image (one eighth of the width is cut off on each side), shown at {size}; for preview images use "
    "fx_norm=0.520833333 for both shoulder cameras and fx_norm=0.694444444 for wrist_cam (fy_norm and the optical "
    "center are unchanged). Before contact the model shows the arm's motion well, best in its first steps, but it "
    "cannot predict contact: it draws almost every grasp holding and almost every release landing, whatever really "
    "happens. That is why a preview stops before the gripper command changes; the change and the rows after it are "
    "executed without being shown, and the next real images show what happened. Judge a grasp preview by the "
    "alignment in its last frame before closing: the grasp misses if the object is not between the two finger pads in "
    "the wrist view (it is beside a finger, only low between the finger bases, or entirely beyond the fingertips), if "
    "the fingertips stay above the object's top instead of reaching down beside its body (judge this in the shoulder "
    "views), or if a finger comes down on, over or against another object. Judge a release preview by whether the held "
    "object is right above its target in the last frame before opening. Along the way, look for any collision. Execute "
    "unless such a miss clearly shows; small offsets do not count. If it shows, revise the chunk by the whole error you "
    "see and preview the revision."
)


# --astra-preview-zoom: the enlarged views are introduced right after the preview intrinsics, with their scale (the
# intrinsics do not apply to them), before the note sends the above-the-object check to them.
ZOOM_NOTE = (
    " The last frame before a gripper change also comes with both shoulder views enlarged {scale:g} times relative to "
    "the preview images: each is a {px}x{px}-pixel square of the full camera image around the planned fingertip "
    "position, shown at {out}x{out}; n pixels in an enlarged view are n/{scale:g} pixels in the preview images, to which "
    "the intrinsics above apply."
)
ZOOM_OUT_PX = 384  # robolab_bridge.views.PreviewZoom.out_px


def world_model_note_align(size: str, zoom_px: int = 0) -> str:
    """``size``: the shown preview size ("384x288"); ``zoom_px``: --astra-preview-zoom (0: off)."""
    note = WORLD_MODEL_NOTE_ALIGN.format(size=size)
    if zoom_px:
        # a preview image shows the central 960 of the camera's 1280 columns at the shown width
        scale = round(ZOOM_OUT_PX * 960 / (zoom_px * int(size.split("x")[0])), 1)
        anchor = "(fy_norm and the optical center are unchanged)."
        assert note.count(anchor) == 1 and note.count("(judge this in the shoulder views)") == 1
        note = note.replace(anchor, anchor + ZOOM_NOTE.format(scale=scale, px=zoom_px, out=ZOOM_OUT_PX))
        note = note.replace("(judge this in the shoulder views)", "(judge this in the enlarged shoulder views)")
    return note


GRIPPER_COMMAND_NOTE = """\
GRIPPER COMMAND
Each observation states the gripper command in force (the gripper value of the last executed row) and the control step \
it was given at. gripper_pos is the measured closure, not the command: after a close command it can stay near 0 for \
many steps, for example while the fingers are pressed against an object, and the fingers then close as soon as they \
are free, for example when the arm moves up."""


def first_change(rows: np.ndarray, before: bool) -> int | None:
    """0-based index of the first row whose gripper command differs from the one in force before it (None: none)."""
    for index, row in enumerate(rows):
        if bool(row[7] >= 0.5) != (before if index == 0 else bool(rows[index - 1][7] >= 0.5)):
            return index
    return None


def alignment_cut(rows: np.ndarray, before: bool) -> int | None:
    """--astra-wm-alignment: 0-based row before which a preview stops - the chunk's first closing (a re-grasp may open
    first), else its first opening; None without a gripper change."""
    previous = before
    for index, row in enumerate(rows):
        closed = bool(row[7] >= 0.5)
        if closed and not previous:
            return index
        previous = closed
    return first_change(rows, before)


def preview_frame_steps(config: AstraConfig, count: int) -> list[int]:
    """0-based rows whose predicted views a preview of ``count`` rows shows: each quarter of a fixed-length preview
    (--astra-preview-rows), otherwise the middle and the last row."""
    if config.preview_rows:
        return sorted({max(0, round(count * k / 4) - 1) for k in (1, 2, 3, 4)})
    return sorted({(count + 1) // 2 - 1, count - 1})


def padded_steps(config: AstraConfig, steps: int) -> int:
    """Rows a preview of ``steps`` imagined rows sends: whole imagine_block rounds (exact without a block)."""
    block = config.imagine_block
    if not block:
        return steps
    return -(-steps // block) * block


def developer_prompt(config: AstraConfig) -> str:
    """The developer instructions of every decision: base prompt, then (with --astra-gripper-state) the gripper-command
    note, then (preview arms) the preview rules, then the report's gripper and camera geometry sections."""
    parts = [BASE_PROMPT.format(min_rows=config.min_rows, max_rows=config.max_rows)]
    if config.gripper_state_in_prompt:
        parts.append(GRIPPER_COMMAND_NOTE)
    if config.imagination_enabled:
        phase = config.max_imaginations_per_phase
        phase_clause = (
            f", and at most {phase} per gripper phase (a new phase starts whenever an executed chunk closes or opens "
            "the gripper)" if phase else ""
        )
        source = (" " + config.preview_note.strip()) if config.preview_note.strip() else ""
        if config.preview_rows:
            frames = [step + 1 for step in preview_frame_steps(config, config.preview_rows)]
            plan = PLAN_AS_EXECUTED if config.preview_until_change else PLAN_OUTCOME
            parts.append(PREVIEW_RULES_PREFIX.format(
                preview_rows=config.preview_rows, min_rows=config.min_rows, max_rows=config.max_rows,
                plan_clause=plan.format(preview_rows=config.preview_rows),
                frames=", ".join(str(f) for f in frames[:-1]) + f" and {frames[-1]}",
                frames_clause=FRAMES_UNTIL_CHANGE if config.preview_until_change else "",
                spend_clause=SPEND_ALIGNMENT.format(reposition=REPOSITION_RULE if config.reposition_after_rejection
                                                    else "") if config.preview_until_change else SPEND_CONTACT,
                per_decision=config.max_imaginations_per_decision, phase_clause=phase_clause, source=source,
            ))
        else:
            parts.append(PREVIEW_RULES.format(
                per_decision=config.max_imaginations_per_decision,
                phase_clause=phase_clause,
                source=source,
            ))
    parts.append(GRIPPER_GEOMETRY)
    parts.append(CAMERA_CALIBRATION)
    return "\n\n".join(parts)


def reply_schema(config: AstraConfig) -> dict[str, Any]:
    """One schema per episode (a per-turn schema would defeat the backend's prompt cache); row counts and values are
    checked when a reply is parsed."""
    actions = {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
    if not config.imagination_enabled:
        return {"type": "object", "properties": {"actions": actions}, "required": ["actions"],
                "additionalProperties": False}
    ids = [f"c{index + 1}" for index in range(config.max_imaginations_per_decision)]
    properties = {
        "decision": {"type": "string", "enum": ["imagine", "execute"]},
        "candidate_id": {"type": ["string", "null"], "enum": [*ids, None]},
        **({"execute_steps": {"type": ["integer", "null"]}} if config.preview_rows else {}),
        "actions": actions,
    }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class RowFormatError(ValueError):
    """A reply's actions do not satisfy the row format."""


def parse_rows(
    payload: Any, start_position_m: np.ndarray, start_quat_wxyz: np.ndarray, config: AstraConfig,
    row_count: int | None = None,
) -> tuple[np.ndarray, int]:
    """Validate 3-15 absolute rows (exactly ``row_count`` if given) and return ``(rows, clipped)``: ``(n, 8)`` float32
    targets after quaternion normalisation and the sequential limits (each row within ``max_translation_m`` and
    ``max_rotation_rad`` of the previous target, the first of the measured pose), and how many rows the limits
    shortened."""
    if not isinstance(payload, list):
        raise RowFormatError("actions must be a list of rows")
    if row_count is not None and len(payload) != row_count:
        raise RowFormatError(f"a preview's actions must hold exactly {row_count} rows, got {len(payload)}")
    if row_count is None and not config.min_rows <= len(payload) <= config.max_rows:
        raise RowFormatError(f"actions must hold between {config.min_rows} and {config.max_rows} rows, got {len(payload)}")
    position = np.asarray(start_position_m, dtype=np.float64).reshape(3).copy()
    quat = np.asarray(start_quat_wxyz, dtype=np.float64).reshape(4)
    quat = quat / np.linalg.norm(quat)
    rows, clipped = [], 0
    for index, row in enumerate(payload):
        if not isinstance(row, list) or len(row) != 8:
            raise RowFormatError(f"row {index} must be [x, y, z, qw, qx, qy, qz, gripper] (8 numbers)")
        if any(isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) for value in row):
            raise RowFormatError(f"row {index} must hold 8 finite numbers")
        target = np.asarray(row[:3], dtype=np.float64)
        target_quat = np.asarray(row[3:7], dtype=np.float64)
        norm = float(np.linalg.norm(target_quat))
        if norm < 1e-6:
            raise RowFormatError(f"row {index}: the quaternion has zero length")
        target_quat = target_quat / norm
        shortened = False
        step = target - position
        distance = float(np.linalg.norm(step))
        if distance > config.max_translation_m:
            target = position + step * (config.max_translation_m / distance)
            shortened = True
        delta = quat_mul_wxyz(target_quat, quat * np.array([1.0, -1.0, -1.0, -1.0]))  # target ⊗ previous⁻¹
        rotvec = rotvec_from_quat_wxyz(delta)
        angle = float(np.linalg.norm(rotvec))
        if angle > config.max_rotation_rad:
            target_quat = quat_mul_wxyz(quat_from_rotvec_wxyz(rotvec * (config.max_rotation_rad / angle)), quat)
            shortened = True
        target_quat = target_quat / np.linalg.norm(target_quat)
        if float(np.dot(target_quat, quat)) < 0:  # same rotation, kept continuous for the IK
            target_quat = -target_quat
        clipped += shortened
        rows.append(np.concatenate([target, target_quat, [1.0 if row[7] >= 0.5 else 0.0]]))
        position, quat = target, target_quat
    return np.asarray(rows, dtype=np.float32), clipped


@dataclass(frozen=True)
class HistoryEntry:
    offset: int  # requested: the observation of control step t - offset
    step: int  # the control step the entry was recorded at (the oldest recorded one early in an episode)
    images: dict[str, np.ndarray]
    proprio: dict[str, list[float]]


class StepHistory:
    """The images (resized for the policy) and proprioception of the last control steps, recorded by the client at
    every step, for the t-14 / t-7 / t observations. Early in an episode the oldest recorded step stands in for steps
    before the first one."""

    def __init__(self, cameras: Sequence[str], max_side: int = 384, offsets: Sequence[int] = (14, 7, 0)) -> None:
        self.cameras = list(cameras)
        self.max_side = max_side
        self.offsets = tuple(offsets)
        self._entries: deque[HistoryEntry] = deque(maxlen=max(self.offsets) + 1)

    def clear(self) -> None:
        self._entries.clear()

    def record(self, step: int, images: dict[str, np.ndarray], proprio: dict[str, Any]) -> None:
        small = {camera: np.asarray(resize_for_model(np.asarray(images[camera])[..., :3], self.max_side))
                 for camera in self.cameras}
        values = {key: [round(float(v), 5) for v in np.asarray(proprio[key], dtype=np.float64).reshape(-1)]
                  for key in PROPRIO_KEYS if key in proprio}
        self._entries.append(HistoryEntry(0, step, small, values))

    def sample(self, offsets: Sequence[int] | None = None) -> list[HistoryEntry]:
        offsets = self.offsets if offsets is None else offsets
        if not self._entries:
            raise RuntimeError("no step has been recorded")
        latest = self._entries[-1].step
        by_step = {entry.step: entry for entry in self._entries}
        oldest = self._entries[0]
        chosen = []
        for offset in offsets:
            entry = by_step.get(latest - offset, oldest if latest - offset < oldest.step else None)
            if entry is None:
                raise RuntimeError(f"step {latest - offset} is not in the history")
            chosen.append(HistoryEntry(offset, entry.step, entry.images, entry.proprio))
        return chosen


@dataclass
class Observation:
    """What ``HarnessClient`` passes to ``AstraAgent.act`` at a replanning point."""

    images: dict[str, np.ndarray]  # the current image of each camera
    step: int  # the episode's control step
    ee_position_m: np.ndarray  # the measured end-effector pose the rows start from
    ee_quat_wxyz: np.ndarray
    history: list[HistoryEntry]  # the t-14 / t-7 / t observations from the client's StepHistory


@dataclass(frozen=True)
class AstraConfig:
    imagination_enabled: bool = False
    max_imaginations_per_decision: int = 3
    max_imaginations_per_phase: int | None = 8
    min_rows: int = 3
    max_rows: int = 15
    max_translation_m: float = 0.02
    max_rotation_rad: float = 0.1
    history_offsets: tuple[int, ...] = (14, 7, 0)
    image_max_side: int = 384
    max_format_retries: int = 2
    # World model: previews are padded with a hold of the last row to whole rounds of this many steps; None: exact.
    imagine_block: int | None = None
    # What the previews are (oracle: the simulator; world model: world_model.preview_note() or world_model_note_align()).
    preview_note: str = ""
    # Preview arms: every observation turn says how many previews remain, or that none do and why (decisions are
    # stateless, so without it the policy cannot know the phase budget is used up).
    preview_budget_in_prompt: bool = False
    # Preview arms: a preview holds exactly this many rows, planned past the decisive moment, and
    # executing a previewed chunk runs only its first execute_steps rows (min_rows..max_rows); the preview shows the
    # views after each quarter of it. None: previews cover the proposed min_rows..max_rows rows, all executed.
    preview_rows: int | None = None
    # World model, alignment mode (judge only the alignment, never the model's drawn grasp result): a chunk that
    # closes or opens the gripper is rendered and shown only up to the last row before the change; the change and what
    # follows execute with the chunk. Needs preview_rows.
    preview_until_change: bool = False
    preview_max_side: int | None = None  # longest side of the shown preview images (None: image_max_side)
    # --astra-reposition-after-rejection N: after a decision rejected every previewed chunk, the new rows executed
    # instead may not open or close the gripper, unless N such decisions came in a row. 0: off.
    reposition_after_rejection: int = 0
    # All arms: every observation states the gripper command in force and since when, and the developer prompt
    # explains that gripper_pos lags it (decisions are stateless).
    gripper_state_in_prompt: bool = False


def config_record(config: AstraConfig) -> dict[str, Any]:
    """``config`` as the trace's episode_start event logs it."""
    return asdict(config)


@dataclass
class _Reply:
    decision: str
    rows: np.ndarray | None = None
    clipped: int = 0
    candidate_id: str | None = None
    fallback: bool = False
    prefix: int | None = None  # preview_rows: how many of the candidate's first rows to execute


def _offset_label(offset: int) -> str:
    return "t" if offset == 0 else f"t-{offset}"


def observation_prompt(instruction: str, entries: Sequence[HistoryEntry], cameras: Sequence[str],
                       can_imagine: bool, preview_offer: str | None = None, gripper_line: str | None = None) -> str:
    """The first message of a decision: the task and the chronological observations (images attached in order);
    ``gripper_line`` states the gripper command in force; ``preview_offer`` replaces the closing line."""
    names = ", ".join(f"{CAMERA_LABELS.get(camera, camera)} ({camera})" for camera in cameras)
    lines = [
        f"Task: {instruction}",
        f"Observations, oldest first. Each has {len(cameras)} images ({names}) and the proprioception measured at the "
        "same control step.",
    ]
    for index, entry in enumerate(entries):
        first = index * len(cameras) + 1
        lines.append(
            f"Observation {index + 1} ({_offset_label(entry.offset)}{', current' if entry.offset == 0 else ''}): "
            f"images {first}-{first + len(cameras) - 1}; proprioception {json.dumps(entry.proprio, separators=(',', ':'))}"
        )
    if gripper_line is not None:
        lines.append(gripper_line)
    if preview_offer is not None:
        lines.append(preview_offer)
    elif can_imagine:
        lines.append("Preview a chunk first (decision imagine) or execute actions directly (decision execute).")
    else:
        lines.append("Reply with the next actions.")
    return "\n".join(lines)


def _rows_text(rows: np.ndarray) -> str:
    return json.dumps([[round(float(v), 4) for v in row[:7]] + [int(row[7])] for row in rows], separators=(",", ":"))


class AstraAgent:
    """The policy agent that ``HarnessClient`` runs at every replanning point."""

    reply_contract = CONTRACT
    decision_contract = CONTRACT

    def __init__(
        self,
        *,
        model: PolicyModel,
        imaginer: Imaginer | None,
        config: AstraConfig,
        cameras: Sequence[str],
        trace_root: Path,
        preview_zoom: Any | None = None,
    ) -> None:
        """``preview_zoom`` (robolab_bridge.views.PreviewZoom, alignment mode): enlarged crops of the fixed cameras
        around the planned fingertips in the last preview frame before a gripper change."""
        if config.imagination_enabled and imaginer is None:
            raise ValueError("imagination is enabled but no imaginer was given")
        self.model = model
        self.imaginer = imaginer
        self.config = config
        self.cameras = list(cameras)
        self.trace_root = trace_root
        self.preview_zoom = preview_zoom
        self.trace: EpisodeTrace | None = None
        self.instruction = ""
        self.stats: dict[str, int] = {}
        self.committed_candidate: str | None = None
        self.committed_prefix_steps: int | None = None
        self._developer = developer_prompt(config)
        self._schema = reply_schema(config)
        self._decision = 0
        self._phase_imaginations = 0
        self._gripper_closed: bool | None = None  # the gripper command in force (None before the first commit)
        self._previews_failed = False  # the imaginer failed in the current decision: no more previews in it
        self._rejection_streak = 0  # decisions in a row that rejected every previewed chunk (reposition rule)
        self._gripper_since: int | None = None  # control step at which the gripper command in force was given

    # ------------------------------------------------------------------ episode lifecycle

    def start_episode(self, instruction: str, episode_name: str) -> None:
        self.end_episode()
        self.instruction = instruction
        self.trace = EpisodeTrace(self.trace_root / episode_name)
        self._decision = 0
        self._phase_imaginations = 0
        self._gripper_closed = None
        self._rejection_streak = 0
        self._gripper_since = None
        self.committed_candidate = None
        self.committed_prefix_steps = None
        self.stats = {
            "decisions": 0,
            "imaginations": 0,
            "executed_latest_candidate": 0,
            "executed_earlier_candidate": 0,
            "executed_new_plan_after_previews": 0,
            "executed_without_imagination": 0,
            "format_errors": 0,
            "fallback_holds": 0,
            "imagination_failures": 0,
            "rows_executed": 0,
            "rows_clipped": 0,
            "prefix_executions": 0,
        }
        self.trace.log(
            "episode_start",
            instruction=instruction,
            decision_contract=self.decision_contract,
            reply_contract=self.reply_contract,
            interface="astra",
            config=config_record(self.config),
            cameras=self.cameras,
            developer_instructions=self._developer,
        )

    def end_episode(self) -> None:
        if self.trace is not None:
            self.trace.log("episode_end", stats=self.stats)
            self.trace.close()
            self.trace = None
            self.model.end_episode()

    # ------------------------------------------------------------------ decisions

    def candidate_key(self, candidate_id: str) -> str:
        return f"d{self._decision:03d}/{candidate_id}"

    def act(self, observation: Any) -> np.ndarray:
        """Run one decision and return the committed ``(n, 8)`` absolute-IK rows."""
        if self.trace is None:
            raise RuntimeError("start_episode must be called before act")
        if not observation.history:
            raise RuntimeError("the astra interface needs the client's step history")
        self.committed_candidate = None
        self.committed_prefix_steps = None
        self._previews_failed = False
        self._decision += 1
        self.stats["decisions"] += 1
        decision_imaginations = 0
        tag = f"d{self._decision:03d}"
        self.model.start_episode(self._developer)  # stateless: every decision is a new thread
        entries = list(observation.history)
        paths = [
            self.trace.save_image(entry.images[camera], f"{tag}_obs_{_offset_label(entry.offset)}_{camera}", None)
            for entry in entries for camera in self.cameras
        ]
        prompt = observation_prompt(self.instruction, entries, self.cameras, self._can_imagine(0),
                                    self._preview_offer(), self._gripper_line(observation))
        reply = self._ask(prompt, paths, observation, {}, decision_imaginations, kind="observe")
        candidates: dict[str, np.ndarray] = {}
        while reply.decision == "imagine":
            new_id = f"c{len(candidates) + 1}"
            candidates[new_id] = reply.rows
            decision_imaginations += 1
            self._phase_imaginations += 1
            self.stats["imaginations"] += 1
            try:
                prompt, paths = self._preview(new_id, candidates, observation, tag, decision_imaginations)
            except ImaginationError as error:
                del candidates[new_id]
                decision_imaginations -= 1
                self._phase_imaginations -= 1
                self.stats["imaginations"] -= 1
                self.stats["imagination_failures"] += 1
                self.trace.log("imagination_failed", decision=self._decision, candidate_id=new_id, error=str(error))
                prompt = (f"The preview failed ({error}); the robot has not moved. Execute actions directly "
                          "(decision execute, candidate_id null)"
                          + (" or a previewed chunk." if candidates else "."))
                paths = []
                self._previews_failed = True
            reply = self._ask(prompt, paths, observation, candidates, decision_imaginations, kind="review")
        self._previews_failed = False

        if reply.fallback:
            outcome = "fallback_hold"
            rows = reply.rows
        elif reply.candidate_id is not None:
            outcome = ("executed_latest_candidate" if reply.candidate_id == f"c{len(candidates)}"
                       else "executed_earlier_candidate")
            rows = candidates[reply.candidate_id]
            if reply.prefix is not None:
                rows = rows[:reply.prefix]
                self.stats["prefix_executions"] += 1
        else:
            outcome = "executed_new_plan_after_previews" if candidates else "executed_without_imagination"
            rows = reply.rows
        if not reply.fallback:
            self.stats[outcome] += 1
        self._rejection_streak = self._rejection_streak + 1 if outcome == "executed_new_plan_after_previews" else 0
        assert rows is not None
        before = self._gripper_before(observation)
        if any(bool(row[7] >= 0.5) != before for row in rows):
            self._phase_imaginations = 0
        changes = [index for index, row in enumerate(rows)
                   if bool(row[7] >= 0.5) != (before if index == 0 else bool(rows[index - 1][7] >= 0.5))]
        if changes:
            self._gripper_since = int(observation.step) + changes[-1]
        self._gripper_closed = bool(rows[-1, 7] >= 0.5)
        self.stats["rows_executed"] += len(rows)
        self.stats["rows_clipped"] += reply.clipped
        self.trace.log(
            "commit",
            decision=self._decision,
            step=observation.step,
            outcome=outcome,
            candidate_id=reply.candidate_id,
            imaginations=len(candidates),
            fallback=reply.fallback,
            rows=rows.tolist(),
            clipped=reply.clipped,
            steps=len(rows),
            history_steps=[entry.step for entry in entries],
            **({"previewed_rows": len(candidates[reply.candidate_id])} if reply.prefix is not None else {}),
        )
        if reply.candidate_id is not None:
            self.committed_candidate = self.candidate_key(reply.candidate_id)
            if reply.prefix is not None:  # the oracle follows these rows
                self.committed_prefix_steps = len(rows)
        return rows.copy()

    # ------------------------------------------------------------------ previews

    def _preview(self, candidate_id: str, candidates: dict[str, np.ndarray], observation: Any, tag: str,
                 decision_imaginations: int) -> tuple[str, list[Path]]:
        assert self.imaginer is not None and self.trace is not None
        rows = candidates[candidate_id]
        count = len(rows)
        before = self._gripper_before(observation)
        change = alignment_cut(rows, before) if self.config.preview_until_change else None
        imagined = rows[:change] if change else rows
        if self.config.imagine_block:
            pad = padded_steps(self.config, len(imagined)) - len(imagined)
            imagined = np.concatenate([imagined, np.repeat(imagined[-1:], pad, axis=0)])
        imagination: Imagination = self.imaginer.imagine(
            imagined, context_frames=observation.images, candidate_key=self.candidate_key(candidate_id)
        )
        if imagination.num_steps != len(imagined):
            raise ImaginationError(f"the imaginer returned {imagination.num_steps} frames for {len(imagined)} rows")
        shown = preview_frame_steps(self.config, count)
        if change:
            shown = sorted({step for step in shown if step < change - 1} | {change - 1})
        cameras = [camera for camera in self.cameras if camera in imagination.frames]
        names = ", ".join(CAMERA_LABELS.get(camera, camera) for camera in cameras)
        parts = [f"Preview {candidate_id} of your {count} rows {_rows_text(rows)}:"]
        paths: list[Path] = []
        zoomed: list[str] = []
        for step in shown:
            first = len(paths) + 1
            for camera in cameras:
                paths.append(self.trace.save_image(imagination.frames[camera][step],
                                                   f"{tag}_imag{len(candidates)}_s{step + 1:02d}_{camera}",
                                                   self.config.preview_max_side or self.config.image_max_side))
            if change and step == change - 1:
                closes = bool(rows[change][7] >= 0.5) and (change == 0 or not bool(rows[change - 1][7] >= 0.5))
                label = (f"row {step + 1}, the last row before the gripper {'closes' if closes else 'opens'} (the "
                         f"{'closing' if closes else 'opening'} and the rows after it are not shown)")
            else:
                label = "the last row" if step == count - 1 else f"row {step + 1}"
            parts.append(f"images {first}-{len(paths)}: predicted {names} after {label}.")
            if self.preview_zoom is not None and change and step == change - 1:
                first = len(paths) + 1
                for camera in cameras:
                    frame = imagination.frames[camera][step]
                    crop = self.preview_zoom.crop(camera, frame, rows[step, :3], rows[step, 3:7])
                    if crop is not None:
                        zoomed.append(camera)
                        name = f"{tag}_imag{len(candidates)}_s{step + 1:02d}_{camera}_zoom"
                        paths.append(self.trace.save_image(crop, name, None))
                if zoomed:
                    parts.append(f"images {first}-{len(paths)}: "
                                 f"{', '.join(CAMERA_LABELS.get(camera, camera) for camera in zoomed)} of that frame, "
                                 "enlarged around the planned fingertip position.")
        self.trace.log(
            "imagination",
            decision=self._decision,
            candidate_id=candidate_id,
            source=imagination.source,
            rows=count,
            imagined_steps=len(imagined),
            shown_steps=[step + 1 for step in shown],
            **({"until_change_row": change + 1} if change else {}),
            **({"zoom_cameras": zoomed} if zoomed else {}),
            cameras=cameras,
            diagnostics=imagination.diagnostics,
        )
        parts.append("The robot has not moved.")
        parts.append(self._budget_text(decision_imaginations))
        return " ".join(parts), paths

    def _can_imagine(self, decision_imaginations: int) -> bool:
        if not self.config.imagination_enabled or self._previews_failed:
            return False
        if decision_imaginations >= self.config.max_imaginations_per_decision:
            return False
        phase = self.config.max_imaginations_per_phase
        return not (phase and self._phase_imaginations >= phase)

    def _gripper_line(self, observation: Any) -> str | None:
        """The observation turn's gripper-command line with gripper_state_in_prompt (None: off)."""
        if not self.config.gripper_state_in_prompt:
            return None
        if self._gripper_closed is None:
            return "Gripper command in force: none executed yet (the gripper starts open)."
        state = "closed" if self._gripper_closed else "open"
        if self._gripper_since is None:
            return f"Gripper command in force: {state} (unchanged since the start)."
        ago = int(observation.step) - self._gripper_since
        return f"Gripper command in force: {state}, given at control step {self._gripper_since} ({ago} steps ago)."

    def _preview_offer(self) -> str | None:
        """The observation turn's preview line with --astra-preview-budget-note (None: the default line)."""
        if not (self.config.imagination_enabled and self.config.preview_budget_in_prompt):
            return None
        phase = self.config.max_imaginations_per_phase
        if self._can_imagine(0):
            left = self.config.max_imaginations_per_decision
            text = ("Preview a chunk first (decision imagine) or execute actions directly (decision execute). "
                    "Previews left: ")
            if not phase:
                return text + f"{left} in this decision."
            phase_left = phase - self._phase_imaginations
            return text + f"{min(left, phase_left)} in this decision, {phase_left} in this gripper phase."
        return (f"No previews are left in this gripper phase (at most {phase} per phase; a new phase starts when an "
                "executed chunk closes or opens the gripper): execute actions directly (decision execute, candidate_id "
                "null).")

    def _budget_text(self, decision_imaginations: int) -> str:
        left = self.config.max_imaginations_per_decision - decision_imaginations
        phase = self.config.max_imaginations_per_phase
        if phase:
            left = min(left, phase - self._phase_imaginations)
        if self.config.preview_rows:
            first = f"the first {self.config.min_rows}-{self.config.max_rows} rows of"
            if left > 0:
                return (f"Previews left in this decision: {left}. Execute {first} a previewed chunk (candidate_id and "
                        "execute_steps) or preview a revised chunk (decision imagine).")
            return (f"No previews remain: execute {first} the best previewed chunk (candidate_id and execute_steps) "
                    "or, if you expect every previewed chunk to fail, new actions from the current real state "
                    "(candidate_id null).")
        if left > 0:
            return (f"Previews left in this decision: {left}. Execute a previewed chunk unchanged (candidate_id) or "
                    "preview a revised chunk (decision imagine).")
        return ("No previews remain: execute the best previewed chunk (candidate_id) or, if you expect every previewed "
                "chunk to fail, new actions from the current real state (candidate_id null).")

    # ------------------------------------------------------------------ replies

    def _gripper_before(self, observation: Any) -> bool:
        """Whether the gripper command in force is closed (the measured closure before the first commit)."""
        if self._gripper_closed is not None:
            return self._gripper_closed
        values = (observation.history[-1].proprio.get("gripper_pos") if observation.history else None) or [0.0]
        return values[0] > 0.5

    def _ask(self, prompt: str, images: Sequence[Path], observation: Any, candidates: dict[str, np.ndarray],
             decision_imaginations: int, *, kind: str) -> _Reply:
        assert self.trace is not None
        can_imagine = self._can_imagine(decision_imaginations)
        for attempt in range(self.config.max_format_retries + 1):
            output_error = None
            try:
                reply = self.model.ask(prompt, images, self._schema)
            except PolicyOutputError as error:
                reply, output_error = error.reply, str(error)
            self.trace.log(
                "turn",
                decision=self._decision,
                kind=kind,
                attempt=attempt,
                prompt=prompt,
                images=[str(path) for path in images],
                reply=reply.payload,
                latency_s=reply.latency_s,
                usage=reply.usage,
                session_id=reply.session_id,
                **({"output_error": output_error, "raw_reply": reply.raw_text} if output_error else {}),
            )
            try:
                if output_error is not None:
                    raise RowFormatError(output_error)
                return self._parse(reply.payload, observation, candidates, can_imagine)
            except RowFormatError as error:
                self.stats["format_errors"] += 1
                prompt = (f"Your last reply could not be used: {error}. The robot has not moved. Reply again using the "
                          "schema.")
                images = []
        return self._fallback(observation)

    def _parse(self, payload: dict[str, Any], observation: Any, candidates: dict[str, np.ndarray],
               can_imagine: bool) -> _Reply:
        if not isinstance(payload, dict):
            raise RowFormatError("the reply must be a JSON object")
        if not self.config.imagination_enabled:
            rows, clipped = parse_rows(payload.get("actions"), observation.ee_position_m, observation.ee_quat_wxyz,
                                       self.config)
            return _Reply("execute", rows, clipped)
        decision = payload.get("decision")
        candidate_id = payload.get("candidate_id")
        if decision not in ("imagine", "execute"):
            raise RowFormatError("decision must be 'imagine' or 'execute'")
        if decision == "imagine":
            if not can_imagine:
                raise RowFormatError(("no previews remain: execute the first rows of a previewed chunk (candidate_id, "
                                      "execute_steps) or new actions (candidate_id null)" if self.config.preview_rows
                                      else "no previews remain in this decision: execute a previewed chunk "
                                      "(candidate_id) or new actions (candidate_id null)") if candidates else
                                     "previews are not available now: execute actions directly (candidate_id null)")
            rows, clipped = parse_rows(payload.get("actions"), observation.ee_position_m, observation.ee_quat_wxyz,
                                       self.config, self.config.preview_rows)
            if self.config.preview_until_change:
                cut = alignment_cut(rows, self._gripper_before(observation))
                if cut is None:
                    raise RowFormatError("only chunks that close or open the gripper can be previewed: execute other "
                                         "moves directly (candidate_id null, execute_steps null, 3-15 rows)")
                if cut == 0:
                    raise RowFormatError("the gripper command changes at the first row, so there is nothing to "
                                         "preview: the current images already show the alignment; execute this chunk "
                                         "directly (candidate_id null, execute_steps null, 3-15 rows)")
            return _Reply("imagine", rows, clipped)
        if candidate_id is not None:
            if candidate_id not in candidates:
                raise RowFormatError(f"candidate_id {candidate_id!r} is not a preview of this decision "
                                     f"({', '.join(candidates) or 'none yet'})")
            if not self.config.preview_rows:
                return _Reply("execute", None, 0, candidate_id)
            steps = payload.get("execute_steps")
            low, high = self.config.min_rows, self.config.max_rows
            if isinstance(steps, bool) or not isinstance(steps, int) or not low <= steps <= high:
                raise RowFormatError(f"execute_steps must be a whole number from {low} to {high}: how many of "
                                     f"{candidate_id}'s first rows to execute")
            return _Reply("execute", None, 0, candidate_id, prefix=steps)
        unpreviewable = False
        if self.config.preview_until_change:
            new_rows, _ = parse_rows(payload.get("actions"), observation.ee_position_m, observation.ee_quat_wxyz,
                                     self.config)
            before = self._gripper_before(observation)
            unpreviewable = alignment_cut(new_rows, before) in (None, 0)
            if (candidates and self.config.reposition_after_rejection
                    and self._rejection_streak < self.config.reposition_after_rejection
                    and first_change(new_rows, before) is not None):
                raise RowFormatError("every previewed chunk of this decision was rejected: execute rows that neither "
                                     "open nor close the gripper (move to where the previews suggest), and preview the "
                                     "grasp again in the next decision")
        if candidates and can_imagine and not unpreviewable:
            raise RowFormatError("this decision has previews and previews remain: execute " +
                                 ("the first rows of a previewed chunk (candidate_id, execute_steps)"
                                  if self.config.preview_rows else "a previewed chunk unchanged (candidate_id)") +
                                 " or preview the changed chunk (decision imagine)")
        rows, clipped = parse_rows(payload.get("actions"), observation.ee_position_m, observation.ee_quat_wxyz,
                                   self.config)
        return _Reply("execute", rows, clipped)

    def _fallback(self, observation: Any) -> _Reply:
        """No usable reply after the retries: hold the measured pose for the shortest chunk."""
        assert self.trace is not None
        self.stats["fallback_holds"] += 1
        closed = self._gripper_before(observation)
        pose = np.concatenate([np.asarray(observation.ee_position_m, dtype=np.float64).reshape(3),
                               np.asarray(observation.ee_quat_wxyz, dtype=np.float64).reshape(4), [float(closed)]])
        rows = np.repeat(pose[None].astype(np.float32), self.config.min_rows, axis=0)
        self.trace.log("fallback_hold", decision=self._decision, gripper="close" if closed else "open")
        return _Reply("execute", rows, 0, None, fallback=True)
