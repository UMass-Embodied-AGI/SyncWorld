# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Camera geometry for enlarged previews: crops of shoulder-camera preview frames around the planned fingertips.

Pinhole cameras in Isaac Lab's OpenGL convention (+x right, +y up, looking along -z). The shoulder cameras are fixed
in the scene; the wrist camera rides on the gripper base link, whose pose is the reported end-effector pose. With one
environment the scene origin, the world origin and the robot base coincide, so every pose here is in the base frame.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from policy_harness.geometry import quat_to_matrix_wxyz

# Fingertip pad centres along the gripper's pointing axis (base_link +x) from the reported end-effector position: the
# DROID Robotiq 2F-85 pads span 11.2-15.0 cm along it (finger meshes of the robot USD, open gripper).
FINGERTIP_OFFSET_M = 0.13
# Cameras mounted on the gripper base link; the others are fixed in the scene.
GRIPPER_CAMERAS = ("wrist_cam",)


@dataclass(frozen=True)
class PinholeCamera:
    """A camera's intrinsics and its mounting: ``position`` / ``rotation`` (columns = camera axes, OpenGL) in the
    parent frame, which is the base frame for a fixed camera and the gripper base link for the wrist camera."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    position: np.ndarray
    rotation: np.ndarray
    on_gripper: bool = False

    def pose(self, ee_position_m: np.ndarray, ee_quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The camera's position and rotation in the base frame."""
        if not self.on_gripper:
            return self.position, self.rotation
        link = quat_to_matrix_wxyz(np.asarray(ee_quat_wxyz, dtype=np.float64))
        return np.asarray(ee_position_m, dtype=np.float64) + link @ self.position, link @ self.rotation

    def project(
        self, point_m: np.ndarray, ee_position_m: np.ndarray, ee_quat_wxyz: np.ndarray
    ) -> tuple[float, float, float]:
        """``(u, v, depth)``: pixel column and row of a base-frame point, and its distance along the view axis."""
        position, rotation = self.pose(ee_position_m, ee_quat_wxyz)
        local = rotation.T @ (np.asarray(point_m, dtype=np.float64) - position)
        depth = -local[2]
        u = self.width / 2 + self.fx * local[0] / depth
        v = self.height / 2 - self.fy * local[1] / depth
        return float(u), float(v), float(depth)


def camera_from_cfg(name: str, cfg: Any, *, on_gripper: bool) -> PinholeCamera:
    """A :class:`PinholeCamera` from an Isaac Lab camera configuration (``offset`` in the OpenGL convention)."""
    offset = cfg.offset
    if getattr(offset, "convention", "opengl") != "opengl":
        raise ValueError(f"{name}: camera offset convention {offset.convention!r}, expected 'opengl'")
    spawn = cfg.spawn
    width, height = int(cfg.width), int(cfg.height)
    return PinholeCamera(
        name=name,
        width=width,
        height=height,
        fx=width * spawn.focal_length / spawn.horizontal_aperture,
        fy=height * spawn.focal_length / spawn.vertical_aperture,
        position=np.asarray(offset.pos, dtype=np.float64),
        rotation=quat_to_matrix_wxyz(np.asarray(offset.rot, dtype=np.float64)),
        on_gripper=on_gripper,
    )


def fingertip_point(ee_position_m: np.ndarray, ee_quat_wxyz: np.ndarray) -> np.ndarray:
    """The midpoint between the fingertip pads in the base frame."""
    pointing = quat_to_matrix_wxyz(np.asarray(ee_quat_wxyz, dtype=np.float64))[:, 0]
    return np.asarray(ee_position_m, dtype=np.float64) + FINGERTIP_OFFSET_M * pointing


def crop_around(image: np.ndarray, u: float, v: float, size: int) -> np.ndarray:
    """A ``size`` x ``size`` window of ``image`` centred on pixel ``(u, v)``, shifted to stay inside the image."""
    height, width = image.shape[:2]
    side = min(size, height, width)
    left = int(round(np.clip(u - side / 2, 0, width - side))) if np.isfinite(u) else (width - side) // 2
    top = int(round(np.clip(v - side / 2, 0, height - side))) if np.isfinite(v) else (height - side) // 2
    return image[top : top + side, left : left + side]


@dataclass(frozen=True)
class PreviewZoom:
    """Enlarged crops of preview frames around the fingertips. For a fixed camera, a ``size_px`` square of the camera
    image centred on the fingertip midpoint of a pose, located in a preview frame that is the camera image or a central
    crop of it (the world model's 4:3 tiles) at any size, enlarged to ``out_px``. Only preview frames are cropped."""

    cameras: Mapping[str, PinholeCamera]
    size_px: int
    out_px: int = 384

    def crop(
        self, camera: str, frame: np.ndarray, ee_position_m: np.ndarray, ee_quat_wxyz: np.ndarray
    ) -> np.ndarray | None:
        """The enlarged crop of ``frame`` (an RGB preview frame of ``camera``), or None for a camera on the gripper, an
        unknown one or fingertips behind the camera."""
        from PIL import Image  # in the harness's environments; imported here to keep the module NumPy-only

        model = self.cameras.get(camera)
        if model is None or model.on_gripper:
            return None
        u, v, depth = model.project(fingertip_point(ee_position_m, ee_quat_wxyz), ee_position_m, ee_quat_wxyz)
        if depth <= 0:
            return None
        height, width = frame.shape[:2]
        shown_w = min(model.width, model.height * width / height)  # the part of the camera image the frame shows
        shown_h = min(model.height, model.width * height / width)
        scale = width / shown_w
        window = crop_around(
            frame,
            (u - (model.width - shown_w) / 2) * scale,
            (v - (model.height - shown_h) / 2) * scale,
            max(8, int(round(self.size_px * scale))),
        )
        picture = Image.fromarray(np.ascontiguousarray(window[..., :3]).astype(np.uint8))
        return np.asarray(picture.resize((self.out_px, self.out_px), Image.BICUBIC))
