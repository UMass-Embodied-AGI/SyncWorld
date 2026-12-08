# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import types

import numpy as np
from policy_harness.robolab_bridge.views import PreviewZoom, camera_from_cfg, crop_around, fingertip_point

# RoboLab's DROID scene (env_cfg.json of a recorded run): the left shoulder camera and the wrist camera on the
# Robotiq base link, offsets in the OpenGL convention.
SHOULDER = types.SimpleNamespace(
    width=1280, height=720,
    spawn=types.SimpleNamespace(focal_length=2.1, horizontal_aperture=5.376, vertical_aperture=3.024),
    offset=types.SimpleNamespace(pos=[0.05, 0.57, 0.66], rot=[-0.393, -0.195, 0.399, 0.805], convention="opengl"),
)
WRIST = types.SimpleNamespace(
    width=1280, height=720,
    spawn=types.SimpleNamespace(focal_length=2.8, horizontal_aperture=5.376, vertical_aperture=3.024),
    offset=types.SimpleNamespace(pos=[0.011, -0.031, -0.074], rot=[-0.42, 0.57, 0.576, -0.409], convention="opengl"),
)
POINT_DOWN = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])  # base_link x (pointing) along -z


def test_point_on_the_view_axis_projects_to_the_image_centre():
    camera = camera_from_cfg("over_shoulder_left_camera", SHOULDER, on_gripper=False)
    assert abs(camera.fx - 500.0) < 1e-9 and abs(camera.fy - 500.0) < 1e-9
    ahead = camera.position - 0.8 * camera.rotation[:, 2]  # OpenGL cameras look along -z
    u, v, depth = camera.project(ahead, np.zeros(3), POINT_DOWN)
    assert abs(u - 640) < 1e-6 and abs(v - 360) < 1e-6 and abs(depth - 0.8) < 1e-9


def test_wrist_camera_follows_the_gripper_and_sees_the_fingertips_below_centre():
    camera = camera_from_cfg("wrist_cam", WRIST, on_gripper=True)
    ee = np.array([0.36, 0.0, 0.472])
    position, rotation = camera.pose(ee, POINT_DOWN)
    # wrist camera position RoboLab reports for this end-effector pose (initial state of a recorded episode)
    np.testing.assert_allclose(position, [0.2857, -0.0310, 0.4608], atol=3e-3)
    u, v, depth = camera.project(fingertip_point(ee, POINT_DOWN), ee, POINT_DOWN)
    assert 0 < u < 1280 and 360 < v < 720 and 0.05 < depth < 0.3
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
    assert rotation[2, 2] > 0.9  # it looks along its -z axis: a downward-pointing gripper's camera looks down


def test_crop_stays_inside_the_image_and_keeps_full_resolution():
    image = np.arange(720 * 1280 * 3, dtype=np.uint32).reshape(720, 1280, 3)
    crop = crop_around(image, 1270.0, 5.0, 384)
    assert crop.shape == (384, 384, 3)
    np.testing.assert_array_equal(crop, image[0:384, 1280 - 384:1280])
    assert crop_around(image, float("nan"), float("nan"), 384).shape == (384, 384, 3)


def test_preview_zoom_finds_the_fingertips_in_full_frames_and_in_central_4_3_tiles():
    shoulder = camera_from_cfg("over_shoulder_left_camera", SHOULDER, on_gripper=False)
    zoom = PreviewZoom({"over_shoulder_left_camera": shoulder,
                        "wrist_cam": camera_from_cfg("wrist_cam", WRIST, on_gripper=True)}, size_px=360, out_px=96)
    ee = np.array([0.45, 0.05, 0.25])
    u, v, _ = shoulder.project(fingertip_point(ee, POINT_DOWN), ee, POINT_DOWN)

    def marked(width, height, mu, mv):  # a white square on black where the fingertips project
        frame = np.zeros((height, width, 3), np.uint8)
        frame[int(mv) - 3:int(mv) + 4, int(mu) - 3:int(mu) + 4] = 255
        return frame

    full = zoom.crop("over_shoulder_left_camera", marked(1280, 720, u, v), ee, POINT_DOWN)
    # the world model's tile: the central 960 x 720 of the camera image at 512 x 384
    scale = 384 / 720
    tile = zoom.crop("over_shoulder_left_camera", marked(512, 384, (u - 160) * scale, v * scale), ee, POINT_DOWN)
    for crop in (full, tile):
        assert crop.shape == (96, 96, 3)
        rows, cols = np.nonzero(crop[..., 0] > 128)
        assert abs(rows.mean() - 47.5) < 4 and abs(cols.mean() - 47.5) < 4  # the marker at the centre
    assert zoom.crop("wrist_cam", np.zeros((384, 512, 3), np.uint8), ee, POINT_DOWN) is None
    assert zoom.crop("head_camera", np.zeros((384, 512, 3), np.uint8), ee, POINT_DOWN) is None
