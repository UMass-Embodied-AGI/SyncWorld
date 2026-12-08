# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Render the Robotiq gripper in RoboLab camera images (``--gripper-fix uninstance``).

RoboLab's DROID robot USD makes the Robotiq gripper parts instanceable. In the harness's camera images the instanced
meshes whose colours come only from per-face material subsets (the gripper base and outer fingers) are missing, so
the fingers float under the flange. The fix is to spawn a copy of the robot USD whose gripper prims are not
instanceable; nothing else in the copy changes and the RoboLab asset is untouched. This module applies the same copy
to every environment the harness creates, by wrapping the ``parse_env_cfg`` that ``create_env`` calls.

The copy is cached under ``cache_dir`` by the source file's SHA-256, so concurrent workers share one file.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

_installed: dict[str, Any] = {}


def patched_robot_usd(source: str, cache_dir: Path) -> str:
    """A copy of ``source`` whose instanceable gripper prims are plain prims."""
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()[:16]
    target = Path(cache_dir) / f"{Path(source).stem}_gripper_uninstanced_{digest}.usd"
    if target.exists():
        return str(target)
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(source)
    copy = Sdf.Layer.CreateAnonymous(".usd")
    copy.TransferContent(layer)
    changed: list[str] = []

    def visit(path: Any) -> None:
        spec = copy.GetPrimAtPath(path)
        if spec is not None and spec.instanceable and "/Gripper/" in str(path):
            spec.instanceable = False
            changed.append(str(path))

    copy.Traverse(Sdf.Path.absoluteRootPath, visit)
    if not changed:
        raise RuntimeError(f"no instanceable gripper prims in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.usd")
    copy.Export(str(temporary))
    os.replace(temporary, target)  # atomic: another worker may write the same file
    target.with_suffix(".json").write_text(json.dumps({"source": source, "uninstanced": changed}, indent=2))
    return str(target)


def install(cache_dir: Path) -> None:
    """Make every later ``create_env`` spawn the robot from the patched USD (idempotent)."""
    import robolab.core.environments.runtime as runtime

    if "parse_env_cfg" in _installed:
        return
    original = runtime.parse_env_cfg

    def parse_env_cfg(*args: Any, **kwargs: Any) -> Any:
        env_cfg = original(*args, **kwargs)
        spawn = env_cfg.scene.robot.spawn
        spawn.usd_path = patched_robot_usd(spawn.usd_path, cache_dir)
        return env_cfg

    runtime.parse_env_cfg = parse_env_cfg
    _installed["parse_env_cfg"] = original


def uninstall() -> None:
    """Restore RoboLab's own ``parse_env_cfg`` (a worker may serve requests with and without the fix)."""
    import robolab.core.environments.runtime as runtime

    original = _installed.pop("parse_env_cfg", None)
    if original is not None:
        runtime.parse_env_cfg = original
