# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-episode trace: a JSONL event log plus every image shown to the policy."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def resize_for_model(image: np.ndarray, max_side: int | None) -> Image.Image:
    """Shrink ``image`` so its longer side is at most ``max_side``; ``None`` keeps its pixels unchanged."""
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    picture = Image.fromarray(array[..., :3])
    if max_side is None:
        return picture
    scale = max_side / max(picture.size)
    if scale < 1:
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.BICUBIC)
    return picture


class EpisodeTrace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.image_dir = root / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._log = (root / "trace.jsonl").open("a")

    def save_image(self, image: np.ndarray, name: str, max_side: int | None) -> Path:
        path = self.image_dir / f"{name}.png"
        resize_for_model(image, max_side).save(path)
        return path

    def log(self, event: str, **fields: Any) -> None:
        record = {"event": event, "time": time.time(), **fields}
        self._log.write(json.dumps(record, default=_json_default) + "\n")
        self._log.flush()

    def close(self) -> None:
        self._log.close()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating | np.integer):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")
