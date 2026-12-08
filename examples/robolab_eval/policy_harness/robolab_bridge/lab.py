# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Isaac Lab buffers as torch tensors, for the simulator oracle (``oracle.py``)."""

from __future__ import annotations

from typing import Any


def as_torch(value: Any) -> Any:
    """``value`` as a ``torch.Tensor`` (unchanged if it already is one)."""
    import torch  # imported here so that importing the harness does not load torch

    return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
