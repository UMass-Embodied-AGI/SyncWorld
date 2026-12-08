# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shutting down Isaac Sim's Kit app; standard library only."""

from __future__ import annotations

import inspect
import os
import sys
from typing import Any


def close_app(app: Any, exit_code: int) -> None:
    """Fast shutdown that keeps ``exit_code`` where Kit supports it (a full teardown can segfault)."""
    sys.stdout.flush()
    sys.stderr.flush()
    if "exit_code" in inspect.signature(app.close).parameters:
        app.close(exit_code=exit_code)
    elif exit_code:
        os._exit(exit_code)  # older Kit cannot keep an error code through fast shutdown
    else:
        app.close()
