#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Closed-loop RoboLab evaluation with SyncWorld world-model previews.

Commands: check, plan, calibrate, serve, stop-servers, run, status, summarize, compare, archive
(``run_eval.py <command> --help``). Runs under the Isaac Sim env python; standard library only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robolab_eval.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
