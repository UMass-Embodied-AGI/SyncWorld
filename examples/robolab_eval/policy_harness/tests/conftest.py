# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Make ``import policy_harness`` resolve to the package that holds these tests."""

import sys
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parents[2]
if str(COMPONENT_ROOT) not in sys.path:
    sys.path.insert(0, str(COMPONENT_ROOT))
