#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""SyncWorld world-model server for the RoboLab evaluation (see ``syncworld_server/server.py``).

    CUDA_VISIBLE_DEVICES=0 python examples/robolab_eval/serve_world_model.py --registry DIR --checkpoint DIR \\
        --vae-path FILE --qwen-assets DIR [--base-config-dir DIR] [--name N] [--check-only]
"""

import sys
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(COMPONENT_ROOT))
# This repository's cosmos_framework when no other is on the path (the server refuses one from elsewhere).
sys.path.append(str(COMPONENT_ROOT.parent.parent))

from syncworld_server import server

if __name__ == "__main__":
    sys.exit(server.main())
