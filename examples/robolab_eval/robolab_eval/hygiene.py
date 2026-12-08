# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Condition-neutral paths: the policy sees every image's full path and its working directory.

A run directory or arm label must not reveal the experimental condition. Words are matched case-insensitively
as whole tokens (split on non-alphanumerics and at letter/digit boundaries); substrings anywhere.
"""

from __future__ import annotations

import re
from pathlib import Path

BANNED_WORDS = ("wm", "none", "baseline", "oracle", "ref")
BANNED_SUBSTRINGS = ("world", "syncworld", "imagin", "preview", "cosmos", "calib")
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")


class NeutralityError(ValueError):
    """A path or label would reveal the condition to the policy."""


def _tokens(component: str) -> list[str]:
    return _TOKEN_RE.findall(component.lower())


def problems(text: str) -> list[str]:
    """Reasons why ``text`` (a path or a label) is not neutral; empty when it is."""
    found = []
    for component in Path(text).parts:
        lowered = component.lower()
        for word in BANNED_WORDS:
            if word in _tokens(component):
                found.append(f"{component!r} contains the word {word!r}")
        for sub in BANNED_SUBSTRINGS:
            if sub in lowered:
                found.append(f"{component!r} contains {sub!r}")
    return found


def check_label(label: str) -> None:
    if not LABEL_RE.match(label):
        raise NeutralityError(f"arm label {label!r} must match {LABEL_RE.pattern}")
    issues = problems(label)
    if issues:
        raise NeutralityError(f"arm label {label!r} is not neutral: {'; '.join(issues)}")


def check_run_dir(path: str | Path, *, allow: bool = False) -> list[str]:
    """Raise unless the resolved run directory is neutral; with ``allow`` return the issues as warnings."""
    resolved = str(Path(path).expanduser().resolve())
    issues = problems(resolved)
    if issues and not allow:
        raise NeutralityError(
            f"run directory {resolved} is not condition-neutral ({'; '.join(issues)}); the policy sees this path. "
            "Choose another runs_root / run name (outside this repository: a clone named SyncWorld counts) or pass "
            "--allow-non-neutral-paths."
        )
    return issues
