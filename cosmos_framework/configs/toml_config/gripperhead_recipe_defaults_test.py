# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pins the gripperhead FDM/IDM recipe to ONE source of truth: ``GripperheadConfig``.

The recipe is spelled out in three places for three different readers — the pydantic schema
(``GripperheadConfig``), the dataset factory signature (``get_gripperhead_fdm_sft_dataset``) and
the shipped TOML (``examples/toml/sft_config/gripperhead_fdm_nano.toml``). These tests fail if any
of them drifts.

They also check that no ``GRIPPERHEAD_*`` environment variable sets the recipe: it must be
reachable only through the TOML + ``-- key=value`` CLI overrides.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
import tomllib

from cosmos_framework.configs.toml_config.sft_config import (
    GripperheadConfig,
    gripperhead_derived_overrides,
)
from cosmos_framework.configs.toml_config.toml_config_helper import PATH_REMAPS, _apply_remap
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
    get_gripperhead_fdm_sft_dataset,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SHIPPED_TOML = _REPO_ROOT / "examples/toml/sft_config/gripperhead_fdm_nano.toml"
_DATASET_NODE = ("dataloader_train", "dataloader", "datasets", "gripperhead", "dataset")


def _dataset_field_for(config_field: str) -> str | None:
    """The dataset kwarg a ``[gripperhead]`` field is routed to, or None if it goes elsewhere.

    Resolved through ``PATH_REMAPS`` so the routing table itself is under test.
    """
    path = _apply_remap(PATH_REMAPS["vfm"], ["gripperhead", config_field])
    if path is None or tuple(path[:-1]) != _DATASET_NODE:
        return None
    return path[-1]


@pytest.mark.L0
def test_every_gripperhead_field_is_routed_somewhere() -> None:
    """A new [gripperhead] field must get an explicit home: the dataset node, another node, or an
    explicit ``None`` (derived). Otherwise it silently becomes a dead knob."""
    for field in GripperheadConfig.model_fields:
        path = _apply_remap(PATH_REMAPS["vfm"], ["gripperhead", field])
        # ``_apply_remap`` returns the input unchanged when NO rule matched. The catch-all
        # ("gripperhead",) rule means that can only happen if the catch-all is removed.
        assert path != ["gripperhead", field], f"[gripperhead].{field} has no routing rule"


@pytest.mark.L0
def test_schema_defaults_match_dataset_defaults() -> None:
    """``GripperheadConfig`` and the dataset factory must agree on every shared default.

    Both are user-visible entry points, so a mismatch means the recipe you get depends on which
    door you came through.
    """
    signature = inspect.signature(get_gripperhead_fdm_sft_dataset).parameters
    recipe = GripperheadConfig()
    checked = []
    for field in GripperheadConfig.model_fields:
        dataset_field = _dataset_field_for(field)
        if dataset_field is None:
            continue  # routed to the model/checkpoint instead — covered by the derived tests
        assert dataset_field in signature, (
            f"[gripperhead].{field} routes to {dataset_field!r}, which is not a "
            f"get_gripperhead_fdm_sft_dataset parameter"
        )
        expected = getattr(recipe, field)
        actual = signature[dataset_field].default
        if field == "roots":
            continue  # environment-specific path, intentionally empty in both
        assert actual == expected, (
            f"default drift: GripperheadConfig.{field}={expected!r} but "
            f"get_gripperhead_fdm_sft_dataset({dataset_field}=...)={actual!r}"
        )
        checked.append(field)
    assert len(checked) > 15, f"expected to check most of the recipe, only compared {checked}"


@pytest.mark.L0
def test_shipped_toml_matches_schema_defaults() -> None:
    """The shipped TOML spells out the recipe for readability; it must not disagree with it."""
    with open(_SHIPPED_TOML, "rb") as fh:
        block = tomllib.load(fh)["gripperhead"]
    recipe = GripperheadConfig()
    for key, value in block.items():
        assert key in GripperheadConfig.model_fields, f"{_SHIPPED_TOML.name}: unknown key {key!r}"
        if isinstance(value, str) and value.startswith("${"):
            continue  # env interpolation (paths)
        if isinstance(value, list):
            value = tuple(value)  # TOML arrays <-> tuple-typed fields (crop ranges)
        assert value == getattr(recipe, key), (
            f"{_SHIPPED_TOML.name}: [gripperhead].{key}={value!r} disagrees with "
            f"GripperheadConfig.{key}={getattr(recipe, key)!r}"
        )


@pytest.mark.L0
def test_derived_overrides_track_the_horizon() -> None:
    """``encode_exact_durations`` is a coupled value: it must follow num_pred / num_history / calib_seg_len."""
    def durations(**kwargs) -> str:
        overrides = gripperhead_derived_overrides(
            GripperheadConfig.model_validate({**GripperheadConfig().model_dump(), **kwargs})
        )
        (line,) = [o for o in overrides if "encode_exact_durations" in o]
        return line.split("=", 1)[1]

    # Shipped recipe: calib segment 5, current+future 16+1, sparse history 25.
    assert durations() == "[5,17,25]"
    # A CLI override of the history length must move with it.
    assert durations(num_history=9) == "[5,9,17]"
    # num_history=1 => no separate history item.
    assert durations(num_history=1) == "[5,17]"
    # Calibration off => no calib-segment length.
    assert durations(use_calibration=False) == "[17,25]"
    # A longer prediction horizon.
    assert durations(num_pred=32) == "[5,25,33]"


@pytest.mark.L0
def test_derived_overrides_gate_axis_aug_and_action_heads() -> None:
    base = GripperheadConfig()
    assert base.p_pose_axis_aug > 0
    assert any(o.endswith(".axis_aug_enabled=true") for o in gripperhead_derived_overrides(base))

    off = GripperheadConfig(p_pose_axis_aug=0.0)
    assert any(o.endswith(".axis_aug_enabled=false") for o in gripperhead_derived_overrides(off))

    # The shipped recipe starts from the Cosmos3-Nano base: fresh action heads (skipped on load).
    assert base.resume_action_heads is False
    (fresh,) = [o for o in gripperhead_derived_overrides(base) if "keys_to_skip_loading" in o]
    assert "action2llm" in fresh and "llm2action" in fresh and "net_ema." in fresh
    # resume_action_heads=True inherits the trained heads.
    inherit_cfg = GripperheadConfig(resume_action_heads=True)
    (inherit,) = [o for o in gripperhead_derived_overrides(inherit_cfg) if "keys_to_skip_loading" in o]
    assert inherit == "checkpoint.keys_to_skip_loading=[net_ema.]"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"num_pred": 15}, "multiple of 4"),
        ({"num_pred": 0}, "multiple of 4"),
        ({"num_history": 10}, r"4n\+1"),
    ],
)
@pytest.mark.L0
def test_invalid_horizons_are_rejected_up_front(kwargs, message) -> None:
    """A bad horizon must fail at config time, not at the first VAE encode."""
    cfg = GripperheadConfig.model_validate({**GripperheadConfig().model_dump(), **kwargs})
    with pytest.raises(ValueError, match=message):
        gripperhead_derived_overrides(cfg)


@pytest.mark.L0
def test_no_gripperhead_env_vars_in_the_training_path() -> None:
    """No ``GRIPPERHEAD_*`` env var sets the recipe; only documented PATH env vars appear.

    ``GRIPPERHEAD_DATA_ROOTS`` is allowed because it is a filesystem path supplied through the
    TOML's ``${oc.env:...}`` interpolation, like BASE_CHECKPOINT_PATH and WAN_VAE_PATH.
    """
    allowed = {"GRIPPERHEAD_DATA_ROOTS"}
    tracked = [
        _REPO_ROOT / "cosmos_framework/configs/base/experiment/action/posttrain_config/gripperhead_fdm_nano.py",
        _REPO_ROOT / "cosmos_framework/data/vfm/action/datasets/gripperhead_fdm_dataset.py",
        _REPO_ROOT / "cosmos_framework/configs/toml_config/sft_config.py",
        _REPO_ROOT / "cosmos_framework/configs/toml_config/toml_config_helper.py",
        _SHIPPED_TOML,
        # The eval script's help strings cross-reference [gripperhead] fields, never env vars.
        _REPO_ROOT / "examples/eval_gripperhead_fdm_rollout.py",
    ]
    offenders: dict[str, set[str]] = {}
    for path in tracked:
        found = set(re.findall(r"GRIPPERHEAD_[A-Z0-9_]+", path.read_text())) - allowed
        if found:
            offenders[path.name] = found
    assert not offenders, f"GRIPPERHEAD_* env vars reintroduced: {offenders}"


@pytest.mark.L0
def test_experiment_module_reads_no_environment() -> None:
    """The experiment config must be a pure function of the TOML + CLI, so a run is reproducible
    from its recorded config alone."""
    source = (
        _REPO_ROOT / "cosmos_framework/configs/base/experiment/action/posttrain_config/gripperhead_fdm_nano.py"
    ).read_text()
    assert "os.environ" not in source
    assert "getenv" not in source


# The recipe values the shipped defaults must keep.
_REFERENCE_RECIPE = {
    "resolution": 512,
    "num_history": 25,
    "history_stride": 3,
    "num_pred": 16,
    "p_include_history": 0.75,
    "multiview_layout": "strip",
    "multiview_cell_size": 512,
    "multiview_cell_aspect": "4x3",
    "multiview_wrist_crop_y": 1.0,
    "multiview_random_crop_y": True,
    "multiview_crop_y_range_third_person": (0.3, 0.65),
    "multiview_crop_y_range_wrist": (0.5, 1.0),
    "multiview_shuffle": "third_person",
    "multiview_max_third_person": 2,
    "multiview_p_drop1": 0.1,
    "multiview_p_drop2": 0.05,
    "use_wrist": False,
    "action_source": "command",
    "calib_segments": 12,
    "calib_positive_body_actions": False,
    "p_pose_axis_aug": 0.9,
    "photometric_aug": True,
    "include_perturb": True,
    "cf_breakpoint_anchor": True,
    "p_mask_history": 0.0,
    "lambda_cons": 0.0,
    "video_motion_weight": "anchor_pixel_diff_union_pred",
    "video_motion_weight_norm": "view",
    "video_motion_weight_floor": 0.2,
    "video_motion_weight_threshold": 0.05,
    "video_motion_weight_pred_threshold": 0.4,
    "resume_action_heads": False,
}


@pytest.mark.L0
def test_defaults_are_the_reference_recipe() -> None:
    recipe = GripperheadConfig()
    for field, value in _REFERENCE_RECIPE.items():
        assert getattr(recipe, field) == value, f"GripperheadConfig.{field}={getattr(recipe, field)!r} != {value!r}"


@pytest.mark.L0
def test_shipped_toml_spells_out_every_recipe_field() -> None:
    """Every recipe field appears in the shipped TOML (only the optional cache path may be omitted)."""
    with open(_SHIPPED_TOML, "rb") as fh:
        raw = tomllib.load(fh)
    missing = set(GripperheadConfig.model_fields) - set(raw["gripperhead"]) - {"episodes_cache_path"}
    assert not missing, f"{_SHIPPED_TOML.name} is missing [gripperhead] keys: {sorted(missing)}"
    # The recipe trains without EMA; the TOML says so explicitly.
    assert raw["model"]["ema"]["enabled"] is False
    assert raw["trainer"]["max_iter"] <= raw["scheduler"]["cycle_lengths"][0]


@pytest.mark.L0
def test_motion_weight_fields_are_routed_to_the_model() -> None:
    rf = ("model", "config", "rectified_flow_training_config")
    for field in GripperheadConfig.model_fields:
        if field.startswith("video_motion_weight"):
            path = _apply_remap(PATH_REMAPS["vfm"], ["gripperhead", field])
            assert tuple(path) == rf + (field,), f"[gripperhead].{field} -> {path}"
    assert _dataset_field_for("photometric_aug") == "photometric_aug_enabled"


@pytest.mark.L0
def test_derived_motion_weight_geometry_follows_the_multiview_layout() -> None:
    def view_geometry(**kwargs) -> dict[str, str]:
        cfg = GripperheadConfig.model_validate({**GripperheadConfig().model_dump(), **kwargs})
        out = {}
        for o in gripperhead_derived_overrides(cfg):
            key, _, value = o.partition("=")
            if "video_motion_weight_view_" in key:
                out[key.rsplit(".", 1)[1]] = value
        return out

    # Shipped strip: two third-person views + wrist = 3 slots of 4x3 cells.
    assert view_geometry() == {
        "video_motion_weight_view_layout": "'strip'",
        "video_motion_weight_view_slots": "3",
        "video_motion_weight_view_cell_aspect": "'4x3'",
    }
    assert view_geometry(multiview_max_third_person=3)["video_motion_weight_view_slots"] == "4"
    # Single view: geometry unused; per-view normalization is rejected up front.
    single = view_geometry(multiview_layout="none", video_motion_weight_norm="item")
    assert single["video_motion_weight_view_slots"] == "0"
    with pytest.raises(ValueError, match="video_motion_weight_norm=item"):
        view_geometry(multiview_layout="none")
    with pytest.raises(ValueError, match="use_wrist"):
        view_geometry(use_wrist=True)


@pytest.mark.L0
def test_experiment_node_passes_every_dataset_field_from_the_recipe() -> None:
    """Composing the experiment without a TOML must give the same recipe: every dataset-routed
    field is passed from ``GripperheadConfig`` (nothing hardcoded), the model-side motion fields
    are set, and EMA is off."""
    from cosmos_framework.configs.base.experiment.action.posttrain_config import gripperhead_fdm_nano as exp
    from cosmos_framework.configs.toml_config.sft_config import gripperhead_motion_weight_fields

    node = exp.gripperhead_fdm_nano["dataloader_train"]["dataloader"]["datasets"]["gripperhead"]["dataset"]
    recipe = GripperheadConfig()
    for field in GripperheadConfig.model_fields:
        dataset_field = _dataset_field_for(field)
        if dataset_field is None or field == "roots":
            continue
        assert dataset_field in node, f"experiment does not pass {dataset_field} ([gripperhead].{field})"
        value = node[dataset_field]
        expected = getattr(recipe, field)
        if isinstance(expected, tuple):
            value = tuple(value)
        assert value == expected, f"experiment {dataset_field}={value!r} != GripperheadConfig.{field}={expected!r}"

    model_cfg = exp.gripperhead_fdm_nano["model"]["config"]
    rf = model_cfg["rectified_flow_training_config"]
    for key, value in gripperhead_motion_weight_fields(recipe).items():
        assert rf[key] == value, f"rectified_flow_training_config.{key}={rf[key]!r} != {value!r}"
    assert rf["distill_lambda_cons"] == recipe.lambda_cons
    assert model_cfg["ema"]["enabled"] is False


@pytest.mark.parametrize("text", ["[0.2,0.7]", "(0.2, 0.7)", "0.2,0.7"])
@pytest.mark.L0
def test_crop_range_cli_strings_parse(text) -> None:
    """``gripperhead.multiview_crop_y_range_*=...`` CLI overrides arrive as strings."""
    cfg = GripperheadConfig.model_validate({**GripperheadConfig().model_dump(), "multiview_crop_y_range_wrist": text})
    assert cfg.multiview_crop_y_range_wrist == (0.2, 0.7)
