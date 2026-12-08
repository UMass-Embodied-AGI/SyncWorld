# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Config loading and validation."""

import shutil

import pytest

from robolab_eval import config
from robolab_eval.config import ConfigError


def test_shipped_configs_load():
    configs = config.load_all()
    assert len(configs.taskset.tasks) == 15
    assert configs.taskset.default_episodes == list(range(1, 11))
    assert configs.taskset.smoke_episode == 172
    assert [t.name for t in configs.taskset.tasks if t.calibration == "null"] == ["RubiksCubeAndBananaTask"]
    assert sum(t.subset == "short" for t in configs.taskset.tasks) == 10
    assert all(t.steps == 900 for t in configs.taskset.tasks if t.subset == "long")
    assert len({a.label for a in configs.arms.values()}) == 6
    prefixes = {key: arm.expected_prompt_sha256_prefix for key, arm in configs.arms.items()}
    assert prefixes == {key: "6da1516c8b9e4123" if key.startswith("preview") else "39f57c5b79fcfcef"
                        for key in configs.arms}  # every arm's developer prompt is checked
    model = configs.models["syncworld-v2"]
    assert model.checkpoint_dirname == "SyncWorld"
    assert [f["path"] for f in model.checkpoint_files][:2] == ["config.json", "model.safetensors.index.json"]
    assert len(model.checkpoint_files) == 10
    assert model.expected_conditioning["sampling"] == [5.0, "last", 20, 5.0, 0]
    assert len(configs.assets["qwen"]["files"]) == 9
    assert set(configs.assets) == {"vae", "qwen"}
    assert configs.pricing["codex"]["gpt-6.1-sol"]["cached_input"] == 0.10
    ref = config.load_reference(config.CONFIG_DIR / "reference_results.toml")
    by_key = ref["arm"]
    assert (by_key["preview-gpt-low"]["successes"], by_key["preview-gpt-low"]["n"]) == (77, 149)
    assert by_key["preview-gpt-medium"]["successes"] == 101
    assert set(ref["arm"]) == set(configs.arms)


def _copy_configs(tmp_path):
    target = tmp_path / "configs"
    shutil.copytree(config.CONFIG_DIR, target)
    return target


@pytest.mark.parametrize("old,new,message", [
    ('calibration = "null"', 'calibration = "maybe"', "calibration must be one of"),
    ("max_minutes = 60", "max_minutes = 61", "max_minutes must be"),
    ('subset = "short"', 'subset = "medium"', "is not in subsets"),
    ('name = "GrabABagelTask"', 'name = "GrabABagel"', "must look like"),
    ("episodes = [1, 10]", "episodes = [10, 1]", "episodes must be"),
])
def test_taskset_errors(tmp_path, old, new, message):
    target = _copy_configs(tmp_path)
    path = target / "s15.toml"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        config.load_all(target)


@pytest.mark.parametrize("old,new,message", [
    ('backend = "claude"', 'backend = "gemini"', "backend must be one of"),
    ('model_config = "syncworld-v2"', 'model_config = "other"', "not defined in models.toml"),
    ('key = "nopreview-gpt-low"', 'key = "nopreview-gpt-medium"', "duplicate"),
    ('"{output_dir}"', '"{outdir}"', "unknown placeholder"),
    ('effort = "low"', 'effort = "max"', "effort must be one of"),
])
def test_arms_errors(tmp_path, old, new, message):
    target = _copy_configs(tmp_path)
    path = target / "arms.toml"
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        config.load_all(target)


def test_bad_toml_and_missing_file(tmp_path):
    target = _copy_configs(tmp_path)
    (target / "pricing.toml").write_text("[codex\n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        config.load_all(target)
    (target / "pricing.toml").unlink()
    with pytest.raises(ConfigError, match="not found"):
        config.load_all(target)


def test_reference_totals_checked(tmp_path):
    target = _copy_configs(tmp_path)
    path = target / "reference_results.toml"
    path.write_text(path.read_text().replace("successes = 77", "successes = 78", 1))
    with pytest.raises(ConfigError, match="totals"):
        config.load_reference(path)


def test_site_loading_and_overrides(tmp_path):
    site_file = tmp_path / "site.toml"
    site_file.write_text('isaac_python = "bin/python"\nserver_gpus = [0, 1]\nworkers_per_gpu = 2\n')
    site = config.load_site(site_file, {"worker_gpus": "2,3", "runs_root": "/data/runs", "isaac_python": None})
    assert site.path("isaac_python") == tmp_path / "bin" / "python"
    assert site.gpus("server_gpus") == [0, 1] and site.gpus("worker_gpus") == [2, 3]
    assert site.workers_per_gpu == 2 and site.path("runs_root").as_posix() == "/data/runs"
    with pytest.raises(ConfigError, match="not set"):
        site.path("vae_path")
    site_file.write_text('unknown_key = 1\n')
    with pytest.raises(ConfigError, match="unknown key"):
        config.load_site(site_file)
    with pytest.raises(ConfigError, match="GPU list"):
        config.load_site(None, {"server_gpus": "0,0"})


def test_site_example_is_valid():
    site = config.load_site(config.CONFIG_DIR / "site.example.toml")
    assert site.workers_per_gpu == 2
    for key in config.SITE_PATH_KEYS:
        assert site.path(key).is_absolute()


def test_harness_import_guard(monkeypatch, tmp_path):
    import sys
    import types

    assert config.ensure_harness_importable() == config.HARNESS_PACKAGE_DIR
    foreign = types.ModuleType("policy_harness")
    foreign.__file__ = str(tmp_path / "site-packages" / "policy_harness" / "__init__.py")
    monkeypatch.setitem(sys.modules, "policy_harness", foreign)
    with pytest.raises(ConfigError, match="already imported from"):
        config.ensure_harness_importable()
    monkeypatch.setattr(config, "HARNESS_PACKAGE_DIR", tmp_path)
    with pytest.raises(ConfigError, match="policy harness package not found"):
        config.ensure_harness_importable()
