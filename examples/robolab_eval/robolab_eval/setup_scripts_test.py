# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The setup scripts parse, agree with the configs and with `check`, and the asset script writes a loadable site
config; `check` verifies the installed stack and the Codex credentials the way the harness finds them."""

import os
import shutil
import subprocess
import sys

import pytest

from robolab_eval import config, envcheck

SETUP = config.COMPONENT_ROOT / "setup"


@pytest.mark.parametrize("name", ["install_isaac_env.sh", "download_assets.sh"])
def test_scripts_parse(name):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    subprocess.run(["bash", "-n", str(SETUP / name)], check=True)
    assert os.access(SETUP / name, os.X_OK)


def test_install_script_pins_the_checked_robolab_commit():
    assert f'ROBOLAB_COMMIT="{envcheck.ROBOLAB_COMMIT}"' in (SETUP / "install_isaac_env.sh").read_text()


def test_install_script_pins_the_checked_isaac_stack():
    text = (SETUP / "install_isaac_env.sh").read_text()
    pins = envcheck.ISAAC_PINS
    assert f'"isaacsim[all,extscache]=={pins["isaacsim"]}"' in text and f'"isaaclab=={pins["isaaclab"]}"' in text
    version, cuda = pins["torch"].split("+")
    assert f"torch=={version}" in text and f"download.pytorch.org/whl/{cuda}" in text


def test_install_script_clones_outside_the_repository():
    text = (SETUP / "install_isaac_env.sh").read_text()
    assert 'ROBOLAB_DIR="$HOME/RoboLab"' in text and "$PWD" not in text


_FAKE_PYTHON = r"""#!/usr/bin/env bash
if [[ "$1" == "-c" ]]; then echo "{'isaacsim': '5.1.0.0'}"; exit 0; fi
if [[ "$1 $2 $3" == "-m pip install" ]]; then echo "pip $*" >>"$FAKE_LOG"; exit 0; fi
if [[ "$1 $2 $3 $4" == "-m uv pip freeze" ]]; then echo "numpy==1.26.0"; exit 0; fi
if [[ "$1 $2 $3 $4" == "-m uv pip install" ]]; then
  line="install" prev=""
  for arg in "${@:5}"; do
    case "$prev" in
      --override | --build-constraint | --constraint) line+=" $prev=[$(tr '\n' ' ' <"$arg")]" ;;
      *) [[ "$arg" == --override || "$arg" == --build-constraint || "$arg" == --constraint ]] || line+=" $arg" ;;
    esac
    prev="$arg"
  done
  echo "$line" >>"$FAKE_LOG"; exit 0
fi
echo "unexpected: $*" >&2; exit 1
"""


def test_install_script_with_fake_tools(tmp_path):
    """The installer end to end with stand-ins for ldd, conda, git and the env's Python: the Isaac stack gets the
    websockets override and the setuptools build constraint, RoboLab is installed without its dependencies, and the
    remaining packages are constrained to the versions installed before them."""
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tools = {
        "ldd": "#!/bin/sh\necho 'ldd (Ubuntu GLIBC 2.35-0ubuntu3.8) 2.35'\n",
        "conda": '#!/bin/sh\necho "conda $*" >>"$FAKE_LOG"\ncase "$1" in\n  env) echo "base  /opt/conda" ;;\n'
                 '  run) echo "$FAKE_PY" ;;\nesac\n',
        "git": '#!/bin/sh\necho "git $*" >>"$FAKE_LOG"\n[ "$1" = clone ] && mkdir -p "$3/.git"\nexit 0\n',
        "python": _FAKE_PYTHON,
    }
    for name, text in tools.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "log"
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(log),
           "FAKE_PY": str(bin_dir / "python")}
    robolab = tmp_path / "RoboLab"
    result = subprocess.run(["bash", str(SETUP / "install_isaac_env.sh"), "--env", "fake", "--robolab-dir",
                             str(robolab)], env=env, capture_output=True, text=True, check=True)
    lines = log.read_text().splitlines()
    assert any(line.startswith("conda create -y -n fake --override-channels -c conda-forge") for line in lines)
    installs = [line for line in lines if line.startswith("install ")]
    isaac = next(line for line in installs if f"isaacsim[all,extscache]=={envcheck.ISAAC_PINS['isaacsim']}" in line)
    assert "--override=[websockets>=14 ]" in isaac and "--build-constraint=[setuptools<81 ]" in isaac
    assert installs[-2].split()[-3:] == ["--no-deps", "-e", str(robolab)]
    assert "--constraint=[numpy==1.26.0 ]" in installs[-1] and "opencv-python" in installs[-1].split()
    assert f"git -C {robolab} checkout --quiet {envcheck.ROBOLAB_COMMIT}" in lines
    assert "Isaac env ready" in result.stdout


def test_download_assets_with_a_fake_hf_cli(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "hf").write_text('#!/bin/sh\necho "hf $*" >> "$HF_LOG"\n')
    (bin_dir / "hf").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHON": sys.executable,
           "HF_LOG": str(tmp_path / "hf.log")}
    site = tmp_path / "site.local.toml"
    subprocess.run(["bash", str(SETUP / "download_assets.sh"), "--dir", str(tmp_path / "assets"), "--site", str(site)],
                   check=True, env=env, capture_output=True, text=True)
    calls = (tmp_path / "hf.log").read_text().splitlines()
    configs = config.load_all()
    model = configs.models["syncworld-v2"]
    qwen = [entry["path"] for entry in configs.assets["qwen"]["files"]]
    assert calls[0].startswith("hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir")
    assert calls[1].split()[:3 + len(qwen)] == ["hf", "download", "nvidia/Cosmos3-Nano", *qwen]
    assert calls[2].startswith("hf download yyuncong/SyncWorld --revision v2 --local-dir")
    assert calls[2].endswith(f"/checkpoints/{model.checkpoint_dirname}")
    loaded = config.load_site(site)
    assert loaded.path("checkpoints_dir") == tmp_path / "assets" / "checkpoints"
    assert loaded.path("vae_path").name == "Wan2.2_VAE.pth"
    subprocess.run(["bash", str(SETUP / "download_assets.sh"), "--dir", str(tmp_path / "assets"), "--site", str(site),
                    "--skip-checkpoint"], check=True, env=env, capture_output=True, text=True)
    assert (tmp_path / "site.local.toml.new").is_file()  # an existing site config is never overwritten
    assert len((tmp_path / "hf.log").read_text().splitlines()) == 5


def test_download_assets_refuses_a_python_without_tomllib(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "hf").write_text('#!/bin/sh\necho "hf $*" >> "$HF_LOG"\n')
    (bin_dir / "old_python").write_text("#!/bin/sh\nexit 1\n")  # like a python3 older than 3.11
    for name in ("hf", "old_python"):
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHON": str(bin_dir / "old_python"),
           "HF_LOG": str(tmp_path / "hf.log")}
    run = subprocess.run(["bash", str(SETUP / "download_assets.sh"), "--dir", str(tmp_path / "assets"), "--site",
                          str(tmp_path / "site.toml")], env=env, capture_output=True, text=True)
    assert run.returncode == 1 and "Python 3.11+" in run.stderr, run.stderr
    assert not (tmp_path / "hf.log").exists() and not (tmp_path / "site.toml").exists()


def _isaac_versions(**overrides):
    info = {"python": "3.11.16", "executable": "/env/bin/python", "isaacsim": "5.1.0.0", "isaaclab": "2.3.2.post1",
            "torch": "2.7.0+cu128", "numpy": "1.26.4", "scipy": "1.15.3", "imageio": "2.37.0", "imageio-ffmpeg": "0.6.0",
            "opencv-python": None, "robolab": "0.1"}
    return {**info, **overrides}


@pytest.mark.parametrize("overrides,status,words", [
    ({}, "ok", []),
    ({"isaacsim": "5.0.0.0", "isaaclab": "2.2.0"}, "warn", ["isaacsim 5.0.0.0 (expected 5.1.0)", "isaaclab 2.2.0"]),
    ({"torch": "2.7.0"}, "warn", ["torch 2.7.0 (expected 2.7.0+cu128)"]),
    ({"isaacsim": "5.0.0.0", "scipy": None}, "fail", ["missing ['scipy']", "isaacsim 5.0.0.0"]),
])
def test_check_envs_warns_on_another_isaac_stack(monkeypatch, overrides, status, words):
    syncworld = {"python": "3.13.1", "executable": "/sw/bin/python", "torch": "2.9.0", "numpy": "2.1", "scipy": "1.15",
                 "av": "14.0", "imageio": "2.37"}
    monkeypatch.setattr(envcheck, "env_versions",
                        lambda python, packages: _isaac_versions(**overrides) if python == "/isaac" else syncworld)
    site = config.Site(values={"isaac_python": "/isaac", "syncworld_python": "/sw"})
    checks = {c.name: c for c in envcheck.check_envs(site)}
    assert checks["env isaac_python"].status == status and all(w in checks["env isaac_python"].detail for w in words)
    assert checks["env syncworld_python"].status == "ok"


@pytest.mark.parametrize("home_auth,variable,status", [
    (True, None, "ok"),
    (False, None, "fail"),
    (False, "other", "ok"),  # POLICY_HARNESS_CODEX_AUTH names another credential file
    (True, "missing", "fail"),  # ... that does not exist: the harness would refuse to start the episode
    (False, "None", "skip"),
])
def test_codex_credentials_follow_the_harness(tmp_path, monkeypatch, home_auth, variable, status):
    try:
        config.ensure_harness_importable()
    except config.ConfigError as error:
        pytest.skip(str(error))
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    if home_auth:
        (home / ".codex" / "auth.json").write_text("{}")
    (tmp_path / "other").write_text("{}")
    monkeypatch.setenv("HOME", str(home))
    if variable is None:
        monkeypatch.delenv("POLICY_HARNESS_CODEX_AUTH", raising=False)
    else:
        monkeypatch.setenv("POLICY_HARNESS_CODEX_AUTH", variable if variable == "None" else str(tmp_path / variable))
    checks = {c.name: c for c in envcheck.check_clis(config.Site(), {"codex"}, run_versions=False)}
    assert checks["codex credentials"].status == status, checks["codex credentials"]


def test_check_flags_a_codex_cli_without_the_disabled_features(tmp_path, monkeypatch):
    """`check` lists the Codex CLI's features and fails when one the harness disables is unknown to it."""
    if shutil.which("sh") is None:
        pytest.skip("no sh")
    try:
        config.ensure_harness_importable()
    except config.ConfigError as error:
        pytest.skip(str(error))
    from policy_harness.llm import LEAN_DISABLED_FEATURES

    fake = tmp_path / "codex"
    monkeypatch.setenv("POLICY_HARNESS_CODEX_BIN", str(fake))
    monkeypatch.setenv("POLICY_HARNESS_CODEX_AUTH", "none")
    for features, status in ((LEAN_DISABLED_FEATURES, "ok"), (LEAN_DISABLED_FEATURES[1:], "fail")):
        listing = "".join(f"echo '{feature}  stable  true'\n" for feature in ("other_feature", *features))
        fake.write_text(f'#!/bin/sh\nif [ "$1" = features ]; then\n{listing}else echo "codex-cli 0.174.0"; fi\n')
        fake.chmod(0o755)
        checks = {c.name: c for c in envcheck.check_clis(config.Site(), {"codex"})}
        assert checks["codex CLI"].status == "ok"
        assert checks["codex features"].status == status, checks["codex features"]
    assert LEAN_DISABLED_FEATURES[0] in checks["codex features"].detail


def test_envcheck_verifies_the_robolab_commit(tmp_path, monkeypatch):
    site = config.Site(values={"robolab_dir": str(tmp_path)})
    configs = config.load_all()
    for rev, status in ((envcheck.ROBOLAB_COMMIT, "ok"), ("0" * 40, "fail"), ("unknown", "warn")):
        monkeypatch.setattr(envcheck, "git_rev", lambda path, rev=rev: rev)
        checks = {c.name: c for c in envcheck.check_robolab(site, configs)}
        assert checks["RoboLab commit"].status == status, checks["RoboLab commit"]
