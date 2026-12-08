# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""SyncWorld multi-view world-model server for the RoboLab harness (protocol ``syncworld_imagine_v2``).

Serves a command-trained multi-view checkpoint (the released ``SyncWorld`` export: ``config.json`` +
``model-*.safetensors``; or a raw training DCP with ``--base-config-dir``) through the official evaluation code of this
repository (``examples/eval_gripperhead_fdm_rollout.py``): canvas ``tp0 | tp1 | wrist`` of 512x384 cells, the training
``concat_view`` caption, 12 calibration command slots from the request's calibration clip (or the null calibration),
25 history frames at stride 3 padded like training, command rows for every action block, action CFG 5 on the future
action, 20 UniPC steps, shift 5, a fixed seed, 16 frames per round.

The registry entry ``<registry>/<name>.json`` (mode 0600, holds the access token) tells the harness where to connect.
Endpoints: ``GET /info`` and ``POST /imagine`` (npz in, npz out), header ``X-Token`` required.
"""

from __future__ import annotations

import argparse
import atexit
import http.server
import io
import json
import os
import secrets
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL = "syncworld_imagine_v2"
COMPONENT_ROOT = Path(__file__).resolve().parent.parent  # examples/robolab_eval
REPO_ROOT = COMPONENT_ROOT.parent.parent
OFFICIAL_EVAL = REPO_ROOT / "examples" / "eval_gripperhead_fdm_rollout.py"
EVAL_MODULE_NAME = "eval_gripperhead_fdm_rollout"
TORCHRUN_VARS = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE",
                 "MASTER_ADDR", "MASTER_PORT", "NODE_RANK")
PREVIEW = "each cropped to its central 4:3 region"


def log(message: str) -> None:
    print(f"[syncworld_server {time.strftime('%H:%M:%S')}] {message}", flush=True)


def scrub_torchrun_env(environ=None) -> list[str]:
    """Remove torchrun variables (a server is one single-GPU process); returns the names removed."""
    environ = os.environ if environ is None else environ
    removed = [name for name in TORCHRUN_VARS if name in environ]
    for name in removed:
        del environ[name]
    return removed


def check_cosmos_location(allow_external: bool = False) -> str:
    """Path of the imported ``cosmos_framework``; raises unless it lies inside the repository holding this component
    (another install would serve different code)."""
    import importlib.util

    spec = importlib.util.find_spec("cosmos_framework")
    if spec is None or not spec.origin:
        raise RuntimeError("cosmos_framework is not importable (install this repository or set PYTHONPATH)")
    origin = Path(spec.origin).resolve()
    if not allow_external and REPO_ROOT.resolve() not in origin.parents:
        raise RuntimeError(f"cosmos_framework resolves to {origin}, outside {REPO_ROOT}: put this repository first on "
                           f"PYTHONPATH (or pass --allow-external-cosmos)")
    return str(origin)


def load_official_eval():
    """Import the official eval script as a module (registered in sys.modules first; its import runs
    ``init_script()`` like a plain launch)."""
    import importlib.util

    if EVAL_MODULE_NAME in sys.modules:
        return sys.modules[EVAL_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(EVAL_MODULE_NAME, OFFICIAL_EVAL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


HF_INDEX = "model.safetensors.index.json"
HF_SINGLE = "model.safetensors"
HF_KEY_PREFIX = "model."  # exported keys are those of the inference wrapper, whose ``model`` is the loaded module


def checkpoint_weights_dir(checkpoint: str | Path) -> Path:
    ckpt = Path(checkpoint)
    return ckpt / "model" if (ckpt / "model").exists() else ckpt


def checkpoint_format(checkpoint: str | Path) -> str | None:
    """``"hf"`` for an exported directory (``config.json`` present: the official loader loads it strictly), ``"dcp"``
    for a raw training checkpoint (DCP ``.metadata``, needs ``--base-config-dir``), None otherwise."""
    ckpt = Path(checkpoint)
    if (ckpt / "config.json").exists() or (ckpt / "model" / "config.json").exists():
        return "hf"
    if (checkpoint_weights_dir(ckpt) / ".metadata").is_file():
        return "dcp"
    return None


def hf_weights_dir(checkpoint: str | Path) -> Path:
    ckpt = Path(checkpoint)
    return ckpt if (ckpt / "config.json").exists() else ckpt / "model"


def hf_weight_files(checkpoint: str | Path) -> tuple[list[Path], list[str]]:
    """The safetensors files of an exported checkpoint plus the problems found (missing index or shards)."""
    weights = hf_weights_dir(checkpoint)
    index = weights / HF_INDEX
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        missing = [name for name in names if not (weights / name).is_file()]
        return [weights / name for name in names], [f"{weights} lacks {missing} (listed in {HF_INDEX})"] if missing else []
    if (weights / HF_SINGLE).is_file():
        return [weights / HF_SINGLE], []
    return [], [f"{weights} has neither {HF_INDEX} nor {HF_SINGLE}"]


def checkpoint_keys(checkpoint: str | Path) -> list[str]:
    """Tensor names stored in the checkpoint, in the namespace of the loaded module's state dict."""
    ckpt = Path(checkpoint)
    if checkpoint_format(ckpt) == "dcp":
        from torch.distributed.checkpoint import FileSystemReader

        return list(FileSystemReader(str(checkpoint_weights_dir(ckpt))).read_metadata().state_dict_metadata)
    weights = hf_weights_dir(ckpt)
    if (weights / HF_INDEX).is_file():
        keys = list(json.loads((weights / HF_INDEX).read_text())["weight_map"])
    else:
        from safetensors import safe_open

        with safe_open(str(weights / HF_SINGLE), framework="pt") as handle:
            keys = list(handle.keys())
    return [k[len(HF_KEY_PREFIX):] if k.startswith(HF_KEY_PREFIX) else k for k in keys]


# The exported checkpoints keep the base model's sound adapters, which the evaluation model (sound_gen=False) does not
# build; they are the only checkpoint tensors allowed to have no slot.
SOUND_ADAPTER_KEYS = ("net.llm2sound.", "net.sound2llm.", "net.sound_modality_embed")


def missing_checkpoint_keys(checkpoint_keys, model_keys) -> list[str]:
    """Checkpoint tensors the model has no slot for (the loader would skip them silently), sound adapters aside."""
    model_keys = set(model_keys)
    return sorted(k for k in checkpoint_keys if k not in model_keys and not k.startswith(SOUND_ADAPTER_KEYS))


def verify_loaded_keys(model, checkpoint: str | Path) -> int:
    """Every tensor stored in the checkpoint must have a slot in the model's state dict; returns the matched count.

    Both loaders fill the model's slots from the checkpoint (the exported branch strictly), but neither complains
    about checkpoint tensors the model does not request, e.g. a checkpoint of another architecture variant.
    """
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    keys = checkpoint_keys(checkpoint)
    missing = missing_checkpoint_keys(keys, get_model_state_dict(model).keys())
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(keys)} checkpoint tensors have no slot in the model (wrong "
                           f"checkpoint or model config?), e.g. {missing[:5]}")
    return sum(not k.startswith(SOUND_ADAPTER_KEYS) for k in keys)


def check_null_scope_support(model) -> None:
    """The model must take ``action_null_scope`` (an unknown keyword would be swallowed by ``**kwargs``)."""
    import inspect

    params = inspect.signature(type(model).generate_samples_from_batch).parameters
    if "action_null_scope" not in params:
        raise RuntimeError(f"{type(model).__name__}.generate_samples_from_batch has no action_null_scope parameter: "
                           f"this cosmos_framework cannot limit the action guidance's null branch to the future "
                           f"action; serve with this repository's cosmos_framework (without --allow-external-cosmos)")


def set_encode_exact_durations(model, durations: list[int]) -> None:
    tok = model.tokenizer_vision_gen
    tok.encode_exact_durations = list(durations)
    if hasattr(tok, "model") and hasattr(tok.model, "_encode_exact_durations"):
        tok.model._encode_exact_durations = set(durations)


def load_imaginer(cli: argparse.Namespace):
    """Load the model with the official ``load_model`` and wrap it (verifications included)."""
    from syncworld_server import multiview, rollout
    from syncworld_server.imaginer import SyncWorldImaginer

    config = rollout.ConditioningConfig(seed=cli.seed, num_steps=cli.num_steps)
    ev = load_official_eval()
    width, height = multiview.CANVAS_WH
    official_caption = ev.eval_caption(config.num_pred_frames, config.fps, height, width)
    if official_caption != rollout.CAPTION:
        raise RuntimeError(f"the official eval's caption is {official_caption!r}, expected {rollout.CAPTION!r}")
    t0 = time.monotonic()
    base_config_dir = str(cli.base_config_dir) if cli.base_config_dir is not None else None
    model = ev.load_model(str(cli.checkpoint), base_config_dir, vae_path=str(cli.vae_path),
                          qwen_assets=str(cli.qwen_assets), compile_enabled=False)
    check_null_scope_support(model)
    n_keys = verify_loaded_keys(model, cli.checkpoint)
    set_encode_exact_durations(model, config.encode_exact_durations)
    log(f"model loaded in {time.monotonic() - t0:.0f} s ({n_keys} checkpoint tensors matched); "
        f"encode_exact_durations={config.encode_exact_durations}")
    imaginer = SyncWorldImaginer(model, ev, cameras=cli.cameras, config=config,
                                 command_calibration=cli.command_calibration, model_name=Path(cli.checkpoint).name,
                                 checkpoint=str(cli.checkpoint), device="cuda", log=log)
    log(f"conditioning: {json.dumps(imaginer.conditioning())}")
    return imaginer


def registry_entry(imaginer, host: str, port: int, token: str) -> dict[str, Any]:
    c = imaginer.config
    return {
        "protocol": PROTOCOL, "host": host, "port": port, "token": token, "model_name": imaginer.model_name,
        "cameras": imaginer.cameras,
        "history_span": c.history_span,  # frames before the current one the history needs (25 x 3)
        "tiles_wh": {camera: [512, 384] for camera in imaginer.cameras},
        "preview": PREVIEW, "layout": "strip", "camera_roles": imaginer.role_of,
        "pred_frames_per_round": c.num_pred_frames,
        "frame_stride": c.history_frame_stride,  # the client sends only the frames the sparse history reads
        "checkpoint": imaginer.checkpoint, "conditioning": imaginer.conditioning(), "pid": os.getpid(),
        "action_source": "command",  # the client also sends commanded targets and plan targets
    }


def write_registry_entry(registry: Path, name: str, entry: dict) -> Path:
    """Atomically write ``<registry>/<name>.json`` with mode 0600 (it holds the token)."""
    registry = Path(registry)
    registry.mkdir(parents=True, exist_ok=True)
    path = registry / f"{name}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(json.dumps(entry, indent=1))
    os.replace(tmp, path)
    return path


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(imaginer, token: str, state: dict):
    """Request handler; ``state`` = {"lock", "gpu" (one rollout at a time), "pending", "served"}."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _reply(self, code: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if self.headers.get("X-Token") != token:
                self._reply(401, b"bad token", "text/plain")
                return False
            return True

        def do_GET(self):
            if not self._authorized():
                return
            if self.path.startswith("/info"):
                with state["lock"]:
                    info = {"pending": state["pending"], "served": state["served"], "model_name": imaginer.model_name,
                            "protocol": PROTOCOL, "conditioning": imaginer.conditioning()}
                self._reply(200, json.dumps(info).encode(), "application/json")
            else:
                self._reply(404, b"not found", "text/plain")

        def do_POST(self):
            if not self._authorized():
                return
            if not self.path.startswith("/imagine"):
                self._reply(404, b"not found", "text/plain")
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            try:
                with np.load(io.BytesIO(body), allow_pickle=False) as data:
                    arrays = {key: data[key] for key in data.files}
            except Exception as error:  # noqa: BLE001
                self._reply(400, f"unreadable request: {error}".encode(), "text/plain")
                return
            with state["lock"]:
                state["pending"] += 1
            queued = time.monotonic()
            try:
                with state["gpu"]:  # one rollout at a time
                    wait = time.monotonic() - queued
                    reply, timing = imaginer.imagine(arrays)
                timing["queue_s"] = wait
            except ValueError as error:
                self._reply(400, str(error).encode(), "text/plain")
                return
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                self._reply(500, f"{type(error).__name__}: {error}".encode(), "text/plain")
                return
            finally:
                with state["lock"]:
                    state["pending"] -= 1
            buffer = io.BytesIO()
            np.savez(buffer, **reply)
            with state["lock"]:
                state["served"] += 1
                served = state["served"]
            log(f"served request {served}: " + ", ".join(f"{k}={v:.2f}" for k, v in timing.items()))
            self._reply(200, buffer.getvalue(), "application/octet-stream",
                        {"X-Timing": json.dumps({k: round(float(v), 4) for k, v in timing.items()})})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    from syncworld_server.imaginer import COMMAND_CALIBRATIONS, DEFAULT_CAMERAS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, required=True, help="Directory the harness reads servers from.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Exported checkpoint directory (config.json + model-*.safetensors + "
                        "model.safetensors.index.json, e.g. SyncWorld), or a raw training DCP directory.")
    parser.add_argument("--base-config-dir", type=Path, default=None,
                        help="Raw training DCPs only: the base model config directory (holds model/config.json).")
    parser.add_argument("--vae-path", type=Path, required=True, help="Wan2.2_VAE.pth.")
    parser.add_argument("--qwen-assets", type=Path, required=True,
                        help="Local Cosmos3-Nano processor/tokenizer files (no weights needed).")
    parser.add_argument("--name", default=f"syncworld_{socket.gethostname().split('.')[0]}_{os.getpid()}")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (also written into the registry entry).")
    parser.add_argument("--port", type=int, default=0, help="0 = an ephemeral port.")
    parser.add_argument("--cameras", nargs=3, default=list(DEFAULT_CAMERAS), help="Harness cameras for tp0 tp1 wrist.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=20, help="UniPC steps.")
    parser.add_argument("--command-calibration", choices=COMMAND_CALIBRATIONS, default="clip",
                        help="clip = command slots from the request's calibration clip (its commanded_matrix.npy); "
                        "null = the null calibration whatever the request names.")
    parser.add_argument("--allow-external-cosmos", action="store_true",
                        help="Serve with a cosmos_framework outside this repository.")
    parser.add_argument("--check-only", action="store_true",
                        help="Print the resolved config and the expected conditioning as JSON and exit (no torch).")
    return parser


def resolved_config(cli: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """The resolved CLI as JSON-able data plus the problems that would stop the server."""
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items()}
    problems = []
    for key in ("checkpoint", "qwen_assets"):
        if not Path(getattr(cli, key)).is_dir():
            problems.append(f"--{key.replace('_', '-')} {getattr(cli, key)} is not a directory")
    if not Path(cli.vae_path).is_file():
        problems.append(f"--vae-path {cli.vae_path} is not a file")
    ckpt = Path(cli.checkpoint)
    fmt = checkpoint_format(ckpt) if ckpt.is_dir() else None
    config["checkpoint_format"] = fmt
    if fmt == "hf":
        problems += hf_weight_files(ckpt)[1]  # --base-config-dir, if given, is ignored: the export holds its config
    elif fmt == "dcp":
        if cli.base_config_dir is None:
            problems.append(f"{ckpt} is a raw training DCP (no config.json): pass --base-config-dir")
        elif not (Path(cli.base_config_dir) / "model" / "config.json").is_file():
            problems.append(f"{cli.base_config_dir} has no model/config.json")
    elif ckpt.is_dir():
        problems.append(f"{ckpt} is neither an exported checkpoint (config.json) nor a DCP (.metadata)")
    return config, problems


def main(argv: list[str] | None = None) -> int:
    cli = build_parser().parse_args(argv)
    removed = scrub_torchrun_env()
    config, problems = resolved_config(cli)
    if cli.check_only:
        from syncworld_server.imaginer import expected_conditioning
        from syncworld_server.rollout import ConditioningConfig

        cond = expected_conditioning(cli.cameras, ConditioningConfig(seed=cli.seed, num_steps=cli.num_steps),
                                     cli.command_calibration)
        print(json.dumps({"config": config, "expected_conditioning": cond, "problems": problems,
                          "official_eval": str(OFFICIAL_EVAL), "torchrun_vars_removed": removed}, indent=1))
        return 1 if problems else 0
    if problems:
        for problem in problems:
            log(f"error: {problem}")
        return 2
    cosmos = check_cosmos_location(cli.allow_external_cosmos)
    log(f"cosmos_framework: {cosmos}" + (f"; removed torchrun vars {removed}" if removed else ""))
    owned: dict[str, Path | None] = {"entry": None}

    def cleanup(*_):
        if owned["entry"] is not None:
            owned["entry"].unlink(missing_ok=True)

    atexit.register(cleanup)
    signal.signal(signal.SIGTERM, lambda *_: (cleanup(), os._exit(0)))
    imaginer = load_imaginer(cli)
    token = secrets.token_hex(16)
    state = {"lock": threading.Lock(), "gpu": threading.Lock(), "pending": 0, "served": 0}
    server = Server((cli.host, cli.port), make_handler(imaginer, token, state))
    port = server.server_address[1]
    path = write_registry_entry(cli.registry, cli.name, registry_entry(imaginer, cli.host, port, token))
    owned["entry"] = path
    log(f"serving {imaginer.model_name} on {cli.host}:{port}; registry entry {path}")
    server.serve_forever()
    return 0
