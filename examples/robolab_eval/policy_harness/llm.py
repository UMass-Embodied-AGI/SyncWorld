# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Language-model policy backends.

``CodexPolicyModel`` drives the Codex CLI non-interactively. Each ``start_episode`` call opens a new Codex
thread: its first turn uses ``codex exec`` and later turns ``codex exec resume``. The policy agent opens one at
every decision, so a thread holds one decision's observation, previews and retries. Codex runs under a dedicated
``CODEX_HOME`` that shares only the ChatGPT credentials with the user's installation (through a symbolic link), so
the user's global ``AGENTS.md``, memories, skills and configuration never enter the policy's context. By default
each call also strips Codex's own coding-agent context through command-line overrides
(``CodexConfig.lean_context``).

``ClaudePolicyModel`` drives Claude Code the same way: one ``claude -p`` session per thread, resumed with
``--resume``, with the reply schema passed as ``--json-schema`` and Claude Code's own context stripped
(``CLAUDE_LEAN_ARGS``).
"""

from __future__ import annotations

import base64
import glob
import json
import os
import random
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class PolicyModelError(RuntimeError):
    """The policy backend failed to return a usable reply."""


@dataclass
class PolicyReply:
    payload: dict[str, Any]
    raw_text: str
    session_id: str | None
    latency_s: float
    usage: dict[str, Any] = field(default_factory=dict)


class PolicyOutputError(PolicyModelError):
    """The backend answered, but its final message is not a JSON object.

    The turn stays in the session like any other, so the caller can ask again in it; ``reply`` holds the raw
    text (its ``payload`` is empty).
    """

    def __init__(self, message: str, reply: PolicyReply) -> None:
        super().__init__(message)
        self.reply = reply


class PolicyModel(Protocol):
    """A conversational policy that answers each turn with JSON matching a schema."""

    def start_episode(self, developer_instructions: str) -> None: ...

    def ask(self, prompt: str, images: Sequence[Path], schema: dict[str, Any]) -> PolicyReply: ...

    def end_episode(self) -> None: ...


@dataclass(frozen=True)
class CodexConfig:
    workdir: Path
    codex_home: Path
    model: str = "gpt-6.1-sol"
    reasoning_effort: str = "medium"
    # ``"fast"`` selects Codex's fast mode (the priority service tier: faster, more usage). ``None`` leaves
    # the tier unset; no ``config.toml`` in the harness home sets one, so that is the standard tier.
    service_tier: str | None = None
    codex_bin: str = field(default_factory=lambda: default_codex_bin())
    # ``None``: the Codex executable manages its own credentials, so the home links nothing.
    auth_source: Path | None = field(default_factory=lambda: default_codex_auth())
    timeout_s: float = 900.0
    max_attempts: int = 2
    # Strip Codex's coding-agent context (see ``lean_context_args``); these are per-call overrides, so the
    # user's own Codex sessions are unaffected.
    lean_context: bool = True


# Codex context the policy never uses (about three quarters of a first image turn's input tokens).
# Features are disabled rather than configured because disabling also removes
# their tool schemas. The ``<multi_agent_role>`` block (~0.7k tokens) comes from the model catalog and has
# no switch; Codex follows it with an instruction not to spawn sub-agents.
LEAN_DISABLED_FEATURES = (
    "apps",
    "browser_use",
    "code_mode_host",
    "computer_use",
    "goals",
    "hooks",
    "image_generation",
    "multi_agent",
    "plugins",
    "shell_tool",
    "skill_search",
    "sleep_tool",
    "tool_suggest",
    "unified_exec",
    "view_image",
    "workspace_dependencies",
)
LEAN_CONFIG_OVERRIDES = (
    "include_apps_instructions=false",
    "include_collaboration_mode_instructions=false",
    "include_environment_context=false",
    "include_permissions_instructions=false",
    "skills.include_instructions=false",
    'web_search="disabled"',
)
LEAN_BASE_INSTRUCTIONS = (
    "Follow the developer instructions. Answer every turn with one JSON object matching the provided schema. "
    "Do not use tools.\n"
)


def lean_context_args(base_instructions_file: Path) -> list[str]:
    args = [arg for feature in LEAN_DISABLED_FEATURES for arg in ("--disable", feature)]
    args += [arg for override in LEAN_CONFIG_OVERRIDES for arg in ("-c", override)]
    return args + ["-c", f"model_instructions_file={_toml_string(str(base_instructions_file))}"]


_PACKAGE_NATIVE_GLOB = "node_modules/@openai/codex-linux-x64/vendor/*/bin/codex"
_NATIVE_GLOB = "lib/node_modules/@openai/codex/" + _PACKAGE_NATIVE_GLOB


def default_codex_bin() -> str:
    """The native Codex executable, so no Node.js runtime is needed (for example inside containers).

    ``POLICY_HARNESS_CODEX_BIN`` overrides the search. Otherwise the npm launcher found on ``PATH`` is
    followed to its bundled native binary, then ``~/.nvm`` is searched; ``codex`` is the last resort.
    """
    override = os.environ.get("POLICY_HARNESS_CODEX_BIN")
    if override:
        return override
    launcher = shutil.which("codex")
    if launcher:
        package = Path(launcher).resolve().parents[1]  # .../node_modules/@openai/codex/bin/codex.js
        candidates = sorted(glob.glob(str(package / _PACKAGE_NATIVE_GLOB)))
        if candidates:
            return candidates[-1]
    candidates = sorted(glob.glob(str(Path.home() / ".nvm/versions/node/*" / _NATIVE_GLOB)))
    return candidates[-1] if candidates else "codex"


def default_codex_auth() -> Path | None:
    """``~/.codex/auth.json``; ``POLICY_HARNESS_CODEX_AUTH`` names another file, or ``none`` for no credential link."""
    override = os.environ.get("POLICY_HARNESS_CODEX_AUTH")
    if override:
        return None if override.lower() == "none" else Path(override)
    return Path.home() / ".codex" / "auth.json"


def prepare_codex_home(codex_home: Path, auth_source: Path | None) -> None:
    """Create an isolated ``CODEX_HOME`` whose only link to the user's installation is ``auth.json`` (if any)."""
    if auth_source is not None and not auth_source.is_file():
        raise PolicyModelError(f"Codex credentials not found at {auth_source}; run `codex login` first")
    codex_home.mkdir(parents=True, exist_ok=True)
    codex_home.chmod(0o700)
    if auth_source is None:
        return
    link = codex_home / "auth.json"
    if link.is_symlink():
        if link.resolve() != auth_source.resolve():
            raise PolicyModelError(f"{link} points to {link.resolve()}, expected {auth_source}")
        return
    if link.exists():
        raise PolicyModelError(
            f"{link} is a regular file, so the harness home no longer shares the user's credentials; "
            "inspect it before deleting (a token refresh may have replaced the link)"
        )
    link.symlink_to(auth_source.resolve())


def _toml_string(text: str) -> str:
    # JSON string escapes are a subset of TOML basic-string escapes.
    return json.dumps(text, ensure_ascii=False)


def parse_codex_events(stdout: str) -> tuple[str | None, str | None, dict[str, Any], list[str]]:
    """Return ``(thread_id, final_agent_message, usage, errors)`` from ``codex exec --json`` output."""
    thread_id = None
    message = None
    usage: dict[str, Any] = {}
    errors: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "thread.started":
            thread_id = event.get("thread_id")
        elif kind == "item.completed" and event.get("item", {}).get("type") == "agent_message":
            message = event["item"].get("text")
        elif kind == "turn.completed":
            usage = event.get("usage", {})
        elif kind in ("error", "turn.failed"):
            detail = event.get("message") or event.get("error") or event
            errors.append(json.dumps(detail) if not isinstance(detail, str) else detail)
    return thread_id, message, usage, errors


class _ThreadedModel:
    """Thread state shared by the backends: the session id and the developer instructions of the thread."""

    config: CodexConfig | ClaudeConfig

    def __init__(self) -> None:
        self._session_id: str | None = None
        self._developer_instructions: str | None = None

    def start_episode(self, developer_instructions: str) -> None:
        self.end_episode()
        self._developer_instructions = developer_instructions

    def end_episode(self) -> None:
        self._session_id = None
        self._developer_instructions = None


class CodexPolicyModel(_ThreadedModel):
    """Runs one Codex thread per ``start_episode`` call and parses each final message as JSON."""

    def __init__(self, config: CodexConfig) -> None:
        super().__init__()
        self.config = config
        prepare_codex_home(config.codex_home, config.auth_source)
        config.workdir.mkdir(parents=True, exist_ok=True)
        self._base_instructions_file = config.codex_home / "policy_base_instructions.md"
        if config.lean_context:
            self._base_instructions_file.write_text(LEAN_BASE_INSTRUCTIONS)
        self._turn = 0

    def start_episode(self, developer_instructions: str) -> None:
        super().start_episode(developer_instructions)
        self._turn = 0

    def build_command(self, schema_path: Path, output_path: Path, images: Sequence[Path]) -> list[str]:
        config = self.config
        common = [
            "--skip-git-repo-check",
            "-m",
            config.model,
            "-c",
            f"model_reasoning_effort={_toml_string(config.reasoning_effort)}",
            *(["-c", f"service_tier={_toml_string(config.service_tier)}"] if config.service_tier else []),
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(output_path),
        ]
        if config.lean_context:
            common += lean_context_args(self._base_instructions_file)
        if self._session_id is None:
            if self._developer_instructions is None:
                raise PolicyModelError("start_episode must be called before ask")
            command = [
                config.codex_bin,
                "exec",
                *common,
                "-s",
                "read-only",
                "-C",
                str(config.workdir),
                "-c",
                f"developer_instructions={_toml_string(self._developer_instructions)}",
            ]
        else:
            command = [config.codex_bin, "exec", "resume", self._session_id, *common]
        # Images go last: ``--image`` accepts several values, and the prompt is read from stdin.
        for image in images:
            command += ["-i", str(image)]
        return command

    def ask(self, prompt: str, images: Sequence[Path], schema: dict[str, Any]) -> PolicyReply:
        self._turn += 1
        turn_dir = self.config.workdir / "turns"
        turn_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{int(time.time() * 1000)}_{self._turn:04d}"
        schema_path = turn_dir / f"{stem}_schema.json"
        output_path = turn_dir / f"{stem}_reply.txt"
        schema_path.write_text(json.dumps(schema))
        command = self.build_command(schema_path, output_path, images)
        env = {**os.environ, "CODEX_HOME": str(self.config.codex_home)}

        failures = []
        for attempt in range(1, self.config.max_attempts + 1):
            start = time.monotonic()
            try:
                result = subprocess.run(
                    command,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=self.config.workdir,
                    timeout=self.config.timeout_s,
                )
            except subprocess.TimeoutExpired:
                failures.append(f"attempt {attempt}: timed out after {self.config.timeout_s:.0f} s")
                continue
            latency = time.monotonic() - start
            self._check_auth_link()
            thread_id, message, usage, errors = parse_codex_events(result.stdout)
            if output_path.is_file() and output_path.read_text().strip():
                message = output_path.read_text()
            if result.returncode != 0 or message is None:
                stderr = "\n".join(line for line in result.stderr.splitlines() if not line.startswith("WARNING"))
                failures.append(f"attempt {attempt}: exit {result.returncode}; {'; '.join(errors)} {stderr[-800:]}")
                continue
            if self._session_id is None:
                if thread_id is None:
                    raise PolicyModelError("codex exec did not report a thread id")
                self._session_id = thread_id
            try:
                payload = json.loads(message)
            except json.JSONDecodeError as error:
                payload, problem = None, f"the final message is not JSON ({error})"
            else:
                problem = None if isinstance(payload, dict) else "the final message is not a JSON object"
            if problem is not None:
                reply = PolicyReply({}, message, self._session_id, latency, usage)
                raise PolicyOutputError(f"{problem}: {message[:500]}", reply)
            return PolicyReply(payload, message, self._session_id, latency, usage)
        raise PolicyModelError("codex failed: " + " | ".join(failures))

    def _check_auth_link(self) -> None:
        link = self.config.codex_home / "auth.json"
        if self.config.auth_source is not None and not link.is_symlink():
            raise PolicyModelError(
                f"{link} is no longer a symbolic link to {self.config.auth_source}; stop and inspect both files"
            )


@dataclass(frozen=True)
class ClaudeConfig:
    workdir: Path
    model: str = "claude-sonnet-5-5"
    effort: str = "high"
    claude_bin: str = field(default_factory=lambda: default_claude_bin())
    timeout_s: float = 900.0
    max_attempts: int = 2
    # Seconds to wait before attempt n + 1 is ``retry_backoff_s * n``.
    retry_backoff_s: float = 30.0
    # Shared pacing of Claude calls across processes and nodes (``CallGate``); ``None`` disables it. The latest
    # subscription usage reported by Claude Code is also written there (``rate_limit.json``).
    gate_dir: Path | None = None
    max_concurrent: int = 0
    min_interval_s: float = 0.0


class CallGate:
    """Limits concurrent calls and spaces call starts across every process that shares ``directory``.

    Slots and the start lock are files created with ``O_EXCL``, which is atomic on a shared file
    system, so the gate holds across nodes. A slot or lock older than ``stale_s`` belongs to a process that died
    and is removed.
    """

    def __init__(self, directory: Path, max_concurrent: int, min_interval_s: float, stale_s: float) -> None:
        self.directory = directory
        self.max_concurrent = max_concurrent
        self.min_interval_s = min_interval_s
        self.stale_s = stale_s
        directory.mkdir(parents=True, exist_ok=True)
        self._owner = f"{socket.gethostname()} {os.getpid()}"

    def _try_create(self, path: Path) -> bool:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > self.stale_s:
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
            return False
        with os.fdopen(fd, "w") as handle:
            handle.write(self._owner)
        return True

    def _acquire(self, paths: Sequence[Path], poll_s: tuple[float, float]) -> Path:
        while True:
            for path in random.sample(list(paths), len(paths)):
                if self._try_create(path):
                    return path
            time.sleep(random.uniform(*poll_s))

    @contextmanager
    def slot(self) -> Iterator[float]:
        """Hold one call slot; yields the seconds spent waiting for it and for the start spacing."""
        start = time.monotonic()
        slot = None
        if self.max_concurrent > 0:
            slots = [self.directory / f"slot{index}.lock" for index in range(self.max_concurrent)]
            slot = self._acquire(slots, poll_s=(0.5, 1.5))  # slots are held for a whole call
        try:
            if self.min_interval_s > 0:
                lock = self._acquire([self.directory / "start.lock"], poll_s=(0.05, 0.2))  # held at most one interval
                try:
                    last_file = self.directory / "last_start"
                    try:
                        last = float(last_file.read_text())
                    except (FileNotFoundError, ValueError):
                        last = 0.0
                    time.sleep(max(0.0, last + self.min_interval_s - time.time()))
                    last_file.write_text(f"{time.time():.3f}")
                finally:
                    lock.unlink(missing_ok=True)
            yield time.monotonic() - start
        finally:
            if slot is not None:
                slot.unlink(missing_ok=True)


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data))
    os.replace(temporary, path)


# Flags that strip Claude Code's coding-agent context. ``--system-prompt`` replaces the default system prompt,
# ``--tools ""`` leaves only the built-in ``StructuredOutput`` tool that ``--json-schema`` adds, and safe mode
# with no setting sources drops CLAUDE.md, memories, skills, plugins, hooks and MCP servers. Claude Code still
# adds a short environment block (working directory, platform, date) and the account e-mail; ``--bare`` would
# remove them but accepts only an API key, not the subscription login.
CLAUDE_LEAN_ARGS = ("--tools", "", "--safe-mode", "--setting-sources", "", "--strict-mcp-config")

_IMAGE_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def default_claude_bin() -> str:
    """The Claude Code executable as an absolute path, so it still resolves when ``PATH`` is not inherited (for
    example in a container).

    ``POLICY_HARNESS_CLAUDE_BIN`` overrides the search.
    """
    override = os.environ.get("POLICY_HARNESS_CLAUDE_BIN")
    if override:
        return override
    found = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")
    return str(Path(found).resolve()) if Path(found).exists() else "claude"


def claude_user_message(text: str, images: Sequence[Path]) -> str:
    """One ``--input-format stream-json`` user message: the images as base64 blocks, then the prompt."""
    content: list[dict[str, Any]] = []
    for image in images:
        media_type = _IMAGE_MEDIA_TYPES.get(image.suffix.lower())
        if media_type is None:
            raise PolicyModelError(f"unsupported image type: {image}")
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
    content.append({"type": "text", "text": text})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def parse_claude_events(stdout: str) -> dict[str, Any] | None:
    """The ``result`` event of ``claude -p --output-format stream-json`` output, if any.

    The last ``rate_limit_event``'s ``rate_limit_info`` (subscription usage per window) is attached to it as
    ``rate_limit``.
    """
    result = None
    rate_limit = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            result = event
        elif event.get("type") == "rate_limit_event":
            rate_limit = event.get("rate_limit_info")
    if result is not None and rate_limit is not None:
        result["rate_limit"] = rate_limit
    return result


@contextmanager
def _no_wait() -> Iterator[float]:
    yield 0.0


class ClaudePolicyModel(_ThreadedModel):
    """Runs one Claude Code session per ``start_episode`` call (``claude -p``, then ``--resume``) with a JSON schema.

    Claude Code uses the user's existing login, as any concurrent session does; sessions are stored under the
    user's Claude configuration directory, keyed by the harness working directory.
    """

    def __init__(self, config: ClaudeConfig) -> None:
        super().__init__()
        self.config = config
        config.workdir.mkdir(parents=True, exist_ok=True)
        self._gate = (
            CallGate(config.gate_dir, config.max_concurrent, config.min_interval_s, stale_s=config.timeout_s + 120)
            if config.gate_dir is not None
            else None
        )

    def build_command(self, schema: dict[str, Any]) -> list[str]:
        if self._developer_instructions is None:
            raise PolicyModelError("start_episode must be called before ask")
        config = self.config
        command = [
            config.claude_bin,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            config.model,
            "--effort",
            config.effort,
            *CLAUDE_LEAN_ARGS,
            "--json-schema",
            json.dumps(schema),
            # The system prompt is not stored with the session, so every call passes it again.
            "--system-prompt",
            LEAN_BASE_INSTRUCTIONS + "\n" + self._developer_instructions,
        ]
        if self._session_id is not None:
            command += ["--resume", self._session_id]
        return command

    def ask(self, prompt: str, images: Sequence[Path], schema: dict[str, Any]) -> PolicyReply:
        command = self.build_command(schema)
        message = claude_user_message(prompt, images)
        # Drop the variables of a surrounding Claude Code session, so the child starts as its own session.
        env = {key: value for key, value in os.environ.items() if not key.startswith(("CLAUDECODE", "CLAUDE_CODE_"))}
        env["DISABLE_AUTOUPDATER"] = "1"

        failures = []
        for attempt in range(1, self.config.max_attempts + 1):
            if attempt > 1:
                time.sleep(self.config.retry_backoff_s * (attempt - 1))
            with self._gate.slot() if self._gate else _no_wait() as gate_wait_s:
                start = time.monotonic()
                try:
                    result = subprocess.run(
                        command,
                        input=message,
                        capture_output=True,
                        text=True,
                        env=env,
                        cwd=self.config.workdir,
                        timeout=self.config.timeout_s,
                    )
                except subprocess.TimeoutExpired:
                    failures.append(f"attempt {attempt}: timed out after {self.config.timeout_s:.0f} s")
                    continue
                latency = time.monotonic() - start
            event = parse_claude_events(result.stdout)
            if event and event.get("rate_limit") and self.config.gate_dir is not None:
                write_json_atomic(
                    self.config.gate_dir / "rate_limit.json", {"observed": time.time(), **event["rate_limit"]}
                )
            if result.returncode != 0 or event is None or event.get("is_error"):
                detail = json.dumps({k: event.get(k) for k in ("subtype", "result", "errors")}) if event else ""
                failures.append(f"attempt {attempt}: exit {result.returncode}; {detail} {result.stderr[-800:]}")
                continue
            if self._session_id is None:
                self._session_id = event.get("session_id")
                if self._session_id is None:
                    raise PolicyModelError("claude did not report a session id")
            payload = event.get("structured_output")
            # ``total_cost_usd`` accumulates over the session.
            usage = {
                **event.get("usage", {}),
                "total_cost_usd": event.get("total_cost_usd"),
                "gate_wait_s": round(gate_wait_s, 3),
                "rate_limit": event.get("rate_limit"),
            }
            if not isinstance(payload, dict):
                # A successful turn without structured output stays in the session; the caller may ask again.
                raw_text = str(event.get("result") or "")
                reply = PolicyReply({}, raw_text, self._session_id, latency, usage)
                raise PolicyOutputError(f"the reply has no structured output: {raw_text[:500]}", reply)
            raw_text = json.dumps(payload)
            return PolicyReply(payload, raw_text, self._session_id, latency, usage)
        raise PolicyModelError("claude failed: " + " | ".join(failures))
