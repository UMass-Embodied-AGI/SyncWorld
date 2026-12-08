# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Policy backends against stand-in ``codex`` and ``claude`` executables that mimic their JSON output."""

import dataclasses
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest
from policy_harness.llm import (
    CLAUDE_LEAN_ARGS,
    LEAN_DISABLED_FEATURES,
    CallGate,
    ClaudeConfig,
    ClaudePolicyModel,
    CodexConfig,
    CodexPolicyModel,
    PolicyModelError,
    PolicyOutputError,
    parse_codex_events,
)

FAKE_CODEX = r"""#!PYTHON
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
log = Path(os.environ["FAKE_CODEX_LOG"])
calls = json.loads(log.read_text()) if log.exists() else []
calls.append({"args": args, "stdin": sys.stdin.read(), "codex_home": os.environ.get("CODEX_HOME")})
log.write_text(json.dumps(calls))
mode = os.environ.get("FAKE_CODEX_MODE", "ok")
if mode == "fail":
    print(json.dumps({"type": "turn.failed", "error": {"message": "rate limited"}}))
    sys.exit(1)
output = Path(args[args.index("-o") + 1])
text = "not json" if mode == "garbage" else json.dumps({"decision": "execute", "turn": len(calls)})
output.write_text(text)
if args[1] != "resume":
    print(json.dumps({"type": "thread.started", "thread_id": "thread-123"}))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": text}}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10}}))
"""


@pytest.fixture
def codex(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(FAKE_CODEX.replace("PYTHON", sys.executable))
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    auth = tmp_path / "user_codex" / "auth.json"
    auth.parent.mkdir()
    auth.write_text("{}")
    monkeypatch.setenv("FAKE_CODEX_LOG", str(tmp_path / "calls.json"))
    config = CodexConfig(
        workdir=tmp_path / "work", codex_home=tmp_path / "home", codex_bin=str(binary), auth_source=auth, max_attempts=2
    )
    return CodexPolicyModel(config), tmp_path / "calls.json"


def test_first_turn_execs_and_later_turns_resume(codex, tmp_path):
    model, log = codex
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    model.start_episode("You are a robot policy.")
    first = model.ask("turn one", [image], {"type": "object"})
    second = model.ask("turn two", [], {"type": "object"})
    calls = json.loads(log.read_text())
    assert first.session_id == second.session_id == "thread-123"
    assert first.payload == {"decision": "execute", "turn": 1} and second.payload["turn"] == 2
    exec_args, resume_args = calls[0]["args"], calls[1]["args"]
    assert exec_args[:2] == ["exec", "--skip-git-repo-check"] and exec_args[-2:] == ["-i", str(image)]
    assert 'developer_instructions="You are a robot policy."' in exec_args
    assert ["-s", "read-only"] == exec_args[exec_args.index("-s") : exec_args.index("-s") + 2]
    assert resume_args[:3] == ["exec", "resume", "thread-123"]
    assert not any(arg.startswith("developer_instructions") for arg in resume_args)
    assert calls[0]["stdin"] == "turn one" and calls[1]["stdin"] == "turn two"
    assert calls[0]["codex_home"] == str(tmp_path / "home")
    link = tmp_path / "home" / "auth.json"
    assert link.is_symlink() and link.resolve() == (tmp_path / "user_codex" / "auth.json").resolve()
    assert stat.S_IMODE(os.stat(tmp_path / "home").st_mode) == 0o700


def test_new_episode_starts_a_new_thread(codex):
    model, log = codex
    model.start_episode("a")
    model.ask("x", [], {})
    model.start_episode("b")
    model.ask("y", [], {})
    calls = json.loads(log.read_text())
    assert calls[1]["args"][1] != "resume"


def test_failures_are_retried_then_raised(codex, monkeypatch):
    model, log = codex
    monkeypatch.setenv("FAKE_CODEX_MODE", "fail")
    model.start_episode("a")
    with pytest.raises(PolicyModelError, match="rate limited"):
        model.ask("x", [], {})
    assert len(json.loads(log.read_text())) == 2


def test_non_json_reply_is_an_output_error_that_stays_in_the_thread(codex, monkeypatch):
    model, log = codex
    monkeypatch.setenv("FAKE_CODEX_MODE", "garbage")
    model.start_episode("a")
    with pytest.raises(PolicyOutputError, match="not JSON") as raised:
        model.ask("x", [], {})
    assert raised.value.reply.raw_text == "not json" and raised.value.reply.session_id == "thread-123"
    monkeypatch.setenv("FAKE_CODEX_MODE", "ok")
    assert model.ask("y", [], {}).payload["turn"] == 2
    calls = json.loads(log.read_text())
    assert len(calls) == 2 and calls[1]["args"][1] == "resume"  # one call each: the error is not a backend retry


def test_replaced_auth_link_is_refused(codex, tmp_path):
    model, _ = codex
    link = tmp_path / "home" / "auth.json"
    link.unlink()
    link.write_text("{}")
    model.start_episode("a")
    with pytest.raises(PolicyModelError, match="no longer a symbolic link"):
        model.ask("x", [], {})


def test_parse_events_ignores_noise():
    stdout = "WARNING: x\n" + "\n".join(
        json.dumps(e)
        for e in [
            {"type": "thread.started", "thread_id": "t"},
            {"type": "item.completed", "item": {"type": "reasoning", "text": "hmm"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
            {"type": "turn.completed", "usage": {"output_tokens": 3}},
        ]
    )
    assert parse_codex_events(stdout) == ("t", "{}", {"output_tokens": 3}, [])


def test_prepare_rejects_missing_credentials(tmp_path):
    with pytest.raises(PolicyModelError, match="credentials not found"):
        CodexPolicyModel(
            CodexConfig(workdir=tmp_path / "w", codex_home=tmp_path / "h", auth_source=tmp_path / "missing.json")
        )


def test_images_are_not_swallowed_as_prompt(codex, tmp_path):
    model, log = codex
    images = [tmp_path / "a.png", tmp_path / "b.png"]
    for image in images:
        image.write_bytes(b"png")
    model.start_episode("a")
    model.ask("prompt text", images, {})
    args = json.loads(log.read_text())[0]["args"]
    assert args[-4:] == ["-i", str(images[0]), "-i", str(images[1])]
    assert "prompt text" not in args
    assert Path(args[args.index("--output-schema") + 1]).is_file()


def test_lean_context_overrides_every_call(codex, tmp_path):
    model, log = codex
    model.start_episode("a")
    model.ask("x", [], {})
    model.ask("y", [], {})
    base_file = tmp_path / "home" / "policy_base_instructions.md"
    assert base_file.is_file()
    for call in json.loads(log.read_text()):
        args = call["args"]
        disabled = {args[i + 1] for i, arg in enumerate(args) if arg == "--disable"}
        assert disabled == set(LEAN_DISABLED_FEATURES)
        assert "include_environment_context=false" in args and "skills.include_instructions=false" in args
        assert f"model_instructions_file={json.dumps(str(base_file))}" in args


def test_full_context_passes_no_overrides(codex, tmp_path):
    model, log = codex
    model = CodexPolicyModel(dataclasses.replace(model.config, lean_context=False))
    model.start_episode("a")
    model.ask("x", [], {})
    args = json.loads(log.read_text())[0]["args"]
    assert "--disable" not in args and not any(arg.startswith("model_instructions_file") for arg in args)


def test_service_tier_is_passed_on_every_call_only_when_set(codex):
    model, log = codex
    model.start_episode("a")
    model.ask("x", [], {})
    fast = CodexPolicyModel(dataclasses.replace(model.config, service_tier="fast"))
    fast.start_episode("a")
    fast.ask("x", [], {})
    fast.ask("y", [], {})
    calls = [call["args"] for call in json.loads(log.read_text())]
    assert not any(arg.startswith("service_tier") for arg in calls[0])
    assert all('service_tier="fast"' in args for args in calls[1:])
    assert calls[2][1] == "resume"


FAKE_CLAUDE = r"""#!PYTHON
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
log = Path(os.environ["FAKE_CLAUDE_LOG"])
calls = json.loads(log.read_text()) if log.exists() else []
message = json.loads(sys.stdin.read())
inherited = sorted(k for k in os.environ if k.startswith("CLAUDECODE"))
calls.append({"args": args, "message": message, "inherited": inherited})
log.write_text(json.dumps(calls))
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
session = args[args.index("--resume") + 1] if "--resume" in args else f"session-{len(calls)}"
print(json.dumps({"type": "system", "subtype": "init", "session_id": session}))
if mode == "fail":
    print(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "overloaded"}))
    sys.exit(1)
output = None if mode == "no_output" else {"decision": "execute", "turn": len(calls)}
rate = {"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.25, "resetsAt": 1}}}
print(json.dumps({"type": "rate_limit_event", "rate_limit_info": rate}))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "session_id": session,
                  "structured_output": output, "usage": {"input_tokens": 10}, "total_cost_usd": 0.01}))
"""


@pytest.fixture
def claude(tmp_path, monkeypatch):
    binary = tmp_path / "claude"
    binary.write_text(FAKE_CLAUDE.replace("PYTHON", sys.executable))
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "claude_calls.json"))
    monkeypatch.setenv("CLAUDECODE", "1")
    config = ClaudeConfig(
        workdir=tmp_path / "work", claude_bin=str(binary), model="claude-sonnet-5-5", effort="high", retry_backoff_s=0
    )
    return ClaudePolicyModel(config), tmp_path / "claude_calls.json"


def test_claude_first_turn_starts_a_session_and_later_turns_resume(claude, tmp_path):
    model, log = claude
    image = tmp_path / "frame.png"
    image.write_bytes(b"png")
    model.start_episode("You are a robot policy.")
    first = model.ask("turn one", [image], {"type": "object"})
    second = model.ask("turn two", [], {"type": "object"})
    calls = json.loads(log.read_text())
    assert first.session_id == second.session_id == "session-1"
    assert first.payload == {"decision": "execute", "turn": 1} and second.payload["turn"] == 2
    assert first.usage["total_cost_usd"] == 0.01
    first_args, second_args = calls[0]["args"], calls[1]["args"]
    assert "--resume" not in first_args and second_args[-2:] == ["--resume", "session-1"]
    for args in (first_args, second_args):
        assert args[0] == "-p" and args[args.index("--model") + 1] == "claude-sonnet-5-5"
        assert args[args.index("--effort") + 1] == "high"
        assert json.loads(args[args.index("--json-schema") + 1]) == {"type": "object"}
        assert args[args.index("--system-prompt") + 1].endswith("You are a robot policy.")
        start = args.index("--tools")
        assert tuple(args[start : start + len(CLAUDE_LEAN_ARGS)]) == CLAUDE_LEAN_ARGS
    content = calls[0]["message"]["message"]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/png"
    assert content[0]["source"]["data"] == "cG5n" and content[-1] == {"type": "text", "text": "turn one"}
    assert calls[1]["message"]["message"]["content"] == [{"type": "text", "text": "turn two"}]
    assert calls[0]["inherited"] == []


def test_claude_new_episode_starts_a_new_session(claude):
    model, log = claude
    model.start_episode("a")
    model.ask("x", [], {})
    model.start_episode("b")
    model.ask("y", [], {})
    calls = json.loads(log.read_text())
    assert "--resume" not in calls[1]["args"]


def test_claude_failures_are_retried_then_raised(claude, monkeypatch):
    model, log = claude
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "fail")
    model.start_episode("a")
    with pytest.raises(PolicyModelError, match="claude failed"):
        model.ask("x", [], {})
    assert len(json.loads(log.read_text())) == 2


def test_claude_reply_without_structured_output_is_an_output_error(claude, monkeypatch):
    model, log = claude
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "no_output")
    model.start_episode("a")
    with pytest.raises(PolicyOutputError, match="no structured output") as raised:
        model.ask("x", [], {})
    assert raised.value.reply.session_id == "session-1"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ok")
    model.ask("y", [], {})
    calls = json.loads(log.read_text())
    assert len(calls) == 2 and calls[1]["args"][-2:] == ["--resume", "session-1"]


def test_claude_records_usage_and_rate_limits_in_the_gate(claude, tmp_path):
    model, _ = claude
    gate = tmp_path / "gate"
    model = ClaudePolicyModel(dataclasses.replace(model.config, gate_dir=gate, max_concurrent=1, min_interval_s=0.01))
    model.start_episode("a")
    reply = model.ask("x", [], {})
    assert reply.usage["rate_limit"]["unifiedWindows"]["five_hour"]["utilization"] == 0.25
    assert reply.usage["gate_wait_s"] >= 0
    recorded = json.loads((gate / "rate_limit.json").read_text())
    assert recorded["status"] == "allowed" and recorded["observed"] > 0
    assert not list(gate.glob("*.lock"))  # slots are released


def test_claude_retries_back_off(claude, monkeypatch):
    model, _ = claude
    model = ClaudePolicyModel(dataclasses.replace(model.config, retry_backoff_s=7.0))
    sleeps = []
    monkeypatch.setattr("policy_harness.llm.time.sleep", sleeps.append)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "fail")
    model.start_episode("a")
    with pytest.raises(PolicyModelError):
        model.ask("x", [], {})
    assert [s for s in sleeps if s >= 1.0] == [7.0]  # subprocess waits poll with millisecond sleeps


def test_call_gate_limits_concurrency_and_spaces_starts(tmp_path):
    import threading

    gate = CallGate(tmp_path / "gate", max_concurrent=2, min_interval_s=0.05, stale_s=60)
    lock = threading.Lock()
    active, peak, starts = [0], [0], []

    def call():
        with gate.slot():
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                starts.append(time.monotonic())
            time.sleep(0.6)
            with lock:
                active[0] -= 1

    threads = [threading.Thread(target=call) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    starts.sort()
    assert peak[0] == 2
    assert all(later - earlier >= 0.045 for earlier, later in zip(starts, starts[1:], strict=False))
    assert not list((tmp_path / "gate").glob("*.lock"))


def test_call_gate_removes_stale_slots(tmp_path):
    gate = CallGate(tmp_path / "gate", max_concurrent=1, min_interval_s=0, stale_s=10)
    stale = tmp_path / "gate" / "slot0.lock"
    stale.write_text("dead 1")
    os.utime(stale, (time.time() - 60, time.time() - 60))
    with gate.slot():
        assert stale.read_text() != "dead 1"
