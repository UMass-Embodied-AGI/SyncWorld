# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json

import numpy as np
import pytest
from policy_harness import astra
from policy_harness.astra import AstraAgent, AstraConfig, Observation, RowFormatError, StepHistory, parse_rows
from policy_harness.geometry import quat_from_rotvec_wxyz, quat_mul_wxyz, rotvec_from_quat_wxyz
from policy_harness.imagination import Imagination, ImaginationError
from policy_harness.llm import PolicyReply

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]

CAMERAS = astra.CAMERAS
DOWN = [0.7071068, 0.0, 0.7071068, 0.0]  # gripper pointing down
START = np.array([0.4, 0.0, 0.3])


def row(x=0.4, y=0.0, z=0.3, quat=DOWN, gripper=0):
    return [x, y, z, *quat, gripper]


def rows(n=4, dx=0.005, gripper=0):
    return [row(x=0.4 + dx * (k + 1), gripper=gripper) for k in range(n)]


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.threads = 0
        self.developer = None

    def start_episode(self, developer_instructions):
        self.threads += 1
        self.developer = developer_instructions

    def ask(self, prompt, images, schema):
        self.calls.append({"prompt": prompt, "images": list(images), "schema": schema, "thread": self.threads})
        payload = self.replies.pop(0)
        return PolicyReply(payload, json.dumps(payload), f"thread{self.threads}", 0.1, {})

    def end_episode(self):
        pass


class FrameImaginer:
    """Returns one distinct frame per imagined row (the row index in every pixel)."""

    source = "fake"

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def imagine(self, actions, *, context_frames, candidate_key):
        self.calls.append((np.asarray(actions).copy(), candidate_key))
        if self.fail:
            raise ImaginationError("server down")
        frames = {camera: [np.full((216, 384, 3), k, np.uint8) for k in range(len(actions))] for camera in CAMERAS}
        return Imagination(frames, self.source, {})


def history(step=20):
    h = StepHistory(CAMERAS)
    for s in range(step + 1):
        h.record(s, {c: np.full((720, 1280, 3), s, np.uint8) for c in CAMERAS},
                 {"ee_pos": START, "ee_quat": np.array(DOWN), "gripper_pos": np.array([0.0]),
                  "arm_joint_pos": np.zeros(7), "eef_pos": START, "eef_quat": np.array(DOWN)})
    return h


def observation(step=20):
    h = history(step)
    return Observation(
        images={c: np.zeros((720, 1280, 3), np.uint8) for c in CAMERAS}, step=step,
        ee_position_m=START, ee_quat_wxyz=np.array(DOWN), history=h.sample(),
    )


def make_agent(tmp_path, replies, imaginer=None, **config):
    model = ScriptedModel(replies)
    agent = AstraAgent(model=model, imaginer=imaginer, config=AstraConfig(**config), cameras=CAMERAS,
                       trace_root=tmp_path)
    agent.start_episode("Put the cube in the bowl", "ep")
    return agent, model


def events(tmp_path):
    return [json.loads(line) for line in (tmp_path / "ep" / "trace.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- rows


def test_rows_pass_through_within_limits():
    out, clipped = parse_rows(rows(5), START, DOWN, AstraConfig())
    assert out.shape == (5, 8) and out.dtype == np.float32 and clipped == 0
    np.testing.assert_allclose(out[:, 0], [0.405, 0.41, 0.415, 0.42, 0.425], atol=1e-6)
    np.testing.assert_allclose(out[:, 3:7], np.tile(DOWN, (5, 1)), atol=1e-6)


@pytest.mark.parametrize("count", [0, 2, 16])
def test_row_count_is_checked(count):
    with pytest.raises(RowFormatError):
        parse_rows(rows(count) if count else [], START, DOWN, AstraConfig())


def test_bad_rows_are_rejected():
    for payload in ([row()[:7]] * 3, [row()[:7] + ["open"]] * 3, [row(quat=[0, 0, 0, 0])] * 3, "x", None):
        with pytest.raises(RowFormatError):
            parse_rows(payload, START, DOWN, AstraConfig())


def test_translation_is_limited_sequentially_from_the_measured_pose():
    out, clipped = parse_rows([row(x=0.5)] * 3, START, DOWN, AstraConfig())
    np.testing.assert_allclose(out[:, 0], [0.42, 0.44, 0.46], atol=1e-6)
    assert clipped == 3


def test_rotation_is_limited_and_quaternions_normalised_and_continuous():
    turned = quat_mul_wxyz(quat_from_rotvec_wxyz(np.array([0, 0, 0.5])), np.array(DOWN))
    out, clipped = parse_rows([row(quat=list(-2 * turned))] * 3, START, DOWN, AstraConfig())
    assert clipped == 3
    previous = np.array(DOWN)
    for k, target in enumerate(out[:, 3:7].astype(np.float64)):
        assert abs(np.linalg.norm(target) - 1) < 1e-5 and np.dot(target, previous) > 0
        angle = np.linalg.norm(rotvec_from_quat_wxyz(quat_mul_wxyz(target, np.array(DOWN) * [1, -1, -1, -1])))
        assert angle == pytest.approx(0.1 * (k + 1), abs=1e-4)
        previous = target


def test_gripper_threshold():
    out, _ = parse_rows([row(gripper=0.49), row(gripper=0.5), row(gripper=1)], START, DOWN, AstraConfig())
    assert out[:, 7].tolist() == [0.0, 1.0, 1.0]


# ---------------------------------------------------------------- prompt, schema, history


def test_prompt_carries_the_report_geometry_and_previews_only_for_preview_arms():
    plain = astra.developer_prompt(AstraConfig())
    assert "GRIPPER GEOMETRY" in plain and "CAMERA CALIBRATION AND TILT" in plain and "PREVIEWS" not in plain
    assert "over_shoulder_right_camera robot_root [0.05,-0.57,0.66]" in plain and "between 3 and 15" in plain
    preview = astra.developer_prompt(AstraConfig(imagination_enabled=True, preview_note="From a world model."))
    assert "PREVIEWS" in preview and "at most 8 per gripper phase" in preview and "From a world model." in preview


def test_schemas():
    assert set(astra.reply_schema(AstraConfig())["properties"]) == {"actions"}
    schema = astra.reply_schema(AstraConfig(imagination_enabled=True))
    assert schema["required"] == ["decision", "candidate_id", "actions"]
    assert schema["properties"]["candidate_id"]["enum"] == ["c1", "c2", "c3", None]


def test_history_samples_t14_t7_t_and_clamps_early_steps():
    late = history(30).sample()
    assert [(e.offset, e.step) for e in late] == [(14, 16), (7, 23), (0, 30)]
    assert late[0].images["wrist_cam"].shape == (216, 384, 3) and late[0].images["wrist_cam"][0, 0, 0] == 16
    early = history(3).sample()
    assert [e.step for e in early] == [0, 0, 3]
    assert set(late[2].proprio) == {"ee_pos", "ee_quat", "eef_pos", "eef_quat", "gripper_pos", "arm_joint_pos"}


# ---------------------------------------------------------------- none arm


def test_none_executes_rows_in_a_new_thread_each_decision(tmp_path):
    agent, model = make_agent(tmp_path, [{"actions": rows(4)}, {"actions": rows(6)}])
    first = agent.act(observation())
    second = agent.act(observation(40))
    assert first.shape == (4, 8) and second.shape == (6, 8)
    assert model.threads == 2 and [c["thread"] for c in model.calls] == [1, 2]
    assert len(model.calls[0]["images"]) == 9
    prompt = model.calls[0]["prompt"]
    assert prompt.startswith("Task: Put the cube in the bowl") and "Observation 1 (t-14)" in prompt
    assert "Observation 3 (t, current)" in prompt and "task_success" not in prompt
    assert agent.stats["executed_without_imagination"] == 2 and agent.stats["rows_executed"] == 10
    commit = [e for e in events(tmp_path) if e["event"] == "commit"][0]
    assert commit["history_steps"] == [6, 13, 20] and commit["steps"] == 4


def test_format_errors_retry_in_the_thread_then_hold(tmp_path):
    agent, model = make_agent(tmp_path, [{"actions": rows(2)}, {"actions": []}, {"nope": 1}])
    out = agent.act(observation())
    assert out.shape == (3, 8) and np.allclose(out[:, :3], START) and (out[:, 7] == 0).all()
    assert agent.stats["format_errors"] == 3 and agent.stats["fallback_holds"] == 1
    assert {c["thread"] for c in model.calls} == {1}


# ---------------------------------------------------------------- preview arms


def preview_reply(decision, actions=(), candidate_id=None):
    return {"decision": decision, "candidate_id": candidate_id, "actions": list(actions)}


def test_preview_then_execute_the_candidate(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(tmp_path, [preview_reply("imagine", rows(5)), preview_reply("execute", [], "c1")],
                              imaginer=imaginer, imagination_enabled=True)
    out = agent.act(observation())
    assert out.shape == (5, 8) and agent.committed_candidate == "d001/c1"
    assert len(imaginer.calls[0][0]) == 5  # the oracle rolls out the rows exactly
    review = model.calls[1]
    assert len(review["images"]) == 6 and "after row 3" in review["prompt"] and "after the last row" in review["prompt"]
    assert review["thread"] == 1  # the review stays in the decision's thread
    assert agent.stats["executed_latest_candidate"] == 1 and agent.stats["imaginations"] == 1


def test_world_model_previews_are_padded_to_a_round_and_padding_is_not_shown(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(tmp_path, [preview_reply("imagine", rows(7)), preview_reply("execute", [], "c1")],
                              imaginer=imaginer, imagination_enabled=True, imagine_block=16)
    out = agent.act(observation())
    assert len(imaginer.calls[0][0]) == 16 and np.allclose(imaginer.calls[0][0][7:], imaginer.calls[0][0][6])
    assert out.shape == (7, 8)
    shown = [e for e in events(tmp_path) if e["event"] == "imagination"][0]["shown_steps"]
    assert shown == [4, 7]
    block = AstraConfig(imagine_block=16)
    assert [astra.padded_steps(block, n) for n in (14, 16, 17)] == [16, 16, 32]
    assert astra.padded_steps(AstraConfig(), 14) == 14  # the oracle rolls out the rows exactly


def test_a_revision_must_be_previewed_while_previews_remain(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(
        tmp_path,
        [preview_reply("imagine", rows(4)), preview_reply("execute", rows(4, dx=0.01)),
         preview_reply("imagine", rows(4, dx=0.01)), preview_reply("execute", [], "c2")],
        imaginer=imaginer, imagination_enabled=True)
    out = agent.act(observation())
    assert agent.stats["format_errors"] == 1 and agent.committed_candidate == "d001/c2"
    np.testing.assert_allclose(out[:, 0], [0.41, 0.42, 0.43, 0.44], atol=1e-6)


def test_exhausted_previews_allow_new_actions_and_budget_resets(tmp_path):
    imaginer = FrameImaginer()
    replies = [preview_reply("imagine", rows(3))] * 3 + [preview_reply("imagine", rows(3)), preview_reply("execute", rows(4))]
    replies += [preview_reply("imagine", rows(3)), preview_reply("execute", [], "c1")]
    agent, model = make_agent(tmp_path, replies, imaginer=imaginer, imagination_enabled=True)
    out = agent.act(observation())
    assert out.shape == (4, 8) and agent.stats["executed_new_plan_after_previews"] == 1
    assert agent.stats["format_errors"] == 1  # the fourth imagine is refused
    assert "No previews remain" in model.calls[3]["prompt"] or "No previews remain" in model.calls[2]["prompt"]
    agent.act(observation(40))
    assert agent.committed_candidate == "d002/c1" and model.threads == 2


def test_phase_budget_counts_until_the_gripper_changes(tmp_path):
    imaginer = FrameImaginer()
    replies = [preview_reply("imagine", rows(3)), preview_reply("execute", [], "c1"),
               preview_reply("imagine", rows(3)), preview_reply("execute", [], "c1"),
               preview_reply("execute", rows(3)),  # phase budget (2) used up: execute directly
               preview_reply("execute", rows(3, gripper=1)),  # closing starts a new phase
               preview_reply("imagine", rows(3, gripper=1)), preview_reply("execute", [], "c1")]
    agent, model = make_agent(tmp_path, replies, imaginer=imaginer, imagination_enabled=True,
                              max_imaginations_per_phase=2)
    for k in range(5):
        agent.act(observation(20 + 10 * k))
    assert agent.stats["imaginations"] == 3 and agent.stats["format_errors"] == 0
    assert "Reply with the next actions." in model.calls[4]["prompt"]


def test_a_failed_preview_lets_the_policy_execute(tmp_path):
    agent, model = make_agent(tmp_path, [preview_reply("imagine", rows(3)), preview_reply("execute", rows(5))],
                              imaginer=FrameImaginer(fail=True), imagination_enabled=True)
    out = agent.act(observation())
    assert out.shape == (5, 8) and agent.stats["imagination_failures"] == 1 and agent.stats["imaginations"] == 0


def closing_rows(n=7, close_at=3):
    return [row(x=0.4 + 0.005 * (k + 1), gripper=int(k >= close_at)) for k in range(n)]


def test_budget_note_tells_the_policy_how_many_previews_remain(tmp_path):
    replies = [preview_reply("imagine", rows(3)), preview_reply("execute", [], "c1"),
               preview_reply("imagine", rows(3)), preview_reply("execute", [], "c1"),
               preview_reply("execute", rows(3))]
    agent, model = make_agent(tmp_path, replies, imaginer=FrameImaginer(), imagination_enabled=True,
                              max_imaginations_per_phase=2, preview_budget_in_prompt=True)
    for k in range(3):
        agent.act(observation(20 + 10 * k))
    opening = [c["prompt"].splitlines()[-1] for c in model.calls if c["prompt"].startswith("Task:")]
    assert opening[0].endswith("Previews left: 2 in this decision, 2 in this gripper phase.")
    assert opening[1].endswith("Previews left: 1 in this decision, 1 in this gripper phase.")
    assert opening[2].startswith("No previews are left in this gripper phase (at most 2 per phase")
    assert agent.stats["format_errors"] == 0


def test_budget_note_is_off_by_default_and_never_reaches_the_none_arm(tmp_path):
    agent, model = make_agent(tmp_path, [{"actions": rows(4)}], preview_budget_in_prompt=True)
    agent.act(observation())
    assert model.calls[0]["prompt"].splitlines()[-1] == "Reply with the next actions."
    agent, model = make_agent(tmp_path, [preview_reply("execute", rows(3))], imaginer=FrameImaginer(),
                              imagination_enabled=True)
    agent.act(observation())
    assert model.calls[0]["prompt"].splitlines()[-1] == ("Preview a chunk first (decision imagine) or execute actions "
                                                          "directly (decision execute).")


def prefix_reply(decision, actions=(), candidate_id=None, execute_steps=None):
    return {"decision": decision, "candidate_id": candidate_id, "execute_steps": execute_steps,
            "actions": list(actions)}


def test_preview_rows_previews_16_rows_and_executes_a_prefix(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(
        tmp_path,
        [prefix_reply("imagine", closing_rows(15, close_at=6)),  # a preview must hold exactly 16 rows
         prefix_reply("imagine", closing_rows(16, close_at=6)),
         prefix_reply("execute", [], "c1"),  # execute_steps missing
         prefix_reply("execute", [], "c1", 16),  # more than 15
         prefix_reply("execute", [], "c1", 10)],
        imaginer=imaginer, imagination_enabled=True, preview_rows=16)
    out = agent.act(observation())
    assert out.shape == (10, 8) and (out[6:, 7] == 1).all() and (out[:6, 7] == 0).all()
    assert agent.committed_candidate == "d001/c1" and agent.committed_prefix_steps == 10
    assert agent.stats["format_errors"] == 3 and agent.stats["prefix_executions"] == 1
    assert len(imaginer.calls[0][0]) == 16  # the oracle rolls out all 16 rows
    review = model.calls[2]["prompt"]
    for k, step in enumerate((4, 8, 12)):
        assert f"images {3 * k + 1}-{3 * k + 3}: predicted left shoulder, right shoulder, wrist after row {step}." in review
    assert "images 10-12: predicted left shoulder, right shoulder, wrist after the last row." in review
    assert "execute_steps" in review and len(model.calls[2]["images"]) == 12
    errors = [c["prompt"] for c in model.calls if c["prompt"].startswith("Your last reply")]
    assert "exactly 16 rows" in errors[0] and "execute_steps must be a whole number from 3 to 15" in errors[1]
    commit = [e for e in events(tmp_path) if e["event"] == "commit"][0]
    assert commit["steps"] == 10 and commit["previewed_rows"] == 16
    assert [e["shown_steps"] for e in events(tmp_path) if e["event"] == "imagination"] == [[4, 8, 12, 16]]


def test_preview_rows_direct_execution_and_prompt(tmp_path):
    agent, model = make_agent(tmp_path, [prefix_reply("execute", rows(5))], imaginer=FrameImaginer(),
                              imagination_enabled=True, preview_rows=16)
    out = agent.act(observation())
    assert out.shape == (5, 8) and agent.committed_prefix_steps is None
    assert "exactly 16 rows of actions (the one exception to the 3-15 rows above)" in model.developer
    assert "after rows 4, 8, 12 and 16" in model.developer and "execute_steps" in model.developer
    schema = model.calls[0]["schema"]
    assert schema["required"] == ["decision", "candidate_id", "execute_steps", "actions"]
    assert "execute_steps" not in astra.reply_schema(AstraConfig(imagination_enabled=True))["properties"]


def test_preview_rows_world_model_needs_no_padding(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(tmp_path, [prefix_reply("imagine", rows(16)), prefix_reply("execute", [], "c1", 15)],
                              imaginer=imaginer, imagination_enabled=True, imagine_block=16, preview_rows=16)
    out = agent.act(observation())
    assert len(imaginer.calls[0][0]) == 16 and out.shape == (15, 8)


def test_alignment_mode_renders_and_shows_only_the_approach(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(
        tmp_path,
        [prefix_reply("imagine", closing_rows(16, close_at=0)),  # closes at the first row: nothing to preview
         prefix_reply("imagine", closing_rows(16, close_at=6)),
         prefix_reply("execute", [], "c1", 15)],
        imaginer=imaginer, imagination_enabled=True, imagine_block=16, preview_rows=16, preview_until_change=True,
        preview_max_side=512)
    out = agent.act(observation())
    assert out.shape == (15, 8) and (out[6:, 7] == 1).all()  # the closing and the lift execute with the chunk
    imagined = imaginer.calls[0][0]
    assert len(imagined) == 16 and (imagined[:, 7] == 0).all() and np.allclose(imagined[6:], imagined[5])
    event = [e for e in events(tmp_path) if e["event"] == "imagination"][0]
    assert event["shown_steps"] == [4, 6] and event["until_change_row"] == 7 and event["imagined_steps"] == 16
    review = model.calls[2]["prompt"]
    assert "images 4-6: predicted left shoulder, right shoulder, wrist after row 6, the last row before the gripper " \
           "closes (the closing and the rows after it are not shown)." in review
    assert "changes at the first row" in model.calls[1]["prompt"] and agent.stats["format_errors"] == 1
    assert "as you mean to execute them" in model.developer
    assert "but only up to the last row before the chunk closes the gripper" in model.developer
    assert "Preview only chunks that close or open the gripper" in model.developer


def test_alignment_mode_refuses_previews_without_a_gripper_change(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(tmp_path, [prefix_reply("imagine", rows(16)), prefix_reply("execute", rows(8))],
                              imaginer=imaginer, imagination_enabled=True, imagine_block=16, preview_rows=16,
                              preview_until_change=True)
    out = agent.act(observation())
    assert out.shape == (8, 8) and not imaginer.calls and agent.stats["format_errors"] == 1
    assert "only chunks that close or open the gripper can be previewed" in model.calls[1]["prompt"]


def test_alignment_mode_regrasp_is_cut_at_the_closing(tmp_path):
    imaginer = FrameImaginer()
    regrasp = [row(x=0.4 + 0.005 * (k + 1), gripper=int(k >= 8)) for k in range(16)]  # opens at row 1, closes at row 9
    agent, model = make_agent(
        tmp_path,
        [prefix_reply("execute", rows(3, gripper=1)),  # closes at its first row: executed directly
         prefix_reply("imagine", regrasp), prefix_reply("execute", [], "c1", 12)],
        imaginer=imaginer, imagination_enabled=True, imagine_block=16, preview_rows=16, preview_until_change=True)
    agent.act(observation())
    agent.act(observation(40))
    imagined = imaginer.calls[0][0]
    assert (imagined[:, 7] == 0).all() and np.allclose(imagined[8:], imagined[7])
    event = [e for e in events(tmp_path) if e["event"] == "imagination"][0]
    assert event["shown_steps"] == [4, 8] and event["until_change_row"] == 9
    assert "after row 8, the last row before the gripper closes" in model.calls[2]["prompt"]


def test_alignment_mode_unpreviewable_chunks_run_while_previews_remain_and_reposition_rule(tmp_path):
    imaginer = FrameImaginer()
    close_now = rows(4, gripper=1)  # closes at its first row: cannot be previewed
    agent, model = make_agent(
        tmp_path,
        [prefix_reply("imagine", closing_rows(16, close_at=6)), prefix_reply("execute", close_now)],
        imaginer=imaginer, imagination_enabled=True, imagine_block=16, preview_rows=16, preview_until_change=True)
    out = agent.act(observation())  # previews remain, yet the unpreviewable chunk runs
    assert out.shape == (4, 8) and agent.stats["format_errors"] == 0
    agent, model = make_agent(
        tmp_path,
        [prefix_reply("imagine", closing_rows(16, close_at=6)), prefix_reply("execute", close_now),
         prefix_reply("execute", rows(5)),  # rejected every preview: a move without gripper change is allowed
         prefix_reply("imagine", closing_rows(16, close_at=6)), prefix_reply("execute", close_now)],
        imaginer=FrameImaginer(), imagination_enabled=True, imagine_block=16, preview_rows=16,
        preview_until_change=True, reposition_after_rejection=1)
    first = agent.act(observation())
    assert first.shape == (5, 8) and agent.stats["format_errors"] == 1
    assert "neither open nor close the gripper" in model.calls[2]["prompt"]
    second = agent.act(observation(40))  # one rejection decision in a row: the blind closing is allowed now
    assert second.shape == (4, 8) and agent.stats["format_errors"] == 1
    assert "If you reject every previewed chunk of a decision" in model.developer


def test_alignment_note_and_options():
    from argparse import Namespace

    from policy_harness.robolab_bridge.options import check_astra_args

    note = astra.world_model_note_align("512x384")
    assert "shown at 512x384" in note and "Judge a grasp preview by the alignment in its last frame before closing" in note
    base = dict(cameras=list(CAMERAS), astra_wm_alignment=True, astra_preview_rows=16)
    check_astra_args(Namespace(**base, imagination="world_model"))
    with pytest.raises(ValueError, match="--astra-wm-alignment needs"):
        check_astra_args(Namespace(**{**base, "astra_preview_rows": 0}, imagination="world_model"))
    with pytest.raises(ValueError, match="--astra-wm-alignment needs"):
        check_astra_args(Namespace(**base, imagination="oracle"))


def test_gripper_state_line_and_note(tmp_path):
    agent, model = make_agent(tmp_path, [{"actions": closing_rows(5, close_at=2)}, {"actions": rows(3, gripper=1)},
                                         {"actions": rows(3, gripper=1)}], gripper_state_in_prompt=True)
    agent.act(observation(20))
    agent.act(observation(40))
    agent.act(observation(60))
    assert "GRIPPER COMMAND\nEach observation states the gripper command in force" in model.developer
    assert model.developer.index("GRIPPER COMMAND") < model.developer.index("GRIPPER GEOMETRY")
    prompts = [call["prompt"] for call in model.calls]
    assert "Gripper command in force: none executed yet (the gripper starts open).\nReply with the next actions." \
        in prompts[0]
    assert "Gripper command in force: closed, given at control step 22 (18 steps ago)." in prompts[1]
    assert "Gripper command in force: closed, given at control step 22 (38 steps ago)." in prompts[2]
    agent, model = make_agent(tmp_path, [{"actions": rows(3)}, {"actions": rows(3)}], gripper_state_in_prompt=True)
    agent.act(observation(20))
    agent.act(observation(40))
    assert "Gripper command in force: open (unchanged since the start)." in model.calls[1]["prompt"]
    agent, model = make_agent(tmp_path, [{"actions": rows(3)}])  # off by default
    agent.act(observation(20))
    assert "Gripper command" not in model.calls[0]["prompt"] and "GRIPPER COMMAND" not in model.developer


def test_gripper_state_follows_the_executed_prefix_and_previews(tmp_path):
    imaginer = FrameImaginer()
    agent, model = make_agent(
        tmp_path,
        [prefix_reply("imagine", closing_rows(16, close_at=10)),
         prefix_reply("execute", [], "c1", 8),  # executes 8 rows, stopping before the closing at row 11
         prefix_reply("imagine", closing_rows(16, close_at=4)), prefix_reply("execute", [], "c1", 9)],
        imaginer=imaginer, imagination_enabled=True, imagine_block=16, preview_rows=16, gripper_state_in_prompt=True)
    agent.act(observation(20))
    agent.act(observation(30))
    assert "Gripper command in force: open (unchanged since the start)." in model.calls[2]["prompt"]
    assert "GRIPPER COMMAND" in model.developer and agent._gripper_since == 34 and agent._gripper_closed


class FakeZoom:
    def __init__(self):
        self.calls = []

    def crop(self, camera, frame, ee_position_m, ee_quat_wxyz):
        self.calls.append((camera, int(frame[0, 0, 0]), np.asarray(ee_position_m).copy()))
        return None if camera == "wrist_cam" else np.full((384, 384, 3), 200, np.uint8)


def test_alignment_zoom_crops_the_last_frame_before_the_change(tmp_path):
    imaginer, zoom = FrameImaginer(), FakeZoom()
    model = ScriptedModel([prefix_reply("imagine", closing_rows(16, close_at=6)),
                           prefix_reply("execute", [], "c1", 15)])
    agent = AstraAgent(model=model, imaginer=imaginer, cameras=CAMERAS, trace_root=tmp_path, preview_zoom=zoom,
                       config=AstraConfig(imagination_enabled=True, imagine_block=16, preview_rows=16,
                                          preview_until_change=True))
    agent.start_episode("Put the cube in the bowl", "ep")
    agent.act(observation())
    review = model.calls[1]
    assert ("images 4-6: predicted left shoulder, right shoulder, wrist after row 6, the last row before the gripper "
            "closes (the closing and the rows after it are not shown). images 7-8: left shoulder, right shoulder of "
            "that frame, enlarged around the planned fingertip position.") in review["prompt"]
    assert len(review["images"]) == 8
    assert review["images"][6].name.startswith("d001_imag1_s06_over_shoulder_left_camera_zoom")
    assert [(camera, value) for camera, value, _ in zoom.calls] == [(camera, 5) for camera in CAMERAS]
    assert np.allclose(zoom.calls[0][2], closing_rows(16, close_at=6)[5][:3])
    event = [e for e in events(tmp_path) if e["event"] == "imagination"][0]
    assert event["zoom_cameras"] == ["over_shoulder_left_camera", "over_shoulder_right_camera"]
    note = astra.world_model_note_align("384x288", 240)
    assert "(judge this in the enlarged shoulder views)" in note
    assert ("(fy_norm and the optical center are unchanged). The last frame before a gripper change also comes with "
            "both shoulder views enlarged 4 times relative to the preview images: each is a 240x240-pixel square of the "
            "full camera image around the planned fingertip position, shown at 384x384; n pixels in an enlarged view "
            "are n/4 pixels in the preview images, to which the intrinsics above apply. Before contact") in note
    assert "enlarged 3 times" in astra.world_model_note_align("512x384", 240)
    assert astra.world_model_note_align("384x288") == astra.WORLD_MODEL_NOTE_ALIGN.format(size="384x288")


def test_gripper_state_and_zoom_options():
    from argparse import Namespace

    from policy_harness.robolab_bridge.options import check_astra_args

    base = dict(cameras=list(CAMERAS), astra_wm_alignment=True, astra_preview_rows=16,
                max_imaginations_per_decision=2)
    check_astra_args(Namespace(**base, imagination="world_model", astra_preview_zoom=240, astra_gripper_state=True))
    with pytest.raises(ValueError, match="at most 2 previews per decision"):
        check_astra_args(Namespace(**{**base, "max_imaginations_per_decision": 3}, imagination="world_model",
                                   astra_preview_zoom=240))
    check_astra_args(Namespace(cameras=list(CAMERAS), imagination="none", astra_gripper_state=True))
    with pytest.raises(ValueError, match="--astra-preview-zoom needs"):
        check_astra_args(Namespace(**{**base, "astra_wm_alignment": False}, imagination="world_model",
                                   astra_preview_zoom=240))
    with pytest.raises(ValueError, match="between 64 and 720"):
        check_astra_args(Namespace(**base, imagination="world_model", astra_preview_zoom=32))
