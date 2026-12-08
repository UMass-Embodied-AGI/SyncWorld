# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The calibration sweep of a task is fixed: its order, signs and magnitudes follow from the task name alone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tomllib
from policy_harness.robolab_bridge.calibration import sweep_plan, task_seed

TASK_SET = Path(__file__).resolve().parents[2] / "configs" / "s15.toml"

# (axis, signed amount: metres for x / y / z, degrees for pitch / yaw / roll) of every clip task of the shipped
# task set: the sweeps of the clips behind its reference results.
SWEEPS = {
    "BananaThenRubiksCubeTask": [("x", -0.042038148256399344), ("y", -0.049718244954008436),
                                 ("z", -0.032215960385500654), ("pitch", 23.07653801404815),
                                 ("yaw", -22.810693871425382), ("roll", 14.275800296905993)],
    "ClampInRightBinTask": [("z", 0.03096679311188847), ("y", -0.03600413303059403), ("x", -0.031640731769022386),
                            ("pitch", 21.781086980416923), ("yaw", -20.8065102895349), ("roll", 13.443026030769197)],
    "FoodPacking1BoxesTask": [("x", 0.03152394950292821), ("y", 0.03144818405515441), ("z", 0.03158108190220718),
                              ("pitch", -26.069349247335488), ("yaw", 22.715390334227656),
                              ("roll", -13.371824397144458)],
    "PutBowlOnShelfTopTask": [("z", -0.04511273841933739), ("x", 0.03100221770471192), ("y", 0.034890141886055596),
                              ("pitch", -20.609969697452136), ("yaw", -23.925227370193248),
                              ("roll", -15.775056800599293)],
    "MarkerInMugTask": [("y", 0.04470807846610231), ("x", -0.04621276934126656), ("z", 0.03303692886181165),
                        ("pitch", 23.836932237356475), ("yaw", 25.69945713122683), ("roll", 15.735258693815341)],
    "TakeMeasuringSpoonOutTask": [("y", 0.030155736772379493), ("x", -0.04485347889829372),
                                  ("z", -0.04398173309114317), ("pitch", 20.157556642434802),
                                  ("yaw", -21.571755755954506), ("roll", -13.217872403539983)],
    "GrabABagelTask": [("z", 0.038429050572761164), ("y", -0.04891648255147349), ("x", -0.032723958390605455),
                       ("pitch", -22.175220803690674), ("yaw", -23.913046562745045), ("roll", 12.602929241481894)],
    "LargerObjectRaisinBoxInBinTask": [("z", -0.030468114050093375), ("x", 0.034361969659269714),
                                       ("y", 0.04089581543565499), ("pitch", 20.429055143392215),
                                       ("yaw", -24.806249796687744), ("roll", 14.797034183591778)],
    "MustardInLeftBinTask": [("y", -0.03137911555394093), ("z", -0.03211234857757593), ("x", -0.0453866143755909),
                             ("pitch", 29.537818363028798), ("yaw", 20.354330753493937),
                             ("roll", 12.688844353803361)],
    "MustardInRightBinTask": [("x", 0.04084257651566845), ("z", 0.03168697967193934), ("y", 0.04479916269751962),
                              ("pitch", 29.71433408435195), ("yaw", -24.139187987432656),
                              ("roll", 14.541358464392697)],
    "PickUpBluePitcherTask": [("y", 0.045961447690721184), ("z", 0.04979134653624003), ("x", -0.03544606108651819),
                              ("pitch", -29.646384379783193), ("yaw", -23.106191225645485),
                              ("roll", -14.204086382823846)],
    "PickUpGreenObjectTask": [("z", 0.037699145200053345), ("y", 0.03178870027775115), ("x", 0.04647721013182294),
                              ("pitch", -28.260178903613156), ("yaw", -26.127588111630892),
                              ("roll", 15.771527599184562)],
    "WhiteMugInCenterOfTableTask": [("y", -0.04145172387047173), ("z", -0.045813692214330605),
                                    ("x", 0.049726183450687585), ("pitch", 23.164521654752406),
                                    ("yaw", -26.801850952588453), ("roll", 14.909239839833468)],
    "BowlStackingLeftOnRightTask": [("y", -0.03554697291113447), ("z", 0.03819289629055869),
                                    ("x", 0.04247019933799967), ("pitch", -29.846294271993507),
                                    ("yaw", -26.944005730622273), ("roll", 14.938426664789151)],
}


def plan(task: str) -> list[tuple[str, float]]:
    return [(sweep.axis, sweep.amount) for sweep in sweep_plan(np.random.default_rng(task_seed(task)))]


def test_every_clip_task_of_the_task_set_has_its_fixed_sweep():
    tasks = tomllib.loads(TASK_SET.read_text())["task"]
    assert sorted(t["name"] for t in tasks if t.get("calibration") == "clip") == sorted(SWEEPS)
    for task, sweeps in SWEEPS.items():
        assert plan(task) == sweeps, task


def test_the_sweep_depends_on_the_task_name_only():
    assert plan("GrabABagelTask") == plan("GrabABagelTask")
    assert plan("GrabABagelTask") != plan("MarkerInMugTask")
