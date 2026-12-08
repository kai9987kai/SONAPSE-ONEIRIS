import copy
import math

import pytest
import torch

from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.live_arena import LiveArena, TICK_LIMIT
from sonapse_oneiris.session import Session


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return read("models/demo.scx")[0]


def test_paired_matches_separate_controllers(model):
    paired = LiveArena(model, seed=55, depth=3)
    for name in paired.lanes:
        lane = paired.lanes[name]
        assert torch.equal(lane.bank, paired.lanes["reactive"].bank)
    solos = [LiveArena(model, seed=55, mode=name, depth=3) for name in paired.lanes]
    for _ in range(6):
        paired.advance()
        for solo in solos:
            solo.advance()
            name = solo.config["mode"]
            assert solo.history[-1][name] == paired.history[-1][name]
    assert paired.branches["chosen"] == paired.history[-1]["planner"]["action"]
    assert len(paired.branches["path"]) == 3
    assert all(lane.arena.count == 16 + 6 for lane in paired.lanes.values())


def test_forecast_frozen_and_verified_against_observations(model):
    arena = LiveArena(model, seed=42, mode="forecast", depth=4)
    reference = Session(model, 42)
    imagined = Session(model, 42)
    forecast = [imagined.step(action=1)["pos"] for _ in range(4)]
    for i in range(4):
        arena.advance(1 if i == 0 else 2)
        ref = reference.step(action=1, observe=True)
        item = arena.history[-1]["forecast"]
        assert item["lead"] == i + 1 and item["action"] == 1
        assert item["observed"] == ref["pos"] and item["forecast"] == forecast[i]
        assert item["forecast_error"] == math.dist(forecast[i], ref["pos"])
        assert item["baseline_error"] == math.dist(arena.start, ref["pos"])
    arena.advance(2)
    assert arena.history[-1]["forecast"]["action"] == 2
    assert arena.history[-1]["forecast"]["lead"] == 1
    assert arena.forecast["start"] == arena.history[-2]["forecast"]["observed"]


@pytest.mark.parametrize(
    "mode", ["manual", "paired", "forecast", "planner", "reactive"]
)
def test_replay_and_resume(model, mode):
    arena = LiveArena(model, mode=mode, depth=2)
    for action in (0, 2, 3):
        arena.advance(action)
    receipt = copy.deepcopy(arena.receipt("demo"))
    replay = LiveArena.replay(model, "demo", receipt)
    assert replay.run_id != arena.run_id
    arena.advance(4)
    replay.advance(4)
    assert replay.receipt("demo") == arena.receipt("demo")
    receipt["history"][1][next(iter(arena.lanes))]["distance"] += 0.1
    with pytest.raises(ValueError, match="tick 2"):
        LiveArena.replay(model, "demo", receipt)
    with pytest.raises(ValueError, match="checkpoint"):
        LiveArena.replay(model, "other", receipt)


def test_validation_and_limit(model):
    for kwargs in ({"seed": True}, {"seed": -1}, {"depth": 0}, {"mode": "unknown"}):
        with pytest.raises(ValueError):
            LiveArena(model, **kwargs)
    arena = LiveArena(model, mode="manual")
    with pytest.raises(ValueError):
        arena.advance(-1)
    for _ in range(TICK_LIMIT):
        arena.advance()
    with pytest.raises(ValueError, match="complete"):
        arena.advance()
    assert arena.lanes["manual"].arena.count == 16 + TICK_LIMIT
