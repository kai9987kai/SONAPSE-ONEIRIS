"""Seed-matched policy comparisons using the studio's trained recurrent model."""

import math
import uuid

from .session import Session
from .world import ACTIONS


MODES = {
    "paired": ("reactive", "planner"),
    "manual": ("manual",),
    "reactive": ("reactive",),
    "planner": ("planner",),
    "forecast": ("forecast",),
}
TICK_LIMIT = 96


class LiveArena:
    def __init__(self, model, seed=159, mode="paired", depth=4):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("seed must be an integer between 0 and 2147483647")
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError("unknown arena mode")
        if type(depth) is not int or not 1 <= depth <= 12:
            raise ValueError("planning depth must be 1..12 ticks")
        self.config = dict(seed=seed, mode=mode, depth=depth)
        self.run_id = uuid.uuid4().hex
        self.lanes = {name: Session(model, seed) for name in MODES[mode]}
        first = next(iter(self.lanes.values()))
        self.start = first.pos[0].tolist()
        self.goal = first.goal[0].tolist()
        self.history = []
        self.branches = None
        self.forecast = None

    def advance(self, action=0):
        if type(action) is not int or action not in range(len(ACTIONS)):
            raise ValueError("action must be an integer between 0 and 4")
        if len(self.history) >= TICK_LIMIT:
            raise ValueError("run complete")
        frame = {}
        for name, lane in self.lanes.items():
            start = lane.pos[0].tolist()
            if name == "planner":
                self.branches = lane.futures(self.config["depth"])
                chosen = self.branches["chosen"]
            elif name == "forecast":
                lead = len(self.history) % self.config["depth"]
                if lead == 0:
                    path, _ = lane.rollout(
                        ACTIONS[action : action + 1], self.config["depth"]
                    )
                    self.forecast = dict(
                        start=start,
                        action=action,
                        path=[points[0] for points in path],
                    )
                chosen = self.forecast["action"]
            elif name == "reactive":
                chosen = int(((lane.goal - lane.pos) @ ACTIONS.T).argmax())
            else:
                chosen = action
            lane.step(action=chosen, observe=True)
            actual = lane.pos[0].tolist()
            frame[name] = dict(
                action=chosen,
                observed=actual,
                predicted=lane.last["prediction"],
                error=lane.last["error"],
                persistence_error=math.dist(start, actual),
                distance=math.dist(actual, self.goal),
            )
            if name == "forecast":
                estimate = self.forecast["path"][lead]
                frame[name].update(
                    lead=lead + 1,
                    forecast=estimate,
                    forecast_error=math.dist(estimate, actual),
                    baseline_error=math.dist(self.forecast["start"], actual),
                )
        self.history.append(frame)

    def view(self):
        return dict(
            run_id=self.run_id,
            config=self.config,
            tick=len(self.history),
            limit=TICK_LIMIT,
            start=self.start,
            goal=self.goal,
            lanes=list(self.lanes),
            history=self.history,
            branches=self.branches,
            forecast=self.forecast,
        )

    def receipt(self, checkpoint):
        return dict(
            format="oneiris-arena-v1",
            checkpoint=checkpoint,
            config=self.config,
            start=self.start,
            goal=self.goal,
            history=self.history,
        )

    @classmethod
    def replay(cls, model, checkpoint, receipt):
        if (
            receipt.get("format") != "oneiris-arena-v1"
            or receipt.get("checkpoint") != checkpoint
        ):
            raise ValueError(
                "arena receipt requires the matching format and checkpoint"
            )
        history = receipt.get("history")
        if not isinstance(history, list) or len(history) > TICK_LIMIT:
            raise ValueError("invalid arena history")
        candidate = cls(model, **receipt["config"])
        for row in history:
            if not isinstance(row, dict) or set(row) != set(candidate.lanes):
                raise ValueError("receipt lanes differ from run configuration")
            control = next((row[k] for k in ("manual", "forecast") if k in row), None)
            candidate.advance(control["action"] if control is not None else 0)
            if candidate.history[-1] != row:
                raise ValueError(f"replay differs at tick {len(candidate.history)}")
        if candidate.receipt(checkpoint) != receipt:
            raise ValueError("receipt differs from reconstructed run")
        return candidate
