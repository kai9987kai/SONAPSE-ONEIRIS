"""Discrete structured environments for independent transfer studies.

The observation contains only visible cells and public task cues. State mutation
and reward computation belong to the simulator, separate from prediction.
"""

import numpy as np

TASKS = (
    "moving-objects",
    "occlusion",
    "memory-maze",
    "obstacle-avoidance",
    "resource-collection",
    "navigation",
    "rearrangement",
    "composition",
    "counterfactual-physics",
    "cooperation",
    "adaptation",
    "route-planning",
)
MOVES = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])


class GridWorld:
    def __init__(self, task, seed, size=12):
        if task not in TASKS or not 8 <= size <= 64:
            raise ValueError("invalid task or size")
        self.task, self.size = task, size
        rng = np.random.default_rng(seed)
        self.agent = np.array([1, 1])
        self.peer = np.array([1, size - 2])
        self.goal = np.array([size - 2, size - 2])
        self.box = np.array([2, 1])
        self.object = np.array([2, size // 2])
        self.direction = 1
        self.walls = set()
        if task in ("memory-maze", "route-planning", "adaptation"):
            for x in range(3, size - 2, 3):
                gap = int(rng.integers(1, size - 1))
                self.walls.update((x, y) for y in range(1, size - 1) if y != gap)
        self.resources = {(2, 2), (size - 3, 2), (size - 2, size - 3)}
        self.tick = 0
        self.last_reward = 0.0

    def free(self, p):
        return (
            (p > 0).all() and (p < self.size - 1).all() and tuple(p) not in self.walls
        )

    def observe(self):
        grid = np.zeros((self.size, self.size), dtype=np.uint8)
        grid[[0, -1], :] = 1
        grid[:, [0, -1]] = 1
        for x, y in self.walls:
            grid[y, x] = 1

        def put(p, v):
            grid[p[1], p[0]] = v

        if self.task not in ("memory-maze", "route-planning") or self.tick < 2:
            put(self.goal, 2)
        if self.task in ("rearrangement", "composition"):
            put(self.box, 3)
        if self.task == "cooperation":
            put(self.peer, 4)
        if self.task == "resource-collection":
            for p in self.resources:
                put(p, 5)
        if self.task in (
            "moving-objects",
            "obstacle-avoidance",
            "occlusion",
            "counterfactual-physics",
        ):
            if self.task != "occlusion" or self.tick % 8 < 4:
                put(self.object, 6)
        put(self.agent, 7)
        if self.task == "route-planning" and self.tick > 1:
            y, x = np.ogrid[: self.size, : self.size]
            grid[np.maximum(abs(x - self.agent[0]), abs(y - self.agent[1])) > 3] = 8
        return {
            "visual": grid,
            "position": self.agent.copy(),
            "touch": self.last_reward < 0,
            "task": self.task,
            "tick": self.tick,
        }

    def step(self, action, peer_action=0):
        if action not in range(5) or peer_action not in range(5) or self.tick >= 4096:
            raise ValueError("invalid action or exhausted episode")
        delta = MOVES[action]
        candidate = self.agent + delta
        blocked = not self.free(candidate)
        if self.task in ("rearrangement", "composition") and np.array_equal(
            candidate, self.box
        ):
            if self.free(self.box + delta):
                self.box = self.box + delta
            else:
                blocked = True
        if not blocked:
            self.agent = candidate
        if self.task == "cooperation" and self.free(self.peer + MOVES[peer_action]):
            self.peer += MOVES[peer_action]
        self.tick += 1
        velocity = 2 if self.task == "counterfactual-physics" else 1
        if not 1 <= self.object[0] + velocity * self.direction <= self.size - 2:
            self.direction *= -1
        self.object[0] += velocity * self.direction
        if self.task == "adaptation" and self.tick == 12:
            self.goal = np.array([1, self.size - 2])
        success = np.array_equal(self.agent, self.goal)
        reward = -0.01 - 0.1 * blocked
        if self.task == "resource-collection":
            p = tuple(self.agent)
            reward += float(p in self.resources)
            self.resources.discard(p)
            success = not self.resources
        elif self.task in ("moving-objects", "occlusion", "counterfactual-physics"):
            success = np.array_equal(self.agent, self.object)
        elif self.task == "obstacle-avoidance":
            reward -= float(np.array_equal(self.agent, self.object))
        elif self.task == "rearrangement":
            success = np.array_equal(self.box, self.goal)
        elif self.task == "composition":
            success = self.box[0] == self.goal[0] and self.agent[1] == self.box[1] - 1
        elif self.task == "cooperation":
            success = success and np.abs(self.peer - self.goal).sum() == 1
        self.last_reward = float(reward + success)
        return self.observe(), self.last_reward, bool(success)
