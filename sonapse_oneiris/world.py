"""Only the external simulator owns the drag, wind, and future innovations."""

import numpy as np
import torch

ACTIONS = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
PARTITIONS = {"train": 0, "validation": 1, "test": 2}


class Arena:
    def __init__(self, seed, batch, split):
        if split not in PARTITIONS or not 1 <= batch <= 512:
            raise ValueError("invalid partition or batch")
        self.rng = np.random.default_rng(
            np.random.SeedSequence([seed, PARTITIONS[split], 941])
        )
        self.pos = self.sample(batch, 2) * 0.65
        self.vel = self.sample(batch, 2) * 0.08
        self.wind = self.sample(batch, 2) * 0.025
        self.drag = 0.68 + self.sample(batch, 1) * 0.17
        self.goal = self.sample(batch, 2) * 0.82
        self.count = 0

    def sample(self, batch, width):
        return torch.from_numpy(
            self.rng.uniform(-1, 1, (batch, width)).astype("float32")
        )

    def observe(self):
        return self.pos.clone()

    def step(self, action):
        vel = self.drag * self.vel + action * 0.115 + self.wind
        raw = self.pos + vel
        self.vel = torch.where(raw.abs() > 0.94, -0.45 * vel, vel)
        self.pos = raw.clamp(-0.94, 0.94)
        self.count += 1
        return self.observe()

    def explore(self, steps):
        if not 1 <= steps <= 256:
            raise ValueError("history length outside 1..256")
        history = []
        for _ in range(steps):
            pos = self.observe()
            action = ACTIONS[self.rng.integers(5, size=len(pos))]
            history.append(torch.cat([pos, action, self.step(action) - pos], dim=-1))
        return torch.stack(history, dim=1)


def frame(pos, size=16):
    grid = torch.linspace(-1, 1, size, device=pos.device)
    dx = grid - pos[..., 0:1]
    dy = grid - pos[..., 1:2]
    return torch.exp(-38 * (dx.square().unsqueeze(-2) + dy.square().unsqueeze(-1)))
