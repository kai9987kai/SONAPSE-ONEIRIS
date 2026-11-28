"""Independent module controls and sensory-feedback sensitivity on fixed histories."""

import csv
from pathlib import Path
import numpy as np
import torch
from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.world import Arena, ACTIONS
from sonapse_oneiris.feedback import MODES, residual
from sonapse_oneiris.sparse import scale_study


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model, _, _ = read("models/demo.scx")
    rows = []
    for seed in (11, 29, 47):
        for mode in MODES:
            arena = Arena(seed, 32, "test")
            bank = arena.explore(8)
            pos = previous = arena.observe()
            h = model.initial(pos)
            errors = []
            for t in range(16):
                action = ACTIONS[arena.rng.integers(5, size=32)]
                correction = residual(model, pos, previous, mode, t)
                pred, h, *_ = model(
                    pos,
                    action,
                    arena.goal,
                    bank,
                    h,
                    feedback=0.15,
                    sensory_residual=correction,
                )
                previous, pos = pos, pred
                errors.append(float((pos - arena.step(action)).square().mean()))
            rows.append(
                dict(
                    seed=seed,
                    condition=mode,
                    position_mse=np.mean(errors),
                    last_mse=errors[-1],
                )
            )
    with Path("results/feedback.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(scale_study())


if __name__ == "__main__":
    main()
