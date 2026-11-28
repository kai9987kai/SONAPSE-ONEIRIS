"""Train, save and evaluate a pixel-only observation interface for the learned predictor."""

import csv
import json
from pathlib import Path
import numpy as np
import torch
from sonapse_oneiris.perception import VisualEncoder, centroid
from sonapse_oneiris.world import Arena, ACTIONS, frame
from sonapse_oneiris.checkpoints import read


def run():
    torch.set_num_threads(1)
    torch.manual_seed(191)
    generator = torch.Generator().manual_seed(723)
    encoder = VisualEncoder()
    opt = torch.optim.Adam(encoder.parameters(), lr=0.002)
    curve = []
    for i in range(200):
        coord = (torch.rand((96, 2), generator=generator) * 2 - 1) * 0.94
        image = frame(coord)
        loss = (encoder(image) - coord).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 20 == 0 or i == 199:
            curve.append(dict(step=i + 1, loss=loss.item()))
    np.savez(
        "models/pixel-encoder.npz",
        **{k: v.detach().numpy() for k, v in encoder.state_dict().items()},
    )
    Path("results/pixel-training.json").write_text(
        json.dumps(dict(seed=191, data_seed=723, batch=96, curve=curve), indent=2)
    )
    model, _, _ = read("models/demo.scx")
    rows = []
    with torch.no_grad():
        for seed in (11, 29, 47):
            for mode in ("coordinates", "centroid", "learned-encoder"):
                arena = Arena(seed, 32, "test")

                def sense():
                    current = arena.observe()
                    if mode == "coordinates":
                        return current
                    pixels = frame(current)
                    return (
                        encoder(pixels)
                        if mode == "learned-encoder"
                        else centroid(pixels)
                    )

                pos = sense()
                bank = []
                for _ in range(8):
                    action = ACTIONS[arena.rng.integers(5, size=len(pos))]
                    arena.step(action)
                    nxt = sense()
                    bank.append(torch.cat([pos, action, nxt - pos], dim=-1))
                    pos = nxt
                history = torch.stack(bank, dim=1)
                h = model.initial(pos)
                errors = []
                for _ in range(12):
                    action = ACTIONS[arena.rng.integers(5, size=len(pos))]
                    pos, h, *_ = model(
                        pos, action, arena.goal, history, h, feedback=0.15
                    )
                    errors.append((pos - arena.step(action)).square().mean().item())
                rows.append(
                    dict(
                        seed=seed,
                        observation=mode,
                        position_mse=np.mean(errors),
                        last_mse=errors[-1],
                    )
                )
    with Path("results/vision.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    print(run())
