"""Measure frozen forecasts and persistence on matched constant-action windows."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.live_arena import LiveArena


def study(checkpoint):
    torch.set_num_threads(1)
    model, _, _ = read(checkpoint)
    depth = 8
    seeds = list(range(8100, 8112))
    worlds = []
    for seed in seeds:
        run = LiveArena(model, seed, "forecast", depth)
        actions = [(seed + i) % 5 for i in range(5)]
        for action in actions:
            for _ in range(depth):
                run.advance(action)
        by_lead = []
        for h in range(depth):
            rows = [row["forecast"] for row in run.history[h::depth]]
            by_lead.append(
                dict(
                    lead=h + 1,
                    model=mean(r["forecast_error"] for r in rows),
                    persistence=mean(r["baseline_error"] for r in rows),
                )
            )
        worlds.append(dict(seed=seed, actions=actions, by_lead=by_lead))
    summary = []
    for h in range(depth):
        rows = [world["by_lead"][h] for world in worlds]
        summary.append(
            dict(
                lead=h + 1,
                model=mean(r["model"] for r in rows),
                persistence=mean(r["persistence"] for r in rows),
                worlds_favoring_model=sum(r["model"] < r["persistence"] for r in rows),
            )
        )
    return dict(
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        split="validation",
        torch=torch.__version__,
        horizon=depth,
        position_metric="Euclidean distance in arena units",
        observed_ticks=len(seeds) * 5 * depth,
        summary=summary,
        worlds=worlds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/demo.scx"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/arena-calibration.json")
    )
    args = parser.parse_args()
    result = study(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result["summary"], indent=2))
