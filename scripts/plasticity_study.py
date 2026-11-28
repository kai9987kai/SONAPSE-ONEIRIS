"""Paired online plasticity in the five trained populations.

Pruning/growth applies to candidate recurrent gates only. Update counts,
active-edge counts and observed trajectories are matched within each seed.
"""

import csv
import json
import copy
from pathlib import Path
import torch
from sonapse_oneiris.world import Arena, ACTIONS
from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.evaluation import prediction


class PlasticCircuit:
    def __init__(self, model):
        self.mask = {}
        self.trace = {}
        self.model = model
        self.events = []
        for role, cell in model.cells.items():
            block = cell.weight_hh.detach()[-model.width :]
            self.mask[role] = (block.abs() >= block.abs().median()).clone()
            self.trace[role] = torch.zeros_like(block)
            block.mul_(self.mask[role])

    @torch.no_grad()
    def adapt(self, before, after, signal, step, structural):
        for role, cell in self.model.cells.items():
            old, new = before[role], after[role]
            e = self.trace[role]
            e.mul_(0.9).add_(new.T @ old / len(old), alpha=0.1)
            w = cell.weight_hh[-self.model.width :]
            mask = self.mask[role]
            w.add_(signal * e * mask, alpha=0.002).clamp_(-1, 1)
            if structural and (step + 1) % 8 == 0:
                drop = int(w.abs().masked_fill(~mask, torch.inf).argmin())
                grow = int(e.abs().masked_fill(mask, -1).argmax())
                mask.view(-1)[drop] = False
                mask.view(-1)[grow] = True
                w.view(-1)[drop] = 0
                w.view(-1)[grow] = 0.01 * e.view(-1)[grow].sign()
                self.events.append(
                    dict(tick=step + 1, role=role, removed=drop, added=grow)
                )


def run():
    torch.set_num_threads(1)
    source, _, _ = read("models/demo.scx")
    rows = []
    logs = []
    for seed in (11, 29, 47):
        for structural in (False, True):
            model = copy.deepcopy(source)
            circuit = PlasticCircuit(model)
            env = Arena(seed, 16, "train")
            bank = env.explore(8)
            pos = env.observe()
            h = model.initial(pos)
            with torch.no_grad():
                for tick in range(48):
                    a = ACTIONS[env.rng.integers(5, size=len(pos))]
                    pred, new, *_ = model(pos, a, env.goal, bank, h)
                    target = env.step(a)
                    error = (pred - target).norm(dim=-1).mean().item()
                    circuit.adapt(h, new, max(-1, 1 - 4 * error), tick, structural)
                    bank = torch.cat(
                        [bank[:, 1:], torch.cat([pos, a, target - pos], -1)[:, None]], 1
                    )
                    h, pos = new, target
                metrics = prediction(model, seed)
            rows.append(
                dict(
                    seed=seed,
                    structural=structural,
                    edges=sum(int(m.sum()) for m in circuit.mask.values()),
                    changes=len(circuit.events),
                    **metrics,
                )
            )
            logs.append(dict(seed=seed, structural=structural, events=circuit.events))
    with Path("results/plasticity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    Path("results/plasticity-events.json").write_text(json.dumps(logs, indent=2))


if __name__ == "__main__":
    run()
