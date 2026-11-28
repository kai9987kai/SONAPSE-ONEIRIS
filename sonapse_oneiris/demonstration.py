"""Auditable explore–imagine–act cycle with post-observation online adaptation."""

import json
from pathlib import Path
import torch
from .world import Arena, ACTIONS
from .checkpoints import read
from .regulator import Regulator


def demonstrate(
    checkpoint="models/demo.scx",
    seed=113,
    steps=24,
    destination="results/primary-demo.json",
):
    if not 1 <= steps <= 256:
        raise ValueError("demo step cap is 256")
    model, _, _ = read(checkpoint)
    env = Arena(seed, 1, "validation")
    bank = env.explore(8)
    pos = env.observe()
    hidden = model.initial(pos)
    regulator = Regulator()
    # Adjust only the output projection of the working copy using actual outcomes.
    opt = torch.optim.SGD(model.read.parameters(), lr=0.012)
    prior_error = 0.0
    events = []
    for tick in range(steps):
        with torch.no_grad():
            b = bank.repeat(5, 1, 1)
            goal = env.goal.repeat(5, 1)
            imagined = pos.repeat(5, 1)
            h = {r: s.repeat(5, 1) for r, s in hidden.items()}
            gain = regulator.gain()
            predictions = []
            imagined, h, value, weights, _ = model(
                imagined, ACTIONS, goal, b, h, regulation=gain, feedback=0.15
            )
            predictions.append(imagined.tolist())
            # High disagreement between evaluated consequence and geometric cost requests another tick.
            discrepancy = (value - (imagined - goal).norm(dim=-1)).abs().mean().item()
            depth = 2 + int(discrepancy > 0.2 or prior_error > 0.12)
            for _ in range(depth - 1):
                imagined, h, value, _, _ = model(
                    imagined, ACTIONS, goal, b, h, regulation=gain, feedback=0.15
                )
                predictions.append(imagined.tolist())
            cost = (imagined - goal).norm(dim=-1) + 0.05 * value
            chosen = int(cost.argmin())
        action = ACTIONS[chosen : chosen + 1]
        pred, next_hidden, _, attention, _ = model(
            pos, action, env.goal, bank, hidden, regulation=gain, feedback=0.15
        )
        observed = env.step(action)
        loss = (pred - observed).square().mean()
        opt.zero_grad()
        grad = torch.autograd.grad(loss, list(model.read.parameters()))
        for param, gradient in zip(model.read.parameters(), grad):
            param.grad = gradient
        opt.step()
        hidden = {r: s.detach() for r, s in next_hidden.items()}
        prior_error = (pred.detach() - observed).norm().item()
        regulatory = regulator.update(
            attention[0].detach().tolist(),
            pred[0].detach().tolist(),
            env.goal[0].tolist(),
            prior_error,
            tick,
        )
        events.append(
            dict(
                tick=tick,
                source_memory_ids=list(range(tick, tick + 8)),
                branch_source="imagined",
                branches=predictions,
                branch_actions=ACTIONS.tolist(),
                scores=cost.tolist(),
                chosen=chosen,
                predicted=pred[0].detach().tolist(),
                observed=observed[0].tolist(),
                outcome_source="observed",
                error=prior_error,
                requested_depth=depth,
                outcome="hit" if (observed - env.goal).norm() < 0.14 else "miss",
                regulatory=regulatory,
                readout_gradient_norm=float(
                    sum(g.square().sum().item() for g in grad) ** 0.5
                ),
            )
        )
        bank = torch.cat(
            [bank[:, 1:], torch.cat([pos, action, observed - pos], -1)[:, None]], 1
        )
        pos = observed
    payload = dict(
        seed=seed,
        split="validation",
        goal=env.goal[0].tolist(),
        protocol="online adaptation of a working copy; separate from frozen pilot",
        events=events,
    )
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path
