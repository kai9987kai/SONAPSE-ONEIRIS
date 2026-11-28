"""Sealed, paired measurements. Rollouts receive past transitions and current observations only."""

import copy
import numpy as np
import torch
from .world import Arena, ACTIONS, frame
from .model import ROLES


@torch.no_grad()
def prediction(
    model,
    seed,
    horizon=12,
    streams=8,
    condition="hybrid",
    batch=32,
    split="test",
    bandwidth=16,
):
    env = Arena(seed, batch, split)
    bank = env.explore(streams)
    initial = env.observe()
    pos = initial
    hidden = model.initial(pos)
    mse, pixels, drift = [], [], []
    for t in range(horizon):
        act = ACTIONS[env.rng.integers(5, size=batch)]
        if condition == "independent":
            pos, hidden = initial, model.initial(initial)
        lesion = condition if condition in ROLES else ""
        route = (
            condition
            if condition in ("direct", "pulse", "attention", "off")
            else "hybrid"
        )
        pred, hidden, _, _, _ = model(
            pos,
            act,
            env.goal,
            bank,
            hidden,
            route=route,
            feedback=0.15 if condition != "no-feedback" else 0.0,
            lesion=lesion,
            creative=0.0 if condition == "no-creative" else 1.0,
            regulation=0.0 if condition == "no-regulation" else 1.0,
            bandwidth=bandwidth,
        )
        pos = initial if condition == "persistence" else pred
        if condition == "interrupt" and t == horizon // 2:
            hidden = model.initial(pos)
        target = env.step(act)
        mse.append((pos - target).square().mean().item())
        pixels.append((model.pixels(pos) - frame(target)).square().mean().item())
        drift.append((pos - target).norm(dim=-1).mean().item())
    return dict(
        position_mse=float(np.mean(mse)),
        frame_mse=float(np.mean(pixels)),
        terminal_drift=drift[-1],
        first_error=mse[0],
        last_error=mse[-1],
        interactions=env.count * batch,
    )


@torch.no_grad()
def decide(model, pos, goal, bank, state, depth):
    # Branch from identical histories and hold each candidate action for depth ticks.
    def repeat(tensor):
        return tensor.repeat_interleave(5, dim=0)

    imagined, targets, memories = map(repeat, (pos, goal, bank))
    branch = {r: repeat(h) for r, h in state.items()}
    actions = ACTIONS.repeat(len(pos), 1)
    for _ in range(depth):
        imagined, branch, value, _, _ = model(
            imagined, actions, targets, memories, branch, feedback=0.15
        )
    score = (imagined - targets).norm(dim=-1) + 0.05 * value
    best = score.reshape(-1, 5).argmin(1)
    first = ACTIONS[best]
    return first


@torch.no_grad()
def embodied(
    model, seed, policy="planning", batch=32, steps=24, split="test", trace=None
):
    env = Arena(seed, batch, split)
    bank = env.explore(8)
    pos = env.observe()
    hidden = model.initial(pos)
    hit = torch.zeros(batch, dtype=torch.bool)
    rewards, errors = [], []
    for t in range(steps):
        gap = env.goal - pos
        if policy == "planning":
            act = decide(model, pos, env.goal, bank, hidden, 3)
        elif policy == "oracle":
            costs = []
            for candidate in ACTIONS:
                copy_env = copy.deepcopy(env)
                for _ in range(3):
                    result = copy_env.step(candidate)
                costs.append((result - env.goal).norm(dim=-1))
            act = ACTIONS[torch.stack(costs, -1).argmin(-1)]
        else:
            act = ACTIONS[(gap @ ACTIONS.T).argmax(-1)]
        pred, hidden, value, weights, _ = model(
            pos, act, env.goal, bank, hidden, feedback=0.15
        )
        observed = env.step(act)
        err = (pred - observed).norm(dim=-1)
        dist = (observed - env.goal).norm(dim=-1)
        hit |= dist < 0.14
        rewards.append(-dist)
        errors.append(err)
        if trace is not None:
            trace.append(
                dict(
                    t=t,
                    source="observed",
                    predicted_source="imagined",
                    position=pos[0].tolist(),
                    predicted=pred[0].tolist(),
                    actual=observed[0].tolist(),
                    action=act[0].tolist(),
                    error=err[0].item(),
                    distance=dist[0].item(),
                    success=bool(dist[0] < 0.14),
                    neural_state={k: v[0].tolist() for k, v in hidden.items()},
                    recall_weights=weights[0].tolist(),
                )
            )
        bank = torch.cat(
            [bank[:, 1:], torch.cat([pos, act, observed - pos], -1)[:, None]], 1
        )
        pos = observed
    return dict(
        success=hit.float().mean().item(),
        reward=torch.stack(rewards).sum(0).mean().item(),
        prediction_error=torch.stack(errors).mean().item(),
        interactions=env.count * batch,
    )
