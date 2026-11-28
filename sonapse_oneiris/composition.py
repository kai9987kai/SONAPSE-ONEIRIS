"""Held-out ordered pairs of synthetic position fragments."""

import torch
from .world import Arena, frame


@torch.no_grad()
def assay(model, num, seed, split):
    env = Arena(seed, 64, split)
    bank = env.explore(8)
    pos = env.observe()
    pair = torch.stack([bank[:, 0, 0], bank[:, 7, 1]], -1)
    if num == 26:
        for cond in ("learned-pixels", "external-pixels"):
            image = model.pixels(pos) if cond == "learned-pixels" else frame(pos)
            grid = torch.linspace(-1, 1, 16)
            norm = image.sum((1, 2)).clamp_min(1e-8)
            estimated = torch.stack(
                [
                    (image.sum(1) * grid).sum(1) / norm,
                    (image.sum(2) * grid).sum(1) / norm,
                ],
                -1,
            )
            yield cond, dict(position_mse=(estimated - pos).square().mean().item())
        return
    # Sample 5 trajectories per scene with independent action sequences. Selection sees
    # generated positions and the composition goal, never future simulator state.
    for cond in ("direct", "hybrid") if num == 9 else ("random", "goal-ranked"):
        gen = torch.Generator().manual_seed(seed)
        branches = []
        for _ in range(5):
            p = pos
            h = model.initial(p)
            for t in range(4):
                from .world import ACTIONS

                action = ACTIONS[torch.randint(5, (len(p),), generator=gen)]
                p, h, *_ = model(
                    p,
                    action,
                    pair,
                    bank,
                    h,
                    route="direct" if cond == "direct" else "hybrid",
                    creative=1.0,
                    feedback=0.15,
                )
            branches.append(p)
        options = torch.stack(branches, 1)
        idx = (
            (options - pair[:, None]).square().sum(-1).argmin(1)
            if cond != "random"
            else torch.randint(5, (len(pos),), generator=gen)
        )
        final = options[torch.arange(len(pos)), idx]
        valid = (final - pair).norm(dim=-1) < 0.2
        novel = (final[:, None] - bank[:, :, :2]).norm(dim=-1).amin(1) > 0.08
        yield (
            cond,
            dict(
                goal_mse=(final - pair).square().mean().item(),
                valid_novel=(valid & novel).float().mean().item(),
                distinct_bins=len(torch.unique((final * 8).round(), dim=0)),
            ),
        )
