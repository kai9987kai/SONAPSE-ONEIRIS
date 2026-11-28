from pathlib import Path
import time
import torch
from .world import Arena, ACTIONS, frame
from .model import Oneiris
from .checkpoints import read, write

DEFAULT = dict(
    seed=11,
    width=12,
    architecture="five",
    updates=200,
    batch=48,
    horizon=4,
    streams=8,
    lr=0.006,
    pixel_weight=0.18,
    value_weight=0.04,
    feedback=0.15,
    save_every=50,
)


def configuration(raw):
    if set(raw) - set(DEFAULT):
        raise ValueError("unknown configuration field")
    cfg = DEFAULT | raw
    for k, low, high in [
        ("width", 4, 64),
        ("seed", 0, 2**31 - 1),
        ("batch", 1, 256),
        ("horizon", 1, 16),
        ("updates", 1, 100000),
        ("streams", 1, 64),
        ("save_every", 1, 10000),
    ]:
        if type(cfg[k]) is not int or not low <= cfg[k] <= high:
            raise ValueError("invalid " + k)
    for k, upper in [
        ("lr", 0.1),
        ("pixel_weight", 100),
        ("value_weight", 100),
        ("feedback", 1),
    ]:
        if not 0 <= cfg[k] <= upper:
            raise ValueError("invalid " + k)
    return cfg


def train(raw, path=None, resume=None, deadline=None):
    cfg = configuration(raw)
    if (
        path
        and Path(path).exists()
        and (not resume or Path(path).resolve() != Path(resume).resolve())
    ):
        raise FileExistsError(
            "choose a fresh output or explicitly resume a working checkpoint"
        )
    if (
        path
        and Path(path).resolve() == Path("models/demo.scx").resolve()
        and Path(path).exists()
    ):
        raise ValueError("reference checkpoint is immutable")
    torch.manual_seed(cfg["seed"])
    start, history = 0, []
    if resume:
        model, meta, opt = read(resume, True)
        if any(
            cfg[k] != meta["config"][k]
            for k in cfg
            if k not in ("updates", "save_every")
        ):
            raise ValueError("resume configuration differs")
        start, history = meta["step"], meta["history"]
        if cfg["updates"] < start:
            raise ValueError("update target precedes checkpoint")
    else:
        model = Oneiris(cfg["width"], cfg["architecture"])
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    for step in range(start, cfg["updates"]):
        arena = Arena(cfg["seed"] + step * 32771, cfg["batch"], "train")
        bank = arena.explore(cfg["streams"])
        pos = arena.observe()
        state = model.initial(pos)
        dynamics = value_loss = pixel_loss = 0.0
        for _ in range(cfg["horizon"]):
            action = ACTIONS[arena.rng.integers(5, size=len(pos))]
            pos, state, value, _, _ = model(
                pos, action, arena.goal, bank, state, feedback=cfg["feedback"]
            )
            target = arena.step(action)
            dynamics += (pos - target).square().mean()
            distance = (target - arena.goal).norm(dim=-1)
            value_loss += (value - distance).square().mean()
            image = frame(target)
            pixel_loss += (
                (model.pixels(target) - image).square() * (1 + 24 * image)
            ).mean()
        loss = (
            dynamics
            + cfg["value_weight"] * value_loss
            + cfg["pixel_weight"] * pixel_loss
        ) / cfg["horizon"]
        if not torch.isfinite(loss):
            raise FloatingPointError("unstable training objective")
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 2.0, error_if_nonfinite=True
        )
        opt.step()
        if (
            step == 0
            or (step + 1) % cfg["save_every"] == 0
            or step + 1 == cfg["updates"]
            or (deadline and time.monotonic() >= deadline)
        ):
            history.append(
                dict(
                    step=step + 1,
                    loss=loss.item(),
                    grad_norm=norm.item(),
                    spatial=dynamics.item() / cfg["horizon"],
                    pixel=pixel_loss.item() / cfg["horizon"],
                    value=value_loss.item() / cfg["horizon"],
                )
            )
            if path:
                write(path, model, cfg, step + 1, opt, history)
        if deadline and time.monotonic() >= deadline:
            break
    return model, history
