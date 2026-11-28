"""Paired experiments. All measurements originate in an executed trial."""

import csv
import json
import hashlib
import platform
import time
import uuid
import subprocess
import psutil
from pathlib import Path
import numpy as np
import torch
from .checkpoints import read
from .evaluation import embodied, prediction
from .memory import FAMILIES, cue_trial
from .model import ROLES
from .train import train, DEFAULT
from .world import Arena, ACTIONS

NAMES = {
    1: "Recurrent architectures",
    2: "Associative cue completion",
    3: "Direct versus pulse",
    4: "Hybrid versus direct",
    5: "Multiplex capacity",
    6: "Recurrent versus independent",
    7: "Pixel feedback",
    8: "Delayed retrieval",
    11: "Regulatory intervention",
    12: "Alternative action prediction",
    13: "Embodied planning",
    18: "Interruption",
    19: "Bandwidth",
    21: "Interference",
    23: "Population lesions",
    27: "Long horizon",
}
NAMES.update(
    {
        9: "Composing position fragments",
        10: "Goal-ranked versus random composition",
        14: "Imagined rehearsal",
        15: "Synapse rewiring",
        16: "Failure-prioritised replay",
        17: "Readout transfer",
        20: "Reservoir resource allocation",
        22: "Generated consolidation",
        24: "Anatomical graph control",
        25: "Mutation selection",
        26: "Visual-spatial consistency",
        28: "Peer memory exchange",
    }
)
PROFILES = {
    "smoke": ([4, 13], [11]),
    "micro": ([2, 4, 5, 7, 13, 23], [11, 29]),
    "pilot": (list(NAMES), [11, 29, 47]),
    "extended": (list(NAMES), list(range(11, 21))),
    "deep": (list(NAMES), list(range(11, 43))),
}


def trials(model, num, seed, split):
    if num in (9, 10, 26):
        from .composition import assay

        yield from assay(model, num, seed, split)
    elif num in (14, 15, 16, 17, 20, 22, 24, 25, 28):
        from .development import assay

        yield from assay(num, seed, split)
    elif num == 1:
        for arch in ("five", "rnn", "gru", "lstm", "esn"):
            cfg = DEFAULT | dict(
                seed=seed, architecture=arch, updates=40, batch=24, horizon=3
            )
            start = time.perf_counter()
            candidate, _ = train(cfg)
            yield (
                arch,
                prediction(candidate, seed, split=split)
                | dict(
                    parameters=sum(p.numel() for p in candidate.parameters()),
                    trainable=sum(
                        p.numel() for p in candidate.parameters() if p.requires_grad
                    ),
                    training_seconds=time.perf_counter() - start,
                    updates=40,
                    training_interactions=40 * 24 * 11,
                ),
            )
    elif num in (2, 8, 21):
        for family in FAMILIES if num == 2 else ("associative", "episodic"):
            for delay in [0] if num == 2 else [0, 32, 96]:
                yield (
                    f"{family}/{delay}",
                    cue_trial(seed + (0 if split == "test" else 76001), family, delay),
                )
    elif num == 5:
        for streams in (1, 2, 4, 8, 16):
            env = Arena(seed, 32, split)
            bank = env.explore(streams)
            with torch.no_grad():
                *_, wave = model.graft(
                    bank, env.observe(), torch.zeros_like(env.observe()), bandwidth=16
                )
                freq = torch.arange(1, streams + 1)[:, None]
                basis = 2**0.5 * torch.cos(
                    torch.pi * freq * (torch.arange(16) + 0.5) / 16
                )
                decoded = torch.einsum("btc,nt->bnc", wave, basis) * streams**0.5 / 16
            yield (
                str(streams),
                dict(
                    source_mse=(decoded - bank).square().mean().item(),
                    transmitted_scalars=wave.shape[1] * 6,
                    streams=streams,
                ),
            )
    elif num == 12:
        for action in range(5):
            env = Arena(seed, 32, split)
            bank = env.explore(8)
            pos = env.observe()
            act = ACTIONS[action].expand_as(pos)
            with torch.no_grad():
                pred = model(pos, act, env.goal, bank, model.initial(pos))[0]
            target = env.step(act)
            yield (
                str(action),
                dict(
                    position_mse=(pred - target).square().mean().item(),
                    persistence_mse=(pos - target).square().mean().item(),
                ),
            )
    elif num == 13:
        for condition in ("reactive", "planning", "oracle"):
            yield condition, embodied(model, seed, condition, split=split)
    elif num == 19:
        for bandwidth in (2, 4, 8, 16, 32):
            yield (
                str(bandwidth),
                prediction(model, seed, bandwidth=bandwidth, split=split),
            )
    elif num == 27:
        for horizon in (4, 16, 64, 128):
            yield str(horizon), prediction(model, seed, horizon=horizon, split=split)
    else:
        conditions = {
            3: ["direct", "pulse"],
            4: ["direct", "hybrid", "attention"],
            6: ["independent", "hybrid", "persistence"],
            7: ["no-feedback", "hybrid"],
            11: ["no-regulation", "hybrid"],
            18: ["interrupt", "hybrid"],
            23: ["hybrid", "off", "persistence", "no-creative", *ROLES],
        }[num]
        for condition in conditions:
            yield condition, prediction(model, seed, condition=condition, split=split)


def source_digest():
    digest = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(p.name.encode() + p.read_bytes())
    return digest.hexdigest()


def run(
    ids, seeds, checkpoint="models/demo.scx", output=None, split="test", deadline=None
):
    if not ids or any(i not in NAMES for i in ids) or not 1 <= len(seeds) <= 128:
        raise ValueError("unsupported experiment or seed count")
    model, meta, _ = read(checkpoint)
    output = Path(output or ("results/run-" + uuid.uuid4().hex[:10]))
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(
        ids=ids,
        seeds=seeds,
        split=split,
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        source_sha256=source_digest(),
    )
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text())["settings"] != settings:
        raise ValueError("resume manifest mismatch")
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    manifest = dict(
        settings=settings,
        repository_revision=revision,
        python=platform.python_version(),
        config_hash=hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode()
        ).hexdigest(),
        architecture=meta["config"],
        updates=meta["step"],
        history=meta["history"],
        hardware=platform.processor(),
        platform=platform.platform(),
        numpy=np.__version__,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        dataset="Arena.v1, synthetic cue bank, CoMuNeLab multiplex electrical subgraph (see datasets/celegans/REVISION)",
        checkpoint=str(checkpoint),
    )
    path.write_text(json.dumps(manifest, indent=2))
    evidence = output / "raw.json"
    rows = json.loads(evidence.read_text()) if evidence.exists() else []
    done = {(r["experiment"], r["seed"]) for r in rows}
    for num in ids:
        for seed in seeds:
            if (num, seed) in done:
                continue
            if deadline and time.monotonic() >= deadline:
                return output
            start = time.perf_counter()
            group = []
            try:
                for condition, metrics in trials(model, num, seed, split):
                    if not all(np.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError("nonfinite trial")
                    group.append(
                        dict(experiment=num, seed=seed, condition=condition, **metrics)
                    )
            except (Exception, KeyboardInterrupt) as exc:
                with (output / "failures.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                experiment=num,
                                seed=seed,
                                error=type(exc).__name__,
                                message=str(exc),
                                elapsed=time.perf_counter() - start,
                            )
                        )
                        + "\n"
                    )
                raise
            memory = psutil.Process().memory_info()
            elapsed = time.perf_counter() - start
            for r in group:
                r["paired_group_seconds"] = elapsed
                r["process_rss_bytes"] = memory.rss
                if hasattr(memory, "peak_wset"):
                    r["process_lifetime_peak_bytes"] = memory.peak_wset
            rows.extend(group)
            tmp = output / "raw.tmp"
            tmp.write_text(json.dumps(rows, indent=2))
            tmp.replace(evidence)
            with (output / "raw.csv").open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
                )
                writer.writeheader()
                writer.writerows(rows)
    return output
