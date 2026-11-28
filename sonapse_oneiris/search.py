"""Validation-only successive halving over graft bandwidth and route."""

import json
import time
import uuid
from pathlib import Path
import numpy as np
from .checkpoints import read
from .evaluation import prediction


def search(checkpoint, minutes, output=None):
    start = time.monotonic()
    model, meta, _ = read(checkpoint)
    path = Path(output or "results/search-" + uuid.uuid4().hex[:10])
    path.mkdir(parents=True, exist_ok=True)
    file = path / "search.json"
    rng = np.random.default_rng(814)
    candidates = [
        (route, bw)
        for route in ("hybrid", "pulse", "direct")
        for bw in (2, 4, 8, 16, 32)
    ]
    rng.shuffle(candidates)
    records = json.loads(file.read_text()) if file.exists() else []
    import hashlib

    sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if any(row["checkpoint"] != sha for row in records):
        raise ValueError("research resume checkpoint mismatch")
    for stage, horizon in enumerate((4, 12, 32)):
        scores = []
        for route, bw in candidates:
            prev = next(
                (
                    r
                    for r in records
                    if (r["stage"], r["route"], r["bandwidth"]) == (stage, route, bw)
                ),
                None,
            )
            if prev is None:
                if time.monotonic() - start >= minutes * 60:
                    return path
                seed = 801 + stage
                metrics = prediction(
                    model,
                    seed,
                    horizon,
                    condition=route,
                    bandwidth=bw,
                    split="validation",
                )
                prev = dict(
                    stage=stage,
                    seed=seed,
                    horizon=horizon,
                    route=route,
                    bandwidth=bw,
                    checkpoint=sha,
                    split="validation",
                    elapsed=time.monotonic() - start,
                    **metrics,
                )
                records.append(prev)
                tmp = file.with_suffix(".tmp")
                tmp.write_text(json.dumps(records, indent=2))
                tmp.replace(file)
            scores.append((prev["position_mse"], route, bw))
        candidates = [(r, b) for _, r, b in sorted(scores)[: max(1, len(scores) // 2)]]
    (path / "selection.json").write_text(
        json.dumps(
            dict(
                route=candidates[0][0],
                bandwidth=candidates[0][1],
                criterion="validation position MSE",
                hypothesis="H3",
                follow_up="independent preregistered evaluation",
            )
        )
    )
    return path
