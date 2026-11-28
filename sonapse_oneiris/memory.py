"""Bounded associative cells for controlled cue-completion experiments."""

from dataclasses import dataclass
import numpy as np

FAMILIES = (
    "associative",
    "episodic",
    "temporal",
    "spatial",
    "sensory",
    "pulse",
    "error",
    "confidence",
    "compositional",
    "counterfactual",
    "consolidation",
    "interference",
    "context",
    "prospective",
    "graft",
)


@dataclass(frozen=True)
class Source:
    origin: str
    reference: str
    parents: tuple = ()

    def __post_init__(self):
        if self.origin not in ("observed", "imagined") or not self.reference:
            raise ValueError("invalid source")
        if self.origin == "observed" and self.parents:
            raise ValueError("derived items require imagined provenance")


class Archive:
    def __init__(self, family="episodic", capacity=128):
        if family not in FAMILIES or not 1 <= capacity <= 4096:
            raise ValueError("invalid memory family or capacity")
        self.family, self.capacity = family, capacity
        self.rows = []

    def encode(self, content, context, source, salience=0.5):
        content, context = (
            np.asarray(x, dtype=float).copy() for x in (content, context)
        )
        if (
            content.shape != (6,)
            or context.shape != (2,)
            or not isinstance(source, Source)
        ):
            raise ValueError(
                "expected six content and two context channels plus provenance"
            )
        if (
            not all(np.isfinite(x).all() for x in (content, context))
            or not 0 <= salience <= 1
        ):
            raise ValueError("nonfinite or out-of-range memory")
        prev = self.rows[-1]["latent"] if self.rows else content
        self.rows.append(
            dict(
                latent=content,
                trace=0.75 * prev + 0.25 * content,
                context=context,
                source=source,
                salience=salience,
                confidence=1.0,
                error=0.0,
                age=0,
                consolidated=content.copy(),
            )
        )
        self.rows = self.rows[-self.capacity :]
        for r in self.rows[:-1]:
            r["age"] += 1

    def recall(self, cue, context, observed_only=False):
        rows = [
            r
            for r in self.rows
            if not observed_only or r["source"].origin == "observed"
        ]
        if not rows:
            raise ValueError("no eligible memories")
        z = np.stack([r["latent"] for r in rows])
        ctx = np.stack([r["context"] for r in rows])
        d = (z - cue) ** 2
        base = -d.mean(1)
        contextual = -((ctx - context) ** 2).mean(1)
        family = self.family
        if family == "episodic":
            score = base + 0.3 * contextual
        elif family == "temporal":
            score = base - 0.3 * np.square(
                np.stack([r["trace"] for r in rows]) - cue
            ).mean(1)
        elif family == "spatial":
            score = base - d[:, :2].mean(1)
        elif family == "sensory":
            score = base - d[:, 2:].mean(1)
        elif family == "pulse":
            score = base + 0.2 * np.cos(2 * np.pi * (ctx - context)).mean(1)
        elif family == "error":
            score = base - np.array([r["error"] for r in rows])
        elif family == "confidence":
            score = base * np.array([2 - r["confidence"] for r in rows])
        elif family == "compositional":
            score = -0.5 * (d[:, :3].mean(1) + np.min(d[:, 3:], axis=1))
        elif family == "counterfactual":
            score = base + 0.2 * np.array(
                [r["source"].origin == "imagined" for r in rows]
            )
        elif family == "consolidation":
            score = -np.square(np.stack([r["consolidated"] for r in rows]) - cue).mean(
                1
            )
        elif family == "interference":
            score = base + contextual * (np.ptp(base) < 1.0)
        elif family == "context":
            score = base + contextual
        elif family == "prospective":
            score = base - np.abs(ctx[:, 1] - context[1])
        elif family == "graft":
            score = (
                base + 0.2 * contextual + 0.1 * np.array([r["salience"] for r in rows])
            )
        else:
            score = base
        idx = int(np.argmax(score))
        row = rows[idx]
        row["error"] = float(-base[idx])
        row["confidence"] = 1 / (1 + row["error"])
        row["consolidated"] = 0.95 * row["consolidated"] + 0.05 * row["latent"]
        return row["latent"].copy(), row["source"], row["confidence"]


def cue_trial(seed, family, delay=0):
    rng = np.random.default_rng([seed, 192])
    bank = Archive(family)
    content = rng.normal(0, 0.4, (64, 6))
    context = rng.normal(0, 0.5, (64, 2))
    for i, row in enumerate(content):
        bank.encode(row, context[i], Source("observed", str(i)))
    for i in range(delay):
        bank.encode(
            rng.normal(0, 0.4, 6), rng.normal(0, 0.5, 2), Source("observed", f"d{i}")
        )
    correct, error, calibration = [], [], []
    for i, row in enumerate(content):
        z, src, confidence = bank.recall(
            row + rng.normal(0, 0.35, 6), context[i] + rng.normal(0, 0.12, 2)
        )
        hit = src.reference == str(i)
        correct.append(hit)
        error.append(np.mean((z - row) ** 2))
        calibration.append((confidence - float(hit)) ** 2)
    return dict(
        recall=float(np.mean(correct)),
        reconstruction=float(np.mean(error)),
        brier=float(np.mean(calibration)),
    )
