"""Inspectable bounded proxies for optional closed-loop studio modulation."""

import numpy as np


class Regulator:
    def __init__(self):
        self.values = {}
        self.previous = np.zeros(2)

    def update(self, weights, prediction, goal, error, tick):
        w = np.asarray(weights, float)
        p = np.asarray(prediction, float)
        novelty = min(1.0, float(np.linalg.norm(p - self.previous)))
        uncertainty = float(
            -(w * np.log(np.clip(w, 1e-12, 1))).sum() / np.log(max(2, len(w)))
        )
        risk = min(1.0, float(np.max(np.abs(p))) ** 4)
        expected = 1 - min(1.0, float(np.linalg.norm(p - goal)) / 2.83)
        effort = len(w) / 16
        targets = dict(
            curiosity=novelty * uncertainty,
            novelty=novelty,
            familiarity=1 - novelty,
            reward_expectation=expected,
            uncertainty=uncertainty,
            threat=risk,
            salience=max(novelty, risk),
            confidence=1 - uncertainty,
            fatigue=min(1, tick / 256),
            effort=effort,
            exploration=uncertainty * (1 - risk),
            stability=1 - min(1, error or 0.0),
        )
        self.values = {
            k: float(np.clip(0.75 * self.values.get(k, v) + 0.25 * v, 0, 1))
            for k, v in targets.items()
        }
        self.previous = p.copy()
        return self.values

    def gain(self):
        v = self.values
        if not v:
            return 1.0
        engage = np.mean(
            [
                v[k]
                for k in (
                    "curiosity",
                    "novelty",
                    "salience",
                    "exploration",
                    "uncertainty",
                    "reward_expectation",
                )
            ]
        )
        conserve = np.mean(
            [
                v[k]
                for k in (
                    "fatigue",
                    "effort",
                    "threat",
                    "familiarity",
                    "confidence",
                    "stability",
                )
            ]
        )
        return float(np.clip(1 + 0.5 * (engage - conserve), 0.5, 1.5))
