"""Optional bounded cell-compartment assay with scalar/vector gates."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Compartments:
    width: int = 6
    state: dict = field(default_factory=dict)
    parents: tuple = ()

    def update(self, anchor, context, feedback, alternative, parents=()):
        a, c, f, b = (
            np.asarray(x, dtype=float) for x in (anchor, context, feedback, alternative)
        )
        if not 1 <= self.width <= 128 or any(
            x.shape != (self.width,) or not np.isfinite(x).all() for x in (a, c, f, b)
        ):
            raise ValueError("invalid compartment inputs")
        old = self.state.get("consolidation", np.zeros_like(a))
        err = np.tanh(a - f)
        novelty = np.abs(err)
        gate = 1 / (1 + np.exp(np.clip(np.abs(a - c) - novelty, -30, 30)))
        self.state = dict(
            associative=np.tanh(c + old),
            anchor=np.tanh(0.8 * a + 0.2 * old),
            spectral=np.tanh(np.fft.rfft(c).real),
            feedback=np.tanh(f + err),
            continuity=np.tanh(0.8 * old + 0.2 * f),
            novelty=novelty,
            counterfactual=np.tanh(b - old),
            correction=err,
            arbitration=gate,
            compression=np.tanh(np.mean(c)),
            consolidation=0.9 * old + 0.1 * np.tanh(a),
            suppression=np.tanh(c) * (1 - gate),
        )
        self.parents = tuple(parents)
        return self.state
