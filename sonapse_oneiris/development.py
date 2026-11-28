"""Secondary developmental reservoir assay. Uses observations available before each action."""

from pathlib import Path
import numpy as np
from .world import Arena, ACTIONS

ROOT = Path(__file__).resolve().parents[1]


def sequence(seed, split, n=96):
    env = Arena(seed, 1, split)
    previous = env.observe()
    xs, ys = [], []
    for _ in range(n):
        pos = env.observe()
        action = ACTIONS[env.rng.integers(5, size=1)]
        x = np.concatenate([pos[0], (pos - previous)[0], action[0]])
        target = (env.step(action) - pos)[0].numpy()
        xs.append(x)
        ys.append(target)
        previous = pos
    return np.asarray(xs), np.asarray(ys)


def topology(seed, anatomical=False):
    edges = np.loadtxt(
        ROOT / "datasets/celegans/celegans_connectome_multiplex.edges", dtype=int
    )
    mask = np.zeros((64, 64), bool)
    for layer, i, j, _ in edges:
        if layer == 1 and 1 <= i <= 64 and 1 <= j <= 64:
            mask[i - 1, j - 1] = mask[j - 1, i - 1] = True
    if not anatomical:
        rng = np.random.default_rng(seed)
        upper = np.triu_indices(64, 1)
        keep = rng.permutation(mask[upper])
        mask[:] = False
        mask[upper] = keep
        mask |= mask.T.copy()
    return mask


class Reservoir:
    def __init__(self, seed, anatomical=False):
        self.rng = np.random.default_rng(seed)
        self.mask = topology(seed, anatomical)
        self.weights = self.rng.normal(0, 0.18, (64, 64))
        self.encoder = self.rng.normal(0, 0.5, (6, 64))
        self.readout = np.zeros((71, 2))
        self.mutations = []

    def features(self, x):
        state = np.zeros(64)
        out = []
        matrix = self.weights * self.mask
        for row in x:
            state = 0.35 * state + 0.65 * np.tanh(state @ matrix + row @ self.encoder)
            out.append(np.r_[1, row, state])
        return np.asarray(out)

    def fit(self, x, y):
        z = self.features(x)
        self.readout = np.linalg.solve(z.T @ z + 0.04 * np.eye(z.shape[1]), z.T @ y)

    def mutate(self):
        active = np.argwhere(self.mask)
        if not len(active):
            return
        i, j = min(active, key=lambda ij: abs(self.weights[tuple(ij)]))
        u, v = self.rng.choice(64, 2, replace=False)
        if not self.mask[u, v]:
            self.mask[i, j] = False
            self.mask[u, v] = True
            self.mutations.append(
                dict(removed=[int(i), int(j)], added=[int(u), int(v)])
            )


def assay(num, seed, split):
    import copy

    x, y = sequence(seed, "train", 128)
    xv, yv = sequence(seed + 108, "validation", 96)
    xt, yt = sequence(seed + 841, split, 128)
    conditions = {
        14: ["observed-replay", "imagined-replay"],
        15: ["fixed", "rewire"],
        16: ["low-error-replay", "high-error-replay"],
        17: ["cold", "transferred-readout"],
        20: ["full", "half-population"],
        22: ["recent-only", "generated-consolidation"],
        24: ["random", "anatomical"],
        25: ["fixed", "selected-mutation"],
        28: ["local-only", "peer-memory"],
    }[num]
    for cond in conditions:
        r = Reservoir(seed, cond == "anatomical")
        r.fit(x[:64], y[:64])
        base = r.readout.copy()
        generated = r.features(x[64:]) @ base
        errors = ((generated - y[64:]) ** 2).mean(1)
        extra = 0
        if num in (14, 22):
            features = x[:64] if cond == "observed-replay" else x[64:]
            labels = y[:64] if cond == "observed-replay" else generated
            if cond == "recent-only":
                features, labels = x[:64], y[:64]
            r.fit(np.vstack([x[:64], features]), np.vstack([y[:64], labels]))
        elif num == 16:
            indices = np.argsort(errors)
            indices = indices[:24] if cond == "low-error-replay" else indices[-24:]
            r.fit(
                np.vstack([x[:64], x[64:][indices]]),
                np.vstack([y[:64], y[64:][indices]]),
            )
        elif num in (15, 25):
            if cond == "rewire":
                for _ in range(12):
                    r.mutate()
            if cond == "selected-mutation":
                r.fit(x, y)
                candidates = [r]
                for _ in range(4):
                    child = copy.deepcopy(r)
                    child.rng = np.random.default_rng(seed + len(candidates))
                    for _ in range(12):
                        child.mutate()
                    child.fit(x, y)
                    candidates.append(child)
                extra = 4
                r = min(
                    candidates,
                    key=lambda c: np.mean((c.features(xv) @ c.readout - yv) ** 2),
                )
            r.fit(x, y)
        elif num == 17:
            if cond == "cold":
                r.readout[:] = 0
            z = r.features(x[64:80])
            for _ in range(12):
                r.readout -= 0.08 * z.T @ (z @ r.readout - y[64:80]) / len(z)
        elif num == 20:
            if cond == "half-population":
                r.mask[32:] = False
                r.mask[:, 32:] = False
                r.encoder[:, 32:] = 0
            r.fit(x, y)
        elif num == 28:
            px, py = sequence(seed + 312, "train", 64)
            if cond == "local-only":
                px, py = x[:64], y[:64]
            r.fit(np.vstack([x[:64], px]), np.vstack([y[:64], py]))
        else:
            r.fit(x, y)
        pred = r.features(xt) @ r.readout
        yield (
            cond,
            dict(
                delta_mse=float(np.mean((pred - yt) ** 2)),
                active_edges=int(r.mask.sum()),
                rewires=len(r.mutations),
                extra_candidate_fits=extra,
            ),
        )
