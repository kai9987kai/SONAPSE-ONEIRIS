"""CPU sparse population substrate and scale assay, independent of trained GRUs."""

from dataclasses import dataclass
import time
import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class SparsePopulation:
    recurrent: csr_matrix
    state: np.ndarray
    trace: np.ndarray
    budget: int

    @classmethod
    def create(cls, size, seed, kind="random", degree=8, memory_mib=96):
        if (
            not 4 <= size <= 65536
            or not 1 <= degree <= min(32, size)
            or size * degree * 64 > memory_mib * 2**20
        ):
            raise ValueError(
                "sparse population exceeds size, degree or working-memory cap"
            )
        rng = np.random.default_rng(seed)
        ids = np.arange(size)[:, None]
        shifts = np.arange(1, degree + 1)[None, :]
        cols = rng.integers(size, size=(size, degree))
        if kind == "small-world":
            local = (ids + shifts) % size
            cols = np.where(rng.random(cols.shape) < 0.12, cols, local)
        elif kind == "modular":
            block = max(degree, int(np.sqrt(size)))
            local = (
                (ids // block) * block + rng.integers(block, size=cols.shape)
            ) % size
            cols = np.where(rng.random(cols.shape) < 0.08, cols, local)
        elif kind == "fractal":
            cols = (ids + 2 ** ((shifts - 1) % max(1, int(np.log2(size))))) % size
        elif kind != "random":
            raise ValueError("unknown topology")
        data = rng.normal(0, 0.5 / np.sqrt(degree), cols.shape).astype("float32")
        matrix = csr_matrix(
            (data.ravel(), cols.ravel(), np.arange(size + 1) * degree),
            shape=(size, size),
        )
        matrix.sum_duplicates()
        return cls(matrix, np.zeros(size, np.float32), np.zeros(size, np.float32), size)

    def step(self, drive, reward=0.0, plastic=False):
        x = np.asarray(drive, dtype=np.float32)
        if (
            x.shape != self.state.shape
            or not np.isfinite(x).all()
            or not -1 <= reward <= 1
        ):
            raise ValueError("invalid drive or reward")
        old = self.state
        self.state = 0.7 * old + 0.3 * np.tanh(self.recurrent @ old + x)
        self.trace = 0.94 * self.trace + 0.06 * old
        if plastic:
            post = np.repeat(self.state, np.diff(self.recurrent.indptr))
            eligibility = post * self.trace[self.recurrent.indices]
            self.recurrent.data = np.clip(
                self.recurrent.data + 0.0005 * reward * eligibility, -1, 1
            )
        return self.state


def scale_study():
    import csv
    from pathlib import Path

    rows = []
    for size in (64, 256, 1024, 4096, 16384, 65536):
        for kind in ("random", "small-world", "modular", "fractal"):
            start = time.perf_counter()
            pop = SparsePopulation.create(size, 91, kind)
            drive = np.sin(np.arange(size, dtype=np.float32))
            for _ in range(16):
                pop.step(drive, 0.4, True)
            m = pop.recurrent
            rows.append(
                dict(
                    size=size,
                    topology=kind,
                    seed=91,
                    ticks=16,
                    active_edges=m.nnz,
                    storage_bytes=sum(
                        a.nbytes
                        for a in (m.data, m.indices, m.indptr, pop.state, pop.trace)
                    ),
                    recurrent_multiplies=16 * m.nnz,
                    seconds=time.perf_counter() - start,
                    final_rms=float(np.sqrt(np.mean(pop.state**2))),
                )
            )
    path = Path("results/sparse-scale.csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return path
