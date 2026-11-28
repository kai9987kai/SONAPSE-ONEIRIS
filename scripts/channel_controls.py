"""Matched-wire control with query arriving after encoding and identical source priors."""

import csv
import numpy as np
from pathlib import Path


def run():
    out = []
    for seed in (11, 29, 47):
        rng = np.random.default_rng(seed)
        for n in (1, 2, 4, 8, 16):
            source = rng.normal(size=(128, n, 6))
            query = rng.integers(n, size=128)
            q = source[np.arange(128), query]
            for slots in (2, 4, 8, 16):
                for condition in (
                    "concatenate",
                    "sum",
                    "pulse",
                    "pulse-with-dc",
                    "hybrid",
                ):
                    packet = np.zeros((128, slots, 6))
                    if condition == "concatenate":
                        k = min(n, slots)
                        packet[:, :k] = source[:, :k]
                        decoded = (
                            packet[np.arange(128), query % slots]
                            * (query < slots)[:, None]
                        )
                    elif condition == "sum":
                        packet[:, 0] = source.mean(1)
                        decoded = packet[:, 0]
                    else:
                        direct = int(condition == "hybrid")
                        if direct:
                            packet[:, 0] = source[:, 0]
                        count = slots - direct
                        freq = np.arange(n - direct) + (
                            0 if condition == "pulse-with-dc" else 1
                        )
                        basis = np.sqrt(2) * np.cos(
                            np.pi * freq[:, None] * (np.arange(count) + 0.5) / count
                        )
                        basis[freq == 0] = 1
                        packet[:, direct:] = np.einsum(
                            "bnc,nt->btc", source[:, direct:], basis
                        )
                        rec = (
                            np.einsum("btc,nt->bnc", packet[:, direct:], basis) / count
                        )
                        if direct:
                            rec = np.concatenate([packet[:, :1], rec], 1)
                        decoded = rec[np.arange(128), query]
                    out.append(
                        dict(
                            seed=seed,
                            streams=n,
                            scalar_budget=slots * 6,
                            condition=condition,
                            query_mse=float(np.mean((q - decoded) ** 2)),
                        )
                    )
    path = Path("results/matched-channel.csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    return path


if __name__ == "__main__":
    print(run())
