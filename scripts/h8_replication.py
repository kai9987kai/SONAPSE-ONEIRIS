"""Execute the prespecified H8 comparison across independent training seeds."""

from pathlib import Path
import csv
import hashlib
import json
import time
import torch
import yaml
from sonapse_oneiris.train import train
from sonapse_oneiris.evaluation import embodied
from sonapse_oneiris.experiments import source_digest


def run():
    torch.set_num_threads(1)
    protocol_path = Path("configs/h8-replication.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    base = yaml.safe_load(Path("configs/compact.yaml").read_text())
    root = Path("results/h8-replication")
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": protocol,
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "source_digest": source_digest(),
        "torch": torch.__version__,
        "training_config": base,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    for seed in protocol["training_seeds"]:
        checkpoint = root / f"train-{seed}.scx"
        model, _ = train(
            base | {"seed": seed, "updates": protocol["updates"]},
            checkpoint,
            checkpoint if checkpoint.exists() else None,
        )
        for env_seed in protocol["evaluation_seeds"]:
            for policy in protocol["policies"]:
                started = time.perf_counter()
                values = embodied(
                    model,
                    env_seed,
                    policy,
                    batch=protocol["episodes_per_evaluation_seed"],
                    steps=protocol["steps"],
                )
                rows.append(
                    dict(
                        train_seed=seed,
                        env_seed=env_seed,
                        policy=policy,
                        **values,
                        seconds=time.perf_counter() - started,
                    )
                )
        with (root / "raw.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    run()
