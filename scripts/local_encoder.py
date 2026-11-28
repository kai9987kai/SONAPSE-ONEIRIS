"""Export the optional local model, seed imagination from its visual features, log attribution."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sonapse_oneiris.adapters import OnnxVisualEncoder, encoder_graph
from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.world import Arena, frame, ACTIONS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="models/pixel-encoder.onnx")
    p.add_argument("--export", action="store_true")
    p.add_argument("--output", default="results/local-encoder.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.export:
        with np.load("models/pixel-encoder.npz", allow_pickle=False) as data:
            arrays = {
                "w1": data["features.1.weight"].T,
                "b1": data["features.1.bias"],
                "w2": data["features.3.weight"].T,
                "b2": data["features.3.bias"],
            }
            Path(args.encoder).write_bytes(encoder_graph(arrays).SerializeToString())
    encoder = OnnxVisualEncoder(args.encoder)
    model, _, _ = read("models/demo.scx")
    arena = Arena(191, 1, "validation")
    pos = encoder(frame(arena.observe()))
    history = []
    for _ in range(8):
        a = ACTIONS[arena.rng.integers(5, size=1)]
        nxt = encoder(frame(arena.step(a)))
        history.append(torch.cat([pos, a, nxt - pos], -1))
        pos = nxt
    h = model.initial(pos)
    bank = torch.stack(history, 1)
    frames = []
    with torch.no_grad():
        for _ in range(16):
            pos, h, *_ = model(pos, ACTIONS[:1], arena.goal, bank, h)
            frames.append(pos[0].tolist())
    Path(args.output).write_text(
        json.dumps(
            dict(
                encoder=str(args.encoder),
                sha256=encoder.digest,
                external_images=encoder.images,
                external_inference_seconds=encoder.seconds,
                source="imagined after nine external frame encodings",
                positions=frames,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
