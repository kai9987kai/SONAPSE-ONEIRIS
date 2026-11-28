import argparse
import json
import time
from pathlib import Path
import torch
import yaml
from .checkpoints import read
from .evaluation import embodied
from .experiments import NAMES, PROFILES, run
from .train import train
from .session import Session


def main():
    parser = argparse.ArgumentParser(prog="oneiris")
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in (
        "smoke",
        "demo",
        "train",
        "experiment",
        "benchmark",
        "research",
        "imagine",
        "dashboard",
        "verify",
        "export-report",
    ):
        cmd = commands.add_parser(name)
        cmd.add_argument("--checkpoint", default="models/demo.scx")
        if name == "train":
            cmd.add_argument("--config", default="configs/compact.yaml")
            cmd.add_argument("--output", default="models/working.scx")
            cmd.add_argument("--resume")
        if name in ("experiment", "research", "benchmark"):
            cmd.add_argument("--output")
        if name == "experiment":
            cmd.add_argument(
                "--id", required=True, choices=[f"ONE-{n:03}" for n in sorted(NAMES)]
            )
            cmd.add_argument("--seeds", default="11,29,47")
        if name == "benchmark":
            cmd.add_argument(
                "--profile", choices=(*PROFILES, "custom"), default="pilot"
            )
        if name == "benchmark":
            cmd.add_argument("--budget-minutes", type=float)
            cmd.add_argument("--seeds", default="11,29,47")
        if name == "research":
            cmd.add_argument("--budget-minutes", type=float, default=5)
        if name == "dashboard":
            cmd.add_argument("--port", type=int, default=8765)
        if name == "demo":
            cmd.add_argument("--output", default="results/primary-demo.json")
        if name == "imagine":
            cmd.add_argument("--steps", type=int, default=32)
            cmd.add_argument("--output", default="results/imagination.json")
        if name == "export-report":
            cmd.add_argument("--run", default="results/full-pilot")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.cmd == "train":
            cfg = yaml.safe_load(Path(args.config).read_text())
            _, h = train(cfg, args.output, args.resume)
            print(json.dumps(h[-1]))
        elif args.cmd == "demo":
            from .demonstration import demonstrate

            print(demonstrate(args.checkpoint, destination=args.output))
        elif args.cmd == "dashboard":
            from .server import serve

            serve(args.checkpoint, args.port)
        elif args.cmd == "benchmark":
            schedule = {
                "smoke": 2,
                "micro": 5,
                "pilot": 20,
                "extended": 120,
                "deep": 1440,
                "custom": 5,
            }
            minutes = (
                schedule[args.profile]
                if args.budget_minutes is None
                else args.budget_minutes
            )
            if not 0 < minutes <= 1440:
                raise ValueError("budget must be within 24 hours")
            ids, seeds = PROFILES.get(
                args.profile, (list(NAMES), list(map(int, args.seeds.split(","))))
            )
            print(
                run(
                    ids,
                    seeds,
                    args.checkpoint,
                    args.output,
                    deadline=time.monotonic() + minutes * 60,
                )
            )
        elif args.cmd == "experiment":
            print(
                run(
                    [int(args.id[4:])],
                    list(map(int, args.seeds.split(","))),
                    args.checkpoint,
                    args.output,
                )
            )
        elif args.cmd == "research":
            if not 0 < args.budget_minutes <= 1440:
                raise ValueError("budget must be within 24 hours")
            from .search import search

            print(search(args.checkpoint, args.budget_minutes, args.output))
        elif args.cmd == "export-report":
            from .report import export

            print(export(Path(args.run)))
        else:
            model, meta, _ = read(args.checkpoint)
            session = Session(model)
            if args.cmd == "imagine":
                if not 1 <= args.steps <= 2048:
                    raise ValueError("choose 1..2048 steps")
                out = Path(args.output)
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("w") as f:
                    f.write("[")
                    for i in range(args.steps):
                        view = session.step(action=(i // 5) % 5)
                        if i:
                            f.write(",")
                        json.dump(
                            {
                                k: view[k]
                                for k in ("tick", "image", "pos", "selected", "states")
                            }
                            | {"source": "imagined"},
                            f,
                        )
                    f.write("]")
                print(out)
            else:
                s = session.step()
                if s["tick"] != 1 or len(s["states"]) != 5:
                    raise ValueError("checkpoint smoke failed")
                metrics = embodied(model, 11, batch=4, steps=4)
                print(
                    json.dumps(
                        dict(
                            checkpoint_step=meta["step"],
                            populations=list(s["states"]),
                            **metrics,
                        )
                    )
                )
    except (
        ValueError,
        KeyError,
        FileNotFoundError,
        FileExistsError,
        MemoryError,
    ) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
