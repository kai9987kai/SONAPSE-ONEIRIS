"""Build the static, offline replay and a provenance-labelled primary trace."""

import json
import re
from pathlib import Path
import torch
from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.evaluation import embodied
from sonapse_oneiris.session import Session


def main():
    torch.set_num_threads(1)
    model, meta, _ = read("models/demo.scx")
    session = Session(model)
    replay = [session.view()]
    for i in range(24):
        replay.append(session.step(action=(i // 4) % 5))
    html = Path("web/index.html")
    text = html.read_text(encoding="utf8")
    html.write_text(
        re.sub(
            r'(<script id="recording" type="application/json">).*?(</script>)',
            lambda m: m[1] + json.dumps(replay, separators=(",", ":")) + m[2],
            text,
            flags=re.S,
        ),
        encoding="utf8",
    )
    baseline = Session(model)
    Path("datasets/observed-transitions.json").write_text(
        json.dumps(list(baseline.archive), indent=2)
    )
    trace = []
    result = embodied(model, 11, batch=1, trace=trace)
    Path("results/embodied-trace.json").write_text(
        json.dumps(dict(metrics=result, events=trace), indent=2)
    )


if __name__ == "__main__":
    main()
