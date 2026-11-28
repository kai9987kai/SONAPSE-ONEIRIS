import json
import sys
from pathlib import Path
from sonapse_oneiris import __main__ as cli
from sonapse_oneiris.session import Session
from sonapse_oneiris.checkpoints import read


def test_cli_and_registry(tmp_path, monkeypatch):
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "oneiris",
            "experiment",
            "--id",
            "ONE-004",
            "--seeds",
            "55",
            "--output",
            str(out),
        ],
    )
    cli.main()
    before = (out / "raw.json").read_bytes()
    cli.main()
    assert (out / "raw.json").read_bytes() == before
    rows = json.loads(before)
    assert set(r["condition"] for r in rows) == {"direct", "attention", "hybrid"}
    assert (out / "raw.csv").exists()


def test_adaptive_state_and_rendering():
    model, _, _ = read("models/demo.scx")
    s = Session(model)
    s.step(adaptive=True)
    s.mark()
    a = s.step(adaptive=True)
    s.restore()
    b = s.step(adaptive=True)
    assert a["pos"] == b["pos"]
    assert len(b["regulators"]) == 12 and b["transmitted_bytes"] > 0
    assert len(b["image"]) == len(b["image"][0]) == 16


def test_sealed_search(tmp_path):
    from sonapse_oneiris.search import search

    root = search("models/demo.scx", 1, tmp_path)
    trials = json.loads((root / "search.json").read_text())
    assert len(trials) == 25 and {r["split"] for r in trials} == {"validation"}


def test_browser_bundle_contains_trained_trace():
    import re

    page = Path("web/index.html").read_text(encoding="utf8")
    clip = json.loads(
        re.search(
            r'<script id="recording" type="application/json">(.*?)</script>', page
        ).group(1)
    )
    assert len(clip) == 25 and clip[1]["image"] != clip[2]["image"]
    assert clip[-1]["archive"][-1]["source"] == "imagined"
