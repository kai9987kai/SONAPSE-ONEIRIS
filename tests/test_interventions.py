import numpy as np
import pytest
from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.session import Session
from sonapse_oneiris.feedback import MODES
from sonapse_oneiris.demonstration import demonstrate
import json


@pytest.mark.parametrize("mode", MODES)
def test_intervention_recovery(mode):
    model, _, _ = read("models/demo.scx")
    s = Session(model)
    s.step(adaptive=True)
    s.mark()
    a = s.step(action=2, feedback_mode=mode, adaptive=True)
    s.restore()
    b = s.step(action=2, feedback_mode=mode, adaptive=True)
    assert a["pos"] == b["pos"] and a["regulators"] == b["regulators"]


def test_import_and_derivation():
    model, _, _ = read("models/demo.scx")
    s = Session(model)
    s.import_sensory(np.zeros((17, 2)).tolist(), "image")
    v = s.step()
    assert all(i >= 16 for i in v["archive"][-1]["parents"])
    assert v["archive"][-2]["modality"] == "image"
    assert v["archive"][-1]["source"] == "imagined"


def test_online_demo(tmp_path):
    p = demonstrate(steps=4, destination=tmp_path / "demo.json")
    rows = json.loads(p.read_text())["events"]
    assert all(len(r["scores"]) == 5 and r["readout_gradient_norm"] >= 0 for r in rows)
    assert max(r["readout_gradient_norm"] for r in rows) > 0
