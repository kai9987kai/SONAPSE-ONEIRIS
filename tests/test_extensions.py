import numpy as np
import pytest
import torch

from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.hierarchy import KINDS, recall
from sonapse_oneiris.session import Session


def test_hierarchy_preserves_observed_and_derived_sources():
    model, _, _ = read("models/demo.scx")
    session = Session(model)
    before = session.arena.count
    session.consolidate()
    assert session.arena.count == before
    assert len(recall(session, "counterfactual")) == 4
    assert len(recall(session, "prospective")) == 1
    assert all(
        r["source"] == "imagined" and r["parents"] for r in recall(session, "imagined")
    )
    for kind in KINDS:
        assert isinstance(recall(session, kind), list)
    assert all(
        r["evidence_origin"] == "observed"
        for r in recall(session, "procedural", "observed")
    )
    assert {r["id"] for r in recall(session, "working")} == set(session.selected)


def test_delayed_memory_and_unit_intervention():
    model, _, _ = read("models/demo.scx")
    s = Session(model)
    x = s.step(delay=2, unit_lesion=["IC", 3])
    assert x["pending_packets"] == 2 and x["states"]["IC"][3] == 0
    assert not x["archive"][-1]["parents"]
    s.step(delay=2)
    assert s.step(delay=2)["archive"][-1]["parents"] == s.selected


def test_local_onnx_encoder_matches_training_weights():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from sonapse_oneiris.adapters import OnnxVisualEncoder
    from sonapse_oneiris.perception import VisualEncoder
    from sonapse_oneiris.world import frame

    adapter = OnnxVisualEncoder("models/pixel-encoder.onnx")
    source = VisualEncoder()
    with np.load("models/pixel-encoder.npz", allow_pickle=False) as params:
        source.load_state_dict({k: torch.from_numpy(params[k]) for k in params})
    images = frame(torch.tensor([[0.13, -0.53], [-0.7, 0.8]]))
    torch.testing.assert_close(adapter(images), source(images), atol=1e-6, rtol=1e-5)
    assert adapter.images == 2 and adapter.seconds > 0
