import numpy as np
import pytest
import torch
from sonapse_scx import load, validate
from sonapse_oneiris.model import ROLES
from sonapse_oneiris.world import Arena
from sonapse_oneiris.session import Session
from sonapse_oneiris.memory import FAMILIES, Archive, Source
from sonapse_oneiris.train import train, configuration
from sonapse_oneiris.checkpoints import read
from sonapse_oneiris.evaluation import prediction, embodied
from sonapse_oneiris.bus import Bus, Packet
from sonapse_oneiris.foundry import Compartments
from sonapse_oneiris.environments import GridWorld, TASKS
from sonapse_oneiris.development import Reservoir

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def model():
    return read("models/demo.scx")[0]


@pytest.mark.parametrize("role", ROLES)
def test_causal_lesion(model, role):
    normal = Session(model).step()
    cut = Session(model).step(lesion=role)
    assert not np.any(cut["states"][role])
    assert not np.allclose(cut["pos"], normal["pos"], atol=1e-8)


@pytest.mark.parametrize("family", FAMILIES)
def test_memory(family):
    data = Archive(family, 2)
    src = Source("observed", "x")
    data.encode(np.ones(6), [0, 1], src)
    data.encode(np.zeros(6), [0, 0], Source("imagined", "y", ("x",)))
    content, found, confidence = data.recall(np.ones(6), [0, 1], observed_only=True)
    assert found == src and confidence == 1 and np.all(content == 1)
    with pytest.raises(ValueError):
        Source("observed", "new", ("y",))


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_spectral_source_recovery(model, n):
    env = Arena(56, 3, "train")
    b = env.explore(n)
    _, _, wave = model.graft(b, env.observe(), env.goal, bandwidth=32)
    basis = 2**0.5 * torch.cos(
        torch.pi * torch.arange(1, n + 1)[:, None] * (torch.arange(32) + 0.5) / 32
    )
    z = torch.einsum("btc,nt->bnc", wave, basis) * n**0.5 / 32
    torch.testing.assert_close(z, b, atol=32 * torch.finfo(b.dtype).eps, rtol=1e-5)


def test_checkpoint_and_resume(tmp_path):
    cfg = dict(updates=4, width=5, batch=4, horizon=2, save_every=2)
    partial = tmp_path / "work.scx"
    train(cfg | {"updates": 2}, partial)
    graph = load(partial)
    assert validate(graph).ok
    m, h = train(cfg, partial, partial)
    control, h2 = train(cfg)
    for a, b in zip(m.parameters(), control.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert h == h2


def test_branch_and_provenance(model):
    s = Session(model)
    s.step()
    s.mark()
    a = s.step(action=3)
    s.restore()
    b = s.step(action=3)
    assert a["pos"] == b["pos"] and a["states"] == b["states"]
    assert b["archive"][-1]["source"] == "imagined"
    n = s.arena.count
    s.step()
    assert s.arena.count == n
    assert s.step(observe=True)["archive"][-1]["source"] == "observed"


@pytest.mark.parametrize(
    "bad", [{"width": 9999}, {"updates": -1}, {"lr": float("nan")}, {"bad": 1}]
)
def test_config_bounds(bad):
    with pytest.raises(ValueError):
        configuration(bad)


def test_partitions_and_reproduction(model):
    a, b, c = [Arena(99, 5, s).explore(3) for s in ("test", "train", "validation")]
    assert not torch.equal(a, b) and not torch.equal(a, c)
    assert prediction(model, 475) == prediction(model, 475)


def test_teardown_and_feedback(model):
    a = Session(model)
    with pytest.raises(ValueError):
        a.step(selection=[])
    assert prediction(model, 15, condition="no-feedback") != prediction(model, 15)
    for _ in range(96):
        s = a.step()
    assert np.isfinite(s["image"]).all() and np.max(np.abs(s["pos"])) <= 1


def test_packet_order():
    b = Bus(2)
    p = Packet("EMC", "IC", "anchor", (1.0,), 0, 3)
    b.send(p)
    q = Packet("ARC", "IC", "modulation", (0.5,), 0, 1)
    b.send(q)
    with pytest.raises(BufferError):
        b.send(p)
    assert b.receive(0) == [] and b.receive(2) == [q] and b.receive(3) == [p]
    assert b.bytes == 8


@pytest.mark.parametrize("task", TASKS)
def test_world(task):
    a, b = GridWorld(task, 11), GridWorld(task, 11)
    for t in range(24):
        x, r, d = a.step(t % 5)
        y, s, e = b.step(t % 5)
        assert np.array_equal(x["visual"], y["visual"]) and (r, d) == (s, e)
        if task == "occlusion" and t % 8 == 3:
            assert 6 not in x["visual"]


def test_planner_accounting(model):
    for policy in ("planning", "reactive", "oracle"):
        r = embodied(model, 55, policy, batch=3, steps=4)
        assert r["interactions"] == 36 and 0 <= r["success"] <= 1


def test_development_and_compartments():
    r = Reservoir(81)
    n = r.mask.sum()
    for i in range(80):
        r.mutate()
    assert r.mask.sum() == n and len(r.mutations) > 0
    c = Compartments()
    x = np.arange(6)
    st = c.update(x, -x, x, x, ("source",))
    assert all(np.abs(v).max() <= 1 for v in st.values()) and c.parents == ("source",)


def test_reference_immutable():
    with pytest.raises((FileExistsError, ValueError)):
        train({"updates": 1}, "models/demo.scx")
