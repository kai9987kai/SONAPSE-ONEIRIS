from pathlib import Path
import numpy as np
import torch
from sonapse_scx import Connectome, load, save
from sonapse_scx.limits import ResourceLimits
from .model import Oneiris

PREFIX = "extensions/sonapse.oneiris/"
LIMITS = ResourceLimits(
    max_file_bytes=48 << 20,
    max_dataset_bytes=4 << 20,
    max_total_decoded_bytes=48 << 20,
    max_neurons=1024,
    max_connections=131072,
)


def write(path, model, config, step, optimizer=None, history=()):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = Connectome("SONAPSE-ONEIRIS")
    graph.metadata["oneiris"] = dict(
        version=1, config=config, step=step, history=list(history)
    )
    for name, param in model.state_dict().items():
        graph.data[PREFIX + "model/" + name] = param.detach().cpu().numpy()
    # Exchange the candidate recurrent gate as an abstract graph. Other gates
    # and trained cross-population projections have exact extension tensors.
    cells = model.cells.items() if hasattr(model, "cells") else [("mono", model.mono)]
    for role, cell in cells:
        graph.add_region(role)
        ids = graph.add_neurons("scx.point", cell.hidden_size, region=role)
        w = cell.weight_hh.detach().numpy()[-len(ids) :]
        dst, src = np.nonzero(w)
        graph.add_connections(ids[src], ids[dst], weights=w[dst, src], type="abstract")
    if optimizer:
        for name, param in model.named_parameters():
            for key, value in optimizer.state.get(param, {}).items():
                graph.data[PREFIX + "adam/" + name + "/" + key] = (
                    value.detach().numpy().reshape(-1)
                )
    save(graph, path, compression=None)


def read(path, with_optimizer=False):
    graph = load(path, limits=LIMITS)
    meta = graph.metadata.get("oneiris", {})
    if meta.get("version") != 1:
        raise ValueError("requires SONAPSE-ONEIRIS SCX extension v1")
    from .train import configuration

    cfg = configuration(meta["config"])
    if type(meta.get("step")) is not int or not 0 <= meta["step"] <= cfg["updates"]:
        raise ValueError("invalid checkpoint progress")
    model = Oneiris(cfg["width"], cfg["architecture"])
    tensors = {}
    for name, ref in model.state_dict().items():
        data = graph.data[PREFIX + "model/" + name]
        if data.shape != tuple(ref.shape) or not np.isfinite(data).all():
            raise ValueError("invalid checkpoint tensor " + name)
        tensors[name] = torch.from_numpy(data.copy())
    model.load_state_dict(tensors)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"]) if with_optimizer else None
    if opt:
        for name, param in model.named_parameters():
            for key in ("step", "exp_avg", "exp_avg_sq"):
                data = graph.data.get(PREFIX + "adam/" + name + "/" + key)
                if data is not None:
                    if not np.isfinite(data).all():
                        raise ValueError("nonfinite optimizer state")
                    shape = () if key == "step" else param.shape
                    opt.state[param][key] = torch.from_numpy(data.copy()).reshape(shape)
    return model, meta, opt
