"""Read-only projections over the bounded provenance ledger."""

from collections import defaultdict
import numpy as np

KINDS = (
    "sensory",
    "working",
    "episodic",
    "semantic",
    "procedural",
    "spatial",
    "temporal",
    "prospective",
    "counterfactual",
    "imagined",
)


def recall(session, kind, origin=None):
    if kind not in KINDS or origin not in (None, "observed", "imagined"):
        raise ValueError("unknown memory tier or origin")
    rows = [r for r in session.archive if origin is None or r["source"] == origin]
    if kind == "sensory":
        return [r for r in rows if r["source"] == "observed"][-1:]
    if kind == "working":
        ids = {session.bank_ids[i] for i in session.selected}
        return [r for r in rows if r["id"] in ids]
    if kind == "episodic":
        return rows
    if kind == "temporal":
        return sorted(rows, key=lambda r: r["id"], reverse=True)
    if kind == "spatial":
        pos = session.pos[0].tolist()
        return sorted(
            rows, key=lambda r: sum((x - y) ** 2 for x, y in zip(r["position"], pos))
        )[:8]
    if kind == "imagined":
        return [r for r in rows if r["source"] == "imagined"]
    if kind in ("prospective", "counterfactual"):
        return [r for r in rows if r.get("tier") == kind]
    groups = defaultdict(list)
    for r in rows:
        if kind == "procedural" and "delta" not in r:
            continue
        key = (
            tuple(r["action"])
            if kind == "procedural"
            else tuple(int(v >= 0) for v in r["position"])
        )
        groups[(r["source"], key)].append(r)
    summaries = []
    for (source, key), group in groups.items():
        values = [r["delta" if kind == "procedural" else "position"] for r in group]
        summaries.append(
            dict(
                kind=kind,
                key=key,
                source="derived",
                evidence_origin=source,
                parents=[r["id"] for r in group],
                mean=np.mean(values, axis=0).tolist(),
                count=len(group),
            )
        )
    return summaries
