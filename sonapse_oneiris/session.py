"""Interactive execution with explicit observed and imagined ancestry."""

from collections import deque
import copy
import numpy as np
import torch
from .regulator import Regulator
from .bus import Bus, Packet
from .model import ROLES
from .world import Arena, ACTIONS, frame


class Session:
    def __init__(self, model, seed=159):
        self.model = model.eval()
        self.arena = Arena(seed, 1, "validation")
        self.goal = self.arena.goal.clone()
        self.bank = self.arena.explore(16)
        self.pos = self.arena.observe()
        self.hidden = model.initial(self.pos)
        self.previous = self.pos.clone()
        self.observation = self.pos.clone()
        self.selected = list(range(8, 16))
        self.archive = deque(maxlen=256)
        self.tick = 0
        self.phase = 0
        self.branch = None
        self.log = deque(maxlen=128)
        for idx, row in enumerate(self.bank[0]):
            self.archive.append(
                dict(
                    id=idx,
                    source="observed",
                    position=row[:2].tolist(),
                    action=row[2:4].tolist(),
                    delta=row[4:].tolist(),
                )
            )
        self.last_event_id = None
        self.next_id = 16
        self.bank_ids = list(range(16))
        self.last = {}
        self.regulator = Regulator()
        self.bus = Bus()

    def snapshot(self):
        return (
            self.pos.clone(),
            {k: v.clone() for k, v in self.hidden.items()},
            self.phase,
            list(self.selected),
            dict(self.last),
            self.regulator.previous.copy(),
            dict(self.regulator.values),
            self.previous.clone(),
            copy.deepcopy(self.bus),
            self.goal,
            self.last_event_id,
            self.bank.clone(),
            list(self.bank_ids),
        )

    @torch.no_grad()
    def step(
        self,
        action=1,
        route="hybrid",
        feedback=0.15,
        creative=1.0,
        regulation=1.0,
        lesion="",
        bandwidth=16,
        selection=None,
        observe=False,
        adaptive=False,
        feedback_mode="pixel",
        delay=0,
        unit_lesion=None,
        goal=None,
    ):
        if (
            type(action) is not int
            or action not in range(5)
            or route not in ("hybrid", "pulse", "direct", "off", "attention")
        ):
            raise ValueError("invalid action or routing")
        if lesion not in ("", *ROLES) or not all(
            0 <= x <= 2 for x in (feedback, creative, regulation)
        ):
            raise ValueError("invalid intervention")
        if type(bandwidth) is not int or not 1 <= bandwidth <= 128:
            raise ValueError("bandwidth outside 1..128")
        if unit_lesion is not None and (
            not isinstance(unit_lesion, (tuple, list))
            or len(unit_lesion) != 2
            or unit_lesion[0] not in ROLES
            or type(unit_lesion[1]) is not int
            or not 0 <= unit_lesion[1] < self.model.width
        ):
            raise ValueError("invalid population or neuron index")
        if goal is not None:
            target = torch.as_tensor(goal, dtype=torch.float32)
            if (
                target.shape != (2,)
                or not torch.isfinite(target).all()
                or target.abs().max() > 1
            ):
                raise ValueError("goal must be a bounded coordinate pair")
            self.goal = target.reshape(1, 2)
        if selection is not None:
            if (
                not selection
                or len(selection) > 16
                or any(type(i) is not int or i not in range(16) for i in selection)
            ):
                raise ValueError("select 1..16 observed memories")
            self.selected = list(dict.fromkeys(selection))
        if adaptive:
            regulation *= self.regulator.gain()
        bank = self.bank[:, self.selected]
        start = self.arena.observe() if observe else self.pos
        from .feedback import residual

        sensed = residual(self.model, start, self.previous, feedback_mode, self.phase)
        if type(delay) is not int or not 0 <= delay <= 16:
            raise ValueError("delay must be 0..16 ticks")
        delivered_sources = set()
        bytes_before = self.bus.bytes

        def transport(message):
            for kind, payload in zip(("anchor", "pulse"), message[0].chunk(2)):
                self.bus.send(
                    Packet(
                        "EMC",
                        "IC",
                        kind,
                        tuple(payload.tolist()),
                        self.phase,
                        delay,
                        provenance=tuple(self.bank_ids[i] for i in self.selected),
                    )
                )
            delivered = self.bus.receive(self.phase)
            combined = torch.zeros_like(message)
            for packet in delivered:
                delivered_sources.update(packet.provenance)
                offset = 0 if packet.kind == "anchor" else 6
                combined[0, offset : offset + 6] = message.new_tensor(packet.payload)
            return combined

        pred, self.hidden, value, weights, wave = self.model(
            start,
            ACTIONS[action : action + 1],
            self.goal,
            bank,
            self.hidden,
            route,
            feedback,
            creative,
            regulation,
            lesion,
            bandwidth,
            sensed,
            transport,
            unit_lesion,
        )
        self.previous = start.clone()
        error = None
        if observe:
            self.observation = self.arena.step(ACTIONS[action : action + 1])
            error = (pred - self.observation).norm().item()
            self.pos = self.observation.clone()
        else:
            self.pos = pred
        self.tick += 1
        self.phase += 1
        self.regulator.update(
            weights.flatten().tolist(),
            pred.flatten().tolist(),
            self.goal[0].numpy(),
            error,
            self.phase,
        )
        self.last = dict(
            regulators=self.regulator.values,
            transmitted_bytes=self.bus.bytes - bytes_before,
            pending_packets=len(self.bus.queue),
            weights=weights.flatten().tolist(),
            wave=wave[0, :, 0].tolist(),
            value=value.item(),
            error=error,
            prediction=pred.flatten().tolist(),
        )
        event = dict(
            id=self.next_id,
            source="observed" if observe else "imagined",
            position=self.pos.flatten().tolist(),
            parents=sorted(delivered_sources),
            previous=self.last_event_id,
            error=error,
        )
        if observe:
            row = torch.cat(
                [start, ACTIONS[action : action + 1], self.observation - start], dim=-1
            )
            self.bank = torch.cat([self.bank[:, 1:], row[:, None]], dim=1)
            self.bank_ids = self.bank_ids[1:] + [self.next_id]
            event.update(
                action=ACTIONS[action].tolist(),
                delta=(self.observation - start)[0].tolist(),
                predicted_from=event["parents"],
                parents=[],
            )
        self.last_event_id = self.next_id
        self.next_id += 1
        self.archive.append(event)
        self.log.append(event)
        return self.view()

    @torch.no_grad()
    def view(self):
        return dict(
            tick=self.tick,
            pos=self.pos.flatten().tolist(),
            goal=self.goal.flatten().tolist(),
            image=self.model.pixels(self.pos)[0].tolist(),
            observed=frame(self.observation)[0].tolist(),
            states={k: v.flatten().tolist() for k, v in self.hidden.items()},
            selected=self.selected,
            bank_ids=list(self.bank_ids),
            bank=self.bank[0].tolist(),
            archive=list(self.archive),
            **self.last,
        )

    @torch.no_grad()
    def rollout(self, actions, depth):
        """Imagine one path per action from the same state and frozen memory bank."""
        if type(depth) is not int or not 1 <= depth <= 12:
            raise ValueError("planning depth must be 1..12 ticks")
        count = len(actions)
        pos = self.pos.repeat(count, 1)
        goal = self.goal.repeat(count, 1)
        bank = self.bank[:, self.selected].repeat(count, 1, 1)
        state = {r: h.repeat(count, 1) for r, h in self.hidden.items()}
        trajectory = []
        for _ in range(depth):
            pos, state, value, *_ = self.model(
                pos, actions, goal, bank, state, feedback=0.15
            )
            trajectory.append(pos.tolist())
        score = (pos - goal).norm(dim=-1) + 0.05 * value
        return trajectory, score

    def futures(self, depth=4):
        """Score five constant-action branches without touching external state."""
        trajectory, score = self.rollout(ACTIONS, depth)
        return dict(
            source="imagined",
            start=self.pos[0].tolist(),
            goal=self.goal[0].tolist(),
            path=trajectory,
            score=score.tolist(),
            chosen=int(score.argmin()),
        )

    def consolidate(self):
        branch = self.futures()
        parents = [self.bank_ids[i] for i in self.selected]
        for action in range(len(ACTIONS)):
            self.archive.append(
                dict(
                    id=self.next_id,
                    source="imagined",
                    parents=list(parents),
                    tier="prospective"
                    if action == branch["chosen"]
                    else "counterfactual",
                    action=ACTIONS[action].tolist(),
                    position=branch["path"][-1][action],
                    trajectory=[step[action] for step in branch["path"]],
                    score=branch["score"][action],
                )
            )
            self.next_id += 1
        return self.view()

    def edit_memory(self, slot, content):
        if type(slot) is not int or slot not in range(16):
            raise ValueError("invalid source slot")
        row = torch.as_tensor(content, dtype=torch.float32)
        if row.shape != (6,) or not torch.isfinite(row).all() or row.abs().max() > 2:
            raise ValueError("six bounded content values required")
        parent = self.bank_ids[slot]
        self.bank = self.bank.clone()
        self.bank[0, slot] = row
        self.bank_ids = list(self.bank_ids)
        self.bank_ids[slot] = self.next_id
        self.archive.append(
            dict(
                id=self.next_id,
                source="imagined",
                modality="edited memory",
                position=row[:2].tolist(),
                action=row[2:4].tolist(),
                delta=row[4:].tolist(),
                parents=[parent],
            )
        )
        self.next_id += 1
        return self.view()

    def import_sensory(self, positions, modality):
        if modality not in ("image", "video", "webcam", "audio", "microphone"):
            raise ValueError("unsupported local sensory input")
        xy = np.asarray(positions, dtype=np.float32)
        if xy.shape != (17, 2) or not np.isfinite(xy).all() or np.abs(xy).max() > 1:
            raise ValueError("expected 17 bounded sensory coordinates")
        points = torch.from_numpy(xy.copy())
        self.bank = torch.cat(
            [points[:-1], torch.zeros(16, 2), points.diff(dim=0)], dim=1
        )[None]
        self.bank_ids = []
        for row in self.bank[0]:
            self.bank_ids.append(self.next_id)
            self.archive.append(
                dict(
                    id=self.next_id,
                    source="observed",
                    modality=modality,
                    position=row[:2].tolist(),
                    action=[0, 0],
                    delta=row[4:].tolist(),
                )
            )
            self.next_id += 1
        self.pos = points[-1:].clone()
        self.last_event_id = None
        self.previous = self.pos.clone()
        self.hidden = self.model.initial(self.pos)
        self.observation = self.pos.clone()
        self.branch = None
        self.bus = Bus()
        self.last = {}
        return self.view()

    def mark(self):
        self.branch = self.snapshot()

    def restore(self):
        if self.branch is None:
            raise ValueError("save a branch first")
        (
            self.pos,
            self.hidden,
            self.phase,
            self.selected,
            self.last,
            previous,
            values,
            self.previous,
            bus,
            self.goal,
            self.last_event_id,
            self.bank,
            self.bank_ids,
        ) = self.branch
        self.bus = copy.deepcopy(bus)
        self.regulator.previous = previous.copy()
        self.regulator.values = dict(values)
        # Wall-clock event IDs stay monotonic across restoration.
        self.pos = self.pos.clone()
        self.hidden = {k: v.clone() for k, v in self.hidden.items()}
