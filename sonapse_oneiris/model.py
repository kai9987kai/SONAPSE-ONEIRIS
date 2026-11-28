"""Differentiable local memories, coherent carriers, five plastic recurrent populations."""

import math
import torch
from torch import nn

ROLES = ("EMC", "IC", "CEC", "ARC", "COG")


class MemoryGraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(4, 8, bias=False)
        self.priority = nn.Linear(6, 1)
        self.demix = nn.Linear(6, 6, bias=False)
        nn.init.eye_(self.demix.weight)

    def forward(self, bank, pos, action, route="hybrid", bandwidth=16):
        n = bank.shape[1]
        if not 1 <= n <= 64 or not 1 <= bandwidth <= 128:
            raise ValueError("memory or channel cap exceeded")
        q = torch.cat((pos, action), -1)
        keys = self.key(bank[..., :4])
        scores = -(keys - self.key(q)[:, None]).square().sum(-1)
        conventional = route == "attention"
        if not conventional:
            scores = scores + self.priority(bank).squeeze(-1).tanh()
        weight = scores.softmax(-1)
        direct = (weight[..., None] * bank).sum(1)
        t = torch.arange(bandwidth, device=pos.device) + 0.5
        freq = torch.arange(n, device=pos.device)[:, None] + 1
        carrier = math.sqrt(2) * torch.cos(math.pi * freq * t / bandwidth)
        wave = torch.einsum("bnc,nt->btc", bank, carrier) / math.sqrt(n)
        recovered = (
            torch.einsum("btc,nt->bnc", wave, carrier) * math.sqrt(n) / bandwidth
        )
        assoc = self.demix((weight[..., None] * recovered).sum(1))
        if route == "pulse":
            direct = torch.zeros_like(direct)
        if route in ("direct", "attention", "off"):
            assoc = torch.zeros_like(assoc)
        if route == "off":
            direct = torch.zeros_like(direct)
        return torch.cat([direct, assoc], -1), weight, wave


class Pixels(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 32))

    def forward(self, pos):
        x, y = self.decode(pos).chunk(2, -1)
        return x.sigmoid().unsqueeze(-2) * y.sigmoid().unsqueeze(-1)

    def centroid(self, pos):
        image = self(pos)
        grid = torch.linspace(-1, 1, 16, device=pos.device)
        total = image.sum((-1, -2)).clamp_min(1e-8)
        return torch.stack(
            [
                (image.sum(-2) * grid).sum(-1) / total,
                (image.sum(-1) * grid).sum(-1) / total,
            ],
            -1,
        )


class Oneiris(nn.Module):
    def __init__(self, width=12, architecture="five"):
        super().__init__()
        if not 4 <= width <= 64 or architecture not in (
            "five",
            "rnn",
            "gru",
            "lstm",
            "esn",
        ):
            raise ValueError("unsupported architecture or width")
        self.width, self.architecture = width, architecture
        self.pixels = Pixels()
        self.graft = MemoryGraft()
        if architecture == "five":
            self.cells = nn.ModuleDict(
                {
                    r: nn.GRUCell(k, width)
                    for r, k in zip(
                        ROLES, [12, 8 + 4 * width, 4 + width, 4 + width, 4 + width]
                    )
                }
            )
            self.read = nn.Linear(width, 2)
            self.value = nn.Linear(width, 1)
        else:
            size = {"gru": 3, "rnn": 5, "esn": 5, "lstm": 2}[architecture] * width
            cell = {"gru": nn.GRUCell, "lstm": nn.LSTMCell}.get(
                architecture, nn.RNNCell
            )
            self.mono = cell(20, size)
            if architecture == "esn":
                self.mono.requires_grad_(False)
            self.read = nn.Linear(size, 2)
            self.value = nn.Linear(size, 1)

    def initial(self, pos):
        if self.architecture == "five":
            return {r: pos.new_zeros(len(pos), self.width) for r in ROLES}
        h = pos.new_zeros(len(pos), self.mono.hidden_size)
        return {"mono": h, "cell": h.clone()}

    def forward(
        self,
        pos,
        action,
        goal,
        bank,
        state,
        route="hybrid",
        feedback=0.0,
        creative=1.0,
        regulation=1.0,
        lesion="",
        bandwidth=16,
        sensory_residual=None,
        transport=None,
        unit_lesion=None,
    ):
        message, weights, wave = self.graft(bank, pos, action, route, bandwidth)
        if transport is not None:
            message = transport(message)
        error = feedback * (
            self.pixels.centroid(pos) - pos
            if sensory_residual is None
            else sensory_residual
        )
        gap = goal - pos
        if self.architecture == "five":
            nxt = {}

            def update(role, inputs, rate):
                old = state[role]
                new = self.cells[role](torch.cat(inputs, -1), old)
                nxt[role] = (
                    torch.zeros_like(old) if role == lesion else old.lerp(new, rate)
                )
                if unit_lesion and unit_lesion[0] == role:
                    gate = torch.ones_like(old)
                    gate[:, unit_lesion[1]] = 0
                    nxt[role] = nxt[role] * gate
                return nxt[role]

            mem = update("EMC", [message], 0.8)
            arc = update("ARC", [gap, error, mem], 0.55) * regulation
            cec = update("CEC", [gap, action, arc], 0.75) * creative
            cog = update("COG", [gap, action, state["IC"]], 0.85)
            hidden = update("IC", [pos, action, gap, error, mem, arc, cec, cog], 1.0)
            value = self.value(cog).squeeze(-1)
        else:
            x = torch.cat([message, pos, action, gap, error], -1)
            if self.architecture == "lstm":
                hidden, cell = self.mono(x, (state["mono"], state["cell"]))
            else:
                hidden, cell = self.mono(x, state["mono"]), state["cell"]
            nxt = {"mono": hidden, "cell": cell}
            value = self.value(hidden).squeeze(-1)
        predicted = (pos + 0.4 * self.read(hidden).tanh()).clamp(-1, 1)
        return predicted, nxt, value, weights, wave
