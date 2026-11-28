"""Compact visual front end trained on current frames with coordinate supervision."""

import torch
from torch import nn


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 48), nn.Tanh(), nn.Linear(48, 2), nn.Tanh()
        )

    def forward(self, images):
        if images.shape[-2:] != (16, 16):
            raise ValueError("visual encoder expects native 16 by 16")
        return self.features(images)


def centroid(images):
    grid = torch.linspace(-1, 1, 16, device=images.device)
    norm = images.sum((-1, -2)).clamp_min(1e-8)
    return torch.stack(
        [
            (images.sum(-2) * grid).sum(-1) / norm,
            (images.sum(-1) * grid).sum(-1) / norm,
        ],
        -1,
    )
