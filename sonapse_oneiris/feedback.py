"""Bounded feedback interventions used by the interactive model."""

import torch

MODES = (
    "disabled",
    "latent",
    "pixel",
    "symbolic",
    "multimodal",
    "delayed",
    "corrupted",
    "adaptive",
)


def residual(model, pos, previous, mode, tick):
    if mode not in MODES:
        raise ValueError("unknown feedback mode")
    pixel = model.pixels.centroid(pos) - pos
    latent = previous - pos
    symbolic = (pos * 7.5).round() / 7.5 - pos
    if mode == "disabled":
        return torch.zeros_like(pos)
    if mode == "latent":
        return latent
    if mode == "symbolic":
        return symbolic
    if mode == "multimodal":
        return (pixel + symbolic + latent) / 3
    if mode == "delayed":
        return model.pixels.centroid(previous) - previous
    if mode == "adaptive":
        return pixel * torch.exp(-4 * pixel.norm(dim=-1, keepdim=True))
    if mode == "corrupted":
        generator = torch.Generator().manual_seed(tick)
        return (pixel + torch.randn(pos.shape, generator=generator) * 0.12).clamp(-1, 1)
    return pixel
