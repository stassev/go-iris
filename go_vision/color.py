# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

"""Shared deterministic color-space preprocessing for state-model inputs."""

import torch


def _rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert channel-first sRGB in [0,1] to normalized CIELAB (D65/2°).

    The output channels are L*/100, a*/128, b*/128. The implementation is
    identical for training, evaluation, and inference and is differentiable,
    although model inputs themselves do not require gradients.

    Accepted shapes are [3,H,W] and [B,3,H,W].
    """
    if rgb.ndim not in (3, 4):
        raise ValueError(f"RGB tensor must be [3,H,W] or [B,3,H,W], got {tuple(rgb.shape)}")
    channel_dim = rgb.ndim - 3
    if rgb.shape[channel_dim] != 3:
        raise ValueError(f"RGB tensor must have exactly 3 channels, got {tuple(rgb.shape)}")
    rgb = rgb.clamp(0.0, 1.0)
    linear = torch.where(rgb <= 0.04045, rgb / 12.92,
                         ((rgb + 0.055) / 1.055).pow(2.4))
    r, g, b = torch.unbind(linear, dim=channel_dim)

    # IEC sRGB -> CIE XYZ, D65 reference white (2-degree observer).
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > epsilon, torch.clamp_min(t, 1e-12).pow(1.0 / 3.0),
                           (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    lightness = 116.0 * fy - 16.0
    a_axis = 500.0 * (fx - fy)
    b_axis = 200.0 * (fy - fz)
    return torch.stack((lightness / 100.0, a_axis / 128.0, b_axis / 128.0), dim=channel_dim)


def convert_input_color(image: torch.Tensor, color_space: str = "rgb") -> torch.Tensor:
    """Convert a 3- or 6-channel input tensor, where each view is RGB or Lab.

    ``image`` is channel-first CHW or BCHW and normalized sRGB in [0,1]. For
    six channels, the first three are the sharp view and the last three the
    blurred view. In Lab mode each view is converted independently using the
    same D65 conversion and normalization.
    """
    mode = str(color_space).lower()
    if mode not in ("rgb", "lab"):
        raise ValueError(f"Unsupported color space {color_space!r}; choose 'rgb' or 'lab'")
    if image.ndim not in (3, 4):
        raise ValueError(f"Image tensor must be CHW or BCHW, got {tuple(image.shape)}")
    channel_dim = image.ndim - 3
    channels = image.shape[channel_dim]
    if channels not in (3, 6):
        raise ValueError(f"Expected 3 sharp channels or 6 sharp+blurred channels, got {channels}")
    if mode == "rgb":
        return image
    pieces = []
    for start in range(0, channels, 3):
        view = image.narrow(channel_dim, start, 3)
        pieces.append(_rgb_to_lab(view))
    return torch.cat(pieces, dim=channel_dim)
