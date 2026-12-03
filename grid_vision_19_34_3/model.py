# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SepBlock(nn.Module):
    """Depthwise-separable block to make CPU training/inference less expensive."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                      groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class GridDetector(nn.Module):
    """Whole-image U-Net-like detector.

    Input is a normalized three-channel model tensor [B,3,512,512]. Its
    representation (sRGB or normalized CIELAB) is recorded in checkpoint
    metadata; preprocessing is performed outside the neural network. Outputs
    are at 1/2 image resolution:
      heatmap logits [B,1,256,256], auxiliary normalized row/column index fields,
    and board-size logits [B,3] for 9, 13, 19. The auxiliary row/column heads are
    trained as multitask regularizers; the current inference decoder does not use
    them for point assignment and instead fits the global lattice to heatmap peaks.
    """
    def __init__(self, in_channels: int = 3, base: int = 8):
        super().__init__()
        self.stem = ConvBNAct(in_channels, base)
        self.down1 = SepBlock(base, base * 2, 2)       # 256
        self.down2 = SepBlock(base * 2, base * 3, 2)   # 128
        self.down3 = SepBlock(base * 3, base * 4, 2)   # 64
        self.down4 = SepBlock(base * 4, base * 6, 2)   # 32
        self.bottleneck = SepBlock(base * 6, base * 8, 1)
        self.decode3 = SepBlock(base * 8 + base * 4, base * 4, 1)  # 64
        self.decode2 = SepBlock(base * 4 + base * 3, base * 3, 1)  # 128
        self.decode1 = SepBlock(base * 3 + base * 2, base * 2, 1)  # 256
        self.heatmap_head = nn.Conv2d(base * 2, 1, 1)
        self.row_head = nn.Conv2d(base * 2, 1, 1)
        self.col_head = nn.Conv2d(base * 2, 1, 1)
        self.size_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(base * 8, base * 4), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Linear(base * 4, 3),
        )

    def forward(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected [B,3,H,W], got {tuple(x.shape)}")
        if x.shape[-2:] != (512, 512):
            raise ValueError("GridDetector expects 512x512 letterboxed input")
        s = self.stem(x)
        d1 = self.down1(s)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        b = self.bottleneck(d4)
        u3 = F.interpolate(b, size=d3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.decode3(torch.cat((u3, d3), dim=1))
        u2 = F.interpolate(u3, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.decode2(torch.cat((u2, d2), dim=1))
        u1 = F.interpolate(u2, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.decode1(torch.cat((u1, d1), dim=1))
        return (self.heatmap_head(u1), torch.sigmoid(self.row_head(u1)),
                torch.sigmoid(self.col_head(u1)), self.size_head(b))


def load_grid_checkpoint(path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = GridDetector(**payload.get("model_config", {}))
    model.load_state_dict(payload["model_state_dict"])
    return model, payload
