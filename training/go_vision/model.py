# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .framing import nearest_odd_pixels, rectified_grid_geometry

# Patch width is supplied in canonical-image pixels. Odd sizes center precisely
# on the target pixel; the 25..129 limits cover 1.0..5.33 reference grid spacings
# while preventing accidentally excessive CPU memory/compute requests.
MIN_PATCH_SIZE_PIXELS = 25
MAX_PATCH_SIZE_PIXELS = 129


class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SeparableBlock(nn.Module):
    """Depthwise-separable convolution keeps CPU inference/training inexpensive."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                      groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class GridResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation,
                               dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + residual)


class GoBoardStateNet(nn.Module):
    """Predict board states and empty-point occlusion from a rectified image.

    Input: [B, 3, 512, 512] (sharp view) or [B, 6, 512, 512]
    (sharp view followed by blurred view). Color-space conversion is performed
    before the model, consistently by the train/evaluate/inference pipelines.
    Outputs for configured board_size N:
      state logits:     [B, 3, N, N] (empty, black, white)
      occlusion logits: [B, N, N] (board-plane evidence blocked by a stone)

    The patch encoder samples a crop with fixed physical extent in grid-cell units
    at every known intersection. In cell_native mode, the odd-pixel crop is passed
    directly to the CNN, so separate board-size-specific models may use different
    patch raster dimensions while adaptive pooling keeps the convolutional weights
    identical in structure. Compatibility modes support older resampled inputs. A
    second CNN mixes neighboring grid features, helping distinguish
    a foreground stone intruding into a neighboring *empty* intersection. Newer
    checkpoints can also condition the patch encoder and grid CNN on projection
    geometry derived from source-image grid points. Optional paired-input modes
    can either concatenate the ground-centred and displaced crops into one encoder
    or process them with independent two-branch encoders and fuse their embeddings.
    """
    def __init__(self, board_size: int = 19, channels: int = 6,
                 patch_size: int = 57, patch_stride: int = 24,
                 grid_first: float = 68.0, grid_last: float = 444.0,
                 embedding_dim: int = 48, grid_channels: int = 64,
                 geometry_channels: int = 0, position_channels: int = 0,
                 encoder_width: int = 40, geometry_schema_version: int = 1,
                 patch_span_cells: float | None = None,
                 patch_sampling_mode: str = "cell_scaled",
                 patch_displacement_enabled: bool = False,
                 patch_input_mode: str = "single",
                 rectified_size: int = 512,
                 rectified_border_cells: float | None = None):
        super().__init__()
        if not isinstance(patch_size, int) or isinstance(patch_size, bool):
            raise ValueError("patch_size must be an odd integer number of pixels")
        if not MIN_PATCH_SIZE_PIXELS <= patch_size <= MAX_PATCH_SIZE_PIXELS:
            raise ValueError(
                f"patch_size must be between {MIN_PATCH_SIZE_PIXELS} and {MAX_PATCH_SIZE_PIXELS} pixels")
        if patch_size % 2 == 0:
            raise ValueError("patch_size must be odd so the patch is centered on a pixel")
        if patch_stride < 1:
            raise ValueError("patch_stride must be positive")
        self.board_size = board_size
        self.channels = channels
        self.patch_size = patch_size
        self.grid_first = float(grid_first)
        self.grid_last = float(grid_last)
        # patch_stride is the reference spacing (24px) that defines the patch's
        # extent in grid-cell units. The actual canonical grid pitch depends on N.
        self.patch_stride = patch_stride
        self.patch_span_cells = (float(patch_span_cells) if patch_span_cells is not None
                                 else float(patch_size - 1) / float(patch_stride))
        if not 0.5 <= self.patch_span_cells <= 8.0:
            raise ValueError("patch_span_cells must be in [0.5, 8.0]")
        self.patch_sampling_mode = str(patch_sampling_mode)
        if self.patch_sampling_mode not in ("cell_native", "cell_scaled", "reference_scaled"):
            raise ValueError("patch_sampling_mode must be 'cell_native', 'cell_scaled', or 'reference_scaled'")
        if self.patch_sampling_mode == "cell_native":
            expected_native = nearest_odd_pixels(self.patch_span_cells *
                ((self.grid_last - self.grid_first) / float(self.board_size - 1)))
            if self.patch_size != expected_native:
                raise ValueError(
                    "cell_native patch_size must equal the native odd-pixel crop width "
                    f"for this board/framing: expected {expected_native}, got {self.patch_size}")
        self.patch_displacement_enabled = bool(patch_displacement_enabled)
        self.patch_input_mode = str(patch_input_mode)
        if self.patch_input_mode not in ("single", "paired", "two_branch"):
            raise ValueError("patch_input_mode must be 'single', 'paired', or 'two_branch'")
        if self.patch_input_mode in ("paired", "two_branch"):
            if not self.patch_displacement_enabled:
                raise ValueError(f"{self.patch_input_mode} patch input requires patch_displacement_enabled=True")
            if int(channels) != 3:
                raise ValueError(
                    f"{self.patch_input_mode} patch input requires sharp-only three-channel image input; "
                    "blurred view is not supported")
        # For paired mode one encoder receives six concatenated channels. In
        # two_branch mode two independent three-channel encoders each receive
        # one view; the fusion layer combines their embeddings downstream.
        self.patch_encoder_input_channels = int(channels) * (2 if self.patch_input_mode == "paired" else 1)
        self.patch_branch_count = 2 if self.patch_input_mode == "two_branch" else 1
        self.patch_encoder_total_input_channels = (
            int(channels) * 2 if self.patch_input_mode in ("paired", "two_branch") else int(channels))
        self.rectified_size = int(rectified_size)
        self.rectified_border_cells = (float(rectified_border_cells)
                                       if rectified_border_cells is not None else None)
        if self.rectified_size != 512:
            raise ValueError("The state network currently requires 512x512 rectified images")
        if not (0.0 <= self.grid_first < self.grid_last < 512.0):
            raise ValueError(f"Invalid rectified grid bounds: {self.grid_first}..{self.grid_last}")
        if self.rectified_border_cells is not None:
            expected_first, expected_last, _expected_pitch = rectified_grid_geometry(
                int(board_size), border_cells=self.rectified_border_cells,
                rectified_size=self.rectified_size)
            if (abs(self.grid_first - expected_first) > 1e-3
                    or abs(self.grid_last - expected_last) > 1e-3):
                raise ValueError(
                    "Checkpoint rectified grid bounds do not match its saved per-side border: "
                    f"expected {expected_first:.4f}..{expected_last:.4f} for "
                    f"{self.rectified_border_cells:.4f} cells/side, found "
                    f"{self.grid_first:.4f}..{self.grid_last:.4f}")
        self.embedding_dim = int(embedding_dim)
        self.grid_channels = int(grid_channels)
        self.geometry_channels = int(geometry_channels)
        self.geometry_schema_version = int(geometry_schema_version)
        self.position_channels = int(position_channels)
        if self.geometry_schema_version not in (1, 2, 3):
            raise ValueError(f"Unsupported geometry_schema_version {self.geometry_schema_version}")
        if self.geometry_schema_version in (2, 3) and self.geometry_channels not in (0, 8):
            raise ValueError(f"geometry schema v{self.geometry_schema_version} requires eight conditioning channels")
        if self.patch_displacement_enabled and (self.geometry_channels != 8 or self.geometry_schema_version != 3):
            raise ValueError("patch displacement requires eight-channel physical-parallax geometry schema v3")
        self.encoder_width = int(encoder_width)
        if self.geometry_channels < 0:
            raise ValueError("geometry_channels must be non-negative")
        if self.position_channels not in (0, 3):
            raise ValueError("position_channels must be 0 or 3 (interior, edge, corner)")
        if self.embedding_dim < 8:
            raise ValueError("embedding_dim must be at least 8")
        if self.encoder_width < 16:
            raise ValueError("encoder_width must be at least 16")
        def make_patch_encoder(input_channels: int) -> nn.Sequential:
            return nn.Sequential(
                ConvBNAct(input_channels, 12, 3, 2),
                SeparableBlock(12, 20, 2),
                SeparableBlock(20, 28, 2),
                SeparableBlock(28, self.encoder_width, 2),
                # Keep coarse spatial layout instead of global average pooling:
                # a foreground stone's position inside the crop matters.
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(self.encoder_width * 4 * 4, embedding_dim),
                nn.ReLU(inplace=True),
            )

        if self.patch_input_mode == "two_branch":
            # Independent towers can specialize: the ground-centred branch
            # preserves intersection/context evidence, while the displaced
            # branch can learn raised-stone appearance. Their embeddings are
            # fused back to embedding_dim so the grid-side network is unchanged.
            self.ground_encoder = make_patch_encoder(3)
            self.displaced_encoder = make_patch_encoder(3)
            self.patch_fusion = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.ReLU(inplace=True),
            )
        else:
            # Preserve the exact module names and parameter shapes for legacy
            # single/paired checkpoints.
            self.encoder = make_patch_encoder(self.patch_encoder_input_channels)
        self.conditioning_channels = self.geometry_channels + self.position_channels
        if self.conditioning_channels:
            # Zero-initialized final layer makes the initial FiLM transform the
            # identity. Local geometry and the categorical interior/edge/corner
            # identity can then be learned without disrupting visual features.
            film_hidden = max(24, embedding_dim)
            self.geometry_film = nn.Sequential(
                nn.Linear(self.conditioning_channels, film_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(film_hidden, embedding_dim * 2),
            )
            nn.init.zeros_(self.geometry_film[-1].weight)
            nn.init.zeros_(self.geometry_film[-1].bias)
        else:
            # Keep the historical attribute name for backward checkpoint loading.
            self.geometry_film = None
        self.grid_in = ConvBNAct(embedding_dim + 2 + self.geometry_channels + self.position_channels,
                                 grid_channels, 3, 1)
        self.grid_blocks = nn.Sequential(
            GridResidualBlock(grid_channels, dilation=1),
            GridResidualBlock(grid_channels, dilation=2),
            GridResidualBlock(grid_channels, dilation=1),
        )
        self.state_classifier = nn.Conv2d(grid_channels, 3, kernel_size=1)
        self.occlusion_classifier = nn.Conv2d(grid_channels, 1, kernel_size=1)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, board_size),
            torch.linspace(-1.0, 1.0, board_size), indexing="ij")
        self.register_buffer("coord_grid", torch.stack((xx, yy), dim=0), persistent=False)
        if self.position_channels:
            row_boundary = (torch.arange(board_size) == 0) | (torch.arange(board_size) == board_size - 1)
            col_boundary = (torch.arange(board_size) == 0) | (torch.arange(board_size) == board_size - 1)
            rr, cc = torch.meshgrid(row_boundary, col_boundary, indexing="ij")
            corner = rr & cc
            edge = rr ^ cc
            interior = ~(rr | cc)
            # One-hot position class per intersection: interior, non-corner edge, corner.
            position_grid = torch.stack((interior, edge, corner), dim=0).to(torch.float32)
            self.register_buffer("position_grid", position_grid, persistent=False)
        else:
            self.register_buffer("position_grid", torch.empty((0, board_size, board_size)), persistent=False)

    def forward(self, x: torch.Tensor, geometry: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"Expected [B,{self.channels},H,W], got {tuple(x.shape)}")
        b, ch, h, w = x.shape
        if h < 2 or w < 2:
            raise ValueError(f"Input image is too small: {(h, w)}")
        n = self.board_size
        if self.geometry_channels:
            if geometry is None:
                raise ValueError(
                    f"This checkpoint requires {self.geometry_channels} projection-geometry channels; "
                    "derive them from the fitted/annotated grid and pass geometry=[B,C,N,N].")
            if tuple(geometry.shape) != (b, self.geometry_channels, n, n):
                raise ValueError(
                    f"Expected geometry shape {(b, self.geometry_channels, n, n)}, got {tuple(geometry.shape)}")
            geometry = geometry.to(device=x.device, dtype=x.dtype)
        elif geometry is not None:
            raise ValueError("Geometry was supplied to a checkpoint configured without geometry channels")
        position = None
        if self.position_channels:
            position = self.position_grid.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        pitch = (self.grid_last - self.grid_first) / float(n - 1)
        centers = self.grid_first + torch.arange(n, device=x.device, dtype=x.dtype) * pitch
        # cell_native: crop the true per-board-size pixel window directly for
        # the CNN. Separate board-size checkpoints may therefore receive
        # different spatial input dimensions (e.g. 89/69/51px), while covering
        # the same physical span in grid-cell units. AdaptiveAvgPool2d in the
        # encoder keeps convolutional weights shared and size-independent.
        # cell_scaled: v19.28-v19.29 compatibility; take the same native source
        # extent but resample it to the fixed patch_size raster.
        # reference_scaled: preserve earlier reference-grid sampling.
        if self.patch_sampling_mode == "cell_native":
            native_patch_px = nearest_odd_pixels(self.patch_span_cells * float(pitch))
            if native_patch_px != self.patch_size:
                raise RuntimeError(
                    f"Native patch width changed: checkpoint expects {self.patch_size}px, "
                    f"current framing requires {native_patch_px}px")
            radius = self.patch_size // 2
            offsets = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        elif self.patch_sampling_mode == "cell_scaled":
            native_patch_px = nearest_odd_pixels(self.patch_span_cells * float(pitch))
            half_extent_px = (native_patch_px - 1.0) / 2.0
            offsets = torch.linspace(-half_extent_px, half_extent_px, self.patch_size,
                                     device=x.device, dtype=x.dtype)
        else:
            offsets = (torch.linspace(-(self.patch_size - 1) / 2.0,
                                      (self.patch_size - 1) / 2.0,
                                      self.patch_size, device=x.device, dtype=x.dtype)
                       * (pitch / float(self.patch_stride)))
        ground_center_x = centers.view(1, 1, n).expand(b, n, n)
        ground_center_y = centers.view(1, n, 1).expand(b, n, n)
        displaced_center_x = ground_center_x
        displaced_center_y = ground_center_y
        if self.patch_displacement_enabled:
            # Schema-v3 signed displacement is measured in rectified grid cells.
            # Shift the second/only local crop to the expected raised-stone
            # centre, but retain the original row/column identity and target.
            displaced_center_x = ground_center_x + geometry[:, 4] * pitch
            displaced_center_y = ground_center_y + geometry[:, 5] * pitch

        def sample_patch_set(center_x: torch.Tensor,
                             center_y: torch.Tensor) -> torch.Tensor:
            patch_x = (center_x.unsqueeze(-1).unsqueeze(-1)
                       + offsets.view(1, 1, 1, 1, self.patch_size))
            patch_y = (center_y.unsqueeze(-1).unsqueeze(-1)
                       + offsets.view(1, 1, 1, self.patch_size, 1))
            patch_x = patch_x.expand(b, n, n, self.patch_size, self.patch_size)
            patch_y = patch_y.expand(b, n, n, self.patch_size, self.patch_size)
            gx = patch_x * (2.0 / max(w - 1, 1)) - 1.0
            gy = patch_y * (2.0 / max(h - 1, 1)) - 1.0
            sampling_grid = torch.stack((gx, gy), dim=-1).reshape(
                b, n * n * self.patch_size, self.patch_size, 2)
            sampled = F.grid_sample(x, sampling_grid, mode="bilinear",
                                    padding_mode="border", align_corners=True)
            sampled = sampled.reshape(b, ch, n * n, self.patch_size, self.patch_size)
            return sampled.permute(0, 2, 1, 3, 4).contiguous().view(
                b * n * n, ch, self.patch_size, self.patch_size)

        if self.patch_input_mode in ("paired", "two_branch"):
            ground_patches = sample_patch_set(ground_center_x, ground_center_y)
            displaced_patches = sample_patch_set(displaced_center_x, displaced_center_y)
            if self.patch_input_mode == "paired":
                # One encoder jointly processes six concatenated channels.
                patches = torch.cat((ground_patches, displaced_patches), dim=1)
                features = self.encoder(patches)
            else:
                # Two independent encoders process corresponding three-channel
                # crops. Concatenate their embeddings, then project back to the
                # original embedding width before the unchanged grid-side CNN.
                ground_features = self.ground_encoder(ground_patches)
                displaced_features = self.displaced_encoder(displaced_patches)
                features = self.patch_fusion(torch.cat(
                    (ground_features, displaced_features), dim=1))
        else:
            patches = sample_patch_set(displaced_center_x, displaced_center_y)
            features = self.encoder(patches)
        features = features.view(b, self.board_size, self.board_size, self.embedding_dim)
        features = features.permute(0, 3, 1, 2).contiguous()
        if self.conditioning_channels:
            condition_parts = []
            if geometry is not None:
                condition_parts.append(geometry.permute(0, 2, 3, 1).contiguous().view(
                    b * n * n, self.geometry_channels))
            if position is not None:
                condition_parts.append(position.permute(0, 2, 3, 1).contiguous().view(
                    b * n * n, self.position_channels))
            node_conditioning = torch.cat(condition_parts, dim=1)
            gamma, beta = self.geometry_film(node_conditioning).chunk(2, dim=1)
            gamma = torch.tanh(gamma).view(b, n, n, self.embedding_dim).permute(0, 3, 1, 2)
            beta = torch.tanh(beta).view(b, n, n, self.embedding_dim).permute(0, 3, 1, 2)
            features = features * (1.0 + gamma) + beta
        coords = self.coord_grid.to(dtype=features.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        grid_inputs = [features, coords]
        if geometry is not None:
            grid_inputs.append(geometry)
        if position is not None:
            grid_inputs.append(position)
        grid_features = self.grid_in(torch.cat(grid_inputs, dim=1))
        grid_features = self.grid_blocks(grid_features)
        return self.state_classifier(grid_features), self.occlusion_classifier(grid_features).squeeze(1)


def model_from_checkpoint(checkpoint, map_location="cpu"):
    payload = torch.load(checkpoint, map_location=map_location, weights_only=False)
    config = dict(payload.get("model_config", {}))
    # Checkpoints from before projection-geometry conditioning omit this field.
    # Keep them loadable with their original 65px/no-geometry architecture.
    config.setdefault("geometry_channels", 0)
    # Checkpoints before v19.24 used the original twelve-channel layout.
    config.setdefault("geometry_schema_version", 1)
    config.setdefault("position_channels", 0)
    config.setdefault("encoder_width", 40)
    config.setdefault("patch_size", 65)
    config.setdefault("patch_span_cells", float(config.get("patch_size", 65) - 1) / float(config.get("patch_stride", 24)))
    # Older checkpoints treated patch_size as a reference-grid raster and
    # continuously scaled its coordinates by actual grid pitch / patch_stride.
    # Preserve that exact sampling. v19.28+ checkpoints explicitly save their
    # cell-scaled native crop and fixed network raster separately.
    config.setdefault("patch_sampling_mode", "cell_scaled" if "patch_span_cells" in payload.get("model_config", {}) else "reference_scaled")
    config.setdefault("patch_displacement_enabled", False)
    config.setdefault("patch_input_mode", "single")
    config.setdefault("rectified_size", 512)
    config.setdefault("rectified_border_cells", None)
    if ("grid_first" not in config or "grid_last" not in config
            or not (0.0 <= float(config["grid_first"]) < float(config["grid_last"]) < 512.0)):
        raise ValueError(
            "This checkpoint predates the supported rectified grid-coordinate layout. "
            "Train a fresh model with the current prepared dataset."
        )
    model = GoBoardStateNet(**config)
    model.load_state_dict(payload["model_state_dict"])
    return model, payload
