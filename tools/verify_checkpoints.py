#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Load and validate the four checkpoints expected by the NN web application."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go_vision.model import model_from_checkpoint  # noqa: E402
from grid_vision_19_34_3.model import load_grid_checkpoint  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=ROOT / "models/grid-19.34.3/best.pt")
    parser.add_argument("--state-9", type=Path, default=ROOT / "models/state-9/best.pt")
    parser.add_argument("--state-13", type=Path, default=ROOT / "models/state-13/best.pt")
    parser.add_argument("--state-19", type=Path, default=ROOT / "models/state-19/best.pt")
    args = parser.parse_args()

    args.grid = args.grid.expanduser().resolve()
    args.state_9 = args.state_9.expanduser().resolve()
    args.state_13 = args.state_13.expanduser().resolve()
    args.state_19 = args.state_19.expanduser().resolve()
    paths = [("grid 19.34.3", args.grid), ("state 9×9", args.state_9),
             ("state 13×13", args.state_13), ("state 19×19", args.state_19)]
    missing = [str(path) for _label, path in paths if not path.is_file()]
    if missing:
        parser.error("missing checkpoint(s): " + "; ".join(missing))

    torch.set_num_threads(1)
    grid, payload = load_grid_checkpoint(args.grid, map_location="cpu")
    if payload.get("model_config") != {"in_channels": 3, "base": 8}:
        raise SystemExit(f"Unexpected 19.34.3 grid model configuration: {payload.get('model_config')!r}")
    grid_color_space = str(payload.get("input_color_space", "rgb")).strip().lower()
    if grid_color_space not in ("rgb", "lab"):
        raise SystemExit(f"Unsupported grid checkpoint input_color_space: {grid_color_space!r}")
    grid.eval()
    print(f"OK {paths[0][0]}: {args.grid} · {sum(p.numel() for p in grid.parameters()):,} parameters · input={grid_color_space} · SHA256 {sha256(args.grid)}")

    for size, path in ((9, args.state_9), (13, args.state_13), (19, args.state_19)):
        model, state_payload = model_from_checkpoint(path, map_location="cpu")
        if int(model.board_size) != size:
            raise SystemExit(f"{path} contains a {model.board_size}×{model.board_size} classifier, expected {size}×{size}")
        model.eval()
        print(
            f"OK state {size}×{size}: {path} · {sum(p.numel() for p in model.parameters()):,} parameters · "
            f"geometry_schema={model.geometry_schema_version} · geometry_channels={model.geometry_channels} · "
            f"patch_mode={model.patch_input_mode} · SHA256 {sha256(path)}"
        )
    print("All checkpoint payloads loaded and architecture metadata validated. No prediction was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
