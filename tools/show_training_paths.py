#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Print the exact shared data/cache/run/checkpoint paths selected by this checkout."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import pipeline_paths  # noqa: E402


def _active_child(base: Path, pointer: Path, required_prefix: str) -> Path:
    """Resolve the currently selected training attempt without guessing or fallback."""
    if not pointer.is_file():
        return base
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        name = str(payload.get("directory", ""))
        if Path(name).name != name or not name.startswith(required_prefix):
            raise ValueError(f"unsafe or unexpected active directory {name!r}")
        return base.parent / name
    except Exception as exc:
        raise RuntimeError(f"Cannot resolve active training directory from {pointer}: {exc}") from exc


def values() -> dict[str, str]:
    p = pipeline_paths
    grid_base = p.SHARED_GRID_RUN_ROOT / "grid-detector-19.34.3-single"
    active_grid = _active_child(
        grid_base,
        grid_base.with_name(grid_base.name + ".active.json"),
        grid_base.name,
    )
    state_dirs = {
        size: _active_child(
            p.SHARED_STATE_RUNS_ROOT / f"state-{size}",
            p.SHARED_STATE_RUNS_ROOT / f"state-{size}-active.json",
            f"state-{size}",
        )
        for size in (9, 13, 19)
    }
    return {
        "project_root": str(p.SHARED_PROJECT_ROOT),
        "raw_root": str(p.SHARED_RAW_ROOT),
        "prepared_root": str(p.SHARED_PREPARED_ROOT),
        "state_runs_root": str(p.SHARED_STATE_RUNS_ROOT),
        "roi_source_root": str(p.SHARED_ROI_SOURCE_ROOT),
        "roi_cache_root": str(p.SHARED_ROI_CACHE_ROOT),
        "grid_run_root": str(p.SHARED_GRID_RUN_ROOT),
        # These checkpoint values follow the active-attempt pointers written by
        # the training runner. If there is no pointer, the canonical directory
        # is used (the normal first-run layout).
        "grid_checkpoint": str(active_grid / "best.pt"),
        "grid_attempt03_checkpoint": str(p.SHARED_GRID_RUN_ROOT / "grid-detector-19.34.3-single-attempt-03" / "best.pt"),
        "state_9_checkpoint": str(state_dirs[9] / "best.pt"),
        "state_13_checkpoint": str(state_dirs[13] / "best.pt"),
        "state_19_checkpoint": str(state_dirs[19] / "best.pt"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", choices=tuple(values()), help="Print one path only, suitable for shell command substitution")
    args = parser.parse_args()
    selected = values()
    if args.key:
        print(selected[args.key])
    else:
        print(json.dumps(selected, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
