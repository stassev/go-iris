# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Paths for the independent v1.7 10k/1.5k 19.34.3 experiment.

Unlike the historical shared-data runner, this release defaults to its own
repository-local corpus, preparation, cache and checkpoint directories. It does
not discover or silently attach to a neighboring v26 workspace. Every path can
be overridden explicitly with the GO_BOARD_*_ROOT environment variables.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
# The wrapper explicitly sets this to the checkout root. Keep the Python API
# safe as well: without an explicit override, never search sibling workspaces.
SHARED_PROJECT_ROOT = _env_path("GO_BOARD_SHARED_PROJECT_ROOT", REPOSITORY_ROOT)
SHARED_DATA_ROOT = SHARED_PROJECT_ROOT / "data"
SHARED_RUNS_ROOT = SHARED_PROJECT_ROOT / "runs"

EXPERIMENT_NAME = "go-board-v19.34.3-endgame-density-v3-10000"
EXPERIMENT_DATA_ROOT = _env_path(
    "GO_BOARD_EXPERIMENT_DATA_ROOT", SHARED_DATA_ROOT / EXPERIMENT_NAME)
EXPERIMENT_RUNS_ROOT = _env_path(
    "GO_BOARD_EXPERIMENT_RUNS_ROOT", SHARED_RUNS_ROOT / EXPERIMENT_NAME)

# The expanded corpus is experiment-owned. The optional source path is an
# earlier v1.7-generated corpus only; no v26 location is searched or inferred.
SHARED_RAW_ROOT = _env_path("GO_BOARD_RAW_ROOT", EXPERIMENT_DATA_ROOT / "raw")
SHARED_SOURCE_RAW_ROOT = _env_path(
    "GO_BOARD_SOURCE_RAW_ROOT",
    SHARED_PROJECT_ROOT / "data" / "go-board-v19.34-end-to-end" / "blender-raw-generated")
SHARED_PREPARED_ROOT = _env_path("GO_BOARD_PREPARED_ROOT", EXPERIMENT_DATA_ROOT / "prepared")
SHARED_STATE_RUNS_ROOT = _env_path("GO_BOARD_STATE_RUNS_ROOT", EXPERIMENT_RUNS_ROOT / "state")
SHARED_ROI_SOURCE_ROOT = _env_path("GO_BOARD_ROI_SOURCE_ROOT", EXPERIMENT_DATA_ROOT / "roi-source")
SHARED_ROI_CACHE_ROOT = _env_path("GO_BOARD_ROI_CACHE_ROOT", EXPERIMENT_DATA_ROOT / "roi-cache")
SHARED_GRID_RUN_ROOT = _env_path("GO_BOARD_GRID_RUN_ROOT", EXPERIMENT_RUNS_ROOT / "grid")
SHARED_GRID_CHECKPOINT = SHARED_GRID_RUN_ROOT / "grid-detector-19.34.3-single" / "best.pt"


def looks_like_shared_workspace(path: Path) -> bool:
    """Compatibility shim retained for older imports; v1.7 never auto-attaches."""
    return False


def resolve_project_root(repository_root: Path, configured: str | None = None) -> Path:
    """Honor an explicit root, otherwise stay inside the current checkout."""
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(repository_root).expanduser().resolve()


def uses_legacy_grid_run_layout(project_root: Path = SHARED_PROJECT_ROOT) -> bool:
    """The independent v1.7 experiment never uses the legacy v26 run layout."""
    return False
