# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

from training.pipeline_paths import resolve_project_root, uses_legacy_grid_run_layout


def test_never_auto_discovers_sibling_v26_workspace(tmp_path):
    repo = tmp_path / "Go-Board-Fellow-NN-v1.7.3"
    repo.mkdir()
    legacy = tmp_path / "go-board-vision-lab"
    (legacy / "runs" / "go-board-v26" / "19.34.3").mkdir(parents=True)
    assert resolve_project_root(repo) == repo.resolve()
    assert not uses_legacy_grid_run_layout(legacy)


def test_clean_checkout_uses_repository_workspace(tmp_path):
    repo = tmp_path / "Go-Board-Fellow-NN-v1.7.3"
    repo.mkdir()
    assert resolve_project_root(repo) == repo.resolve()
    assert not uses_legacy_grid_run_layout(repo)


def test_explicit_workspace_setting_has_priority(tmp_path):
    repo = tmp_path / "Go-Board-Fellow-NN-v1.7.3"
    repo.mkdir()
    sibling = tmp_path / "go-board-vision-lab"
    (sibling / "data" / "go-board-v19.13").mkdir(parents=True)
    explicit = tmp_path / "user-selected-workspace"
    explicit.mkdir()
    assert resolve_project_root(repo, str(explicit)) == explicit.resolve()


def test_old_v26_run_config_is_not_a_default_workspace_dependency():
    from training.resume_compat import v19_run_config_compatible
    saved = {
        "version": "19.34.3", "source_manifest_sha256": "data", "initialization": "random-from-scratch",
        "init_checkpoint": None, "init_checkpoint_sha256": None,
        "training_implementation_sha256": "old-code", "epochs": 40, "patience": 20,
        "batch_size": 12, "threads": 16, "workers": 0, "lr": 0.0006,
        "roi_probability": 1.0, "phase_loss_weight": 0.0, "roi_view_mode": "single",
        "roi_cache_dir": None, "seed": 20261027, "max_train_images": 0, "max_val_images": 0,
    }
    current = {k: v for k, v in saved.items() if k not in {"phase_loss_weight", "training_implementation_sha256"}}
    current["training_implementation_sha256"] = "new-renamed-module-code"
    current["objective"] = "weighted_heatmap_bce+d4_min_coordinate+board_size_cross_entropy"
    assert v19_run_config_compatible(saved, current) == (True, True)
    changed = dict(current, batch_size=16)
    assert v19_run_config_compatible(saved, changed) == (False, False)
    phase = dict(saved, phase_loss_weight=0.05)
    assert v19_run_config_compatible(phase, current) == (False, False)
