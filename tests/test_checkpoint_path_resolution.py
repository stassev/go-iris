# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path


def test_default_grid_checkpoint_prefers_v26_workspace(monkeypatch, tmp_path):
    import predict_image
    import training.pipeline_paths as paths

    shared = tmp_path / "go-board-vision-lab" / "runs" / "go-board-v26" / "19.34.3" / "grid-detector-19.34.3-single" / "best.pt"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"v26-checkpoint")
    local = tmp_path / "checkout" / "models" / "grid-19.34.3" / "best.pt"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"different-installed-copy")

    monkeypatch.setattr(paths, "SHARED_GRID_CHECKPOINT", shared)
    monkeypatch.chdir(local.parents[2])
    assert predict_image.default_grid_checkpoint("19.34.3") == shared


def test_default_grid_checkpoint_falls_back_to_models_copy(monkeypatch, tmp_path):
    import predict_image
    import training.pipeline_paths as paths

    absent_shared = tmp_path / "not-present" / "best.pt"
    checkout = tmp_path / "checkout"
    local = checkout / "models" / "grid-19.34.3" / "best.pt"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"installed-copy")

    monkeypatch.setattr(paths, "SHARED_GRID_CHECKPOINT", absent_shared)
    monkeypatch.chdir(checkout)
    assert predict_image.default_grid_checkpoint("19.34.3") == Path("models/grid-19.34.3/best.pt")


def test_training_path_printer_uses_explicit_workspace(monkeypatch, tmp_path):
    import os
    import subprocess
    import sys

    workspace = tmp_path / "user-workspace"
    workspace.mkdir()
    project = Path(__file__).resolve().parents[1]
    env = dict(os.environ, GO_BOARD_SHARED_PROJECT_ROOT=str(workspace))
    output = subprocess.check_output(
        [sys.executable, str(project / "tools/show_training_paths.py"), "--key", "project_root"],
        cwd=project, env=env, text=True,
    ).strip()
    assert Path(output) == workspace.resolve()


def test_default_project_root_does_not_auto_attach_to_neighboring_workspace(tmp_path):
    from training.pipeline_paths import resolve_project_root, uses_legacy_grid_run_layout

    repository = tmp_path / "release" / "Go-Board-Fellow-NN-v2.0"
    repository.mkdir(parents=True)
    sibling = tmp_path / "release" / "go-board-vision-lab"
    (sibling / "runs" / "go-board-v26" / "19.34.3").mkdir(parents=True)

    resolved = resolve_project_root(repository)
    assert resolved == repository.resolve()
    assert not uses_legacy_grid_run_layout(resolved)


def test_path_printer_uses_isolated_v2_layout_even_with_explicit_project_root(tmp_path):
    import os
    import subprocess
    import sys

    workspace = tmp_path / "user-workspace"
    workspace.mkdir(parents=True)
    project = Path(__file__).resolve().parents[1]
    env = dict(os.environ, GO_BOARD_SHARED_PROJECT_ROOT=str(workspace))
    output = subprocess.check_output(
        [sys.executable, str(project / "tools/show_training_paths.py"),
         "--key", "grid_attempt03_checkpoint"],
        cwd=project, env=env, text=True,
    ).strip()
    expected = (workspace / "runs" / "go-board-v19.34.3-endgame-density-v3-10000" /
                "grid" / "grid-detector-19.34.3-single-attempt-03" / "best.pt")
    assert Path(output) == expected.resolve()


def test_path_printer_resolves_active_training_attempts(tmp_path):
    import json
    import os
    import subprocess
    import sys

    workspace = tmp_path / "user-workspace"
    runs = workspace / "runs" / "go-board-v19.34.3-endgame-density-v3-10000"
    state = runs / "state"
    grid = runs / "grid"
    state.mkdir(parents=True)
    grid.mkdir(parents=True)
    for size in (9, 13, 19):
        (state / f"state-{size}-active.json").write_text(
            json.dumps({"schema": "go-board-active-state-run-v1", "directory": f"state-{size}-attempt-02"}),
            encoding="utf-8",
        )
    grid_base = "grid-detector-19.34.3-single"
    (grid / f"{grid_base}.active.json").write_text(
        json.dumps({"schema": "go-board-active-grid-run-v1", "directory": f"{grid_base}-attempt-abcdef123456", "config_sha256": "abc"}),
        encoding="utf-8",
    )

    project = Path(__file__).resolve().parents[1]
    env = dict(os.environ, GO_BOARD_SHARED_PROJECT_ROOT=str(workspace))
    expected = {
        "state_9_checkpoint": state / "state-9-attempt-02" / "best.pt",
        "state_13_checkpoint": state / "state-13-attempt-02" / "best.pt",
        "state_19_checkpoint": state / "state-19-attempt-02" / "best.pt",
        "grid_checkpoint": grid / f"{grid_base}-attempt-abcdef123456" / "best.pt",
    }
    for key, path in expected.items():
        output = subprocess.check_output(
            [sys.executable, str(project / "tools/show_training_paths.py"), "--key", key],
            cwd=project, env=env, text=True,
        ).strip()
        assert Path(output) == path.resolve()
