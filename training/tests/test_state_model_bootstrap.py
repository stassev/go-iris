# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for creation and resumption of state-model run directories."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))
import ensure_pipeline_assets as bootstrap  # noqa: E402


def _exercise_fresh_state_directory(tmp_path: Path, monkeypatch, *, active_attempt: bool) -> Path:
    runs_root = tmp_path / "runs" / "state"
    train_prepared = tmp_path / "prepared" / "train" / "prepared"
    (train_prepared / "size-9").mkdir(parents=True)
    logs = runs_root / "bootstrap-logs"

    monkeypatch.setattr(bootstrap, "SIZES", (9,))

    if active_attempt:
        # Exercise the alternate-directory path used after an incompatible
        # previous run has been preserved. The pointer target does not exist yet.
        runs_root.mkdir(parents=True)
        (runs_root / "state-9-active.json").write_text(
            json.dumps({"schema": "go-board-active-state-run-v1",
                        "directory": "state-9-attempt-02"}),
            encoding="utf-8",
        )
        expected_state_dir = runs_root / "state-9-attempt-02"
    else:
        expected_state_dir = runs_root / "state-9"

    observed = {}

    def fake_run_logged(command, log_path, description):
        out_index = command.index("--out") + 1
        out_dir = Path(command[out_index])
        observed["out_dir"] = out_dir
        observed["config_exists_before_training"] = (out_dir / "run-config.json").is_file()
        assert out_dir.is_dir(), "selected state output directory must exist before config write/training"
        assert observed["config_exists_before_training"], "run config must exist before training starts"
        (out_dir / "best.pt").write_bytes(b"best-checkpoint-fixture")
        (out_dir / "last.pt").write_bytes(b"last-checkpoint-fixture")

    monkeypatch.setattr(bootstrap, "run_logged", fake_run_logged)
    monkeypatch.setattr(
        bootstrap,
        "verify_state_checkpoint",
        lambda path, size: {"path": str(path), "board_size": size, "epoch": 1},
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda path, map_location=None, weights_only=False: {"epoch": 1}
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    result = bootstrap.ensure_state_models(
        train_prepared=train_prepared,
        runs_root=runs_root,
        logs=logs,
        state_epochs=1,
        state_patience=1,
        state_threads=1,
    )

    assert observed["out_dir"] == expected_state_dir
    assert observed["config_exists_before_training"] is True
    assert (expected_state_dir / "run-config.json").is_file()
    assert (expected_state_dir / "best.pt").is_file()
    assert (expected_state_dir / "last.pt").is_file()
    assert (expected_state_dir / "training-complete.json").is_file()
    pointer = json.loads((runs_root / "state-9-active.json").read_text(encoding="utf-8"))
    assert pointer["directory"] == expected_state_dir.name
    assert result["9"]["action"] == "trained-or-resumed-to-requested-epoch-budget"
    return expected_state_dir


def test_fresh_state_model_directory_is_created_before_run_config(tmp_path, monkeypatch):
    state_dir = _exercise_fresh_state_directory(tmp_path, monkeypatch, active_attempt=False)
    assert state_dir.name == "state-9"


def test_new_active_state_attempt_directory_is_created_before_run_config(tmp_path, monkeypatch):
    state_dir = _exercise_fresh_state_directory(tmp_path, monkeypatch, active_attempt=True)
    assert state_dir.name == "state-9-attempt-02"
