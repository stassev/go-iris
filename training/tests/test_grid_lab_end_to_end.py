# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[1]
PROJECT = TRAINING.parent
sys.path.insert(0, str(TRAINING))
import run_all_training as runner  # noqa: E402


def test_end_to_end_defaults_to_lab_batch8_threads8(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_all_training.py"])
    args = runner.parse_args()
    assert args.grid_color_space == "lab"
    assert args.batch_size == 8
    assert args.threads == 8


def test_lab_default_runs_the_full_production_roi_audit_by_default():
    source = (TRAINING / "run_all_training.py").read_text(encoding="utf-8")
    launcher = (TRAINING / "run_19_34_3.sh").read_text(encoding="utf-8")
    assert 'if args.grid_color_space == "lab" and not args.training_only' not in source
    assert 'if args.training_only:' in source  # still an explicit opt-out
    assert "--training-only" not in launcher
    assert 'emulate_production_roi.py' in source


def test_end_to_end_launcher_explicitly_selects_lab_batch8_and_runs_audit():
    launcher = (TRAINING / "run_19_34_3.sh").read_text(encoding="utf-8")
    assert "--batch-size 8" in launcher
    assert "--threads 8" in launcher
    assert "--grid-color-space lab" in launcher
    assert "--training-only" not in launcher
    # Reuse roots remain the established experiment roots; no new cache/data root.
    assert 'GO_BOARD_ROI_CACHE_ROOT:=$GO_BOARD_EXPERIMENT_DATA_ROOT/roi-cache' in launcher
    assert 'GO_BOARD_GRID_RUN_ROOT:=$GO_BOARD_EXPERIMENT_RUNS_ROOT/grid' in launcher


def test_grid_training_config_and_child_command_record_lab_and_cache(tmp_path, monkeypatch):
    cache = tmp_path / "shared-roi-cache"
    cache.mkdir()
    run_root = tmp_path / "runs" / "grid"
    args = type("Args", (), {
        "pipeline_label": "19.34.3",
        "init_checkpoint": None,
        "epochs": 100,
        "patience": 100,
        "batch_size": 8,
        "threads": 8,
        "workers": 0,
        "lr": 0.0006,
        "roi_probability": 1.0,
        "roi_view_mode": "single",
        "roi_cache_dir": cache,
        "seed": 20261120,
        "max_train_images": 0,
        "max_val_images": 0,
        "grid_color_space": "lab",
        "run_root": run_root,
    })()
    captured = {}

    def fake_run(command, log_path):
        captured["command"] = list(command)
        captured["log_path"] = Path(log_path)
        out_index = command.index("--out") + 1
        out = Path(command[out_index])
        out.mkdir(parents=True, exist_ok=True)
        import torch
        payload = {
            "epoch": 100,
            "model_config": {"in_channels": 3, "base": 8},
            "input_color_space": "lab",
        }
        torch.save(payload, out / "best.pt")
        torch.save(payload, out / "last.pt")

    monkeypatch.setattr(runner, "run", fake_run)
    output_root = run_root / "grid-detector-19.34.3-single"
    best = runner.run_grid_training(
        tmp_path / "prepared", output_root, args, "prepared-manifest-sha256"
    )

    config = json.loads((best.parent / "run-config.json").read_text())
    assert config["color_space"] == "lab"
    assert config["batch_size"] == 8
    assert config["threads"] == 8
    assert config["roi_cache_dir"] == str(cache)
    command = captured["command"]
    assert command[command.index("--color-space") + 1] == "lab"
    assert command[command.index("--batch-size") + 1] == "8"
    assert command[command.index("--threads") + 1] == "8"
    assert command[command.index("--roi-cache-dir") + 1] == str(cache)
    assert (best.parent / "pipeline-complete.json").is_file()
    assert (run_root / "grid-detector-19.34.3-single.active.json").is_file()


def test_grid_training_fingerprint_includes_lab_converter():
    source = (TRAINING / "run_all_training.py").read_text(encoding="utf-8")
    assert '"go_vision/color.py"' in source
    assert '"color_space": args.grid_color_space' in source
    assert '"--color-space", args.grid_color_space' in source
