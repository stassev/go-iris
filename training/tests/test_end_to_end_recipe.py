# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_blender_curriculum_is_part_of_bootstrap():
    bootstrap = read("ensure_pipeline_assets.py")
    generator = read("generate_curriculum.py")
    renderer = read("blender/render_synthetic_boards.py")
    assert 'PROJECT / "expand_curriculum.py"' in bootstrap
    assert '"--render-engine", "cycles"' in bootstrap
    assert '"--samples"' in bootstrap
    assert 'baseline_total": 6667' in bootstrap
    assert 'targeted_total": 3333' in bootstrap
    assert 'challenge_total": 1500' in bootstrap
    assert "expand_curriculum.py" in bootstrap
    assert "render_synthetic_boards.py" in generator
    assert "choose_camera_roll" in renderer
    assert "choose_focal_length_mm" in renderer
    assert "choose_depth_of_field" in renderer


def test_camera_and_isp_degradation_in_preparation_stage():
    prepare = read("prepare_dataset.py")
    source = read("prepare_roi_source_corpus.py")
    bootstrap = read("ensure_pipeline_assets.py")
    reprepare = read("reprepare_existing_raw.py")
    assert "apply_lens_distortion_rgb(" in prepare
    assert "choose_lens_distortion(" in prepare
    assert "add_sensor_noise(" in prepare
    assert "choose_camera_exposure(" in prepare
    assert '"--grid-roi-mode", "full-frame"' in source
    assert '"--grid-only"' in source
    assert '"--grid-roi-mode", "full-frame"' in bootstrap
    assert "--grid-roi-mode" in reprepare


def test_all_three_stone_models_are_trained_when_missing():
    bootstrap = read("ensure_pipeline_assets.py")
    assert "for size in SIZES" in bootstrap
    assert 'best = state_dir / "best.pt"' in bootstrap
    assert 'str(PROJECT / "train.py")' in bootstrap
    for option in (
        '"--patch-size", "57"',
        '"--patch-span-cells", "2.3333333333"',
        '"--patch-input-mode", "two_branch"',
        '"--color-space", "lab"',
        '"--geometry-features", "on"',
        '"--occlusion-loss-weight", "0.35"',
    ):
        assert option in bootstrap
    assert 'info["action"] = "reused-complete-experiment-checkpoint"' in bootstrap
    assert 'info["action"] = "trained-or-resumed-to-requested-epoch-budget"' in bootstrap
    assert '"--patience", str(state_patience)' in bootstrap
    assert '"--epochs", str(state_epochs)' in bootstrap


def test_roi_blur_emulation_is_in_grid_training_path():
    simulation = read("grid_vision_19_34_3/roi_simulation.py")
    cache = read("grid_vision_19_34_3/roi_training_cache.py")
    trainer = read("train_grid_detector.py")
    runner = read("run_all_training.py")
    assert "production_roi_preprocess" in simulation
    assert "blur_outside_polygon" in simulation
    assert "ROI_SCENARIOS" in simulation
    assert "production_roi_preprocess(" in cache
    assert "roi_cache" in trainer.lower()
    assert '"--roi-probability", str(args.roi_probability)' in runner
    assert 'if args.roi_probability != 1.0' in runner


def test_single_19_34_3_runner_runs_all_required_stages():
    runner = read("run_all_training.py")
    bootstrap = read("ensure_pipeline_assets.py")
    assert 'str(PROJECT / "ensure_pipeline_assets.py")' in runner
    assert 'str(PROJECT / "prepare_roi_source_corpus.py")' in runner
    assert "run_grid_training(" in runner
    assert "train_grid_detector.py" in runner
    assert "emulate_production_roi.py" in runner
    assert 'choices=("19.34.3",)' in runner
    assert "state_classifiers_trained_only_if_missing_or_incomplete" in runner
    # The bootstrap must call the state trainer when a required best.pt is absent.
    assert 'str(PROJECT / "train.py")' in bootstrap
