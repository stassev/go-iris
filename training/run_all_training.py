#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Run the independent v1.7 19.34.3 experiment end to end.

Build or safely extend the v1.7-generated corpus, prepare full-frame ordinary
and test-only challenge data, train/reuse the three stone-state classifiers and
train the 19.34.3 D4+ROI grid detector. The end-to-end launcher defaults to normalized CIELAB grid inputs and the same
checkpoint-aware preprocessing is used by Python evaluation and browser export.
All data and checkpoints live under experiment-owned paths; no neighboring v26 discovery.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
from pipeline_paths import (SHARED_RAW_ROOT, SHARED_SOURCE_RAW_ROOT, SHARED_PREPARED_ROOT,
                            SHARED_STATE_RUNS_ROOT, SHARED_ROI_SOURCE_ROOT, SHARED_PROJECT_ROOT,
                            SHARED_RUNS_ROOT, SHARED_GRID_RUN_ROOT)
SIZES = (9, 13, 19)

from grid_vision_19_34_3.roi_training_cache import default_cache_root


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command, log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n$ {' '.join(map(str, command))}\nLog: {log}", flush=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n===== START {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        proc = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        code = proc.wait()
        f.write(f"===== EXIT {code} =====\n")
    if code:
        raise subprocess.CalledProcessError(code, command)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=8,
                   help="CPU threads for grid training and the production audit")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--grid-color-space", choices=("rgb", "lab"), default="lab",
                   help="Grid training/evaluation representation; defaults to normalized CIELAB")
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--roi-probability", type=float, default=1.0,
                   help="Must remain 1.0: every training view uses the production four-click ROI emulator")
    p.add_argument("--roi-cache-dir", type=Path, default=None,
                   help="Experiment-owned ROI cache; defaults to this v1.7 experiment's isolated roi-cache directory")
    p.add_argument("--raw-root", type=Path, default=SHARED_RAW_ROOT,
                   help="Experiment-owned expanded raw corpus destination")
    p.add_argument("--source-raw-root", type=Path, default=SHARED_SOURCE_RAW_ROOT,
                   help="Optional existing v1.7 raw corpus to preserve/reuse; no v26 discovery")
    p.add_argument("--data-root", type=Path, default=SHARED_PREPARED_ROOT,
                   help="Experiment-owned preparation root")
    p.add_argument("--runs-root", type=Path, default=SHARED_STATE_RUNS_ROOT,
                   help="Experiment-owned 9x9/13x13/19x19 state-model checkpoints")
    p.add_argument("--blender", default="blender", help="Blender executable used only when raw renders are missing")
    p.add_argument("--blender-threads", type=int, default=16)
    p.add_argument("--blender-samples", type=int, default=12)
    p.add_argument("--state-epochs", type=int, default=100)
    p.add_argument("--state-patience", type=int, default=100)
    p.add_argument("--generation-seed", type=int, default=20261028,
                   help="Seed for Blender curriculum generation; independent of the grid optimizer seed")
    p.add_argument("--baseline-total", type=int, default=6667)
    p.add_argument("--targeted-total", type=int, default=3333)
    p.add_argument("--challenge-total", type=int, default=1500)
    p.add_argument("--pipeline-label", choices=("19.34.3",), default="19.34.3",
                   help="This curated training bundle supports only the 19.34.3 no-phase ROI+D4 pipeline")
    p.add_argument("--run-root", type=Path, default=None,
                   help="Experiment-owned grid checkpoint root; defaults to the v1.7 experiment directory")
    p.add_argument("--lr", type=float, default=6e-4,
                   help="From-scratch learning rate; 0.0006 matches the successful v19.34 baseline recipe")
    p.add_argument("--init-checkpoint", type=Path, default=None,
                   help="Optional compatible model weights only; optimizer/scheduler start fresh (default: random)")
    p.add_argument("--roi-view-mode", choices=("single", "all", "cycle"), default="single",
                   help="single (default): one stable pseudorandom cached view per source image; cycle: cache all five and rotate one per epoch; all: use all five as separate samples")
    p.add_argument("--threshold", type=float, default=0.035)
    p.add_argument("--max-train-images", type=int, default=0, help="Optional training smoke-test limit")
    p.add_argument("--max-val-images", type=int, default=0, help="Optional validation smoke-test limit")
    p.add_argument("--max-images", type=int, default=0, help="Optional emulator smoke-test board limit")
    p.add_argument("--training-only", action="store_true", help="Train and validate the grid detector, but skip the long ROI audit")
    return p.parse_args()


def verify_split(prepared_root: Path, size: int, split: str):
    root = prepared_root / f"size-{size}" / split
    specs = {"grid_images": "board_*.png", "meta": "board_*.json",
             "labels": "board_*.npy", "occlusion": "board_*.npy"}
    if not all((root / k).is_dir() for k in specs):
        raise FileNotFoundError(f"Shared ROI source {size}/{split} missing expected directories: {root}")
    stems = {k: {x.stem for x in (root / k).glob(pattern)} for k, pattern in specs.items()}
    if not stems["meta"] or any(v != stems["meta"] for v in stems.values()):
        raise RuntimeError(f"Shared ROI source {size}/{split} artifacts do not match: { {k:len(v) for k,v in stems.items()} }")
    import numpy as np
    from PIL import Image
    for stem in stems["meta"]:
        meta_path = root / "meta" / f"{stem}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pts = np.asarray(meta.get("grid_points_distorted_px"), dtype=np.float32)
        if pts.shape != (size, size, 2) or not np.isfinite(pts).all():
            raise ValueError(f"Invalid grid coordinate metadata: {meta_path}")
        if meta.get("grid_image_is_unrectified") is not True:
            raise ValueError(f"Grid input must be unrectified: {meta_path}")
        if (meta.get("grid_roi_mode") != "full-frame"
                or meta.get("grid_image_has_outside_roi_blur") is not False
                or meta.get("grid_image_has_preapplied_roi") is not False
                or meta.get("grid_image_is_full_frame_source") is not True):
            raise ValueError(f"Training requires the shared full-frame, unblurred ROI-source corpus: {meta_path}")
        with Image.open(root / "grid_images" / f"{stem}.png") as im:
            if min(im.size) < 16:
                raise ValueError(f"Prepared grid image too small: {root / 'grid_images' / (stem + '.png')}")
    return len(stems["meta"])


def _next_attempt_directory(base: Path) -> Path:
    """Choose a new output directory without deleting or modifying old runs."""
    for number in range(2, 10000):
        candidate = base.with_name(f"{base.name}-attempt-{number:02d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate a fresh training attempt beside {base}")




def _grid_config_digest(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _active_grid_directory(base: Path, config: dict) -> tuple[Path, Path, str]:
    """Resolve the previously selected attempt for this exact grid configuration."""
    digest = _grid_config_digest(config)
    pointer = base.with_name(base.name + ".active.json")
    if pointer.is_file():
        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
            directory_name = str(payload.get("directory", ""))
            if payload.get("config_sha256") == digest:
                if Path(directory_name).name != directory_name or not directory_name.startswith(base.name):
                    raise ValueError("active output is not a safe sibling of the configured run root")
                return base.parent / directory_name, pointer, digest
        except Exception as exc:
            raise RuntimeError(f"Invalid active grid-run pointer; preserving it for inspection: {pointer}: {exc}") from exc
    return base, pointer, digest


def _write_active_grid_directory(pointer: Path, directory: Path, digest: str) -> None:
    temp = pointer.with_suffix(pointer.suffix + ".tmp")
    temp.write_text(json.dumps({"schema": "go-board-active-grid-run-v1",
                                "directory": directory.name,
                                "config_sha256": digest}, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    os.replace(temp, pointer)


from resume_compat import v19_run_config_compatible


def run_grid_training(data_root: Path, out_dir: Path,
                      args, source_manifest_sha: str) -> Path:
    roi_view_mode = getattr(args, "roi_view_mode", "single")
    marker = out_dir / "pipeline-complete.json"
    best = out_dir / "best.pt"
    last = out_dir / "last.pt"
    training_code_files = ["train_grid_detector.py", "grid_peak_policy.py", "go_vision/color.py",
                           "grid_vision_19_34_3/data.py", "grid_vision_19_34_3/model.py",
                           "grid_vision_19_34_3/roi_simulation.py", "grid_vision_19_34_3/roi_training_cache.py",
                            "grid_vision_19_34_3/inference.py",
                           "grid_vision_19_34_3/symmetry.py",
                           "roi_blur.py", "roi_selector.py"]
    training_code_sha = hashlib.sha256(json.dumps(
        {name: sha(PROJECT / name) for name in training_code_files}, sort_keys=True).encode()).hexdigest()
    config = {
        "version": args.pipeline_label, "source_manifest_sha256": source_manifest_sha,
        "initialization": ("random-from-scratch" if args.init_checkpoint is None else "weights-only-from-checkpoint"),
        "init_checkpoint": str(args.init_checkpoint.resolve()) if args.init_checkpoint else None,
        "init_checkpoint_sha256": sha(args.init_checkpoint) if args.init_checkpoint else None,
        "training_implementation_sha256": training_code_sha,
        "epochs": args.epochs, "patience": args.patience,
        "batch_size": args.batch_size, "threads": args.threads, "workers": args.workers,
        "color_space": args.grid_color_space,
        "lr": args.lr, "roi_probability": args.roi_probability,
        "objective": "weighted_heatmap_bce+d4_min_coordinate+board_size_cross_entropy",
        "roi_view_mode": roi_view_mode,
        "roi_cache_dir": str(args.roi_cache_dir) if args.roi_cache_dir else None,
        "seed": args.seed,
        "max_train_images": args.max_train_images, "max_val_images": args.max_val_images,
    }
    base_out_dir = out_dir.expanduser().resolve()
    out_dir, active_pointer, config_digest = _active_grid_directory(base_out_dir, config)
    marker = out_dir / "pipeline-complete.json"
    best = out_dir / "best.pt"
    last = out_dir / "last.pt"
    config_path = out_dir / "run-config.json"
    is_new_run = False
    incompatible_reason = None
    if args.init_checkpoint is not None and out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(
            f"--init-checkpoint requires a completely fresh run directory; existing artifacts are preserved: {out_dir}. "
            "Choose a new --run-root or omit --init-checkpoint to resume/reuse."
        )
    # Reuse a completed grid checkpoint only when its completion marker, run
    # configuration and checkpoint hashes all match this exact experiment.
    # Otherwise resume only a matching interrupted run, or preserve it and
    # start a new attempt. A stray best.pt is never treated as proof of 100 epochs.
    if best.is_file():
        if args.init_checkpoint is not None:
            raise RuntimeError("--init-checkpoint requires a fresh run root; existing best.pt is preserved")
        import torch
        payload = torch.load(best, map_location="cpu", weights_only=False)
        expected_model = {"in_channels": 3, "base": 8}
        if payload.get("model_config") != expected_model:
            incompatible_reason = "existing grid checkpoint has incompatible architecture metadata"
        elif marker.is_file() and last.is_file():
            try:
                completed_payload = json.loads(marker.read_text(encoding="utf-8"))
                completed = (completed_payload.get("completed") is True
                             and completed_payload.get("training_config") == config
                             and completed_payload.get("best_sha256") == sha(best)
                             and completed_payload.get("last_sha256") == sha(last))
            except Exception:
                completed = False
            if completed:
                print(f"[reuse] Matching completed 100-epoch v{args.pipeline_label} grid model: {best}", flush=True)
                return best
            if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
                incompatible_reason = "completed marker/checkpoints do not match this run configuration"
        elif not last.is_file():
            incompatible_reason = "best.pt exists without a last.pt or verified completion marker"
    if marker.is_file() and not best.is_file():
        incompatible_reason = "completion marker exists but best.pt is missing (model was removed)"
    elif config_path.is_file() and incompatible_reason is None:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        compatible, migrate_runtime_fingerprint = v19_run_config_compatible(saved_config, config)
        if not compatible:
            incompatible_reason = "interrupted run has different implementation/data/settings"
        elif migrate_runtime_fingerprint:
            config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    elif out_dir.exists() and any(out_dir.iterdir()) and incompatible_reason is None:
        incompatible_reason = "pre-existing output has no recognized run configuration"
    if (out_dir.exists() and any(out_dir.iterdir()) and not last.is_file()
            and not (marker.is_file() and best.is_file()) and incompatible_reason is None):
        incompatible_reason = "interrupted output has no resumable last.pt checkpoint"
    if incompatible_reason:
        old_out = out_dir
        if old_out == base_out_dir:
            out_dir = base_out_dir.with_name(f"{base_out_dir.name}-attempt-{config_digest[:12]}")
            marker = out_dir / "pipeline-complete.json"
            best = out_dir / "best.pt"
            last = out_dir / "last.pt"
            config_path = out_dir / "run-config.json"
            if out_dir.exists() and any(out_dir.iterdir()):
                if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
                    raise RuntimeError(f"The deterministic attempt directory exists but has conflicting contents; preserving it: {out_dir}")
                if not last.is_file():
                    raise RuntimeError(f"The deterministic attempt has no resumable last.pt; preserving it: {out_dir}")
                if marker.is_file() and best.is_file():
                    done = json.loads(marker.read_text(encoding="utf-8"))
                    if (done.get("completed") is True and done.get("training_config") == config
                            and done.get("best_sha256") == sha(best)
                            and done.get("last_sha256") == sha(last)):
                        print(f"[reuse] Matching completed grid model in deterministic attempt: {best}", flush=True)
                        _write_active_grid_directory(active_pointer, out_dir, config_digest)
                        return best
            print(f"[preserve] {old_out} ({incompatible_reason})", flush=True)
            print(f"[init] Using deterministic attempt directory {out_dir}; old output is untouched", flush=True)
        else:
            raise RuntimeError(f"Active grid attempt is incompatible ({incompatible_reason}); preserving it: {old_out}. Select a new run root to start another experiment.")
    if not config_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        is_new_run = True
    elif json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError(f"Active grid attempt has a conflicting run configuration; preserving it: {config_path}")
    _write_active_grid_directory(active_pointer, out_dir, config_digest)

    command = [sys.executable, "train_grid_detector.py", "--data", str(data_root),
               "--out", str(out_dir), "--epochs", str(args.epochs),
               "--patience", str(args.patience), "--batch-size", str(args.batch_size),
               "--threads", str(args.threads), "--workers", str(args.workers),
               "--seed", str(args.seed), "--lr", str(args.lr), "--weight-decay", "0.0001",
               "--color-space", args.grid_color_space,
               "--roi-probability", str(args.roi_probability),
               "--roi-view-mode", roi_view_mode]
    if args.roi_cache_dir is not None:
        command.extend(["--roi-cache-dir", str(args.roi_cache_dir)])
    if args.init_checkpoint is not None:
        command.extend(["--init-checkpoint", str(args.init_checkpoint.expanduser().resolve())])
    if args.max_train_images:
        command.extend(["--max-train-images", str(args.max_train_images)])
    if args.max_val_images:
        command.extend(["--max-val-images", str(args.max_val_images)])

    if last.is_file():
        command.extend(["--resume", str(last)])
        print(f"[resume] Continuing D4+ROI training from {last}", flush=True)
    elif is_new_run and args.init_checkpoint is not None:
        print(f"[init] Loading compatible model weights only from {args.init_checkpoint}; optimizer/scheduler start fresh", flush=True)
    elif is_new_run:
        print(f"[init] Starting v{args.pipeline_label} D4+ROI grid detector from seeded random initialization", flush=True)
    else:
        raise RuntimeError(
            f"Incomplete training output exists without last.pt: {out_dir}. "
            "It has been preserved; choose a fresh 19.34.3 grid output directory."
        )
    run(command, args.run_root / "logs/grid-detector-d4-roi-training.log")
    if not best.is_file() or not last.is_file():
        raise RuntimeError(f"D4+ROI grid training exited without best.pt and last.pt: {out_dir}")
    import torch
    last_payload = torch.load(last, map_location="cpu", weights_only=False)
    completed_epoch = int(last_payload.get("epoch", 0))
    if completed_epoch < args.epochs:
        raise RuntimeError(f"Grid detector stopped at epoch {completed_epoch}; expected {args.epochs}. "
                           "The run remains resumable from last.pt and is not marked complete.")
    payload = {
        "completed": True, "version": args.pipeline_label, "best_checkpoint": str(best),
        "last_checkpoint": str(last), "completed_epoch": completed_epoch,
        "best_sha256": sha(best), "last_sha256": sha(last),
        "initialization": ("random-from-scratch" if args.init_checkpoint is None else "weights-only-from-checkpoint"),
        "training_config": config,
        "source_manifest_sha256": source_manifest_sha,
        "training_objective": "D4-minimized coordinate loss + heatmap + board-size classification; phase ranking disabled (19.34.3)",
        "training_input": ("100% production ROI views; all five ROI scenarios cached once, one deterministic scenario per source/image/epoch" if roi_view_mode == "cycle" else ("100% production ROI views; one stable cached four-click scenario per source image" if roi_view_mode == "single" else "100% production ROI views; all five scenarios as separate samples")) + "; cached ROI geometry",
        "roi_view_mode": roi_view_mode,
        "shared_roi_cache": str(args.roi_cache_dir) if args.roi_cache_dir else str(default_cache_root()),
        "completed_at_unix": time.time(),
    }
    temp = marker.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, marker)
    return best


def main():
    args = parse_args()
    if args.roi_cache_dir is None:
        args.roi_cache_dir = default_cache_root()
    if (args.epochs < 1 or args.patience < 1 or args.batch_size < 1
            or args.threads < 1 or args.workers < 0):
        raise SystemExit("epochs/patience/batch-size/threads must be positive; workers non-negative")
    if args.roi_probability != 1.0:
        raise SystemExit("Production ROI training is mandatory for every training view; --roi-probability must be 1.0")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise SystemExit("--lr must be finite and positive")
    if args.init_checkpoint is not None and not args.init_checkpoint.expanduser().is_file():
        raise SystemExit(f"Initialization checkpoint not found: {args.init_checkpoint}")
    if args.run_root is None:
        args.run_root = SHARED_GRID_RUN_ROOT
    else:
        args.run_root = args.run_root.expanduser().resolve()
    if args.init_checkpoint is not None:
        init_output = args.run_root / f"grid-detector-{args.pipeline_label}-{args.roi_view_mode}"
        if init_output.exists() and any(p.name != ".DS_Store" for p in init_output.iterdir()):
            raise SystemExit(
                f"--init-checkpoint requires a fresh v19 output directory; existing artifacts are preserved: {init_output}"
            )
    if not 0.001 <= args.threshold <= 0.5:
        raise SystemExit("--threshold must be between 0.001 and 0.5")

    old_runs = args.runs_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve()
    bootstrap_log = old_runs / "bootstrap-logs/ensure-pipeline-assets.log"
    run([sys.executable, str(PROJECT / "ensure_pipeline_assets.py"),
         "--raw-root", str(raw_root), "--source-raw-root", str(args.source_raw_root.expanduser().resolve()),
         "--data-root", str(data_root), "--runs-root", str(old_runs),
         "--blender", str(args.blender), "--blender-threads", str(args.blender_threads),
         "--blender-samples", str(args.blender_samples), "--generation-seed", str(args.generation_seed),
         "--baseline-total", str(args.baseline_total), "--targeted-total", str(args.targeted_total),
         "--challenge-total", str(args.challenge_total), "--state-epochs", str(args.state_epochs),
         "--state-patience", str(args.state_patience)], bootstrap_log)
    asset_manifest_path = data_root / "pipeline-assets.json"
    if not asset_manifest_path.is_file():
        raise FileNotFoundError(f"Shared pipeline asset manifest was not written: {asset_manifest_path}")
    asset_manifest = json.loads(asset_manifest_path.read_text(encoding="utf-8"))
    selected_raw_root = Path(asset_manifest["raw_root"]).resolve()
    reference_root = Path(asset_manifest["reference_root"]).resolve()

    prep_log = SHARED_ROI_SOURCE_ROOT.parent / "logs/prepare-roi-source.log"
    run([sys.executable, str(PROJECT / "prepare_roi_source_corpus.py"),
         "--raw-root", str(selected_raw_root), "--reference-root", str(reference_root),
         "--out", str(SHARED_ROI_SOURCE_ROOT)], prep_log)
    source_root = SHARED_ROI_SOURCE_ROOT
    source_manifest_path = source_root / "source_manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Shared full-frame ROI source manifest is missing: {source_manifest_path}")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete":
        raise RuntimeError(f"Shared ROI source corpus is not complete: {source_root}")
    source_manifest_sha = sha(source_manifest_path)
    ordinary = (source_root / "ordinary/prepared").resolve()
    challenge = (source_root / "challenge/prepared").resolve()

    ordinary_counts = {}
    challenge_counts = {}
    for size in SIZES:
        for split in ("train", "val", "test"):
            ordinary_counts[f"{size}/{split}"] = verify_split(ordinary, size, split)
        challenge_counts[str(size)] = verify_split(challenge, size, "test")

    # All three state models belong to this experiment. The bootstrap reuses only
    # checkpoints carrying this experiment's matching completion marker; otherwise
    # it trains/resumes them to the requested 100-epoch budget.
    state_checkpoints = asset_manifest["state_checkpoints_reused_or_built"]

    grid_out = args.run_root / f"grid-detector-{args.pipeline_label}-{args.roi_view_mode}"
    trained_checkpoint = run_grid_training(ordinary, grid_out, args, source_manifest_sha)
    print(f"[trained] v{args.pipeline_label} grid detector checkpoint: {trained_checkpoint}", flush=True)
    if args.training_only:
        print("Training-only mode requested; production ROI test audit was skipped.", flush=True)
        return 0

    code_files = [
        "analysis/grid-detector-visual-audit-tools/emulate_production_roi.py",
        "prepare_roi_source_corpus.py", "prepare_dataset.py", "train_grid_detector.py",
        "grid_vision_19_34_3/data.py", "grid_vision_19_34_3/inference.py", "grid_vision_19_34_3/model.py",
        "grid_vision_19_34_3/symmetry.py", "grid_vision_19_34_3/roi_simulation.py",
        "grid_vision_19_34_3/roi_training_cache.py", "grid_peak_policy.py", "go_vision/model.py",
        "go_vision/color.py", "../go_vision/color.py",
        "../grid_vision_19_34_3/inference.py",
        "go_vision/framing.py", "image_utils.py", "roi_blur.py", "roi_selector.py",
    ]
    code_sha = hashlib.sha256(json.dumps({k: sha(PROJECT / k) for k in code_files}, sort_keys=True).encode()).hexdigest()
    state_sha = hashlib.sha256(json.dumps({k: v["sha256"] for k, v in state_checkpoints.items()}, sort_keys=True).encode()).hexdigest()[:8]
    data_sha = hashlib.sha256(json.dumps({"ordinary": ordinary_counts, "challenge": challenge_counts,
                                         "ordinary_path": str(ordinary), "challenge_path": str(challenge),
                                         "source_manifest_sha256": source_manifest_sha}, sort_keys=True).encode()).hexdigest()[:8]
    emulator_out = args.run_root / "verification" / f"roi-emulator-{sha(trained_checkpoint)[:8]}-{state_sha}-{data_sha}-{code_sha[:8]}"
    command = [sys.executable, str(PROJECT / "analysis/grid-detector-visual-audit-tools/emulate_production_roi.py"),
               "--data", str(ordinary), "--challenge-data", str(challenge),
               "--checkpoint", str(trained_checkpoint), "--state-runs-root", str(old_runs),
               "--out", str(emulator_out), "--threshold", str(args.threshold), "--threads", str(args.threads)]
    if args.max_images:
        command.extend(["--max-images", str(args.max_images)])
    emulator_marker = emulator_out / "emulator_complete.json"
    if emulator_marker.is_file() and not args.max_images:
        print(f"[reuse] Completed production ROI validation already exists: {emulator_out}", flush=True)
    else:
        run(command, args.run_root / "logs/production-roi-emulator.log")
    if args.max_images:
        print("Smoke-limited production ROI audit finished; no full-audit completion summary was created.", flush=True)
        return 0
    marker = emulator_out / "emulator_complete.json"
    if not marker.is_file():
        raise RuntimeError("Production ROI emulator did not write its completion marker; inspect progress.jsonl and failures/.")

    summary = {
        "version": args.pipeline_label, "completed": True, "completed_at": time.time(),
        "base": "v1.7 experiment-owned state classifiers; grid detector initialized according to the explicit initialization setting",
        "shared_pipeline_assets": str(asset_manifest_path),
        "grid_initialization": ("random-from-scratch" if args.init_checkpoint is None else "weights-only-from-checkpoint; optimizer and scheduler fresh"),
        "learning_rate": float(args.lr),
        "trained_grid_checkpoint": {"path": str(trained_checkpoint), "sha256": sha(trained_checkpoint),
                                    "training_dir": str(trained_checkpoint.parent), "training_marker": str(trained_checkpoint.parent / "pipeline-complete.json")},
        "state_checkpoints_reused_or_trained": state_checkpoints,
        "ordinary_train_val_test_boards_by_size": ordinary_counts,
        "challenge_test_boards_by_size": challenge_counts,
        "experiment_isolated_from_v26": True,
        "experiment_roi_source_root": str(source_root),
        "roi_emulator_output": str(emulator_out),
        "roi_scenarios": ["expand_03", "expand_05", "expand_08", "corner_perturbed", "asymmetric"],
        "training": {"grid_detector_trained": True,
                     "grid_epochs_requested": args.epochs,
                     "grid_patience": args.patience,
                     "state_epochs_requested": args.state_epochs,
                     "state_patience": args.state_patience,
                     "state_classifiers_trained_only_if_missing_or_incomplete": True,
                     "state_classifier_actions": {k: v.get("action", "unknown") for k, v in state_checkpoints.items()},
                     "coordinate_loss": "per-sample minimum across all eight D4 indexings",
                     "input_emulator": "production four-click ROI -> outside polygon blur -> full-frame letterbox -> bbox crop -> crop letterbox",
                     "roi_training_probability": 1.0,
                     "roi_view_mode": args.roi_view_mode,
                     "all_five_cached_roi_scenarios_per_source_image": args.roi_view_mode == "all",
                     "grid_loss": "weighted heatmap BCE + per-sample D4-minimized coordinate loss + board-size cross entropy; no differentiable phase-ranking loss",
                     "shared_roi_cache": str(args.roi_cache_dir) if args.roi_cache_dir else str(default_cache_root()),
                     "preprocessing_timing": "ROI click geometry, outside blur and crop are prepared before epoch 1 and reused from persistent cache",
                     "validation": "one stable balanced assignment across five ROI scenarios plus full-frame secondary diagnostic",
                     "validation_metric_note": "ground-truth anchors outside the 256x256 model output are excluded on all four boundaries; cropped-out labels are not false negatives"},
        "camera_effects_replayed_once_during_shared_source_preparation": True,
        "camera_effects_replayed_during_roi_emulation": False,
        "roi_blur_replayed_during_training_from_clean_full_frame_source": True,
        "original_raw_and_v19_34_prepared_data_modified": False,
        "blender_invoked_only_for_missing_v1_7_raw_samples": True,
    }
    out = args.run_root
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / f"pipeline_v{args.pipeline_label}_summary-{sha(trained_checkpoint)[:12]}.json"
    if not summary_path.exists():
        temp = summary_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temp, summary_path)
    print(f"v{args.pipeline_label} D4+production-ROI training and production ROI audit completed: {emulator_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
