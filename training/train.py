#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from go_vision.data import BoardImageDataset, KNOWN_PROFILES, normalize_profile_name
from go_vision.geometry import (GEOMETRY_CHANNELS, GEOMETRY_FEATURE_NAMES,
                                GEOMETRY_SCHEMA_VERSION, STONE_CENTER_HEIGHT_CELLS)
from go_vision.framing import (DEFAULT_PATCH_SPAN_CELLS, nearest_odd_pixels)
from go_vision.model import (GoBoardStateNet, MIN_PATCH_SIZE_PIXELS, MAX_PATCH_SIZE_PIXELS)


def parse_patch_size(value: str) -> int:
    """Parse an odd local-patch width in canonical-image pixels.

    The reference grid pitch is 24 px, so a width P spans (P - 1) / 24
    grid spacings. Restricting the range prevents accidentally requesting
    tiny, uninformative patches or very large, expensive CPU batches.
    """
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("patch size must be an integer number of pixels") from exc
    if size < MIN_PATCH_SIZE_PIXELS or size > MAX_PATCH_SIZE_PIXELS:
        raise argparse.ArgumentTypeError(
            f"patch size must be between {MIN_PATCH_SIZE_PIXELS} and {MAX_PATCH_SIZE_PIXELS} pixels")
    if size % 2 == 0:
        raise argparse.ArgumentTypeError("patch size must be odd so the patch is centered on a pixel")
    return size


def parse_profile_list(value: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("provide a comma-separated list of profile names")
    try:
        normalized = [normalize_profile_name(item) for item in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if len(set(normalized)) != len(normalized):
        raise argparse.ArgumentTypeError("profile list contains duplicates after alias normalization")
    return normalized


def parse_args():
    p = argparse.ArgumentParser(description="Train a CPU-friendly grid-aware Go board classifier")
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--out", type=Path, default=Path("runs/go-board-v1"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--patch-size", "--patch-raster-size", dest="patch_size",
        type=parse_patch_size, default=57, metavar="ODD_PIXELS",
        help=(f"fixed CNN input raster ({MIN_PATCH_SIZE_PIXELS}–{MAX_PATCH_SIZE_PIXELS}, odd only; default: 57). "
              "The physical source crop is sized by --patch-span-cells, then resampled to this raster."),
    )
    p.add_argument("--patch-span-cells", type=float, default=DEFAULT_PATCH_SPAN_CELLS,
                   help="physical source-patch width in grid-cell units before resampling to --patch-size (default: 2.333)")
    p.add_argument("--patch-displacement", choices=("on", "off"), default="on",
                   help="recenter each state patch using schema-v3 raised-stone displacement vectors (default: on; automatically ineffective when geometry is disabled)")
    p.add_argument("--patch-input-mode", choices=("single", "paired", "two_branch"), default="two_branch",
                   help=("single feeds one patch (displaced when --patch-displacement on); paired concatenates "
                         "ground-centred and displaced views into one six-channel patch encoder; two_branch "
                         "uses independent ground-centred and displaced encoders with fused embeddings. "
                         "paired/two_branch require schema-v3 geometry and displacement on, and automatically "
                         "disable --blurred-view (default: two_branch)."))
    p.add_argument("--color-space", choices=("rgb", "lab"), default="lab",
                   help="input color space; Lab uses normalized CIELAB D65 (default: lab)")
    p.add_argument("--blurred-view", choices=("include", "exclude"), default="exclude",
                   help="include the prepared blurred RGB/Lab view alongside sharp, or train on sharp only (default: exclude)")
    profile_group = p.add_mutually_exclusive_group()
    profile_group.add_argument("--include-profiles", type=parse_profile_list, default=None,
                               metavar="LIST", help="train only on these comma-separated sets; validation remains unfiltered")
    profile_group.add_argument("--exclude-profiles", type=parse_profile_list, default=None,
                               metavar="LIST", help="start with all training sets and exclude these comma-separated profiles")
    p.add_argument("--position-features", choices=("on", "off"), default="on",
                   help="condition the model on interior/edge/corner intersection class (default: on)")
    p.add_argument("--geometry-features", choices=("on", "off"), default="on",
                   help="use all eight grid/perspective geometry channels, or disable geometry conditioning entirely (default: on)")
    p.add_argument("--embedding-dim", type=int, choices=(32, 48, 64, 80), default=48,
                   help="size of each local patch embedding; 64 is a modestly wider experiment (default: 48)")
    p.add_argument("--encoder-width", type=int, choices=(40, 48, 56), default=40,
                   help="final local encoder channel width; higher values increase patch-encoder capacity and CPU cost (default: 40)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=0, help="0 is most predictable on a laptop; try 2 for faster input loading")
    p.add_argument("--lr", type=float, default=7e-4,
                   help="AdamW learning rate (default 7e-4); for noisy validation swings, a controlled 3e-4 comparison may be useful")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--occlusion-loss-weight", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=20261111)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--max-train-images", type=int, default=0, help="0 uses every training image")
    p.add_argument("--max-val-images", type=int, default=0, help="0 uses every validation image")
    p.add_argument("--no-augment", action="store_true")
    args = p.parse_args()
    if args.patch_input_mode in ("paired", "two_branch"):
        if args.patch_displacement != "on":
            p.error(f"--patch-input-mode {args.patch_input_mode} requires --patch-displacement on")
        if args.geometry_features != "on":
            p.error(f"--patch-input-mode {args.patch_input_mode} requires --geometry-features on (schema-v3 physical parallax)")
        if args.blurred_view != "exclude":
            print(f"[info] --patch-input-mode {args.patch_input_mode} automatically disables --blurred-view; using sharp-only patches.", flush=True)
            args.blurred_view = "exclude"
    return args


def require_explicit_state_frame(dataset, split_name: str) -> None:
    """Prevent new state models from silently training on pre-frame metadata."""
    if getattr(dataset, "rectified_frame_config", None) is None or getattr(dataset, "rectified_border_cells", None) is None:
        raise SystemExit(
            f"The {split_name} prepared split does not record its state-image rectification border. "
            "It predates the cell-unit state framing. Re-prepare the existing raw Blender images "
            "with reprepare_existing_raw.py --state-border-cells 2.75 (5.5 cells total; 2.75 per side); Blender rendering is not required."
        )


def subset_dataset(ds, max_items):
    if max_items <= 0 or max_items >= len(ds):
        return ds
    rng = np.random.default_rng(991)
    chosen = sorted(rng.choice(len(ds), size=max_items, replace=False).tolist())
    from torch.utils.data import Subset
    return Subset(ds, chosen)


def metric_summary(conf: torch.Tensor):
    per_class = {}
    f1s = []
    recalls = []
    for c, name in enumerate(("empty", "black", "white")):
        tp = int(conf[c, c])
        fp = int(conf[:, c].sum()) - tp
        fn = int(conf[c, :].sum()) - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1,
                           "support": int(conf[c, :].sum())}
        f1s.append(f1); recalls.append(recall)
    return per_class, float(np.mean(f1s)), float(np.mean(recalls))


def evaluate_model(model, loader, state_criterion, occ_criterion, occ_loss_weight, device,
                   profile_by_stem=None):
    model.eval()
    total_loss = 0.0
    total_state_loss = 0.0
    total_nodes = 0
    total_correct = 0
    exact_boards = 0
    board_count = 0
    conf = torch.zeros((3, 3), dtype=torch.int64)
    occ_tp = occ_fp = occ_fn = occ_tn = 0
    per_profile: dict[str, dict] = {}
    with torch.inference_mode():
        for images, geometry, target, occ_target, stems in loader:
            images = images.to(device)
            geometry = geometry.to(device)
            target = target.to(device)
            occ_target = occ_target.to(device)
            state_logits, occ_logits = model(images, geometry if model.geometry_channels else None)
            state_loss = state_criterion(state_logits, target)
            occ_loss = occ_criterion(occ_logits, occ_target)
            loss = state_loss + occ_loss_weight * occ_loss
            total_loss += float(loss.item()) * target.numel()
            total_state_loss += float(state_loss.item()) * target.numel()
            pred = state_logits.argmax(dim=1)
            total_nodes += target.numel()
            total_correct += int((pred == target).sum().item())
            exact_boards += int((pred == target).flatten(1).all(1).sum().item())
            board_count += target.shape[0]
            for t, q in zip(target.flatten().cpu(), pred.flatten().cpu()):
                conf[int(t), int(q)] += 1
            occ_pred = torch.sigmoid(occ_logits) >= 0.5
            occ_true = occ_target >= 0.5
            occ_tp += int((occ_pred & occ_true).sum().item())
            occ_fp += int((occ_pred & ~occ_true).sum().item())
            occ_fn += int((~occ_pred & occ_true).sum().item())
            occ_tn += int((~occ_pred & ~occ_true).sum().item())
            if profile_by_stem is not None:
                for i, stem in enumerate(stems):
                    profile = profile_by_stem.get(str(stem), "unknown")
                    rec = per_profile.setdefault(profile, {
                        "confusion": torch.zeros((3, 3), dtype=torch.int64),
                        "boards": 0, "nodes": 0, "correct": 0, "exact": 0,
                    })
                    true_i = target[i].detach().cpu().reshape(-1)
                    pred_i = pred[i].detach().cpu().reshape(-1)
                    rec["boards"] += 1
                    rec["nodes"] += true_i.numel()
                    rec["correct"] += int((true_i == pred_i).sum().item())
                    rec["exact"] += int((true_i == pred_i).all().item())
                    for t, q in zip(true_i, pred_i):
                        rec["confusion"][int(t), int(q)] += 1
    per_class, macro_f1, balanced_accuracy = metric_summary(conf)
    profile_summary = {}
    for profile, rec in sorted(per_profile.items()):
        class_metrics, profile_f1, _ = metric_summary(rec["confusion"])
        profile_summary[profile] = {
            "boards": rec["boards"],
            "node_accuracy": rec["correct"] / max(rec["nodes"], 1),
            "board_exact_accuracy": rec["exact"] / max(rec["boards"], 1),
            "macro_f1": profile_f1,
            "per_class": class_metrics,
        }
    occ_precision = occ_tp / max(occ_tp + occ_fp, 1)
    occ_recall = occ_tp / max(occ_tp + occ_fn, 1)
    occ_f1 = 2 * occ_precision * occ_recall / max(occ_precision + occ_recall, 1e-12)
    return {
        "loss": total_loss / max(total_nodes, 1),
        "state_loss": total_state_loss / max(total_nodes, 1),
        "intersection_accuracy": total_correct / max(total_nodes, 1),
        "board_exact_accuracy": exact_boards / max(board_count, 1),
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "boards": board_count,
        "per_class": per_class,
        "by_profile": profile_summary,
        "confusion_true_rows_pred_cols": conf.tolist(),
        "occlusion": {
            "precision": occ_precision, "recall": occ_recall, "f1": occ_f1,
            "true_positive": occ_tp, "false_positive": occ_fp,
            "false_negative": occ_fn, "true_negative": occ_tn,
        },
    }


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        raise SystemExit("--epochs, --batch-size and --threads must be positive")
    if args.occlusion_loss_weight < 0:
        raise SystemExit("--occlusion-loss-weight must be non-negative")
    if not np.isfinite(args.patch_span_cells) or not 0.5 <= args.patch_span_cells <= 8.0:
        raise SystemExit("--patch-span-cells must be finite and in [0.5, 8.0]")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, args.threads)))
    except RuntimeError:
        pass  # Can happen in notebooks or when this process was already initialized.
    device = torch.device("cpu")  # Deliberately CPU-only; no CUDA/XPU assumptions.

    # New state models learn projection conditioning from the prepared images'
    # projected grid-point annotations, never from Blender camera-pose fields.
    use_blurred_view = args.blurred_view == "include"
    use_position_features = args.position_features == "on"
    use_geometry_features = args.geometry_features == "on"
    train_base = BoardImageDataset(
        args.data / "train", augment=not args.no_augment, require_geometry=use_geometry_features,
        color_space=args.color_space, use_blurred_view=use_blurred_view,
        include_profiles=args.include_profiles, exclude_profiles=args.exclude_profiles,
        geometry_schema_version=GEOMETRY_SCHEMA_VERSION, use_geometry=use_geometry_features)
    # Keep validation unfiltered by default: profile filtering changes training
    # only, so validation measures generalization to the full held-out mix.
    val_base = BoardImageDataset(
        args.data / "val", augment=False, require_geometry=use_geometry_features,
        color_space=args.color_space, use_blurred_view=use_blurred_view,
        geometry_schema_version=GEOMETRY_SCHEMA_VERSION, use_geometry=use_geometry_features)
    require_explicit_state_frame(train_base, "training")
    require_explicit_state_frame(val_base, "validation")
    if train_base.board_size != val_base.board_size:
        raise SystemExit(f"Train board size {train_base.board_size} differs from validation size {val_base.board_size}")
    board_size = train_base.board_size
    train_ds = subset_dataset(train_base, args.max_train_images)
    val_ds = subset_dataset(val_base, args.max_val_images)
    workers = max(0, args.workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=workers, pin_memory=False, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=workers, pin_memory=False, drop_last=False)

    counts = train_base.class_counts.astype(np.float64)
    weights = np.sqrt(counts.sum() / (3.0 * np.maximum(counts, 1)))
    weights = np.clip(weights, 0.65, 3.0)
    weights = weights / weights.mean()
    state_class_weights = np.asarray(weights, dtype=np.float32).tolist()
    state_label_smoothing = 0.01
    state_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(state_class_weights, dtype=torch.float32, device=device),
        label_smoothing=state_label_smoothing)
    positives = int(train_base.occlusion_positive_count)
    total_occ = int(train_base.occlusion_labelled_count)
    negatives = max(total_occ - positives, 0)
    if positives:
        pos_weight = float(np.clip(negatives / positives, 1.0, 20.0))
    else:
        pos_weight = 1.0
        print("[warn] no positive occlusion labels found. Use the updated Blender renderer; otherwise the auxiliary occlusion head cannot learn this case.", flush=True)
    occlusion_pos_weight = float(np.float32(pos_weight))
    occ_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(occlusion_pos_weight, dtype=torch.float32, device=device))

    frame_keys = ("rectified_size", "rectified_grid_first", "rectified_grid_last", "rectified_border_cells")
    if (train_base.rectified_size != val_base.rectified_size
            or abs(train_base.rectified_grid_first - val_base.rectified_grid_first) > 1e-5
            or abs(train_base.rectified_grid_last - val_base.rectified_grid_last) > 1e-5
            or train_base.rectified_border_cells != val_base.rectified_border_cells):
        raise SystemExit("Training and validation sets use different state-image rectification layouts. Reprepare them together with the same --state-border-cells value.")
    effective_patch_displacement = bool(args.patch_displacement == "on" and use_geometry_features)
    if args.patch_displacement == "on" and not use_geometry_features:
        print("[info] --patch-displacement requested but geometry is off; patch recentering is therefore disabled.", flush=True)
    native_patch_px = nearest_odd_pixels(args.patch_span_cells * (
        (train_base.rectified_grid_last - train_base.rectified_grid_first) / float(board_size - 1)))
    # The recommended/default fixed 57px raster is resampled from a source
    # crop whose physical extent is fixed in grid-cell units. Passing
    # --patch-size explicitly selects another fixed raster; passing the
    # special value None is not exposed through the public CLI.
    network_patch_size = native_patch_px if args.patch_size is None else args.patch_size
    patch_sampling_mode = "cell_native" if args.patch_size is None else "cell_scaled"
    model_channels = 6 if use_blurred_view else 3
    model_config = {"board_size": board_size, "channels": model_channels,
                    "patch_size": network_patch_size, "patch_stride": 24,
                    "patch_span_cells": float(args.patch_span_cells),
                    "patch_sampling_mode": patch_sampling_mode,
                    "patch_displacement_enabled": effective_patch_displacement,
                    "patch_input_mode": args.patch_input_mode,
                    "grid_first": float(train_base.rectified_grid_first),
                    "grid_last": float(train_base.rectified_grid_last),
                    "rectified_size": int(train_base.rectified_size),
                    "rectified_border_cells": train_base.rectified_border_cells,
                    "embedding_dim": args.embedding_dim, "grid_channels": 64,
                    "encoder_width": args.encoder_width,
                    "geometry_channels": GEOMETRY_CHANNELS if use_geometry_features else 0,
                    "geometry_schema_version": GEOMETRY_SCHEMA_VERSION,
                    "position_channels": 3 if use_position_features else 0}
    model = GoBoardStateNet(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=2e-5)
    start_epoch = 0; best_score = -1.0; no_improve = 0
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_config = checkpoint.get("model_config", {})
        resume_size = int(resume_config.get("board_size", board_size))
        if resume_size != board_size:
            raise SystemExit(f"Cannot resume a {resume_size}x{resume_size} checkpoint on a {board_size}x{board_size} dataset")
        if ("grid_first" not in resume_config or "grid_last" not in resume_config
                or abs(float(resume_config["grid_first"]) - float(model_config["grid_first"])) > 1e-5
                or abs(float(resume_config["grid_last"]) - float(model_config["grid_last"])) > 1e-5):
            raise SystemExit("The resume checkpoint uses a different rectified state-image framing. Start a fresh run with the new prepared data.")
        architecture_keys = ("channels", "patch_size", "patch_stride", "patch_span_cells", "patch_sampling_mode",
                             "patch_displacement_enabled", "patch_input_mode", "embedding_dim", "grid_channels", "encoder_width",
                             "geometry_channels", "position_channels", "geometry_schema_version",
                             "rectified_size", "rectified_border_cells")
        legacy_defaults = {"channels": 6, "patch_size": 65, "patch_stride": 24,
                           "patch_span_cells": (65 - 1) / 24.0,
                           "patch_sampling_mode": "reference_scaled",
                           "patch_displacement_enabled": False, "patch_input_mode": "single",
                           "embedding_dim": 48, "grid_channels": 64, "encoder_width": 40,
                           "geometry_channels": 0, "position_channels": 0,
                           "geometry_schema_version": 1,
                           "rectified_size": 512, "rectified_border_cells": None}
        expected_architecture = {key: model_config[key] for key in architecture_keys}
        actual_architecture = {key: resume_config.get(key, legacy_defaults[key]) for key in architecture_keys}
        if actual_architecture != expected_architecture:
            raise SystemExit(
                "The resume checkpoint uses a different state-model architecture. "
                f"Expected {expected_architecture}, found {actual_architecture}. "
                "Start a new run directory for this input/architecture configuration."
            )
        old_input_spec = checkpoint.get("input_spec", {})
        old_color_space = old_input_spec.get("color_space", "rgb")
        old_blurred_view = old_input_spec.get("blurred_view", int(actual_architecture["channels"]) == 6)
        if (old_color_space != args.color_space or bool(old_blurred_view) != use_blurred_view):
            raise SystemExit(
                "Cannot resume with a different color-space or blurred-view input configuration. "
                f"Checkpoint uses color_space={old_color_space}, blurred_view={old_blurred_view}; "
                f"requested color_space={args.color_space}, blurred_view={use_blurred_view}. Start a fresh run."
            )
        old_training_args = checkpoint.get("training_args", {})
        def canon_profiles(v):
            return None if not v else sorted(normalize_profile_name(x) for x in v)
        if (canon_profiles(old_training_args.get("include_profiles")) != canon_profiles(args.include_profiles)
                or canon_profiles(old_training_args.get("exclude_profiles")) != canon_profiles(args.exclude_profiles)):
            raise SystemExit("Cannot resume after changing --include-profiles/--exclude-profiles; use a fresh output/checkpoint.")
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        best_score = float(checkpoint.get("best_val_macro_f1", checkpoint.get("best_val_node_accuracy", -1.0)))
        print(f"Resumed {args.resume} at epoch {start_epoch}; best validation macro-F1={best_score:.4f}")

    csv_path = args.out / "history.csv"
    fieldnames = ["epoch", "train_loss", "val_loss", "val_macro_f1", "val_node_accuracy",
                  "val_board_exact_accuracy", "val_occlusion_f1", "lr", "seconds"]
    if not csv_path.exists() or start_epoch == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    train_profile_counts = Counter(train_base.profile_by_stem[s] for s in train_base.stems)
    val_profile_counts = Counter(val_base.profile_by_stem[s] for s in val_base.stems)
    print(f"CPU training | board={board_size}x{board_size} | train boards={len(train_ds)} val boards={len(val_ds)} | threads={args.threads} batch={args.batch_size}")
    if patch_sampling_mode == "cell_native":
        print(f"Patch: source span={args.patch_span_cells:.3f} cells -> native odd crop={native_patch_px}px -> CNN input={network_patch_size}x{network_patch_size} (direct; no resampling); parallax recentering={effective_patch_displacement}")
    else:
        print(f"Patch: source span={args.patch_span_cells:.3f} cells -> native odd crop={native_patch_px}px -> CNN input={network_patch_size}x{network_patch_size} (resampled); parallax recentering={effective_patch_displacement}")
    if args.patch_input_mode == "paired":
        print("Patch CNN input: paired ground-centred + parallax-displaced sharp patches concatenated into one six-channel encoder; blurred view disabled.", flush=True)
    elif args.patch_input_mode == "two_branch":
        print("Patch CNN input: two independent sharp encoders (ground-centred and parallax-displaced); embeddings fused; blurred view disabled.", flush=True)
    else:
        print("Patch CNN input: single patch (parallax-displaced when recentering is enabled).", flush=True)
    print(f"Rectification: size={model.rectified_size}px, grid centers={model.grid_first:.2f}..{model.grid_last:.2f}px, border={train_base.rectified_border_cells} cells/side "
          f"({2.0 * train_base.rectified_border_cells if train_base.rectified_border_cells is not None else 'unknown'} total)")
    print(f"Input: color_space={args.color_space}, blurred_view={args.blurred_view}, geometry_features={args.geometry_features}, position_features={args.position_features}, embedding_dim={args.embedding_dim}, encoder_width={args.encoder_width}")
    print(f"Training profiles: {dict(sorted(train_profile_counts.items()))}")
    print(f"Validation profiles (unfiltered): {dict(sorted(val_profile_counts.items()))}")
    print(f"Class counts (empty, black, white)={counts.astype(int).tolist()} | state loss weights={weights.round(3).tolist()}")
    print(f"Occlusion positives={positives}/{total_occ} | BCE positive weight={pos_weight:.2f} | aux weight={args.occlusion_loss_weight}")
    for epoch in range(start_epoch, args.epochs):
        tick = time.time()
        model.train()
        train_loss_sum = 0.0; train_nodes = 0
        for step, (images, geometry, target, occ_target, _stems) in enumerate(train_loader, start=1):
            images = images.to(device)
            geometry = geometry.to(device)
            target = target.to(device)
            occ_target = occ_target.to(device)
            optimizer.zero_grad(set_to_none=True)
            state_logits, occ_logits = model(images, geometry if model.geometry_channels else None)
            state_loss = state_criterion(state_logits, target)
            occ_loss = occ_criterion(occ_logits, occ_target)
            loss = state_loss + args.occlusion_loss_weight * occ_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * target.numel()
            train_nodes += target.numel()
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(f"epoch {epoch+1}/{args.epochs} step {step}/{len(train_loader)} loss={loss.item():.4f} state={state_loss.item():.4f} occ={occ_loss.item():.4f}", flush=True)
        train_loss = train_loss_sum / max(train_nodes, 1)
        val_stats = evaluate_model(model, val_loader, state_criterion, occ_criterion,
                                   args.occlusion_loss_weight, device,
                                   profile_by_stem=val_base.profile_by_stem)
        score = val_stats["macro_f1"]
        scheduler.step(score)
        seconds = time.time() - tick
        lr = optimizer.param_groups[0]["lr"]
        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_stats["loss"],
               "val_macro_f1": val_stats["macro_f1"],
               "val_node_accuracy": val_stats["intersection_accuracy"],
               "val_board_exact_accuracy": val_stats["board_exact_accuracy"],
               "val_occlusion_f1": val_stats["occlusion"]["f1"], "lr": lr, "seconds": seconds}
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        payload = {
            "epoch": epoch + 1, "model_config": model_config,
            "loss_config": {
                "state": {
                    "loss": "torch.nn.CrossEntropyLoss",
                    "class_order": ["empty", "black", "white"],
                    "class_counts": counts.astype(int).tolist(),
                    "class_weights": state_class_weights,
                    "label_smoothing": state_label_smoothing,
                },
                "occlusion": {
                    "loss": "torch.nn.BCEWithLogitsLoss",
                    "positive_count": positives,
                    "labelled_count": total_occ,
                    "positive_weight": occlusion_pos_weight,
                    "auxiliary_loss_weight": args.occlusion_loss_weight,
                },
            },
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "best_val_macro_f1": max(best_score, score),
            "best_val_node_accuracy": val_stats["intersection_accuracy"],
            "class_names": ["empty", "black", "white"],
            "occlusion_target": "empty intersection whose board-plane camera ray is blocked by a foreground stone",
            "input_spec": {"channels": ("sharp RGB/Lab then blurred RGB/Lab" if use_blurred_view else "sharp RGB/Lab only"),
                           "color_space": args.color_space,
                           "blurred_view": use_blurred_view,
                           "normalization_rgb": "sRGB [0,1]",
                           "normalization_lab": "CIELAB D65/2 degree; L*/100, a*/128, b*/128",
                           "rectified_size": model.rectified_size,
                           "rectified_border_cells": model.rectified_border_cells,
                           "rectified_border_cells_total": (2.0 * model.rectified_border_cells
                                                             if model.rectified_border_cells is not None else None),
                           "grid_first_px": model.grid_first, "grid_last_px": model.grid_last,
                           "grid_pitch_px": (model.grid_last - model.grid_first) / (board_size - 1),
                           "patch_reference_stride_px": 24,
                           "patch_size_px": model.patch_size,
                           "patch_span_cells": model.patch_span_cells,
                           "patch_sampling_mode": model.patch_sampling_mode,
                           "patch_input_mode": model.patch_input_mode,
                           "patch_encoder_input_channels": model.patch_encoder_input_channels,
                           "patch_encoder_total_input_channels": model.patch_encoder_total_input_channels,
                           "patch_branch_count": model.patch_branch_count,
                           "patch_encoder_architecture": ("two independent three-channel patch encoders (ground-centred and parallax-displaced), embeddings concatenated and linearly fused to embedding_dim"
                                                           if model.patch_input_mode == "two_branch" else
                                                           ("one six-channel patch encoder receiving ground-centred then parallax-displaced RGB/Lab channels"
                                                            if model.patch_input_mode == "paired" else
                                                            "one patch encoder receiving a single sharp RGB/Lab patch")),
                           "patch_view_order": ("ground-centred branch followed by matching parallax-displaced branch"
                                                if model.patch_input_mode == "two_branch" else
                                                ("ground-centred sharp RGB/Lab channels followed by matching parallax-displaced sharp RGB/Lab channels"
                                                 if model.patch_input_mode == "paired" else
                                                 "single sharp RGB/Lab patch; parallax-displaced when enabled")),
                           "patch_native_source_width_px": native_patch_px,
                           "patch_cnn_input_width_px": model.patch_size,
                           "patch_resampled_before_cnn": bool(model.patch_sampling_mode == "cell_scaled"),
                           "patch_sampling": ("centered source crop sized in grid-cell units and rounded to nearest odd native pixel width; passed directly to CNN without resampling; sampling centre optionally shifted by predicted raised-stone parallax"
                                              if model.patch_sampling_mode == "cell_native" else
                                              "centered source crop sized in grid-cell units, rounded to nearest odd native pixel width, then resampled to explicit fixed CNN raster; sampling centre optionally shifted by predicted raised-stone parallax"),
                           "normalization": "rectified grid spacing is derived from per-size rectified_grid_first_px/last_px metadata; the configured border is measured in grid-cell units",
                           "geometry_channels": (list(GEOMETRY_FEATURE_NAMES) if use_geometry_features else []),
                           "geometry_enabled": use_geometry_features,
                           "position_channels": (["interior", "edge", "corner"] if use_position_features else []),
                           "profile_filter_training_only": {"include": args.include_profiles, "exclude": args.exclude_profiles},
                           "geometry_schema_version": GEOMETRY_SCHEMA_VERSION,
                           "geometry_feature_scaling": ({
                               "pitch_log_clip": 1.5,
                               "parallax_stone_center_height_cells": STONE_CENTER_HEIGHT_CELLS,
                               "parallax_component_units": "signed displacement in rectified grid-cell units; positive col/row follow increasing grid indices",
                               "parallax_magnitude_units": "rectified grid-cell units; raw Euclidean magnitude, not normalized",
                               "parallax_solution_valid": "1 when focal length and a physically oriented pinhole pose are recoverable from grid vanishing points under square-pixel, zero-skew, image-centred-principal-point assumptions; 0 otherwise",
                               "parallax_invalid_values": "displacement components and magnitude are zero when solution_valid=0",
                           } if use_geometry_features else {}),
                           "patch_displacement_enabled": bool(model.patch_displacement_enabled),
                           "patch_displacement_note": ("Each local crop is shifted by schema-v3 signed raised-centre displacement in rectified grid-cell units; state labels remain attached to the original ground-plane intersections." if model.patch_displacement_enabled else "Patch centres remain on the ground-plane grid intersections."),
                           "geometry_source": ("training: ideal projected grid_points_px plus synthetic lens distortion parameters from prepared metadata; inference: detected/fitted grid homography plus estimated Brown-Conrady distortion. Camera-pose metadata is not used."
                                               if use_geometry_features else "disabled; model receives no grid/perspective geometry channels"),
                           "corner_order": "row0-col0, row0-lastcol, lastrow-lastcol, lastrow-col0"},
            "training_args": vars(args) | {"data": str(args.data), "out": str(args.out),
                                            "resume": str(args.resume) if args.resume else None},
        }
        torch.save(payload, args.out / "last.pt")
        print(f"epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_stats['loss']:.4f} "
              f"macro-F1={score:.4f} node_acc={val_stats['intersection_accuracy']:.4f} "
              f"board_exact={val_stats['board_exact_accuracy']:.4f} "
              f"occ_F1={val_stats['occlusion']['f1']:.3f} seconds={seconds:.1f}")
        print("  per-class F1:", {k: round(v["f1"], 3) for k, v in val_stats["per_class"].items()})
        (args.out / "last_validation.json").write_text(json.dumps(val_stats, indent=2), encoding="utf-8")
        if score > best_score + 1e-5:
            best_score = score; no_improve = 0
            payload["best_val_macro_f1"] = best_score
            payload["best_val_node_accuracy"] = val_stats["intersection_accuracy"]
            torch.save(payload, args.out / "best.pt")
            (args.out / "best_validation.json").write_text(json.dumps(val_stats, indent=2), encoding="utf-8")
        else:
            no_improve += 1
        if no_improve >= args.patience:
            print(f"Early stopping: no macro-F1 improvement for {args.patience} epochs")
            break
    print(f"Best checkpoint: {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
