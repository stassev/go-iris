#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Train the whole-image grid detector/calibrator using synthetic point labels."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import cv2

from grid_vision_19_34_3.data import GridDataset
from grid_vision_19_34_3.model import GridDetector
from grid_vision_19_34_3.inference import _extract_heatmap_peaks
from grid_vision_19_34_3.roi_training_cache import default_cache_root
from grid_peak_policy import grid_peak_budget


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/go-board-roi-source-v1/ordinary/prepared"),
                   help="Shared clean full-frame ROI-source corpus with size-N/train and size-N/val")
    p.add_argument("--out", type=Path, default=Path("runs/grid-auto-v1"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261027)
    p.add_argument("--color-space", choices=("rgb", "lab"), default="rgb",
                   help="Training/evaluation input representation; recorded in the checkpoint and honored by Python/browser inference")
    p.add_argument("--resume", type=Path, default=None,
                   help="Resume a 19.34.3 D4+ROI training checkpoint, including optimizer state")
    p.add_argument("--init-checkpoint", type=Path, default=None,
                   help="Initialize weights from a compatible prior grid detector; optimizer starts fresh")
    p.add_argument("--roi-probability", type=float, default=1.0,
                   help="Must remain 1.0: every training view uses the production four-click ROI emulator")
    p.add_argument("--roi-cache-dir", type=Path, default=None,
                   help="Persistent shared cache (default: <project-root>/data/go-board-production-roi-cache-v1; override with GO_BOARD_ROI_CACHE)")
    p.add_argument("--roi-view-mode", choices=("single", "all", "cycle"), default="single",
                   help="single (default): one stable pseudorandom cached scenario per source image; cycle: cache all five and rotate one per epoch; all: use all five as separate samples")
    p.add_argument("--max-train-images", type=int, default=0)
    p.add_argument("--max-val-images", type=int, default=0)
    return p.parse_args()


def validate_checkpoint_color_space(payload, requested_color_space: str, checkpoint_path) -> None:
    """Prevent resuming/initializing a model with a different input representation.

    Checkpoints predating this field are RGB checkpoints because RGB was the
    only grid-detector input representation before this experimental option.
    """
    saved = str(payload.get("input_color_space", "rgb")).strip().lower()
    requested = str(requested_color_space).strip().lower()
    if saved not in ("rgb", "lab"):
        raise ValueError(f"Checkpoint has unsupported input_color_space={saved!r}: {checkpoint_path}")
    if saved != requested:
        raise ValueError(
            f"Checkpoint input color space is {saved!r}, but this run requests {requested!r}: {checkpoint_path}. "
            "Use a checkpoint trained with the same --color-space, or start a fresh experiment."
        )


def make_subset(ds, limit, seed):
    if limit <= 0 or limit >= len(ds):
        return ds
    from torch.utils.data import Subset
    indices = sorted(np.random.default_rng(seed).choice(len(ds), limit, replace=False).tolist())
    return Subset(ds, indices)


def d4_coordinate_target_views(row_target: torch.Tensor, col_target: torch.Tensor):
    """Yield the eight D4-equivalent row/column-index target fields.

    The physical intersections and heatmap are unchanged by these reindexings;
    only the arbitrary row/column coordinate labels change. Minimizing over the
    group removes contradictory supervision when a square board has no visible
    orientation marker. The formulas follow np.rot90(arr, k) and row reflection.
    """
    r, c = row_target, col_target
    one = torch.ones_like(r)
    yield "identity", r, c
    yield "rotate90", one - c, r
    yield "rotate180", one - r, one - c
    yield "rotate270", c, one - r
    yield "reflect_rows", one - r, c
    yield "reflect_rows_rotate90", one - c, one - r
    yield "reflect_rows_rotate180", r, one - c
    yield "reflect_rows_rotate270", c, r


def losses(outputs, targets):
    hm_logits, row_pred, col_pred, size_logits = outputs
    heat, row_target, col_target, size_target = targets
    # The heatmap is a set-valued target and is already D4 invariant. Keep its
    # sparse weighted BCE; remove the artificial orientation choice only from
    # the row/column coordinate supervision.
    weights = 1.0 + 4.0 * (heat > 0.025).float() + 18.0 * heat
    hm_each = F.binary_cross_entropy_with_logits(hm_logits, heat, reduction="none")
    hm_per_image = (hm_each * weights).mean(dim=(1, 2, 3))
    hm_loss = hm_per_image.mean()

    mask = (heat > 0.12).float()
    denom = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
    d4_losses = []
    for _name, row_view, col_view in d4_coordinate_target_views(row_target, col_target):
        row_each = F.smooth_l1_loss(row_pred, row_view, reduction="none")
        col_each = F.smooth_l1_loss(col_pred, col_view, reduction="none")
        row_per_image = (row_each * mask).sum(dim=(1, 2, 3)) / denom
        col_per_image = (col_each * mask).sum(dim=(1, 2, 3)) / denom
        d4_losses.append(row_per_image + col_per_image)
    d4_stack = torch.stack(d4_losses, dim=1)  # [B, 8]
    best_coord_per_image, _best_d4_index = d4_stack.min(dim=1)
    coord_loss = best_coord_per_image.mean()

    size_per_image = F.cross_entropy(size_logits, size_target, reduction="none")
    size_loss = size_per_image.mean()
    total = hm_loss + 0.5 * coord_loss + 0.15 * size_loss
    return total, hm_loss, coord_loss, size_loss


def global_keypoint_detection_stats(probability_map, ground_truth_xy, board_size, threshold=0.035,
                                    match_radius_heatmap_px=4.0):
    """Measure keypoint detection with the exact production peak extractor.

    GT points whose centres fall outside the final 256x256 model input are
    excluded. Predictions are extracted with production's adaptive threshold,
    radius-2 NMS, subpixel centroid and board-size-aware 2*N^2 peak budget.
    """
    prob = np.asarray(probability_map, dtype=np.float32)
    gt = np.asarray(ground_truth_xy, dtype=np.float32).reshape(-1, 2)
    gt = gt[np.isfinite(gt).all(axis=1) & (gt[:, 0] >= 0) & (gt[:, 1] >= 0)
            & (gt[:, 0] < prob.shape[1]) & (gt[:, 1] < prob.shape[0])]
    pred, _confidence, _peak_diagnostics = _extract_heatmap_peaks(
        prob, threshold=float(threshold), max_peaks=grid_peak_budget(board_size), nms_radius=2.0)
    if not len(pred):
        return {"tp": 0, "fp": 0, "fn": len(gt), "candidate_count": 0,
                "raw_local_maxima": int(_peak_diagnostics.get("raw_local_maxima", 0)),
                "effective_peak_threshold": float(_peak_diagnostics.get("peak_threshold", threshold)),
                "matched_errors_input_px": []}
    if not len(gt):
        return {"tp": 0, "fp": int(len(pred)), "fn": 0, "candidate_count": int(len(pred)),
                "raw_local_maxima": int(_peak_diagnostics.get("raw_local_maxima", 0)),
                "effective_peak_threshold": float(_peak_diagnostics.get("peak_threshold", threshold)),
                "matched_errors_input_px": []}
    distances = cdist(gt, pred)
    gt_idx, pred_idx = linear_sum_assignment(distances)
    chosen = distances[gt_idx, pred_idx]
    matched = chosen <= float(match_radius_heatmap_px)
    errors_input_px = (chosen[matched] * 2.0).astype(float).tolist()
    tp = int(matched.sum())
    return {"tp": tp, "fp": int(len(pred) - tp), "fn": int(len(gt) - tp),
            "candidate_count": int(len(pred)),
            "raw_local_maxima": int(_peak_diagnostics.get("raw_local_maxima", 0)),
            "effective_peak_threshold": float(_peak_diagnostics.get("peak_threshold", threshold)),
            "matched_point_mean_error_input_px": float(np.mean(errors_input_px)) if errors_input_px else None,
            "matched_errors_input_px": errors_input_px}


def legacy_keypoint_detection_stats(probability_map, ground_truth_xy, board_size,
                                    threshold=0.035, match_radius_heatmap_px=4.0):
    """Reproduce the original v19.34 training F1 candidate policy.

    Uses a fixed 0.035 threshold, 3x3 local maxima without radius-2 NMS or
    subpixel centroids, and a top-score cap of max(2*N^2, 162). GT centres
    outside the supplied model canvas are excluded, as required for cropped
    ROI validation. This metric is diagnostic only; checkpoint selection uses
    the production-extractor F1 above.
    """
    prob = np.asarray(probability_map, dtype=np.float32)
    gt = np.asarray(ground_truth_xy, dtype=np.float32).reshape(-1, 2)
    gt = gt[np.isfinite(gt).all(axis=1) & (gt[:, 0] >= 0) & (gt[:, 1] >= 0)
            & (gt[:, 0] < prob.shape[1]) & (gt[:, 1] < prob.shape[0])]
    dilated = cv2.dilate(prob, np.ones((3, 3), np.uint8))
    ys, xs = np.where((prob >= float(threshold)) & (prob >= dilated - 1e-7))
    scores = prob[ys, xs]
    cap = grid_peak_budget(board_size)
    if len(scores) > cap:
        keep = np.argpartition(scores, -cap)[-cap:]
        xs, ys = xs[keep], ys[keep]
    pred = (np.column_stack((xs, ys)).astype(np.float32)
            if len(xs) else np.empty((0, 2), dtype=np.float32))
    if not len(pred):
        return {"tp": 0, "fp": 0, "fn": int(len(gt)), "candidate_count": 0}
    if not len(gt):
        return {"tp": 0, "fp": int(len(pred)), "fn": 0, "candidate_count": int(len(pred))}
    distances = cdist(gt, pred)
    gt_idx, pred_idx = linear_sum_assignment(distances)
    matched = distances[gt_idx, pred_idx] <= float(match_radius_heatmap_px)
    tp = int(matched.sum())
    return {"tp": tp, "fp": int(len(pred) - tp), "fn": int(len(gt) - tp),
            "candidate_count": int(len(pred))}


def should_replace_grid_checkpoint(current_f1: float, current_loss: float,
                                   best_f1: float, best_tie_loss: float) -> bool:
    """Select grid checkpoints by actual point-detection F1, using loss as tie-break.

    Total loss can improve while the heatmap remains too weak to decode a useful
    grid. F1 directly checks whole-image keypoint detection, including false peaks
    and missed intersections, so it is the primary selection criterion.
    """
    if current_f1 > best_f1 + 1e-6:
        return True
    return abs(current_f1 - best_f1) <= 1e-6 and current_loss < best_tie_loss - 1e-6


def evaluate(model, loader, device):
    model.eval()
    sums = np.zeros(4, dtype=np.float64)
    count = 0
    size_correct = size_count = 0
    grid_tp = grid_fp = grid_fn = 0
    legacy_tp = legacy_fp = legacy_fn = 0
    localization_errors = []
    size_values = (9, 13, 19)
    by_size = {n: {"tp": 0, "fp": 0, "fn": 0, "production_candidates": 0,
                   "legacy_candidates": 0, "raw_local_maxima": 0,
                   "effective_peak_threshold_sum": 0.0, "images": 0} for n in size_values}
    production_candidates = legacy_candidates = raw_local_maxima_total = 0
    effective_peak_threshold_sum = 0.0
    with torch.inference_mode():
        for images, heat, row_map, col_map, size_target, coords, _stems in loader:
            images = images.to(device); heat = heat.to(device)
            row_map = row_map.to(device); col_map = col_map.to(device); size_target = size_target.to(device)
            outputs = model(images)
            total, hm, rc, sz = losses(outputs, (heat, row_map, col_map, size_target))
            b = images.shape[0]
            sums += np.asarray([total.item(), hm.item(), rc.item(), sz.item()]) * b
            count += b
            size_pred = outputs[3].argmax(1)
            size_correct += int((size_pred == size_target).sum().item()); size_count += b
            probabilities = torch.sigmoid(outputs[0])[:, 0].cpu().numpy()
            gt_batch = coords.cpu().numpy()
            size_batch = size_target.cpu().numpy()
            for bi in range(b):
                gt = gt_batch[bi]
                gt = gt[(gt[:, 0] >= 0) & (gt[:, 1] >= 0)]
                n = size_values[int(size_batch[bi])]
                stats = global_keypoint_detection_stats(probabilities[bi], gt, n)
                grid_tp += stats["tp"]; grid_fp += stats["fp"]; grid_fn += stats["fn"]
                by_size[n]["tp"] += stats["tp"]
                by_size[n]["fp"] += stats["fp"]
                by_size[n]["fn"] += stats["fn"]
                by_size[n]["production_candidates"] += int(stats.get("candidate_count", 0))
                by_size[n]["raw_local_maxima"] += int(stats.get("raw_local_maxima", 0))
                by_size[n]["effective_peak_threshold_sum"] += float(stats.get("effective_peak_threshold", 0.035))
                by_size[n]["images"] += 1
                production_candidates += int(stats.get("candidate_count", 0))
                raw_local_maxima_total += int(stats.get("raw_local_maxima", 0))
                effective_peak_threshold_sum += float(stats.get("effective_peak_threshold", 0.035))
                localization_errors.extend(stats["matched_errors_input_px"])
                legacy = legacy_keypoint_detection_stats(probabilities[bi], gt, n)
                legacy_tp += legacy["tp"]; legacy_fp += legacy["fp"]; legacy_fn += legacy["fn"]
                by_size[n]["legacy_candidates"] += int(legacy.get("candidate_count", 0))
                legacy_candidates += int(legacy.get("candidate_count", 0))
    precision = grid_tp / max(grid_tp + grid_fp, 1)
    recall = grid_tp / max(grid_tp + grid_fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    legacy_precision = legacy_tp / max(legacy_tp + legacy_fp, 1)
    legacy_recall = legacy_tp / max(legacy_tp + legacy_fn, 1)
    legacy_f1 = 2.0 * legacy_precision * legacy_recall / max(legacy_precision + legacy_recall, 1e-12)
    by_size_metrics = {}
    for n, counts in by_size.items():
        p = counts["tp"] / max(counts["tp"] + counts["fp"], 1)
        r = counts["tp"] / max(counts["tp"] + counts["fn"], 1)
        images_n = max(int(counts["images"]), 1)
        by_size_metrics[str(n)] = {**counts, "precision": p, "recall": r,
                                   "f1": 2.0 * p * r / max(p + r, 1e-12),
                                   "production_mean_candidate_peaks_per_image": counts["production_candidates"] / images_n,
                                   "legacy_mean_candidate_peaks_per_image": counts["legacy_candidates"] / images_n,
                                   "mean_raw_local_maxima_per_image": counts["raw_local_maxima"] / images_n,
                                   "mean_effective_peak_threshold": counts["effective_peak_threshold_sum"] / images_n}
    return {"loss": float(sums[0] / max(count, 1)),
            "heatmap_loss": float(sums[1] / max(count, 1)),
            "coordinate_loss": float(sums[2] / max(count, 1)),
            "size_loss": float(sums[3] / max(count, 1)),
            "size_accuracy": size_correct / max(size_count, 1),
            "grid_detection_precision": precision,
            "grid_detection_recall": recall,
            "grid_detection_f1": f1,
            "grid_keypoint_true_positives": grid_tp,
            "grid_keypoint_false_positives": grid_fp,
            "grid_keypoint_false_negatives": grid_fn,
            "legacy_grid_detection_precision": legacy_precision,
            "legacy_grid_detection_recall": legacy_recall,
            "legacy_grid_detection_f1": legacy_f1,
            "legacy_grid_keypoint_true_positives": legacy_tp,
            "legacy_grid_keypoint_false_positives": legacy_fp,
            "legacy_grid_keypoint_false_negatives": legacy_fn,
            "production_mean_candidate_peaks_per_image": production_candidates / max(count, 1),
            "legacy_mean_candidate_peaks_per_image": legacy_candidates / max(count, 1),
            "production_mean_raw_local_maxima_per_image": raw_local_maxima_total / max(count, 1),
            "production_mean_effective_peak_threshold": effective_peak_threshold_sum / max(count, 1),
            "grid_detection_by_size": by_size_metrics,
            "matched_point_mean_error_input_px": float(np.mean(localization_errors)) if localization_errors else None,
            "matched_point_p95_error_input_px": float(np.percentile(localization_errors, 95)) if localization_errors else None,
            "images": count}


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        raise SystemExit("--epochs, --batch-size and --threads must be positive")
    if args.roi_probability != 1.0:
        raise SystemExit("Production ROI training is mandatory for 100% of training views; use --roi-probability 1.0")
    if args.resume and args.init_checkpoint:
        raise SystemExit("Use --resume or --init-checkpoint, not both")
    if args.init_checkpoint is not None:
        args.init_checkpoint = args.init_checkpoint.expanduser().resolve()
        if not args.init_checkpoint.is_file():
            raise SystemExit(f"Initialization checkpoint not found: {args.init_checkpoint}")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, args.threads)))
    except RuntimeError:
        pass
    train_full = GridDataset(args.data, "train", augment=True, limit=args.max_train_images,
                             production_roi=True, roi_probability=1.0, roi_scenario=args.roi_view_mode,
                             roi_cache_dir=args.roi_cache_dir, color_space=args.color_space)
    # Balanced, deterministic scenario stratification uses the five production ROI scenarios.
    # Full-frame validation is retained as a secondary no-click diagnostic.
    val_roi_ds = GridDataset(args.data, "val", augment=False, limit=args.max_val_images,
                             production_roi=True, roi_probability=1.0,
                             fixed_roi_scenario="balanced", roi_seed=193505,
                             roi_cache_dir=args.roi_cache_dir, color_space=args.color_space)
    val_full_ds = GridDataset(args.data, "val", augment=False, limit=args.max_val_images,
                              color_space=args.color_space)
    train_loader = DataLoader(train_full, batch_size=args.batch_size, shuffle=True,
                              num_workers=max(0, args.workers), pin_memory=False)
    val_roi_loader = DataLoader(val_roi_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=max(0, args.workers), pin_memory=False)
    val_full_loader = DataLoader(val_full_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=max(0, args.workers), pin_memory=False)
    device = torch.device("cpu")
    model_config = {"in_channels": 3, "base": 8}
    model = GridDetector(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                            patience=2, min_lr=2e-5)
    start_epoch = 0; best_val = float("inf"); stale = 0
    best_grid_f1 = -1.0
    best_grid_tie_loss = float("inf")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.init_checkpoint:
        existing_for_init = [p for p in args.out.iterdir() if p.name != ".DS_Store"]
        if existing_for_init:
            raise SystemExit(
                f"--init-checkpoint requires a completely fresh output directory; existing artifacts are preserved: {args.out}"
            )
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        validate_checkpoint_color_space(initial, args.color_space, args.init_checkpoint)
        if "model_state_dict" not in initial:
            raise ValueError(f"Initialization checkpoint lacks model_state_dict: {args.init_checkpoint}")
        model.load_state_dict(initial["model_state_dict"], strict=True)
        print(f"[init] Loaded compatible v19.34 grid detector weights from {args.init_checkpoint}; optimizer is fresh.", flush=True)
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        validate_checkpoint_color_space(payload, args.color_space, args.resume)
        model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        start_epoch = int(payload.get("epoch", 0))
        best_val = float(payload.get("best_val_loss", best_val))
        if payload.get("peak_budget_policy") == "max(2*N^2,162)" and payload.get("metrics_schema") in {"19.34.3-dual-peak-metrics-v1", "v26.0.2-dual-peak-metrics"}:
            best_grid_f1 = float(payload.get("best_grid_detection_f1", best_grid_f1))
            best_grid_tie_loss = float(payload.get("best_grid_tie_loss", best_grid_tie_loss))
            stale = int(payload.get("early_stop_stale_epochs", stale))
        else:
            # Keep model/optimizer/scheduler state, but restart checkpoint
            # ranking when the saved metric policy differs from this run.
            print("[resume] Prior checkpoint uses a different peak-budget/metric policy; resetting best-F1 bookkeeping only.", flush=True)
            best_grid_f1 = -1.0; best_grid_tie_loss = float("inf"); stale = 0
    csv_path = args.out / "history.csv"
    fields = ["epoch", "train_loss", "val_roi_loss", "val_roi_heatmap_loss", "val_roi_coord_loss",
              "val_roi_grid_precision", "val_roi_grid_recall", "val_roi_grid_f1",
              "val_roi_legacy_grid_precision", "val_roi_legacy_grid_recall", "val_roi_legacy_grid_f1",
              "val_full_loss", "val_full_grid_precision", "val_full_grid_recall", "val_full_grid_f1",
              "val_full_legacy_grid_precision", "val_full_legacy_grid_recall", "val_full_legacy_grid_f1",
              "val_roi_grid_precision_9", "val_roi_grid_recall_9", "val_roi_grid_f1_9",
              "val_roi_grid_precision_13", "val_roi_grid_recall_13", "val_roi_grid_f1_13",
              "val_roi_grid_precision_19", "val_roi_grid_recall_19", "val_roi_grid_f1_19",
              "val_roi_mean_candidate_peaks", "val_roi_legacy_mean_candidate_peaks",
              "val_roi_raw_local_maxima_per_image", "val_roi_mean_effective_peak_threshold",
              "val_roi_mean_candidate_peaks_9", "val_roi_mean_candidate_peaks_13", "val_roi_mean_candidate_peaks_19",
              "val_roi_mean_raw_local_maxima_9", "val_roi_mean_raw_local_maxima_13", "val_roi_mean_raw_local_maxima_19",
              "val_roi_size_accuracy", "val_matched_point_mean_error_px", "lr", "seconds"]
    if not csv_path.exists() or start_epoch == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    else:
        # Preserve an incompatible earlier CSV schema rather than appending
        # values into columns with a different layout.
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            old_fields = next(csv.reader(f), [])
        if old_fields != fields:
            backup = csv_path.with_name("history.previous-metrics.csv")
            suffix = 1
            while backup.exists():
                backup = csv_path.with_name(f"history.previous-metrics.{suffix}.csv")
                suffix += 1
            csv_path.replace(backup)
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
            print(f"[history] Preserved prior CSV as {backup.name}; starting the expanded metric schema.", flush=True)
    print(f"CPU grid training | {len(train_full)} train images, {len(val_roi_ds)} ROI-val images, {len(val_full_ds)} full-frame val images | batch={args.batch_size}, threads={args.threads}", flush=True)
    print(f"Input color space: {args.color_space}" + (" (CIELAB D65/2°, normalized L*/100, a*/128, b*/128; runtime converts from RGB)" if args.color_space == "lab" else " (normalized sRGB)"), flush=True)
    scenarios_per_source = 1 if args.roi_view_mode == "single" else 5
    print(f"Training views: 100% production four-click ROI; {scenarios_per_source} scenario(s) per source image "
          f"({args.roi_view_mode}; deterministic selection within this training recipe).", flush=True)
    print("Training objective: weighted heatmap BCE + D4-minimized row/column coordinate loss + board-size cross entropy.", flush=True)
    print(f"Production ROI blur/click/crop preprocessing is cached before epoch 1: {args.roi_cache_dir or default_cache_root()}", flush=True)
    print("Best checkpoint selection: production-ROI validation grid-point F1, with D4-invariant validation loss as tie-break.", flush=True)
    for epoch in range(start_epoch, args.epochs):
        if hasattr(train_full, "set_epoch"):
            train_full.set_epoch(epoch)
        tick = time.time(); model.train(); total_sum = 0.0; n_images = 0
        for step, batch in enumerate(train_loader, start=1):
            images, heat, row_map, col_map, size_target, _coords, _stems = batch[:7]
            images = images.to(device); heat = heat.to(device); row_map = row_map.to(device)
            col_map = col_map.to(device); size_target = size_target.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            total, hm, rc, sz = losses(
                outputs, (heat, row_map, col_map, size_target))
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_sum += float(total.item()) * images.shape[0]; n_images += images.shape[0]
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(f"epoch {epoch+1}/{args.epochs} step {step}/{len(train_loader)} loss={total.item():.4f} heat={hm.item():.4f} d4_coord={rc.item():.4f} size={sz.item():.4f}", flush=True)
        train_loss = total_sum / max(n_images, 1)
        stats = evaluate(model, val_roi_loader, device)
        full_stats = evaluate(model, val_full_loader, device)
        scheduler.step(stats["loss"])
        best_val = min(best_val, float(stats["loss"]))
        seconds = time.time() - tick
        lr = optimizer.param_groups[0]["lr"]
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow({
                "epoch": epoch+1, "train_loss": train_loss, "val_roi_loss": stats["loss"],
                "val_roi_heatmap_loss": stats["heatmap_loss"], "val_roi_coord_loss": stats["coordinate_loss"],
                "val_roi_size_accuracy": stats["size_accuracy"],
                "val_roi_grid_precision": stats["grid_detection_precision"],
                "val_roi_grid_recall": stats["grid_detection_recall"],
                "val_roi_grid_f1": stats["grid_detection_f1"],
                "val_roi_legacy_grid_precision": stats["legacy_grid_detection_precision"],
                "val_roi_legacy_grid_recall": stats["legacy_grid_detection_recall"],
                "val_roi_legacy_grid_f1": stats["legacy_grid_detection_f1"],
                "val_full_loss": full_stats["loss"],
                "val_full_grid_precision": full_stats["grid_detection_precision"],
                "val_full_grid_recall": full_stats["grid_detection_recall"],
                "val_full_grid_f1": full_stats["grid_detection_f1"],
                "val_full_legacy_grid_precision": full_stats["legacy_grid_detection_precision"],
                "val_full_legacy_grid_recall": full_stats["legacy_grid_detection_recall"],
                "val_full_legacy_grid_f1": full_stats["legacy_grid_detection_f1"],
                "val_roi_grid_precision_9": stats["grid_detection_by_size"]["9"]["precision"],
                "val_roi_grid_recall_9": stats["grid_detection_by_size"]["9"]["recall"],
                "val_roi_grid_f1_9": stats["grid_detection_by_size"]["9"]["f1"],
                "val_roi_grid_precision_13": stats["grid_detection_by_size"]["13"]["precision"],
                "val_roi_grid_recall_13": stats["grid_detection_by_size"]["13"]["recall"],
                "val_roi_grid_f1_13": stats["grid_detection_by_size"]["13"]["f1"],
                "val_roi_grid_precision_19": stats["grid_detection_by_size"]["19"]["precision"],
                "val_roi_grid_recall_19": stats["grid_detection_by_size"]["19"]["recall"],
                "val_roi_grid_f1_19": stats["grid_detection_by_size"]["19"]["f1"],
                "val_roi_mean_candidate_peaks": stats["production_mean_candidate_peaks_per_image"],
                "val_roi_legacy_mean_candidate_peaks": stats["legacy_mean_candidate_peaks_per_image"],
                "val_roi_mean_candidate_peaks_9": stats["grid_detection_by_size"]["9"]["production_mean_candidate_peaks_per_image"],
                "val_roi_mean_candidate_peaks_13": stats["grid_detection_by_size"]["13"]["production_mean_candidate_peaks_per_image"],
                "val_roi_mean_candidate_peaks_19": stats["grid_detection_by_size"]["19"]["production_mean_candidate_peaks_per_image"],
                "val_roi_raw_local_maxima_per_image": stats["production_mean_raw_local_maxima_per_image"],
                "val_roi_mean_effective_peak_threshold": stats["production_mean_effective_peak_threshold"],
                "val_roi_mean_raw_local_maxima_9": stats["grid_detection_by_size"]["9"]["mean_raw_local_maxima_per_image"],
                "val_roi_mean_raw_local_maxima_13": stats["grid_detection_by_size"]["13"]["mean_raw_local_maxima_per_image"],
                "val_roi_mean_raw_local_maxima_19": stats["grid_detection_by_size"]["19"]["mean_raw_local_maxima_per_image"],
                "val_matched_point_mean_error_px": stats["matched_point_mean_error_input_px"],
                "lr": lr, "seconds": seconds})
        payload = {"epoch": epoch+1, "model_config": model_config,
                   "input_color_space": args.color_space,
                   "input_color_preprocessing": ("CIELAB D65/2-degree; channels L*/100, a*/128, b*/128; conversion after RGB photometric augmentation" if args.color_space == "lab" else "sRGB RGB channels scaled to [0,1]"),
                   "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                   "scheduler_state_dict": scheduler.state_dict(),
                   "early_stop_stale_epochs": stale,
                   "best_val_loss": min(best_val, stats["loss"]),
                   "best_grid_detection_f1": best_grid_f1,
                   "best_grid_tie_loss": best_grid_tie_loss,
                   "peak_budget_policy": "max(2*N^2,162)",
                   "metrics_schema": "19.34.3-dual-peak-metrics-v1",
                   "checkpoint_selection": "validation_grid_detection_f1_then_validation_loss_tiebreak",
                   "size_classes": [9, 13, 19], "input_size": 512, "output_stride": 2,
                   "target_description": "whole-image all-grid-point heatmap; row/column index fields; size class",
            "training_augmentation": {"production_roi_emulator_probability": 1.0,
                       "scenarios": ["expand_03", "expand_05", "expand_08", "corner_perturbed", "asymmetric"],
                       "operations": ["four_click_polygon", "production_outside_roi_blur", "full_frame_letterbox", "polygon_bbox", "crop", "crop_letterbox"],
                       "full_frame_probability": 0.0,
                       "roi_view_mode": args.roi_view_mode,
                       "preprocessing": ("one stable pseudorandom ROI view per source image" if args.roi_view_mode == "single" else "all five ROI views per source image") + "; ROI blur/crop and camera-aware geometry cache entries are built before epoch 1 and reused",
                       "shared_roi_cache": str(args.roi_cache_dir or default_cache_root()),
                       "validation_primary": "balanced deterministic five-scenario production ROI; one scenario per image per epoch",
                       "validation_secondary": "full-frame diagnostic"},
                   "coordinate_loss": "minimum over all 8 D4 row/column indexings, per sample; heatmap target remains set-valued",
                   "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
                   "training_args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}}
        point_error = stats["matched_point_mean_error_input_px"]
        point_error_text = f"{point_error:.2f}px" if point_error is not None else "n/a"
        size_f1 = stats["grid_detection_by_size"]
        size_detail = ";".join(
            f"{n}:P{size_f1[str(n)]['precision']:.2f}/R{size_f1[str(n)]['recall']:.2f}/F{size_f1[str(n)]['f1']:.2f}"
            f"(cand={size_f1[str(n)]['production_mean_candidate_peaks_per_image']:.0f})"
            for n in (9, 13, 19))
        print(f"epoch {epoch+1}: train={train_loss:.4f} val_roi={stats['loss']:.4f} "
              f"roi_P/R/F1={stats['grid_detection_precision']:.3f}/{stats['grid_detection_recall']:.3f}/"
              f"{stats['grid_detection_f1']:.3f} legacy_roi_P/R/F1="
              f"{stats['legacy_grid_detection_precision']:.3f}/{stats['legacy_grid_detection_recall']:.3f}/"
              f"{stats['legacy_grid_detection_f1']:.3f} full_P/R/F1="
              f"{full_stats['grid_detection_precision']:.3f}/{full_stats['grid_detection_recall']:.3f}/"
              f"{full_stats['grid_detection_f1']:.3f} legacy_full_P/R/F1="
              f"{full_stats['legacy_grid_detection_precision']:.3f}/{full_stats['legacy_grid_detection_recall']:.3f}/"
              f"{full_stats['legacy_grid_detection_f1']:.3f} "
              f"size_metrics=[{size_detail}] "
              f"peaks/img={stats['production_mean_candidate_peaks_per_image']:.1f}/"
              f"{stats['legacy_mean_candidate_peaks_per_image']:.1f} "
              f"raw_max/img={stats['production_mean_raw_local_maxima_per_image']:.1f} "
              f"peak_floor={stats['production_mean_effective_peak_threshold']:.4f} "
              f"roi_size_acc={stats['size_accuracy']:.3f} matched_err={point_error_text} time={seconds:.1f}s", flush=True)
        (args.out / "last_validation.json").write_text(json.dumps({"production_roi": stats, "full_frame": full_stats}, indent=2), encoding="utf-8")
        if should_replace_grid_checkpoint(stats["grid_detection_f1"], stats["loss"],
                                          best_grid_f1, best_grid_tie_loss):
            best_grid_f1 = float(stats["grid_detection_f1"])
            best_grid_tie_loss = float(stats["loss"])
            stale = 0
            payload["best_val_loss"] = best_val
            payload["best_grid_detection_f1"] = best_grid_f1
            payload["best_grid_tie_loss"] = best_grid_tie_loss
            payload["early_stop_stale_epochs"] = stale
            torch.save(payload, args.out / "best.pt")
            (args.out / "best_validation.json").write_text(json.dumps({"production_roi": stats, "full_frame": full_stats}, indent=2), encoding="utf-8")
        else:
            stale += 1
        # Save after checkpoint-selection bookkeeping so resume from last.pt keeps
        # optimizer, scheduler, early-stop, and best-F1/tie-loss state.
        payload["early_stop_stale_epochs"] = stale
        payload["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(payload, args.out / "last.pt")
        if stale >= args.patience:
            print(f"Early stopping after {args.patience} non-improving epochs")
            break
    print(f"Best grid detector: {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
