<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# End-to-end synthetic data and model training

This document describes the exact training workflow implemented in this repository. Its four outputs are three stone-state classifiers (9×9, 13×13, 19×19) and one shared **19.34.3 D4 + production-ROI grid detector**.

## Pipeline

```text
Blender synthetic boards (9×9 / 13×13 / 19×19)
    ├─ board and stone geometry/material variation
    ├─ stone positions and occupancy labels
    ├─ camera pose, perspective, roll, focal length and depth of field
    └─ source intersection coordinates and visibility
                    |
                    v
Camera / ISP preparation
    ├─ Brown–Conrady radial and tangential lens distortion
    ├─ matching transformation of intersection labels
    ├─ exposure, gamma, white balance, illumination and vignetting
    ├─ resolution degradation and sensor noise
    └─ state crops + full-frame unrectified grid images
          |                         |
          v                         v
Stone-state classifiers       Full-frame ROI source corpus
    ├─ state-9                   ├─ ordinary train/val/test splits
    ├─ state-13                  ├─ camera-degraded RGB images
    └─ state-19                  └─ distorted grid labels
          |                         |
          |                         v
          |                    Production ROI simulator/cache
          |                       ├─ five click scenarios
          |                       ├─ outside-polygon blur + feather
          |                       ├─ crop margin
          |                       └─ 512×512 letterbox + labels
          |                         |
          +-------------------------+
                        |
                        v
                19.34.3 grid detector
                (Lab input; batch 8)
                   ├─ heatmap head
                   ├─ row/column coordinate heads
                   ├─ board-size head
                   ├─ D4-minimized coordinate loss
                   └─ validation/checkpoint selection
                        |
                        v
                 Python production-ROI audit
              (Lab tensor, RGB visuals)
```

## Run from a clean or existing workspace

Install Python dependencies with `./install.sh`. Install Blender separately and verify `blender --version`. Run the single entry point:

```bash
./training/run_19_34_3.sh
```

The default is an independent v1.7 experiment; it never auto-discovers v26. It checks for compatible prior v1.7.6 raw renders at the sibling `../Go-Board-Fellow-NN-v1.7.6/data/go-board-v19.34-end-to-end/blender-raw-generated/` first, then at `data/go-board-v19.34-end-to-end/blender-raw-generated/` inside this checkout. Set `GO_BOARD_SOURCE_RAW_ROOT` to override the source candidate. Compatible samples are copied into a new experiment-owned raw root and only missing samples are appended. If no raw renders exist, it generates all samples from scratch. It does not reuse v26 data, checkpoints or ROI caches.

The default generation plan is 6,667 baseline + 3,333 targeted ordinary images and 1,500 test-only challenge images. Challenge categories are shadow, oblique, underexposed, dim, very-dim, dense-crowded (mixed colors), white-crowded and black-crowded; counts are balanced to 187–188 per category and 500 per board size. All three dense profiles target 60–85% occupied intersections (49–68 stones) on 9×9, 55–78% (93–131 stones) on 13×13 and 50–75% (181–270 stones) on 19×19. These are deliberately dense-tail augmentation bands, not empirical game-population percentiles or typical final-board averages. A 250-seed sampler validation produced mean occupancies of 72.1% (9×9), 66.7% (13×13) and 62.3% (19×19); these describe the generator output, not empirical game percentiles. White/black variants keep the dominant color to 56–64% of occupied points globally, with stronger same-color local clusters. Planned cluster seeds scale by size (14–22, 22–34 and 32–50); a liberty repair ensures every surviving chain has at least one liberty while preserving stone counts. Metadata records actual chain count, largest chain and zero-liberty count. The existing 10% ordinary dense-state override uses the same size-aware mixed-color sampler. The same seed is used for existing and newly generated samples: `20261028`.

All three state classifiers and the 19.34.3 grid detector have a 100-epoch budget and patience 100. The grid default is CIELAB D65/2° with batch size 8 and 8 threads; the three completed state classifiers retain their existing LAB configuration and are reused when their own completion checks match. A completely empty checkout runs the same sequence, training all four networks from fresh initialization. Repeated invocations reuse validated corpus/preparation/cache assets and resume compatible interrupted grid work from its own `last.pt`.

`python tools/show_training_paths.py` prints the isolated source, raw, prepared, cache and checkpoint paths; its checkpoint keys follow the active state/grid attempt pointers. The default launcher runs the full production ROI audit with the checkpoint-declared RGB or Lab tensor preprocessing.

## Stage details

### 1. Blender rendering

`blender/render_synthetic_boards.py` is called by `generate_curriculum.py` and its policy modules. It produces 9×9, 13×13 and 19×19 boards, varied stones and board materials, camera perspective/pose/roll/focal length, depth of field and illumination. Source metadata contains intersection labels and visibility/occlusion information.

### 2. Camera and ISP preparation

`prepare_dataset.py` and `reprepare_existing_raw.py` apply the camera degradation to the image and its geometric labels. Brown–Conrady radial and tangential lens distortion moves both pixels and corresponding grid coordinates. Exposure, gamma, white balance, lighting gradients/vignetting, resolution and sensor-noise effects are also applied. State-model crops and unrectified full-frame grid images are derived from this prepared source.

### 3. Stone-state classifiers

`ensure_pipeline_assets.py` verifies the size-specific state checkpoints. Valid `best.pt` files are reused. Missing state models are trained by `train.py`, or resumed from a compatible `last.pt`. Each classifier uses 57×57 pixel patches spanning 2.333 grid cells, LAB input, geometry/position features and occlusion supervision.

### 4. Full-frame ROI source and production ROI simulator

`prepare_roi_source_corpus.py` prepares the camera-degraded unrectified source corpus. `grid_vision_19_34_3/roi_simulation.py` and `roi_training_cache.py` emulate the production four-click ROI interaction. Five scenarios are cached: `expand_03`, `expand_05`, `expand_08`, `corner_perturbed` and `asymmetric`. The polygon exterior is blurred with feathering; the image is cropped with margin and letterboxed to 512×512. Intersection coordinates undergo the same transforms. The original full-frame source and unrectified camera coordinates remain the basis for inference and validation.

### 5. 19.34.3 grid detector training

`train_grid_detector.py` trains only `grid_vision_19_34_3/`. All grid training views use the production ROI emulator (`--roi-probability 1.0`). The default end-to-end recipe reads the existing cached RGB ROI views, applies the same RGB photometric augmentation, then converts the resulting tensor to normalized CIELAB using the shared D65/2° converter. Cache geometry, keys, schema and contents remain RGB and are reusable by RGB and Lab experiments. The objective is weighted heatmap BCE, the per-sample minimum coordinate loss over the eight D4 indexing symmetries, and board-size cross-entropy. The discrete geometric origin/pitch search and the Brown–Conrady lattice fit are inference-time geometry, not additional differentiable training losses. There is no phase-ranking loss in this release.

The default initialization is seeded random. `--init-checkpoint` loads compatible model weights but starts a fresh optimizer and scheduler. `--resume` restores a compatible interrupted run, including optimizer/scheduler state when present. Checkpoints record `input_color_space`, and the same training-time CIELAB converter is applied by Python inference; RGB geometry and diagnostic images are not converted.

### 6. Production ROI audit

The end-to-end launcher runs `analysis/grid-detector-visual-audit-tools/emulate_production_roi.py` using the grid checkpoint's recorded input color space. Lab-trained checkpoints are converted from the original RGB detector canvas to normalized CIELAB only for the model tensor. Candidate overlays, heatmaps, rectified images and saved panels remain RGB. The audit evaluates ordinary validation/test data and independent challenge data. A smoke-limited run is not treated as a complete audit.

## Workspace paths

By default all outputs are inside the current repository checkout: `data/go-board-v19.34.3-endgame-density-v3-10000/` and `runs/go-board-v19.34.3-endgame-density-v3-10000/`. The optional v1.7 source corpus is read from `data/go-board-v19.34-end-to-end/blender-raw-generated/`; it is never modified. `GO_BOARD_EXPERIMENT_DATA_ROOT`, `GO_BOARD_EXPERIMENT_RUNS_ROOT` and the individual `GO_BOARD_*_ROOT` variables can relocate the experiment. The launcher sets `GO_BOARD_SHARED_PROJECT_ROOT` to this checkout and does not search sibling directories.

## Smoke run and tests

```bash
./training/run_19_34_3.sh \
  --max-train-images 24 --max-val-images 12 --max-images 3 \
  --epochs 2 --patience 2
python -m pytest -q training/tests
```

The smoke run verifies execution and shapes. It is not evidence of model accuracy or a substitute for a full production-ROI audit.

## License

Original training source and project-produced weights are Copyright (C) 2026 Svetlin Tassev and licensed under GNU GPL version 3 or any later version (`GPL-3.0-or-later`). Third-party dependencies retain their own licenses.
