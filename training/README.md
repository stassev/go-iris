<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Training the Go-Board-Fellow-NN models

This directory contains the complete reproducible Blender-to-model training source for the **single 19.34.3 production pipeline** and three board-size-specific stone-state classifiers. There are no CLI selectors for alternative grid architectures in this release.

## Requirements

- Python 3.10 or newer with the root project's CPU PyTorch environment (`./install.sh`).
- Blender installed separately and available as `blender` on `PATH` (or specify `--blender`).
- Sufficient disk space for raw renders, prepared images, ROI caches, checkpoints, logs and audits. The default curriculum generates a substantial dataset; retain a resumable workspace rather than deleting it between runs.

## Run the entire pipeline

Install Python dependencies with `./install.sh`. Install Blender separately and verify `blender --version`. The one-command training entry point is:

```bash
./training/run_19_34_3.sh
```

By default it creates an independent experiment under `data/go-board-v19.34.3-endgame-density-v3-10000/` and `runs/go-board-v19.34.3-endgame-density-v3-10000/`. It does not search for, reuse or modify a neighboring v26 workspace. It checks the sibling `../Go-Board-Fellow-NN-v1.7.6/data/go-board-v19.34-end-to-end/blender-raw-generated/` first, then the corresponding `data/go-board-v19.34-end-to-end/blender-raw-generated/` path inside this checkout; set `GO_BOARD_SOURCE_RAW_ROOT` to override that candidate. If no compatible source corpus is available, it generates the required raw corpus in the experiment-owned output. If it contains compatible v1.7 renders, the launcher validates per-sample metadata, seed, board size, image integrity, labels and render settings; optional root manifests provide additional cross-checks but are not mandatory. Compatible samples are preserved and reused. Legacy dense-profile samples without the current v3 density and chain-stat provenance are omitted from the experiment copy and regenerated; the source corpus is never modified.

The default corpus and training budget are:

| Dataset | Total |
|---|---:|
| Baseline ordinary renders | 6,667 |
| Targeted ordinary renders | 3,333 |
| Ordinary total | **10,000** |
| Independent challenge renders | **1,500** |
| Challenge categories | 8, nearly equal quotas |
| State classifiers | 100 epochs each |
| 19.34.3 grid detector | 100 epochs |

The eight explicit challenge categories are shadow, oblique, underexposed, dim, very-dim, dense-crowded (mixed colors), white-crowded and black-crowded. The 1,500 challenge images are balanced across 9×9, 13×13 and 19×19 (500 each), with 187–188 examples per category overall. Mixed-dense, white-crowded and black-crowded states share size-specific occupancy targets: 60–85% of intersections (49–68 occupied points) on 9×9, 55–78% (93–131 points) on 13×13 and 50–75% (181–270 points) on 19×19. These are deliberate dense-tail augmentation bands, not empirical percentiles of all finished games. A 250-seed validation sweep of the actual samplers produced mean occupancies of 72.1% (9×9), 66.7% (13×13) and 62.3% (19×19); these are sampler statistics, not real-game estimates. White/black profiles target 56–64% of occupied points for the dominant color globally, with stronger color coherence inside local connected groups. The size-aware cluster budget increases with board area (14–22 planned clusters on 9×9, 22–34 on 13×13 and 32–50 on 19×19); actual adjacent clusters may merge. A post-sampling liberty repair guarantees every surviving same-color chain has at least one liberty, without changing occupancy or color counts. Chain count, largest-chain size and zero-liberty count are recorded in metadata. The 10% ordinary dense override uses the same mixed-color sampler. Each raw sample records the density-policy version and measured board/color occupancy; legacy mixed-, white- and black-dense samples without v3 density and chain provenance are left untouched in their source corpus but regenerated in the new experiment copy.

The launcher uses the same generation seed (`20261028`), Cycles with 12 samples, and 16 Blender threads. Preparation uses seed `42017` and the existing 2.75-cell state border. State classifiers keep their existing configuration and are reused when their completion marker, configuration and checkpoint hashes agree. The default grid run uses CIELAB D65/2° input (L*/100, a*/128, b*/128), batch size 8, 8 CPU threads, 100 epochs and patience 100. Its RGB photometric augmentation and cached production ROI geometry are unchanged; Lab conversion occurs after the cached RGB view is loaded. Grid run identity includes color space, batch size, thread count and the Lab converter fingerprint.

Preview paths with `python tools/show_training_paths.py`. Its `state_*_checkpoint` and `grid_checkpoint` keys follow the active-attempt pointers written by the trainer. Environment variables can relocate experiment roots; the launcher exports them for its subprocesses. The optional source raw root is only a reuse candidate, not an output directory.

The grid checkpoint records `input_color_space`. The Python production inference path, the offline ROI emulator, browser inference and ONNX exporter all honor that metadata: legacy checkpoints without it default to RGB; Lab checkpoints use normalized CIELAB D65/2° (L*/100, a*/128, b*/128). Conversion is applied only to a separate tensor after geometry/ROI processing. Source canvases, candidate overlays, debug panels and rectified previews remain RGB. The standard launcher therefore runs the full production-ROI audit for the Lab grid model. `--training-only` remains available only when deliberately skipping that audit.

To replace an in-progress RGB grid run with a fresh Lab run in the same canonical folder, stop the old process and remove only `runs/go-board-v19.34.3-endgame-density-v3-10000/grid/`. Preserve `data/go-board-v19.34.3-endgame-density-v3-10000/` (including `roi-source/`, `preparation/` and `roi-cache/`) and `runs/go-board-v19.34.3-endgame-density-v3-10000/state/`. Completed stone checkpoints and all image/cache assets will then be reused. Separate experimental run directories are not under `grid/` and should be left alone.

Command-line arguments passed to the launcher are forwarded to `run_all_training.py`, so smoke-test limits and supported trainer settings can be overridden. The launcher places its fixed Lab/batch-8/8-thread defaults before forwarded arguments; argparse uses the last occurrence of an option if you intentionally override one.

## 19.34.3 training objective

The grid detector is the original v19-compatible CNN lineage running on the later D4-aware, production-ROI data and inference path. It is not a byte-for-byte copy of the earlier historical decoder. The grid training objective is:

- weighted heatmap binary cross-entropy;
- per-sample minimum row/column coordinate loss across the eight D4 indexing symmetries;
- board-size classification cross-entropy.

After the detector predicts candidate intersections, inference uses the geometric lattice fitter and perspective/Brown–Conrady camera model to recover the complete board grid.

The established stone classifiers use LAB input, geometry/position features, occlusion supervision and 57×57 pixel patches spanning 2.333 grid cells. The classifiers are independent for 9×9, 13×13 and 19×19 boards. The shared grid detector also trains on normalized CIELAB by default. Python and browser inference convert their RGB detector canvases to the checkpoint-declared representation for model input, while keeping all debug/preview artifacts in RGB.

## Resume and workspace behavior

The raw expansion stage is append-only. It validates the previous v1.7 curriculum manifests, seed, renderer settings, image/label/metadata/occlusion parity and per-sample deterministic seed provenance. It copies existing raw artifacts into the experiment-owned corpus using hard links where possible, then generates only deficits in each ordinary profile and challenge category. The expansion manifest makes subsequent invocations idempotent and resumable. It never writes into the source corpus.

A fresh workspace follows the same code path but has no source renders to clone, so all 11,500 images are generated. If a source directory contains data without valid provenance, the launcher stops rather than guessing whether those images can safely be reused. Use a new experiment root for a genuinely different seed, sample count or generation policy.

## Useful commands

```bash
python training/run_all_training.py --help
python training/prepare_dataset.py --help
python training/train.py --help
python training/train_grid_detector.py --help
python -m pytest -q training/tests
```

Small wiring/smoke run:

```bash
./training/run_19_34_3.sh \
  --max-train-images 24 --max-val-images 12 --max-images 3 \
  --epochs 2 --patience 2
```

This checks that the pipeline can execute with a small sample; it does not measure useful model quality.

## Source map

- `blender/render_synthetic_boards.py`: Blender scene creation and rendering.
- `expand_curriculum.py`, `generate_curriculum.py` and policy modules: append-only corpus expansion plus reproducible board, camera, lighting, material and placement variation.
- `prepare_dataset.py`, `reprepare_existing_raw.py`: camera/ISP preparation and coordinate transforms.
- `train.py`, `go_vision/`: the three stone-state classifiers.
- `prepare_roi_source_corpus.py`: unrectified full-frame ROI source corpus.
- `grid_vision_19_34_3/roi_simulation.py`, `roi_training_cache.py`: production ROI views and persistent cache.
- `train_grid_detector.py`, `grid_vision_19_34_3/`: the sole grid detector, data contract and training loss.
- `../analysis/grid-detector-visual-audit-tools/emulate_production_roi.py`: production inference audit.

## License

Original training source, model definitions, policies, tests and documentation are Copyright (C) 2026 Svetlin Tassev and licensed under GPL-3.0-or-later. Project-produced weights are released under the same license when distributed. External dependencies keep their own licenses.
