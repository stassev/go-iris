#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# This experiment owns its corpus, prepared data, cache and all four checkpoints.
# Never discover or attach to a neighboring v26 workspace.
export GO_BOARD_SHARED_PROJECT_ROOT="$ROOT"
: "${GO_BOARD_EXPERIMENT_DATA_ROOT:=$ROOT/data/go-board-v19.34.3-endgame-density-v3-10000}"
: "${GO_BOARD_EXPERIMENT_RUNS_ROOT:=$ROOT/runs/go-board-v19.34.3-endgame-density-v3-10000}"
: "${GO_BOARD_RAW_ROOT:=$GO_BOARD_EXPERIMENT_DATA_ROOT/raw}"
if [[ -z "${GO_BOARD_SOURCE_RAW_ROOT:-}" ]]; then
  V17_SIBLING_SOURCE="$ROOT/../Go-Board-Fellow-NN-v1.7.6/data/go-board-v19.34-end-to-end/blender-raw-generated"
  LOCAL_V17_SOURCE="$ROOT/data/go-board-v19.34-end-to-end/blender-raw-generated"
  if [[ -d "$V17_SIBLING_SOURCE" ]]; then
    export GO_BOARD_SOURCE_RAW_ROOT="$V17_SIBLING_SOURCE"
  elif [[ -d "$LOCAL_V17_SOURCE" ]]; then
    export GO_BOARD_SOURCE_RAW_ROOT="$LOCAL_V17_SOURCE"
  else
    # Missing optional source is intentional: expand_curriculum.py will generate fresh.
    export GO_BOARD_SOURCE_RAW_ROOT="$V17_SIBLING_SOURCE"
  fi
fi
: "${GO_BOARD_PREPARED_ROOT:=$GO_BOARD_EXPERIMENT_DATA_ROOT/preparation}"
: "${GO_BOARD_STATE_RUNS_ROOT:=$GO_BOARD_EXPERIMENT_RUNS_ROOT/state}"
: "${GO_BOARD_ROI_SOURCE_ROOT:=$GO_BOARD_EXPERIMENT_DATA_ROOT/roi-source}"
: "${GO_BOARD_ROI_CACHE_ROOT:=$GO_BOARD_EXPERIMENT_DATA_ROOT/roi-cache}"
: "${GO_BOARD_GRID_RUN_ROOT:=$GO_BOARD_EXPERIMENT_RUNS_ROOT/grid}"
export GO_BOARD_EXPERIMENT_DATA_ROOT GO_BOARD_EXPERIMENT_RUNS_ROOT
export GO_BOARD_RAW_ROOT GO_BOARD_SOURCE_RAW_ROOT GO_BOARD_PREPARED_ROOT
export GO_BOARD_STATE_RUNS_ROOT GO_BOARD_ROI_SOURCE_ROOT GO_BOARD_ROI_CACHE_ROOT
export GO_BOARD_GRID_RUN_ROOT

cd "$ROOT/training"
exec "${PYTHON:-python}" run_all_training.py \
  --pipeline-label 19.34.3 \
  --raw-root "$GO_BOARD_RAW_ROOT" \
  --source-raw-root "$GO_BOARD_SOURCE_RAW_ROOT" \
  --data-root "$GO_BOARD_PREPARED_ROOT" \
  --runs-root "$GO_BOARD_STATE_RUNS_ROOT" \
  --run-root "$GO_BOARD_GRID_RUN_ROOT" \
  --roi-cache-dir "$GO_BOARD_ROI_CACHE_ROOT" \
  --generation-seed 20261028 \
  --baseline-total 6667 \
  --targeted-total 3333 \
  --challenge-total 1500 \
  --blender-threads 16 \
  --blender-samples 12 \
  --state-epochs 100 \
  --state-patience 100 \
  --epochs 100 \
  --patience 100 \
  --batch-size 8 \
  --threads 8 \
  --grid-color-space lab \
  "$@"
