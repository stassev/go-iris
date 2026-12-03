#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
if [[ $# -ne 4 ]]; then
  echo "Usage: $0 STATE_9_BEST_PT STATE_13_BEST_PT STATE_19_BEST_PT GRID_19_34_3_BEST_PT" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for f in "$@"; do
  [[ -f "$f" ]] || { echo "Checkpoint not found: $f" >&2; exit 1; }
done
mkdir -p "$ROOT/models/state-9" "$ROOT/models/state-13" "$ROOT/models/state-19" "$ROOT/models/grid-19.34.3"
install -m 0644 "$1" "$ROOT/models/state-9/best.pt"
install -m 0644 "$2" "$ROOT/models/state-13/best.pt"
install -m 0644 "$3" "$ROOT/models/state-19/best.pt"
install -m 0644 "$4" "$ROOT/models/grid-19.34.3/best.pt"
cp "$ROOT/LICENSE" "$ROOT/models/LICENSE"
# Create the standard notice once, but never replace a project-specific notice.
if [[ ! -e "$ROOT/models/WEIGHTS-LICENSE.md" ]]; then
  if ! (set -o noclobber; cat > "$ROOT/models/WEIGHTS-LICENSE.md") <<'EOF2'
# Model weights license

The three size-specific stone-state checkpoints and shared 19.34.3 grid-detector checkpoint produced for Go-Board-Fellow-NN are Copyright (C) 2026 Svetlin Tassev and distributed under GNU GPL version 3 or any later version (GPL-3.0-or-later). See LICENSE and the repository's COPYRIGHT.md. Third-party libraries used to train or export these models retain their own licenses.
EOF2
  then
    [[ -e "$ROOT/models/WEIGHTS-LICENSE.md" ]] || exit 1
  fi
fi
echo "Installed four checkpoints under $ROOT/models/."
echo "These model weights are designated GPL-3.0-or-later by the project author. Publish the checkpoint files, LICENSE, WEIGHTS-LICENSE.md and checksums together when releasing the weights."
