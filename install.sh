#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
SKIP_TORCH=0
for arg in "$@"; do
  case "$arg" in
    --skip-torch) SKIP_TORCH=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required")
print("Python", sys.version.split()[0])
PY
if [[ ! -d .venv ]]; then "$PYTHON" -m venv .venv; fi
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
if [[ "$SKIP_TORCH" -eq 0 ]]; then
  # Keep this CPU-only: no CUDA, torchvision, IPEX or oneCCL packages.
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
else
  python - <<'PY'
import torch
print("Using existing torch", torch.__version__)
PY
fi
# The interactive ROI picker uses OpenCV HighGUI. Remove every OpenCV wheel
# before reinstalling the GUI-enabled package: headless, contrib and GUI wheels
# share the same cv2 namespace, so mixed installs can leave the headless build
# in place even when `opencv-python` also appears in pip's package list.
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless >/dev/null 2>&1 || true
# Do not let pip silently fall back to compiling NumPy from source. On Python
# 3.14, NumPy <2.3 has no wheel and its source build fails with GCC 16's removed
# `evex512` target. Requirements select NumPy 2.3.2+ and GUI-enabled OpenCV 4.13+.
python -m pip install --only-binary=numpy,opencv-python -r requirements.txt
python - <<'PY'
import sys
import cv2, fastapi, numpy, scipy, torch
from packaging.version import Version
print("Environment ready:", "torch", torch.__version__, "opencv", cv2.__version__,
      "numpy", numpy.__version__, "scipy", scipy.__version__, "fastapi", fastapi.__version__)
try:
    gui = cv2.getBuildInformation().splitlines()
    gui_line = next((line.strip() for line in gui if line.strip().startswith("GUI:")), "GUI backend not reported")
    print("OpenCV", gui_line)
    if gui_line == "GUI backend not reported" or "NONE" in gui_line.upper():
        raise SystemExit("OpenCV was installed without a GUI backend. Re-run ./install.sh to replace headless OpenCV.")
except AttributeError:
    raise SystemExit("Installed OpenCV does not expose build information; reinstall GUI-enabled opencv-python.")
if sys.version_info >= (3, 14) and (Version(numpy.__version__) < Version("2.3.2") or Version(cv2.__version__) < Version("4.13.0")):
    raise SystemExit("Python 3.14 requires NumPy >=2.3.2 and OpenCV >=4.13. Re-run ./install.sh.")
PY
printf '\nPython environment installed.\n'
printf 'Copy model checkpoints into models/ or set their paths in .env.\n'
printf 'For photo inference API: source .venv/bin/activate && python api_server.py\n'
