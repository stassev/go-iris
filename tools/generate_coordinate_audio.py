#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Generate Go coordinate announcement WAVs with GPL-compatible eSpeak.

Requires the classic eSpeak CLI (`espeak`) or eSpeak NG (`espeak-ng`).
The spoken clips are simple coordinate tokens: color, column, row, pass,
resign and warning. Run from any directory; output goes to site-play/audio/.
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site-play" / "audio"
COLUMNS = "ABCDEFGHJKLMNOPQRST"
TOKENS = {letter.lower(): letter for letter in COLUMNS}
TOKENS.update({str(number): str(number) for number in range(1, 20)})
TOKENS.update({
    "black": "Black", "white": "White", "pass": "Pass", "resign": "Resign",
    "warning": "Warning", "remove-captured": "Remove captured stones",
})

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="en-us")
    parser.add_argument("--speed", type=int, default=145)
    args = parser.parse_args()
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        raise SystemExit("Install eSpeak NG or eSpeak (GPL-3.0-or-later) to generate the coordinate audio.")
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, phrase in TOKENS.items():
        target = OUT / f"{filename}.wav"
        command = [binary, "-v", args.voice, "-s", str(args.speed), "-p", "40", "-a", "175", "-w", str(target), phrase]
        subprocess.run(command, check=True)
    print(f"Generated {len(TOKENS)} WAV clips in {OUT} with {Path(binary).name}.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
