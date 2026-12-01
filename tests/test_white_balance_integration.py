# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Guard the Python CLI/API and static-browser white-balance wiring."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_browser_exposes_persistent_5500k_target_and_applies_after_rectification():
    html = (ROOT / "site-browser" / "index.html").read_text(encoding="utf-8")
    app = (ROOT / "site-browser" / "app.js").read_text(encoding="utf-8")

    assert 'id="whiteBalanceTemperature"' in html
    assert 'type="number"' in html and 'value="5500"' in html
    assert 'id="whiteBalanceNote"' in html
    assert '"gbf_photo_white_balance_target_k_v1"' in app
    assert "function readWhiteBalanceTarget()" in app
    assert "adaptiveWhiteBalanceCanvas(" in app

    rectification = app.index("const rect=rectifyWithFittedGrid(")
    correction = app.index("adaptiveWhiteBalanceCanvas(", rectification)
    tensor = app.index("imageInputTensor(rect.canvas", correction)
    assert rectification < correction < tensor


def test_python_production_cli_and_api_default_to_5500k():
    predictor = (ROOT / "predict_image.py").read_text(encoding="utf-8")
    api = (ROOT / "api_server.py").read_text(encoding="utf-8")
    assert '"--white-balance-temperature", type=int, default=5500' in predictor
    assert "white_balance_temperature: int = Form(default=5500)" in api
    assert '"--white-balance-temperature", str(white_balance_temperature)' in api


def test_python_and_browser_use_the_same_white_balance_utility():
    python_helper = (ROOT / "go_vision" / "white_balance.py").read_text(encoding="utf-8")
    browser_helper = (ROOT / "site-browser" / "inference.mjs").read_text(encoding="utf-8")
    for phrase in (
        "trimmed gray-world proxy",
        "Planckian-locus target white point",
        "linear-sRGB",
        "inter-intersection board-surface patches",
    ):
        assert phrase in python_helper
        assert phrase in browser_helper
    assert "MAX_CHANNEL_GAIN_RATIO = 1.35" in python_helper
    assert "WB_MAX_CHANNEL_GAIN_RATIO = 1.35" in browser_helper
    assert "SHADOW_LUMINANCE_FLOOR = 0.03" in python_helper
    assert "WB_SHADOW_LUMINANCE_FLOOR = 0.03" in browser_helper
    assert "SHADOW_LUMINANCE_FULL = 0.20" in python_helper
    assert "WB_SHADOW_LUMINANCE_FULL = 0.20" in browser_helper
