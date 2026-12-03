# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Keep browser and Python adaptive white-balance pixels in lockstep."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from go_vision.white_balance import adaptive_white_balance_rgb


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("board_size", [9, 13, 19])
@pytest.mark.parametrize("target_kelvin", [3500, 4500, 5000, 5500, 5750, 6000, 7000])
def test_python_and_browser_white_balance_match_pixel_for_pixel(tmp_path, board_size, target_kelvin):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed; browser parity test cannot run")

    y, x = np.mgrid[0:512, 0:512]
    # Deterministic RGB texture with subtle channel-specific gradients. These
    # grid bounds intentionally create half-pixel cell centers at some points.
    image = np.empty((512, 512, 3), dtype=np.uint8)
    image[..., 0] = np.clip(188 + 7 * np.sin(x / 19.0) + 2 * np.cos(y / 31.0), 0, 255).astype(np.uint8)
    image[..., 1] = np.clip(181 + 5 * np.cos(y / 23.0) + 1.5 * np.sin(x / 17.0), 0, 255).astype(np.uint8)
    image[..., 2] = np.clip(170 + 4 * np.sin((x + y) / 29.0), 0, 255).astype(np.uint8)

    python_pixels, python_report = adaptive_white_balance_rgb(image, board_size, 68, 444, target_kelvin)
    input_path = tmp_path / "input.rgb"
    output_path = tmp_path / "browser.rgb"
    report_path = tmp_path / "browser-report.json"
    image.tofile(input_path)

    module_url = (ROOT / "site-browser" / "inference.mjs").resolve().as_uri()
    js = f'''\
import fs from "node:fs";
import {{ adaptiveWhiteBalanceImageData }} from {json.dumps(module_url)};
const rgb=fs.readFileSync(process.argv[1]);
if(rgb.length!==512*512*3)throw new Error("Unexpected RGB fixture length");
const rgba=new Uint8ClampedArray(512*512*4);
for(let i=0;i<512*512;i++){{rgba[4*i]=rgb[3*i];rgba[4*i+1]=rgb[3*i+1];rgba[4*i+2]=rgb[3*i+2];rgba[4*i+3]=255;}}
const result=adaptiveWhiteBalanceImageData({{width:512,height:512,data:rgba}},{board_size},68,444,{target_kelvin});
const out=Buffer.alloc(512*512*3);
for(let i=0;i<512*512;i++){{out[3*i]=result.data[4*i];out[3*i+1]=result.data[4*i+1];out[3*i+2]=result.data[4*i+2];}}
fs.writeFileSync(process.argv[2],out);
fs.writeFileSync(process.argv[3],JSON.stringify(result.report));
'''
    subprocess.run(
        [node, "--input-type=module", "-e", js, str(input_path), str(output_path), str(report_path)],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=30,
    )
    browser_pixels = np.fromfile(output_path, dtype=np.uint8).reshape(512, 512, 3)
    browser_report = json.loads(report_path.read_text(encoding="utf-8"))

    np.testing.assert_array_equal(browser_pixels, python_pixels)
    assert browser_report["sample_pixels"] == python_report["estimate"]["sample_pixels"]
    np.testing.assert_allclose(
        browser_report["linear_srgb_gains"], python_report["linear_srgb_gains"],
        rtol=0, atol=2e-7,
    )


def test_python_and_browser_match_on_redwood_with_spatial_shadows(tmp_path):
    """Keep the material guard and per-pixel shadow attenuation identical."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed; browser parity test cannot run")

    from go_vision.white_balance import linear_to_srgb

    size = 512
    y, x = np.mgrid[0:size, 0:size]
    shade = (0.02 + 0.98 * x / float(size - 1)) * (0.98 + 0.02 * np.cos(y / 37.0))
    image = linear_to_srgb(np.clip(shade[..., None] * np.asarray([0.62, 0.25, 0.075]), 0, 1))
    python_pixels, python_report = adaptive_white_balance_rgb(image, 9, 68, 444, 5500)
    input_path = tmp_path / "orange-shadow.rgb"
    output_path = tmp_path / "orange-shadow-browser.rgb"
    report_path = tmp_path / "orange-shadow-browser.json"
    image.tofile(input_path)

    module_url = (ROOT / "site-browser" / "inference.mjs").resolve().as_uri()
    js = f'''\
import fs from "node:fs";
import {{ adaptiveWhiteBalanceImageData }} from {json.dumps(module_url)};
const rgb=fs.readFileSync(process.argv[1]);
const rgba=new Uint8ClampedArray(512*512*4);
for(let i=0;i<512*512;i++){{rgba[4*i]=rgb[3*i];rgba[4*i+1]=rgb[3*i+1];rgba[4*i+2]=rgb[3*i+2];rgba[4*i+3]=255;}}
const result=adaptiveWhiteBalanceImageData({{width:512,height:512,data:rgba}},9,68,444,5500);
const out=Buffer.alloc(512*512*3);
for(let i=0;i<512*512;i++){{out[3*i]=result.data[4*i];out[3*i+1]=result.data[4*i+1];out[3*i+2]=result.data[4*i+2];}}
fs.writeFileSync(process.argv[2],out);
fs.writeFileSync(process.argv[3],JSON.stringify(result.report));
'''
    subprocess.run(
        [node, "--input-type=module", "-e", js, str(input_path), str(output_path), str(report_path)],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=30,
    )
    browser_pixels = np.fromfile(output_path, dtype=np.uint8).reshape(512, 512, 3)
    browser_report = json.loads(report_path.read_text(encoding="utf-8"))

    np.testing.assert_array_equal(browser_pixels, python_pixels)
    for key in (
        "linear_srgb_gains", "estimated_unbounded_linear_srgb_gains",
        "estimated_channel_gain_ratio", "applied_channel_gain_ratio",
        "gain_adaptation_fraction",
    ):
        np.testing.assert_allclose(browser_report[key], python_report[key], rtol=0, atol=2e-7)
    assert browser_report["gain_cap_applied"] is python_report["gain_cap_applied"]
    assert browser_report["shadow_protection"] == python_report["shadow_protection"]
