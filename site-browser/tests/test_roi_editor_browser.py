# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Headless Chromium interaction tests for both real application frontends.

Run with: python -m pytest -q site-browser/tests/test_roi_editor_browser.py
Requires Python Playwright, Chromium, and Pillow.

The CI/container policy blocks Chromium navigation to local HTTP and file URLs.
To keep this a real-browser test (rather than a DOM mock), the test embeds the
actual HTML/CSS and imports the actual ES modules as data URLs into about:blank.
"""
from __future__ import annotations

import base64
import json
import re
import os
import shutil
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
from browser_http_test import install_static_module_routes, module_url


def page_html(frontend: str) -> tuple[str, Path]:
    folder = REPO / frontend
    html = (folder / "index.html").read_text(encoding="utf-8")
    css = (folder / "styles.css").read_text(encoding="utf-8")
    html = re.sub(r'<link[^>]+href="styles\.css"[^>]*>', "", html)
    html = re.sub(r'<script[^>]+src="config\.js"[^>]*>\s*</script>', "", html)
    html = re.sub(r'<script[^>]+src="app\.js"[^>]*>\s*</script>', "", html)
    html = html.replace("</head>", f'<base href="https://gobnn.test/"><style>\n{css}\n</style>\n</head>')
    return html, folder / "app.js"


def launch_chromium(playwright):
    executable = os.environ.get("CHROMIUM_PATH") or next(
        (shutil.which(name) for name in ("chromium", "chromium-browser", "google-chrome") if shutil.which(name)),
        None,
    )
    kwargs = {"headless": True, "args": ["--no-sandbox"]}
    if executable:
        kwargs["executable_path"] = executable
    return playwright.chromium.launch(**kwargs)


def contrast_ratio(a: str, b: str) -> float:
    def lum(color):
        values = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        values = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in values]
        return .2126 * values[0] + .7152 * values[1] + .0722 * values[2]
    x, y = sorted((lum(a), lum(b)), reverse=True)
    return (x + .05) / (y + .05)


def make_image(tmp_path: Path) -> Path:
    path = tmp_path / "roi-test.png"
    im = Image.new("RGB", (1200, 900), (176, 148, 102))
    d = ImageDraw.Draw(im)
    for x in range(100, 1101, 50):
        d.line((x, 80, x, 820), fill=(70, 54, 38), width=2)
    for y in range(80, 821, 50):
        d.line((100, y, 1100, y), fill=(70, 54, 38), width=2)
    d.ellipse((590, 440, 610, 460), fill=(15, 15, 15))
    im.save(path)
    return path


def boot_frontend(page, frontend: str, errors: list[str]):
    html, app_path = page_html(frontend)
    page.set_viewport_size({"width": 1440, "height": 1050})
    page.on("pageerror", lambda error: errors.append(str(error)))
    install_static_module_routes(page, app_path.parent)
    page.set_content(html, wait_until="domcontentloaded")
    if frontend == "site-browser":
        page.evaluate("""() => {
          window.GO_BOARD_BROWSER_CONFIG = {manifestUrl:'models/manifest.json',modelsBaseUrl:'models/',onnxRuntimeVersion:'1.31.1'};
          window.ort = {InferenceSession:{create:async()=>{throw new Error('not used in ROI UI test');}},env:{wasm:{}}};
        }""")
    else:
        page.evaluate("""() => { window.GO_BOARD_API_BASE_URL=''; }""")
    page.evaluate("async url => { await import(url); }", module_url(app_path, app_path.parent))


def run_interaction_test(page, image_file: Path, *, frontend: str):
    # CSS must not override the native hidden attribute on the camera and progress UI.
    assert page.locator("#cameraWrap").is_hidden()
    assert page.locator("#progress").is_hidden()
    page.locator("#imageFile").set_input_files(str(image_file))
    page.wait_for_function("document.querySelector('#photoCanvas').width === 1200")
    if frontend == "site":
        # The Python API frontend, like the browser-only edition, starts ROI
        # selection automatically. Do not click the toggle and cancel it.
        assert "Cancel ROI selection" in page.locator("#roiButton").inner_text()

    canvas = page.locator("#photoCanvas")
    box = canvas.bounding_box()
    assert box and box["width"] > 300 and box["height"] > 200

    # Four approximate ROI clicks on a downscaled image.
    points = [(0.18, 0.17), (0.83, 0.17), (0.83, 0.83), (0.18, 0.83)]
    for fx, fy in points:
        page.mouse.click(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
    page.wait_for_function("document.querySelector('#photoCanvas').dataset.roiCount === '4'")
    coords = json.loads(canvas.get_attribute("data-roi-points"))
    assert len(coords) == 4

    # Only the excluded exterior is darkened; the board photo canvas is intact.
    alpha = page.evaluate("""() => {
      const c=document.querySelector('#roiOverlay'), x=c.getContext('2d');
      const im=x.getImageData(0,0,c.width,c.height);
      const at=(px,py)=>im.data[(py*c.width+px)*4+3];
      return {outside:at(20,20),inside:at(600,450),sourceAlpha:c.getContext('2d').getImageData(600,450,1,1).data[3]};
    }""")
    assert alpha["outside"] >= 70, alpha
    assert alpha["inside"] <= 8, alpha

    # Loupe preview shows the point-placement instruction and a centred target.
    center_x = box["x"] + box["width"] * .50
    center_y = box["y"] + box["height"] * .50
    page.mouse.move(center_x, center_y)
    page.wait_for_function("!document.querySelector('#roiLoupe').hidden")
    host_box = page.locator("#photoBox").bounding_box()
    loupe_box = page.locator("#roiLoupe").bounding_box()
    assert host_box and loupe_box
    assert loupe_box["x"] >= host_box["x"] and loupe_box["y"] >= host_box["y"], (host_box, loupe_box)
    assert loupe_box["x"] + loupe_box["width"] <= host_box["x"] + host_box["width"] + 1, (host_box, loupe_box)
    assert loupe_box["y"] + loupe_box["height"] <= host_box["y"] + host_box["height"] + 1, (host_box, loupe_box)
    label = page.locator("#loupeLabel").inner_text()
    assert "POINT PLACEMENT PREVIEW" in label, label
    assert page.locator("#roiLoupe").get_attribute("data-roi-preview-count") == "4"
    preview_points = json.loads(page.locator("#roiLoupe").get_attribute("data-roi-preview-points"))
    assert len(preview_points) == 4 and all(len(p) == 2 for p in preview_points)
    lens_center = page.locator("#loupeCanvas").evaluate("""c => {
      const x=c.getContext('2d'), d=x.getImageData(Math.floor(c.width/2),Math.floor(c.height/2),1,1).data;
      return [...d];
    }""")
    assert lens_center[3] > 240 and min(lens_center[:3]) > 190, lens_center

    # At an image edge the source crop shifts inward to remain within the
    # photograph. The target crosshair must shift by the same amount rather
    # than falsely staying at the centre of the loupe.
    for edge, fx, fy in (
        ("left", .02, .50),
        ("right", .98, .50),
        ("top", .50, .02),
        ("bottom", .50, .98),
    ):
        page.mouse.move(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
        page.wait_for_function("!document.querySelector('#roiLoupe').hidden")
        cursor = json.loads(page.locator("#roiLoupe").get_attribute("data-roi-preview-cursor"))
        assert len(cursor) == 2, (edge, cursor)
        if edge == "left":
            assert cursor[0] < 88 - 12, (edge, cursor)
        elif edge == "right":
            assert cursor[0] > 88 + 12, (edge, cursor)
        elif edge == "top":
            assert cursor[1] < 88 - 12, (edge, cursor)
        else:
            assert cursor[1] > 88 + 12, (edge, cursor)

    # Drag a handle and prove that the original point count stays at four.
    first = coords[0]
    old_x = box["x"] + first[0] * box["width"] / 1200
    old_y = box["y"] + first[1] * box["height"] / 900
    page.mouse.move(old_x, old_y)
    page.wait_for_function("document.querySelector('#photoCanvas').dataset.dragIndex === '0' || document.querySelector('#roiLoupe').hidden === false")
    page.mouse.down()
    page.mouse.move(old_x + 28, old_y + 14, steps=6)
    page.mouse.up()
    page.wait_for_timeout(220)
    after = json.loads(canvas.get_attribute("data-roi-points"))
    assert len(after) == 4, after
    assert after[0] != coords[0] and after[0][0] > coords[0][0], (coords[0], after[0])
    updated_mask = page.evaluate("""() => {
      const c=document.querySelector('#roiOverlay'), d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
      return {outside:d[(20*c.width+20)*4+3],inside:d[(450*c.width+600)*4+3]};
    }""")
    assert updated_mask["outside"] >= 70 and updated_mask["inside"] <= 8, updated_mask

    # The pointer leaving the photo dismisses the loupe.
    page.mouse.move(box["x"] + box["width"] + 40, box["y"] + box["height"] + 40)
    page.wait_for_function("document.querySelector('#roiLoupe').hidden")
    assert canvas.get_attribute("data-roi-count") == "4"

    # Error status must meet WCAG AA normal-text contrast (4.5:1).
    status_id = "apiStatus" if frontend == "site" else "runtimeStatus"
    page.wait_for_function(f"document.querySelector('#{status_id}').className.includes('error')")
    status_style = page.locator(f"#{status_id}").evaluate("e => ({fg:getComputedStyle(e).color,bg:getComputedStyle(e).backgroundColor})")
    def rgb_hex(css):
        vals = [int(x) for x in re.findall(r"\d+", css)[:3]]
        return "#" + "".join(f"{x:02x}" for x in vals)
    assert contrast_ratio(rgb_hex(status_style["fg"]), rgb_hex(status_style["bg"])) >= 4.5, status_style
    error_style = page.locator("#errorBox").evaluate("e => ({fg:getComputedStyle(e).color,bg:getComputedStyle(e).backgroundColor})")
    assert contrast_ratio(rgb_hex(error_style["fg"]), rgb_hex(error_style["bg"])) >= 4.5, error_style


def test_browser_only_roi_editor(tmp_path):
    image_file = make_image(tmp_path)
    with sync_playwright() as p:
        browser = launch_chromium(p)
        page = browser.new_page()
        errors: list[str] = []
        boot_frontend(page, "site-browser", errors)
        run_interaction_test(page, image_file, frontend="site-browser")
        assert not errors, errors
        browser.close()


def test_python_api_frontend_roi_editor(tmp_path):
    if not (REPO / "site" / "index.html").is_file():
        pytest.skip("The optional Python API frontend is not included in the static-site distribution.")
    image_file = make_image(tmp_path)
    with sync_playwright() as p:
        browser = launch_chromium(p)
        page = browser.new_page()
        errors: list[str] = []
        boot_frontend(page, "site", errors)
        run_interaction_test(page, image_file, frontend="site")
        assert not errors, errors
        browser.close()
