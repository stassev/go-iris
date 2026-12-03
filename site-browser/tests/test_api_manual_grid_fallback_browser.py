# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the Python API frontend's automatic-failure -> manual-grid flow."""
from __future__ import annotations

import os
import json
import shutil
from pathlib import Path

import pytest
playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
from browser_http_test import install_static_module_routes
from test_roi_editor_browser import launch_chromium


def make_board(path: Path) -> Path:
    image = Image.new("RGB", (1200, 900), (190, 157, 107))
    draw = ImageDraw.Draw(image)
    for x in range(100, 1101, 50):
        draw.line((x, 80, x, 820), fill=(70, 54, 38), width=2)
    for y in range(80, 821, 50):
        draw.line((100, y, 1100, y), fill=(70, 54, 38), width=2)
    image.save(path)
    return path


def test_api_roi_ambiguity_opens_manual_grid_and_loupe_targets_draggable_control(tmp_path):
    html = (REPO / "site" / "index.html").read_text(encoding="utf-8")
    css = (REPO / "site" / "styles.css").read_text(encoding="utf-8")
    import re
    html = re.sub(r'<link[^>]+href="styles\\.css"[^>]*>', "", html)
    html = re.sub(r'<script[^>]+src="config\\.js"[^>]*>\\s*</script>', "", html)
    html = re.sub(r'<script[^>]+src="app\\.js"[^>]*>\\s*</script>', "", html)
    html = html.replace("</head>", f'<base href="https://gobnn.test/"><style>{css}</style></head>')
    image_path = make_board(tmp_path / "board.png")
    auto_calls = 0
    manual_bodies: list[bytes] = []
    config = {
        "ready": True, "automatic_grid_ready": True, "manual_grid_ready": True,
        "state_ready": True, "grid_pipeline": "19.34.3", "threads": 16,
        "grid_detector": {"available": True, "path": "models/grid-19.34.3/best.pt", "size_bytes": 100},
        "state_classifiers": {str(n): {"available": True, "path": f"models/state-{n}/best.pt", "size_bytes": 100} for n in (9, 13, 19)},
    }
    rows = ["." * 19 for _ in range(19)]
    success = {
        "ok": True, "job_id": "manual-browser-test", "board_size": 19,
        "raw_rows": rows, "safe_rows": rows, "occlusion_rows": rows,
        "uncertain_points": [], "occluded_points": [], "artifacts": {},
        "calibration": {"calibration_mode": "manual-20-control"}, "stdout": "manual calibration test",
    }

    with sync_playwright() as p:
        browser = launch_chromium(p)
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        install_static_module_routes(page, REPO / "site")
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def api_route(route):
            nonlocal auto_calls
            request = route.request
            if request.url.endswith("/api/config"):
                route.fulfill(status=200, content_type="application/json", body=__import__("json").dumps(config))
            elif request.url.endswith("/api/predict"):
                body = request.post_data_buffer or b""
                if b"manual_grid_anchors" in body:
                    manual_bodies.append(body)
                    route.fulfill(status=200, content_type="application/json", body=__import__("json").dumps(success))
                else:
                    auto_calls += 1
                    route.fulfill(status=422, content_type="application/json", body=__import__("json").dumps({
                        "detail": "automatic calibration failed: roi-constrained-crop: ambiguous_competing_grid_hypotheses"
                    }))
            else:
                route.continue_()

        page.route("https://gobnn.test/api/**", api_route)
        page.set_content(html, wait_until="domcontentloaded")
        page.evaluate("() => { window.GO_BOARD_API_BASE_URL=''; }")
        page.evaluate("async url => { await import(url); }", "https://gobnn.test/app.js")
        page.wait_for_function("document.querySelector('#apiStatus').className.includes('ok')", timeout=15000)

        page.locator("#imageFile").set_input_files(str(image_path))
        page.wait_for_function("document.querySelector('#photoCanvas').width===1200")
        canvas = page.locator("#photoCanvas")
        box = canvas.bounding_box()
        assert box
        # Exact outer line intersections seed a well-conditioned manual grid.
        for x, y in ((100, 80), (1100, 80), (1100, 820), (100, 820)):
            page.mouse.click(box["x"] + x * box["width"] / 1200, box["y"] + y * box["height"] / 900)
        page.wait_for_function("document.querySelector('#photoCanvas').dataset.roiCount==='4'")
        page.locator("#processButton").click()
        page.wait_for_function("!document.querySelector('#manualGridPanel').hidden", timeout=10000)
        assert auto_calls == 1
        assert "ambiguous_competing_grid_hypotheses" in page.locator("#manualGridStatus").inner_text()
        overlay = page.locator("#manualGridOverlay")
        page.wait_for_function("document.querySelector('#manualGridOverlay').dataset.manualGridActive==='true'")
        assert overlay.get_attribute("data-manual-grid-anchor-count") == "20"
        assert float(overlay.get_attribute("data-manual-grid-fit-rmse")) < 10

        # Manually adjust T1, cancel, and revisit the manual tool. The exact
        # measured points must remain, rather than being re-seeded from the ROI.
        t1_before = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)[4]")
        photo_rect = canvas.bounding_box()
        tx = photo_rect["x"] + t1_before[0] * photo_rect["width"] / 1200
        ty = photo_rect["y"] + t1_before[1] * photo_rect["height"] / 900
        page.mouse.move(tx, ty); page.mouse.down(); page.mouse.move(tx + 9, ty + 5, steps=3); page.mouse.up()
        moved_positions = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert moved_positions[4] != t1_before
        page.locator("#cancelManualGridButton").click()
        page.locator("#manualGridButton").click()
        returned_positions = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert returned_positions == moved_positions, (moved_positions[4], returned_positions[4])

        # An intervening automatic Detect grid and stones attempt must not
        # discard the saved manual controls when the detector declines again.
        page.locator("#cancelManualGridButton").click()
        page.locator("#processButton").click()
        page.wait_for_function("!document.querySelector('#manualGridPanel').hidden && document.querySelector('#manualGridOverlay').dataset.manualGridActive==='true'", timeout=10000)
        after_auto_positions = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert after_auto_positions == moved_positions, (moved_positions[4], after_auto_positions[4])
        assert auto_calls == 2

        # Reset distortion leaves corners fixed and returns edge controls to
        # straight projective boundary lines.
        corners_before = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions).slice(0,4)")
        page.locator("#resetCameraButton").click()
        corners_after = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions).slice(0,4)")
        assert corners_after == corners_before
        distortion = json.loads(overlay.get_attribute("data-manual-grid-distortion"))
        assert max(abs(v) for v in distortion.values()) < 1e-5, distortion
        reset_camera_positions = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")

        # Derive the exact T1 source position from the editor's same canonical
        # seed routine, then convert it to current CSS client coordinates.
        target = page.evaluate("""async () => {
          const {orderManualGridCorners,seedManualGridFromRegion} = await import('https://gobnn.test/manual-grid-editor.mjs');
          const points=JSON.parse(document.querySelector('#photoCanvas').dataset.roiPoints);
          const anchors=seedManualGridFromRegion(19,orderManualGridCorners(points));
          const p=anchors.find(a=>a.id==='edge-top-1');
          const r=document.querySelector('#photoCanvas').getBoundingClientRect();
          return {x:r.left+p.x*r.width/1200,y:r.top+p.y*r.height/900,anchor:p,
            overlay:document.querySelector('#manualGridOverlay').getBoundingClientRect().toJSON(),
            target:document.elementFromPoint(r.left+p.x*r.width/1200,r.top+p.y*r.height/900)?.id};
        }""")
        x, y = target["x"], target["y"]
        page.mouse.move(x, y)
        page.wait_for_function("!document.querySelector('#roiLoupe').hidden", timeout=5000)
        assert page.locator("#roiLoupe").get_attribute("data-target-anchor-id") == "edge-top-1"
        assert "T1" in page.locator("#loupeLabel").inner_text()
        assert "SELECT / DRAG T1" in page.locator("#loupeLabel").inner_text()

        page.locator("#useManualGridButton").click()
        page.wait_for_function("!document.querySelector('#resultPanel').hidden", timeout=10000)
        assert len(manual_bodies) == 1
        assert b"manual_grid_anchors" in manual_bodies[0]
        assert "manual-20-control" in page.locator("#calibrationOutput").text_content().lower()
        accepted_positions = reset_camera_positions
        page.locator("#manualGridButton").click()
        retained_after_stone_detection = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert retained_after_stone_detection == accepted_positions
        page.locator("#startManualGridButton").click()
        reset_positions = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert reset_positions != accepted_positions
        assert not errors, errors
        browser.close()
