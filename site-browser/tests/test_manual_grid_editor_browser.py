# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Headless Chromium pointer tests for manual grid placement and lens controls."""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
from browser_http_test import install_static_module_routes, module_url


def launch(playwright):
    executable = os.environ.get("CHROMIUM_PATH") or next(
        (shutil.which(n) for n in ("chromium", "chromium-browser", "google-chrome") if shutil.which(n)), None
    )
    kwargs = {"headless": True, "args": ["--no-sandbox"]}
    if executable:
        kwargs["executable_path"] = executable
    return playwright.chromium.launch(**kwargs)


def test_manual_grid_handles_and_distortion_controls():
    with sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page(viewport={"width": 1100, "height": 900})
        install_static_module_routes(page, ROOT)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_content("""<!doctype html><style>
          body{margin:20px;background:#eee}#host{position:relative;width:720px;height:720px}
          #photo,#overlay{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
          #loupe{position:absolute;z-index:20;left:8px;top:8px;width:204px;padding:8px;background:#132018;color:white}
          #loupe[hidden]{display:none}#loupe canvas{display:block;width:176px;height:176px}
        </style><div id='host'><canvas id='photo' width='512' height='512'></canvas><canvas id='overlay' width='512' height='512'></canvas>
          <div id='loupe' hidden><strong id='loupeLabel'></strong><canvas id='lens' width='176' height='176'></canvas></div></div>""")
        page.evaluate("""async url => {
          const {createManualGridEditor} = await import(url);
          const image=document.querySelector('#photo'), overlay=document.querySelector('#overlay');
          const ctx=image.getContext('2d');ctx.fillStyle='#c8a36d';ctx.fillRect(0,0,512,512);
          for(let k=0;k<19;k++){const q=70+k*20;ctx.strokeStyle='#56442f';ctx.beginPath();ctx.moveTo(70,q);ctx.lineTo(430,q);ctx.moveTo(q,70);ctx.lineTo(q,430);ctx.stroke();}
          window.manual=createManualGridEditor({imageCanvas:image,overlayCanvas:overlay,getTransform:()=>({scale:1,left:0,top:0}),host:document.querySelector('#host'),loupe:document.querySelector('#loupe'),loupeCanvas:document.querySelector('#lens'),loupeLabel:document.querySelector('#loupeLabel')});
          window.manual.seed(19,[[70,70],[430,70],[430,430],[70,430]]);
          window.manual.setActive(true);
        }""", module_url(ROOT / "manual-grid-editor.mjs", ROOT))
        overlay = page.locator("#overlay")
        assert overlay.get_attribute("data-manual-grid-active") == "true"
        assert overlay.get_attribute("data-manual-grid-anchor-count") == "20"
        before_rmse = float(overlay.get_attribute("data-manual-grid-fit-rmse"))
        assert before_rmse < 0.5, before_rmse
        before_dist = json.loads(overlay.get_attribute("data-manual-grid-distortion"))
        anchors = page.evaluate("window.manual.getAnchors()")
        box = overlay.bounding_box()
        assert box

        # T1 is the first top-edge intersection control; drag it to test camera-fit feedback.
        d1 = anchors[4]
        x = box["x"] + d1["x"] * box["width"] / 512
        y = box["y"] + d1["y"] * box["height"] / 512
        page.mouse.move(x, y)
        page.wait_for_function("!document.querySelector('#loupe').hidden")
        assert page.locator("#loupe").get_attribute("data-target-index") == "4"
        assert page.locator("#loupe").get_attribute("data-target-anchor-id") == "edge-top-1"
        assert "T1" in page.locator("#loupeLabel").inner_text()
        page.mouse.down()
        lens_box = page.locator("#lens").bounding_box()
        assert lens_box
        # The pointer first crosses into the magnifier; that hand-off is
        # continuous. Then move exactly 20 CSS pixels inside the 4x field.
        # The source handle should move about 5 source pixels, not 20.
        page.mouse.move(lens_box["x"] + 5, lens_box["y"] + lens_box["height"] / 2, steps=4)
        assert page.locator("#loupe").get_attribute("data-drag-input") == "loupe"
        before_zoom_drag = page.evaluate("window.manual.getAnchors()[4]")
        page.mouse.move(lens_box["x"] + 25, lens_box["y"] + lens_box["height"] / 2, steps=3)
        assert not page.locator("#loupe").is_hidden(), "magnifier must remain visible while dragging"
        assert page.locator("#loupe").get_attribute("data-target-anchor-id") == "edge-top-1"
        assert page.locator("#loupe").get_attribute("data-drag-input") == "loupe"
        assert "DRAG T1" in page.locator("#loupeLabel").inner_text()
        page.mouse.up()
        after_zoom_drag = page.evaluate("window.manual.getAnchors()[4]")
        zoom_delta = after_zoom_drag["x"] - before_zoom_drag["x"]
        assert 2.0 <= zoom_delta <= 7.0, (before_zoom_drag, after_zoom_drag, zoom_delta)
        after_dist = json.loads(overlay.get_attribute("data-manual-grid-distortion"))
        assert any(abs(after_dist[k] - before_dist[k]) > 1e-5 for k in ("k1", "k2", "p1", "p2")), (before_dist, after_dist)
        assert overlay.get_attribute("data-manual-grid-active") == "true"
        assert overlay.get_attribute("data-manual-grid-anchor-count") == "20"

        # A yellow corner is independently draggable and the twenty-control set is stable.
        anchors2 = page.evaluate("window.manual.getAnchors()")
        corner = anchors2[0]
        x = box["x"] + corner["x"] * box["width"] / 512
        y = box["y"] + corner["y"] * box["height"] / 512
        page.mouse.move(x, y); page.mouse.down(); page.mouse.move(x + 6, y + 4, steps=3); page.mouse.up()
        final = page.evaluate("window.manual.getAnchors()")
        assert len(final) == 20
        assert final[0]["x"] > anchors2[0]["x"]

        # Reset camera distortion changes edge controls only and leaves all
        # manually positioned corner coordinates bit-for-bit unchanged.
        corners_before_reset = page.evaluate("window.manual.getAnchors().slice(0,4).map(p=>[p.x,p.y])")
        page.evaluate("window.manual.resetCameraDistortion()")
        corners_after_reset = page.evaluate("window.manual.getAnchors().slice(0,4).map(p=>[p.x,p.y])")
        assert corners_after_reset == corners_before_reset
        reset_dist = json.loads(overlay.get_attribute("data-manual-grid-distortion"))
        assert max(abs(v) for v in reset_dist.values()) < 1e-5, reset_dist

        # Changing the board-size interpretation must not shift the drawn
        # controls; only their canonical row/column labels are remapped.
        before_resize = page.evaluate("window.manual.getAnchors().map(p=>[p.x,p.y])")
        page.evaluate("window.manual.setBoardSize(13)")
        after_resize = page.evaluate("window.manual.getAnchors().map(p=>[p.x,p.y])")
        assert after_resize == before_resize
        page.evaluate("window.manual.setBoardSize(19)")

        # Physical-camera captures keep the manual-grid overlay hidden while
        # restoring the saved 20 anchors on a new image. The fit must still be
        # recomputed even though the editor is inactive.
        inactive_fit = page.evaluate("""() => {
          window.manual.setActive(false);
          const before = window.manual.getCalibration();
          const anchors = window.manual.getAnchors();
          anchors[4] = {...anchors[4], x: anchors[4].x + 7};
          window.manual.setAnchors(anchors);
          const after = window.manual.getCalibration();
          return {before:before?.diagnostics?.reprojection_rmse_px, after:after?.diagnostics?.reprojection_rmse_px, valid:Boolean(after)};
        }""")
        assert inactive_fit["valid"], inactive_fit
        assert inactive_fit["after"] > inactive_fit["before"] + 0.05, inactive_fit
        assert not errors, errors
        browser.close()
