# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Verify that a user can open manual calibration after a successful auto fit."""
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
from browser_http_test import install_static_module_routes, module_url


def test_auto_success_can_be_opened_in_manual_calibration(tmp_path):
    image_path = tmp_path / "board.png"
    Image.new("RGB", (512, 512), (186, 151, 102)).save(image_path)
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "styles.css").read_text(encoding="utf-8")
    html = re.sub(r'<link[^>]+href="styles\.css"[^>]*>', "", html)
    html = re.sub(r'<script[^>]+src="config\.js"[^>]*>\s*</script>', "", html)
    html = re.sub(r'<script[^>]+src="app\.js"[^>]*>\s*</script>', "", html)
    html = html.replace("</head>", f'<base href="https://gobnn.test/"><style>{css}</style></head>')
    with sync_playwright() as p:
        executable = os.environ.get("CHROMIUM_PATH") or next(
            (shutil.which(n) for n in ("chromium", "chromium-browser", "google-chrome") if shutil.which(n)), None
        )
        kwargs = {"headless": True, "args": ["--no-sandbox"]}
        if executable:
            kwargs["executable_path"] = executable
        browser = p.chromium.launch(**kwargs)
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        install_static_module_routes(page, ROOT)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_content(html, wait_until="domcontentloaded")
        page.evaluate("""() => {
          const manifest={pipeline:'19.34.3',runtime:{name:'onnxruntime-web',version:'1.31.1'},files:{
            grid_detector:{file:'grid.onnx',input:{name:'image_rgb_0_1'},outputs:['heatmap_logits','row_map','col_map','size_logits'],board_size_classes:[9,13,19]},
            state_classifiers:{'9':{file:'state-9.onnx'},'13':{file:'state-13.onnx',board_size:13,input_names:['image'],outputs:['state_logits','occlusion_logits'],geometry_schema_version:0,model_config:{channels:3,geometry_channels:0,board_size:13,grid_first:68,grid_last:444,rectified_size:512},input_spec:{color_space:'rgb'}},'19':{file:'state-19.onnx'}}
          }};
          window.fetch=async url=>String(url).includes('manifest.json')
            ? {ok:true,json:async()=>manifest}
            : {ok:true,arrayBuffer:async()=>new ArrayBuffer(64)};
          const heat=new Float32Array(256*256).fill(-20);
          for(let r=0;r<13;r++)for(let c=0;c<13;c++){
            const x=Math.round(35+c*15),y=Math.round(35+r*15);heat[y*256+x]=8;
          }
          const gridSession={inputNames:['image_rgb_0_1'],run:async()=>({
            heatmap_logits:{data:heat},row_map:{data:new Float32Array(256*256)},col_map:{data:new Float32Array(256*256)},
            size_logits:{data:new Float32Array([0,8,0])}
          })};
          const stateSession={inputNames:['image'],run:async()=>({
            state_logits:{data:new Float32Array(3*13*13)},occlusion_logits:{data:new Float32Array(13*13)}
          })};
          window.__creates=0;
          window.ort={env:{wasm:{}},Tensor:class Tensor{constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims}},InferenceSession:{create:async()=>++window.__creates===1?gridSession:stateSession}};
        }""")
        page.evaluate("async url=>import(url)", module_url(ROOT / "app.js", ROOT))
        page.wait_for_function("document.querySelector('#runtimeStatus').classList.contains('ok')", timeout=15000)
        page.locator("#imageFile").set_input_files(str(image_path))
        page.wait_for_function("document.querySelector('#photoCanvas').width===512")
        page.locator("#useWholePhoto").click()
        page.wait_for_function("!document.querySelector('#processButton').disabled")
        page.locator("#processButton").click()
        page.wait_for_function("!document.querySelector('#resultPanel').hidden || !document.querySelector('#errorBox').hidden", timeout=30000)
        assert page.locator("#errorBox").is_hidden(), page.locator("#errorBox").inner_text()
        assert not page.locator("#resultPanel").is_hidden(), "Synthetic automatic grid did not reach results"
        assert not page.locator("#adjustManualGrid").is_hidden()
        page.locator("#adjustManualGrid").click()
        page.wait_for_function("!document.querySelector('#manualGridPanel').hidden")
        page.wait_for_function("document.querySelector('#manualGridOverlay').dataset.manualGridActive==='true'")
        assert page.locator("#manualGridOverlay").get_attribute("data-manual-grid-anchor-count") == "20"
        seeded_rmse = float(page.locator("#manualGridOverlay").get_attribute("data-manual-grid-fit-rmse"))
        assert seeded_rmse > 10.0
        assert page.locator("#useManualGrid").is_disabled(), "An inconsistent automatic starting estimate must not be accepted silently"
        assert "10 px safety limit" in page.locator("#manualGridStatus").inner_text()
        page.locator("#startManualGrid").click()
        page.wait_for_function("Number(document.querySelector('#manualGridOverlay').dataset.manualGridFitRmse) <= 10")
        assert not page.locator("#useManualGrid").is_disabled(), "A clean manually seeded projective grid should be accepted"

        # Adjust T1, cancel, run automatic detection again, then return to the
        # manual editor. The exact hand-measured point must survive all steps.
        overlay = page.locator("#manualGridOverlay")
        page.locator("#photoCanvas").scroll_into_view_if_needed()
        before = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        box = page.locator("#photoCanvas").bounding_box()
        start_x = box["x"] + before[4][0] * box["width"] / 512
        start_y = box["y"] + before[4][1] * box["height"] / 512
        page.mouse.move(start_x, start_y)
        page.mouse.down()
        page.mouse.move(start_x + 6 * box["width"] / 512, start_y + 2 * box["height"] / 512, steps=3)
        page.mouse.up()
        moved = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert abs(moved[4][0] - before[4][0]) > 3
        page.locator("#cancelManualGrid").click()
        assert page.locator("#manualGridPanel").is_hidden()
        page.locator("#processButton").click()
        page.wait_for_function("!document.querySelector('#resultPanel').hidden || !document.querySelector('#errorBox').hidden", timeout=30000)
        assert page.locator("#errorBox").is_hidden(), page.locator("#errorBox").inner_text()
        page.locator("#manualGridButton").click()
        page.wait_for_function("document.querySelector('#manualGridOverlay').dataset.manualGridActive==='true'")
        after = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert after == moved, "Manual anchors were reseeded after cancel + automatic detection + re-entry"

        page.locator("#startManualGrid").click()
        reset = page.evaluate("JSON.parse(document.querySelector('#manualGridOverlay').dataset.manualGridAnchorPositions)")
        assert reset != moved, "Only explicit Reset manual grid should discard a hand-edited calibration"
        assert not errors, errors
        browser.close()
