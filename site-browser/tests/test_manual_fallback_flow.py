# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Browser test for automatic-grid failure -> manual calibration -> state model."""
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


def make_image(path: Path) -> Path:
    image = Image.new("RGB", (512, 512), (190, 157, 107))
    image.save(path)
    return path


def test_auto_failure_exposes_manual_grid_and_runs_state_model(tmp_path):
    image_path = make_image(tmp_path / "board.png")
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
        if executable: kwargs["executable_path"] = executable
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
          window.__createCount=0;
          const gridSession={inputNames:['image_rgb_0_1'],run:async()=>({
            heatmap_logits:{data:new Float32Array(256*256).fill(-20)},
            row_map:{data:new Float32Array(256*256)},col_map:{data:new Float32Array(256*256)},
            size_logits:{data:new Float32Array([0,6,0])}
          })};
          const stateSession={inputNames:['image'],run:async()=>({
            state_logits:{data:new Float32Array(3*13*13)},occlusion_logits:{data:new Float32Array(13*13)}
          })};
          window.ort={env:{wasm:{}},Tensor:class Tensor{constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims}},InferenceSession:{create:async()=>++window.__createCount===1?gridSession:stateSession}};
        }""")
        page.evaluate("async url=>import(url)", module_url(ROOT / "app.js", ROOT))
        page.wait_for_function("document.querySelector('#runtimeStatus').classList.contains('ok')", timeout=15000)
        page.locator("#imageFile").set_input_files(str(image_path))
        page.wait_for_function("document.querySelector('#photoCanvas').width===512")
        page.locator("#useWholePhoto").click()
        page.wait_for_function("!document.querySelector('#processButton').disabled")
        page.locator("#processButton").click()
        page.wait_for_function("!document.querySelector('#manualGridPanel').hidden", timeout=10000)
        assert "declined" in page.locator("#errorBox").inner_text().lower()
        assert page.locator("#manualGridSize").input_value() == "13"
        page.locator("#startManualGrid").click(timeout=10000)
        page.wait_for_function("document.querySelector('#manualGridOverlay').dataset.manualGridActive==='true'", timeout=10000)
        page.wait_for_function("!document.querySelector('#useManualGrid').disabled", timeout=10000)
        rmse=float(page.locator("#manualGridOverlay").get_attribute("data-manual-grid-fit-rmse"))
        assert rmse < 1.0, rmse
        # The live overlay must draw many grid strokes and the twenty controls.
        assert page.locator("#manualGridOverlay").get_attribute("data-manual-grid-anchor-count") == "20"
        page.locator("#useManualGrid").click(timeout=10000)
        page.wait_for_function("!document.querySelector('#resultPanel').hidden || !document.querySelector('#errorBox').hidden", timeout=10000)
        assert page.locator("#errorBox").is_hidden(), page.locator("#errorBox").inner_text()
        assert "manual" in page.locator("#boardTitle").inner_text().lower()
        assert "manual 20-control" in page.locator("#report").evaluate("el => el.textContent").lower()
        assert not errors, errors
        browser.close()
