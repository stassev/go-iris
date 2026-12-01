# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import os, re, shutil
from pathlib import Path
import pytest
playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parents[1]
from browser_http_test import install_static_module_routes, module_url


def click_intersection(page, row: int, col: int, n: int = 9):
    canvas = page.locator("#boardCanvas")
    rect = canvas.bounding_box(); assert rect
    pad, last = 54, 706
    pitch = (last - pad) / (n - 1)
    canvas.click(position={"x": rect["width"]*(pad + col*pitch)/760, "y": rect["height"]*(pad + row*pitch)/760})


def launch_page(page, browser):
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "styles.css").read_text(encoding="utf-8")
    html = re.sub(r'<link[^>]+href="styles\.css"[^>]*>', "", html)
    html = re.sub(r'<script[^>]+src="config\.js"[^>]*>\s*</script>', "", html)
    html = re.sub(r'<script[^>]+src="app\.js"[^>]*>\s*</script>', "", html)
    html = html.replace("</head>", f"<base href='https://gobnn.test/'><style>{css}</style></head>")
    install_static_module_routes(page, ROOT)
    errors=[]; page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_content(html, wait_until="domcontentloaded")
    page.evaluate("""() => {
      window.ort={InferenceSession:{create:async()=>{throw new Error('vision model not used in this test');}},env:{wasm:{}}};
      window.fetch=async url=>{
        const u=String(url);
        if(u.includes('manifest.json')) return {ok:false,status:404};
        return {ok:true};
      };
    }""")
    page.evaluate("async url=>import(url)", module_url(ROOT / "app.js", ROOT))
    return errors

def test_record_game_keeps_variations_and_roundtrips_sgf(tmp_path):
    with sync_playwright() as p:
        executable = os.environ.get("CHROMIUM_PATH") or next((shutil.which(n) for n in ("chromium", "chromium-browser", "google-chrome") if shutil.which(n)), None)
        kwargs = {"headless": True, "args": ["--no-sandbox"]}
        if executable: kwargs["executable_path"] = executable
        browser = p.chromium.launch(**kwargs)
        page = browser.new_page(viewport={"width": 1400, "height": 1050}, accept_downloads=True)
        errors=launch_page(page,browser)
        page.locator("#boardSize").select_option("9")
        page.locator("#blankGameButton").click()
        page.locator("#playMode").select_option("record")
        page.locator("#startGame").click()
        page.wait_for_timeout(100)
        click_intersection(page,4,4)
        assert "Black played E5" in page.locator("#gameStatus").inner_text()
        click_intersection(page,3,3)
        assert "White played D6" in page.locator("#gameStatus").inner_text()
        page.locator("#undoGameMove").click()
        assert page.locator("#gameNodeSelect option").count()==3
        click_intersection(page,5,5)
        assert page.locator("#gameNodeSelect option").count()==4
        opts=page.locator("#gameNodeSelect option").all_text_contents()
        assert any("variation 1/2" in x for x in opts),opts
        assert any("variation 2/2" in x for x in opts),opts
        with page.expect_download() as info: page.locator("#downloadGameSgf").click()
        sgf=Path(info.value.path()).read_text(encoding="utf-8")
        assert "(;W[dd])(;W[ff])" in sgf,sgf
        file=tmp_path/"branches.sgf";file.write_text(sgf,encoding="utf-8")
        page.locator("#sgfFile").set_input_files(str(file))
        page.wait_for_function("document.querySelector('#gameNodeSelect').options.length===4")
        assert "imported SGF variation tree" in page.locator("#boardTitle").inner_text()
        value=page.locator("#gameNodeSelect option").evaluate_all("xs => xs.find(x => x.textContent.includes('variation 1/2')).value")
        page.locator("#gameNodeSelect").select_option(value)
        assert "Black to play" in page.locator("#boardInstruction").inner_text()
        assert not page.locator("#checkEngines").count()
        assert not page.locator("#localEngine").count()
        assert not errors,errors
        browser.close()
