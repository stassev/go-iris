#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Browser-level CSS/layout test for distraction-free viewport fitting.

This test uses page.set_content() and the production Play stylesheet; it does
not need the Python Play server or KataGo assets. Install Playwright and
Chromium, then run this file directly.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
CSS = (ROOT / "site-play" / "styles.css").read_text(encoding="utf-8")
HTML = f"""<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head>
<body class="distraction-free">
  <main id="main">
    <section id="physicalSessionPanel" class="physical-session-panel" hidden>
      <div class="physical-session-heading"><div><h2>Physical board</h2><p>Ready for the next move.</p></div></div>
      <div class="physical-session-actions"><button>Capture next move</button><button>Enable microphone</button></div>
    </section>
    <div class="layout">
      <section class="board-panel panel" id="boardPanel">
        <div class="board-top">Position</div><div class="clocks">Clocks</div>
        <div id="boardStage" class="board-stage">
          <button class="hold-pass-handle hold-pass-left" type="button"></button>
          <canvas id="board" width="900" height="900"></canvas>
          <button class="hold-pass-handle hold-pass-right" type="button"></button>
        </div>
        <div class="captures">Captures</div><div class="board-actions">Actions</div><p class="status">Status</p>
      </section>
    </div>
  </main>
<script>
(() => {{
  function syncFit() {{
    const root = document.documentElement;
    if (document.body.classList.contains('distraction-free')) {{
      const viewport = window.visualViewport;
      const width = Number(viewport?.width) || window.innerWidth || root.clientWidth;
      const height = Number(viewport?.height) || window.innerHeight || root.clientHeight;
      const panel = document.querySelector('#physicalSessionPanel');
      let topInset = 0;
      if (panel && !panel.hidden) {{
        const rect = panel.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) topInset = Math.ceil(Math.max(0, rect.bottom) + 8);
      }}
      const frameSize = Math.max(0, Math.floor(Math.min(width - 16, height - topInset - 16)));
      root.style.setProperty('--df-frame-size', `${{frameSize}}px`);
      root.style.setProperty('--df-top-inset', `${{topInset}}px`);
    }} else {{
      root.style.removeProperty('--df-frame-size');
      root.style.removeProperty('--df-top-inset');
    }}
    syncCanvasSquare();
  }}
  function syncCanvasSquare() {{
    const board = document.querySelector('#board');
    if (!document.body.classList.contains('distraction-free')) {{
      board.style.removeProperty('--df-board-size');
      return;
    }}
    const stage = document.querySelector('#boardStage').getBoundingClientRect();
    const leftGutter = document.querySelector('.hold-pass-left').getBoundingClientRect().width;
    const rightGutter = document.querySelector('.hold-pass-right').getBoundingClientRect().width;
    const availableWidth = Math.max(0, stage.width - leftGutter - rightGutter);
    const squareSize = Math.max(0, Math.floor(Math.min(availableWidth, stage.height)));
    board.style.setProperty('--df-board-size', squareSize + 'px');
  }}
  window.__syncFit = syncFit;
  window.__syncCanvasSquare = syncCanvasSquare;
  window.addEventListener('resize', syncFit, {{passive:true}});
  window.addEventListener('orientationchange', syncFit, {{passive:true}});
  document.addEventListener('fullscreenchange', syncFit);
  window.visualViewport?.addEventListener('resize', syncFit, {{passive:true}});
  if (typeof ResizeObserver !== 'undefined') {{
    const observer = new ResizeObserver(syncFit);
    observer.observe(document.querySelector('#boardStage'));
    observer.observe(document.querySelector('#physicalSessionPanel'));
  }}
  syncFit();
}})();
</script>
</body></html>"""


def snapshot(page):
    return page.evaluate("""() => {
      const rect = selector => {
        const r = document.querySelector(selector).getBoundingClientRect();
        return {left:r.left,top:r.top,right:r.right,bottom:r.bottom,width:r.width,height:r.height};
      };
      return {viewport:{width:innerWidth,height:innerHeight},frame:rect('#boardPanel'),stage:rect('#boardStage'),board:rect('#board'),leftHandle:rect('.hold-pass-left'),rightHandle:rect('.hold-pass-right'),physical:rect('#physicalSessionPanel')};
    }""")


def assert_even_inset(page, coordinates_on: bool) -> None:
    result = page.evaluate("""coordinatesOn => {
      const canvas = document.querySelector('#board');
      const rect = canvas.getBoundingClientRect();
      const style = getComputedStyle(canvas);
      const horizontalBorder = parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth);
      const verticalBorder = parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth);
      const contentWidth = rect.width - horizontalBorder;
      const contentHeight = rect.height - verticalBorder;
      const ratio = coordinatesOn ? 0.08 : 0.055;
      return {
        width: rect.width, height: rect.height,
        contentWidth, contentHeight,
        padX: ratio * contentWidth, padY: ratio * contentHeight
      };
    }""", coordinates_on)
    assert abs(result["width"] - result["height"]) < 1.5, result
    assert abs(result["contentWidth"] - result["contentHeight"]) < 1.5, result
    assert abs(result["padX"] - result["padY"]) < 0.1, {
        "coordinates_on": coordinates_on,
        "actual_orange_grid_insets": result,
    }


def assert_fit(page, width: int, height: int, *, physical_panel: bool = False,
               coordinates_on: bool = False) -> None:
    page.wait_for_function("""() => {
      const frame = document.querySelector('#boardPanel').getBoundingClientRect();
      return frame.width > 0 && frame.height > 0 && Math.abs(frame.width-frame.height) < 1.5;
    }""")
    result = snapshot(page)
    frame, board, physical = result["frame"], result["board"], result["physical"]
    assert abs(frame["width"] - frame["height"]) < 1.5, result
    assert frame["left"] >= -1 and frame["top"] >= -1, result
    assert frame["right"] <= width + 1 and frame["bottom"] <= height + 1, result
    assert abs(board["width"] - board["height"]) < 1.5, result
    assert board["left"] >= frame["left"] and board["right"] <= frame["right"], result
    assert board["top"] >= frame["top"] and board["bottom"] <= frame["bottom"], result
    assert_even_inset(page, coordinates_on)
    left_handle, right_handle = result["leftHandle"], result["rightHandle"]
    # The handles flank the board; they must never cover its orange content.
    assert left_handle["right"] <= board["left"] + 1, result
    assert board["right"] <= right_handle["left"] + 1, result
    assert abs(left_handle["width"] - right_handle["width"]) < 0.1, result
    gutter = left_handle["width"]
    # The square canvas leaves the same measured clearance on all four sides.
    inner_top = board["top"] - frame["top"] - 5
    inner_bottom = frame["bottom"] - board["bottom"] - 5
    inner_left = board["left"] - frame["left"] - 5
    inner_right = frame["right"] - board["right"] - 5
    for gap in (inner_top, inner_bottom, inner_left, inner_right):
        assert abs(gap - gutter) < 1.5, {"gap":gap,"gutter":gutter,"snapshot":result}
    if physical_panel:
        assert frame["top"] >= physical["bottom"], result
    print(f"  {width}×{height}" + (" with physical-session inset" if physical_panel else "") +
          f": frame {frame['width']:.0f}px, board {board['width']:.0f}px, visible inner gap "
          f"{inner_top:.0f}px, coordinates {'on' if coordinates_on else 'off'} — square")


def assert_normal_fit(page, width: int, height: int, board_size: int,
                      coordinates_on: bool = False) -> None:
    page.evaluate("window.__syncFit()")
    page.locator("#board").evaluate("(el, size) => el.dataset.boardSize = String(size)", board_size)
    result = page.evaluate("""() => {
      const r = document.querySelector('#board').getBoundingClientRect();
      return {width:r.width,height:r.height,top:r.top,bottom:r.bottom,limit:Math.min(innerWidth,innerHeight)-24};
    }""")
    assert abs(result["width"] - result["height"]) < 1.5, result
    assert result["width"] <= result["limit"] + 1, result
    assert_even_inset(page, coordinates_on)
    # Center the board in the actually visible window by scrolling the page.
    page.evaluate("""() => {
      const r = document.querySelector('#board').getBoundingClientRect();
      window.scrollTo(0, window.scrollY + r.top - (innerHeight-r.height)/2);
    }""")
    centered = page.locator("#board").bounding_box()
    assert centered is not None
    assert centered["y"] >= 10, {"before":result,"after":centered}
    assert centered["y"] + centered["height"] <= height - 10, {"before":result,"after":centered}
    print(f"  {width}×{height}, {board_size}×{board_size}, coordinates "
          f"{'on' if coordinates_on else 'off'}: board {result['width']:.0f}px, "
          f"viewport limit {result['limit']:.0f}px — square and centered")


def main() -> None:
    executable = os.environ.get("GBF_CHROMIUM_EXECUTABLE") or shutil.which("chromium") or shutil.which("chromium-browser")
    launch = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
    if executable:
        launch["executable_path"] = executable
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**launch)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_content(HTML)
        for width, height in ((1440, 1000), (1600, 700), (700, 1200), (360, 740), (1440, 560)):
            page.set_viewport_size({"width": width, "height": height})
            for coordinates_on in (False, True):
                page.evaluate("window.__syncFit()")
                assert_fit(page, width, height, coordinates_on=coordinates_on)

        # Deliberately give the board stage a rectangular box. The renderer
        # must size the canvas from the smaller axis, not stretch it.
        page.set_viewport_size({"width": 1440, "height": 1000})
        for stage_width, stage_height in ((700, 420), (420, 700)):
            page.locator("#boardStage").evaluate(
                "(el, size) => { el.style.width = size.width + 'px'; el.style.height = size.height + 'px'; }",
                {"width": stage_width, "height": stage_height},
            )
            page.evaluate("window.__syncFit()")
            for coordinates_on in (False, True):
                result = page.evaluate("""coordinatesOn => {
                  const canvas = document.querySelector('#board').getBoundingClientRect();
                  const left = document.querySelector('.hold-pass-left').getBoundingClientRect();
                  const right = document.querySelector('.hold-pass-right').getBoundingClientRect();
                  const stage = document.querySelector('#boardStage').getBoundingClientRect();
                  return {
                    width: canvas.width, height: canvas.height,
                    leftGutter: left.width, rightGutter: right.width,
                    leftOverlap: left.right > canvas.left + 1,
                    rightOverlap: right.left < canvas.right - 1,
                    padRatio: coordinatesOn ? 0.08 : 0.055
                  };
                }""", coordinates_on)
                expected = min(stage_width - result["leftGutter"] - result["rightGutter"], stage_height)
                assert abs(result["width"] - result["height"]) < 1.5, result
                assert abs(result["width"] - expected) < 1.5, result
                assert not result["leftOverlap"] and not result["rightOverlap"], {
                    "stage": (stage_width, stage_height), "result": result
                }
                assert abs(result["leftGutter"] - result["rightGutter"]) < 0.1, result
                assert_even_inset(page, coordinates_on)
        page.locator("#boardStage").evaluate(
            "el => { el.style.removeProperty('width'); el.style.removeProperty('height'); }"
        )
        page.evaluate("window.__syncFit()")

        # Normal mode: the board is never larger than the smaller visible
        # viewport dimension, and can be scrolled into view without clipping.
        page.locator("body").evaluate("element => element.classList.remove('distraction-free')")
        page.locator("#physicalSessionPanel").evaluate("element => element.hidden = true")
        for width, height in ((1440, 1000), (1600, 700), (1366, 768), (700, 1200), (360, 740), (1440, 560)):
            page.set_viewport_size({"width": width, "height": height})
            for board_size in (9, 13, 19):
                for coordinates_on in (False, True):
                    assert_normal_fit(page, width, height, board_size, coordinates_on)

        page.locator("body").evaluate("element => element.classList.add('distraction-free')")
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.locator("#physicalSessionPanel").evaluate("element => element.hidden = false")
        for coordinates_on in (False, True):
            page.evaluate("window.__syncFit()")
            assert_fit(page, 1440, 1000, physical_panel=True, coordinates_on=coordinates_on)
        browser.close()
    print("Chromium distraction-free viewport fit tests passed.")


if __name__ == "__main__":
    main()
