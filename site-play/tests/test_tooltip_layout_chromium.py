#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Chromium checks for portal tooltips and move-tree sizing/hover behavior."""
from __future__ import annotations

from pathlib import Path
import os
import shutil

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
CSS = (ROOT / "site-play" / "styles.css").read_text(encoding="utf-8")
APP = (ROOT / "site-play" / "app.mjs").read_text(encoding="utf-8")
START = APP.index("let activeTooltipWrapper = null;")
END_MARKER = "installInfoTooltipPositioning();"
END = APP.index(END_MARKER, START) + len(END_MARKER)
TOOLTIP_JS = APP[START:END]
SCROLL_START = APP.index("function scrollMoveTreeToNode(nodeId) {")
SCROLL_END = APP.index("\nfunction applySettingsToMeta()", SCROLL_START)
SCROLL_JS = APP[SCROLL_START:SCROLL_END]

HTML = """<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body>
  <main class="side-panel" style="width:100%;max-width:390px;position:relative">
    <section class="panel" id="analysisPanel" style="height:390px;position:relative">
      <div class="section-heading"><h2>Analysis</h2></div>
      <div class="analysis-actions">
        <button id="analyzeLast" title="Analyze the whole board position after the currently selected move. This evaluates the selected position; it does not play a move or change the game tree.">Analyze last move</button>
        <button id="analyzeAll" title="Evaluate all saved positions on the currently selected variation. The graph displays the selected branch only.">Analyze all moves</button>
      </div>
      <div class="analysis-area-actions">
        <button id="cancelArea" title="Turn area selection off and clear the selected rectangle.">Cancel area</button>
        <button id="analyzeArea" title="Analyze this position with the first candidate restricted to empty intersections inside the red area; later replies may leave it.">Analyze area</button>
      </div>
      <div class="bottom-zone" style="height:270px;display:flex;align-items:flex-end">
        <button id="area" title="Select a rectangular area on the board. Drag a border to resize it, or start away from the border to draw a new area. The outline falls halfway between intersections so stones and empty points are clear.">Select area</button>
      </div>
    </section>
    <section class="panel" id="treePanel">
      <div class="section-heading"><h2>Move tree</h2><span class="info-help"><button class="info-icon" id="treeInfo" type="button" aria-describedby="treeInfoText">i</button><span class="info-tooltip" id="treeInfoText" role="tooltip">Click a numbered stone to review the board after that move. The main continuation stays straight; alternative lines branch downward.</span></span></div>
      <div id="variationTree" class="variation-tree" style="height:180px;max-height:180px;overflow-y:hidden">
        <div class="tree-canvas" style="position:relative;width:1200px;height:1100px">
          <button id="treeStone" class="tree-stone black-stone" data-node-id="move-3" style="position:absolute;left:54px;top:1030px" title="Move 3: Black D4. Click to review this position.">3</button>
          <button id="treeStoneFar" class="tree-stone white-stone" data-node-id="move-38" style="position:absolute;left:900px;top:1030px">38</button>
        </div>
      </div>
      <button id="distractionToggle" class="quiet-button" type="button">Distraction-free</button>
      <div id="dynamicTree" class="variation-tree"><div class="tree-canvas" style="position:relative;width:300px;height:83.5px"></div></div>
    </section>
  </main>
</body></html>"""


def main() -> None:
    with sync_playwright() as playwright:
        executable = os.environ.get("GBF_CHROMIUM_EXECUTABLE") or shutil.which("chromium") or shutil.which("chromium-browser")
        options = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
        if executable:
            options["executable_path"] = executable
        browser = playwright.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 420, "height": 420})
        page.set_content(HTML)
        page.add_style_tag(content=CSS)
        page.add_script_tag(content=TOOLTIP_JS)
        page.add_script_tag(content="const ui = { variationTree: document.querySelector('#variationTree') };\n" + SCROLL_JS)

        gaps = page.evaluate("""() => ({
          analysis:getComputedStyle(document.querySelector('#analysisPanel .section-heading')).marginBottom,
          tree:getComputedStyle(document.querySelector('#treePanel .section-heading')).marginBottom
        })""")
        assert gaps == {"analysis": "7px", "tree": "7px"}, gaps
        tree_area = page.locator("#variationTree")
        assert tree_area.evaluate("e => getComputedStyle(e).minHeight") == "83.5px"
        assert tree_area.evaluate("e => getComputedStyle(e).overflowY") == "hidden"
        assert tree_area.evaluate("e => getComputedStyle(e).maxHeight") == "none"
        dynamic_tree = page.locator("#dynamicTree")
        initial_dynamic_height = dynamic_tree.evaluate("e => e.getBoundingClientRect().height")
        assert 84 <= initial_dynamic_height <= 88, initial_dynamic_height
        dynamic_tree.locator(".tree-canvas").evaluate("e => e.style.height = '185px'")
        grown_dynamic_height = dynamic_tree.evaluate("e => e.getBoundingClientRect().height")
        assert grown_dynamic_height > initial_dynamic_height and grown_dynamic_height >= 185, (initial_dynamic_height, grown_dynamic_height)
        assert dynamic_tree.evaluate("e => getComputedStyle(e).maxHeight") == "none"

        # The dark-green distraction-free control must not pick up the generic
        # pale button hover color.
        distraction = page.locator("#distractionToggle")
        base_colors = distraction.evaluate("e => ({background:getComputedStyle(e).backgroundColor,border:getComputedStyle(e).borderTopColor,color:getComputedStyle(e).color})")
        distraction.hover()
        hover_colors = distraction.evaluate("e => ({background:getComputedStyle(e).backgroundColor,border:getComputedStyle(e).borderTopColor,color:getComputedStyle(e).color})")
        assert hover_colors == base_colors, {"base": base_colors, "hover": hover_colors}
        page.mouse.move(2, 2)

        # Action help is a single fixed portal, not a nested element. It wins
        # over the neighboring Select area / Cancel area buttons and has no
        # vertical scrollbar even when the source text is long.
        page.locator("#analyzeLast").hover()
        portal = page.locator("#gbfSharedInfoTooltip")
        portal.wait_for(state="visible")
        rect = portal.bounding_box()
        assert rect is not None and rect["x"] >= 8 and rect["x"] + rect["width"] <= 412, rect
        assert rect["y"] >= 8 and rect["y"] + rect["height"] <= 412, rect
        metrics = portal.evaluate("e => ({position:getComputedStyle(e).position,z:getComputedStyle(e).zIndex,overflow:getComputedStyle(e).overflow,maxHeight:getComputedStyle(e).maxHeight,scrollHeight:e.scrollHeight,clientHeight:e.clientHeight,text:e.textContent})")
        assert metrics["position"] == "fixed" and int(metrics["z"]) >= 2147483000, metrics
        assert metrics["overflow"] == "visible" and metrics["maxHeight"] == "none", metrics
        assert metrics["scrollHeight"] <= metrics["clientHeight"] + 1, metrics
        assert "Analyze the whole board" in metrics["text"]
        page.mouse.move(2, 2)
        page.locator("#analyzeAll").hover()
        assert "all saved positions" in portal.text_content()
        page.mouse.move(2, 2)
        page.locator("#analyzeArea").hover()
        assert "first candidate restricted" in portal.text_content()
        assert int(portal.evaluate("e => getComputedStyle(e).zIndex")) > 2_000_000_000

        # Existing i-icon bubbles use the same body-level portal.
        page.mouse.move(2, 2)
        page.locator("#treeInfo").hover()
        assert "Click a numbered stone" in portal.text_content()
        assert portal.evaluate("e => e.parentElement === document.body")

        # Force a stone near the bottom of a scroll container. Its hover
        # explanation must appear above the stone and inside the viewport,
        # despite the ancestor's overflow clipping.
        page.mouse.move(2, 2)
        tree_area.evaluate("e => e.scrollTop = 900")
        stone = page.locator("#treeStone")
        stone.hover()
        assert "Move 3: Black D4" in portal.text_content()
        stone_box = stone.bounding_box()
        popup_box = portal.bounding_box()
        assert stone_box is not None and popup_box is not None
        assert popup_box["y"] + popup_box["height"] < stone_box["y"] + 1, {"stone": stone_box, "popup": popup_box}
        assert popup_box["x"] >= 8 and popup_box["x"] + popup_box["width"] <= 412, popup_box
        assert popup_box["y"] >= 8 and popup_box["y"] + popup_box["height"] <= 412, popup_box
        assert stone.evaluate("e => getComputedStyle(e).position") == "absolute"
        assert stone.evaluate("e => Math.round(e.getBoundingClientRect().width)") == 19
        assert portal.evaluate("e => getComputedStyle(e).overflow") == "visible"

        # The exact production navigation helper should horizontally center a
        # far-right graph-selected dot, without changing vertical scroll.
        tree_area.evaluate("e => e.scrollLeft = 0")
        before_scroll_top = tree_area.evaluate("e => e.scrollTop")
        page.evaluate("scrollMoveTreeToNode('move-38')")
        page.wait_for_function("""() => {
          const viewport = document.querySelector('#variationTree');
          const stone = document.querySelector('#treeStoneFar');
          const a = viewport.getBoundingClientRect(), b = stone.getBoundingClientRect();
          const center = b.left + b.width / 2;
          return Math.abs(center - (a.left + viewport.clientWidth / 2)) < 3;
        }""")
        selected = page.locator("#treeStoneFar")
        selected_box = selected.bounding_box()
        viewport_box = tree_area.bounding_box()
        assert selected_box is not None and viewport_box is not None
        assert viewport_box["x"] <= selected_box["x"] + selected_box["width"] / 2 <= viewport_box["x"] + tree_area.evaluate("e => e.clientWidth")
        assert tree_area.evaluate("e => e.scrollTop") == before_scroll_top

        page.mouse.move(2, 2)
        assert portal.evaluate("e => e.hidden")
        browser.close()
    print("Chromium portal tooltip, no-scrollbar, move-tree viewport, sizing and panel-spacing checks passed.")


if __name__ == "__main__":
    main()
