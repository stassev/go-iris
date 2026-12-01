#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Chromium smoke test for the five collapsible sidebar sections."""
from __future__ import annotations

from pathlib import Path
import os
import shutil

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "site-play" / "app.mjs").read_text(encoding="utf-8")
CSS = (ROOT / "site-play" / "styles.css").read_text(encoding="utf-8")
PANEL_START = APP.index("function setPanelExpanded(panel, expanded) {")
PANEL_END = APP.index("initializeCollapsibleSidePanels();", PANEL_START) + len("initializeCollapsibleSidePanels();")
PANEL_JS = APP[PANEL_START:PANEL_END]

HTML = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>
<aside class="side-panel" id="sidePanel">
  <section class="panel" id="playersPanel"><div class="section-heading"><h2>Players</h2><span class="info-help">i</span></div><div class="panel-content">Players content</div></section>
  <section class="panel" id="engineSettingsPanel"><div class="engine-settings-heading"><h2>Engine settings</h2><div class="engine-settings-player-tabs">Black · White</div></div><div class="panel-content">Engine content</div></section>
  <section class="panel" id="networksPanel"><div class="section-heading"><h2>Networks</h2><span class="info-help">i</span></div><div class="panel-content">
    <div class="model-row" id="networkModelRow"><div><strong id="networkModelName">KataGo · B40/C768 NBT <span class="model-size">≈800MB</span></strong></div><div class="model-actions"><button id="networkInstalled" class="model-download-button is-installed" type="button" disabled>Installed ✓</button><button id="networkSave" class="model-download-button model-save-button" type="button">Save</button></div></div>
  </div></section>
  <section class="panel" id="analysisPanel"><div class="section-heading"><h2>Analysis</h2><span class="info-help">i</span></div><div class="panel-content">Analysis content</div></section>
  <section class="panel" id="moveTreePanel"><div class="section-heading"><h2>Move tree</h2><span class="info-help">i</span></div><div class="panel-content">Moves</div></section>
</aside>
</body></html>"""


def main() -> None:
    with sync_playwright() as playwright:
        executable = os.environ.get("GBF_CHROMIUM_EXECUTABLE") or shutil.which("chromium") or shutil.which("chromium-browser")
        options = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
        if executable:
            options["executable_path"] = executable
        browser = playwright.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 1180, "height": 820})
        page.set_content(HTML)
        page.add_style_tag(content=CSS)
        page.add_script_tag(content=PANEL_JS)

        panels = page.locator("#sidePanel > .panel")
        assert panels.count() == 5
        assert not page.locator("#playersPanel").evaluate("e => e.classList.contains('is-collapsed')")
        for panel_id in ["engineSettingsPanel", "networksPanel", "analysisPanel", "moveTreePanel"]:
            panel = page.locator(f"#{panel_id}")
            assert panel.evaluate("e => e.classList.contains('is-collapsed')"), panel_id
            toggle = panel.locator(":scope > .panel-heading-row > .panel-collapse-toggle")
            assert toggle.get_attribute("aria-expanded") == "false"
            toggle.click()
            assert toggle.get_attribute("aria-expanded") == "true"
            assert panel.locator(":scope > .panel-content").evaluate("e => getComputedStyle(e).display") != "none"
            toggle.click()
            assert toggle.get_attribute("aria-expanded") == "false"

        # Installed + Save must remain horizontally aligned with the network name.
        network_toggle = page.locator("#networksPanel .panel-collapse-toggle")
        network_toggle.click()
        row = page.locator("#networkModelRow")
        for width in (1180, 360):
            page.set_viewport_size({"width": width, "height": 820})
            layout = row.evaluate("""row => {
              const actions = row.querySelector('.model-actions');
              const name = row.querySelector('#networkModelName').getBoundingClientRect();
              const installed = row.querySelector('#networkInstalled').getBoundingClientRect();
              const save = row.querySelector('#networkSave').getBoundingClientRect();
              const centerY = r => r.top + r.height / 2;
              return {
                display: getComputedStyle(actions).display,
                nameInstalledDelta: Math.abs(centerY(name) - centerY(installed)),
                installedSaveDelta: Math.abs(centerY(installed) - centerY(save)),
                rowWidth: row.getBoundingClientRect().width,
                actionsRight: actions.getBoundingClientRect().right,
              };
            }""")
            assert layout["display"] == "flex", layout
            assert layout["nameInstalledDelta"] < 2, layout
            assert layout["installedSaveDelta"] < 2, layout
            assert layout["actionsRight"] <= row.evaluate("e => e.getBoundingClientRect().right") + 1, layout

        title_layout = page.locator("#playersPanel .panel-heading-row").evaluate(
            "h => ({title:h.querySelector('.panel-title-group h2')?.textContent,info:!!h.querySelector('.panel-title-group .info-help'),right:h.lastElementChild.classList.contains('panel-collapse-toggle')})")
        assert title_layout == {"title": "Players", "info": True, "right": True}, title_layout
        page.set_viewport_size({"width": 360, "height": 740})
        assert page.locator("#playersPanel .panel-collapse-toggle").is_visible()
        browser.close()
    print("Chromium sidebar collapse defaults, independent toggles, info-icon placement and mobile visibility passed.")


if __name__ == "__main__":
    main()
