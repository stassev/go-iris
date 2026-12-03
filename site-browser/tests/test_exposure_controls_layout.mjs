// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
const css = await readFile(new URL("../styles.css", import.meta.url), "utf8");
const row = html.match(/<div class="adjustment-controls"[^>]*>([\s\S]*?)<\/div>/)?.[1] || "";
assert.ok(row.includes('id="whiteBalanceTemperature"'), "white-balance temperature belongs to the adjustment row");
assert.ok(row.includes('id="exposureCompensation"'), "exposure compensation belongs to the same adjustment row");
assert.ok(html.indexOf('id="whiteBalanceTemperature"') < html.indexOf('id="exposureCompensation"'));
assert.match(css, /\.adjustment-controls\s*\{[^}]*display:\s*grid[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/s,
  "the adjustment row reserves two side-by-side columns");
assert.match(css, /\.adjustment-controls input\[type="number"\]\s*\{[^}]*width:\s*100%/s,
  "both numeric fields fit their own column without forcing wrapping");
console.log("Exposure and white-balance controls share one two-column row.");
