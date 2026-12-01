<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# GO IRIS — Physical-board recognition

This directory contains the browser interface for recognizing Go positions from photographs and live camera captures. It can correct the detected board, maintain SGF game records, and connect physical-board play to Browser KataGo. Recognition runs in the browser on the visitor's device; photographs are not uploaded to a project inference server.

## Main capabilities

- Detect the grid and classify stones on 9×9, 13×13 and 19×19 boards.
- Load a photograph or capture a new one from a camera.
- Automatically fit the board outline and perspective-aware grid; use manual curved-grid calibration when needed.
- Correct individual intersections and inspect rectified images, diagnostics and debug views before accepting a position.
- Adjust exposure compensation and target white balance, including during an active physical-board session.
- Record physical games, preserve SGF branches and review positions.
- Use Browser KataGo locally for analysis and play; optionally use the rank/era-conditioned Human SL move policy.
- Connect to a live OGS game through the visitor's own OAuth authorization (optional).

## Local recognition assets

The repository includes the four trained ONNX models and their manifest under `models/`, along with the ONNX Runtime Web files used by the application under `vendor/onnxruntime-web/`. The default configuration loads these local files; no inference CDN or hosted model service is needed.

The compiled Browser KataGo worker and WebAssembly engine are generated separately and are not stored in Git. From the repository root, build them before using KataGo play or analysis:

```bash
./tools/setup_browser_katago.sh
```

The setup script installs or activates the pinned Emscripten SDK, downloads and verifies the required networks, builds the threaded engine, and installs matching assets under both `site-browser/engine/` and `site-play/engine/`. Network and engine license/provenance files are installed alongside those generated assets. Do not deploy a partially generated engine directory.

## Run locally

From the repository root, start the recognition-only server:

```bash
python3 tools/serve_browser_site.py --port 8765
```

Open <http://127.0.0.1:8765/>. The camera requires HTTPS or `localhost`. The local server supplies the cross-origin isolation headers required by threaded WebAssembly. For the main Play interface with the embedded recognizer, run `python3 tools/serve_play_site.py --port 8766` and open <http://127.0.0.1:8766/>.

## Static hosting

Deploy the complete `site-browser/` directory, including `models/`, `vendor/onnxruntime-web/`, and the generated `engine/` directory. Keep the relative paths unchanged. The host must return these headers for the page and its same-origin scripts, workers, WASM and model assets:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: same-origin
X-Content-Type-Options: nosniff
```

The included `_headers` file works on compatible static hosts. Other hosts need equivalent response-header rules. Serve `.wasm` as `application/wasm` and `.js`/`.mjs` with a JavaScript MIME type. Do not use `file://`.

For a combined Play deployment, keep `site-play/` and `site-browser/` together under the same origin and deploy the generated engine assets in both. The Play interface also uses the same-origin model-download relay in `tools/serve_play_site.py`; a static file host needs an equivalent endpoint for first-time downloads of optional KataGo networks. GitHub Pages does not provide the required COOP/COEP headers or relay by default.

## OGS setup

Register a public OAuth application with Authorization Code + PKCE and the required read/write scopes. Set its public client ID in `config.js` or enter it in the interface. The redirect URI must exactly match the deployed page URL, including its path. The website does not collect an OGS password or client secret. OGS is optional and remains authoritative for connected live games.

## Image preprocessing

Exposure compensation applies to imported photographs and camera captures before grid and stone inference. It defaults to −0.2 EV and accepts −4.0 to +2.0 EV in 0.1-EV steps. This changes the decoded image, not the camera sensor exposure. Partly clipped channels may be estimated from unclipped channels and neighboring pixels; detail clipped in all channels cannot be recovered exactly.

The target white-balance setting accepts 3500–7000 K; enter 0 to disable correction. The browser samples board-surface patches after rectification and applies bounded, exposure-neutral RGB gains in linear-light sRGB before the state-model RGB/LAB conversion. This is an adaptive board-surface correction, not a calibrated measurement of the illumination. The correction limits the strongest-to-weakest channel gain ratio to 1.35 and fades in deep shadows to avoid over-correcting naturally red/orange wood and low-signal pixels.

Browser image preprocessing uses explicit area downsampling and cubic upsampling, Python-style round-to-even letterbox sizing, and OpenCV-like 1/32-pixel map quantization for fitted-grid rectification. ROI blur is applied to the original-resolution photograph before letterboxing. This is a close JavaScript implementation of the Python/OpenCV path, not a claim of bit-identical output: browser image decoding and CSS blur can still differ from OpenCV's internal arithmetic.

## Verification

From the repository root:

```bash
python3 tools/verify_browser_katago.py --site site-browser
node site-browser/tests/test_browser_katago.mjs
node site-browser/tests/test_online_providers.mjs
node site-browser/tests/test_game_tree.mjs
```

A source test does not prove that every browser can initialize pthreads. After building and deploying, verify a real threaded search in Firefox and Chromium, check the browser console for worker errors, and confirm the engine manifest and hashes.

## License

Original GO IRIS browser code and documentation are Copyright (C) 2026 Svetlin Tassev and licensed under GPL-3.0-or-later. ONNX Runtime Web and other third-party components retain their own licenses. See `LICENSE`, `COPYRIGHT.md` and `THIRD-PARTY-NOTICES.md`.
