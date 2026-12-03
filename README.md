<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# GO IRIS

**G**o **O**ffline **I**mage **R**ecognition & **I**ntelligence **S**ystem

**Author:** Svetlin Tassev

GO IRIS is a browser-based application for playing and studying Go (also known as baduk or weiqi). It combines a digital Go board, KataGo, the Human SL move policy, SGF game records and analysis, and image recognition for physical Go boards.

You can use it to play a game, study a position, review an SGF game, or continue a game on a real board without entering every move by hand. Positions can be entered on the digital board, imported from an SGF file, or read from a photograph or live camera. The analysis tools let you examine candidate moves, follow variations, and review KataGo's estimates of win probability, score and territory. These are engine estimates, not explanations of why a move is good, but they can be useful when reviewing a game or comparing ideas.

The application supports 9×9, 13×13 and 19×19 boards; Japanese, Chinese and AGA rules; play against KataGo or Human SL; and engine-versus-engine games. It is intended for both playing Go and using an engine-assisted board to study the game.

Image recognition and Go engine search run in the browser on the user's device. Photographs are not uploaded to a project inference server. This repository includes four trained PyTorch checkpoints, four browser ONNX models, the local ONNX Runtime Web files, and their licensing notices. The compiled Browser KataGo engine is generated separately by `tools/setup_browser_katago.sh`. Once those engine assets are installed, image recognition and local engine inference do not depend on a hosted AI service. Browser speech recognition is separate and may use an online service depending on the browser and selected mode.

## Main capabilities

### Play and study Go

- Play on 9×9, 13×13 and 19×19 boards, with Japanese territory, Chinese area, AGA territory and AGA area rules.
- Play against KataGo, use the rank/era-conditioned Human SL move policy, or run engine-versus-engine games.
- Set handicap stones, clocks, captures, pass handling, board setup and editing.
- Configure player search visits, time and threads separately from analysis settings.
- Import and export SGF; keep game variations in a move tree and review earlier positions.
- Analyze a position or a game with KataGo. Review candidate moves, win-probability and score estimates, and ownership/territory estimates.

### Use a physical Go board

- Load a board photograph or capture one with a camera.
- Detect the board grid and classify stones for 9×9, 13×13 and 19×19 positions.
- Adjust the board outline and grid, correct individual intersections, and inspect rectified images and recognition diagnostics before accepting a position.
- Record a game played on a physical board or play against an engine while using the real board.
- Adjust exposure compensation and the target white balance during a physical-board session.
- On later physical turns, compare the neural recognition result with the original Go-Board-Fellow Lab/k-means classifier when the detected position needs a fallback. Choose which result to use and correct it manually; recognition does not silently change the SGF game tree.

### Train the image-recognition models

The repository includes the training code as well as the browser inference code. The pipeline generates synthetic Go-board images with Blender, prepares camera-degraded training data, trains three board-size-specific stone classifiers and a shared grid detector, validates the checkpoints, and exports the models to ONNX for browser use.

- [Training guide](training/README.md) — requirements, the end-to-end training command, resuming a run, installing checkpoints and exporting browser models.
- [End-to-end pipeline](training/END_TO_END_PIPELINE.md) — details of the synthetic data, camera/ISP preparation, grid and stone models, production-ROI audit and training stages.

## Run locally

The application is designed to run locally or to be self-hosted. After building or downloading the required assets, start the unified server from the repository root:

```bash
./install.sh
source .venv/bin/activate
./tools/setup_browser_katago.sh
python3 tools/serve_play_site.py --port 8766
```

Open <http://127.0.0.1:8766/>. The compiled engine assets must be present under both `site-browser/engine/` and `site-play/engine/`; `tools/setup_browser_katago.sh` builds and installs them. The ONNX models and ONNX Runtime Web are already in the repository. The server supplies the headers and model-download relay used by the browser application.

## Repository layout

| Path | Purpose |
|---|---|
| `site-play/` | Main Go play, review, SGF and analysis interface |
| `site-browser/` | Photo recognition and physical-board capture interface |
| `training/` | Blender data generation, dataset preparation, training and model export |
| `training/README.md` | Guide to training your own image-recognition models |
| `training/END_TO_END_PIPELINE.md` | Detailed description of the training pipeline |
| `go_vision/` | Stone-state classifier implementation |
| `grid_vision_19_34_3/` | Grid-detector model, data contract and inference |
| `models/` | Local PyTorch checkpoints used for inference and ONNX export |
| `tools/` | Checkpoint utilities, browser-model export, Browser KataGo build and local servers |
| `tests/`, `site-play/tests/`, `site-browser/tests/`, `tools/tests/` | Regression and integration tests |

Generated datasets and training runs are not included. This repository does include the four trained PyTorch checkpoints under `models/`, the four ONNX exports and manifest under `site-browser/models/`, and the ONNX Runtime Web files under `site-browser/vendor/onnxruntime-web/`. The compiled Browser KataGo engine and downloaded network assets are generated separately by `tools/setup_browser_katago.sh`; the generated `engine/` directories are ignored by Git.

## Requirements

For the Python tools and training pipeline:

- Python 3.10 or newer.
- CPU-capable PyTorch; `install.sh` installs the CPU-only build.
- Blender on `PATH` for synthetic-board rendering.
- Sufficient disk space for the generated image corpus, caches, checkpoints and run outputs.

For Browser KataGo compilation:

- Git, Node.js/npm, CMake, Ninja, a C/C++ toolchain and Eigen.
- The setup script installs or activates the pinned Emscripten SDK and downloads the pinned engine source and required networks.

On Manjaro/Arch, a common starting point is:

```bash
sudo pacman -S --needed git python nodejs blender eigen base-devel cmake ninja
```

Package names may differ on other distributions. Browser use requires a modern browser and a secure context (`localhost` or HTTPS). Threaded KataGo requires `SharedArrayBuffer`, `crossOriginIsolated === true`, and the response headers described under [hosting](#hosting-and-deployment).

## Set up the Python environment

From the repository root:

```bash
./install.sh
source .venv/bin/activate
python --version
blender --version
```

The installer creates `.venv`, installs the Python requirements and CPU-only PyTorch, and installs the GUI-enabled OpenCV package used by the ROI tools. It does not install Blender itself.

## Train the photo-recognition models

Training is an explicit, resource-intensive step. Run it only when you intend to generate or retrain the models. The end-to-end launcher is:

```bash
./training/run_19_34_3.sh
```

The default recipe generates an ordinary corpus and an independent challenge corpus, prepares the camera/ISP-degraded images, trains the 9×9, 13×13 and 19×19 stone-state classifiers, and trains the shared 19.34.3 grid detector. The default training budget is 100 epochs per network. Blender is used only when compatible raw renders cannot be reused.

**Keep the `data/` and `runs/` experiment directories between invocations.** The pipeline validates and reuses compatible generated assets and completed checkpoints; it can resume interrupted work. Do not delete those directories to “clean up” between runs. For the exact dataset recipe, resume behavior, environment variables and optional diagnostics, see [`training/README.md`](training/README.md) and [`training/END_TO_END_PIPELINE.md`](training/END_TO_END_PIPELINE.md).

When training finishes, inspect the active checkpoint paths:

```bash
python tools/show_training_paths.py
```

Install the four checkpoints in the order state-9, state-13, state-19, grid-19.34.3:

```bash
./tools/install_checkpoints.sh \
  "$(python tools/show_training_paths.py --key state_9_checkpoint)" \
  "$(python tools/show_training_paths.py --key state_13_checkpoint)" \
  "$(python tools/show_training_paths.py --key state_19_checkpoint)" \
  "$(python tools/show_training_paths.py --key grid_checkpoint)"
python tools/verify_checkpoints.py
```

This places the checkpoints under `models/`. You can also pass four explicit checkpoint paths to `install_checkpoints.sh` in the same order.

## Rebuild the browser photo-recognition models

The current trained checkpoints and matching ONNX exports are included in this repository. Run this step only after retraining the models or intentionally regenerating the browser exports. Install the additional export dependencies into the active Python environment:

```bash
python -m pip install -r requirements-browser-export.txt
PYTHON="$PWD/.venv/bin/python" ./tools/build_browser_models.sh
```

The exporter validates the PyTorch checkpoints, exports the shared grid detector and three state classifiers to ONNX, validates the graphs and compares ONNX Runtime results with the source PyTorch models. It writes the browser artifacts under `site-browser/models/`, including `manifest.json` and the applicable license notices. The checked-in ONNX files are the current browser models; rebuild them only when you replace the trained checkpoints.

## Build Browser KataGo

Build the JavaScript/WebAssembly engine and its standard and Human SL network assets:

```bash
./tools/setup_browser_katago.sh
```

The setup script installs or activates the pinned Emscripten SDK, retrieves the pinned Browser KataGo source and required networks, applies the required worker/ownership/threading patches, compiles the engine, runs native and browser-facing checks, verifies the asset manifest, and installs matching runtime assets for both `site-browser/` and `site-play/`.

Downloads support retries and resuming partial transfers. For slower connections, increase the retry and timeout budgets:

```bash
KATAGO_MODEL_TIMEOUT=240 KATAGO_MODEL_RETRIES=8 \
KATAGO_HUMAN_MODEL_TIMEOUT=240 KATAGO_HUMAN_MODEL_RETRIES=8 \
./tools/setup_browser_katago.sh
```

The ONNX model export and KataGo build are independent. The ONNX recognition models and ONNX Runtime Web files are included in this repository. The compiled Browser KataGo engine is generated separately and is required for local engine play and analysis.

## Refresh the vendored ONNX Runtime Web files

The browser is configured to load the checked-in ONNX Runtime Web files from `site-browser/vendor/onnxruntime-web/`; it does not need a runtime CDN. To refresh the pinned package on a machine with Internet access, run:

```bash
./tools/vendor_onnxruntime_web.sh
```

The script downloads the pinned `onnxruntime-web@1.31.1` package, copies only the JavaScript and threaded JSEP WASM files used by this application, preserves the upstream MIT license, verifies the required files, and configures `site-browser/config.js` to use the local copy. Publish the complete `site-browser/` directory, including `vendor/onnxruntime-web/` and `models/`.

The local `wasmBaseUrl` may remain the relative value `vendor/onnxruntime-web/`. The application resolves that prefix against `document.baseURI` and passes an absolute URL to ONNX Runtime Web. This is required because ONNX Runtime dynamically imports its WASM companion `.mjs` module; a relative bare module specifier is rejected by browsers before an HTTP request is made. The unified Python server serves `.mjs` as JavaScript and `.wasm` as `application/wasm`.

Keep the package's upstream `LICENSE` in the published vendor directory. ONNX Runtime Web is MIT-licensed; see `site-browser/vendor/onnxruntime-web/LICENSE` and `THIRD-PARTY-NOTICES.md`. The runtime and models execute locally. No hosted image-inference API is involved.

## Run locally

The ONNX recognition models and ONNX Runtime Web are already included. After building the Browser KataGo runtime, run the same-origin server from the repository root:

```bash
python3 tools/serve_play_site.py --port 8766
```

Open <http://127.0.0.1:8766/>. The root redirects to the Play interface. The photo-recognition page is also available directly at <http://127.0.0.1:8766/site-browser/>. Do not open either page through `file://`.

On Linux Chromium builds that return no transcript from their local SODA engine, launch the Play page with the included workaround:

```bash
./tools/launch_chromium_speech.sh
```

For a published site, pass its URL: `./tools/launch_chromium_speech.sh https://your-host.example/`. The launcher uses a dedicated persistent Chromium profile and `--disable-features=OnDeviceWebSpeech`. It cannot be invoked automatically by the website: ordinary web pages cannot change Chromium command-line feature flags. The profile is separate from your regular Chromium profile, so its cookies, permissions and site-local saved data are separate too. This workaround selects online speech recognition and sends microphone audio to Google's recognition service. See [the Web Speech API processing-mode documentation](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition/processLocally).

The server provides the COOP/COEP headers needed by threaded WebAssembly and serves the model-download relay used by the Networks panel. The camera requires `localhost` or HTTPS. For recognition-only debugging, `python3 tools/serve_browser_site.py --port 8765` serves `site-browser/` independently.

## Hosting and deployment

Keep `site-play/` and `site-browser/` together under the same origin and preserve their relative paths. A plain copy of the Git checkout is not yet a complete playable deployment: first run `tools/setup_browser_katago.sh` and include the generated `engine/` files in both site directories. The deployed tree needs:

- `tools/launch_chromium_speech.sh`: optional downloadable Linux Chromium workaround for builds whose local SODA engine returns no transcripts. A website cannot execute this script or change browser flags itself.
- `site-play/`: HTML, CSS, JavaScript modules, `lib/`, `audio/`, the generated `engine/` directory, its manifest, workers, WASM runtime, model files and license notices.
- `site-browser/`: HTML, CSS, JavaScript modules, the generated `engine/` directory, all four ONNX models, `manifest.json`, runtime assets and license notices.
- Root `index.html`, `.htaccess` (Apache headers/MIME types), `favicon.ico` and `favicon.svg` for the landing page and site icon.

Configure the host to return the following headers for both applications and their JavaScript, worker, WASM and model assets:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
Cross-Origin-Resource-Policy: same-origin
X-Content-Type-Options: nosniff
```

The repository-root `.htaccess` provides these headers and MIME types on Apache/shared hosting when `mod_headers` and `mod_mime` are enabled. The `_headers` files provide the configuration for compatible static hosts. Hosts that ignore both need equivalent response-header configuration in their control panel or server config. Serve `.wasm` as `application/wasm` and `.js`/`.mjs` with a JavaScript MIME type. Do not modify generated files in transit; the asset manifests contain integrity information.

The browser application performs inference locally. For ordinary PHP-enabled hosting, include the complete `site-play/` directory and enable its `model-download.php` endpoint. The endpoint uses PHP cURL when available and falls back to PHP's HTTPS stream wrapper when `allow_url_fopen` is enabled. That endpoint streams only the fixed, approved KataGo network sources listed in its catalog; it does not run inference. The browser validates pinned SHA-256 fingerprints, checks gzip integrity and stores verified models in Cache Storage. This supports every built-in network, including TF3 and B40, without copying multi-gigabyte model files into the website at build time. The Python `tools/serve_play_site.py` relay remains available for local development. A truly static-only host cannot execute the included PHP endpoint; it must provide an equivalent same-origin downloader or pre-publish every network as a static asset. GitHub Pages does not provide the required COOP/COEP response headers or a download relay by default.

## Tests

With the Python environment active, run the Python unit tests:

```bash
python -m pytest -q tests tools/tests site-browser/tests
```

Run the JavaScript test files with Node.js:

```bash
for test in site-play/tests/*.mjs site-browser/tests/*.mjs; do
  [ -f "$test" ] && node "$test"
done
```

The optional Chromium checks require the dependencies in `requirements-browser-tests.txt` and an installed Chromium browser:

```bash
python -m pip install -r requirements-browser-tests.txt
python -m playwright install chromium
python site-play/tests/test_sidebar_panels_chromium.py
python site-play/tests/test_tooltip_layout_chromium.py
python site-play/tests/test_distraction_fit_chromium.py
```

Do not use the small smoke-training invocation as a substitute for the full training recipe or model-quality evaluation.

## Optional Python inference API

The Python API is separate from the static browser application. To run it locally after installing checkpoints:

```bash
source .venv/bin/activate
python api_server.py
```

The API serves its optional photo-recognition frontend from [`site/`](site/README.md) at the root URL. See [`.env.example`](.env.example) and [`models/README.md`](models/README.md) for checkpoint configuration. Neither browser application requires this API.

## Limitations

- The browser board editor enforces its supported local legality checks; KataGo applies the selected rules to engine search. The UI does not implement every superko or Japanese encore adjudication detail.
- Ownership-based scoring is an estimate, not formal life-and-death adjudication. Seki and Japanese encore situations may require additional play and review.
- Human SL is a rank/era-conditioned move policy, not a measured playing-strength guarantee. It does not itself supply KataGo score or win-probability analysis.
- Physical-board voice commands use the Web Speech API, not speech synthesis. The page requests browser-selected recognition (`processLocally = false` where supported), but this only lets the browser choose: it does not force remote processing or disable Chromium's local SODA engine. On the tested Arch/Manjaro Chromium build, SODA received microphone buffers but returned no transcript; launching with `--disable-features=OnDeviceWebSpeech` made recognition return text. The supplied `tools/launch_chromium_speech.sh` provides that workaround on Linux. It uses online recognition, which sends microphone audio to Google's speech-recognition service; do not use it for private/offline-only sessions. On-device recognition is still available as a browser-selected option elsewhere, and Firefox 160+ retains the explicit local-model workflow. The Play UI reports audio capture, browser sound/speech boundaries, final transcripts, unmatched phrases, and action errors; manual capture and pass controls remain available. See the [Web Speech API processing-mode documentation](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition/processLocally), [on-device recognition guide](https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API/Using_the_Web_Speech_API#on-device_speech_recognition), and [Chromium's network-speech disclosure](https://chromium.googlesource.com/chromium/src/+/refs/heads/main/content/browser/speech/network_speech_recognition_engine_impl.cc).
- To diagnose speech problems, open `http://127.0.0.1:8766/site-play/speech-diagnostic.html`. The page has a local-only microphone-level check and two separate speech-recognition modes. Stop the level meter before running speech recognition.

## License

Original project source, documentation, tests, training tools and project-produced weights are Copyright (C) 2026 Svetlin Tassev and licensed under GPL-3.0-or-later. See [`LICENSE`](LICENSE), [`COPYRIGHT.md`](COPYRIGHT.md), [`NOTICE.md`](NOTICE.md) and [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md). Third-party dependencies, engine components and externally published networks retain their respective licenses.
