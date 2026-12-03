<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Third-party components and notices

The original Go-Board-Fellow-NN project is licensed under GPL-3.0-or-later. The notices below apply to external components and are not replaced by the project's GPL license.

## KataGo WebGPU browser engine

- Upstream project: <https://github.com/saigo-online/katago-webgpu>
- License: MIT (upstream `LICENSE` must be copied to `site-browser/engine/UPSTREAM-LICENSE.txt` by the build script).
- Build: `tools/build_browser_katago.sh` fetches upstream source and records the exact commit in `site-browser/engine/SOURCE-COMMIT.txt` and `engine-assets.json`.
- The upstream source is patched by `tools/patch_katago_webgpu.py` to accept explicit SGF root setup stones, validate move replay, reset its search tree when the initial position changes, and verify the downloaded network hash. The patch script is original project code under GPL-3.0-or-later; upstream engine code retains its MIT license.

The generated `.js`/`.wasm` files are upstream-derived build outputs. Do not add a GPL header to those generated files or remove the upstream license. This source package does not contain the compiled engine outputs.

## KataGo network weights

The standard build network is `g170e-b10c128-s1141046784-d204142634.txt.gz`, a 10-block/128-channel g170e-family network. The g170 network family is distributed under CC0 by its network publisher; preserve the generated provenance notice.

The optional Human SL network is `b18c384nbt-humanv0.bin.gz`, an 18-block supervised network. It is separately downloaded from the public KataGo v1.15.0 release and is **not CC0**. It is distributed under the KataGo Neural Network License reproduced in `site-browser/models/HUMAN-SL-NETWORK-LICENSE.txt`; preserve that notice and the same license file beside every redistributed copy. The build pins its byte count and SHA-256 and includes the separate license in generated engine assets. Human SL is loaded only when a visitor selects its mode.

The optional standard B18/C384 NBT network is `kata1-b18c384nbt-s9996604416-d4316597426.bin.gz`, the highest-rated B18 entry on the official `kata1` network list at the time of this release. It is a separate standard KataGo network (model version 14, metadata encoder 0), not Human SL (model version 15, metadata encoder 1). It is distributed under the same KataGo Neural Network License shown above and is downloaded on demand; it is not bundled in this source archive.

## Optional KataGo network catalogue used by `site-play/`

The dedicated Play site's optional standard networks are downloaded by the browser from the following pinned Hugging Face repository revision, not served by this project's web host:

- Repository: <https://huggingface.co/salty-flower/weiqi-models/tree/4e432c4280c6a447c264084f825ee512e91a21e3>
- B6/C96 (`kata1-b6c96.txt.gz`): 4,967,720 bytes; SHA-256 `48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb`.
- B10/C128 (`kata1-b10c128.txt.gz`): 14,466,254 bytes; SHA-256 `3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4`.
- Both are g170-run networks dedicated to CC0 1.0 Universal. The repository's `licenses/cc0-g170.txt` records that provenance; the upstream KataGo network-license page identifies the g170 run as the CC0 exception.

The optional Human SL network is `b18c384nbt-humanv0.bin.gz` (99,066,230 bytes; SHA-256 `637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5`). It is the KataGo Human SL network released with KataGo v1.15.0 and remains subject to the KataGo Neural Network License, not CC0. The Play site retrieves it from the same pinned repository revision above; the license file is retained separately with the engine assets.

The Play site's standard-network selector includes the optional official TF3 network `kata1-tf3-b11c768-s12382M-d6533M.bin.gz` (11-block NBT3 transformer, 768 channels, model version 17). Unlike the B6/C96 and B10/C128 text-float `.txt.gz` weights above, TF3 is delivered as a native KataGo binary `.bin.gz` network and is never converted or relabelled as text-float. The fixed same-origin Python relay fetches only the official URL, validates the complete gzip stream and decompressed-size bounds, and computes the transferred file's SHA-256; the browser independently re-hashes the received bytes before caching. The runtime must be the model-version-17-capable Browser KataGo build described below. The TF3 binary is downloaded on demand and is not bundled in this source archive. Its KataGo Neural Network License is included in `site-play/TF3-NETWORK-LICENSE.txt`; the same notice applies to the standard B18 network above. Preserve that notice with every redistributed copy.

## ONNX Runtime Web

- Project: <https://github.com/microsoft/onnxruntime>
- Documentation: <https://onnxruntime.ai/docs/get-started/with-javascript/web.html>
- License: MIT
- Runtime version configured by the browser application: 1.31.1

This repository includes the ONNX Runtime Web 1.31.1 files used by `site-browser/config.js` under `site-browser/vendor/onnxruntime-web/`: `ort.min.js` and the threaded JSEP `.mjs`/`.wasm` companion. The upstream MIT license is retained at `site-browser/vendor/onnxruntime-web/LICENSE`. `tools/vendor_onnxruntime_web.sh` refreshes this minimal runtime set. The app resolves relative `wasmBaseUrl` settings to absolute URLs before ONNX Runtime imports its companion `.mjs` module. Do not add a GPL header to third-party runtime JavaScript, WASM, package metadata or license text.

## Online service integration

The browser contains a project-authored OGS OAuth/realtime client. It uses each visitor's own OGS authorization and communicates directly with OGS. The OGS service, terms, privacy policy, API and availability remain under OGS control. The project does not bundle OGS server software or assets.


## Python and browser dependencies

Python packages, ONNX tools, browser automation tools, Blender and system libraries are installed as dependencies; they are not copied into this repository unless a user explicitly vendors them. Each dependency retains its own license. Consult the license metadata supplied by the package distributor before redistributing a bundled dependency.

## Original Go-Board-Fellow stone-colour detector

- Upstream project: <https://github.com/stassev/Go-Board-Fellow>
- Source file: `index.html`, especially `rgb2lab()`, `kMeansCluster()`, automatic 256×256 grid sampling, blur-radius calculation and intersection classification.
- License: GPL-3.0-or-later, same as this project.
- The adapted implementation is `site-browser/legacy-stone-detector.mjs`. It retains the four-cluster CIE-Lab k-means method and darkest/lightest cluster classification, while using this project's automatically fitted, rectified and white-balanced photo as its input. No upstream image assets or trained weights are used.

The visual Go-board recognition workflow is related to <https://github.com/stassev/Go-Board-Fellow>. Preserve notices present in source files or upstream components. This file is an attribution guide, not a replacement for upstream notices or license texts.

## VisualGo — Luan Ademi

The Blender synthetic Go-board rendering workflow in Go-Board-Fellow-NN was inspired in part by Luan Ademi's VisualGo project and its `goBoardRenderer.py` rendering script.

VisualGo demonstrated the use of photorealistic Blender-generated Go-board images, with randomized board positions, camera positioning, lighting and materials, for training computer-vision models.

Go-Board-Fellow-NN independently implements its Blender scene construction, rendering pipeline, synthetic-data policies, neural-network architectures and inference system. It does not incorporate VisualGo's original Blender scene assets, HDRI assets, dataset or model weights.

References:
- VisualGo repository: <https://github.com/LuanAdemi/VisualGo>
- Original Blender renderer: <https://gist.github.com/LuanAdemi/6aac83f06d8d4394abc22e450af18a41>

VisualGo and its linked renderer carry the MIT license. This entry records attribution and project inspiration; no VisualGo code or assets are incorporated in Go-Board-Fellow-NN.


The Play-site catalogue also offers the standard B18/C384 NBT network described above, plus the official g170 B20/C256 network `kata1-b20c256x2-s5303129600-d1228401921.bin.gz` (model v8, CC0 1.0 Universal) and the `zhizi`-contributed B28/C512 NBT and B40/C768 NBT networks. The selected B28 model is `kata1-zhizi-b28c512nbt-muonfd2.bin.gz`; the selected B40 model is `kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz`, the best-rated B40 entry on the official list at the time of this release. These Zhizi networks carry the attribution and notice shown in `site-play/ZHIZI-NETWORK-LICENSE.txt`. All five optional standard networks (B18, B20, B28, B40 and TF3) are fetched from the official KataGo training media host through the project's fixed-origin relay, checked for gzip integrity and size bounds, SHA-256 verified in the browser, then cached. None is bundled in this source archive.
