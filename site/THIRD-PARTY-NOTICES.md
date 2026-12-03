<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Third-party components and notices

The original Go-Board-Fellow-NN project is licensed under GPL-3.0-or-later. The licenses below apply to external components and are not replaced by the project's GPL license.

## ONNX Runtime Web

- Project: <https://github.com/microsoft/onnxruntime>
- Documentation: <https://onnxruntime.ai/docs/get-started/with-javascript/web.html>
- License: MIT
- Runtime version configured by the browser application: 1.31.1

The static browser application can load ONNX Runtime Web from the pinned jsDelivr CDN URL. The runtime is not part of this repository's source code unless the user explicitly vendors it with `tools/vendor_onnxruntime_web.sh`. When it is vendored, retain the upstream MIT license file distributed with the runtime. Do not add a GPL header to third-party runtime JavaScript, WASM, package metadata or license text.

## Python and browser dependencies

Python packages, ONNX tools, browser automation tools, Blender and system libraries are installed as dependencies; they are not copied into this repository. Each dependency retains its own license. Consult the license metadata supplied by the package distributor before redistributing a bundled dependency.

## Source project relationship

The visual Go-board recognition workflow is related to <https://github.com/stassev/Go-Board-Fellow>. Preserve any notices present in source files or upstream components incorporated into this project. This file is an attribution guide, not a replacement for upstream notices or license texts.
