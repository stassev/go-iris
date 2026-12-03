<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# GO IRIS — Python inference API frontend

This directory contains the static frontend for `api_server.py`. It sends photographs and calibration controls to the configured Python API, which loads PyTorch checkpoints and runs the 19.34.3 pipeline. It is intended for a user-controlled inference host.

## Configure and deploy

Edit `config.js` to point at the API origin when frontend and API use different hosts:

```js
window.GO_BOARD_API_BASE_URL = "https://go-board-api.example.com";
```

Configure `GO_BOARD_CORS_ORIGINS` on the API host to include the exact frontend origin. For same-origin use, leave the base URL empty. The API has no built-in user authentication; use TLS, authentication and rate limiting before exposing it to other networks. Uploaded photos and diagnostics are written to the configured artifact directory; configure and enforce a retention policy.

## User workflow

1. Upload or capture a photograph. ROI selection starts automatically; click four approximate board-area points or cancel ROI selection to use the full photograph.
2. Select 9×9, 13×13 or 19×19 and choose **Detect grid and stones**. The selected ROI is authoritative. If its grid fit is ambiguous, automatic calibration declines the result and the UI offers manual 20-control camera calibration. Cancel/clear ROI selection before detection to analyze the full photograph without an ROI constraint.
3. When automatic calibration fails or is visually wrong, choose **Hand-draw grid, then detect stones**. Align four yellow outer-corner controls and sixteen cyan edge controls (T/R/B/L). The server fits the production projective + Brown–Conrady camera model from all twenty observations, rectifies the original photo, and runs the same size-specific PyTorch stone classifier. Hover a handle for a 4× magnifier centered on the nearest editable intersection; it labels and highlights the selected control and remains visible while you drag.
4. Review and correct the detected stones, then export ASCII or a root-position SGF setup.

This API frontend provides manual calibration and stone detection, but not the branch-aware game recorder, local engine controls or online OGS game connections. Use `site-browser/` for those features. The API's SGF export is a board setup, not a recorded move sequence.

## License

Original frontend files are Copyright (C) 2026 Svetlin Tassev and licensed under GPL-3.0-or-later. External dependencies and services retain their own licenses. See root `LICENSE`, `COPYRIGHT.md` and `THIRD-PARTY-NOTICES.md`.
