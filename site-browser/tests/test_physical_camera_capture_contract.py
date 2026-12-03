# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Guard the camera-to-recognition path used by manual physical captures."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_physical_camera_capture_reuses_calibration_and_reports_failures():
    app = (ROOT / "app.js").read_text(encoding="utf-8")
    start = app.index("function loadFile(file,{preserveCalibration=false}={})")
    end = app.index("  function drawPhoto()", start)
    block = app[start:end]

    assert 'notifyParent("gbf-photo-position-invalidated"' in block
    assert "physicalSessionEnabled&&preserveCalibration&&previousImage" in block
    assert "runManualGridInference({automaticCapture:true})" in block
    assert "runAutomaticRecognition({automaticCapture:true})" in block
    assert 'notifyParent("gbf-photo-position-error"' in block
    assert "ui.useManualGrid.click()" not in block
    assert "ui.processButton.click()" not in block


def test_exposure_compensation_is_applied_to_preview_and_every_inference_source():
    app = (ROOT / "app.js").read_text(encoding="utf-8")
    assert 'import { applyExposureCompensationCanvas } from "./exposure-compensation.mjs";' in app
    assert 'localStorage.getItem("gbf_photo_exposure_ev_v1")' in app
    assert 'localStorage.setItem("gbf_photo_exposure_ev_v1"' in app
    assert "state.exposureReport=applyExposureCompensationCanvas(c,previewExposureCompensation())" in app
    assert "readWhiteBalanceTarget();" in app
    assert "readExposureCompensation();" in app
    assert 'notifyParent("gbf-photo-position-invalidated", { exposureChanged: true })' in app


def test_physical_photo_handoff_requires_a_current_valid_snapshot():
    app = (ROOT.parent / "site-play" / "app.mjs").read_text(encoding="utf-8")
    assert 'event.data?.type === "gbf-photo-position-invalidated"' in app
    assert "photoRecognitionReady = false" in app
    assert 'if (!photoRecognitionReady)' in app
    assert 'bridge.getSnapshot()' in app


def test_exposure_changes_cancel_an_inflight_recognition_snapshot():
    app = (ROOT / "app.js").read_text(encoding="utf-8")
    assert "let exposureRevision = 0;" in app
    assert "function assertExposureSnapshot(revision, selectedEv)" in app
    assert "ExposureChangedError" in app
    assert "imageSourceCanvas(exposureEv)" in app
    assert "runStateModel(sourceBox.canvas,n,grid,exposureReport)" in app

def test_default_exposure_compensation_is_minus_point_two_ev():
    app = (ROOT / "app.js").read_text(encoding="utf-8")
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "const DEFAULT_EXPOSURE_EV = -0.2;" in app
    assert 'id="exposureCompensation" type="number" min="-4" max="2" step="0.1" value="-0.2"' in page
    assert "Default: −0.2 EV." in page
