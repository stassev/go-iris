# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import api_server


def test_health_and_config_routes():
    client = TestClient(api_server.app)
    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert health["version"] == api_server.VERSION == "3.2.1"
    config = client.get("/api/config").json()
    assert config["grid_pipeline"] == "19.34.3"
    assert set(config["state_classifiers"]) == {"9", "13", "19"}


def test_static_site_is_served_by_api():
    client = TestClient(api_server.app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Go-Board-Fellow-NN" in response.text
    assert 'id="manualGridButton"' in response.text
    assert 'id="manualGridOverlay"' in response.text
    for asset in ("/app.js", "/manual-grid-editor.mjs", "/grid-decoder.mjs"):
        served = client.get(asset)
        assert served.status_code == 200, asset
        assert served.content
    app_js = client.get("/app.js").text
    assert "state.roiSelecting = true" in app_js
    assert "full-frame-fallback" not in app_js
    docs = (api_server.ROOT / "README.md").read_text(encoding="utf-8")
    assert "retries the original full photograph" not in docs
    assert "selected ROI is authoritative" in docs or "explicit ROI is authoritative" in docs


def test_roi_validation_rejects_bad_shape():
    try:
        api_server._parse_roi(json.dumps([[1, 2], [3, 4]]), 100, 100)
    except api_server.HTTPException as exc:
        assert "four" in str(exc.detail).lower()
    else:
        raise AssertionError("expected invalid ROI to be rejected")


def test_predict_endpoint_builds_prediction_response(tmp_path, monkeypatch):
    # Temporary fake model files satisfy the server's path checks. The subprocess
    # is mocked: this tests upload handling, argument integration, artifact
    # delivery, and response decoding without claiming model inference parity.
    grid = tmp_path / "grid.pt"; grid.write_bytes(b"grid")
    state = tmp_path / "state9.pt"; state.write_bytes(b"state")
    artifacts = tmp_path / "artifacts"
    monkeypatch.setattr(api_server, "GRID_CHECKPOINT", grid)
    monkeypatch.setitem(api_server.STATE_CHECKPOINTS, 9, state)
    monkeypatch.setattr(api_server, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(api_server, "MAX_UPLOAD_MB", 5)
    monkeypatch.setattr(api_server, "DEFAULT_THREADS", 2)
    monkeypatch.setattr(api_server, "MAX_THREADS", 4)

    def fake_run(command, cwd, capture_output, text, timeout, check, env):
        out_path = Path(command[command.index("--out") + 1])
        rows = "\n".join(["X" + "." * 8] + ["." * 9 for _ in range(8)]) + "\n"
        empty_rows = "\n".join(["." * 9 for _ in range(9)]) + "\n"
        out_path.with_suffix(".txt").write_text(rows, encoding="utf-8")
        out_path.with_name("prediction_raw.txt").write_text(rows, encoding="utf-8")
        out_path.with_name("prediction_occlusion.txt").write_text(empty_rows, encoding="utf-8")
        out_path.with_name("prediction_overlay.png").write_bytes(b"not-a-real-png-but-served-as-file")
        return type("Completed", (), {"returncode": 0, "stdout": "test output", "stderr": ""})()

    # State-size selection maps to the requested state classifier; use 9x9
    # in this mocked request because the fake files are installed for that size.
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    client = TestClient(api_server.app)
    with patch.object(api_server.subprocess, "run", side_effect=fake_run) as runner:
        response = client.post(
            "/api/predict",
            files={"image": ("board.jpg", encoded.tobytes(), "image/jpeg")},
            data={"board_size": "9", "threads": "2"},
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True
    assert payload["board_size"] == 9
    assert payload["raw_rows"][0] == "X........"
    assert "prediction_overlay.png" in payload["artifacts"]
    cmd = runner.call_args.args[0]
    assert "19.34.3" in cmd
    assert str(state) in cmd
    assert str(grid) in cmd
    assert cmd[cmd.index("--grid-pipeline") + 1] == "19.34.3"
    assert cmd[cmd.index("--white-balance-temperature") + 1] == "5500"
    assert "--grid-quad" not in cmd


def test_oversized_upload_is_rejected_before_decode(tmp_path, monkeypatch):
    grid = tmp_path / "grid.pt"; grid.write_bytes(b"grid")
    state = tmp_path / "state9.pt"; state.write_bytes(b"state")
    monkeypatch.setattr(api_server, "GRID_CHECKPOINT", grid)
    monkeypatch.setitem(api_server.STATE_CHECKPOINTS, 9, state)
    monkeypatch.setattr(api_server, "MAX_UPLOAD_MB", 1)
    payload = b"x" * (1024 * 1024 + 10)
    response = TestClient(api_server.app).post(
        "/api/predict",
        files={"image": ("large.jpg", payload, "image/jpeg")},
        data={"board_size": "9"},
    )
    assert response.status_code == 413


def test_manual_grid_prediction_bypasses_grid_checkpoint_and_forwards_twenty_controls(tmp_path, monkeypatch):
    from unittest.mock import patch

    state = tmp_path / "state9.pt"
    state.write_bytes(b"state")
    missing_grid = tmp_path / "not-installed-grid.pt"
    artifacts = tmp_path / "manual-artifacts"
    monkeypatch.setattr(api_server, "GRID_CHECKPOINT", missing_grid)
    monkeypatch.setitem(api_server.STATE_CHECKPOINTS, 9, state)
    monkeypatch.setattr(api_server, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(api_server, "MAX_UPLOAD_MB", 5)
    monkeypatch.setattr(api_server, "DEFAULT_THREADS", 2)
    monkeypatch.setattr(api_server, "MAX_THREADS", 4)

    anchors = [[float(2 + (i % 5) * 4), float(2 + (i // 5) * 5)] for i in range(20)]

    def fake_run(command, cwd, capture_output, text, timeout, check, env):
        assert "--manual-grid-anchors" in command
        assert "--grid-checkpoint" not in command
        anchors_path = Path(command[command.index("--manual-grid-anchors") + 1])
        assert json.loads(anchors_path.read_text()) == anchors
        out_path = Path(command[command.index("--out") + 1])
        rows = "\n".join(["X" + "." * 8] + ["." * 9 for _ in range(8)]) + "\n"
        empty_rows = "\n".join(["." * 9 for _ in range(9)]) + "\n"
        out_path.with_suffix(".txt").write_text(rows, encoding="utf-8")
        out_path.with_name("prediction_raw.txt").write_text(rows, encoding="utf-8")
        out_path.with_name("prediction_occlusion.txt").write_text(empty_rows, encoding="utf-8")
        return type("Completed", (), {"returncode": 0, "stdout": "manual test output", "stderr": ""})()

    image = np.zeros((24, 24, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    client = TestClient(api_server.app)
    with patch.object(api_server.subprocess, "run", side_effect=fake_run) as runner:
        response = client.post(
            "/api/predict",
            files={"image": ("board.jpg", encoded.tobytes(), "image/jpeg")},
            data={"board_size": "9", "threads": "2", "manual_grid_anchors": json.dumps(anchors),
                  "white_balance_temperature": "5750"},
        )
    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    cmd = runner.call_args.args[0]
    assert cmd[cmd.index("--white-balance-temperature") + 1] == "5750"


def test_api_rejects_out_of_range_white_balance_before_starting_prediction(tmp_path, monkeypatch):
    grid = tmp_path / "grid.pt"; grid.write_bytes(b"grid")
    state = tmp_path / "state9.pt"; state.write_bytes(b"state")
    monkeypatch.setattr(api_server, "GRID_CHECKPOINT", grid)
    monkeypatch.setitem(api_server.STATE_CHECKPOINTS, 9, state)
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    response = TestClient(api_server.app).post(
        "/api/predict",
        files={"image": ("board.jpg", encoded.tobytes(), "image/jpeg")},
        data={"board_size": "9", "white_balance_temperature": "3200"},
    )
    assert response.status_code == 400
    assert "3500 and 7000" in response.json()["detail"]


def test_manual_grid_api_rejects_wrong_anchor_count():
    import pytest
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc:
        api_server._parse_manual_grid_anchors(json.dumps([[1, 2]] * 19), 100, 100)
    assert exc.value.status_code == 400
