# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise interactive ROI clicks/drags without opening a real desktop window."""
from __future__ import annotations

import cv2
import numpy as np

import roi_selector


def test_roi_selector_click_drag_and_accept_convex_quad(monkeypatch):
    callback = None
    events = [
        (cv2.EVENT_LBUTTONDOWN, 30, 30, 0),
        (cv2.EVENT_LBUTTONDOWN, 210, 30, 0),
        (cv2.EVENT_LBUTTONDOWN, 210, 170, 0),
        (cv2.EVENT_LBUTTONDOWN, 30, 170, 0),
        # A real vertex drag exercises _is_strictly_convex_quad in the selector.
        (cv2.EVENT_LBUTTONDOWN, 210, 30, 0),
        (cv2.EVENT_MOUSEMOVE, 207, 33, 0),
        (cv2.EVENT_LBUTTONUP, 207, 33, 0),
    ]

    monkeypatch.setattr(roi_selector.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(roi_selector.cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(roi_selector.cv2, "imshow", lambda *a, **k: None)

    def set_mouse_callback(_name, cb):
        nonlocal callback
        callback = cb

    monkeypatch.setattr(roi_selector.cv2, "setMouseCallback", set_mouse_callback)

    def wait_key(_delay):
        if events:
            event, x, y, flags = events.pop(0)
            assert callback is not None
            callback(event, x, y, flags, None)
            return 255
        return 13  # Enter accepts the valid convex quadrilateral.

    monkeypatch.setattr(roi_selector.cv2, "waitKey", wait_key)
    image = np.zeros((200, 240, 3), dtype=np.uint8)
    selected = roi_selector.select_roi_interactive(image)
    assert selected is not None
    assert selected.shape == (4, 2)
    assert np.isfinite(selected).all()
    # The manually adjusted top-right point is retained after perimeter ordering.
    assert np.min(np.linalg.norm(selected - np.asarray([207, 33], dtype=np.float32), axis=1)) < 1.0
