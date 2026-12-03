#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive four-corner polygon ROI selection for Go-board inference.

Click four approximate corners around the region to keep sharp, in any order. The
points are reordered around the convex hull, so bow-tie click order is safe. After
selecting, drag a vertex to adjust it or drag inside the polygon to move the whole
ROI. Enter accepts, R resets,
U undoes the last point, and Esc cancels.
"""
from __future__ import annotations

import cv2
import numpy as np

from roi_blur import _is_strictly_convex_quad, blur_outside_polygon_rgb, order_quad_points


def _point_in_convex_quad(point, quad) -> bool:
    poly = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(point[0]), float(point[1])), False) >= 0


def _clamp_vertices(points: np.ndarray, width: int, height: int) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32).reshape(4, 2).copy()
    p[:, 0] = np.clip(p[:, 0], 0, width - 1)
    p[:, 1] = np.clip(p[:, 1], 0, height - 1)
    return p


def polygon_bbox(quad: np.ndarray, image_shape: tuple[int, ...], margin_fraction: float = 0.025) -> tuple[int, int, int, int]:
    """Bounding rectangle around a padded polygon, with a little additional context."""
    h, w = int(image_shape[0]), int(image_shape[1])
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    xmin, ymin = q.min(axis=0)
    xmax, ymax = q.max(axis=0)
    pad_x = max(4, int(round((xmax - xmin) * margin_fraction)))
    pad_y = max(4, int(round((ymax - ymin) * margin_fraction)))
    x0 = max(0, int(np.floor(xmin)) - pad_x)
    y0 = max(0, int(np.floor(ymin)) - pad_y)
    x1 = min(w, int(np.ceil(xmax)) + pad_x + 1)
    y1 = min(h, int(np.ceil(ymax)) + pad_y + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError("Selected polygon is too small for an ROI crop")
    return x0, y0, x1 - x0, y1 - y0


def select_roi_interactive(image_rgb: np.ndarray, window_name: str = "Select Go-board polygon ROI") -> np.ndarray | None:
    """Select a 4-corner polygon and return ordered original-image (x,y) points.

    First click four corners, in any order. The selector orders them around their
    convex hull to eliminate bow-tie orderings. After the polygon is formed, drag
    a vertex to fine-tune it or drag the interior to move it. The polygon is an
    approximate boundary for the region kept sharp, not a measurement of the
    board edge or grid margin; the inference fitter treats it as a soft constraint.
    """
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape HxWx3")
    src_h, src_w = image.shape[:2]
    max_w, max_h = 1180, 700
    scale = min(1.0, max_w / src_w, max_h / src_h)
    disp_w, disp_h = max(2, int(round(src_w * scale))), max(2, int(round(src_h * scale)))
    sx, sy = disp_w / src_w, disp_h / src_h
    display_base = cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    state = {"clicks": [], "quad": None, "mode": None, "vertex": None,
             "drag_start": None, "drag_quad_start": None, "accepted": False}
    help1 = "Click 4 corners around the area to keep sharp; margins may be uneven"
    help2 = "Keep outer grid/stone area inside; avoid distant background | drag/move | Enter accept | U undo | R reset | Esc cancel"

    def clamp_point(x, y):
        return max(0, min(disp_w - 1, int(x))), max(0, min(disp_h - 1, int(y)))

    def canonical_click_points():
        if len(state["clicks"]) != 4:
            return None
        try:
            q = order_quad_points(np.asarray(state["clicks"], dtype=np.float32))
            if np.min(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)) < 12:
                return None
            return q
        except ValueError:
            return None

    def on_mouse(event, mx, my, flags, userdata):
        mx, my = clamp_point(mx, my)
        point = np.asarray([mx, my], dtype=np.float32)
        if event == cv2.EVENT_LBUTTONDOWN:
            quad = state["quad"]
            if quad is None:
                # Each click adds one corner; don't require a particular order.
                if len(state["clicks"]) < 4:
                    state["clicks"].append((float(mx), float(my)))
                    if len(state["clicks"]) == 4:
                        state["quad"] = canonical_click_points()
                else:
                    state["clicks"] = [(float(mx), float(my))]
                return
            distances = np.linalg.norm(quad - point[None, :], axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= 17:
                state["mode"] = "vertex"
                state["vertex"] = nearest
                state["drag_quad_start"] = quad.copy()
            elif _point_in_convex_quad(point, quad):
                state["mode"] = "move"
                state["drag_start"] = point.copy()
                state["drag_quad_start"] = quad.copy()
            else:
                state["clicks"] = [(float(mx), float(my))]
                state["quad"] = None
        elif event == cv2.EVENT_MOUSEMOVE and state["mode"]:
            base_quad = state["drag_quad_start"]
            if state["mode"] == "vertex":
                candidate = base_quad.copy()
                candidate[int(state["vertex"])] = point
                if _is_strictly_convex_quad(candidate):
                    state["quad"] = candidate
            elif state["mode"] == "move":
                delta = point - state["drag_start"]
                candidate = base_quad + delta[None, :]
                minxy, maxxy = candidate.min(axis=0), candidate.max(axis=0)
                if minxy[0] < 0: candidate[:, 0] -= minxy[0]
                if minxy[1] < 0: candidate[:, 1] -= minxy[1]
                maxxy = candidate.max(axis=0)
                if maxxy[0] > disp_w - 1: candidate[:, 0] -= maxxy[0] - (disp_w - 1)
                if maxxy[1] > disp_h - 1: candidate[:, 1] -= maxxy[1] - (disp_h - 1)
                if _is_strictly_convex_quad(candidate):
                    state["quad"] = candidate
        elif event == cv2.EVENT_LBUTTONUP:
            if state["mode"] == "vertex" and state["quad"] is not None:
                try:
                    state["quad"] = order_quad_points(state["quad"])
                except ValueError:
                    pass
            state["mode"] = None
            state["vertex"] = None
            state["drag_start"] = None
            state["drag_quad_start"] = None

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            frame = display_base.copy()
            quad = state["quad"]
            if quad is not None:
                inside_mask = np.zeros((disp_h, disp_w), dtype=np.uint8)
                cv2.fillConvexPoly(inside_mask, np.round(quad).astype(np.int32), 255, cv2.LINE_AA)
                outside = inside_mask == 0
                shade = np.full_like(frame, (18, 18, 18))
                frame[outside] = (frame[outside].astype(np.float32) * 0.34 + shade[outside].astype(np.float32) * 0.66).astype(np.uint8)
                # The user's polygon is itself the outer boundary of the fully
                # sharp ROI. The feather extends outward from this line; do not
                # draw or apply an invisible second/padded polygon.
                cv2.polylines(frame, [np.round(quad).astype(np.int32)], True, (255, 210, 40), 2, cv2.LINE_AA)
                for index, (hx, hy) in enumerate(quad):
                    center = (int(round(hx)), int(round(hy)))
                    cv2.circle(frame, center, 7, (30, 35, 255), -1, cv2.LINE_AA)
                    cv2.putText(frame, str(index + 1), (center[0] + 7, center[1] - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, "Gold: approximate sharp-region boundary; no physical edge is implied", (8, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 210, 40), 2, cv2.LINE_AA)
            else:
                for i, (x, y) in enumerate(state["clicks"]):
                    cv2.circle(frame, (int(round(x)), int(round(y))), 6, (30, 35, 255), -1, cv2.LINE_AA)
                    cv2.putText(frame, str(i + 1), (int(x) + 7, int(y) - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                if len(state["clicks"]) == 4:
                    cv2.putText(frame, "Corners must form a convex quadrilateral; press R to retry", (8, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 80, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(frame, f"Select corner {len(state['clicks']) + 1} of 4", (8, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 255, 60), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (0, disp_h - 48), (disp_w - 1, disp_h - 1), (22, 22, 22), -1)
            cv2.putText(frame, help1, (8, disp_h - 29), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.putText(frame, help2, (8, disp_h - 9), cv2.FONT_HERSHEY_SIMPLEX,
                        0.41, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(window_name, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(20) & 0xFF
            if key in (10, 13, 32) and state["quad"] is not None:
                quad = state["quad"]
                if _is_strictly_convex_quad(quad) and np.min(np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)) >= 12:
                    state["accepted"] = True
                    break
            elif key in (ord("r"), ord("R")):
                state["clicks"] = []
                state["quad"] = None
                state["mode"] = None
            elif key in (ord("u"), ord("U"), 8, 127):
                if state["quad"] is not None:
                    state["clicks"] = [tuple(p) for p in state["quad"][:-1]]
                    state["quad"] = None
                elif state["clicks"]:
                    state["clicks"].pop()
            elif key == 27:
                break
    finally:
        cv2.destroyWindow(window_name)
    if not state["accepted"]:
        return None
    disp_quad = state["quad"]
    source_quad = np.column_stack((disp_quad[:, 0] / sx, disp_quad[:, 1] / sy)).astype(np.float32)
    source_quad[:, 0] = np.clip(source_quad[:, 0], 0, src_w - 1)
    source_quad[:, 1] = np.clip(source_quad[:, 1], 0, src_h - 1)
    return order_quad_points(source_quad)
