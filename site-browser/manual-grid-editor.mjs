// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import {
  fitManualGridCalibration,
  manualGridAnchorCoordinates,
  projectManualGridPoint,
  seedManualGridAnchors,
} from "./grid-decoder.mjs";

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

export function orderManualGridCorners(points) {
  if (!Array.isArray(points) || points.length !== 4 || points.some(p => !Array.isArray(p) || p.length !== 2 || !p.every(Number.isFinite))) {
    throw new Error("Manual grid setup needs four finite approximate corner positions.");
  }
  const center = [points.reduce((s, p) => s + p[0], 0) / 4, points.reduce((s, p) => s + p[1], 0) / 4];
  const around = points.map(p => [...p]).sort((a, b) => Math.atan2(a[1] - center[1], a[0] - center[0]) - Math.atan2(b[1] - center[1], b[0] - center[0]));
  let start = 0;
  for (let i = 1; i < 4; i++) if (around[i][0] + around[i][1] < around[start][0] + around[start][1]) start = i;
  let ordered = Array.from({ length: 4 }, (_, i) => around[(start + i) % 4]);
  // In image coordinates, [TL,TR,BR,BL] has positive signed area.
  const area = ordered.reduce((sum, p, i) => {
    const q = ordered[(i + 1) % 4]; return sum + p[0] * q[1] - q[0] * p[1];
  }, 0);
  if (area < 0) ordered = [ordered[0], ordered[3], ordered[2], ordered[1]];
  return ordered;
}

export function seedManualGridFromRegion(boardSize, regionCorners) {
  const corners = orderManualGridCorners(regionCorners);
  return seedManualGridAnchors(boardSize, corners);
}

/** Preserve observed source-image positions while changing board-size labels. */
export function remapManualGridAnchorSize(anchors, boardSize) {
  const layout = manualGridAnchorCoordinates(Number(boardSize));
  if (!Array.isArray(anchors) || anchors.length !== layout.length) {
    throw new Error("Manual grid size changes require an initialized set of twenty anchors.");
  }
  return layout.map((spec, i) => ({ ...spec, x: Number(anchors[i].x), y: Number(anchors[i].y), confidence: anchors[i].confidence ?? 1 }));
}

/** Replace only the edge observations with a pure-projective fit to the
 * unchanged corners. This removes radial/tangential camera curvature while
 * preserving all four user-placed corner coordinates exactly. */
export function resetManualGridCameraAnchors(boardSize, anchors) {
  if (!Array.isArray(anchors) || anchors.length !== 20) {
    throw new Error("Camera distortion reset requires four corners and sixteen edge controls.");
  }
  const corners = anchors.slice(0, 4).map(p => [Number(p.x), Number(p.y)]);
  if (corners.some(p => !p.every(Number.isFinite))) throw new Error("Manual grid corners are not finite.");
  const result = seedManualGridAnchors(Number(boardSize), corners);
  for (let i = 0; i < 4; i++) result[i] = { ...anchors[i], x: corners[i][0], y: corners[i][1] };
  return result;
}

export function nearestManualGridAnchor(clientX, clientY, anchors, rect, imageWidth, imageHeight, radiusCssPx = 23) {
  if (!Array.isArray(anchors) || !anchors.length || !rect || !(rect.width > 0) || !(rect.height > 0)) return -1;
  let best = -1, bestD2 = radiusCssPx * radiusCssPx;
  for (let i = 0; i < anchors.length; i++) {
    const px = rect.left + anchors[i].x * rect.width / imageWidth;
    const py = rect.top + anchors[i].y * rect.height / imageHeight;
    const d2 = (clientX - px) ** 2 + (clientY - py) ** 2;
    if (d2 <= bestD2) { best = i; bestD2 = d2; }
  }
  return best;
}

export function createManualGridEditor({
  imageCanvas, overlayCanvas, getTransform, onChange = () => {},
  host = null, loupe = null, loupeCanvas = null, loupeLabel = null, zoom = 4,
}) {
  if (!imageCanvas || !overlayCanvas || typeof getTransform !== "function") {
    throw new Error("Manual grid editor requires the photograph canvas, overlay canvas and letterbox transform.");
  }
  const ctx = overlayCanvas.getContext("2d");
  const hasLoupe = Boolean(host && loupe && loupeCanvas && loupeLabel);
  const loupeCtx = hasLoupe ? loupeCanvas.getContext("2d") : null;
  const loupeWidth = hasLoupe ? loupeCanvas.width : 0;
  const loupeHeight = hasLoupe ? loupeCanvas.height : 0;
  const ui = { active: false, boardSize: 19, anchors: [], calibration: null, fitError: null,
    dragIndex: -1, pointerId: null, hoverIndex: -1, dragLoupeView: null,
    dragInputMode: "photo", dragOriginClient: null, dragOriginAnchor: null };

  function dragInputModeAt(event) {
    if (!hasLoupe || ui.dragIndex < 0) return "photo";
    const rect = loupeCanvas.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 && event.clientX >= rect.left && event.clientX <= rect.right &&
      event.clientY >= rect.top && event.clientY <= rect.bottom ? "loupe" : "photo";
  }

  function beginDragInputSegment(event, mode) {
    // Re-anchor whenever the pointer crosses between the photograph and loupe.
    // This makes the hand-off continuous (no jump) while changing the gain in
    // the loupe to 1/zoom. A 20 CSS-pixel drag in a 4x view moves the image
    // control by the same amount as a 5-pixel drag on the full photograph.
    ui.dragInputMode = mode;
    ui.dragOriginClient = [event.clientX, event.clientY];
    ui.dragOriginAnchor = { ...ui.anchors[ui.dragIndex] };
  }

  function sourcePoint(event) {
    const rect = imageCanvas.getBoundingClientRect();
    if (!(rect.width > 0 && rect.height > 0) || !ui.dragOriginClient || !ui.dragOriginAnchor) return null;
    const mode = dragInputModeAt(event);
    if (mode !== ui.dragInputMode) beginDragInputSegment(event, mode);
    const gain = ui.dragInputMode === "loupe" ? 1 / Math.max(1, zoom) : 1;
    const sourcePerCssX = imageCanvas.width / rect.width;
    const sourcePerCssY = imageCanvas.height / rect.height;
    return [
      clamp(ui.dragOriginAnchor.x + (event.clientX - ui.dragOriginClient[0]) * sourcePerCssX * gain,
            0, imageCanvas.width - 1),
      clamp(ui.dragOriginAnchor.y + (event.clientY - ui.dragOriginClient[1]) * sourcePerCssY * gain,
            0, imageCanvas.height - 1),
    ];
  }

  function detectorPoint(point) {
    const t = getTransform();
    if (!t || !(t.scale > 0)) throw new Error("The source-photo letterbox transform is unavailable.");
    return [point[0] * t.scale + t.left, point[1] * t.scale + t.top];
  }

  function sourceFromDetector(point) {
    const t = getTransform();
    return [(point[0] - t.left) / t.scale, (point[1] - t.top) / t.scale];
  }

  function recompute() {
    ui.calibration = null;
    ui.fitError = null;
    if (ui.anchors.length !== 20) return;
    try {
      const mapped = ui.anchors.map(p => ({ ...p, ...Object.fromEntries(["x", "y"].map((key, i) => [key, detectorPoint([p.x, p.y])[i]])) }));
      ui.calibration = fitManualGridCalibration(mapped, ui.boardSize);
      ui.fitSeedParams = ui.calibration.params.slice();
    } catch (error) {
      ui.fitError = error?.message || String(error);
    }
  }

  function drawGrid() {
    if (!ui.calibration) return;
    const n = ui.boardSize, p = ui.calibration.params;
    const project = (col, row) => sourceFromDetector(projectManualGridPoint(p, col, row));
    const segments = Math.max(24, n * 3);
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(5,22,13,.85)";
    ctx.lineWidth = Math.max(3, imageCanvas.width / 420);
    for (let fixed = 0; fixed < n; fixed++) {
      for (const axis of ["row", "col"]) {
        ctx.beginPath();
        for (let i = 0; i <= segments; i++) {
          const variable = (n - 1) * i / segments;
          const point = axis === "row" ? project(variable, fixed) : project(fixed, variable);
          if (!point.every(Number.isFinite)) continue;
          if (!i) ctx.moveTo(point[0], point[1]); else ctx.lineTo(point[0], point[1]);
        }
        ctx.stroke();
        ctx.strokeStyle = "rgba(255,215,75,.96)";
        ctx.lineWidth = Math.max(1.5, imageCanvas.width / 900);
        ctx.stroke();
        ctx.strokeStyle = "rgba(5,22,13,.85)";
        ctx.lineWidth = Math.max(3, imageCanvas.width / 420);
      }
    }
    ctx.restore();
  }

  function render() {
    if (!imageCanvas.width || !imageCanvas.height) return;
    if (overlayCanvas.width !== imageCanvas.width || overlayCanvas.height !== imageCanvas.height) {
      overlayCanvas.width = imageCanvas.width;
      overlayCanvas.height = imageCanvas.height;
    }
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    // Calibration is also consumed programmatically during automatic camera
    // captures, when the editor overlay is intentionally hidden. Recompute
    // after anchors/image geometry change even while the editor is inactive.
    recompute();
    if (!ui.active) return;
    drawGrid();
    const scale = overlayCanvas.width / Math.max(1, imageCanvas.getBoundingClientRect().width || overlayCanvas.width);
    const radius = Math.max(8, 10 * scale);
    ui.anchors.forEach((p, i) => {
      const active = i === ui.dragIndex || i === ui.hoverIndex;
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.beginPath();
      if (p.kind === "distortion") {
        ctx.moveTo(0, -radius * 1.12); ctx.lineTo(radius * 1.12, 0); ctx.lineTo(0, radius * 1.12); ctx.lineTo(-radius * 1.12, 0); ctx.closePath();
        ctx.fillStyle = active ? "#fff" : "#44d7d0";
      } else {
        ctx.arc(0, 0, radius * (active ? 1.18 : 1), 0, Math.PI * 2);
        ctx.fillStyle = active ? "#fff" : "#ffd45a";
      }
      ctx.fill();
      ctx.lineWidth = Math.max(2, scale * 2);
      ctx.strokeStyle = "#12251a";
      ctx.stroke();
      ctx.fillStyle = "#14271c";
      ctx.font = `700 ${Math.max(10, 11 * scale)}px ui-sans-serif,system-ui,sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(p.shortLabel || p.label || String(i + 1), 0, .3 * scale);
      ctx.restore();
    });
    overlayCanvas.dataset.manualGridActive = "true";
    overlayCanvas.dataset.manualGridSize = String(ui.boardSize);
    overlayCanvas.dataset.manualGridAnchorCount = String(ui.anchors.length);
    overlayCanvas.dataset.manualGridAnchorPositions = JSON.stringify(ui.anchors.map(p => [Number(p.x), Number(p.y)]));
    overlayCanvas.dataset.manualGridFitRmse = ui.calibration ? String(ui.calibration.diagnostics.reprojection_rmse_px) : "";
    overlayCanvas.dataset.manualGridDistortion = ui.calibration ? JSON.stringify(ui.calibration.distortion) : "";
    const activeIndex = ui.dragIndex >= 0 ? ui.dragIndex : ui.hoverIndex;
    const activeAnchor = activeIndex >= 0 ? ui.anchors[activeIndex] : null;
    overlayCanvas.title = activeAnchor
      ? (activeAnchor.kind === "corner"
        ? `${activeAnchor.label}: drag onto the outermost physical grid intersection.`
        : `${activeAnchor.label}: drag onto this actual physical grid intersection. The fitted camera model uses every edge observation to estimate lens distortion.`)
      : "Drag the four yellow corner handles to the outermost physical grid intersections. Drag the sixteen cyan T/R/B/L edge controls onto the corresponding visible intersections. All twenty observations jointly fit perspective and Brown–Conrady radial/tangential distortion.";
    overlayCanvas.setAttribute("aria-label", overlayCanvas.title);
    overlayCanvas.style.cursor = ui.dragIndex >= 0 ? "grabbing" : (ui.hoverIndex >= 0 ? "grab" : "crosshair");
  }

  function hideLoupe() {
    if (hasLoupe) loupe.hidden = true;
  }

  function positionLoupe(event) {
    if (!hasLoupe || !event) return;
    const hostRect = host.getBoundingClientRect();
    const width = loupe.offsetWidth || 212, height = loupe.offsetHeight || 228;
    const px = event.clientX - hostRect.left, py = event.clientY - hostRect.top;
    let left = px + 20;
    if (left + width > hostRect.width - 8) left = px - width - 20;
    let top = py - height * .45;
    top = clamp(top, 8, Math.max(8, hostRect.height - height - 8));
    left = clamp(left, 8, Math.max(8, hostRect.width - width - 8));
    loupe.style.left = `${left}px`;
    loupe.style.top = `${top}px`;
    loupe.hidden = false;
  }

  function drawLoupeGrid(sx, sy, sourceW, sourceH) {
    if (!ui.calibration) return;
    const n = ui.boardSize, params = ui.calibration.params;
    const map = point => [
      (point[0] - sx) * loupeWidth / sourceW,
      (point[1] - sy) * loupeHeight / sourceH,
    ];
    const segments = Math.max(24, n * 3);
    loupeCtx.save();
    loupeCtx.lineCap = "round";
    loupeCtx.lineJoin = "round";
    for (let fixed = 0; fixed < n; fixed++) {
      for (const axis of ["row", "col"]) {
        loupeCtx.beginPath();
        for (let i = 0; i <= segments; i++) {
          const variable = (n - 1) * i / segments;
          const source = sourceFromDetector(projectManualGridPoint(
            params, axis === "row" ? variable : fixed, axis === "row" ? fixed : variable));
          const q = map(source);
          if (!q.every(Number.isFinite)) continue;
          if (i === 0) loupeCtx.moveTo(q[0], q[1]); else loupeCtx.lineTo(q[0], q[1]);
        }
        loupeCtx.lineWidth = 3.2;
        loupeCtx.strokeStyle = "rgba(8,24,14,.82)";
        loupeCtx.stroke();
        loupeCtx.lineWidth = 1.35;
        loupeCtx.strokeStyle = "rgba(255,215,75,.96)";
        loupeCtx.stroke();
      }
    }
    loupeCtx.restore();
  }

  function makeLoupeView(anchor) {
    const rect = imageCanvas.getBoundingClientRect();
    const sourcePerCss = imageCanvas.width / Math.max(1, rect.width);
    const sourceW = loupeWidth / Math.max(1, zoom) * sourcePerCss;
    const sourceH = loupeHeight / Math.max(1, zoom) * sourcePerCss;
    return {
      sx: clamp(anchor.x - sourceW / 2, 0, Math.max(0, imageCanvas.width - sourceW)),
      sy: clamp(anchor.y - sourceH / 2, 0, Math.max(0, imageCanvas.height - sourceH)),
      sourceW, sourceH,
    };
  }

  function drawLoupe(anchor, event, index, suppliedView = null) {
    if (!hasLoupe || !anchor || !event || !imageCanvas.width || !imageCanvas.height) {
      hideLoupe();
      return;
    }
    const view = suppliedView || (ui.dragIndex === index && ui.dragLoupeView ? ui.dragLoupeView : makeLoupeView(anchor));
    const {sx, sy, sourceW, sourceH} = view;
    loupeCtx.clearRect(0, 0, loupeWidth, loupeHeight);
    loupeCtx.imageSmoothingEnabled = true;
    loupeCtx.imageSmoothingQuality = "high";
    loupeCtx.drawImage(imageCanvas, sx, sy, sourceW, sourceH, 0, 0, loupeWidth, loupeHeight);
    drawLoupeGrid(sx, sy, sourceW, sourceH);

    const map = p => [(p.x - sx) * loupeWidth / sourceW, (p.y - sy) * loupeHeight / sourceH];
    ui.anchors.forEach((p, i) => {
      const q = map(p);
      if (!q.every(Number.isFinite) || q[0] < -12 || q[1] < -12 || q[0] > loupeWidth + 12 || q[1] > loupeHeight + 12) return;
      const target = i === index;
      loupeCtx.save();
      loupeCtx.beginPath();
      loupeCtx.arc(q[0], q[1], target ? 10 : 4.5, 0, Math.PI * 2);
      loupeCtx.fillStyle = target ? "rgba(255,255,255,.96)" : (p.kind === "corner" ? "#ffd45a" : "#44d7d0");
      loupeCtx.fill();
      loupeCtx.lineWidth = target ? 3 : 1.5;
      loupeCtx.strokeStyle = target ? "#e03a32" : "#12251a";
      loupeCtx.stroke();
      if (target) {
        loupeCtx.lineWidth = 1.5;
        loupeCtx.strokeStyle = "rgba(255,255,255,.96)";
        loupeCtx.beginPath();
        loupeCtx.moveTo(q[0] - 23, q[1]); loupeCtx.lineTo(q[0] + 23, q[1]);
        loupeCtx.moveTo(q[0], q[1] - 23); loupeCtx.lineTo(q[0], q[1] + 23);
        loupeCtx.stroke();
        loupeCtx.fillStyle = "#14271a";
        loupeCtx.font = "700 11px ui-sans-serif,system-ui,sans-serif";
        loupeCtx.textAlign = "center"; loupeCtx.textBaseline = "middle";
        loupeCtx.fillText(p.shortLabel || String(i + 1), q[0], q[1]);
      }
      loupeCtx.restore();
    });
    const label = anchor.shortLabel || anchor.label || `Control ${index + 1}`;
    const action = ui.dragIndex === index ? "DRAG" : "SELECT / DRAG";
    loupeLabel.textContent = `${action} ${label} · ${anchor.kind === "corner" ? "corner" : "edge control"} · x ${Math.round(anchor.x)}, y ${Math.round(anchor.y)}`;
    loupe.dataset.targetAnchorId = anchor.id || String(index);
    loupe.dataset.targetIndex = String(index);
    loupe.dataset.zoom = String(zoom);
    loupe.dataset.dragInput = ui.dragIndex === index ? ui.dragInputMode : "photo-or-handle";
    if (!(ui.dragIndex === index && ui.dragLoupeView)) positionLoupe(event);
  }

  function nearest(event) {
    return nearestManualGridAnchor(
      event.clientX, event.clientY, ui.anchors,
      imageCanvas.getBoundingClientRect(), imageCanvas.width, imageCanvas.height, 23);
  }

  function pointerDown(event) {
    if (!ui.active || event.button !== 0) return;
    const index = nearest(event);
    if (index < 0) return;
    ui.dragIndex = index; ui.pointerId = event.pointerId;
    ui.dragLoupeView = null;
    ui.dragOriginClient = null;
    ui.dragOriginAnchor = null;
    try { overlayCanvas.setPointerCapture(event.pointerId); } catch { /* optional browser API */ }
    render();
    if (hasLoupe) {
      positionLoupe(event);
      ui.dragLoupeView = makeLoupeView(ui.anchors[index]);
      drawLoupe(ui.anchors[index], event, index, ui.dragLoupeView);
    }
    beginDragInputSegment(event, dragInputModeAt(event));
    event.preventDefault();
  }

  function pointerMove(event) {
    if (!ui.active) return;
    if (ui.dragIndex >= 0 && (ui.pointerId === null || ui.pointerId === event.pointerId)) {
      const point = sourcePoint(event);
      if (!point) return;
      ui.anchors[ui.dragIndex] = { ...ui.anchors[ui.dragIndex], x: point[0], y: point[1] };
      render();
      drawLoupe(ui.anchors[ui.dragIndex], event, ui.dragIndex, ui.dragLoupeView);
      onChange({ anchors: getAnchors(), calibration: getCalibration(), fitError: ui.fitError, dragging: true, index: ui.dragIndex });
      event.preventDefault();
      return;
    }
    const hit = nearest(event);
    if (hit !== ui.hoverIndex) { ui.hoverIndex = hit; render(); }
    if (hit >= 0) drawLoupe(ui.anchors[hit], event, hit); else hideLoupe();
  }

  function pointerUp(event) {
    if (ui.dragIndex < 0 || (ui.pointerId !== null && event.pointerId !== ui.pointerId)) return;
    const index = ui.dragIndex;
    try { if (overlayCanvas.hasPointerCapture(event.pointerId)) overlayCanvas.releasePointerCapture(event.pointerId); } catch { /* optional browser API */ }
    ui.dragIndex = -1; ui.pointerId = null; ui.dragLoupeView = null;
    ui.dragOriginClient = null; ui.dragOriginAnchor = null; ui.dragInputMode = "photo";
    ui.hoverIndex = index;
    render();
    if (ui.hoverIndex >= 0) drawLoupe(ui.anchors[ui.hoverIndex], event, ui.hoverIndex); else hideLoupe();
    onChange({ anchors: getAnchors(), calibration: getCalibration(), fitError: ui.fitError, dragging: false, index });
  }

  overlayCanvas.addEventListener("pointerdown", pointerDown);
  overlayCanvas.addEventListener("pointermove", pointerMove);
  overlayCanvas.addEventListener("pointerup", pointerUp);
  overlayCanvas.addEventListener("pointercancel", pointerUp);
  overlayCanvas.addEventListener("lostpointercapture", () => {
    ui.dragIndex = -1; ui.pointerId = null; ui.dragLoupeView = null;
    ui.dragOriginClient = null; ui.dragOriginAnchor = null; ui.dragInputMode = "photo";
    render(); hideLoupe();
  });
  overlayCanvas.addEventListener("pointerleave", () => { if (ui.dragIndex < 0) { ui.hoverIndex = -1; render(); hideLoupe(); } });

  function setAnchors(anchors) {
    if (!Array.isArray(anchors) || anchors.length !== 20) throw new Error("Manual grid requires four corner and sixteen edge controls.");
    ui.anchors = anchors.map(p => ({ ...p }));
    render();
    onChange({ anchors: getAnchors(), calibration: getCalibration(), fitError: ui.fitError, dragging: false });
  }
  function seed(boardSize, corners) {
    ui.boardSize = Number(boardSize);
    setAnchors(seedManualGridFromRegion(ui.boardSize, corners));
  }
  function setBoardSize(n) {
    n = Number(n);
    ui.boardSize = n;
    // Keep every manually measured pixel location. Only canonical board
    // intersection labels change when the user changes 9/13/19 board size.
    if (ui.anchors.length === 20) ui.anchors = remapManualGridAnchorSize(ui.anchors, n);
    render();
    onChange({ anchors: getAnchors(), calibration: getCalibration(), fitError: ui.fitError, dragging: false });
  }
  function resetCameraDistortion() {
    if (ui.anchors.length !== 20) throw new Error("Initialize the manual grid before resetting camera distortion.");
    const straight = resetManualGridCameraAnchors(ui.boardSize, ui.anchors);
    // Only edge observations move; user-placed corner coordinates are fixed.
    setAnchors(straight, null);
    return getAnchors();
  }
  function getCalibration() { return ui.calibration; }
  function getAnchors() { return ui.anchors.map(p => ({ ...p })); }
  function setActive(active) { ui.active = Boolean(active); overlayCanvas.hidden = !ui.active; render(); if (!ui.active) hideLoupe(); }
  function isActive() { return ui.active; }
  function getFitError() { return ui.fitError; }

  return { render, seed, setAnchors, setBoardSize, resetCameraDistortion, getCalibration, getAnchors, setActive, isActive, getFitError };
}
