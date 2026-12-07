// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
/* Shared four-point ROI editor for Go-Board-Fellow-NN.
 * Click to add approximate ROI vertices, drag numbered handles to refine them,
 * and use the live 4x loupe to place each point precisely on a downscaled photo.
 * The dark region is a translucent overlay outside the polygon; source pixels
 * are never modified by this editor.
 */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function orderRoiQuad(points) {
  if (!Array.isArray(points) || points.length !== 4) throw new Error("ROI requires four points.");
  const p = points.map(q => [Number(q[0]), Number(q[1])]);
  if (!p.every(q => q.every(Number.isFinite))) throw new Error("ROI coordinates must be finite.");
  const center = [p.reduce((s, q) => s + q[0], 0) / 4, p.reduce((s, q) => s + q[1], 0) / 4];
  p.sort((a, b) => Math.atan2(a[1] - center[1], a[0] - center[0]) - Math.atan2(b[1] - center[1], b[0] - center[0]));
  const area = p.reduce((s, q, i) => { const z = p[(i + 1) % 4]; return s + q[0] * z[1] - z[0] * q[1]; }, 0);
  if (Math.abs(area) < 100) throw new Error("ROI quadrilateral is too small or degenerate.");
  const turns = p.map((q, i) => {
    const a = p[(i + 1) % 4], b = p[(i + 2) % 4];
    return (a[0] - q[0]) * (b[1] - a[1]) - (a[1] - q[1]) * (b[0] - a[0]);
  });
  if (!(turns.every(v => v > 1e-3) || turns.every(v => v < -1e-3))) {
    throw new Error("ROI points must form a convex quadrilateral.");
  }
  return p;
}

export function mapClientToImage(clientX, clientY, rect, imageWidth, imageHeight) {
  if (!rect || !(rect.width > 0) || !(rect.height > 0)) return null;
  return [
    clamp((clientX - rect.left) * imageWidth / rect.width, 0, imageWidth - 1),
    clamp((clientY - rect.top) * imageHeight / rect.height, 0, imageHeight - 1),
  ];
}

export function nearestRoiHandle(clientX, clientY, points, rect, imageWidth, imageHeight, radiusCssPx = 19) {
  if (!points?.length || !rect || !(rect.width > 0) || !(rect.height > 0)) return -1;
  let best = -1, bestD2 = radiusCssPx * radiusCssPx;
  for (let i = 0; i < points.length; i++) {
    const px = rect.left + points[i][0] * rect.width / imageWidth;
    const py = rect.top + points[i][1] * rect.height / imageHeight;
    const d2 = (clientX - px) ** 2 + (clientY - py) ** 2;
    if (d2 <= bestD2) { bestD2 = d2; best = i; }
  }
  return best;
}

export function createRoiEditor({
  imageCanvas, overlayCanvas, host, loupe, loupeCanvas, loupeLabel,
  getPoints, setPoints, getImage, isSelecting, setSelecting, onChange = () => {},
  zoom = 4,
}) {
  if (!imageCanvas || !overlayCanvas || !host || !loupe || !loupeCanvas || !loupeLabel) {
    throw new Error("ROI editor is missing required canvas or loupe elements.");
  }
  const ctx = overlayCanvas.getContext("2d");
  const loupeCtx = loupeCanvas.getContext("2d");
  const loupeWidth = loupeCanvas.width, loupeHeight = loupeCanvas.height;
  const state = { dragIndex: -1, pointerId: null, moved: false, suppressClick: false, hoverIndex: -1, pointerInside: false };

  function imagePoint(event) {
    const rect = imageCanvas.getBoundingClientRect();
    return mapClientToImage(event.clientX, event.clientY, rect, imageCanvas.width, imageCanvas.height);
  }

  function nearest(event) {
    const rect = imageCanvas.getBoundingClientRect();
    return nearestRoiHandle(event.clientX, event.clientY, getPoints(), rect, imageCanvas.width, imageCanvas.height);
  }

  function render() {
    if (!imageCanvas.width || !imageCanvas.height) return;
    if (overlayCanvas.width !== imageCanvas.width || overlayCanvas.height !== imageCanvas.height) {
      overlayCanvas.width = imageCanvas.width;
      overlayCanvas.height = imageCanvas.height;
    }
    const w = overlayCanvas.width, h = overlayCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const points = getPoints() || [];
    const rect = imageCanvas.getBoundingClientRect();
    const scale = rect.width > 0 ? w / rect.width : 1;
    const line = Math.max(1.5 * scale, 1);
    const radius = 9.5 * scale;

    let polygon = null;
    if (points.length === 4) {
      try { polygon = orderRoiQuad(points); } catch { polygon = null; }
    }
    if (polygon) {
      // Even-odd fill leaves the ROI untouched and shades only the outside.
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, w, h);
      ctx.moveTo(polygon[0][0], polygon[0][1]);
      for (let i = 1; i < polygon.length; i++) ctx.lineTo(polygon[i][0], polygon[i][1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(8, 14, 10, 0.36)";
      ctx.fill("evenodd");
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      polygon.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
      ctx.closePath();
      ctx.lineWidth = line * 2.25;
      ctx.strokeStyle = "rgba(15, 24, 17, 0.76)";
      ctx.stroke();
      ctx.lineWidth = line;
      ctx.strokeStyle = "#ffd45a";
      ctx.stroke();
      ctx.restore();
    } else if (points.length > 1) {
      ctx.save();
      ctx.beginPath();
      points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
      ctx.setLineDash([5 * scale, 4 * scale]);
      ctx.lineWidth = line;
      ctx.strokeStyle = "#ffd45a";
      ctx.stroke();
      ctx.restore();
    }

    points.forEach((p, i) => {
      const active = i === state.dragIndex || i === state.hoverIndex;
      ctx.save();
      ctx.beginPath();
      ctx.arc(p[0], p[1], radius + (active ? 2.5 * scale : 0), 0, Math.PI * 2);
      ctx.fillStyle = active ? "#fffdf4" : "#ffd45a";
      ctx.fill();
      ctx.lineWidth = 2.1 * scale;
      ctx.strokeStyle = "#17271d";
      ctx.stroke();
      ctx.fillStyle = "#17271d";
      ctx.font = `700 ${Math.max(10, 11.5 * scale)}px ui-sans-serif, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(i + 1), p[0], p[1] + .2 * scale);
      ctx.restore();
    });

    imageCanvas.dataset.roiPoints = JSON.stringify(points.map(p => p.map(v => Math.round(v * 10) / 10)));
    imageCanvas.dataset.roiCount = String(points.length);
    imageCanvas.dataset.dragIndex = String(state.dragIndex);
    imageCanvas.dataset.roiSelecting = String(Boolean(isSelecting()));
    imageCanvas.style.cursor = state.dragIndex >= 0 ? "grabbing" : (state.hoverIndex >= 0 ? "grab" : (isSelecting() ? "crosshair" : "default"));
  }

  function drawLoupe(point, event, targetIndex = -1) {
    if (!point || !getImage()) { hideLoupe(); return; }
    const image = getImage();
    const rect = imageCanvas.getBoundingClientRect();
    // Keep the loupe's horizontal and vertical zoom consistent with the
    // displayed canvas dimensions, then shift its source window at image edges.
    // The target must move within this shifted window; it is not always at centre.
    const sourcePerCssX = imageCanvas.width / Math.max(1, rect.width);
    const sourcePerCssY = imageCanvas.height / Math.max(1, rect.height);
    const sourceW = Math.min(imageCanvas.width, loupeWidth / zoom * sourcePerCssX);
    const sourceH = Math.min(imageCanvas.height, loupeHeight / zoom * sourcePerCssY);
    const sx = clamp(point[0] - sourceW / 2, 0, Math.max(0, imageCanvas.width - sourceW));
    const sy = clamp(point[1] - sourceH / 2, 0, Math.max(0, imageCanvas.height - sourceH));
    loupeCtx.clearRect(0, 0, loupeWidth, loupeHeight);
    loupeCtx.imageSmoothingEnabled = true;
    loupeCtx.imageSmoothingQuality = "high";
    loupeCtx.drawImage(imageCanvas, sx, sy, sourceW, sourceH, 0, 0, loupeWidth, loupeHeight);

    // The source crop can no longer stay centred on the pointer near a photo
    // edge. Map the pointer into the shifted crop so the crosshair still marks
    // the exact selected image coordinate instead of falsely remaining centred.
    const cx = clamp((point[0] - sx) * loupeWidth / sourceW, 0, loupeWidth);
    const cy = clamp((point[1] - sy) * loupeHeight / sourceH, 0, loupeHeight);
    loupe.dataset.roiPreviewCursor = JSON.stringify([cx, cy]);
    loupeCtx.save();
    loupeCtx.lineCap = "square";
    loupeCtx.lineWidth = 4;
    loupeCtx.strokeStyle = "rgba(255,255,255,.94)";
    loupeCtx.beginPath(); loupeCtx.moveTo(cx - 23, cy); loupeCtx.lineTo(cx + 23, cy); loupeCtx.moveTo(cx, cy - 23); loupeCtx.lineTo(cx, cy + 23); loupeCtx.stroke();
    loupeCtx.lineWidth = 1.6;
    loupeCtx.strokeStyle = "#14271a";
    loupeCtx.beginPath(); loupeCtx.moveTo(cx - 23, cy); loupeCtx.lineTo(cx + 23, cy); loupeCtx.moveTo(cx, cy - 23); loupeCtx.lineTo(cx, cy + 23); loupeCtx.stroke();
    loupeCtx.beginPath(); loupeCtx.arc(cx, cy, 5.5, 0, Math.PI * 2); loupeCtx.fillStyle = "#fff"; loupeCtx.fill();
    loupeCtx.lineWidth = 1.6; loupeCtx.strokeStyle = "#14271a"; loupeCtx.stroke();
    loupeCtx.restore();

    const points = getPoints() || [];
    // Show the already placed 4-gon vertices in the same zoomed source crop,
    // with numeric labels and connecting edges, so each new click is spatially
    // meaningful relative to the points placed before it.
    const mapPoint = p => [(p[0] - sx) * loupeWidth / sourceW, (p[1] - sy) * loupeHeight / sourceH];
    if (points.length > 1) {
      loupeCtx.save();
      loupeCtx.beginPath();
      points.forEach((p, i) => { const q = mapPoint(p); if (i === 0) loupeCtx.moveTo(q[0], q[1]); else loupeCtx.lineTo(q[0], q[1]); });
      if (points.length === 4) loupeCtx.closePath();
      loupeCtx.lineWidth = 2.2; loupeCtx.strokeStyle = "rgba(255,210,65,.98)";
      loupeCtx.setLineDash([5, 3]); loupeCtx.stroke(); loupeCtx.restore();
    }
    points.forEach((p, i) => {
      const q = mapPoint(p);
      if (q[0] < -14 || q[1] < -14 || q[0] > loupeWidth + 14 || q[1] > loupeHeight + 14) return;
      loupeCtx.save();
      loupeCtx.beginPath(); loupeCtx.arc(q[0], q[1], 8, 0, Math.PI * 2);
      loupeCtx.fillStyle = i === targetIndex ? "#fff" : "#ffd45a"; loupeCtx.fill();
      loupeCtx.lineWidth = 2; loupeCtx.strokeStyle = i === targetIndex ? "#e03a32" : "#17271c"; loupeCtx.stroke();
      loupeCtx.fillStyle = "#14271a"; loupeCtx.font = "700 10px ui-sans-serif,system-ui,sans-serif";
      loupeCtx.textAlign = "center"; loupeCtx.textBaseline = "middle"; loupeCtx.fillText(String(i + 1), q[0], q[1]);
      loupeCtx.restore();
    });
    loupe.dataset.roiPreviewPoints = JSON.stringify(points.map(p => p.map(v => Math.round(v * 10) / 10)));
    loupe.dataset.roiPreviewCount = String(points.length);
    let action;
    if (targetIndex >= 0) action = `DRAG POINT ${targetIndex + 1}`;
    else if (isSelecting() && points.length < 4) action = `PLACE POINT ${points.length + 1} / 4`;
    else action = "POINT PLACEMENT PREVIEW";
    loupeLabel.textContent = `${action} · x ${Math.round(point[0])}, y ${Math.round(point[1])}`;

    const hostRect = host.getBoundingClientRect();
    const width = loupe.offsetWidth || 212, height = loupe.offsetHeight || 228;
    const pointerX = event.clientX - hostRect.left, pointerY = event.clientY - hostRect.top;
    let left = pointerX + 20;
    if (left + width > hostRect.width - 8) left = pointerX - width - 20;
    let top = pointerY - height * .45;
    top = clamp(top, 8, Math.max(8, hostRect.height - height - 8));
    left = clamp(left, 8, Math.max(8, hostRect.width - width - 8));
    loupe.style.left = `${left}px`;
    loupe.style.top = `${top}px`;
    loupe.hidden = false;
  }

  function hideLoupe() { loupe.hidden = true; }

  function pointerDown(event) {
    if (!getImage() || event.button !== 0) return;
    const index = nearest(event);
    if (index < 0) return;
    state.dragIndex = index;
    state.pointerId = event.pointerId;
    state.moved = false;
    state.suppressClick = true;
    try { imageCanvas.setPointerCapture(event.pointerId); } catch { /* browser may not support capture */ }
    const point = imagePoint(event);
    drawLoupe(point, event, index);
    render();
    event.preventDefault();
  }

  function pointerMove(event) {
    if (!getImage()) return;
    state.pointerInside = true;
    const point = imagePoint(event);
    if (state.dragIndex >= 0 && (state.pointerId === null || event.pointerId === state.pointerId)) {
      const old = getPoints();
      const next = old.map(p => [...p]);
      const previous = next[state.dragIndex];
      if (Math.hypot(previous[0] - point[0], previous[1] - point[1]) > 0.05) state.moved = true;
      next[state.dragIndex] = point;
      setPoints(next);
      state.hoverIndex = state.dragIndex;
      render();
      drawLoupe(point, event, state.dragIndex);
      onChange({ type: "drag", index: state.dragIndex, points: next });
      event.preventDefault();
      return;
    }
    const hit = nearest(event);
    if (hit !== state.hoverIndex) { state.hoverIndex = hit; render(); }
    drawLoupe(point, event, hit);
  }

  function pointerUp(event) {
    if (state.dragIndex < 0 || (state.pointerId !== null && event.pointerId !== state.pointerId)) return;
    const index = state.dragIndex;
    try { if (imageCanvas.hasPointerCapture(event.pointerId)) imageCanvas.releasePointerCapture(event.pointerId); } catch { /* ignore */ }
    state.dragIndex = -1;
    state.pointerId = null;
    state.hoverIndex = nearest(event);
    render();
    if (state.moved) onChange({ type: "dragend", index, points: getPoints() });
    // A click event follows pointerup in browsers; consume it so dragging a
    // vertex can never accidentally append another ROI point.
    state.suppressClick = true;
    setTimeout(() => { state.suppressClick = false; }, 180);
  }

  function click(event) {
    if (state.suppressClick) { state.suppressClick = false; return; }
    if (!getImage() || !isSelecting()) return;
    const points = getPoints() || [];
    if (points.length >= 4) return;
    const point = imagePoint(event);
    const next = [...points.map(p => [...p]), point];
    setPoints(next);
    if (next.length === 4) setSelecting(false);
    state.hoverIndex = -1;
    render();
    onChange({ type: "add", index: next.length - 1, points: next });
  }

  function pointerLeave() {
    if (state.dragIndex >= 0) return;
    state.pointerInside = false;
    if (state.hoverIndex !== -1) { state.hoverIndex = -1; render(); }
    hideLoupe();
  }

  imageCanvas.addEventListener("pointerdown", pointerDown);
  imageCanvas.addEventListener("pointermove", pointerMove);
  imageCanvas.addEventListener("pointerup", pointerUp);
  imageCanvas.addEventListener("pointercancel", pointerUp);
  imageCanvas.addEventListener("pointerleave", pointerLeave);
  imageCanvas.addEventListener("click", click);

  const resizeObserver = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => render()) : null;
  resizeObserver?.observe(imageCanvas);

  return {
    render,
    hideLoupe,
    destroy() {
      imageCanvas.removeEventListener("pointerdown", pointerDown);
      imageCanvas.removeEventListener("pointermove", pointerMove);
      imageCanvas.removeEventListener("pointerup", pointerUp);
      imageCanvas.removeEventListener("pointercancel", pointerUp);
      imageCanvas.removeEventListener("pointerleave", pointerLeave);
      imageCanvas.removeEventListener("click", click);
      resizeObserver?.disconnect();
    },
  };
}
