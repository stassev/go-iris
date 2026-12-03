// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

export const MIN_DISTRACTION_FREE_ZOOM = 1;
export const MAX_DISTRACTION_FREE_ZOOM = 4;
function finite(v,n){const x=Number(v);if(!Number.isFinite(x))throw new TypeError(`${n} must be finite.`);return x;}
function point(v,n){if(!v||typeof v!=="object")throw new TypeError(`${n} must be a point.`);return{x:finite(v.x,`${n}.x`),y:finite(v.y,`${n}.y`)};}
function rect(v){
  if(!v||typeof v!=="object")throw new TypeError("viewport must be a rectangle.");
  const r={left:finite(v.left,"viewport.left"),top:finite(v.top,"viewport.top"),width:finite(v.width,"viewport.width"),height:finite(v.height,"viewport.height")};
  if(r.width<=0||r.height<=0)throw new RangeError("viewport dimensions must be positive.");return r;
}
function distance(a,b){return Math.hypot(b.x-a.x,b.y-a.y);}
function midpoint(a,b){return{x:(a.x+b.x)/2,y:(a.y+b.y)/2};}
function clamp(v,min,max){return Math.max(min,Math.min(max,v));}

/** Start a pinch while preserving the board point beneath the two-finger midpoint. */
export function beginDistractionFreePinch({first,second,viewport,fitSize,zoom=MIN_DISTRACTION_FREE_ZOOM,panX=0,panY=0}){
  const a=point(first,"first"),b=point(second,"second"),r=rect(viewport);
  const base=finite(fitSize,"fitSize"),scale=finite(zoom,"zoom"),x=finite(panX,"panX"),y=finite(panY,"panY");
  if(base<=0)throw new RangeError("fitSize must be positive.");
  if(scale<MIN_DISTRACTION_FREE_ZOOM||scale>MAX_DISTRACTION_FREE_ZOOM)throw new RangeError("zoom must be between the supported zoom limits.");
  const span=distance(a,b);if(span<1)throw new RangeError("pinch pointers must be at least one pixel apart.");
  const mid=midpoint(a,b),size=base*scale;
  return{startDistance:span,startZoom:scale,anchorX:(mid.x-(r.left+r.width/2+x))/size,anchorY:(mid.y-(r.top+r.height/2+y))/size};
}

/** Update pinch scale and pan, clamping movement so the viewport stays covered. */
export function updateDistractionFreePinch(pinch,{first,second,viewport,fitSize,minZoom=MIN_DISTRACTION_FREE_ZOOM,maxZoom=MAX_DISTRACTION_FREE_ZOOM}){
  if(!pinch||typeof pinch!=="object")throw new TypeError("pinch state is required.");
  const a=point(first,"first"),b=point(second,"second"),r=rect(viewport);
  const base=finite(fitSize,"fitSize"),min=finite(minZoom,"minZoom"),max=finite(maxZoom,"maxZoom");
  if(base<=0)throw new RangeError("fitSize must be positive.");
  if(min<MIN_DISTRACTION_FREE_ZOOM||max>MAX_DISTRACTION_FREE_ZOOM||min>max)throw new RangeError("zoom limits are outside the supported range.");
  const span=distance(a,b);if(span<1)throw new RangeError("pinch pointers must be at least one pixel apart.");
  const mid=midpoint(a,b),zoom=clamp(pinch.startZoom*span/pinch.startDistance,min,max),size=base*zoom;
  const rawX=mid.x-(r.left+r.width/2)-pinch.anchorX*size,rawY=mid.y-(r.top+r.height/2)-pinch.anchorY*size;
  const maxX=Math.max(0,(size-r.width)/2),maxY=Math.max(0,(size-r.height)/2);
  return{zoom,panX:clamp(rawX,-maxX,maxX),panY:clamp(rawY,-maxY,maxY)};
}


/** Record the finger and current board translation for a one-finger pan. */
export function beginDistractionFreePan({ point: start, panX = 0, panY = 0 }) {
  const p = point(start, "point");
  return {
    startX: p.x,
    startY: p.y,
    startPanX: finite(panX, "panX"),
    startPanY: finite(panY, "panY"),
  };
}

/**
 * Translate a zoomed board by the finger's movement. Movement is clamped at
 * board edges, but the moved flag follows finger travel so a drag never
 * becomes an accidental stone-placement click, even when an edge is reached.
 */
export function updateDistractionFreePan(gesture, {
  point: current, viewport, fitSize, zoom,
  movementThresholdPx = 5,
}) {
  if (!gesture || typeof gesture !== "object") throw new TypeError("pan gesture is required.");
  const p = point(current, "point");
  const r = viewportRect({ left: 0, top: 0, ...viewport });
  const base = finite(fitSize, "fitSize");
  const scale = finite(zoom, "zoom");
  const threshold = finite(movementThresholdPx, "movementThresholdPx");
  if (base <= 0 || scale < MIN_DISTRACTION_FREE_ZOOM || scale > MAX_DISTRACTION_FREE_ZOOM)
    throw new RangeError("board size and zoom must be positive and within the supported zoom limits.");
  if (threshold < 0) throw new RangeError("movementThresholdPx must be non-negative.");
  const dx = p.x - gesture.startX;
  const dy = p.y - gesture.startY;
  const boardSize = base * scale;
  const maxPanX = Math.max(0, (boardSize - r.width) / 2);
  const maxPanY = Math.max(0, (boardSize - r.height) / 2);
  return {
    panX: clamp(gesture.startPanX + dx, -maxPanX, maxPanX),
    panY: clamp(gesture.startPanY + dy, -maxPanY, maxPanY),
    moved: Math.hypot(dx, dy) >= threshold,
  };
}

/** True only when the enlarged board actually overflows the visible viewport. */
export function distractionFreeBoardCanPan({ viewport, fitSize, zoom = MIN_DISTRACTION_FREE_ZOOM }) {
  const r = viewportRect({ left: 0, top: 0, ...viewport });
  const boardSize = finite(fitSize, "fitSize") * finite(zoom, "zoom");
  if (boardSize <= 0) throw new RangeError("fitSize and zoom must produce a positive board size.");
  return boardSize > r.width + 1 || boardSize > r.height + 1;
}
