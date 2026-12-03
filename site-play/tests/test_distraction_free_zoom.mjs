// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {beginDistractionFreePinch,updateDistractionFreePinch,beginDistractionFreePan,updateDistractionFreePan,distractionFreeBoardCanPan,MIN_DISTRACTION_FREE_ZOOM,MAX_DISTRACTION_FREE_ZOOM} from "../distraction-free-zoom.mjs";
const viewport={left:0,top:0,width:200,height:200};
const start=beginDistractionFreePinch({first:{x:60,y:100},second:{x:100,y:100},viewport,fitSize:200,zoom:1});
const zoomed=updateDistractionFreePinch(start,{first:{x:40,y:100},second:{x:120,y:100},viewport,fitSize:200});
assert.equal(zoomed.zoom,2);assert.equal(zoomed.panX,20);assert.equal(zoomed.panY,0);
const panned=updateDistractionFreePinch(start,{first:{x:80,y:120},second:{x:160,y:120},viewport,fitSize:200});
assert.equal(panned.zoom,2);assert.equal(panned.panX,60);assert.equal(panned.panY,20);
const outStart=beginDistractionFreePinch({first:{x:50,y:100},second:{x:150,y:100},viewport,fitSize:200,zoom:2});
assert.equal(updateDistractionFreePinch(outStart,{first:{x:25,y:100},second:{x:75,y:100},viewport,fitSize:200}).zoom,MIN_DISTRACTION_FREE_ZOOM);
const maxStart=beginDistractionFreePinch({first:{x:80,y:100},second:{x:120,y:100},viewport,fitSize:200,zoom:3});
assert.equal(updateDistractionFreePinch(maxStart,{first:{x:20,y:100},second:{x:180,y:100},viewport,fitSize:200}).zoom,MAX_DISTRACTION_FREE_ZOOM);
const edgeStart=beginDistractionFreePinch({first:{x:0,y:100},second:{x:20,y:100},viewport,fitSize:200,zoom:2});
assert.equal(updateDistractionFreePinch(edgeStart,{first:{x:-990,y:100},second:{x:-970,y:100},viewport,fitSize:200}).panX,-100);
assert.throws(()=>beginDistractionFreePinch({first:{x:1,y:1},second:{x:1,y:1},viewport,fitSize:200}),/at least one pixel/);
assert.throws(()=>beginDistractionFreePinch({first:{x:1,y:1},second:{x:2,y:2},viewport:{...viewport,width:0},fitSize:200}),/dimensions must be positive/);
// One-finger swipe translates a zoomed board; at fit-to-screen there is
// nowhere to pan, so the UI can reserve a swipe for revealing Exit instead.
assert.equal(distractionFreeBoardCanPan({viewport:{width:200,height:200},fitSize:200,zoom:1}),false);
assert.equal(distractionFreeBoardCanPan({viewport:{width:200,height:200},fitSize:200,zoom:1.01}),true);
assert.equal(distractionFreeBoardCanPan({viewport:{width:200,height:200},fitSize:200,zoom:2}),true);

const panStart=beginDistractionFreePan({point:{x:100,y:100}});
const swipe=updateDistractionFreePan(panStart,{
  point:{x:135,y:75},viewport:{width:200,height:200},fitSize:200,zoom:2,
});
assert.equal(swipe.panX,35,"a rightward swipe drags the board right");
assert.equal(swipe.panY,-25,"an upward swipe drags the board up");
assert.equal(swipe.moved,true,"a deliberate drag is not mistaken for a tap");

const boundedPan=updateDistractionFreePan(panStart,{
  point:{x:500,y:-500},viewport:{width:200,height:200},fitSize:200,zoom:2,
});
assert.equal(boundedPan.panX,100,"single-finger drag clamps at the right board edge");
assert.equal(boundedPan.panY,-100,"single-finger drag clamps at the top board edge");
assert.equal(boundedPan.moved,true,"drag remains consumed after reaching an edge");

const fittedPan=updateDistractionFreePan(panStart,{
  point:{x:130,y:130},viewport:{width:200,height:200},fitSize:200,zoom:1,
});
assert.equal(fittedPan.panX,0);
assert.equal(fittedPan.panY,0);
assert.equal(fittedPan.moved,true,"a swipe on a fitted board can be recognized separately from panning");

console.log("Distraction-free pinch zoom and pan tests passed.");
