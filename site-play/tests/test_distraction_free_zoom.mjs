// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {beginDistractionFreePinch,updateDistractionFreePinch,MIN_DISTRACTION_FREE_ZOOM,MAX_DISTRACTION_FREE_ZOOM} from "../distraction-free-zoom.mjs";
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
console.log("Distraction-free pinch zoom tests passed.");
