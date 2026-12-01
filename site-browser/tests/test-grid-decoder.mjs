// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import {
  brownDistortPoint, getHomography4, extractHeatmapPeaks, decodeGlobalLattice,
  fitDistortionAwareGrid,
} from '../grid-decoder.mjs';

function makeSyntheticBoard(n, seed) {
  // Different oblique quadrilaterals for each board size, in the same 512px
  // detector coordinate system used by the production Python implementation.
  const quads = {
    9:  [[92, 76], [414, 96], [438, 420], [70, 394]],
    13: [[64, 86], [456, 56], [438, 452], [82, 426]],
    19: [[48, 62], [470, 84], [448, 460], [66, 438]],
  };
  const H = getHomography4([[0,0],[n-1,0],[n-1,n-1],[0,n-1]], quads[n]);
  const d = {k1:0.035,k2:-0.012,p1:0.001,p2:-0.0007};
  const truth = [];
  for (let r=0;r<n;r++) for (let c=0;c<n;c++) {
    const den=H[6]*c+H[7]*r+H[8];
    const ideal=[(H[0]*c+H[1]*r+H[2])/den,(H[3]*c+H[4]*r+H[5])/den];
    truth.push(brownDistortPoint(ideal,d));
  }
  const probability = new Float32Array(256*256);
  for (const [x,y] of truth) {
    const hx=x/2,hy=y/2,cx=Math.round(hx),cy=Math.round(hy);
    for(let yy=cy-2;yy<=cy+2;yy++) for(let xx=cx-2;xx<=cx+2;xx++) {
      if(xx<0||xx>=256||yy<0||yy>=256)continue;
      const g=Math.exp(-((xx-hx)**2+(yy-hy)**2)/(2*.43*.43));
      const idx=yy*256+xx;probability[idx]=Math.max(probability[idx],.96*g);
    }
  }
  // Deterministic low-level clutter simulates weak false responses without
  // introducing nondeterministic CI failures.
  let s=seed>>>0;
  const rand=()=>{s=(1664525*s+1013904223)>>>0;return s/4294967296;};
  for(let i=0;i<n*n*2;i++){
    const x=8+Math.floor(rand()*240),y=8+Math.floor(rand()*240),v=.018+rand()*.035;
    const idx=y*256+x;probability[idx]=Math.max(probability[idx],v);
  }
  return {probability,truth,distortion:d};
}

for (const n of [9,13,19]) {
  const {probability,truth}=makeSyntheticBoard(n,0x19a34+n);
  const budget=Math.max(162,2*n*n);
  const peaks=extractHeatmapPeaks(probability,256,256,.035,budget);
  assert.ok(peaks.xy.length>=n*n,`${n}x${n}: candidate extraction lost true peaks (${peaks.xy.length}/${n*n})`);
  const decoded=decodeGlobalLattice({
    probability,boardSize:n,threshold:.035,peakBudget:budget,preExtracted:peaks,
    roiPolygonCanvas:[[30,35],[490,35],[490,485],[30,485]],
  });
  assert.equal(decoded.diagnostics.failure,undefined,`${n}x${n}: ${decoded.diagnostics.failure}`);
  assert.ok(decoded.points.length>=Math.ceil(n*n*.95),`${n}x${n}: decoded only ${decoded.points.length}/${n*n}`);
  const fit=fitDistortionAwareGrid(decoded.points);
  assert.ok(fit.diagnostics.reprojection_rmse_px<1.8,`${n}x${n}: fit RMSE ${fit.diagnostics.reprojection_rmse_px}`);
  assert.ok(fit.diagnostics.inlier_fraction>.95,`${n}x${n}: inlier fraction ${fit.diagnostics.inlier_fraction}`);
  assert.ok(fit.distortion && Number.isFinite(fit.distortion.k1),`${n}x${n}: no finite distortion fit`);
  console.log(`${n}x${n}: peaks=${peaks.xy.length}, assigned=${decoded.points.length}/${n*n}, support=${decoded.diagnostics.grid_support_fraction.toFixed(3)}, rmse=${fit.diagnostics.reprojection_rmse_px.toFixed(3)}px`);
}

// A harder 19x19 case with missing detections and stronger clutter. This checks
// that unique-support matching and robust refitting do not need every line
// intersection to be visible or detected.
{
  const n=19,quad=[[48,62],[470,84],[448,460],[66,438]];
  const H=getHomography4([[0,0],[n-1,0],[n-1,n-1],[0,n-1]],quad);
  const d={k1:.08,k2:-.025,p1:.002,p2:-.0015};
  let seed=26103;const rand=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};
  const probability=new Float32Array(256*256);let visible=0;
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    if(rand()<.15)continue;
    const z=H[6]*c+H[7]*r+H[8];
    const p=brownDistortPoint([(H[0]*c+H[1]*r+H[2])/z,(H[3]*c+H[4]*r+H[5])/z],d);
    const x=p[0]/2,y=p[1]/2,cx=Math.round(x),cy=Math.round(y);visible++;
    for(let yy=cy-2;yy<=cy+2;yy++)for(let xx=cx-2;xx<=cx+2;xx++)
      if(xx>=0&&xx<256&&yy>=0&&yy<256){const v=.94*Math.exp(-((xx-x)**2+(yy-y)**2)/(2*.5*.5));probability[yy*256+xx]=Math.max(probability[yy*256+xx],v);}
  }
  for(let i=0;i<220;i++){
    const x=4+Math.floor(rand()*248),y=4+Math.floor(rand()*248),amp=.10+rand()*.22;
    for(let yy=y-1;yy<=y+1;yy++)for(let xx=x-1;xx<=x+1;xx++)
      if(xx>=0&&xx<256&&yy>=0&&yy<256){const v=amp*Math.exp(-((xx-x)**2+(yy-y)**2)/2);probability[yy*256+xx]=Math.max(probability[yy*256+xx],v);}
  }
  const peaks=extractHeatmapPeaks(probability,256,256,.035,722);
  const decoded=decodeGlobalLattice({probability,boardSize:n,threshold:.035,peakBudget:722,preExtracted:peaks,
    roiPolygonCanvas:[[35,35],[485,35],[485,485],[35,485]]});
  assert.equal(decoded.diagnostics.failure,undefined,`cluttered 19x19: ${decoded.diagnostics.failure}`);
  assert.ok(decoded.points.length>=Math.ceil(n*n*.82),`cluttered 19x19: only ${decoded.points.length}/${n*n} assignments`);
  assert.ok(decoded.diagnostics.grid_support_fraction>.80,`cluttered 19x19 support ${decoded.diagnostics.grid_support_fraction}`);
  const fit=fitDistortionAwareGrid(decoded.points);
  assert.ok(fit.diagnostics.reprojection_rmse_px<1.5,`cluttered 19x19 fit RMSE ${fit.diagnostics.reprojection_rmse_px}`);
  assert.ok(fit.diagnostics.inlier_fraction>.95,`cluttered 19x19 inlier fraction ${fit.diagnostics.inlier_fraction}`);
  console.log(`19x19 clutter test: visible=${visible}, peaks=${peaks.xy.length}, assigned=${decoded.points.length}, support=${decoded.diagnostics.grid_support_fraction.toFixed(3)}, rmse=${fit.diagnostics.reprojection_rmse_px.toFixed(3)}px`);
}
