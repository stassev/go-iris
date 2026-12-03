// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { detectLegacyStoneBoard, legacyKMeansCluster, legacyRgbToLab } from '../legacy-stone-detector.mjs';

assert.deepEqual(legacyRgbToLab(0,0,0).map(x=>Number(x.toFixed(3))), [0,0,0]);
assert.ok(legacyRgbToLab(255,255,255)[0] > 99.9);

// The upstream implementation's four-cluster k-means must find the dark and
// light clusters even when their samples are not contiguous in the lattice.
{
  const samples = new Float64Array(60 * 3);
  const colours = [[4,0,0],[32,4,12],[68,8,22],[97,0,0]];
  for (let i=0;i<60;i++) {
    const colour=colours[i%4];
    samples.set(colour,i*3);
  }
  const result=legacyKMeansCluster(samples);
  assert.equal(result.centres.length,4);
  assert.equal(result.iterations,100);
  assert.equal(result.centres.reduce((min,c,i)=>c[0]<result.centres[min][0]?i:min,0),0);
}

// Synthetic calibrated board: dark/light stones, two wood tones and visible
// grid lines. The original 256x256 Lab sampling + 4-cluster method recovers
// all placed stones without model-specific state probabilities.
{
  const width=512,height=512,gridFirst=50,gridLast=462,n=9;
  const rgba=new Uint8ClampedArray(width*height*4);
  const expected=Array.from({length:n},()=>Array(n).fill('.'));
  for(const [r,c,stone] of [
    [0,0,'X'],[1,1,'X'],[3,4,'X'],[5,5,'X'],[8,2,'X'],[4,8,'X'],
    [0,1,'O'],[2,3,'O'],[4,4,'O'],[6,6,'O'],[7,2,'O'],
  ]) expected[r][c]=stone;
  const pitch=(gridLast-gridFirst)/(n-1);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    let colour=((Math.floor(x/32)+Math.floor(y/32))%2===0)?[185,142,88]:[197,155,101];
    let isGrid=false;
    for(let i=0;i<n;i++)if(Math.abs(x-(gridFirst+i*pitch))<1||Math.abs(y-(gridFirst+i*pitch))<1){isGrid=true;break;}
    if(isGrid)colour=[105,83,52];
    let stone=null;
    for(let r=0;r<n&&!stone;r++)for(let c=0;c<n;c++){
      if(expected[r][c]==='.')continue;
      if(Math.hypot(x-(gridFirst+c*pitch),y-(gridFirst+r*pitch))<11){stone=expected[r][c];break;}
    }
    if(stone==='X')colour=[12,13,12];
    else if(stone==='O')colour=[248,248,240];
    const offset=(y*width+x)*4;
    rgba[offset]=colour[0];rgba[offset+1]=colour[1];rgba[offset+2]=colour[2];rgba[offset+3]=255;
  }
  const result=detectLegacyStoneBoard({width,height,data:rgba},{boardSize:n,gridFirst,gridLast});
  assert.deepEqual(result.board,expected);
  assert.equal(result.diagnostics.algorithm,'original-go-board-fellow-lab-kmeans');
  assert.equal(result.diagnostics.sampleGrid,'256x256');
  assert.equal(result.diagnostics.iterations,100);
  assert.ok(result.diagnostics.clusterCounts[result.diagnostics.blackCluster]>0);
  assert.ok(result.diagnostics.clusterCounts[result.diagnostics.whiteCluster]>0);
}

// Check the other supported production board sizes with the same automatic
// rectified-grid interface. Paint grid/board first, then stone disks directly
// so the test remains inexpensive even at 19x19.
for (const n of [13, 19]) {
  const width=512,height=512,gridFirst=50,gridLast=462,pitch=(gridLast-gridFirst)/(n-1);
  const rgba=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const offset=(y*width+x)*4;
    const grid=Math.abs((x-gridFirst)/pitch-Math.round((x-gridFirst)/pitch))<1.2/pitch ||
      Math.abs((y-gridFirst)/pitch-Math.round((y-gridFirst)/pitch))<1.2/pitch;
    const colour=grid?[105,83,52]:[190,148,94];
    rgba[offset]=colour[0];rgba[offset+1]=colour[1];rgba[offset+2]=colour[2];rgba[offset+3]=255;
  }
  const expected=Array.from({length:n},()=>Array(n).fill('.'));
  const placements=[[0,0,'X'],[1,Math.floor(n/2),'O'],[Math.floor(n/2),Math.floor(n/2),'X'],
    [n-2,1,'O'],[n-1,n-1,'X'],[Math.floor(n/3),n-2,'O']];
  const radius=Math.max(4,Math.floor(pitch*.19));
  for(const [r,c,stone] of placements){
    expected[r][c]=stone;
    const cx=Math.round(gridFirst+c*pitch),cy=Math.round(gridFirst+r*pitch),colour=stone==='X'?[12,13,12]:[248,248,240];
    for(let y=Math.max(0,cy-radius);y<=Math.min(height-1,cy+radius);y++)for(let x=Math.max(0,cx-radius);x<=Math.min(width-1,cx+radius);x++){
      if((x-cx)**2+(y-cy)**2>radius**2)continue;
      const offset=(y*width+x)*4;rgba[offset]=colour[0];rgba[offset+1]=colour[1];rgba[offset+2]=colour[2];
    }
  }
  const result=detectLegacyStoneBoard({width,height,data:rgba},{boardSize:n,gridFirst,gridLast});
  assert.deepEqual(result.board,expected,`${n}x${n} fallback classification`);
}

// Integration contract: the fallback consumes the same production rectified
// image and current automatic white-balance target, without new calibration UI.
{
  const app=await readFile(new URL('../app.js',import.meta.url),'utf8');
  assert.match(app,/const rect=state\.latestDebug\?\.stateOutput\?\.rect/);
  assert.match(app,/adaptiveWhiteBalanceCanvas\(\s*unadjustedRectification,n,rect\.gridFirst,rect\.gridLast,whiteBalanceTarget\)/);
  assert.match(app,/const shortestCalibratedSide=gridLast-gridFirst;\s*const blurRadius=shortestCalibratedSide\/6\/boardSize/);
  assert.match(app,/detectLegacyStoneBoard\(imageData,\{boardSize,gridFirst,gridLast\}\)/);
  assert.match(app,/runLegacyStoneDetectionFallback\(\)\{return runOriginalStoneDetectorFallback\(\);\}/);
}

console.log('Legacy Go-Board-Fellow detector tests passed (RGB→Lab, four-cluster k-means, automatic 256×256 sampling, 9×9, 13×13 and 19×19 stone recovery).');
