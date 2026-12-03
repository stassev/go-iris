// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { adaptiveWhiteBalanceImageData } from "../inference.mjs";

function makeImage(width=512,height=512){
  const data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const i=(y*width+x)*4,t=.008*Math.sin(x/19)+.006*Math.cos(y/23);
    // Encoded appearance of a pale board under a cool cast.
    data[i]=Math.round(188+18*t*255);
    data[i+1]=Math.round(178+16*t*255);
    data[i+2]=Math.round(165+14*t*255);
    data[i+3]=255;
  }
  return {width,height,data};
}

const source=makeImage();
const none=adaptiveWhiteBalanceImageData(source,9,68,444,0);
assert.deepEqual(Array.from(none.data),Array.from(source.data),"target 0 must preserve the input pixels exactly");
assert.equal(none.report.enabled,false);

const cool=adaptiveWhiteBalanceImageData(source,9,68,444,6000);
const warm=adaptiveWhiteBalanceImageData(source,9,68,444,4500);
assert.equal(cool.report.enabled,true);
assert.equal(warm.report.enabled,true);
assert.equal(cool.report.target_temperature_kelvin,6000);
assert.equal(warm.report.target_temperature_kelvin,4500);
assert.equal(cool.data.length,source.data.length);
assert.equal(warm.data.length,source.data.length);
assert.deepEqual(Array.from(cool.data.filter((_,i)=>i%4===3)),Array.from(source.data.filter((_,i)=>i%4===3)),"alpha channel is unchanged");
for(const result of [cool,warm]){
  assert.equal(result.report.linear_srgb_gains.length,3);
  assert.ok(result.report.linear_srgb_gains.every(v=>Number.isFinite(v)&&v>0));
  const gm=Math.exp(result.report.linear_srgb_gains.reduce((s,v)=>s+Math.log(v),0)/3);
  assert.ok(Math.abs(gm-1)<1e-6,"gains must preserve average log exposure");
  assert.ok(result.report.sample_pixels>256);
}
assert.ok(warm.report.linear_srgb_gains[0]/warm.report.linear_srgb_gains[2] >
          cool.report.linear_srgb_gains[0]/cool.report.linear_srgb_gains[2],
          "lower CCT targets should be warmer");
assert.ok(cool.data.some((v,i)=>i%4!==3&&v!==source.data[i]),"enabled white balance must alter RGB pixels");
for(const n of [9,13,19]){
  const result=adaptiveWhiteBalanceImageData(source,n,68,444,5500);
  assert.ok(result.report.sample_pixels>=256,`board-size ${n} should yield sufficient surface samples`);
}
for(const invalid of [1,3499,7001,5500.5,NaN]){
  assert.throws(()=>adaptiveWhiteBalanceImageData(source,9,68,444,invalid),/Target white-balance temperature/);
}

// Strongly orange wood is not a neutral reference. Its raw gray-world estimate
// would demand a very large blue gain; the material-protection cap and shadow
// falloff must prevent the shaded part of the board turning blue.
function linearToSrgbByte(v){
  const x=Math.max(0,Math.min(1,v));
  const encoded=x<=0.0031308?12.92*x:1.055*Math.pow(x,1/2.4)-0.055;
  return Math.round(encoded*255);
}
function srgbByteToLinear(v){
  const x=v/255;
  return x<=0.04045?x/12.92:Math.pow((x+0.055)/1.055,2.4);
}
function makeRedwoodWithShadowGradient(){
  const width=512,height=512,data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const shade=(.02+.98*x/(width-1))*(.98+.02*Math.cos(y/37));
    const i=(y*width+x)*4;
    data[i]=linearToSrgbByte(shade*.62);
    data[i+1]=linearToSrgbByte(shade*.25);
    data[i+2]=linearToSrgbByte(shade*.075);
    data[i+3]=255;
  }
  return {width,height,data};
}
const redwood=makeRedwoodWithShadowGradient();
const protectedWood=adaptiveWhiteBalanceImageData(redwood,9,68,444,5500);
assert.ok(protectedWood.report.estimated_channel_gain_ratio>3,"raw orange-wood estimate should expose the material/illuminant ambiguity");
assert.equal(protectedWood.report.gain_cap_applied,true);
assert.ok(protectedWood.report.applied_channel_gain_ratio<=1.35+1e-12);
const pixel=(image,x,y)=>{
  const i=(y*512+x)*4;
  return [srgbByteToLinear(image.data[i]),srgbByteToLinear(image.data[i+1]),srgbByteToLinear(image.data[i+2])];
};
assert.deepEqual(protectedWood.data.slice((256*512+30)*4,(256*512+30)*4+3),
  redwood.data.slice((256*512+30)*4,(256*512+30)*4+3),"deep shadows must not receive blue-channel amplification");
const shadowBefore=pixel(redwood,30,256),shadowAfter=pixel(protectedWood,30,256);
const brightBefore=pixel(redwood,480,256),brightAfter=pixel(protectedWood,480,256);
const shadowShift=(shadowAfter[2]/shadowAfter[0])/(shadowBefore[2]/shadowBefore[0]);
const brightShift=(brightAfter[2]/brightAfter[0])/(brightBefore[2]/brightBefore[0]);
assert.ok(Math.abs(shadowShift-1)<.015,"shadow chromaticity should be protected");
assert.ok(brightShift>shadowShift&&brightShift<=1.35+1e-12,"midtone correction should be bounded by the gain-ratio limit");

console.log("Adaptive board-surface white balance: no-op, sampling, CCT, bounded material-safe gains, shadow protection and alpha preservation passed");
