// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import { brownDistortPoint } from "./grid-decoder.mjs";
import { resizeRgbCanvas, remapCubicRgbCanvas, roundToEven } from "./opencv-resampling.mjs";

/* Browser-only preprocessing for Go-Board-Fellow-NN.
 * Neural inference is executed by ONNX Runtime Web (WASM). The state model
 * includes its own GridSample patch extractor. This module mirrors the
 * 19.34.3 fitted-grid rectification and schema-v3 geometry. The legacy
 * four-point homography helper remains exported for reference testing.
 */

export const RECTIFIED_SIZE = 512;
export const SYMBOLS = [".", "X", "O"];

// Board wood is not a calibrated neutral reference. Limit chromatic adaptation
// so deep orange/red material cannot trigger an extreme blue-channel boost.
const WB_MAX_CHANNEL_GAIN_RATIO = 1.35;
// Fade correction through deep shadows, where channel noise/quantization is high.
const WB_SHADOW_LUMINANCE_FLOOR = 0.03;
const WB_SHADOW_LUMINANCE_FULL = 0.20;

export function assert(condition, message) {
  if (!condition) throw new Error(message);
}

export function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
export function softmax(values) {
  const max = Math.max(...values);
  const ex = values.map(v => Math.exp(v - max));
  const sum = ex.reduce((a, b) => a + b, 0);
  return ex.map(v => v / sum);
}

function wbPercentile(values, percentile) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return 0;
  const index = (sorted.length - 1) * percentile;
  const low = Math.floor(index), high = Math.ceil(index), fraction = index - low;
  // Match NumPy percentile(method="linear") operation order in Python.
  return sorted[low] + (sorted[high] - sorted[low]) * fraction;
}
function wbMedian(values) {
  const sorted = [...values].sort((a, b) => a - b), middle = Math.floor(sorted.length / 2);
  if (!sorted.length) return 0;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function wbSrgbToLinear(value) {
  const x = value / 255;
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}
function wbLinearToSrgb(value) {
  const x = Math.max(0, Math.min(1, value));
  const encoded = x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(encoded * 255)));
}
function wbCctToLinearSrgbWhite(kelvin) {
  const t = Number(kelvin);
  assert(Number.isFinite(t) && t >= 3500 && t <= 7000,
    "Target white-balance temperature must be between 3500 K and 7000 K.");
  const x = -4.6070e9 / (t ** 3) + 2.9678e6 / (t ** 2) + 0.09911e3 / t + 0.244063;
  const y = t >= 4000 ? -3 * x * x + 2.87 * x - 0.275
    : -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683;
  assert(y > 0 && x > 0 && x + y < 1, `Invalid Planckian chromaticity for ${kelvin} K.`);
  const X = x / y, Y = 1, Z = (1 - x - y) / y;
  const rgb = [
    3.2406 * X - 1.5372 * Y - 0.4986 * Z,
    -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
    0.0557 * X - 0.2040 * Y + 1.0570 * Z,
  ];
  assert(rgb.every(v => Number.isFinite(v) && v > 0), `Target ${kelvin} K is outside the positive linear-sRGB range.`);
  const geometricMean = Math.exp(rgb.reduce((sum, value) => sum + Math.log(value), 0) / 3);
  return rgb.map(value => value / geometricMean);
}
function wbLimitGainRatio(gains,maxRatio=WB_MAX_CHANNEL_GAIN_RATIO){
  assert(Array.isArray(gains)&&gains.length===3&&gains.every(v=>Number.isFinite(v)&&v>0)&&
    Number.isFinite(maxRatio)&&maxRatio>=1,"Expected three positive finite gains and a gain-ratio limit >= 1.");
  const logs=gains.map(Math.log);
  const mean=logs.reduce((a,b)=>a+b,0)/3;
  for(let i=0;i<3;i++)logs[i]-=mean;
  const spread=Math.max(...logs)-Math.min(...logs);
  const originalRatio=Math.exp(spread);
  const fraction=spread<=1e-12?1:Math.min(1,Math.log(maxRatio)/spread);
  for(let i=0;i<3;i++)logs[i]*=fraction;
  const recenter=logs.reduce((a,b)=>a+b,0)/3;
  const bounded=logs.map(v=>Math.exp(v-recenter));
  return {gains:bounded,fraction,originalRatio};
}

/**
 * Mirror Python's material-protected board-surface white-balance algorithm.
 * imageData is the original unmodified 512px rectification; target 0 is exact no-op.
 */
export function adaptiveWhiteBalanceImageData(imageData, boardSize, gridFirst, gridLast, targetKelvin) {
  const width = Number(imageData.width), height = Number(imageData.height), source = imageData.data;
  assert(width > 0 && height > 0 && source?.length === width * height * 4,
    "White-balance input must be a valid RGBA ImageData buffer.");
  const target = Number(targetKelvin);
  if (target === 0) return {
    data: new Uint8ClampedArray(source),
    report: {enabled:false,target_temperature_kelvin:0,linear_srgb_gains:[1,1,1],
      note:"White-balance correction disabled; source rectification is unchanged."},
  };
  assert(Number.isInteger(target) && target >= 3500 && target <= 7000,
    "Target white-balance temperature must be 0 or an integer between 3500 K and 7000 K.");
  const n = Number(boardSize);
  assert([9,13,19].includes(n), `Unsupported board size for white-balance sampling: ${n}.`);
  const pitch = (Number(gridLast) - Number(gridFirst)) / (n - 1);
  const radius = Math.max(2, Math.round(pitch * 0.16));
  const mask = new Uint8Array(width * height);
  for (let row=0; row<n-1; row++) {
    const cy = Number(gridFirst) + (row + 0.5) * pitch;
    for (let col=0; col<n-1; col++) {
      const cx = Number(gridFirst) + (col + 0.5) * pitch;
      const x0=Math.max(0,Math.round(cx)-radius),x1=Math.min(width,Math.round(cx)+radius+1);
      const y0=Math.max(0,Math.round(cy)-radius),y1=Math.min(height,Math.round(cy)+radius+1);
      for(let y=y0;y<y1;y++)mask.fill(1,y*width+x0,y*width+x1);
    }
  }
  let sampleCount=0;for(let i=0;i<mask.length;i++)sampleCount+=mask[i];
  assert(sampleCount >= 256, "Too few board-surface pixels for a stable automatic white-balance estimate.");
  const luminance=[], red=[], green=[], blue=[];
  for(let i=0;i<mask.length;i++)if(mask[i]){
    const offset=i*4,r=wbSrgbToLinear(source[offset]),g=wbSrgbToLinear(source[offset+1]),b=wbSrgbToLinear(source[offset+2]);
    red.push(r);green.push(g);blue.push(b);luminance.push(.2126*r+.7152*g+.0722*b);
  }
  const lo=wbPercentile(luminance,.10),hi=wbPercentile(luminance,.90);
  const trimmedR=[],trimmedG=[],trimmedB=[];
  for(let i=0;i<luminance.length;i++)if(luminance[i]>=lo&&luminance[i]<=hi){trimmedR.push(red[i]);trimmedG.push(green[i]);trimmedB.push(blue[i]);}
  const useTrimmed=trimmedR.length>=128,rr=useTrimmed?trimmedR:red,gg=useTrimmed?trimmedG:green,bb=useTrimmed?trimmedB:blue;
  const channelMedian=[wbMedian(rr),wbMedian(gg),wbMedian(bb)];
  const neutralLevel=Math.exp(channelMedian.reduce((sum,value)=>sum+Math.log(Math.max(value,1e-6)),0)/3);
  const sourceWhite=channelMedian.map(value=>value/Math.max(neutralLevel,1e-8));
  const X=.4124564*channelMedian[0]+.3575761*channelMedian[1]+.1804375*channelMedian[2];
  const Y=.2126729*channelMedian[0]+.7151522*channelMedian[1]+.0721750*channelMedian[2];
  const Z=.0193339*channelMedian[0]+.1191920*channelMedian[1]+.9503041*channelMedian[2];
  const xyzSum=X+Y+Z;
  const xy=xyzSum>0?[X/xyzSum,Y/xyzSum]:[null,null];
  const targetWhite=wbCctToLinearSrgbWhite(target);
  const rawGains=targetWhite.map((value,index)=>value/sourceWhite[index]);
  const gainGeometricMean=Math.exp(rawGains.reduce((sum,value)=>sum+Math.log(Math.max(value,1e-8)),0)/3);
  for(let i=0;i<3;i++)rawGains[i]/=gainGeometricMean;
  assert(rawGains.every(value=>Number.isFinite(value)&&value>0),"Calculated white-balance gains are invalid.");
  const limited=wbLimitGainRatio(rawGains),gains=limited.gains;
  const appliedRatio=Math.max(...gains)/Math.min(...gains);
  const logGains=gains.map(Math.log);
  const output=new Uint8ClampedArray(source.length);
  for(let i=0;i<width*height;i++){
    const offset=i*4;
    const r=wbSrgbToLinear(source[offset]),g=wbSrgbToLinear(source[offset+1]),b=wbSrgbToLinear(source[offset+2]);
    const luminance=.2126*r+.7152*g+.0722*b;
    const t=Math.max(0,Math.min(1,(luminance-WB_SHADOW_LUMINANCE_FLOOR)/
      (WB_SHADOW_LUMINANCE_FULL-WB_SHADOW_LUMINANCE_FLOOR)));
    const shadowStrength=t*t*(3-2*t);
    output[offset]=wbLinearToSrgb(r*Math.exp(logGains[0]*shadowStrength));
    output[offset+1]=wbLinearToSrgb(g*Math.exp(logGains[1]*shadowStrength));
    output[offset+2]=wbLinearToSrgb(b*Math.exp(logGains[2]*shadowStrength));
    output[offset+3]=source[offset+3];
  }
  return {
    data:output,
    report:{
      enabled:true,target_temperature_kelvin:target,linear_srgb_gains:gains,
      estimated_unbounded_linear_srgb_gains:rawGains,
      estimated_channel_gain_ratio:limited.originalRatio,
      applied_channel_gain_ratio:appliedRatio,
      maximum_channel_gain_ratio:WB_MAX_CHANNEL_GAIN_RATIO,
      gain_cap_applied:limited.fraction<1-1e-12,
      gain_adaptation_fraction:limited.fraction,
      shadow_protection:{enabled:true,luminance:"linear-sRGB Rec.709",
        no_correction_at_or_below:WB_SHADOW_LUMINANCE_FLOOR,
        full_correction_at_or_above:WB_SHADOW_LUMINANCE_FULL,transition:"smoothstep"},
      sample_pixels:sampleCount,trimmed_sample_pixels:rr.length,
      source_surface_median_linear_rgb:channelMedian,
      source_surface_white_normalized_rgb:sourceWhite,
      source_surface_xy_chromaticity:xy,
      source_surface_median_encoded_rgb_0_255:channelMedian.map(wbLinearToSrgb),
      estimator:"trimmed gray-world proxy from inter-intersection board-surface patches",
      algorithm:"trimmed board-surface gray-world proxy → Planckian-locus target white point → bounded partial linear-sRGB adaptation (max channel-gain ratio 1.35) → smooth shadow protection",
      important_limitation:"This is an image-based board-surface gray-world proxy, not a true camera-illuminant measurement. Without a neutral gray/color reference, board material color and illumination cannot be perfectly separated.",
    },
  };
}

export function adaptiveWhiteBalanceCanvas(sourceCanvas, boardSize, gridFirst, gridLast, targetKelvin) {
  const sourceContext=sourceCanvas.getContext("2d",{willReadFrequently:true});
  const sourceImage=sourceContext.getImageData(0,0,sourceCanvas.width,sourceCanvas.height);
  const result=adaptiveWhiteBalanceImageData(sourceImage,boardSize,gridFirst,gridLast,targetKelvin);
  const canvas=document.createElement("canvas");canvas.width=sourceCanvas.width;canvas.height=sourceCanvas.height;
  const context=canvas.getContext("2d"),output=context.createImageData(canvas.width,canvas.height);
  output.data.set(result.data);context.putImageData(output,0,0);
  return {canvas,report:result.report};
}

function median(values) {
  const v = Array.from(values).sort((a, b) => a - b);
  if (!v.length) return 0;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

function mat3Mul(a, b) {
  const out = new Array(9).fill(0);
  for (let r=0;r<3;r++) for (let c=0;c<3;c++) for (let k=0;k<3;k++) out[r*3+c] += a[r*3+k]*b[k*3+c];
  return out;
}
function mat3Det(m) {
  return m[0]*(m[4]*m[8]-m[5]*m[7])-m[1]*(m[3]*m[8]-m[5]*m[6])+m[2]*(m[3]*m[7]-m[4]*m[6]);
}
function mat3Inv(m) {
  const d=mat3Det(m); assert(Number.isFinite(d)&&Math.abs(d)>1e-12,"Perspective transform is singular.");
  return [
    (m[4]*m[8]-m[5]*m[7])/d,(m[2]*m[7]-m[1]*m[8])/d,(m[1]*m[5]-m[2]*m[4])/d,
    (m[5]*m[6]-m[3]*m[8])/d,(m[0]*m[8]-m[2]*m[6])/d,(m[2]*m[3]-m[0]*m[5])/d,
    (m[3]*m[7]-m[4]*m[6])/d,(m[1]*m[6]-m[0]*m[7])/d,(m[0]*m[4]-m[1]*m[3])/d,
  ];
}
function projectH(h, x, y) {
  const d=h[6]*x+h[7]*y+h[8];
  assert(Number.isFinite(d)&&Math.abs(d)>1e-10,"Perspective mapping reached infinity.");
  return [(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d];
}
function solveLinear(a, b) {
  const n=b.length, m=a.map((row,i)=>[...row,b[i]]);
  for(let col=0;col<n;col++){
    let pivot=col;
    for(let r=col+1;r<n;r++) if(Math.abs(m[r][col])>Math.abs(m[pivot][col])) pivot=r;
    assert(Math.abs(m[pivot][col])>1e-12,"The four clicked grid corners are degenerate.");
    [m[col],m[pivot]]=[m[pivot],m[col]];
    const q=m[col][col]; for(let c=col;c<=n;c++) m[col][c]/=q;
    for(let r=0;r<n;r++) if(r!==col){const f=m[r][col]; for(let c=col;c<=n;c++)m[r][c]-=f*m[col][c];}
  }
  return m.map(row=>row[n]);
}

/** Homography mapping four source points to four destination points. */
export function getPerspectiveTransform(source, destination) {
  assert(source.length===4&&destination.length===4,"Exactly four source/destination points are required.");
  const a=[],b=[];
  for(let i=0;i<4;i++){
    const [x,y]=source[i], [u,v]=destination[i];
    a.push([x,y,1,0,0,0,-u*x,-u*y]); b.push(u);
    a.push([0,0,0,x,y,1,-v*x,-v*y]); b.push(v);
  }
  const h=solveLinear(a,b); return [...h,1];
}

export function letterboxCanvas(sourceCanvas, size=512, fill=18) {
  const w=sourceCanvas.width,h=sourceCanvas.height;
  assert(w>1&&h>1,"Image dimensions are invalid.");
  const scale=Math.min(size/w,size/h), rw=Math.max(1,roundToEven(w*scale)), rh=Math.max(1,roundToEven(h*scale));
  const left=Math.floor((size-rw)/2), top=Math.floor((size-rh)/2);
  const resized=resizeRgbCanvas(sourceCanvas,rw,rh);
  const canvas=document.createElement("canvas"); canvas.width=size; canvas.height=size;
  const ctx=canvas.getContext("2d",{willReadFrequently:true});
  ctx.fillStyle=`rgb(${fill},${fill},${fill})`;ctx.fillRect(0,0,size,size);
  // Put the explicitly resampled pixels into the letterbox; do not delegate
  // scaling or even a nominal 1:1 drawImage copy to browser-dependent filters.
  const resizedPixels=resized.getContext("2d",{willReadFrequently:true}).getImageData(0,0,rw,rh);
  ctx.putImageData(resizedPixels,left,top);
  return {canvas,transform:{scale,left,top,resized_width:rw,resized_height:rh,source_width:w,source_height:h}};
}

export function canvasToNchw(canvas, colorSpace="rgb") {
  // The canvas remains an ordinary RGB image for preview/debug output. Only
  // this separate NCHW buffer is converted to the trained model's input space.
  const mode=typeof colorSpace==="number"?(colorSpace===3?"rgb":"unsupported"):String(colorSpace||"rgb").toLowerCase();
  assert(mode==="rgb"||mode==="lab",`Unsupported grid model color space: ${colorSpace}.`);
  const {data}=canvas.getContext("2d",{willReadFrequently:true}).getImageData(0,0,canvas.width,canvas.height);
  const plane=canvas.width*canvas.height, out=new Float32Array(3*plane);
  if(mode==="rgb"){
    for(let i=0;i<plane;i++){out[i]=data[i*4]/255;out[plane+i]=data[i*4+1]/255;out[2*plane+i]=data[i*4+2]/255;}
    return out;
  }
  const interleaved=new Uint8Array(plane*3);
  for(let i=0;i<plane;i++){
    interleaved[i*3]=data[i*4];
    interleaved[i*3+1]=data[i*4+1];
    interleaved[i*3+2]=data[i*4+2];
  }
  rgbToLabInto(interleaved,0,out,0,plane);
  return out;
}


/** Manual-corner 512x512 rectification. Corners are ordered TL,TR,BR,BL
 * and must be the outermost physical grid intersections, not the board edge. */
export function rectifyImage(sourceCanvas, corners, stateMeta) {
  const n=Number(stateMeta.board_size), first=Number(stateMeta.model_config.grid_first), last=Number(stateMeta.model_config.grid_last);
  assert([9,13,19].includes(n),`Unsupported board size ${n}.`);
  assert(corners.length===4&&corners.every(p=>p.length===2&&p.every(Number.isFinite)),"Select four finite grid-corner positions.");
  const destination=[[first,first],[last,first],[last,last],[first,last]];
  const srcToRect=getPerspectiveTransform(corners,destination), rectToSrc=mat3Inv(srcToRect);
  const w=sourceCanvas.width,h=sourceCanvas.height,size=512;
  const sourceCtx=sourceCanvas.getContext("2d",{willReadFrequently:true});
  const source=sourceCtx.getImageData(0,0,w,h), border=borderMedian(source,w,h), src=source.data;
  const output=new ImageData(size,size), dst=output.data;
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const [sx,sy]=projectH(rectToSrc,x,y), oi=(y*size+x)*4;
    if(sx<0||sy<0||sx>w-1||sy>h-1){dst[oi]=border[0];dst[oi+1]=border[1];dst[oi+2]=border[2];dst[oi+3]=255;continue;}
    const x0=Math.floor(sx),y0=Math.floor(sy),x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1),fx=sx-x0,fy=sy-y0;
    const i00=(y0*w+x0)*4,i10=(y0*w+x1)*4,i01=(y1*w+x0)*4,i11=(y1*w+x1)*4;
    for(let c=0;c<3;c++){
      const a=src[i00+c]*(1-fx)+src[i10+c]*fx, b=src[i01+c]*(1-fx)+src[i11+c]*fx;
      dst[oi+c]=Math.round(a*(1-fy)+b*fy);
    }
    dst[oi+3]=255;
  }
  const rectified=document.createElement("canvas");rectified.width=size;rectified.height=size;
  rectified.getContext("2d").putImageData(output,0,0);
  const pitch=(last-first)/(n-1), hGridToCanonical=[pitch,0,first,0,pitch,first,0,0,1];
  const hIdeal=mat3Mul(rectToSrc,hGridToCanonical);
  const gridXY=[];
  for(let r=0;r<n;r++){const row=[];for(let c=0;c<n;c++)row.push(projectH(hIdeal,c,r));gridXY.push(row);}
  return {canvas:rectified,srcToRect,rectToSrc,hIdeal,gridXY,gridFirst:first,gridLast:last,gridPitch:pitch};
}

function gaussianBlurCanvas(sourceCanvas,sigma=0.65) {
  if(!(sigma>0)) return sourceCanvas;
  const w=sourceCanvas.width,h=sourceCanvas.height,ctx=sourceCanvas.getContext("2d",{willReadFrequently:true});
  const src=ctx.getImageData(0,0,w,h), data=src.data;
  const radius=Math.max(1,Math.floor((Math.round(sigma*8+1)|1)/2));
  const kernel=[];let sum=0;
  for(let i=-radius;i<=radius;i++){const v=Math.exp(-(i*i)/(2*sigma*sigma));kernel.push(v);sum+=v;}
  for(let i=0;i<kernel.length;i++)kernel[i]/=sum;
  const tmp=new Float32Array(w*h*3), out=new ImageData(w,h);
  const reflect=(p,len)=>{if(len<=1)return 0;while(p<0||p>=len){if(p<0)p=-p;else p=2*len-2-p;}return p;};
  for(let y=0;y<h;y++)for(let x=0;x<w;x++)for(let c=0;c<3;c++){
    let v=0;for(let k=-radius;k<=radius;k++){const xx=reflect(x+k,w);v+=data[(y*w+xx)*4+c]*kernel[k+radius];}
    tmp[(y*w+x)*3+c]=v;
  }
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const oi=(y*w+x)*4;
    for(let c=0;c<3;c++){let v=0;for(let k=-radius;k<=radius;k++){const yy=reflect(y+k,h);v+=tmp[(yy*w+x)*3+c]*kernel[k+radius];}out.data[oi+c]=Math.max(0,Math.min(255,Math.round(v)));}
    out.data[oi+3]=255;
  }
  const canvas=document.createElement("canvas");canvas.width=w;canvas.height=h;canvas.getContext("2d").putImageData(out,0,0);return canvas;
}

function rgbToLabInto(rgb,offset,out,outOffset,pixels) {
  const eps=216/24389,kappa=24389/27;
  for(let i=0;i<pixels;i++){
    const r0=Math.min(1,Math.max(0,rgb[offset+i*3]/255)),g0=Math.min(1,Math.max(0,rgb[offset+i*3+1]/255)),b0=Math.min(1,Math.max(0,rgb[offset+i*3+2]/255));
    const lin=v=>v<=0.04045?v/12.92:Math.pow((v+0.055)/1.055,2.4);
    const r=lin(r0),g=lin(g0),b=lin(b0);
    const x=(.4124564*r+.3575761*g+.1804375*b)/.95047;
    const y=.2126729*r+.7151522*g+.072175*b;
    const z=(.0193339*r+.1191920*g+.9503041*b)/1.08883;
    const f=v=>v>eps?Math.pow(Math.max(v,1e-12),1/3):(kappa*v+16)/116;
    const fx=f(x),fy=f(y),fz=f(z);
    out[outOffset+i]=(116*fy-16)/100;
    out[outOffset+pixels+i]=500*(fx-fy)/128;
    out[outOffset+2*pixels+i]=200*(fy-fz)/128;
  }
}

export function imageInputTensor(sharpCanvas, stateMeta, blurSigma=0.65) {
  const config=stateMeta.model_config||{}, inputSpec=stateMeta.input_spec||{};
  const channels=Number(config.channels||3), pixels=512*512;
  assert(channels===3||channels===6,`Unsupported state model input channels: ${channels}`);
  const sharp=sharpCanvas.getContext("2d",{willReadFrequently:true}).getImageData(0,0,512,512).data;
  const blurredCanvas=channels===6?gaussianBlurCanvas(sharpCanvas,blurSigma):null;
  const blurred=blurredCanvas?.getContext("2d",{willReadFrequently:true}).getImageData(0,0,512,512).data;
  const rgb=new Float32Array(channels*pixels);
  for(let i=0;i<pixels;i++){
    rgb[i]=sharp[i*4]/255;rgb[pixels+i]=sharp[i*4+1]/255;rgb[2*pixels+i]=sharp[i*4+2]/255;
    if(channels===6){rgb[3*pixels+i]=blurred[i*4]/255;rgb[4*pixels+i]=blurred[i*4+1]/255;rgb[5*pixels+i]=blurred[i*4+2]/255;}
  }
  if(String(inputSpec.color_space||"rgb").toLowerCase()==="lab"){
    const raw=new Uint8Array(channels*pixels*3);
    for(let i=0;i<pixels;i++)for(let c=0;c<3;c++){
      raw[i*3+c]=sharp[i*4+c]; if(channels===6)raw[pixels*3+i*3+c]=blurred[i*4+c];
    }
    const lab=new Float32Array(channels*pixels);
    rgbToLabInto(raw,0,lab,0,pixels);
    if(channels===6)rgbToLabInto(raw,pixels*3,lab,3*pixels,pixels);
    return lab;
  }
  assert(String(inputSpec.color_space||"rgb").toLowerCase()==="rgb",`Unsupported model color space ${inputSpec.color_space}.`);
  return rgb;
}

function gradientField(grid, n, axis) {
  const out=Array.from({length:n},()=>Array.from({length:n},()=>[0,0]));
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    let a,b;
    if(axis===1){a=grid[r][c===0?c:c-1];b=grid[r][c===n-1?c:c+1];}
    else{a=grid[r===0?r:r-1][c];b=grid[r===n-1?r:r+1][c];}
    const denom=(axis===1?(c===0||c===n-1?1:2):(r===0||r===n-1?1:2));
    out[r][c]=[(b[0]-a[0])/denom,(b[1]-a[1])/denom];
  }
  return out;
}
function dot(a,b){return a[0]*b[0]+a[1]*b[1];}
function norm(a){return Math.hypot(...a);}
function cross3(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function mat3Vec(m,v){return [m[0]*v[0]+m[1]*v[1]+m[2]*v[2],m[3]*v[0]+m[4]*v[1]+m[5]*v[2],m[6]*v[0]+m[7]*v[1]+m[8]*v[2]];}
function transpose3(m){return [m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]];}
function invSqrtSymmetric2(a,b,c) {
  // Symmetric matrix [[a,b],[b,c]]; return its positive inverse square root.
  const tr=a+c, disc=Math.sqrt(Math.max(0,(a-c)*(a-c)+4*b*b));
  const l1=(tr+disc)/2,l2=(tr-disc)/2;
  assert(l1>1e-16&&l2>1e-16,"Camera pose decomposition is degenerate.");
  let vx,vy;
  if(Math.abs(b)>1e-14){vx=b;vy=l1-a;}else if(a>=c){vx=1;vy=0;}else{vx=0;vy=1;}
  const vn=Math.hypot(vx,vy);vx/=vn;vy/=vn;
  const wx=-vy,wy=vx, d1=1/Math.sqrt(l1),d2=1/Math.sqrt(l2);
  return [d1*vx*vx+d2*wx*wx,d1*vx*vy+d2*wx*wy,d1*vy*vy+d2*wy*wy];
}
function projectGridHomography(h,x,y){return projectH(h,x,y);}

function brownDistortXY(point, distortion, center, scale) {
  const x=(point[0]-center[0])/scale,y=(point[1]-center[1])/scale,r2=x*x+y*y;
  const k1=Number(distortion?.k1||0),k2=Number(distortion?.k2||0),p1=Number(distortion?.p1||0),p2=Number(distortion?.p2||0);
  const radial=1+k1*r2+k2*r2*r2;
  return [center[0]+scale*(x*radial+2*p1*x*y+p2*(r2+2*x*x)),center[1]+scale*(y*radial+p1*(r2+2*y*y)+2*p2*x*y)];
}
function brownUndistortXY(point, distortion, center, scale) {
  const xd=(point[0]-center[0])/scale,yd=(point[1]-center[1])/scale;
  let x=xd,y=yd;const k1=Number(distortion?.k1||0),k2=Number(distortion?.k2||0),p1=Number(distortion?.p1||0),p2=Number(distortion?.p2||0);
  for(let it=0;it<18;it++){
    const r2=x*x+y*y;let radial=1+k1*r2+k2*r2*r2;
    if(Math.abs(radial)<.2)radial=radial<0?-.2:.2;
    const tx=2*p1*x*y+p2*(r2+2*x*x),ty=p1*(r2+2*y*y)+2*p2*x*y;
    x=(xd-tx)/radial;y=(yd-ty)/radial;
  }
  return [x*scale+center[0],y*scale+center[1]];
}
function parallaxFeatures(h,n,width,height,distortion={}) {
  const cx=width/2,cy=height/2,maxDim=Math.max(width,height);
  const v1=[h[0],h[3],h[6]],v2=[h[1],h[4],h[7]];
  const vp=v=>Math.abs(v[2])<=1e-8*Math.max(Math.hypot(...v),1)?null:[v[0]/v[2],v[1]/v[2]];
  const p1=vp(v1),p2=vp(v2);
  if(!p1||!p2)return null;
  const f2=-((p1[0]-cx)*(p2[0]-cx)+(p1[1]-cy)*(p2[1]-cy));
  if(!(Number.isFinite(f2)&&f2>0))return null;
  const focal=Math.sqrt(f2);if(focal<.2*maxDim||focal>8*maxDim)return null;
  const m0=projectGridHomography(h,(n-1)/2,(n-1)/2),m1=projectGridHomography(h,(n-1)/2+1e-3,(n-1)/2),m2=projectGridHomography(h,(n-1)/2,(n-1)/2+1e-3);
  const orient=(m1[0]-m0[0])*(m2[1]-m0[1])-(m1[1]-m0[1])*(m2[0]-m0[0]),normal=orient>=0?1:-1;
  const kinv=[1/focal,0,-cx/focal,0,1/focal,-cy/focal,0,0,1],b=mat3Mul(kinv,h);
  const n1=Math.hypot(b[0],b[3],b[6]),n2=Math.hypot(b[1],b[4],b[7]);if(Math.min(n1,n2)<1e-10)return null;
  const scale=2/(n1+n2),distCenter=[(width-1)/2,(height-1)/2],distScale=.5*Math.max(width,height);
  for(const lambda of [scale,-scale]){
    const a0=lambda*b[0],a1=lambda*b[3],a2=lambda*b[6],c0=lambda*b[1],c1=lambda*b[4],c2=lambda*b[7];
    const s00=a0*a0+a1*a1+a2*a2,s01=a0*c0+a1*c1+a2*c2,s11=c0*c0+c1*c1+c2*c2;
    let q;try{q=invSqrtSymmetric2(s00,s01,s11);}catch{continue;}
    const r1=[a0*q[0]+c0*q[1],a1*q[0]+c1*q[1],a2*q[0]+c2*q[1]],r2=[a0*q[1]+c0*q[2],a1*q[1]+c1*q[2],a2*q[1]+c2*q[2]],r3=cross3(r1,r2);
    const R=[r1[0],r2[0],r3[0],r1[1],r2[1],r3[1],r1[2],r2[2],r3[2]],t=[lambda*b[2],lambda*b[5],lambda*b[8]],Rt=transpose3(R),cam=mat3Vec(Rt,t).map(v=>-v);
    if(!(t[2]>1e-6&&cam[2]*normal< -1e-6))continue;
    const invH=mat3Inv(h),out=new Float32Array(4*n*n);let valid=true;
    const project=(c,r,z)=>{
      const p=mat3Vec(R,[c,r,z]).map((v,i)=>v+t[i]);
      if(p[2]<=1e-8)throw new Error("Point projects behind estimated camera.");
      return [focal*p[0]/p[2]+cx,focal*p[1]/p[2]+cy];
    };
    for(let r=0;r<n&&valid;r++)for(let c=0;c<n;c++){
      try{
        const groundIdeal=project(c,r,0),raisedIdeal=project(c,r,-normal*.15);
        const groundDist=brownDistortXY(groundIdeal,distortion,distCenter,distScale),raisedDist=brownDistortXY(raisedIdeal,distortion,distCenter,distScale);
        const groundUnd=brownUndistortXY(groundDist,distortion,distCenter,distScale),raisedUnd=brownUndistortXY(raisedDist,distortion,distCenter,distScale);
        const baseGrid=projectH(invH,groundUnd[0],groundUnd[1]),raisedGrid=projectH(invH,raisedUnd[0],raisedUnd[1]);
        const dx=raisedGrid[0]-baseGrid[0],dy=raisedGrid[1]-baseGrid[1],mag=Math.hypot(dx,dy),i=r*n+c;
        out[i]=dx;out[n*n+i]=dy;out[2*n*n+i]=mag;out[3*n*n+i]=1;
      }catch{valid=false;break;}
    }
    if(valid)return out;
  }
  return null;
}

/** Mirror go_vision.geometry.projection_geometry_features(schema_version=3)
 * for the automatic fitted-grid state-classification path. */
function gradientScalar(field,n,axis) {
  const out=Array.from({length:n},()=>Array(n).fill(0));
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    const before=axis===1?field[r][c===0?c:c-1]:field[r===0?r:r-1][c];
    const after=axis===1?field[r][c===n-1?c:c+1]:field[r===n-1?r:r+1][c];
    const edge=axis===1?(c===0||c===n-1):(r===0||r===n-1);
    out[r][c]=(after-before)/(edge?1:2);
  }
  return out;
}
function directionTurns(vectors,n,axis) {
  const out=Array.from({length:n},()=>Array(n).fill(0));
  if(axis===1){
    for(let r=0;r<n;r++){
      const intervals=[];for(let c=0;c<n-1;c++){const a=vectors[r][c],b=vectors[r][c+1];intervals.push(Math.atan2(a[0]*b[1]-a[1]*b[0],dot(a,b)));}
      for(let c=0;c<n;c++)out[r][c]=c===0?intervals[0]:c===n-1?intervals[n-2]:.5*(intervals[c-1]+intervals[c]);
    }
  }else{
    for(let c=0;c<n;c++){
      const intervals=[];for(let r=0;r<n-1;r++){const a=vectors[r][c],b=vectors[r+1][c];intervals.push(Math.atan2(a[0]*b[1]-a[1]*b[0],dot(a,b)));}
      for(let r=0;r<n;r++)out[r][c]=r===0?intervals[0]:r===n-1?intervals[n-2]:.5*(intervals[r-1]+intervals[r]);
    }
  }
  return out;
}

export function projectionGeometryLegacyV1(grid,n,width,height) {
  const col=gradientField(grid,n,1),row=gradientField(grid,n,0);
  const colPitch=col.map(line=>line.map(norm)),rowPitch=row.map(line=>line.map(norm));
  const medCol=median(colPitch.flat()),medRow=median(rowPitch.flat());
  const logCol=colPitch.map(line=>line.map(v=>Math.log(Math.max(v/medCol,1e-8))));
  const logRow=rowPitch.map(line=>line.map(v=>Math.log(Math.max(v/medRow,1e-8))));
  const fields=[
    gradientScalar(logCol,n,1).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    gradientScalar(logCol,n,0).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    gradientScalar(logRow,n,1).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    gradientScalar(logRow,n,0).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    directionTurns(col,n,1).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    directionTurns(col,n,0).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    directionTurns(row,n,1).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
    directionTurns(row,n,0).map(line=>line.map(v=>Math.max(-1,Math.min(1,v/.12)))),
  ];
  const v3=projectionGeometryV3(grid,n,width,height,[1,0,0,0,0,1,0,0,1]);
  const result=new Float32Array(12*n*n);result.set(v3.slice(0,4*n*n),0);
  fields.forEach((field,k)=>{for(let r=0;r<n;r++)for(let c=0;c<n;c++)result[(4+k)*n*n+r*n+c]=field[r][c];});
  return result;
}

export function projectionGeometryV3(grid,n,width,height,hIdeal,distortion={}) {
  assert(n===grid.length&&grid.every(row=>row.length===n),"Projection grid shape is invalid.");
  const col=gradientField(grid,n,1),row=gradientField(grid,n,0);
  const cp=[],rp=[];for(let r=0;r<n;r++)for(let c=0;c<n;c++){cp.push(norm(col[r][c]));rp.push(norm(row[r][c]));}
  assert(cp.every(v=>v>1e-8)&&rp.every(v=>v>1e-8),"Grid corners are degenerate or duplicate.");
  const mc=median(cp),mr=median(rp),medPitch=median(cp.map((v,i)=>Math.sqrt(v*rp[i]))),maxDim=Math.max(width,height);
  const base=new Float32Array(4*n*n);
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    const i=r*n+c,k=4*n*n?i:0,ci=norm(col[r][c]),ri=norm(row[r][c]);
    base[k]=Math.max(-1.5,Math.min(1.5,Math.log(ci/mc)))/1.5;
    base[n*n+k]=Math.max(-1.5,Math.min(1.5,Math.log(ri/mr)))/1.5;
    base[2*n*n+k]=Math.tanh(Math.log(Math.max(medPitch/maxDim*32,1e-8)));
    base[3*n*n+k]=Math.max(-1,Math.min(1,dot(col[r][c],row[r][c])/(ci*ri)));
  }
  const para=parallaxFeatures(hIdeal,n,width,height,distortion);
  const result=new Float32Array(8*n*n);result.set(base,0);
  if(para)result.set(para,4*n*n);
  // If camera intrinsics are not identifiable, schema v3 deliberately carries
  // four zeros rather than fabricated parallax, exactly as the Python source.
  return result;
}

/** Convex-quad ordering for ROI clicks; unlike grid corners, ROI clicks may be in any order. */
export function normalizeRoiQuad(points) {
  assert(points.length===4,"Select four approximate ROI boundary points.");
  const p=points.map(q=>[Number(q[0]),Number(q[1])]);
  assert(p.every(q=>q.every(Number.isFinite)),"ROI points must be finite.");
  const center=[p.reduce((s,q)=>s+q[0],0)/4,p.reduce((s,q)=>s+q[1],0)/4];
  p.sort((a,b)=>Math.atan2(a[1]-center[1],a[0]-center[0])-Math.atan2(b[1]-center[1],b[0]-center[0]));
  // Python's ROI ordering/crop path carries the selected vertices as float32.
  for (const q of p) { q[0]=Math.fround(q[0]); q[1]=Math.fround(q[1]); }
  const area=p.reduce((s,q,i)=>{const z=p[(i+1)%4];return s+q[0]*z[1]-z[0]*q[1];},0);
  assert(Math.abs(area)>100,"Selected ROI is too small or degenerate.");
  const turns=p.map((q,i)=>{const a=p[(i+1)%4],b=p[(i+2)%4];return (a[0]-q[0])*(b[1]-a[1])-(a[1]-q[1])*(b[0]-a[0]);});
  assert(turns.every(v=>v>1e-3)||turns.every(v=>v< -1e-3),"The four ROI points must form a convex quadrilateral.");
  return p;
}

/** Browser-only counterpart of roi_blur.blur_outside_polygon_rgb on the original frame. */
export function blurOutsideRoiCanvas(sourceCanvas, polygon, sigma=null, featherWidth=null) {
  if(!polygon)return {canvas:sourceCanvas,diagnostics:{applied:false}};
  const w=sourceCanvas.width,h=sourceCanvas.height,pts=normalizeRoiQuad(polygon);
  const side=pts.map((p,i)=>Math.hypot(pts[(i+1)%4][0]-p[0],pts[(i+1)%4][1]-p[1]));
  const span=Math.max(...side),blurSigma=Number(sigma??(0.065*Math.min(w,h))),feather=Number(featherWidth??Math.max(8,0.0925*span));
  assert(Number.isFinite(blurSigma)&&blurSigma>0&&Number.isFinite(feather)&&feather>0,"ROI blur parameters must be positive and finite.");

  // CSS filter blur is run on the source-resolution image, before letterboxing,
  // as in Python. Pad by 3 sigma using replicated edge strips to approximate
  // cv2.BORDER_REPLICATE rather than letting the filter fade into transparency.
  const pad=Math.max(2,Math.ceil(3*blurSigma)+2),pw=w+2*pad,ph=h+2*pad;
  const padded=document.createElement("canvas");padded.width=pw;padded.height=ph;
  const pctx=padded.getContext("2d");
  pctx.drawImage(sourceCanvas,pad,pad,w,h);
  pctx.drawImage(sourceCanvas,0,0,1,h,0,pad,pad,h);
  pctx.drawImage(sourceCanvas,w-1,0,1,h,pad+w,pad,pad,h);
  pctx.drawImage(sourceCanvas,0,0,w,1,pad,0,w,pad);
  pctx.drawImage(sourceCanvas,0,h-1,w,1,pad,pad+h,w,pad);
  pctx.drawImage(sourceCanvas,0,0,1,1,0,0,pad,pad);
  pctx.drawImage(sourceCanvas,w-1,0,1,1,pad+w,0,pad,pad);
  pctx.drawImage(sourceCanvas,0,h-1,1,1,0,pad+h,pad,pad);
  pctx.drawImage(sourceCanvas,w-1,h-1,1,1,pad+w,pad+h,pad,pad);
  const blurredPadded=document.createElement("canvas");blurredPadded.width=pw;blurredPadded.height=ph;
  const bctx=blurredPadded.getContext("2d");bctx.filter=`blur(${blurSigma}px)`;bctx.drawImage(padded,0,0);bctx.filter="none";
  // Read the unpadded centre directly: avoid allocating another full-size
  // cropped canvas, which matters for 12 MP phone photos and large blur radii.
  const blurImage=blurredPadded.getContext("2d",{willReadFrequently:true}).getImageData(pad,pad,w,h);
  const blur=blurImage.data;
  // The expanded source/filter surfaces are no longer needed after the crop is
  // copied out. Shrink them before allocating/compositing the result image.
  padded.width=0;padded.height=0;
  blurredPadded.width=0;blurredPadded.height=0;

  const sourceImage=sourceCanvas.getContext("2d",{willReadFrequently:true}).getImageData(0,0,w,h);
  const src=sourceImage.data;
  const area=pts.reduce((s,p,i)=>{const q=pts[(i+1)%4];return s+p[0]*q[1]-q[0]*p[1];},0),orient=area>=0?1:-1;
  const edges=pts.map((a,i)=>{const b=pts[(i+1)%4],dx=b[0]-a[0],dy=b[1]-a[1];return {a,dx,dy,len:Math.max(Math.hypot(dx,dy),1e-6),len2:Math.max(dx*dx+dy*dy,1e-12)};});
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    let inside=true,min2=Infinity;
    for(const e of edges){
      const sd=orient*(e.dx*(y-e.a[1])-e.dy*(x-e.a[0]))/e.len;
      if(sd< -1e-6)inside=false;
      const t=Math.max(0,Math.min(1,((x-e.a[0])*e.dx+(y-e.a[1])*e.dy)/e.len2));
      const dx=x-(e.a[0]+t*e.dx),dy=y-(e.a[1]+t*e.dy);min2=Math.min(min2,dx*dx+dy*dy);
    }
    let alpha=1;
    if(!inside){const t=Math.max(0,Math.min(1,Math.sqrt(min2)/feather));alpha=1-t*t*(3-2*t);}
    const i=(y*w+x)*4;
    for(let c=0;c<3;c++)src[i+c]=roundToEven(src[i+c]*alpha+blur[i+c]*(1-alpha));
    src[i+3]=255;
  }
  const result=document.createElement("canvas");result.width=w;result.height=h;result.getContext("2d").putImageData(sourceImage,0,0);
  return {canvas:result,diagnostics:{applied:true,blur_sigma_px:blurSigma,feather_width_px:feather,feather_profile:"outside-only Euclidean segment-distance smoothstep",processing_resolution:"original photo pixels",blur_method:"browser CSS Gaussian blur with 3-sigma replicated-edge padding",reference:"Python cv2.GaussianBlur(..., BORDER_REPLICATE)"}};
}

/** Match Python polygon_bbox + _predict_candidates ROI crop in full-letterbox coordinates. */
export function roiCropCanvasFromSourceROI(fullCanvas, sourceQuad, fullTransform, sourceWidth, sourceHeight, paddingFraction=0.025) {
  if(!sourceQuad)return {canvas:fullCanvas,x0:0,y0:0,width:fullCanvas.width,height:fullCanvas.height,
    transform:{scale:1,left:0,top:0,resized_width:512,resized_height:512,source_width:512,source_height:512}};
  const xs=sourceQuad.map(p=>p[0]),ys=sourceQuad.map(p=>p[1]);
  const padX=Math.max(4,roundToEven((Math.max(...xs)-Math.min(...xs))*paddingFraction));
  const padY=Math.max(4,roundToEven((Math.max(...ys)-Math.min(...ys))*paddingFraction));
  const rx0=Math.max(0,Math.floor(Math.min(...xs))-padX),ry0=Math.max(0,Math.floor(Math.min(...ys))-padY);
  const rx1=Math.min(sourceWidth,Math.ceil(Math.max(...xs))+padX+1),ry1=Math.min(sourceHeight,Math.ceil(Math.max(...ys))+padY+1);
  const scale=fullTransform.scale,left=fullTransform.left,top=fullTransform.top;
  // Python casts mapped ROI corners to float32 before floor/ceil.
  const mx0=Math.fround(Math.fround(rx0)*scale+left),my0=Math.fround(Math.fround(ry0)*scale+top);
  const mx1=Math.fround(Math.fround(rx1)*scale+left),my1=Math.fround(Math.fround(ry1)*scale+top);
  const x0=Math.max(0,Math.floor(mx0)),y0=Math.max(0,Math.floor(my0));
  const x1=Math.min(fullCanvas.width,Math.ceil(mx1)),y1=Math.min(fullCanvas.height,Math.ceil(my1));
  assert(x1-x0>=8&&y1-y0>=8,"The selected ROI is too small after letterboxing.");
  const crop=document.createElement("canvas");crop.width=x1-x0;crop.height=y1-y0;
  const cropPixels=fullCanvas.getContext("2d",{willReadFrequently:true}).getImageData(x0,y0,crop.width,crop.height);
  crop.getContext("2d").putImageData(cropPixels,0,0);
  const boxed=letterboxCanvas(crop,512,18);
  return {canvas:boxed.canvas,x0,y0,width:x1-x0,height:y1-y0,transform:boxed.transform};
}

export function roiCropCanvas(fullCanvas, polygonCanvas, paddingFraction=0.025) {
  if(!polygonCanvas)return {canvas:fullCanvas,x0:0,y0:0,width:fullCanvas.width,height:fullCanvas.height,transform:{scale:1,left:0,top:0,resized_width:512,resized_height:512}};
  const xs=polygonCanvas.map(p=>p[0]),ys=polygonCanvas.map(p=>p[1]);
  const padX=Math.max(4,Math.round((Math.max(...xs)-Math.min(...xs))*paddingFraction));
  const padY=Math.max(4,Math.round((Math.max(...ys)-Math.min(...ys))*paddingFraction));
  const x0=Math.max(0,Math.floor(Math.min(...xs))-padX),y0=Math.max(0,Math.floor(Math.min(...ys))-padY);
  const x1=Math.min(512,Math.ceil(Math.max(...xs))+padX+1),y1=Math.min(512,Math.ceil(Math.max(...ys))+padY+1);
  assert(x1-x0>=16&&y1-y0>=16,"The selected ROI is too small after letterboxing.");
  const crop=document.createElement("canvas");crop.width=x1-x0;crop.height=y1-y0;
  crop.getContext("2d").putImageData(fullCanvas.getContext("2d",{willReadFrequently:true}).getImageData(x0,y0,crop.width,crop.height),0,0);
  const boxed=letterboxCanvas(crop,512,18);
  return {canvas:boxed.canvas,x0,y0,width:x1-x0,height:y1-y0,transform:boxed.transform};
}

/** Rectify the original (unblurred) 512px letterbox with the fitted H + Brown-Conrady terms. */
export function rectifyWithFittedGrid(sourceCanvas, calibration, stateMeta) {
  const config=stateMeta.model_config||{},size=Number(stateMeta.browser_runtime?.rectified_size||config.rectified_size||512),first=Number(stateMeta.browser_runtime?.grid_first??config.grid_first??68),last=Number(stateMeta.browser_runtime?.grid_last??config.grid_last??444),n=Number(stateMeta.board_size);
  assert([9,13,19].includes(n),"Unsupported board size for state rectification.");
  const stride=(last-first)/(n-1),H=calibration.homography,distortion=calibration.distortion||{},w=sourceCanvas.width,h=sourceCanvas.height;
  assert(w===512&&h===512,"Production state rectification expects the 512x512 Python-style letterbox source.");
  const mapX=new Float32Array(size*size),mapY=new Float32Array(size*size);
  const project=(x,y)=>{const d=H[6]*x+H[7]*y+H[8];assert(Math.abs(d)>1e-10,"Fitted homography projects to infinity.");const ideal=[(H[0]*x+H[1]*y+H[2])/d,(H[3]*x+H[4]*y+H[5])/d];return brownDistortPoint(ideal,distortion,256,256);};
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const col=Math.fround((Math.fround(x)-first)/stride),row=Math.fround((Math.fround(y)-first)/stride),[sx,sy]=project(col,row),i=y*size+x;
    // Python constructs NumPy float32 map_x/map_y before cv2.remap. Typed arrays
    // provide the same coordinate precision; remap then quantizes to 1/32 px.
    mapX[i]=Math.fround(sx);mapY[i]=Math.fround(sy);
  }
  const rectified=remapCubicRgbCanvas(sourceCanvas,mapX,mapY,size,size);
  const gridXY=Array.from({length:n},(_,r)=>Array.from({length:n},(_,c)=>project(c,r)));
  return {canvas:rectified,homography:H,distortion,gridXY,hIdeal:H,gridFirst:first,gridLast:last,gridPitch:stride,sourceCanvasSize:[w,h],
    resampling:{method:"OpenCV-style INTER_CUBIC remap",map_coordinate_dtype:"float32",fractional_map_precision_bits:5,border_mode:"constant",border_color:"Python-compatible perimeter median"}};
}

export function normalizeGridCorners(points) {
  assert(points.length===4,"Click four outermost grid intersections.");
  const p=points.map(q=>[Number(q[0]),Number(q[1])]);
  const area=p.reduce((s,q,i)=>{const z=p[(i+1)%4];return s+q[0]*z[1]-z[0]*q[1];},0);
  assert(Math.abs(area)>100,"The selected quadrilateral is too small or degenerate.");
  // User clicks must be TL, TR, BR, BL; reject crossed/bow-tie shapes.
  const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);
  const turns=p.map((q,i)=>cross(q,p[(i+1)%4],p[(i+2)%4]));
  assert(turns.every(v=>v>0)||turns.every(v=>v<0),"Click corners in perimeter order: top-left, top-right, bottom-right, bottom-left.");
  return p;
}

export function deriveState(prediction, n, occThreshold=0.55, confidenceThreshold=0.55) {
  const stateLogits=prediction.stateLogits, occLogits=prediction.occlusionLogits;
  const pixels=n*n, raw=[],safe=[],occlusion=[],uncertain=[];
  const probs=new Float32Array(3*pixels), occ=new Float32Array(pixels), maxConf=new Float32Array(pixels), states=new Uint8Array(pixels);
  for(let i=0;i<pixels;i++){
    const p=softmax([stateLogits[i],stateLogits[pixels+i],stateLogits[2*pixels+i]]);
    probs[i]=p[0];probs[pixels+i]=p[1];probs[2*pixels+i]=p[2];
    const state=p[1]>p[0]?(p[2]>p[1]?2:1):(p[2]>p[0]?2:0);
    const conf=Math.max(...p),o=sigmoid(occLogits[i]);states[i]=state;maxConf[i]=conf;occ[i]=o;
    if(o>=occThreshold||conf<confidenceThreshold)uncertain.push([Math.floor(i/n),i%n]);
  }
  for(let r=0;r<n;r++){
    let a="",b="",c="";
    for(let col=0;col<n;col++){
      const i=r*n+col,s=SYMBOLS[states[i]],oc=occ[i]>=occThreshold;
      a+=s;b+=(uncertain.some(p=>p[0]===r&&p[1]===col) ? "?" : s);c+=(oc?"!":".");
    }
    raw.push(a);safe.push(b);occlusion.push(c);
  }
  return {rawRows:raw,safeRows:safe,occlusionRows:occlusion,uncertainPoints:uncertain,states,probabilities:probs,occlusionProbabilities:occ,confidence:maxConf};
}

export function makeOverlay(rectifiedCanvas, result, n, first, last) {
  const canvas=document.createElement("canvas");canvas.width=512;canvas.height=512;
  const ctx=canvas.getContext("2d");ctx.drawImage(rectifiedCanvas,0,0);
  const pitch=(last-first)/(n-1),radius=Math.max(3,Math.round(8*.70));
  const uncertain=new Set(result.uncertainPoints.map(([r,c])=>`${r},${c}`));
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    const i=r*n+c,state=result.states[i];if(state!==0){const x=first+pitch*c,y=first+pitch*r;
      ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fillStyle=state===1?"rgb(24,24,24)":"rgb(245,245,245)";ctx.fill();
      ctx.lineWidth=2;ctx.strokeStyle=state===1?"rgb(35,105,255)":"rgb(255,40,40)";ctx.stroke();
    }
    if(uncertain.has(`${r},${c}`)){const x=first+pitch*c,y=first+pitch*r;ctx.beginPath();ctx.arc(x,y,11,0,Math.PI*2);ctx.lineWidth=2;ctx.strokeStyle=result.occlusionProbabilities[i]>=.55?"rgb(230,35,190)":"rgb(255,160,15)";ctx.stroke();}
  }
  return canvas;
}

export function makeHeatmapCanvas(letterboxedCanvas, heatmapTensor) {
  const canvas=document.createElement("canvas");canvas.width=512;canvas.height=512;
  const ctx=canvas.getContext("2d");ctx.drawImage(letterboxedCanvas,0,0);
  const h=256,w=256,data=heatmapTensor,hm=document.createElement("canvas");hm.width=w;hm.height=h;
  const hctx=hm.getContext("2d"),img=hctx.createImageData(w,h);
  for(let i=0;i<w*h;i++){
    const v=sigmoid(data[i]),a=Math.min(210,Math.round(v*250));
    img.data[i*4]=255;img.data[i*4+1]=Math.round(230*(1-v));img.data[i*4+2]=25;img.data[i*4+3]=a;
  }
  hctx.putImageData(img,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(hm,0,0,512,512);
  return canvas;
}

export function makeOcclusionCanvas(rectifiedCanvas, probabilities, n) {
  const canvas=document.createElement("canvas");canvas.width=512;canvas.height=512;
  const ctx=canvas.getContext("2d");ctx.drawImage(rectifiedCanvas,0,0);
  const grid=document.createElement("canvas");grid.width=n;grid.height=n;
  const g=grid.getContext("2d"),img=g.createImageData(n,n);
  for(let i=0;i<n*n;i++){const v=Math.round(255*probabilities[i]);img.data[i*4]=v;img.data[i*4+1]=Math.round(v*.35);img.data[i*4+2]=Math.round(255-v);img.data[i*4+3]=255;}
  g.putImageData(img,0,0);ctx.imageSmoothingEnabled=false;ctx.globalAlpha=.7;ctx.drawImage(grid,0,0,512,512);ctx.globalAlpha=1;return canvas;
}

export function canvasDataURL(canvas) { return canvas.toDataURL("image/png"); }
