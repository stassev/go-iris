// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import {
  canvasToNchw, letterboxCanvas, normalizeRoiQuad, blurOutsideRoiCanvas, roiCropCanvas,
  roiCropCanvasFromSourceROI, rectifyWithFittedGrid, imageInputTensor, adaptiveWhiteBalanceCanvas, projectionGeometryV3, projectionGeometryLegacyV1,
  deriveState, makeOverlay, makeHeatmapCanvas, makeOcclusionCanvas, canvasDataURL, softmax,
} from "./inference.mjs";
import {
  extractHeatmapPeaks, decodeGlobalLattice, fitDistortionAwareGrid, fitGridOverlay,
  manualGridAnchorCoordinates, projectManualGridPoint,
} from "./grid-decoder.mjs";
import { createRoiEditor } from "./roi-editor.mjs";
import { createManualGridEditor, orderManualGridCorners } from "./manual-grid-editor.mjs";
import { applyGoMove, boardSignature, otherColor, positionSgf, replayMoves, createGameTree, appendGameTreeMove, getGameTreeNode, gameTreePath, gameTreeSummary, navigateGameTree, serializeGameTreeSgf, parseSgfGame } from "./go-game.mjs";
import { OgsClient, parseOgsGameId, ogsGameDataToTree } from "./online-providers.mjs";
import { BrowserKataGo, encodeKataGoPosition, resolveBrowserKataGoSettings, kataGoIndexToMove } from "./browser-katago.mjs";
import { createPhysicalWhiteBalanceSession } from "./physical-white-balance-session.mjs";
import { applyExposureCompensationCanvas } from "./exposure-compensation.mjs";
import { detectLegacyStoneBoard } from "./legacy-stone-detector.mjs";
import { resolveOrtWasmPathPrefix } from "./ort-runtime-paths.mjs";

(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const cfg = window.GO_BOARD_BROWSER_CONFIG || {};
  const ORT_VERSION = String(cfg.onnxRuntimeVersion || "1.31.1");
  const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const DETECTOR_THRESHOLD = Number(cfg.gridThreshold ?? 0.035);
  const DETECTOR_BUDGET_MULTIPLIER = Number(cfg.gridBudgetMultiplier ?? 2.0);
  const GRID_CANVAS_SIZE = 512;
  const HEATMAP_SIZE = 256;
  const ui = {
    runtimeStatus:$('runtimeStatus'), imageFile:$('imageFile'), cameraButton:$('cameraButton'), blankGameButton:$('blankGameButton'),
    stopCameraButton:$('stopCameraButton'), captureButton:$('captureButton'), cameraWrap:$('cameraWrap'),
    cameraSelect:$('cameraSelect'), cameraVideo:$('cameraVideo'), photoBox:$('photoBox'), photoStage:$('photoStage'),
    photoCanvas:$('photoCanvas'), roiOverlay:$('roiOverlay'), manualGridOverlay:$('manualGridOverlay'), roiLoupe:$('roiLoupe'),
    loupeCanvas:$('loupeCanvas'), loupeLabel:$('loupeLabel'), emptyPreview:$('emptyPreview'),
    boardSize:$('boardSize'), whiteBalanceTemperature:$('whiteBalanceTemperature'), whiteBalanceNote:$('whiteBalanceNote'),
    exposureCompensation:$('exposureCompensation'), exposureNote:$('exposureNote'), undoRoi:$('undoRoi'), clearRoi:$('clearRoi'), useWholePhoto:$('useWholePhoto'),
    roiStatus:$('roiStatus'), processButton:$('processButton'), manualGridButton:$('manualGridButton'), manualGridPanel:$('manualGridPanel'),
    manualGridSize:$('manualGridSize'), manualGridStatus:$('manualGridStatus'), startManualGrid:$('startManualGrid'),
    useManualGrid:$('useManualGrid'), cancelManualGrid:$('cancelManualGrid'), resetCameraButton:$('resetCameraButton'), progress:$('progress'),
    progressText:$('progressText'), errorBox:$('errorBox'), resultPanel:$('resultPanel'),
    boardCanvas:$('boardCanvas'), boardTitle:$('boardTitle'), adjustManualGrid:$('adjustManualGrid'), asciiOutput:$('asciiOutput'),
    resetBoard:$('resetBoard'), copyAscii:$('copyAscii'), downloadAscii:$('downloadAscii'), downloadRawAscii:$('downloadRawAscii'),
    downloadSgf:$('downloadSgf'), resultNotes:$('resultNotes'), gamePanel:$('gamePanel'), boardInstruction:$('boardInstruction'),
    humanColor:$('humanColor'), firstToMove:$('firstToMove'),
    engineStatus:$('engineStatus'), startGame:$('startGame'), engineMove:$('engineMove'), analyzeBrowserKataGo:$('analyzeBrowserKataGo'),
    browserEngineOptions:$('browserEngineOptions'), browserStrengthWrap:$('browserStrengthWrap'), browserStrength:$('browserStrength'), browserVisits:$('browserVisits'), browserTimeMs:$('browserTimeMs'), browserThreads:$('browserThreads'),
    browserOpponentStyle:$('browserOpponentStyle'), humanSLControls:$('humanSLControls'), humanSLRank:$('humanSLRank'), humanSLEra:$('humanSLEra'),
    humanPass:$('humanPass'), undoGameMove:$('undoGameMove'), downloadGameSgf:$('downloadGameSgf'),
    gameStatus:$('gameStatus'), playMode:$('playMode'), importSgfButton:$('importSgfButton'), sgfFile:$('sgfFile'), gameNodeSelect:$('gameNodeSelect'), ogsClientId:$('ogsClientId'), ogsConnectUrl:$('ogsConnectUrl'), connectOgs:$('connectOgs'), disconnectOgs:$('disconnectOgs'), logoutOgs:$('logoutOgs'), ogsStatus:$('ogsStatus'), debugPanel:$('debugPanel'),
    debugGallery:$('debugGallery'), report:$('report'), modelStatus:$('modelStatus'),
  };
  const state = {
    image:null, file:null, roiPoints:[], selecting:false, wholePhoto:false, stream:null,
    manifest:null, gridSession:null, stateSessions:new Map(), manualTransform:null,
    lastGridPartial:null, manualGridActive:false, manualGridImage:null, manualGridSize:null, blankBoardMode:false,
    boardSize:19, board:[], rawRows:[], safeRows:[], uncertain:new Set(), originalUncertain:new Set(),
    latestResult:null, latestDebug:null, exposureReport:null,
  };
  let game = null;
  let browserEngine = null;
  // Enable the camera/ROI workflow when this page is embedded for physical-board play.
  let physicalSessionEnabled = new URLSearchParams(location.search).get("physical") === "1";
  const physicalWhiteBalanceSession = createPhysicalWhiteBalanceSession(physicalSessionEnabled);
  const defaultWhiteBalanceNote = ui.whiteBalanceNote?.textContent || "";
  const DEFAULT_EXPOSURE_EV = -0.2;
  const defaultExposureNote = ui.exposureNote?.textContent || "";
  let exposureRevision = 0;
  let lastPositionWorkflow = "";
  let ogsClient = null;
  let analysisGeneration = 0;
  if (ui.ogsClientId) ui.ogsClientId.value = String(cfg.ogsClientId || "");
  function readWhiteBalanceTarget() {
    const field=ui.whiteBalanceTemperature;
    const raw=String(field?.value??"5500").trim();
    const target=Number(raw);
    const valid=raw!==""&&Number.isInteger(target)&&(target===0||(target>=3500&&target<=7000));
    const message=valid?"":"Enter 0 to disable white balance, or an integer target from 3500 to 7000 K.";
    field?.setCustomValidity(message);
    if(!valid)throw new Error(message);
    return target;
  }
  function updateWhiteBalanceControlNote() {
    if (ui.whiteBalanceTemperature) ui.whiteBalanceTemperature.disabled = false;
    if (!ui.whiteBalanceNote) return;
    ui.whiteBalanceNote.textContent = physicalSessionEnabled
      ? "Physical-board session active. You can change this target at any time; the selected value is used for the next photograph. The adaptive correction is re-estimated for each image. This affects stone-colour classification, not grid detection. Use 0 to disable correction. Your choice is saved in this browser."
      : defaultWhiteBalanceNote;
  }
  function applyPhysicalWhiteBalanceTarget() {
    const selected = readWhiteBalanceTarget();
    const resolved = physicalWhiteBalanceSession.resolve(selected);
    updateWhiteBalanceControlNote();
    return resolved.target;
  }
  try {
    const savedWhiteBalance=localStorage.getItem("gbf_photo_white_balance_target_k_v1");
    if(ui.whiteBalanceTemperature&&savedWhiteBalance!==null) {
      const saved=Number(savedWhiteBalance);
      if(Number.isInteger(saved)&&(saved===0||(saved>=3500&&saved<=7000)))ui.whiteBalanceTemperature.value=String(saved);
    }
  } catch {}
  if(ui.whiteBalanceTemperature) {
    ui.whiteBalanceTemperature.addEventListener("input",()=>{
      ui.whiteBalanceTemperature.setCustomValidity("");
      updateWhiteBalanceControlNote();
    });
    ui.whiteBalanceTemperature.addEventListener("change",()=>{
      try {
        const target=readWhiteBalanceTarget();
        try{localStorage.setItem("gbf_photo_white_balance_target_k_v1",String(target));}catch{}
      } catch {}
      updateWhiteBalanceControlNote();
    });
  }
  function readExposureCompensation() {
    const field = ui.exposureCompensation;
    const raw = String(field?.value ?? DEFAULT_EXPOSURE_EV).trim();
    const value = Number(raw);
    const valid = raw !== "" && Number.isFinite(value) && value >= -4 && value <= 2;
    const message = valid ? "" : "Enter an exposure compensation from -4.0 to +2.0 EV.";
    field?.setCustomValidity(message);
    if (!valid) throw new Error(message);
    return Math.round(value * 10) / 10;
  }
  function previewExposureCompensation() {
    const raw = String(ui.exposureCompensation?.value ?? DEFAULT_EXPOSURE_EV).trim();
    const value = Number(raw);
    return raw !== "" && Number.isFinite(value) && value >= -4 && value <= 2
      ? Math.round(value * 10) / 10
      : DEFAULT_EXPOSURE_EV;
  }
  function assertExposureSnapshot(revision, selectedEv) {
    if (revision !== exposureRevision || readExposureCompensation() !== selectedEv) {
      const changed = new Error("Exposure compensation changed while recognition was running. Run recognition again with the selected EV.");
      changed.name = "ExposureChangedError";
      throw changed;
    }
  }
  function updateExposureNote() {
    if (!ui.exposureNote) return;
    const selected = previewExposureCompensation().toFixed(1);
    ui.exposureNote.textContent = physicalSessionEnabled
      ? `Physical-board session active. Current exposure: ${selected} EV. Changes apply to the next photograph, before grid and stone recognition. The setting is saved in this browser. Partly clipped highlights use surviving channels and local color relationships. Fully clipped patches are estimated from nearby smooth boundary pixels when possible; without surviving boundary evidence, the original detail is lost.`
      : defaultExposureNote.replace("Default: −0.2 EV", `Current: ${selected} EV`);
  }
  try {
    const savedExposure = localStorage.getItem("gbf_photo_exposure_ev_v1");
    if (ui.exposureCompensation && savedExposure !== null) {
      const saved = Number(savedExposure);
      if (Number.isFinite(saved) && saved >= -4 && saved <= 2) {
        ui.exposureCompensation.value = saved.toFixed(1);
      }
    }
  } catch {}
  if (ui.exposureCompensation) {
    ui.exposureCompensation.addEventListener("input", () => {
      exposureRevision++;
      ui.exposureCompensation.setCustomValidity("");
      updateExposureNote();
      if (state.image) {
        state.latestResult = null;
        state.latestDebug = null;
        ui.resultPanel.hidden = true;
        ui.debugPanel.hidden = true;
        notifyParent("gbf-photo-position-invalidated", { exposureChanged: true });
      }
    });
    ui.exposureCompensation.addEventListener("change", () => {
      try {
        const selected = readExposureCompensation();
        try { localStorage.setItem("gbf_photo_exposure_ev_v1", selected.toFixed(1)); } catch {}
        updateExposureNote();
        if (state.image) {
          drawPhoto();
          status(`Exposure set to ${selected.toFixed(1)} EV · run recognition again`);
        }
      } catch {}
    });
  }
  updateExposureNote();
  try { if (ui.ogsConnectUrl) ui.ogsConnectUrl.value = sessionStorage.getItem("gbf_ogs_pending_game_v1") || ""; } catch {}

  const modelsBase = String(cfg.modelsBaseUrl || "models/");
  const manifestUrl = String(cfg.manifestUrl || `${modelsBase}manifest.json`);
  const modelUrl = file => new URL(`${modelsBase}${file}`, document.baseURI).href;

  function status(message,kind="pending") { ui.runtimeStatus.textContent=message;ui.runtimeStatus.className=`status ${kind}`; }
  function error(message) { ui.errorBox.hidden=!message;ui.errorBox.textContent=message||""; }
  function canRun(){return Boolean(state.image && (state.wholePhoto || state.roiPoints.length===4) && state.manifest);}
  function busy(on,message="Running the neural networks and geometric decoder in this browser…") {
    ui.processButton.disabled=on||!canRun();ui.progress.hidden=!on;
    if(on){ui.progressText.textContent=message;error("");}
  }
  function cellKey(r,c){return `${r},${c}`;}
  function modelCard(title,ok,detail=""){
    const el=document.createElement("div");el.className="model-card";
    const h=document.createElement("strong");h.textContent=title;
    const s=document.createElement("span");s.className=ok?"ok":"bad";s.textContent=ok?"Available":"Missing / not exported";
    const d=document.createElement("small");d.textContent=detail;
    el.append(h,s,d);return el;
  }

  async function fetchAndVerify(url,expectedSha){
    const response=await fetch(url,{cache:"no-cache"});
    if(!response.ok)throw new Error(`Could not load ${url} (HTTP ${response.status}).`);
    const buffer=await response.arrayBuffer();
    if(expectedSha&&crypto?.subtle){
      const digest=await crypto.subtle.digest("SHA-256",buffer);
      const hex=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("");
      if(hex.toLowerCase()!==String(expectedSha).toLowerCase())throw new Error(`SHA-256 mismatch for ${url}. Replace the model file with a copy matching the expected SHA-256.`);
    }
    return buffer;
  }
  async function createSession(entry){
    const url=modelUrl(entry.file),bytes=await fetchAndVerify(url,entry.sha256);
    return window.ort.InferenceSession.create(new Uint8Array(bytes),{
      executionProviders:[String(cfg.executionProvider||"wasm")],graphOptimizationLevel:"all",
    });
  }
  async function loadOrtRuntime(){
    if(window.ort?.InferenceSession)return;
    const scriptUrl=String(cfg.ortScriptUrl||`${ORT_CDN_BASE}ort.min.js`);
    await new Promise((resolve,reject)=>{
      const script=document.createElement("script");script.src=scriptUrl;script.async=true;script.crossOrigin="anonymous";
      script.onload=resolve;script.onerror=()=>reject(new Error(`Could not load ONNX Runtime Web from ${scriptUrl}.`));
      document.head.append(script);
    });
    if(!window.ort?.InferenceSession)throw new Error("ONNX Runtime Web did not expose InferenceSession.");
  }
  async function initialise(){
    try{
      await loadOrtRuntime();
      // ONNX Runtime dynamically imports its WASM helper .mjs module. A relative
      // prefix such as "vendor/onnxruntime-web/" is treated as a bare module
      // specifier by Chromium and fails before an HTTP request reaches the server.
      // Resolve the configured local/CDN prefix against this static page so the
      // worker always receives an absolute URL, including when deployed below a
      // path prefix (for example /site-browser/).
      const wasmPathPrefix=resolveOrtWasmPathPrefix(cfg.wasmBaseUrl,document.baseURI,ORT_CDN_BASE);
      window.ort.env.wasm.wasmPaths=wasmPathPrefix;
      // Single-thread WASM avoids SharedArrayBuffer / COOP / COEP requirements.
      window.ort.env.wasm.numThreads=1;window.ort.env.wasm.proxy=false;
      const res=await fetch(new URL(manifestUrl,document.baseURI),{cache:"no-cache"});
      if(!res.ok)throw new Error(`Model manifest missing at ${manifestUrl}. Export your .pt checkpoints into site-browser/models/.`);
      state.manifest=await res.json();
      if(state.manifest.pipeline!=="19.34.3")throw new Error(`Unsupported detector pipeline ${state.manifest.pipeline}; this browser build expects 19.34.3.`);
      if(state.manifest.runtime?.name!=="onnxruntime-web"||String(state.manifest.runtime?.version)!==ORT_VERSION)
        throw new Error(`The model manifest expects ONNX Runtime Web ${state.manifest.runtime?.version}; config.js is set to ${ORT_VERSION}.`);
      const cards=[],grid=state.manifest.files?.grid_detector;
      const gridColorSpace=String(grid?.input?.color_space||"rgb").toLowerCase();
      if(!["rgb","lab"].includes(gridColorSpace))throw new Error(`Unsupported grid detector input color space: ${gridColorSpace}.`);
      const gridInputLabel=gridColorSpace==="lab"?"normalized CIELAB D65/2° (L*/100, a*/128, b*/128)":"normalized sRGB (RGB/255)";
      cards.push(modelCard("Grid detector · 19.34.3",Boolean(grid?.file),grid?.file?`${grid.file} · ${gridInputLabel}`:"Grid ONNX missing"));
      for(const n of [9,13,19]){const item=state.manifest.files?.state_classifiers?.[String(n)];cards.push(modelCard(`Stone classifier · ${n}×${n}`,Boolean(item?.file),item?.file||"State ONNX missing"));}
      ui.modelStatus.replaceChildren(...cards);
      status("ONNX Runtime Web ready · full 19.34.3 geometric inference enabled","ok");
      updateRoiControls();
    }catch(e){state.manifest=null;status("Browser models not ready","error");ui.modelStatus.textContent=e.message;error(e.message);}
  }
  async function getGridSession(){
    if(state.gridSession)return state.gridSession;
    const entry=state.manifest.files.grid_detector;if(!entry?.file)throw new Error("Grid detector ONNX file is absent from the model manifest.");
    status("Loading grid network…");state.gridSession=await createSession(entry);status("Grid network loaded","ok");return state.gridSession;
  }
  async function getStateSession(n){
    if(state.stateSessions.has(n))return state.stateSessions.get(n);
    const entry=state.manifest.files.state_classifiers[String(n)];if(!entry?.file)throw new Error(`The ${n}×${n} state network is missing from the manifest.`);
    status(`Loading ${n}×${n} stone classifier…`);const session=await createSession(entry);state.stateSessions.set(n,session);status(`${n}×${n} stone network loaded`,`ok`);return session;
  }

  function loadFile(file,{preserveCalibration=false}={}){
    if(!file)return;
    if(!file.type.startsWith("image/")){error("Please select an image file.");return;}
    const previousImage=state.image;
    const savedRoi=preserveCalibration&&previousImage?state.roiPoints.map(point=>[...point]):[];
    const savedWholePhoto=Boolean(preserveCalibration&&state.wholePhoto);
    const savedManual=preserveCalibration&&state.manualGridActive&&previousImage
      ?{anchors:manualGridEditor.getAnchors(),size:state.manualGridSize||Number(ui.manualGridSize.value),width:previousImage.naturalWidth,height:previousImage.naturalHeight}:null;
    state.file=file;state.roiPoints=savedRoi;state.wholePhoto=savedWholePhoto;
    state.selecting=!savedWholePhoto&&savedRoi.length<4;state.latestResult=null;state.latestDebug=null;
    // A newly loaded photograph invalidates the previous result immediately.
    // The parent must not allow Done to import a stale board while the new
    // photograph is still loading, being calibrated or being recognized.
    notifyParent("gbf-photo-position-invalidated",{preserveCalibration:Boolean(preserveCalibration)});
    const url=URL.createObjectURL(file),img=new Image();
    img.onload=()=>{
      const scaleX=savedManual&&savedManual.width?img.naturalWidth/savedManual.width:1;
      const scaleY=savedManual&&savedManual.height?img.naturalHeight/savedManual.height:1;
      if(preserveCalibration&&previousImage&&savedRoi.length===4){
        const sx=img.naturalWidth/previousImage.naturalWidth,sy=img.naturalHeight/previousImage.naturalHeight;
        state.roiPoints=savedRoi.map(([x,y])=>[x*sx,y*sy]);
      }
      state.image=img;
      ui.photoCanvas.width=img.naturalWidth;ui.photoCanvas.height=img.naturalHeight;
      ui.roiOverlay.width=img.naturalWidth;ui.roiOverlay.height=img.naturalHeight;
      state.manualTransform=letterboxCanvas(imageSourceCanvas(),GRID_CANVAS_SIZE,18).transform;
      state.lastGridPartial=null;ui.manualGridPanel.hidden=true;
      if(savedManual&&savedManual.anchors.length===20){
        state.manualGridImage=img;state.manualGridSize=savedManual.size;state.manualGridActive=true;
        manualGridEditor.setBoardSize(savedManual.size);
        manualGridEditor.setAnchors(savedManual.anchors.map(point=>({...point,x:point.x*scaleX,y:point.y*scaleY})));
        manualGridEditor.setActive(false);
      }else{
        state.manualGridImage=null;state.manualGridSize=null;state.manualGridActive=false;manualGridEditor.setActive(false);
      }
      ui.photoStage.hidden=false;ui.emptyPreview.hidden=true;ui.resultPanel.hidden=true;ui.debugPanel.hidden=true;
      roiEditor.hideLoupe();drawPhoto();updateRoiControls();error("");URL.revokeObjectURL(url);
      // On later physical-game photographs, rerun the saved calibration
      // directly. Calling .click() on a disabled hidden button can silently
      // do nothing and leave the parent session stuck in “Processing”.
      if(physicalSessionEnabled&&preserveCalibration&&previousImage){
        requestAnimationFrame(()=>{
          if(savedManual&&savedManual.anchors.length===20){
            ui.manualGridSize.value=String(savedManual.size);
            void runManualGridInference({automaticCapture:true});
          }else if(state.wholePhoto||state.roiPoints.length===4){
            void runAutomaticRecognition({automaticCapture:true});
          }else{
            const message="The new camera photo has no reusable board calibration. Open the photo editor, select the whole photograph or four ROI corners, then run board recognition before capturing another move.";
            error(message);status("Physical-photo calibration unavailable","error");
            notifyParent("gbf-photo-position-error",{message});
          }
        });
      }
    };
    img.onerror=()=>{URL.revokeObjectURL(url);error("The browser could not decode this photograph.");notifyParent("gbf-photo-position-error",{message:"The browser could not decode the captured photograph."});};img.src=url;
  }
  function drawPhoto(){
    const c=ui.photoCanvas,ctx=c.getContext("2d");
    ctx.clearRect(0,0,c.width,c.height);
    if(state.image){
      ctx.drawImage(state.image,0,0);
      state.exposureReport=applyExposureCompensationCanvas(c,previewExposureCompensation());
    }
    roiEditor.render();
  }
  function updateRoiControls(){
    const count=state.roiPoints.length;ui.undoRoi.disabled=count===0;ui.clearRoi.disabled=count===0;
    ui.useWholePhoto.disabled=!state.image||state.wholePhoto;
    if(state.wholePhoto)ui.roiStatus.textContent="Whole photograph selected. A rough ROI usually improves the grid detector.";
    else if(!count)ui.roiStatus.textContent="Click four approximate points around the board. Drag numbered handles to adjust them; hover for a 4× placement loupe.";
    else if(count<4)ui.roiStatus.textContent=`${count}/4 ROI points selected. Continue clicking around the board; drag a numbered point to refine it.`;
    else ui.roiStatus.textContent="ROI ready. Drag any numbered handle to adjust it. The shaded area is excluded from the sharp region; the detector finds the true grid itself.";
    ui.processButton.disabled=!canRun();
    ui.manualGridButton.disabled=!state.image;
    roiEditor.render();
  }
  function onRoiChanged(){
    state.latestResult=null;state.latestDebug=null;
    ui.resultPanel.hidden=true;ui.debugPanel.hidden=true;
    updateRoiControls();
  }
  const roiEditor=createRoiEditor({
    imageCanvas:ui.photoCanvas,overlayCanvas:ui.roiOverlay,host:ui.photoBox,
    loupe:ui.roiLoupe,loupeCanvas:ui.loupeCanvas,loupeLabel:ui.loupeLabel,
    getPoints:()=>state.roiPoints,setPoints:points=>{state.roiPoints=points;state.wholePhoto=false;},
    getImage:()=>state.image,isSelecting:()=>state.selecting,setSelecting:value=>{state.selecting=value;},
    onChange:onRoiChanged,zoom:4,
  });
  function onManualGridChanged(detail={}) {
    const calibration=detail.calibration;
    const rmse=calibration?.diagnostics?.reprojection_rmse_px;
    const usable=Boolean(calibration&&Number.isFinite(rmse)&&rmse<=10);
    ui.useManualGrid.disabled=!usable||!state.manifest||!state.image;
    if(detail.fitError){ui.manualGridStatus.textContent=`Grid fit needs adjustment: ${detail.fitError}`;return;}
    if(!calibration){ui.manualGridStatus.textContent="Align the four yellow corners, then all sixteen cyan edge controls (T/R/B/L) with their corresponding visible grid intersections.";return;}
    const d=calibration.distortion;
    const warning=calibration.diagnostics.warning?` ${calibration.diagnostics.warning}`:"";
    const rmseNote=usable?`${rmse.toFixed(2)} px anchor fit`:`${rmse.toFixed(2)} px anchor fit — adjust the handles until the fit is ≤10 px`;
    ui.manualGridStatus.textContent=`Manual ${Number(ui.manualGridSize.value)}×${Number(ui.manualGridSize.value)} grid · ${rmseNote} · k1 ${d.k1.toFixed(4)}, k2 ${d.k2.toFixed(4)}, p1 ${d.p1.toFixed(4)}, p2 ${d.p2.toFixed(4)}.${warning}`;
  }
  const manualGridEditor=createManualGridEditor({
    imageCanvas:ui.photoCanvas,overlayCanvas:ui.manualGridOverlay,
    getTransform:()=>state.manualTransform,
    host:ui.photoBox,loupe:ui.roiLoupe,loupeCanvas:ui.loupeCanvas,loupeLabel:ui.loupeLabel,zoom:4,
    onChange:onManualGridChanged,
  });
  ui.imageFile.addEventListener("change",e=>{const file=e.target.files?.[0];e.target.value="";if(file)loadFile(file);});
  ui.undoRoi.addEventListener("click",()=>{state.roiPoints.pop();state.wholePhoto=false;state.selecting=true;roiEditor.render();updateRoiControls();});
  ui.clearRoi.addEventListener("click",()=>{state.roiPoints=[];state.wholePhoto=false;state.selecting=true;roiEditor.render();updateRoiControls();});
  ui.useWholePhoto.addEventListener("click",()=>{state.roiPoints=[];state.wholePhoto=true;state.selecting=false;roiEditor.render();updateRoiControls();});
  function manualInitialCorners(partial,n) {
    const transform=state.manualTransform;
    const seedParams=partial?.calibration?.params||partial?.decoded?.params;
    if(seedParams&&Number(partial.boardSize)===Number(n)){
      const layout=manualGridAnchorCoordinates(Number(n));
      const toSource=point=>[(point[0]-transform.left)/transform.scale,(point[1]-transform.top)/transform.scale];
      const anchors=layout.map(a=>{
        const p=projectManualGridPoint(seedParams,a.col,a.row);
        const q=toSource(p);
        return {...a,x:q[0],y:q[1],confidence:1};
      });
      return {anchors};
    }
    let corners;
    if(state.roiPoints.length===4)corners=orderManualGridCorners(state.roiPoints);
    else {
      const w=ui.photoCanvas.width,h=ui.photoCanvas.height;
      corners=[[.08*w,.08*h],[.92*w,.08*h],[.92*w,.92*h],[.08*w,.92*h]];
    }
    return {corners};
  }
  function beginManualGrid({reset=false, seedPartial=null}={}) {
    if(!state.image)return;
    const n=Number(ui.manualGridSize.value);
    const existing=manualGridEditor.getAnchors();
    const initializedForPhoto=state.manualGridImage===state.image&&existing.length===20;
    if(reset||!initializedForPhoto){
      const seed=manualInitialCorners(seedPartial,n);
      if(seed.anchors)manualGridEditor.setAnchors(seed.anchors);else manualGridEditor.seed(n,seed.corners);
      state.manualGridImage=state.image;state.manualGridSize=n;
    }else if(state.manualGridSize!==n){
      manualGridEditor.setBoardSize(n);state.manualGridSize=n;
    }
    state.manualGridActive=true;state.selecting=false;roiEditor.hideLoupe();roiEditor.render();
    manualGridEditor.setActive(true);
    onManualGridChanged({calibration:manualGridEditor.getCalibration(),fitError:manualGridEditor.getFitError()});
  }
  function showManualGridFallback(partial,errorMessage) {
    state.lastGridPartial=partial||null;
    const suggested=ui.boardSize.value==="auto"?(partial?.predictedSize||19):Number(ui.boardSize.value);
    if(state.manualGridImage!==state.image)ui.manualGridSize.value=String([9,13,19].includes(Number(suggested))?suggested:19);
    ui.manualGridPanel.hidden=false;
    ui.manualGridStatus.textContent=`Automatic calibration did not return a usable grid. ${errorMessage||"You can place the grid manually."} Align the four yellow corners and sixteen cyan edge controls with the physical intersections.`;
    ui.manualGridPanel.scrollIntoView({behavior:"smooth",block:"nearest"});
  }
  ui.manualGridButton.addEventListener("click",()=>{
    if(!state.image)return;
    if(state.manualGridImage!==state.image){
      const suggested=ui.boardSize.value==="auto"?19:Number(ui.boardSize.value);
      ui.manualGridSize.value=String([9,13,19].includes(suggested)?suggested:19);
    }
    ui.manualGridPanel.hidden=false;
    try{beginManualGrid();ui.manualGridStatus.textContent="Hand-draw mode: align the four yellow corners and sixteen cyan edge observations with visible physical intersections. The curved grid updates with the fitted camera model.";ui.manualGridPanel.scrollIntoView({behavior:"smooth",block:"nearest"});}
    catch(e){error(`Could not initialize manual grid: ${e.message}`);}
  });
  ui.adjustManualGrid.addEventListener("click",()=>{
    const grid=state.latestDebug?.grid;
    if(!grid||grid.isManual)return;
    state.lastGridPartial=grid;
    ui.manualGridSize.value=String(grid.boardSize);
    ui.manualGridPanel.hidden=false;
    try{
      beginManualGrid({seedPartial:grid});
      const rmse=manualGridEditor.getCalibration()?.diagnostics?.reprojection_rmse_px;
      ui.manualGridStatus.textContent=Number.isFinite(rmse)&&rmse>10
        ? `Automatic grid loaded as a starting estimate, but its twenty-control manual fit is ${rmse.toFixed(1)} px. The 10 px safety limit prevents submission until you adjust the handles. The automatic result remains unchanged unless you choose to use a corrected manual grid.`
        : "Automatic grid loaded as the starting estimate. Adjust the four corners and sixteen edge observations; the curved grid is redrawn as the camera fit changes.";
      ui.manualGridPanel.scrollIntoView({behavior:"smooth",block:"nearest"});
    }
    catch(e){error(`Could not initialize manual grid: ${e.message}`);}
  });
  ui.startManualGrid.addEventListener("click",()=>{
    try{beginManualGrid({reset:true});}
    catch(e){error(`Could not reset manual grid: ${e.message}`);}
  });
  ui.resetCameraButton.addEventListener("click",()=>{
    try{
      manualGridEditor.resetCameraDistortion();
      ui.manualGridStatus.textContent="Camera distortion reset. The four corners remain fixed; the sixteen cyan controls now follow straight projective boundary lines.";
    }catch(e){error(`Could not reset camera distortion: ${e.message}`);}
  });
  ui.manualGridSize.addEventListener("change",()=>{
    if(!manualGridEditor.getAnchors().length)return;
    try{const n=Number(ui.manualGridSize.value);manualGridEditor.setBoardSize(n);state.manualGridSize=n;}
    catch(e){error(`Could not change manual grid size: ${e.message}`);}
  });
  ui.cancelManualGrid.addEventListener("click",()=>{
    state.manualGridActive=false;manualGridEditor.setActive(false);ui.manualGridPanel.hidden=true;
    state.selecting=!state.wholePhoto&&state.roiPoints.length<4;roiEditor.render();updateRoiControls();
  });

  async function refreshCameraList(){
    if(!ui.cameraSelect||!navigator.mediaDevices?.enumerateDevices)return;
    try{
      const devices=(await navigator.mediaDevices.enumerateDevices()).filter(item=>item.kind==="videoinput");
      const selected=state.stream?.getVideoTracks?.()[0]?.getSettings?.().deviceId||ui.cameraSelect.value;
      ui.cameraSelect.replaceChildren(new Option("Default / rear camera",""));
      devices.forEach((device,index)=>ui.cameraSelect.add(new Option(device.label||`Camera ${index+1}`,device.deviceId)));
      if(selected&&[...ui.cameraSelect.options].some(option=>option.value===selected))ui.cameraSelect.value=selected;
    }catch{}
  }
  async function startCamera(){
    try{
      const deviceId=ui.cameraSelect?.value||"";
      const video=deviceId?{deviceId:{exact:deviceId}}:{facingMode:{ideal:"environment"}};
      state.stream=await navigator.mediaDevices.getUserMedia({video,audio:false});
      ui.cameraVideo.srcObject=state.stream;ui.cameraWrap.hidden=false;ui.cameraButton.disabled=true;ui.stopCameraButton.disabled=false;
      await ui.cameraVideo.play().catch(()=>{});
      if(!ui.cameraVideo.videoWidth)await new Promise(resolve=>ui.cameraVideo.addEventListener("loadedmetadata",resolve,{once:true}));
      await refreshCameraList();
      if(window.parent!==window)window.parent.postMessage({type:"gbf-camera-ready"},location.origin);
      return Boolean(state.stream&&ui.cameraVideo.videoWidth);
    }catch(e){error(`Camera unavailable: ${e.message}. Use HTTPS and allow camera permission.`);return false;}
  }
  ui.cameraButton.addEventListener("click",startCamera);
  function stopCamera(){if(state.stream)state.stream.getTracks().forEach(t=>t.stop());state.stream=null;ui.cameraVideo.srcObject=null;ui.cameraWrap.hidden=true;ui.cameraButton.disabled=false;ui.stopCameraButton.disabled=true;if(window.parent!==window)window.parent.postMessage({type:"gbf-camera-stopped"},location.origin);}
  ui.stopCameraButton.addEventListener("click",stopCamera);
  ui.cameraSelect?.addEventListener("change",()=>{if(state.stream){stopCamera();void startCamera();}});
  function notifyParent(type, detail={}){
    if(window.parent!==window) window.parent.postMessage({type,...detail},location.origin);
  }
  function notifyPhysicalParent(type, detail={}){
    if(physicalSessionEnabled) notifyParent(type,detail);
  }
  ui.captureButton.addEventListener("click",()=>{
    const v=ui.cameraVideo;
    if(!v.videoWidth){notifyParent("gbf-photo-position-error",{message:"The live camera has no decoded video frame yet. Wait for the camera preview, then retry."});return;}
    const c=document.createElement("canvas");c.width=v.videoWidth;c.height=v.videoHeight;c.getContext("2d").drawImage(v,0,0);
    notifyParent("gbf-photo-capture-started",{width:c.width,height:c.height});
    c.toBlob(blob=>{
      if(!blob){notifyParent("gbf-photo-position-error",{message:"The browser could not encode the camera frame as a JPEG."});return;}
      try{
        loadFile(new File([blob],`go-board-${Date.now()}.jpg`,{type:"image/jpeg"}),{preserveCalibration:physicalSessionEnabled});
      }catch(error){notifyParent("gbf-photo-position-error",{message:error?.message||String(error)});}
      if(!physicalSessionEnabled)stopCamera();
    },"image/jpeg",.94);
  });

  function tensorByName(result,name){const t=result[name];if(!t)throw new Error(`ONNX model did not return '${name}'.`);return t;}
  function imageSourceCanvas(exposureEv=previewExposureCompensation()){
    const c=document.createElement("canvas");c.width=state.image.naturalWidth;c.height=state.image.naturalHeight;
    c.getContext("2d").drawImage(state.image,0,0);
    state.exposureReport=applyExposureCompensationCanvas(c,exposureEv);
    return c;
  }
  function toCanvasPolygon(sourcePoints,transform){return sourcePoints.map(([x,y])=>[Math.fround(Math.fround(x)*transform.scale+transform.left),Math.fround(Math.fround(y)*transform.scale+transform.top)]);}
  function remapPeaksToFullCanvas(peaks,crop){
    const s=Math.max(crop.transform.scale,1e-8),left=crop.transform.left,top=crop.transform.top;
    return peaks.xy.map(([x,y])=>[crop.x0+(x-left)/s,crop.y0+(y-top)/s]);
  }
  async function runGridDetector(sourceCanvas,requestedSize,roiSourcePoints){
    const entry=state.manifest.files.grid_detector,session=await getGridSession();
    // Match Python ordering: blur the original-resolution detector image first,
    // then letterbox it. The separate state-model source remains the unblurred
    // 512px letterbox created from sourceCanvas below in processButton.
    const sourceBox=letterboxCanvas(sourceCanvas,GRID_CANVAS_SIZE,18);
    let detectionCanvas=sourceBox.canvas,roiCanvas=null,blurDiag=null,crop;
    if(roiSourcePoints){
      const roiQuad=normalizeRoiQuad(roiSourcePoints);
      roiCanvas=toCanvasPolygon(roiQuad,sourceBox.transform);
      const blurred=blurOutsideRoiCanvas(sourceCanvas,roiQuad);
      detectionCanvas=letterboxCanvas(blurred.canvas,GRID_CANVAS_SIZE,18).canvas;
      crop=roiCropCanvasFromSourceROI(detectionCanvas,roiQuad,sourceBox.transform,sourceCanvas.width,sourceCanvas.height,0.025);
      blurDiag=blurred.diagnostics;
    }else crop=roiCropCanvas(detectionCanvas,null);

    const inputSpec=entry.input||{};
    const inputColorSpace=String(inputSpec.color_space||"rgb").toLowerCase();
    if(!["rgb","lab"].includes(inputColorSpace))throw new Error(`Unsupported grid detector input color space: ${inputColorSpace}.`);
    const inputName=inputSpec.name||session.inputNames[0];
    const input=new window.ort.Tensor("float32",canvasToNchw(crop.canvas,inputColorSpace),[1,3,GRID_CANVAS_SIZE,GRID_CANVAS_SIZE]);
    const output=await session.run({[inputName]:input});
    const [heatName,rowName,colName,sizeName]=entry.outputs||["heatmap_logits","row_map","col_map","size_logits"];
    const heat=tensorByName(output,heatName),size=tensorByName(output,sizeName),sizeProbabilities=softmax(Array.from(size.data));
    const classes=entry.board_size_classes||[9,13,19],predictedSize=classes[sizeProbabilities.indexOf(Math.max(...sizeProbabilities))];
    const n=Number(requestedSize||predictedSize),peakBudget=Math.max(162,Math.ceil(DETECTOR_BUDGET_MULTIPLIER*n*n));
    const probabilities=new Float32Array(heat.data.length);
    for(let i=0;i<heat.data.length;i++)probabilities[i]=1/(1+Math.exp(-Math.max(-40,Math.min(40,heat.data[i]))));
    const extracted=extractHeatmapPeaks(probabilities,HEATMAP_SIZE,HEATMAP_SIZE,DETECTOR_THRESHOLD,peakBudget);
    const mappedPeaks={xy:remapPeaksToFullCanvas(extracted,crop),confidence:extracted.confidence,meta:extracted.meta};
    const partial={
      sourceCanvas:sourceBox.canvas,detectionCanvas,modelCanvas:crop.canvas,crop,roiCanvas,roiSourcePoints,
      // modelCanvas is deliberately retained as RGB for every debug preview;
      // inputColorSpace describes only the separate tensor sent to ONNX.
      inputColorSpace,blurDiagnostics:blurDiag,heatmap:heat,sizeProbabilities,predictedSize,boardSize:n,probabilities,
      rowMap:tensorByName(output,rowName),colMap:tensorByName(output,colName),peakBudget,peaks:mappedPeaks,
    };
    let decoded;
    try{
      decoded=decodeGlobalLattice({
        probability:probabilities,heatmapWidth:HEATMAP_SIZE,heatmapHeight:HEATMAP_SIZE,boardSize:n,
        threshold:DETECTOR_THRESHOLD,peakBudget,coordinateScale:Math.max(1,crop.transform.scale),
        roiPolygonCanvas:roiCanvas,scoringCanvas:detectionCanvas,preExtracted:mappedPeaks,
      });
    }catch(e){e.gridPartial={...partial};throw e;}
    const diagnostics=decoded.diagnostics;
    if(diagnostics.failure){
      const matches=diagnostics.matched_intersections||0;
      const e=new Error(`Automatic 19.34.3 grid fitting declined this photograph: ${diagnostics.failure.replaceAll("_"," ")}. It found ${matches} unique intersections on a ${n}×${n} lattice. Try a slightly wider ROI that contains the whole board and a little margin, or choose the correct board size manually.`);
      e.gridPartial={...partial,decoded,diagnostics};throw e;
    }
    if(decoded.points.length<Math.max(12,Math.ceil(n*n*.16))){const e=new Error(`Only ${decoded.points.length} grid intersections were fitted; too little support for safe rectification.`);e.gridPartial={...partial,decoded,diagnostics};throw e;}
    let calibration;
    try{calibration=fitDistortionAwareGrid(decoded.points);}catch(err){err.gridPartial={...partial,decoded,diagnostics};throw err;}
    if(calibration.diagnostics.reprojection_rmse_px>10){const e=new Error(`Camera fit was rejected: reprojection RMSE ${calibration.diagnostics.reprojection_rmse_px.toFixed(2)} px exceeds the production 10 px limit.`);e.gridPartial={...partial,decoded,diagnostics,calibration};throw e;}
    const fittedOverlay=fitGridOverlay(detectionCanvas,{params:calibration.params},n,decoded.points,calibration.diagnostics.inlier_threshold_px);
    return {...partial,decoded,calibration,fittedOverlay,diagnostics};
  }

  async function runStateModel(sourceCanvas,n,grid,exposureReport=state.exposureReport||null){
    const whiteBalanceTarget=applyPhysicalWhiteBalanceTarget();
    const entry=state.manifest.files.state_classifiers[String(n)],session=await getStateSession(n);
    const rect=rectifyWithFittedGrid(sourceCanvas,grid.calibration,entry);
    rect.exposure=exposureReport;
    const unadjustedRectification=rect.canvas;
    const whiteBalance=adaptiveWhiteBalanceCanvas(
      unadjustedRectification,n,rect.gridFirst,rect.gridLast,whiteBalanceTarget);
    rect.originalCanvas=unadjustedRectification;
    rect.canvas=whiteBalance.canvas;
    rect.whiteBalance=whiteBalance.report;
    const imageData=imageInputTensor(rect.canvas,entry,Number(entry.browser_runtime?.blur_sigma_px??cfg.blurSigmaPx??.65));
    const x=new window.ort.Tensor("float32",imageData,[1,Number(entry.model_config.channels),512,512]);
    const feeds={[entry.input_names[0]]:x},gc=Number(entry.model_config.geometry_channels||0),schema=Number(entry.geometry_schema_version||1);
    let geometry=null;
    if(gc){
      if(schema===3){if(gc!==8)throw new Error(`Geometry schema 3 expects 8 channels, model reports ${gc}.`);geometry=projectionGeometryV3(rect.gridXY,n,sourceCanvas.width,sourceCanvas.height,rect.hIdeal,rect.distortion);}
      else if(schema===2){
        if(gc!==8)throw new Error(`Geometry schema 2 expects 8 channels, model reports ${gc}.`);
        geometry=projectionGeometryV3(rect.gridXY,n,sourceCanvas.width,sourceCanvas.height,rect.hIdeal,rect.distortion);
        const pixels=n*n;for(let i=0;i<pixels;i++){const dx=geometry[i],dy=geometry[pixels+i],mag=geometry[2*pixels+i];geometry[i]=mag>1e-8?dx/mag:0;geometry[pixels+i]=mag>1e-8?dy/mag:0;geometry[2*pixels+i]=Math.tanh(mag/.30);}
      }else if(schema===1){if(gc!==12)throw new Error(`Geometry schema 1 expects 12 channels, model reports ${gc}.`);geometry=projectionGeometryLegacyV1(rect.gridXY,n,sourceCanvas.width,sourceCanvas.height);}
      else throw new Error(`Unsupported state geometry schema ${schema}.`);
      feeds[entry.input_names[1]]=new window.ort.Tensor("float32",geometry,[1,gc,n,n]);
    }
    const output=await session.run(feeds),stateTensor=tensorByName(output,entry.outputs?.[0]||"state_logits"),occTensor=tensorByName(output,entry.outputs?.[1]||"occlusion_logits");
    const result=deriveState({stateLogits:stateTensor.data,occlusionLogits:occTensor.data},n,
      Number(entry.browser_runtime?.occlusion_threshold??cfg.occlusionThreshold??.55),
      Number(entry.browser_runtime?.min_state_confidence??cfg.minStateConfidence??.55));
    return {rect,result,geometry,stateTensor,occTensor};
  }

  function drawRectifiedGrid(rectified,n,first,last){
    const c=document.createElement("canvas");c.width=512;c.height=512;const ctx=c.getContext("2d");ctx.drawImage(rectified,0,0);
    const pitch=(last-first)/(n-1);ctx.strokeStyle="#ffda38";ctx.lineWidth=.8;ctx.globalAlpha=.8;
    for(let k=0;k<n;k++){const q=first+k*pitch;ctx.beginPath();ctx.moveTo(first,q);ctx.lineTo(last,q);ctx.stroke();ctx.beginPath();ctx.moveTo(q,first);ctx.lineTo(q,last);ctx.stroke();}
    ctx.globalAlpha=1;return c;
  }
  function makeDebugCard(title,canvas){
    const card=document.createElement("div");card.className="debug-card";const h=document.createElement("h3");h.textContent=title;
    const img=document.createElement("img");img.src=canvasDataURL(canvas);img.alt=title;img.loading="lazy";
    const link=document.createElement("a");link.href=img.src;link.download=title.toLowerCase().replace(/[^a-z0-9]+/g,"-")+".png";link.textContent="Save image";
    card.append(h,img,link);return card;
  }
  function manualGridDebug(sourceCanvas){
    const c=document.createElement("canvas");c.width=sourceCanvas.width;c.height=sourceCanvas.height;
    const x=c.getContext("2d");x.drawImage(sourceCanvas,0,0);
    if(ui.manualGridOverlay.width===c.width&&ui.manualGridOverlay.height===c.height)x.drawImage(ui.manualGridOverlay,0,0);
    return c;
  }
  function photoDebug(source,roiPoints){
    const c=document.createElement("canvas");c.width=source.width;c.height=source.height;const x=c.getContext("2d");x.drawImage(source,0,0);
    if(roiPoints?.length){x.strokeStyle="#ffca35";x.lineWidth=Math.max(3,c.width/600);x.beginPath();roiPoints.forEach((p,i)=>i?x.lineTo(...p):x.moveTo(...p));if(roiPoints.length===4)x.closePath();x.stroke();}
    return c;
  }
  function drawReport(report){ui.report.textContent=JSON.stringify(report,null,2);}

  function physicalReviewPhotoDataUrl(){
    if(!state.image)return "";
    const source=imageSourceCanvas(),scale=Math.min(1,1280/Math.max(source.width,source.height));
    const canvas=document.createElement("canvas");
    canvas.width=Math.max(1,Math.round(source.width*scale));
    canvas.height=Math.max(1,Math.round(source.height*scale));
    canvas.getContext("2d").drawImage(source,0,0,canvas.width,canvas.height);
    return canvas.toDataURL("image/jpeg",.82);
  }

  // A single photo may be reviewed more than once. Cache the legacy fallback
  // for the current fitted/white-balanced rectification; a new recognition run
  // creates a new rect object and therefore a fresh result automatically.
  let legacyFallbackRect = null;
  let legacyFallbackResult = null;

  function runOriginalStoneDetectorFallback(){
    const rect=state.latestDebug?.stateOutput?.rect;
    if(!rect?.canvas)throw new Error("The automatically rectified image is not available for the original stone detector.");
    const cloneLegacyResult=result=>({
      ...result,board:result.board.map(row=>[...row]),uncertain:[...(result.uncertain||[])].map(point=>[...point]),
      diagnostics:result.diagnostics?{...result.diagnostics,centresLab:result.diagnostics.centresLab?.map(row=>[...row]),clusterCounts:[...(result.diagnostics.clusterCounts||[])]}:null,
    });
    if(legacyFallbackRect===rect&&legacyFallbackResult)return cloneLegacyResult(legacyFallbackResult);
    const boardSize=Number(state.boardSize),gridFirst=Number(rect.gridFirst),gridLast=Number(rect.gridLast);
    if(![9,13,19].includes(boardSize)||!Number.isFinite(gridFirst)||!Number.isFinite(gridLast)||gridLast<=gridFirst)
      throw new Error("The automatic grid calibration is incomplete; the original stone detector cannot run safely.");
    // The rectified canvas already contains the current photo's fitted-grid
    // perspective/distortion correction and its selected target-temperature
    // white balance. Reuse it directly; no manual calibration is requested.
    // Rectification maps the fitted outer grid to a square, so all four
    // calibrated side lengths are equal. This is the original detector's
    // shortest-side / 6 / boardSize blur formula in rectified pixel units.
    const shortestCalibratedSide=gridLast-gridFirst;
    const blurRadius=shortestCalibratedSide/6/boardSize;
    const blurred=document.createElement("canvas");
    blurred.width=rect.canvas.width;blurred.height=rect.canvas.height;
    const ctx=blurred.getContext("2d",{willReadFrequently:true});
    if(!ctx)throw new Error("Could not create the original detector's image buffer.");
    ctx.filter=`blur(${blurRadius}px)`;
    ctx.drawImage(rect.canvas,0,0,blurred.width,blurred.height);
    ctx.filter="none";
    const imageData=ctx.getImageData(0,0,blurred.width,blurred.height);
    const detected=detectLegacyStoneBoard(imageData,{boardSize,gridFirst,gridLast});
    const result={boardSize,board:detected.board,uncertain:[],diagnostics:{...detected.diagnostics,blurRadiusPx:Number(blurRadius.toFixed(3)),
      calibration:"automatic fitted grid + current per-photo target-temperature white balance"}};
    legacyFallbackRect=rect;legacyFallbackResult=result;
    return cloneLegacyResult(result);
  }

  // Narrow read-only bridge for the unified site-play application. It exposes
  // corrected predictions/diagnostics, never mutates the game tree and never
  // substitutes a second game implementation for site-play.
  window.GoBoardFellowPhotoBridge={
    getSnapshot(){
      if(!state.latestResult||!Array.isArray(state.board)||![9,13,19].includes(Number(state.boardSize))||state.board.length!==Number(state.boardSize))
        throw new Error("Run photo recognition and review the detected board first.");
      return {
        boardSize:Number(state.boardSize),board:state.board.map(row=>[...row]),
        uncertain:[...state.uncertain].map(key=>key.split(",").map(Number)),
        roi:{points:state.roiPoints.map(point=>[...point]),wholePhoto:Boolean(state.wholePhoto),
          width:state.image?.naturalWidth||0,height:state.image?.naturalHeight||0},
        workflow:lastPositionWorkflow,report:ui.report?.textContent||"",
      };
    },
    getReviewData(){
      const snapshot=this.getSnapshot();
      const rect=state.latestDebug?.stateOutput?.rect;
      if(!rect?.canvas)throw new Error("The rectified board preview is not available yet.");
      return {
        boardSize:snapshot.boardSize,
        board:snapshot.board.map(row=>[...row]),
        uncertain:snapshot.uncertain.map(point=>[...point]),
        photoDataUrl:physicalReviewPhotoDataUrl(),
        rectifiedDataUrl:rect.canvas.toDataURL("image/jpeg",.9),
        // The same red/blue stone-state overlay used in the debug gallery is
        // exposed to the main Play page as read-only visual evidence.
        rectifiedOverlayDataUrl:state.latestDebug?.stateOverlay?.toDataURL("image/png")||"",
        // Expose the actual per-photo correction report so the integrated
        // physical session can confirm the locked target is applied at every
        // capture (the adaptive gains themselves are still image-specific).
        whiteBalance:rect.whiteBalance||null,
        exposure:rect.exposure||null,
        gridFirst:Number(rect.gridFirst),gridLast:Number(rect.gridLast),
        workflow:lastPositionWorkflow,
      };
    },
    runLegacyStoneDetectionFallback(){return runOriginalStoneDetectorFallback();},
    setPhysicalSession(enabled){
      physicalSessionEnabled=Boolean(enabled);
      const state=physicalWhiteBalanceSession.setEnabled(physicalSessionEnabled);
      updateWhiteBalanceControlNote();
      updateExposureNote();
      return {enabled:physicalSessionEnabled,whiteBalance:state,exposureEv:previewExposureCompensation()};
    },
    startCamera(){return startCamera();},
    stopCamera(){stopCamera();return true;},
    triggerCapture(){
      if(!state.stream||!ui.cameraVideo.videoWidth)throw new Error("Start the selected camera in the recognition panel first.");
      ui.captureButton.click();return true;
    },
    redrawRegion(){
      state.roiPoints=[];state.wholePhoto=false;state.selecting=true;state.latestResult=null;state.latestDebug=null;
      state.manualGridActive=false;state.manualGridImage=null;state.manualGridSize=null;manualGridEditor.setActive(false);
      ui.resultPanel.hidden=true;ui.debugPanel.hidden=true;ui.manualGridPanel.hidden=true;roiEditor.render();updateRoiControls();
      ui.roiStatus.textContent="Calibration cleared. Click four approximate points around the board again.";
      return true;
    },
    cameraReady(){return Boolean(state.stream&&ui.cameraVideo.videoWidth);},
    getDiagnostics(){return {workflow:lastPositionWorkflow,report:ui.report?.textContent||"",debugImageCount:ui.debugGallery?.querySelectorAll("img").length||0};},
  };

  function selectedEngineReady(){ return true; }
  function updateEngineOptions(){
    const browserMode=ui.playMode.value==="browser";
    if(ui.browserEngineOptions)ui.browserEngineOptions.hidden=!browserMode;
    const humanStyle=browserMode&&ui.browserOpponentStyle?.value==="human";
    if(ui.browserStrengthWrap)ui.browserStrengthWrap.hidden=humanStyle;
    if(ui.humanSLControls)ui.humanSLControls.hidden=!humanStyle;
    if(ui.engineMove)ui.engineMove.textContent=humanStyle?"Get Human SL move":"Get engine move";
    if(ui.analyzeBrowserKataGo)ui.analyzeBrowserKataGo.textContent=humanStyle?"Analyze Human SL move policy":"Analyze selected position with Browser KataGo";
    updateGameControls();
  }
  function currentGameNode(){return game?.tree?getGameTreeNode(game.tree):null;}
  function updateGameTreeSelector(){
    if(!ui.gameNodeSelect||!game?.tree){ui.gameNodeSelect.disabled=true;return;}
    const current=game.tree.currentId;
    const entries=gameTreeSummary(game.tree);
    ui.gameNodeSelect.replaceChildren(...entries.map(item=>{
      const option=document.createElement("option");option.value=item.id;option.textContent=item.label;option.selected=item.id===current;return option;
    }));
    ui.gameNodeSelect.disabled=game.mode==="ogs"||Boolean(game.waiting);
  }
  function updateGameControls(){
    const active=Boolean(game?.active),node=currentGameNode(),finished=Boolean(active&&(game.over||node?.consecutivePasses>=2));
    const recordMode=game?.mode==="record",ogsMode=game?.mode==="ogs",engineMode=game?.mode==="browser";
    const humanTurn=active&&!finished&&(recordMode||(ogsMode?Boolean(game.ogsPlayerColor&&node?.nextColor===game.ogsPlayerColor):node?.nextColor!==game.computerColor));
    const computerTurn=active&&!finished&&engineMode&&node?.nextColor===game.computerColor;
    ui.engineMove.disabled=!computerTurn||!selectedEngineReady()||Boolean(game?.waiting);
    ui.analyzeBrowserKataGo.disabled=(!active&&!state.board.length)||Boolean(game?.waiting);
    ui.humanPass.disabled=!humanTurn||Boolean(game?.waiting);
    ui.undoGameMove.disabled=!active||!node||node.id===game.tree.rootId||Boolean(game.waiting)||ogsMode;
    ui.downloadGameSgf.disabled=!active;
    ui.gameNodeSelect.disabled=!active||ogsMode;
    const interactionLocked=Boolean(game?.waiting);
    ui.playMode.disabled=ogsMode||interactionLocked;
    ui.startGame.disabled=interactionLocked;
    ui.importSgfButton.disabled=interactionLocked;
    ui.blankGameButton.disabled=interactionLocked;
    ui.humanColor.disabled=interactionLocked;
    ui.boardSize.disabled=interactionLocked;
    ui.firstToMove.disabled=interactionLocked;
    if(ui.browserOpponentStyle)ui.browserOpponentStyle.disabled=interactionLocked;
    if(ui.browserStrength)ui.browserStrength.disabled=interactionLocked;
    if(ui.browserVisits)ui.browserVisits.disabled=interactionLocked;
    if(ui.browserTimeMs)ui.browserTimeMs.disabled=interactionLocked;
    if(ui.browserThreads)ui.browserThreads.disabled=interactionLocked;
    if(ui.humanSLRank)ui.humanSLRank.disabled=interactionLocked;
    if(ui.humanSLEra)ui.humanSLEra.disabled=interactionLocked;
    ui.startGame.textContent=active?"Restart from current position":"Commit position and start game";
    if(active){
      if(ogsMode){
        ui.boardInstruction.textContent=!game.ogsPlayerColor?"OGS spectator view: the live position updates from the server; connect an OGS account that is a player to submit moves.":finished?"This OGS game has ended or entered scoring. The server controls its live state.":node.nextColor===game.ogsPlayerColor?"Your OGS turn: click an empty intersection or select Pass. Your move is sent directly to OGS.":"Waiting for the opponent's OGS move…";
        ui.boardCanvas.style.cursor=humanTurn?"crosshair":"default";
      }else{
        ui.boardInstruction.textContent=finished?"Two passes ended this line. Navigate to an earlier position to explore another variation.":recordMode?`${node.nextColor==="B"?"Black":"White"} to play. Click an empty intersection to record the next move; Undo goes back without deleting this branch.`:humanTurn?"Your turn: click an empty intersection to play, or select Pass.":`Computer turn: select Get ${"Browser KataGo"} move when ready.`;
        ui.boardCanvas.style.cursor=humanTurn?"crosshair":"default";
      }
    }else{
      ui.boardInstruction.textContent=state.blankBoardMode?"Blank board setup: click intersections to add or remove stones, then commit the position to start a game.":"Detected position: click intersections to cycle empty → black → white. Correct all mistakes before committing the position as the SGF root.";
      ui.boardCanvas.style.cursor="crosshair";
    }
    if(active)updateGameTreeSelector();
    ui.disconnectOgs.disabled=!ogsClient;
  }
  function setGameStatus(message,kind="note"){ui.gameStatus.textContent=message;ui.gameStatus.className=`game-status ${kind}`;}
  function copyBoard(board){return board.map(row=>[...row]);}
  function openBlankGame(){
    if(game?.waiting)return;
    analysisGeneration++;
    if(game?.active&&!window.confirm("Discard the current game and open a new empty board? Download its SGF first to preserve it."))return;
    const n=ui.boardSize.value==="auto"?19:Number(ui.boardSize.value);
    state.boardSize=n;state.board=Array.from({length:n},()=>Array(n).fill("."));
    state.rawRows=state.board.map(row=>[...row]);state.safeRows=state.board.map(row=>row.join(""));
    state.uncertain=new Set();state.originalUncertain=new Set();state.latestResult=null;state.latestDebug=null;
    state.blankBoardMode=true;game=null;
    ui.resultPanel.hidden=false;ui.gamePanel.hidden=false;ui.debugPanel.hidden=true;
    ui.manualGridPanel.hidden=true;ui.adjustManualGrid.hidden=true;
    ui.boardTitle.textContent=`Blank ${n} × ${n} board · place setup stones or start a game`;
    ui.resultNotes.textContent="This game-only board does not need photo recognition models. Set up stones before starting, or begin with an empty board.";
    renderBoard();updateEngineOptions();
    ui.resultPanel.scrollIntoView({behavior:"smooth",block:"start"});
  }
  function syncBoardFromTree(node){
    state.board=copyBoard(node.board);state.uncertain.clear();
    game.over=node.consecutivePasses>=2;
    updateGameTreeSelector();renderBoard();
  }
  function startGame(){
    if(!state.board.length||game?.waiting)return;
    analysisGeneration++;
    const uncertaintyNote=state.uncertain.size
      ? ` Detector flagged ${state.uncertain.size} low-confidence intersections; the current best guesses will be used. You can correct any visibly wrong stones later.`
      : "";
    const initialBoard=copyBoard(state.board),initialColor=ui.firstToMove.value;
    const mode=ui.playMode.value;
    game={active:true,mode,tree:createGameTree(initialBoard,initialColor),
      computerColor:mode!=="record"?otherColor(ui.humanColor.value):null,waiting:false};
    state.board=copyBoard(initialBoard);state.uncertain.clear();
    const engineName=mode==="browser"?"Browser KataGo":"game record";
    ui.boardTitle.textContent=`${state.boardSize} × ${state.boardSize} · ${engineName}`;
    const turn=mode==="record"?`${initialColor==="B"?"Black":"White"} to play; both sides can be entered manually.`:initialColor===game.computerColor?"The computer moves first; choose Get engine move.":"Your turn; click an empty intersection to play.";
    setGameStatus(`Starting position committed as the SGF root. ${engineName} · ${turn}${uncertaintyNote}`);
    updateGameTreeSelector();renderBoard();updateGameControls();
  }
  function commitGameMove(color,move,source){
    if(!game?.active)throw new Error("There is no active game.");
    if(game.over)throw new Error("This variation has ended after two consecutive passes. Navigate to an earlier position to continue on a new branch.");
    const node=appendGameTreeMove(game.tree,color,move,source);
    syncBoardFromTree(node);
    const name=color==="B"?"Black":"White",moveName=move===null?"pass":`${"ABCDEFGHJKLMNOPQRST"[move[1]]}${state.boardSize-move[0]}`;
    if(game.over)setGameStatus(`Two consecutive passes. This variation is finished. Other branches remain available.` ,"game-finished");
    else setGameStatus(`${source}: ${name} played ${moveName}${node.captures?` · captured ${node.captures} stone${node.captures===1?"":"s"}`:""}. ${game.mode==="record"?`${node.nextColor==="B"?"Black":"White"} to play; use Undo to return and explore another branch.`:node.nextColor===game.computerColor?"Computer to move — choose Get engine move.":"Your turn — click an empty intersection or Pass."}`);
    updateGameControls();
  }
  function getBrowserEngine(){
    if(!browserEngine)browserEngine=new BrowserKataGo({
      baseUrl:String(cfg.browserKataGoBaseUrl||"engine/"),
      onStatus:info=>{
        if(typeof info==="string"){ui.engineStatus.textContent=info;return;}
        if(info?.progress){
          if(Number.isFinite(Number(info.loaded))&&Number.isFinite(Number(info.total))&&Number(info.total)>0){
            const loaded=Number(info.loaded),total=Number(info.total),pct=Math.min(100,100*loaded/total);
            ui.engineStatus.textContent=`${info.message||"Loading Human SL"} · ${(loaded/1048576).toFixed(1)} / ${(total/1048576).toFixed(1)} MiB (${pct.toFixed(0)}%)`;
          }else ui.engineStatus.textContent=info.message||`Browser KataGo ${info.state||"searching"} · ${Number(info.nv||0).toLocaleString()} visits · ${Number(info.nps||0).toLocaleString()} visits/s · ${Number(info.ms||0).toLocaleString()} ms`;
        }
      },
    });
    return browserEngine;
  }
  function browserSettings(){
    return resolveBrowserKataGoSettings({
      strength:ui.browserStrength.value,
      visits:Number(ui.browserVisits.value),
      timeMs:Number(ui.browserTimeMs.value),
      threads:Number(ui.browserThreads.value),
    });
  }
  function formatKataGoVertex(index,boardSize){
    const move=kataGoIndexToMove(index,boardSize);
    if(move===null)return "pass";
    return `${"ABCDEFGHJKLMNOPQRST"[move[1]]}${boardSize-move[0]}`;
  }
  function summarizeBrowserKataGo(result,boardSize){
    const candidates=Array.isArray(result.cand)?result.cand:[];
    const summary=candidates.slice(0,5).map((item,index)=>`${index+1}. ${formatKataGoVertex(item.loc,boardSize)} · ${(100*Number(item.wr||0)).toFixed(1)}% · ${Number(item.visits||0).toLocaleString()} visits`).join("\n");
    return {summary,candidates};
  }
  function summarizeHumanPolicy(policy,boardSize){
    const n=Number(boardSize), entries=[];
    let total=0;
    for(let i=0;i<n*n;i++){const p=Number(policy[i]);if(Number.isFinite(p)&&p>0){entries.push({loc:i,p});total+=p;}}
    entries.sort((a,b)=>b.p-a.p);
    const summary=entries.slice(0,8).map((item,index)=>`${index+1}. ${formatKataGoVertex(item.loc,n)} · ${(100*item.p/Math.max(total,1e-20)).toFixed(2)}%`).join("\n");
    const pass=Number(policy[n*n]||0);
    return {summary,total,passProbability:total+pass>0?pass/(total+pass):0,entries};
  }
  async function analyzeBrowserKataGo({makeMove=false}={}){
    if(!state.board.length)return;
    const gameAtStart=game;
    const treeAtStart=gameAtStart?.active?gameAtStart.tree:null;
    const tree=treeAtStart||createGameTree(copyBoard(state.board),ui.firstToMove.value);
    const selectedNode=treeAtStart?currentGameNode():getGameTreeNode(tree,tree.rootId);
    const boardSizeAtStart=state.boardSize;
    const boardSignatureAtStart=boardSignature(selectedNode.board);
    const generation=++analysisGeneration;
    const wasWaiting=Boolean(gameAtStart?.waiting);
    try{
      const position=encodeKataGoPosition(tree,selectedNode.id);
      const settings=browserSettings();
      const humanStyle=ui.browserOpponentStyle?.value==="human";
      const rank=ui.humanSLRank?.value||"5k", era=ui.humanSLEra?.value||"modern";
      if(gameAtStart?.active){gameAtStart.waiting=true;updateGameControls();}
      ui.engineStatus.textContent=humanStyle
        ? "Starting the CPU Human SL worker; the optional model will download only when first needed…"
        : "Loading Browser KataGo assets and the local neural network…";
      let result;
      if(humanStyle&&!makeMove){
        setGameStatus(`Human SL is evaluating the selected position's move policy for ${rank} (${era==="modern"?"modern openings":"pre-AlphaZero openings"}). The optional model is loaded locally; no winrate or score estimate is reported from this human-prediction model.`);
        result=await getBrowserEngine().analyzeHumanPolicy(position,{rank,era});
      }else{
        if(humanStyle&&(!gameAtStart?.active||gameAtStart.mode!=="browser"))throw new Error("Start a Browser KataGo game before requesting a Human SL move.");
        if(humanStyle)setGameStatus(`Human SL ${rank} (${era==="modern"?"modern":"pre-AlphaZero"}) opponent: running a standard KataGo pass-safety search, then sampling the rank-conditioned human policy.`);
        else setGameStatus(`Browser KataGo is analyzing the selected ${boardSizeAtStart}×${boardSizeAtStart} position locally (${settings.strengthLabel.toLowerCase()} preset, up to ${settings.visits.toLocaleString()} visits).`);
        const engine=getBrowserEngine();
        result=humanStyle?await engine.searchHuman(position,{settings,rank,era}):await engine.search(position,{settings,noPonder:!makeMove});
      }
      const currentNode=gameAtStart?.active?currentGameNode():getGameTreeNode(tree,tree.rootId);
      const currentBoard=gameAtStart?.active?currentNode?.board:state.board;
      const stillSameContext=analysisGeneration===generation&&game===gameAtStart&&state.boardSize===boardSizeAtStart&&
        (treeAtStart?gameAtStart?.tree===treeAtStart&&currentNode?.id===selectedNode.id:!game?.active)&&
        currentBoard&&boardSignature(currentBoard)===boardSignatureAtStart;
      if(!stillSameContext)throw new Error("The game, board, or selected SGF position changed while KataGo was thinking. The stale result was discarded; request a fresh analysis.");
      if(humanStyle&&!makeMove){
        const summary=summarizeHumanPolicy(result.policy,boardSizeAtStart);
        setGameStatus(`Human SL policy · ${rank} · ${era==="modern"?"modern openings":"pre-AlphaZero openings"} · top predicted moves (probabilities normalized across legal board moves):\n${summary.summary||"No legal board moves received positive probability."}\nPass probability: ${(100*summary.passProbability).toFixed(2)}%. No value/winrate is shown because this mode predicts human moves, not game outcomes.` ,"game-connected");
        return result;
      }
      const {summary}=summarizeBrowserKataGo(result,boardSizeAtStart);
      const visits=Number(result.nv||0),winrate=Number(result.wr||0),score=Number(result.score||0);
      if(makeMove){
        if(!gameAtStart?.active||gameAtStart.mode!=="browser")throw new Error("Start a game in Browser KataGo mode before requesting a browser engine move.");
        if(result.best===undefined||result.best===null)throw new Error("KataGo did not return a best move.");
        const move=kataGoIndexToMove(result.best,boardSizeAtStart);
        const source=humanStyle?`KataGo Human SL (${rank})`:"Browser KataGo";
        commitGameMove(selectedNode.nextColor,move,source);
        if(humanStyle){
          setGameStatus(move===null
            ? `Human SL ${rank} passed because standard KataGo's safety search selected pass (${visits.toLocaleString()} visits). The large Human SL model was not downloaded for this move.`
            : `Human SL ${rank} (${era==="modern"?"modern":"pre-AlphaZero"}) played ${formatKataGoVertex(result.best,boardSizeAtStart)} · ${visits.toLocaleString()} standard KataGo safety-search visits, then rank-conditioned human-policy sampling. No exact Kyu strength is guaranteed.`,"game-connected");
        }else setGameStatus(`Browser KataGo played ${formatKataGoVertex(result.best,boardSizeAtStart)} · ${(100*winrate).toFixed(1)}% winrate for the side to move · ${visits.toLocaleString()} visits · score estimate ${score.toFixed(1)} points.`,"game-connected");
      }else{
        const best=result.best===undefined?"—":formatKataGoVertex(result.best,boardSizeAtStart);
        setGameStatus(`Browser KataGo analysis · best ${best} · ${(100*winrate).toFixed(1)}% for ${position.toPlay===1?"Black":"White"} to play · score estimate ${score.toFixed(1)} points · ${visits.toLocaleString()} visits${summary?`\nTop candidates:\n${summary}`:""}`,"game-connected");
      }
      return result;
    }catch(e){setGameStatus(`Browser KataGo failed: ${e.message}`,"game-error");throw e;}
    finally{if(game===gameAtStart&&game?.active&&!wasWaiting){game.waiting=false;updateGameControls();}}
  }
  async function requestEngineMove(){
    const node=currentGameNode();
    if(!game?.active||game.mode!=="browser"||game.over||node.nextColor!==game.computerColor||game.waiting)return;
    try{await analyzeBrowserKataGo({makeMove:true});}
    catch(e){/* status is set by the shared analysis path */}
  }
  function undoGameMove(){
    const node=currentGameNode();
    if(!game?.active||!node||node.id===game.tree.rootId||game.waiting)return;
    const parent=getGameTreeNode(game.tree,node.parentId);
    navigateGameTree(game.tree,parent.id);syncBoardFromTree(parent);
    setGameStatus(`Returned to the previous position. The move you undid remains saved as a variation; play now to create or revisit a branch.`);
  }
  function selectGameTreeNode(id){
    if(!game?.active||!id||game.waiting)return;
    analysisGeneration++;
    const node=navigateGameTree(game.tree,id);syncBoardFromTree(node);
    setGameStatus(`Viewing ${gameTreeSummary(game.tree).find(item=>item.id===id)?.label||"selected position"}. Continue from here to revisit or create a variation.`);
  }
  function exportGameSgf(){
    const sgf=game?.active?serializeGameTreeSgf(game.tree):positionSgf(state.board,"B");
    download(`go-board-${state.boardSize}x${state.boardSize}${game?.active?"-game":"-position"}.sgf`,sgf+"\n","application/x-go-sgf;charset=utf-8");
  }
  async function importSgfFile(file){
    if(!file||game?.waiting)return;
    const importGeneration=++analysisGeneration;
    try{
      const source=await file.text();
      if(importGeneration!==analysisGeneration||game?.waiting)return;
      const tree=parseSgfGame(source),node=getGameTreeNode(tree,tree.currentId);
      state.boardSize=tree.boardSize;state.board=copyBoard(node.board);state.rawRows=state.board.map(row=>[...row]);state.safeRows=state.board.map(row=>row.join(""));
      state.uncertain=new Set();state.originalUncertain=new Set();state.blankBoardMode=false;
      game={active:true,mode:"record",tree,computerColor:null,waiting:false};
      ui.playMode.value="record";
      ui.boardSize.value=String(tree.boardSize);ui.firstToMove.value=getGameTreeNode(tree,tree.rootId).nextColor;
      ui.resultPanel.hidden=false;ui.gamePanel.hidden=false;ui.debugPanel.hidden=true;
      ui.boardTitle.textContent=`${tree.boardSize} × ${tree.boardSize} · imported SGF variation tree`;
      ui.resultNotes.textContent="Imported SGF. Use the position selector to navigate variations; moves made after navigating an earlier node create a new branch.";
      updateGameTreeSelector();renderBoard();
      setGameStatus(`Imported SGF with ${tree.nodes.length-1} move nodes and ${tree.nodes.filter(n=>n.children.length>1).length} branching positions.`,"game-connected");
      ui.resultPanel.scrollIntoView({behavior:"smooth",block:"start"});
    }catch(e){setGameStatus(`Could not import SGF: ${e.message}`,"game-error");}
    finally{ui.sgfFile.value="";}
  }
  ui.blankGameButton.addEventListener("click",openBlankGame);
  ui.startGame.addEventListener("click",startGame);
  ui.engineMove.addEventListener("click",requestEngineMove);
  ui.humanPass.addEventListener("click",async()=>{
    try{
      const node=currentGameNode();
      if(game?.mode==="ogs"){
        if(!game.ogsPlayerColor||node.nextColor!==game.ogsPlayerColor)throw new Error("It is not your OGS turn.");
        game.waiting=true;updateGameControls();await ogsClient.sendMove(null);setGameStatus("OGS acknowledged the pass request; checking the authoritative game state…");ogsClient.refreshGame();
      }else commitGameMove(node.nextColor,null,game.mode==="record"?"Recorded move":"You (Browser KataGo game)");
    }catch(e){if(game)game.waiting=false;setGameStatus(e.message,"game-error");updateGameControls();}
  });
  ui.undoGameMove.addEventListener("click",undoGameMove);
  ui.downloadGameSgf.addEventListener("click",exportGameSgf);
  function setOgsStatus(message,kind="note"){ui.ogsStatus.textContent=message;ui.ogsStatus.className=`note ${kind}`;}
  function loadOgsGame(data){
    const previousOgsMoveCount=game?.mode==="ogs"?Number(game.ogsMoveCount||0):null;
    const wasWaitingForOgs=game?.mode==="ogs"&&Boolean(game.waiting);
    const tree=ogsGameDataToTree(data),node=getGameTreeNode(tree,tree.currentId),players=data.players||{};
    const userId=Number(ogsClient?.user?.id||0);
    let playerColor=null;
    const blackPlayerId=Number(data.black_player_id??players.black?.id??0);
    const whitePlayerId=Number(data.white_player_id??players.white?.id??0);
    if(userId&&blackPlayerId===userId)playerColor="B";
    else if(userId&&whitePlayerId===userId)playerColor="W";
    state.boardSize=tree.boardSize;state.board=copyBoard(node.board);state.rawRows=copyBoard(node.board);state.safeRows=node.board.map(row=>row.join(""));
    state.uncertain=new Set();state.originalUncertain=new Set();state.blankBoardMode=false;
    game={active:true,mode:"ogs",tree,computerColor:null,waiting:false,ogsClient,ogsGameId:parseOgsGameId(ui.ogsConnectUrl.value),ogsPlayerColor:playerColor,ogsPhase:data.phase||"play",ogsMoveCount:(data.moves||[]).length};
    ui.boardSize.value=String(tree.boardSize);ui.playMode.value="record";ui.resultPanel.hidden=false;ui.gamePanel.hidden=false;ui.debugPanel.hidden=true;
    ui.boardTitle.textContent=`${tree.boardSize} × ${tree.boardSize} · OGS live game #${game.ogsGameId}`;
    ui.resultNotes.textContent=`Connected to OGS game #${game.ogsGameId}. This synchronized record is a local snapshot; live moves are sent to OGS and received from its realtime service.`;
    renderBoard();ui.disconnectOgs.disabled=false;
    const who=playerColor?`You are playing ${playerColor==="B"?"Black":"White"}.`:`You are connected as a spectator (or OGS did not identify your player seat).`;
    setOgsStatus(`Connected to OGS game #${game.ogsGameId} · ${who}`,"engine-connected");
    if(wasWaitingForOgs){
      const advanced=game.ogsMoveCount>previousOgsMoveCount;
      const stillYourTurn=playerColor&&node.nextColor===playerColor;
      setGameStatus(advanced?`OGS authoritative state advanced to ${game.ogsMoveCount} moves. The submitted move/pass is reflected in the live game.`:stillYourTurn?`OGS returned an authoritative snapshot with no additional move; it is still your turn. The request may have been rejected (for example, an illegal or stale move). Check the board and try again.`:`OGS state refreshed at ${game.ogsMoveCount} moves. Confirm the live position before continuing.`,advanced?"game-connected":"game-error");
    }else{
      setGameStatus(`Loaded ${tree.nodes.length-1} existing moves from OGS. ${who} The live OGS game is synchronized; moves and passes are submitted to OGS, not merely added to the local SGF.` ,"game-connected");
    }
    updateEngineOptions();ui.resultPanel.scrollIntoView({behavior:"smooth",block:"start"});
  }
  function handleOgsEvent(event){
    if(event.type==="gamedata"&&game?.mode==="ogs"){
      try{loadOgsGame(event.data);setOgsStatus(`OGS game #${game.ogsGameId} synchronized from authoritative game data.`,"engine-connected");}
      catch(e){setGameStatus(`Could not refresh the OGS game: ${e.message}`,"game-error");}
    }else if(event.type==="phase"&&game?.mode==="ogs"){
      game.ogsPhase=event.data;game.over=String(event.data).toLowerCase()==="finished"||String(event.data).toLowerCase()==="stone removal";
      setGameStatus(`OGS game phase: ${event.data}. The server is authoritative for scoring and game completion.`);
      updateGameControls();
    }else if(event.type==="game-error"||event.type==="connection-error"){
      setOgsStatus(`OGS: ${typeof event.data==="string"?event.data:JSON.stringify(event.data)}`,"engine-disconnected");
      if(game?.mode==="ogs")setGameStatus(`OGS reported an error: ${typeof event.data==="string"?event.data:JSON.stringify(event.data)}`,"game-error");
    }else if(event.type==="connection-closed"){
      setOgsStatus(`OGS connection closed: ${event.reason}. Reconnect to continue live play.`,"engine-disconnected");
      if(game?.mode==="ogs"){game.waiting=false;updateGameControls();}
    }else if(event.type==="reset"&&game?.mode==="ogs"){
      setOgsStatus("OGS changed the game phase/state. Reloading the authoritative game record…","note");
      try{ogsClient?.refreshGame();}catch(e){setOgsStatus(`Could not refresh the OGS game: ${e.message}`,"engine-disconnected");}
    }
  }
  async function connectOgsGame(){
    if(game?.waiting)return;
    analysisGeneration++;
    const url=ui.ogsConnectUrl.value.trim();
    let id;try{id=parseOgsGameId(url);}catch(e){setOgsStatus(e.message,"engine-disconnected");return;}
    if(game?.active&&game.mode!=="ogs"&&!window.confirm("Connecting to OGS will replace the currently displayed game/record with the live OGS position. Download its SGF first to preserve it. Continue?"))return;
    const clientId=ui.ogsClientId.value.trim()||String(cfg.ogsClientId||"");
    if(!clientId){setOgsStatus("Enter the public OGS OAuth client ID, or configure ogsClientId in site-browser/config.js.","engine-disconnected");ui.ogsClientId.focus();return;}
    try{
      sessionStorage.setItem("gbf_ogs_pending_game_v1",url);
      // The public client ID is not a secret, but preserve it across the OGS
      // authorization redirect when a visitor entered it in the UI.
      sessionStorage.setItem("gbf_ogs_client_id_v1",clientId);
    }catch{}
    try{
      if(!state.board.length)openBlankGame();
      setOgsStatus("Authorizing with OGS using OAuth PKCE, then opening a direct realtime connection…");
      ogsClient?.disconnect();
      ogsClient=new OgsClient({clientId,redirectUri:`${location.origin}${location.pathname}`,onEvent:handleOgsEvent});
      const result=await ogsClient.connectGame(url);
      if(result.redirecting){setOgsStatus("OGS authorization opened in this tab. Approve Go-Board-Fellow-NN on OGS; this page will return here. Click Connect to OGS game again if it does not auto-resume.");return;}
      if(result.data)loadOgsGame(result.data);
      setOgsStatus(`Authenticated as ${ogsClient.user?.username||"OGS user"}; connected to live game #${id}.`,"engine-connected");
      ui.disconnectOgs.disabled=false;
      try{sessionStorage.removeItem("gbf_ogs_pending_game_v1");}catch{}
    }catch(e){setOgsStatus(`Could not connect to OGS: ${e.message}`,"engine-disconnected");setGameStatus(`OGS connection failed: ${e.message}`,"game-error");}
  }
  function disconnectOgs(){
    ogsClient?.disconnect();ogsClient=null;
    if(game?.mode==="ogs"){
      game.mode="record";game.ogsClient=null;game.ogsPlayerColor=null;game.waiting=false;
      ui.playMode.disabled=false;ui.playMode.value="record";ui.boardTitle.textContent=`${state.boardSize} × ${state.boardSize} · disconnected OGS game record`;
      setGameStatus("Disconnected from OGS. The downloaded/local snapshot is now an editable SGF record; subsequent moves create local branches and are not sent online.");
    }
    setOgsStatus("Disconnected from OGS.");ui.disconnectOgs.disabled=true;updateEngineOptions();
  }
  ui.connectOgs.addEventListener("click",()=>void connectOgsGame());
  ui.disconnectOgs.addEventListener("click",disconnectOgs);
  ui.logoutOgs.addEventListener("click",()=>{ogsClient?.logout();ogsClient=null;disconnectOgs();setOgsStatus("OGS authorization tokens cleared from this browser tab. You will need to authorize again to connect.");});
  ui.analyzeBrowserKataGo.addEventListener("click",()=>{void analyzeBrowserKataGo().catch(()=>{});});
  ui.browserOpponentStyle?.addEventListener("change",updateEngineOptions);
  ui.humanSLRank?.addEventListener("change",()=>{if(ui.browserOpponentStyle?.value==="human")ui.engineStatus.textContent=`Human SL profile set to ${ui.humanSLRank.value} (${ui.humanSLEra.value}). The model download is deferred until the next Human SL request.`;});
  ui.humanSLEra?.addEventListener("change",()=>{if(ui.browserOpponentStyle?.value==="human")ui.engineStatus.textContent=`Human SL opening profile set to ${ui.humanSLEra.value}. The model download is deferred until the next Human SL request.`;});
  ui.importSgfButton.addEventListener("click",()=>ui.sgfFile.click());
  ui.sgfFile.addEventListener("change",event=>void importSgfFile(event.target.files?.[0]));
  ui.gameNodeSelect.addEventListener("change",event=>selectGameTreeNode(event.target.value));
  ui.boardSize.addEventListener("change",()=>{
    if(game?.waiting)return;
    analysisGeneration++;
    // In blank-board setup, the board-size control remains live until the game
    // starts. Keep the visible board and the selected size in sync.
    if(state.blankBoardMode&&!game?.active){
      const nextSize=ui.boardSize.value==="auto"?19:Number(ui.boardSize.value);
      if(nextSize!==state.boardSize){
        const hasSetupStones=state.board.some(row=>row.some(cell=>cell!=="."));
        if(hasSetupStones&&!window.confirm("Changing board size clears the setup stones. Continue?")){
          ui.boardSize.value=String(state.boardSize);return;
        }
        state.boardSize=nextSize;
        state.board=Array.from({length:nextSize},()=>Array(nextSize).fill("."));
        state.rawRows=state.board.map(row=>[...row]);
        state.safeRows=state.board.map(row=>row.join(""));
        state.uncertain=new Set();state.originalUncertain=new Set();
        ui.boardTitle.textContent=`Blank ${nextSize} × ${nextSize} board · place setup stones or start a game`;
        renderBoard();updateGameControls();
      }
    }
  });
  ui.playMode.addEventListener("change",()=>{
    if(!game?.active){updateEngineOptions();return;}
    if(game.waiting||game.mode==="ogs"){ui.playMode.value=game.mode==="browser"?"browser":"record";updateEngineOptions();return;}
    const nextMode=ui.playMode.value;
    game.mode=nextMode;
    game.computerColor=nextMode==="record"?null:otherColor(ui.humanColor.value);
    if(nextMode==="browser")setGameStatus(`Browser KataGo mode enabled at the selected SGF position. Search runs on this device; the current tree is preserved. You play ${ui.humanColor.value==="B"?"Black":"White"}.`);
    else setGameStatus("Two-player record mode enabled at the selected SGF position. The existing move tree and every variation are preserved.");
    updateEngineOptions();
  });
  ui.humanColor.addEventListener("change",()=>{
    if(game?.active&&game.mode==="browser"){
      game.computerColor=otherColor(ui.humanColor.value);
      setGameStatus(`You play ${ui.humanColor.value==="B"?"Black":"White"}. Browser KataGo is ${game.computerColor==="B"?"Black":"White"}; the current branch is unchanged.`);
      updateGameControls();
    }
  });

  function displayStatePrediction({n,source,sourceBox,grid,stateOutput,workflow}) {
    const {rect,result,geometry}=stateOutput;
    lastPositionWorkflow=workflow;
    state.boardSize=n;state.blankBoardMode=false;state.rawRows=result.rawRows;state.safeRows=result.safeRows;state.board=result.rawRows.map(row=>[...row]);
    state.uncertain=new Set(result.uncertainPoints.map(([r,c])=>cellKey(r,c)));state.originalUncertain=new Set(state.uncertain);state.latestResult=result;state.latestDebug={grid,stateOutput};
    game=null;ui.gamePanel.hidden=false;
    ui.boardTitle.textContent=`${n} × ${n} · ${workflow} · click to edit`;
    ui.resultPanel.hidden=false;
    ui.adjustManualGrid.hidden=Boolean(grid.isManual);
    renderBoard();
    const rectGrid=drawRectifiedGrid(rect.canvas,n,rect.gridFirst,rect.gridLast),stateOverlay=makeOverlay(rect.canvas,result,n,rect.gridFirst,rect.gridLast),occOverlay=makeOcclusionCanvas(rect.canvas,result.occlusionProbabilities,n);
    state.latestDebug.stateOverlay=stateOverlay;
    const gallery=[];
    if(grid.isManual){gallery.push(makeDebugCard("Manually placed grid and camera-distortion controls",manualGridDebug(source)));}
    else {
      gallery.push(makeDebugCard("Original 512px detector frame",grid.sourceCanvas));
      gallery.push(makeDebugCard("ROI-blurred full detector frame",grid.detectionCanvas));
      gallery.push(makeDebugCard("ROI crop / neural-network input (RGB preview)",grid.modelCanvas));
      gallery.push(makeDebugCard("Neural grid heatmap",makeHeatmapCanvas(grid.modelCanvas,grid.heatmap.data)));
      gallery.push(makeDebugCard("Fitted distorted lattice · inliers green / outliers red",grid.fittedOverlay));
    }
    if(rect.whiteBalance?.enabled)gallery.push(makeDebugCard("Unadjusted Production-A rectification",rect.originalCanvas));
    gallery.push(makeDebugCard(rect.whiteBalance?.enabled?`Adaptive white balance · ${rect.whiteBalance.target_temperature_kelvin} K`:"Camera-distortion rectification · no white-balance correction",rect.canvas));
    gallery.push(makeDebugCard("Rectified lattice overlay",rectGrid));
    gallery.push(makeDebugCard("Stone-state overlay",stateOverlay));
    gallery.push(makeDebugCard("Occlusion probabilities",occOverlay));
    if(grid.roiCanvas)gallery.push(makeDebugCard("Selected ROI on detector frame",photoDebug(grid.sourceCanvas,grid.roiCanvas)));
    ui.debugGallery.replaceChildren(...gallery);ui.debugPanel.hidden=false;
    const uncertainty=result.uncertainPoints.length,occluded=result.occlusionRows.join("").split("").filter(c=>c==="!").length;
    const f=grid.calibration.diagnostics,gd=grid.diagnostics||{};
    const wb=stateOutput.rect.whiteBalance;
    const wbNote=wb?.enabled?` Adaptive white balance ${wb.target_temperature_kelvin} K · bounded linear RGB gains ${wb.linear_srgb_gains.map(v=>v.toFixed(4)).join(", ")} · maximum channel ratio ${Number(wb.maximum_channel_gain_ratio??1.35).toFixed(2)} · shadow protection active.`:" No white-balance correction.";
    if(grid.isManual){
      ui.resultNotes.textContent=`Manual ${n}×${n} grid · twenty controls fitted with Brown–Conrady distortion · anchor RMSE ${f.reprojection_rmse_px.toFixed(2)} px · ${uncertainty} state intersections flagged uncertain; ${occluded} with occlusion probability ≥ ${Number(cfg.occlusionThreshold??.55).toFixed(2)}.${wbNote}`;
    }else{
      const probMap={9:grid.sizeProbabilities[0],13:grid.sizeProbabilities[1],19:grid.sizeProbabilities[2]};
      ui.resultNotes.textContent=`Grid size ${grid.predictedSize}×${grid.predictedSize} suggested by the detector${grid.requestedSize?`; ${n}×${n} used by your override`:"; automatic size selected"}. Size probabilities: 9×9 ${(probMap[9]*100).toFixed(1)}%, 13×13 ${(probMap[13]*100).toFixed(1)}%, 19×19 ${(probMap[19]*100).toFixed(1)}%. Geometric support ${gd.matched_intersections}/${n*n}; fit RMSE ${f.reprojection_rmse_px.toFixed(2)} px. ${uncertainty} state intersections flagged uncertain; ${occluded} with occlusion probability ≥ ${Number(cfg.occlusionThreshold??.55).toFixed(2)}.${wbNote}`;
    }
    const modelEntry=state.manifest.files.state_classifiers[String(n)];
    const report={
      workflow,grid_pipeline:"19.34.3",board_size_used:n,
      model_size_prediction:grid.isManual?"manual user selection":{size:grid.predictedSize,probabilities:{9:grid.sizeProbabilities[0],13:grid.sizeProbabilities[1],19:grid.sizeProbabilities[2]}},
      roi:grid.isManual?{whole_photo:state.wholePhoto,source_clicks:state.wholePhoto?null:state.roiPoints}: {whole_photo:state.wholePhoto,source_clicks:state.wholePhoto?null:state.roiPoints,canvas_polygon:grid.roiCanvas,blur:grid.blurDiagnostics,crop:{x0:grid.crop.x0,y0:grid.crop.y0,width:grid.crop.width,height:grid.crop.height,transform:grid.crop.transform}},
      detector:grid.isManual?{mode:"manual grid; neural grid detector bypassed"}:{threshold:DETECTOR_THRESHOLD,input_color_space:grid.inputColorSpace||String(state.manifest.files.grid_detector.input?.color_space||"rgb").toLowerCase(),candidate_budget:DSafeBudget(grid.peakBudget),peak_meta:grid.peaks.meta,raw_local_maxima:grid.peaks.meta.raw_local_maxima,selected_peaks:grid.peaks.xy.length},
      geometric_decoder:gd,
      camera_fit:{mode:grid.isManual?"manual 20-control fit":"automatic heatmap lattice fit",reprojection_rmse_px:f.reprojection_rmse_px,all_points_reprojection_rmse_px:f.all_points_reprojection_rmse_px,inlier_fraction:f.inlier_fraction,inlier_threshold_px:f.inlier_threshold_px,distortion:grid.calibration.distortion,homography_grid_to_undistorted_image:grid.calibration.homography,manual_anchors:grid.isManual?manualGridEditor.getAnchors():undefined},
      state_classifier:entrySummary(modelEntry),
      geometry:{schema_version:Number(modelEntry.geometry_schema_version||1),channels:geometry?Number(modelEntry.model_config.geometry_channels):0,feature_min:geometry?Math.min(...geometry):null,feature_max:geometry?Math.max(...geometry):null,raised_center_displacement_median_cells:geometry&&Number(modelEntry.geometry_schema_version||1)===3?medianJS(Array.from(geometry.slice(2*n*n,3*n*n))):null},
      rectification:{size:512,grid_first:rect.gridFirst,grid_last:rect.gridLast,grid_pitch:rect.gridPitch,interpolation:"OpenCV-style INTER_CUBIC remap (float32 maps, 1/32-pixel fractions)",resampling:rect.resampling,source_frame:"original unblurred photograph"},
      white_balance:rect.whiteBalance,
      exposure_compensation:rect.exposure||null,
      state:{uncertain_intersections:result.uncertainPoints,uncertain_count:uncertainty,occluded_count:occluded},
      browser_port_note:"Image resizing now uses explicit OpenCV-style INTER_AREA/INTER_CUBIC sampling; fitted-grid remapping uses float32 maps, 1/32-pixel subpixel quantization and constant border taps. ROI blur is applied at original-photo resolution before letterboxing. Browser CSS Gaussian blur and JavaScript geometric fitting remain independent implementations, so exact model-input parity is not guaranteed.",
    };
    drawReport(report);status(`Inference complete · ${grid.isManual?"manual grid":"automatic grid"} and state inference ran locally`,"ok");error("");
    updateEngineOptions();
    ui.resultPanel.scrollIntoView({behavior:"smooth",block:"start"});
    if(window.parent!==window)window.parent.postMessage({type:"gbf-photo-position-ready"},location.origin);
  }

  async function runAutomaticRecognition({automaticCapture=false}={}){
    if(!canRun()){
      const message="Board recognition was not started: select the whole photograph or four ROI corners, and make sure the browser models are ready.";
      error(message);status("Recognition not started","error");
      if(automaticCapture) notifyParent("gbf-photo-position-error",{message});
      return false;
    }
    let exposureEv, revisionAtStart;
    try {
      readWhiteBalanceTarget();
      exposureEv=readExposureCompensation();
      revisionAtStart=exposureRevision;
    } catch(e) {
      error(e.message);
      (ui.whiteBalanceTemperature?.validationMessage?ui.whiteBalanceTemperature:ui.exposureCompensation)?.focus();
      if(automaticCapture)notifyParent("gbf-photo-position-error",{message:e.message});
      return false;
    }
    let source=null,sourceBox=null,grid=null,exposureReport=null;
    busy(true,"Preparing ROI and running the 19.34.3 grid network…");
    try{
      await new Promise(resolve=>requestAnimationFrame(()=>resolve()));
      assertExposureSnapshot(revisionAtStart,exposureEv);
      source=imageSourceCanvas(exposureEv);
      exposureReport=state.exposureReport;
      sourceBox=letterboxCanvas(source,512,18);
      const requested=ui.boardSize.value==="auto"?null:Number(ui.boardSize.value);
      grid=await runGridDetector(source,requested,state.wholePhoto?null:state.roiPoints);
      assertExposureSnapshot(revisionAtStart,exposureEv);
      const n=grid.boardSize;grid.requestedSize=requested;
      busy(true,`Fitted ${n}×${n} lattice · running camera-aware stone classifier…`);
      await new Promise(resolve=>requestAnimationFrame(()=>resolve()));
      assertExposureSnapshot(revisionAtStart,exposureEv);
      const stateOutput=await runStateModel(sourceBox.canvas,n,grid,exposureReport);
      assertExposureSnapshot(revisionAtStart,exposureEv);
      displayStatePrediction({n,source,sourceBox,grid,stateOutput,workflow:"automatic 19.34.3 calibration"});
      return true;
    }catch(e){
      if(e?.name==="ExposureChangedError"){
        error(e.message);status("Exposure changed · recognition cancelled","error");
        notifyParent("gbf-photo-position-error",{message:e.message});
        return false;
      }
      console.error(e);error(e.message||String(e));status("Inference failed / calibration declined","error");
      notifyParent("gbf-photo-position-error",{message:e.message||String(e)});
      const partial=grid||e.gridPartial;
      showManualGridFallback(partial,e.message||"Automatic calibration failed.");
      if(partial){const cards=[];try{
        cards.push(makeDebugCard("Original 512px detector frame",partial.sourceCanvas));
        cards.push(makeDebugCard("ROI-blurred detector frame",partial.detectionCanvas));
        cards.push(makeDebugCard("Grid network input (RGB preview)",partial.modelCanvas));
        cards.push(makeDebugCard("Neural grid heatmap",makeHeatmapCanvas(partial.modelCanvas,partial.heatmap.data)));
        if(partial.decoded?.params)cards.push(makeDebugCard("Fitted candidate lattice",fitGridOverlay(partial.detectionCanvas,{params:partial.decoded.params},partial.boardSize,partial.decoded.points)));
      }catch{}
        if(cards.length){ui.debugGallery.replaceChildren(...cards);ui.debugPanel.hidden=false;drawReport(partial.diagnostics||partial.decoded?.diagnostics||{});}}
      return false;
    }finally{busy(false);updateRoiControls();}
  }
  ui.processButton.addEventListener("click",()=>{void runAutomaticRecognition();});

  async function runManualGridInference({automaticCapture=false}={}){
    const calibration=manualGridEditor.getCalibration();
    if(!calibration||!state.manifest||!state.image){
      const message="The saved manual grid could not be reused for this photograph. Open the photo editor and realign the manual grid before retrying.";
      if(automaticCapture){error(message);status("Manual grid unavailable","error");notifyParent("gbf-photo-position-error",{message});}
      return false;
    }
    let exposureEv, revisionAtStart;
    try {
      readWhiteBalanceTarget();
      exposureEv=readExposureCompensation();
      revisionAtStart=exposureRevision;
    } catch(e) {
      error(e.message);
      (ui.whiteBalanceTemperature?.validationMessage?ui.whiteBalanceTemperature:ui.exposureCompensation)?.focus();
      if(automaticCapture)notifyParent("gbf-photo-position-error",{message:e.message});
      return false;
    }
    const n=Number(ui.manualGridSize.value);
    const source=imageSourceCanvas(exposureEv),exposureReport=state.exposureReport;
    const sourceBox=letterboxCanvas(source,GRID_CANVAS_SIZE,18);
    const grid={isManual:true,boardSize:n,calibration,diagnostics:{mode:"manual-multipoint",matched_intersections:20},anchors:manualGridEditor.getAnchors()};
    busy(true,`Using hand-aligned ${n}×${n} grid · running camera-aware stone classifier…`);
    try{
      await new Promise(resolve=>requestAnimationFrame(()=>resolve()));
      assertExposureSnapshot(revisionAtStart,exposureEv);
      const stateOutput=await runStateModel(sourceBox.canvas,n,grid,exposureReport);
      assertExposureSnapshot(revisionAtStart,exposureEv);
      state.manualGridActive=true;
      displayStatePrediction({n,source,sourceBox,grid,stateOutput,workflow:"manual 20-control calibration"});
      ui.manualGridStatus.textContent=`Manual grid accepted · ${calibration.diagnostics.anchors_used} controls · ${calibration.diagnostics.reprojection_rmse_px.toFixed(2)} px fit · Brown–Conrady distortion applied.`;
      return true;
    }catch(e){
      if(e?.name==="ExposureChangedError"){
        error(e.message);status("Exposure changed · recognition cancelled","error");
        notifyParent("gbf-photo-position-error",{message:e.message});
        return false;
      }
      console.error(e);error(`Manual-grid stone inference failed: ${e.message||String(e)}`);status("Manual grid ready · stone inference failed","error");
      notifyParent("gbf-photo-position-error",{message:`Manual-grid stone inference failed: ${e.message||String(e)}`});
      return false;
    }finally{busy(false);updateRoiControls();}
  }
  ui.useManualGrid.addEventListener("click",()=>{void runManualGridInference();});

  function DSafeBudget(v){return Number.isFinite(v)?v:null;}
  function entrySummary(e){return {file:e.file,sha256:e.sha256,geometry_schema_version:e.geometry_schema_version,geometry_channels:e.model_config?.geometry_channels,input_spec:e.input_spec,patch_input_mode:e.patch_input_mode};}
  function medianJS(a){a.sort((x,y)=>x-y);const m=Math.floor(a.length/2);return a.length%2?a[m]:(a[m-1]+a[m])/2;}

  function renderBoard(){
    const canvas=ui.boardCanvas,ctx=canvas.getContext("2d"),n=state.boardSize,size=canvas.width,pad=54,first=pad,last=size-pad,pitch=(last-first)/(n-1);
    ctx.clearRect(0,0,size,size);const g=ctx.createLinearGradient(0,0,size,size);g.addColorStop(0,"#e9cb94");g.addColorStop(1,"#d1aa68");ctx.fillStyle=g;ctx.fillRect(0,0,size,size);
    ctx.strokeStyle="#5a482e";ctx.lineWidth=1.35;
    for(let i=0;i<n;i++){const q=first+i*pitch;ctx.beginPath();ctx.moveTo(first,q);ctx.lineTo(last,q);ctx.stroke();ctx.beginPath();ctx.moveTo(q,first);ctx.lineTo(q,last);ctx.stroke();}
    const stars=n===19?[3,9,15]:n===13?[3,6,9]:[2,4,6];ctx.fillStyle="#59452b";for(const r of stars)for(const c of stars){ctx.beginPath();ctx.arc(first+c*pitch,first+r*pitch,4.2,0,Math.PI*2);ctx.fill();}
    for(let r=0;r<n;r++)for(let c=0;c<n;c++){
      const x=first+c*pitch,y=first+r*pitch,v=state.board[r]?.[c]||".";
      if(v==="X"||v==="O"){
        ctx.beginPath();ctx.arc(x+1.2,y+2.2,pitch*.39,0,Math.PI*2);ctx.fillStyle="#00000036";ctx.fill();
        ctx.beginPath();ctx.arc(x,y,pitch*.38,0,Math.PI*2);const rg=ctx.createRadialGradient(x-pitch*.13,y-pitch*.15,1,x,y,pitch*.4);
        if(v==="X"){rg.addColorStop(0,"#555");rg.addColorStop(.45,"#222");rg.addColorStop(1,"#080808");}else{rg.addColorStop(0,"#fff");rg.addColorStop(.8,"#f4f4ef");rg.addColorStop(1,"#b7b8b3");}
        ctx.fillStyle=rg;ctx.fill();ctx.strokeStyle=v==="X"?"#060606":"#8b8c87";ctx.lineWidth=1.2;ctx.stroke();
      }
      if(state.uncertain.has(cellKey(r,c))){ctx.beginPath();ctx.arc(x,y,pitch*.47,0,Math.PI*2);ctx.strokeStyle="#ee8c19";ctx.lineWidth=3.2;ctx.stroke();}
    }
    ctx.fillStyle="#594c39";ctx.font="15px sans-serif";ctx.textAlign="center";ctx.textBaseline="middle";const labels="ABCDEFGHJKLMNOPQRST".slice(0,n);
    for(let i=0;i<n;i++){const q=first+i*pitch;ctx.fillText(labels[i],q,23);ctx.fillText(labels[i],q,size-22);ctx.fillText(String(i+1),24,q);ctx.fillText(String(i+1),size-24,q);}
    updateAscii();
    updateGameControls();
  }
  function asciiBoard(includeUncertainty=true){
    const labels="ABCDEFGHJKLMNOPQRST".slice(0,state.boardSize),pad=String(state.boardSize).length;
    const lines=[`${" ".repeat(pad+1)}${labels.split("").join(" ")}`];
    for(let r=0;r<state.boardSize;r++){const cells=state.board[r].map((v,c)=>includeUncertainty&&state.uncertain.has(cellKey(r,c))?"?":v);lines.push(`${String(r+1).padStart(pad," ")} ${cells.join(" ")}`);}
    return lines.join("\n");
  }
  function updateAscii(){ui.asciiOutput.textContent=asciiBoard();}
  ui.boardCanvas.addEventListener("click",e=>{
    if(!state.board.length)return;const rect=ui.boardCanvas.getBoundingClientRect(),n=state.boardSize,pad=54,first=pad,last=ui.boardCanvas.width-pad;
    const x=(e.clientX-rect.left)*ui.boardCanvas.width/rect.width,y=(e.clientY-rect.top)*ui.boardCanvas.height/rect.height,pitch=(last-first)/(n-1);
    const c=Math.round((x-first)/pitch),r=Math.round((y-first)/pitch);if(r<0||r>=n||c<0||c>=n)return;
    if(game?.active){
      if(game.over){setGameStatus("This line has ended after two passes. Navigate to an earlier position to continue on another branch.");return;}
      if(game.waiting){setGameStatus("Wait for the pending engine/OGS action to finish.");return;}
      const node=currentGameNode();
      if(game.mode==="ogs"){
        if(!game.ogsPlayerColor){setGameStatus("You are viewing this OGS game as a spectator; connect an account that is one of the players to submit moves.");return;}
        if(node.nextColor!==game.ogsPlayerColor){setGameStatus("It is your opponent's turn on OGS.");return;}
        try{game.waiting=true;updateGameControls();void ogsClient.sendMove([r,c]).then(()=>{setGameStatus("OGS acknowledged the move request; checking the authoritative game state…");ogsClient.refreshGame();}).catch(err=>{game.waiting=false;setGameStatus(`OGS move failed: ${err.message}`,"game-error");updateGameControls();});}catch(err){game.waiting=false;setGameStatus(err.message,"game-error");updateGameControls();}
        return;
      }
      if(game.mode==="browser"&&node.nextColor===game.computerColor){setGameStatus("The computer is to move. Choose Get engine move.");return;}
      try{commitGameMove(node.nextColor,[r,c],game.mode==="record"?"Recorded move":"You");}catch(err){setGameStatus(err.message,"game-error");}
      return;
    }
    const cycle={".":"X","X":"O","O":"."};state.board[r][c]=cycle[state.board[r][c]];state.uncertain.delete(cellKey(r,c));renderBoard();
  });
  ui.resetBoard.addEventListener("click",()=>{if(game?.waiting)return;analysisGeneration++;game=null;state.board=state.rawRows.map(r=>[...r]);state.uncertain=new Set(state.originalUncertain);setGameStatus("Board reset to the original detection. Correct any stones, then start a new game.");renderBoard();});
  function download(name,text,mime){const blob=new Blob([text],{type:mime}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=name;document.body.append(a);a.click();a.remove();URL.revokeObjectURL(url);}
  ui.copyAscii.addEventListener("click",async()=>{try{await navigator.clipboard.writeText(asciiBoard());ui.copyAscii.textContent="Copied";setTimeout(()=>ui.copyAscii.textContent="Copy ASCII",1200);}catch{error("Clipboard permission was denied. Download the .txt file instead.");}});
  ui.downloadAscii.addEventListener("click",()=>download(`go-board-${state.boardSize}x${state.boardSize}-safe.txt`,asciiBoard(true)+"\n","text/plain;charset=utf-8"));
  ui.downloadRawAscii.addEventListener("click",()=>download(`go-board-${state.boardSize}x${state.boardSize}-raw.txt`,asciiBoard(false)+"\n","text/plain;charset=utf-8"));
  ui.downloadSgf.addEventListener("click",()=>{
    if(!game?.active&&state.uncertain.size&&!window.confirm(`${state.uncertain.size} intersections are still marked uncertain. SGF cannot preserve uncertainty labels. Export the current raw predictions anyway?`))return;
    exportGameSgf();
  });

  window.addEventListener("beforeunload",()=>{stopCamera();browserEngine?.close();ogsClient?.disconnect();});
  initialise().then(()=>{
    void refreshCameraList();
    // Complete the PKCE round-trip automatically when OGS redirects back to
    // this static page. The user already initiated this connection explicitly.
    let query;
    try{query=new URLSearchParams(location.search);}catch{query=new URLSearchParams();}
    let pending="",savedClientId="";
    try{
      pending=sessionStorage.getItem("gbf_ogs_pending_game_v1")||"";
      savedClientId=sessionStorage.getItem("gbf_ogs_client_id_v1")||"";
    }catch{}
    if(savedClientId&&!ui.ogsClientId.value)ui.ogsClientId.value=savedClientId;
    if(query.has("code")&&pending){ui.ogsConnectUrl.value=pending;void connectOgsGame();}
  });
})();
