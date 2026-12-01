// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import { createRoiEditor } from "./roi-editor.mjs";
import { createManualGridEditor, orderManualGridCorners } from "./manual-grid-editor.mjs";

(() => {
  "use strict";
  const API_BASE = String(window.GO_BOARD_API_BASE_URL || "").replace(/\/$/, "");
  const $ = (id) => document.getElementById(id);
  const ui = {
    apiStatus: $("apiStatus"), imageFile: $("imageFile"), cameraButton: $("cameraButton"),
    stopCameraButton: $("stopCameraButton"), captureButton: $("captureButton"), cameraWrap: $("cameraWrap"),
    cameraVideo: $("cameraVideo"), photoBox: $("photoBox"), photoStage: $("photoStage"),
    photoCanvas: $("photoCanvas"), roiOverlay: $("roiOverlay"), manualGridOverlay: $("manualGridOverlay"), roiLoupe: $("roiLoupe"),
    loupeCanvas: $("loupeCanvas"), loupeLabel: $("loupeLabel"), emptyPreview: $("emptyPreview"),
    boardSize: $("boardSize"), roiButton: $("roiButton"), clearRoiButton: $("clearRoiButton"),
    roiStatus: $("roiStatus"), processButton: $("processButton"), manualGridButton: $("manualGridButton"),
    manualGridPanel: $("manualGridPanel"), manualGridSize: $("manualGridSize"), manualGridStatus: $("manualGridStatus"),
    startManualGridButton: $("startManualGridButton"), resetCameraButton: $("resetCameraButton"), useManualGridButton: $("useManualGridButton"),
    cancelManualGridButton: $("cancelManualGridButton"), progress: $("progress"),
    progressText: $("progressText"), errorBox: $("errorBox"), resultPanel: $("resultPanel"),
    boardCanvas: $("boardCanvas"), boardTitle: $("boardTitle"), asciiOutput: $("asciiOutput"),
    resetBoardButton: $("resetBoardButton"), copyAsciiButton: $("copyAsciiButton"),
    downloadAsciiButton: $("downloadAsciiButton"), downloadSgfButton: $("downloadSgfButton"),
    resultNotes: $("resultNotes"), debugPanel: $("debugPanel"), debugGallery: $("debugGallery"),
    calibrationOutput: $("calibrationOutput"), logOutput: $("logOutput"), modelStatus: $("modelStatus"),
    refreshModelsButton: $("refreshModelsButton"),
  };
  const state = {
    file: null, image: null, roiPoints: [], roiSelecting: false, stream: null, modelsReady: false,
    stateModelsReady: false, manualGridActive: false, manualTransform: null,
    manualGridImage: null, manualGridSize: null,
    rawRows: [], safeRows: [], occlusionRows: [], uncertain: new Set(), originalUncertain: new Set(),
    board: [], boardSize: 19, artifacts: {}, lastJob: null,
  };

  function apiUrl(path) { return `${API_BASE}${path}`; }
  function setStatus(text, kind = "pending") {
    ui.apiStatus.textContent = text;
    ui.apiStatus.className = `status-pill ${kind}`;
  }
  function showError(message) {
    ui.errorBox.hidden = !message;
    ui.errorBox.textContent = message || "";
  }
  function setBusy(busy) {
    ui.processButton.disabled = busy || !state.file || !state.modelsReady;
    ui.manualGridButton.disabled = busy || !state.file || !state.stateModelsReady;
    const calibration = manualGridEditor?.getCalibration();
    const rmse = calibration?.diagnostics?.reprojection_rmse_px;
    ui.useManualGridButton.disabled = busy || !state.manualGridActive || !state.stateModelsReady ||
      !Number.isFinite(rmse) || rmse > 10;
    ui.progress.hidden = !busy;
    if (busy) showError("");
  }
  function cellSetKey(r, c) { return `${r},${c}`; }

  async function refreshModels() {
    setStatus("Checking model server…", "pending");
    try {
      const response = await fetch(apiUrl("/api/config"), {cache: "no-store"});
      if (!response.ok) throw new Error(`API returned HTTP ${response.status}`);
      const config = await response.json();
      state.modelsReady = Boolean(config.automatic_grid_ready ?? config.ready);
      state.stateModelsReady = Boolean(config.manual_grid_ready ?? config.state_ready ?? config.ready);
      setStatus(state.modelsReady ? "Checkpoint files found" : (state.stateModelsReady ? "Stone models ready · manual grid available" : "Checkpoint setup needed"),
                state.modelsReady || state.stateModelsReady ? "ok" : "error");
      const cards = [];
      const grid = config.grid_detector || {};
      cards.push(modelCard("Shared grid detector · 19.34.3", grid));
      for (const n of [9, 13, 19]) cards.push(modelCard(`${n} × ${n} state classifier`, config.state_classifiers?.[String(n)] || {}));
      ui.modelStatus.replaceChildren(...cards);
      ui.processButton.disabled = !state.file || !state.modelsReady;
      ui.manualGridButton.disabled = !state.file || !state.stateModelsReady;
      if (!config.ready) {
        const missing = [];
        if (!grid.available) missing.push(`Grid detector: ${grid.path || "not configured"}`);
        for (const [n, item] of Object.entries(config.state_classifiers || {})) {
          if (!item.available) missing.push(`${n}×${n} classifier: ${item.path || "not configured"}`);
        }
        ui.modelStatus.insertAdjacentHTML("beforeend", `<p class="hint">Install the missing checkpoints on the Python server. See README.md and .env.example.</p>`);
        if (missing.length) console.warn("Missing checkpoints", missing);
      }
    } catch (error) {
      state.modelsReady = false;
      state.stateModelsReady = false;
      setStatus("API unavailable", "error");
      ui.modelStatus.textContent = `Could not reach ${apiUrl("/api/config")}: ${error.message}. Start api_server.py or configure site/config.js.`;
      ui.processButton.disabled = true;
      ui.manualGridButton.disabled = true;
    }
  }

  function modelCard(title, model) {
    const card = document.createElement("div");
    card.className = "model-card";
    const strong = document.createElement("strong"); strong.textContent = title;
    const status = document.createElement("span");
    status.className = model.available ? "good" : "bad";
    status.textContent = model.available ? `File present · ${model.size_bytes ? `${(model.size_bytes / 1048576).toFixed(1)} MB` : "ready"}` : "Missing checkpoint";
    const small = document.createElement("small"); small.textContent = model.path || "No checkpoint path configured";
    card.append(strong, status, small);
    return card;
  }

  function loadFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) { showError("Please choose an image file."); return; }
    state.file = file;
    state.manualGridImage = null;
    state.manualGridSize = null;
    state.roiPoints = [];
    state.roiSelecting = true; // ROI placement is immediately ready: click four points on the new photo.
    state.manualGridActive = false;
    ui.manualGridPanel.hidden = true;
    manualGridEditor?.setActive(false);
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      state.image = img;
      ui.photoCanvas.width = img.naturalWidth;
      ui.photoCanvas.height = img.naturalHeight;
      ui.roiOverlay.width = img.naturalWidth;
      ui.roiOverlay.height = img.naturalHeight;
      ui.photoStage.hidden = false;
      ui.emptyPreview.hidden = true;
      drawPhoto();
      ui.roiButton.disabled = false;
      ui.clearRoiButton.disabled = true;
      ui.processButton.disabled = !state.modelsReady;
      ui.roiButton.textContent = "Cancel ROI selection";
      ui.roiStatus.textContent = "ROI selection is active: click four approximate points around the board. You can cancel to use the full image.";
      state.manualTransform = manualLetterboxTransform(img.naturalWidth, img.naturalHeight);
      ui.manualGridButton.disabled = !state.stateModelsReady;
      showError("");
      if (ui.resultPanel) ui.resultPanel.hidden = true;
      ui.debugPanel.hidden = true;
      refreshModels();
      URL.revokeObjectURL(url);
    };
    img.onerror = () => { URL.revokeObjectURL(url); showError("The selected image could not be opened in this browser."); };
    img.src = url;
  }

  function drawPhoto() {
    const canvas = ui.photoCanvas;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (state.image) ctx.drawImage(state.image, 0, 0);
    roiEditor.render();
  }

  function refreshRoiUi() {
    const count = state.roiPoints.length;
    ui.clearRoiButton.disabled = count === 0;
    ui.roiButton.textContent = state.roiSelecting ? "Cancel ROI selection" : (count === 4 ? "Redo ROI selection" : "Select ROI (4 clicks)");
    if (state.roiSelecting) {
      ui.roiStatus.textContent = count < 4
        ? `${count}/4 ROI points selected. Click to add the next point; drag numbered handles to refine them. Hover for a 4× loupe.`
        : "ROI ready. Drag numbered handles to refine the selected region.";
    } else if (count === 4) {
      ui.roiStatus.textContent = "ROI ready. Drag any numbered handle to adjust it. The shaded area outside the polygon is excluded from the sharp region.";
    } else if (count > 0) {
      ui.roiStatus.textContent = `${count} ROI points selected. Select ROI to continue, or clear the partial selection.`;
    } else {
      ui.roiStatus.textContent = "No ROI selected. The detector will analyze the full image.";
    }
    ui.processButton.disabled = !state.file || !state.modelsReady;
    ui.manualGridButton.disabled = !state.file || !state.stateModelsReady;
    roiEditor.render();
  }

  const roiEditor = createRoiEditor({
    imageCanvas: ui.photoCanvas, overlayCanvas: ui.roiOverlay, host: ui.photoBox,
    loupe: ui.roiLoupe, loupeCanvas: ui.loupeCanvas, loupeLabel: ui.loupeLabel,
    getPoints: () => state.roiPoints,
    setPoints: points => { state.roiPoints = points; },
    getImage: () => state.image,
    isSelecting: () => state.roiSelecting,
    setSelecting: value => { state.roiSelecting = value; },
    onChange: () => refreshRoiUi(),
    zoom: 4,
  });

  function manualLetterboxTransform(width, height) {
    const scale = Math.min(512 / width, 512 / height);
    const resizedWidth = Math.max(1, Math.round(width * scale));
    const resizedHeight = Math.max(1, Math.round(height * scale));
    return {scale, left: Math.floor((512 - resizedWidth) / 2), top: Math.floor((512 - resizedHeight) / 2)};
  }

  function manualGridChanged(detail = {}) {
    const calibration = detail.calibration;
    const rmse = calibration?.diagnostics?.reprojection_rmse_px;
    const usable = Boolean(calibration && Number.isFinite(rmse) && rmse <= 10);
    ui.useManualGridButton.disabled = !usable || !state.stateModelsReady;
    if (detail.fitError) {
      ui.manualGridStatus.textContent = `Grid fit needs adjustment: ${detail.fitError}`;
      return;
    }
    if (!calibration) {
      ui.manualGridStatus.textContent = "Align the four yellow corners and all sixteen cyan edge controls (T/R/B/L) with their corresponding physical grid intersections.";
      return;
    }
    const d = calibration.distortion;
    const rmseText = usable ? `${rmse.toFixed(2)} px fit` : `${rmse.toFixed(2)} px fit — adjust handles until ≤10 px`;
    const warning = calibration.diagnostics.warning ? ` ${calibration.diagnostics.warning}` : "";
    ui.manualGridStatus.textContent = `Manual ${Number(ui.manualGridSize.value)}×${Number(ui.manualGridSize.value)} grid · ${rmseText} · k1 ${d.k1.toFixed(4)}, k2 ${d.k2.toFixed(4)}, p1 ${d.p1.toFixed(4)}, p2 ${d.p2.toFixed(4)}.${warning}`;
  }

  const manualGridEditor = createManualGridEditor({
    imageCanvas: ui.photoCanvas,
    overlayCanvas: ui.manualGridOverlay,
    getTransform: () => state.manualTransform,
    host: ui.photoBox,
    loupe: ui.roiLoupe,
    loupeCanvas: ui.loupeCanvas,
    loupeLabel: ui.loupeLabel,
    zoom: 4,
    onChange: manualGridChanged,
  });

  function beginManualGrid({reset = false} = {}) {
    if (!state.image) throw new Error("Upload a board photograph first.");
    const n = Number(ui.manualGridSize.value);
    state.manualTransform = manualLetterboxTransform(ui.photoCanvas.width, ui.photoCanvas.height);
    const anchors = manualGridEditor.getAnchors();
    const initializedForPhoto = state.manualGridImage === state.image && anchors.length === 20;
    if (reset || !initializedForPhoto) {
      let corners;
      if (state.roiPoints.length === 4) corners = orderManualGridCorners(state.roiPoints);
      else {
        const w = ui.photoCanvas.width, h = ui.photoCanvas.height;
        corners = [[.08*w,.08*h],[.92*w,.08*h],[.92*w,.92*h],[.08*w,.92*h]];
      }
      manualGridEditor.seed(n, corners);
      state.manualGridImage = state.image;
      state.manualGridSize = n;
    } else if (state.manualGridSize !== n) {
      // Preserve measured image coordinates when changing 9/13/19 board size.
      manualGridEditor.setBoardSize(n);
      state.manualGridSize = n;
    }
    state.manualGridActive = true;
    state.roiSelecting = false;
    roiEditor.hideLoupe();
    roiEditor.render();
    manualGridEditor.setActive(true);
    manualGridChanged({calibration: manualGridEditor.getCalibration(), fitError: manualGridEditor.getFitError()});
  }

  function showManualGridFallback(errorMessage) {
    if (!state.image) return;
    if (state.manualGridImage !== state.image) {
      const suggested = Number(ui.boardSize.value);
      ui.manualGridSize.value = String([9, 13, 19].includes(suggested) ? suggested : 19);
    }
    ui.manualGridPanel.hidden = false;
    try {
      beginManualGrid();
      ui.manualGridStatus.textContent = `Automatic calibration failed: ${errorMessage} The manual grid has been initialized; align its twenty controls with the physical intersections, then select “Use this grid and detect stones”.`;
    } catch (error) {
      ui.manualGridStatus.textContent = `Automatic calibration failed: ${errorMessage} Manual setup could not initialize: ${error.message}`;
    }
    ui.manualGridPanel.scrollIntoView({behavior: "smooth", block: "nearest"});
  }

  ui.manualGridButton.addEventListener("click", () => {
    if (!state.image) return;
    if (state.manualGridImage !== state.image) {
      const suggested = Number(ui.boardSize.value);
      ui.manualGridSize.value = String([9, 13, 19].includes(suggested) ? suggested : 19);
    }
    ui.manualGridPanel.hidden = false;
    try {
      beginManualGrid();
      ui.manualGridPanel.scrollIntoView({behavior: "smooth", block: "nearest"});
    } catch (error) { showError(`Could not initialize manual grid: ${error.message}`); }
  });
  ui.startManualGridButton.addEventListener("click", () => {
    try { beginManualGrid({reset: true}); } catch (error) { showError(`Could not reset manual grid: ${error.message}`); }
  });
  ui.resetCameraButton?.addEventListener("click", () => {
    try {
      manualGridEditor.resetCameraDistortion();
      ui.manualGridStatus.textContent = "Camera distortion reset. The four corners remain fixed; all sixteen edge controls now follow straight projective boundary lines.";
    } catch (error) { showError(`Could not reset camera distortion: ${error.message}`); }
  });
  ui.manualGridSize.addEventListener("change", () => {
    if (!state.manualGridActive) return;
    try {
      const n = Number(ui.manualGridSize.value);
      manualGridEditor.setBoardSize(n);
      state.manualGridSize = n;
    } catch (error) { showError(`Could not change manual grid size: ${error.message}`); }
  });
  ui.cancelManualGridButton.addEventListener("click", () => {
    state.manualGridActive = false;
    manualGridEditor.setActive(false);
    ui.manualGridPanel.hidden = true;
    state.roiSelecting = state.roiPoints.length < 4;
    roiEditor.render();
    refreshRoiUi();
  });
  ui.useManualGridButton.addEventListener("click", async () => {
    if (!state.file || !state.manualGridActive) return;
    const calibration = manualGridEditor.getCalibration();
    if (!calibration || calibration.diagnostics.reprojection_rmse_px > 10) {
      showError("Adjust the twenty grid controls until the fit is at most 10 px."); return;
    }
    const form = new FormData();
    form.append("image", state.file, state.file.name || "board.jpg");
    form.append("board_size", ui.manualGridSize.value);
    form.append("threads", "16");
    form.append("manual_grid_anchors", JSON.stringify(manualGridEditor.getAnchors()));
    setBusy(true);
    ui.progressText.textContent = "Using the hand-aligned 20-control camera fit · detecting stones…";
    try {
      const response = await fetch(apiUrl("/api/predict"), {method: "POST", body: form});
      const result = await response.json();
      if (!response.ok || !result.ok) {
        state.artifacts = result.artifacts || {};
        renderDebug(state.artifacts, result.calibration, result.stdout || result.stderr || result.error || result.detail || "");
        throw new Error(result.error || result.detail || `Manual-grid prediction failed (HTTP ${response.status})`);
      }
      state.manualGridActive = false;
      manualGridEditor.setActive(false);
      ui.manualGridPanel.hidden = true;
      acceptResult(result);
    } catch (error) { showError(error.message || String(error)); }
    finally { setBusy(false); refreshRoiUi(); }
  });

  ui.imageFile.addEventListener("change", (event) => loadFile(event.target.files?.[0]));
  ui.roiButton.addEventListener("click", () => {
    if (!state.image) return;
    if (state.roiSelecting) {
      state.roiPoints = [];
      state.roiSelecting = false;
    } else {
      state.roiPoints = [];
      state.roiSelecting = true;
    }
    roiEditor.hideLoupe();
    drawPhoto();
    refreshRoiUi();
  });
  ui.clearRoiButton.addEventListener("click", () => {
    state.roiPoints = [];
    state.roiSelecting = false;
    roiEditor.hideLoupe();
    drawPhoto();
    refreshRoiUi();
  });

  ui.cameraButton.addEventListener("click", async () => {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: "environment"}}, audio: false});
      ui.cameraVideo.srcObject = state.stream;
      ui.cameraWrap.hidden = false;
      ui.stopCameraButton.disabled = false;
      ui.cameraButton.disabled = true;
    } catch (error) {
      showError(`Could not access the camera: ${error.message}. Camera access requires HTTPS or localhost and browser permission.`);
    }
  });
  function stopCamera() {
    if (state.stream) state.stream.getTracks().forEach(track => track.stop());
    state.stream = null; ui.cameraVideo.srcObject = null; ui.cameraWrap.hidden = true;
    ui.stopCameraButton.disabled = true; ui.cameraButton.disabled = false;
  }
  ui.stopCameraButton.addEventListener("click", stopCamera);
  ui.captureButton.addEventListener("click", () => {
    const video = ui.cameraVideo;
    if (!video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      if (blob) loadFile(new File([blob], `go-board-${Date.now()}.jpg`, {type: "image/jpeg"}));
      stopCamera();
    }, "image/jpeg", 0.94);
  });

  ui.processButton.addEventListener("click", async () => {
    if (!state.file) return;
    if (state.roiPoints.length > 0 && state.roiPoints.length !== 4) {
      showError("Complete the four-point ROI selection or cancel it to use the full image."); return;
    }
    if (state.roiSelecting && state.roiPoints.length === 0) {
      showError("ROI selection is active. Click four approximate board-area points, or press Cancel ROI selection to use the full image."); return;
    }
    const form = new FormData();
    form.append("image", state.file, state.file.name || "board.jpg");
    form.append("board_size", ui.boardSize.value);
    form.append("threads", "16");
    if (state.roiPoints.length === 4) form.append("roi_quad", JSON.stringify(state.roiPoints));
    setBusy(true); ui.progressText.textContent = "Running the 19.34.3 detector and state classifier…";
    try {
      const response = await fetch(apiUrl("/api/predict"), {method: "POST", body: form});
      const result = await response.json();
      if (!response.ok || !result.ok) {
        state.artifacts = result.artifacts || {};
        renderDebug(state.artifacts, result.calibration, result.stdout || result.stderr || result.error || result.detail || "");
        throw new Error(result.error || result.detail || `Prediction failed (HTTP ${response.status})`);
      }
      acceptResult(result);
    } catch (error) {
      showError(error.message || String(error));
      if (/automatic calibration failed|ambiguous_competing_grid_hypotheses|HTTP 422/i.test(error.message || String(error))) {
        showManualGridFallback(error.message || String(error));
      }
    } finally {
      setBusy(false);
      ui.processButton.disabled = !state.file || !state.modelsReady;
      ui.manualGridButton.disabled = !state.file || !state.stateModelsReady;
    }
  });

  function acceptResult(result) {
    state.manualGridActive = false;
    manualGridEditor.setActive(false);
    ui.manualGridPanel.hidden = true;
    state.lastJob = result.job_id;
    state.boardSize = result.board_size;
    state.rawRows = result.raw_rows;
    state.safeRows = result.safe_rows;
    state.occlusionRows = result.occlusion_rows;
    state.uncertain = new Set((result.uncertain_points || []).map(([r,c]) => cellSetKey(r,c)));
    state.originalUncertain = new Set(state.uncertain);
    state.board = result.raw_rows.map(row => [...row]);
    state.artifacts = result.artifacts || {};
    ui.boardTitle.textContent = `${result.board_size} × ${result.board_size} detected state · click to edit`;
    ui.resultPanel.hidden = false;
    renderBoard();
    renderDebug(state.artifacts, result.calibration, result.stdout || "");
    const uncertainCount = state.uncertain.size;
    const occludedCount = (result.occluded_points || []).length;
    ui.resultNotes.textContent = `${uncertainCount} intersections were flagged low-confidence or potentially occluded. ${occludedCount} have occlusion evidence. Review the highlighted points before exporting.`;
    showError("");
    ui.resultPanel.scrollIntoView({behavior: "smooth", block: "start"});
  }

  function renderDebug(artifacts, calibration, log) {
    const titleMap = {
      "prediction_roi-selected.png": "Selected ROI boundary",
      "prediction_grid-input-blurred-outside-roi.png": "Grid detector input",
      "prediction_grid-detections.png": "Detected grid candidates and fitted lattice",
      "prediction_rectified.png": "Rectified board",
      "prediction_rectified_with_grid.png": "Rectified board with grid overlay",
      "prediction_overlay.png": "Stone-state prediction overlay",
      "prediction_occlusion.png": "Occlusion probability",
      "prediction_debug-roi-constrained-crop-candidates.png": "Failed-fit candidates",
      "prediction_debug-roi-constrained-crop-heatmap.png": "Failed-fit heatmap",
      "prediction_debug-full-frame-candidates.png": "Full-frame failure candidates",
      "prediction_debug-full-frame-heatmap.png": "Full-frame failure heatmap",
    };
    ui.debugGallery.replaceChildren();
    const imageEntries = Object.entries(artifacts).filter(([name]) => /\.(png|jpe?g)$/i.test(name));
    imageEntries.forEach(([name, path]) => {
      const card = document.createElement("div"); card.className = "debug-card";
      const heading = document.createElement("h3"); heading.textContent = titleMap[name] || name;
      const img = document.createElement("img"); img.loading = "lazy"; img.src = apiUrl(path); img.alt = heading.textContent;
      const link = document.createElement("a"); link.href = apiUrl(path); link.target = "_blank"; link.rel = "noopener"; link.textContent = "Open full image";
      card.append(heading, img, link); ui.debugGallery.append(card);
    });
    ui.calibrationOutput.textContent = calibration ? JSON.stringify(calibration, null, 2) : "No calibration report was returned.";
    ui.logOutput.textContent = log || "No inference log available.";
    ui.debugPanel.hidden = imageEntries.length === 0 && !calibration && !log;
  }

  function renderBoard() {
    const canvas = ui.boardCanvas, ctx = canvas.getContext("2d"), n = state.boardSize;
    const size = canvas.width, pad = 54, first = pad, last = size - pad, pitch = (last - first)/(n-1);
    ctx.clearRect(0,0,size,size);
    const gradient = ctx.createLinearGradient(0,0,size,size);
    gradient.addColorStop(0,"#e8c98f"); gradient.addColorStop(1,"#d3ad6d");
    ctx.fillStyle = gradient; ctx.fillRect(0,0,size,size);
    ctx.strokeStyle = "#59472e"; ctx.lineWidth = 1.35;
    for(let i=0;i<n;i++){
      const q=first+i*pitch;
      ctx.beginPath();ctx.moveTo(first,q);ctx.lineTo(last,q);ctx.stroke();
      ctx.beginPath();ctx.moveTo(q,first);ctx.lineTo(q,last);ctx.stroke();
    }
    const stars = n===19 ? [3,9,15] : n===13 ? [3,6,9] : [2,4,6];
    ctx.fillStyle="#58452b";
    for(const r of stars) for(const c of stars){ctx.beginPath();ctx.arc(first+c*pitch,first+r*pitch,4.2,0,Math.PI*2);ctx.fill();}
    for(let r=0;r<n;r++) for(let c=0;c<n;c++){
      const x=first+c*pitch,y=first+r*pitch,cell=state.board[r]?.[c]||".";
      if(cell==="X"||cell==="O"){
        ctx.beginPath();ctx.arc(x+1.2,y+2.2,pitch*.39,0,Math.PI*2);ctx.fillStyle="#00000036";ctx.fill();
        ctx.beginPath();ctx.arc(x,y,pitch*.38,0,Math.PI*2);
        const g=ctx.createRadialGradient(x-pitch*.13,y-pitch*.15,1,x,y,pitch*.4);
        if(cell==="X"){g.addColorStop(0,"#555");g.addColorStop(.45,"#222");g.addColorStop(1,"#080808");}
        else{g.addColorStop(0,"#fff");g.addColorStop(.8,"#f4f4ef");g.addColorStop(1,"#b7b8b3");}
        ctx.fillStyle=g;ctx.fill();ctx.strokeStyle=cell==="X"?"#060606":"#8b8c87";ctx.lineWidth=1.2;ctx.stroke();
      }
      if(state.uncertain.has(cellSetKey(r,c))){
        ctx.beginPath();ctx.arc(x,y,pitch*.47,0,Math.PI*2);ctx.strokeStyle="#ee8c19";ctx.lineWidth=3.3;ctx.stroke();
      }
    }
    ctx.fillStyle="#594c39";ctx.font="15px sans-serif";ctx.textAlign="center";ctx.textBaseline="middle";
    const labels="ABCDEFGHJKLMNOPQRST".slice(0,n);
    for(let i=0;i<n;i++){const q=first+i*pitch;ctx.fillText(labels[i],q,23);ctx.fillText(labels[i],q,size-22);ctx.fillText(String(i+1),24,q);ctx.fillText(String(i+1),size-24,q);}
    updateAscii();
  }

  ui.boardCanvas.addEventListener("click", (event) => {
    if (!state.board.length) return;
    const rect=ui.boardCanvas.getBoundingClientRect(), n=state.boardSize, pad=54, first=pad, last=ui.boardCanvas.width-pad;
    const x=(event.clientX-rect.left)*ui.boardCanvas.width/rect.width;
    const y=(event.clientY-rect.top)*ui.boardCanvas.height/rect.height;
    const pitch=(last-first)/(n-1), c=Math.round((x-first)/pitch), r=Math.round((y-first)/pitch);
    if(r<0||r>=n||c<0||c>=n) return;
    const cycle={".":"X","X":"O","O":"."}; state.board[r][c]=cycle[state.board[r][c]]||".";
    state.uncertain.delete(cellSetKey(r,c)); renderBoard();
  });
  ui.resetBoardButton.addEventListener("click",()=>{state.board=state.rawRows.map(row=>[...row]);state.uncertain=new Set(state.originalUncertain);renderBoard();});

  function asciiBoard() {
    const labels="ABCDEFGHJKLMNOPQRST".slice(0,state.boardSize);
    const pad=String(state.boardSize).length;
    const lines=[`${" ".repeat(pad+1)}${labels.split("").join(" ")}`];
    for(let r=0;r<state.boardSize;r++) lines.push(`${String(r+1).padStart(pad," ")} ${state.board[r].join(" ")}`);
    return lines.join("\n");
  }
  function updateAscii(){ui.asciiOutput.textContent=asciiBoard();}
  function downloadText(name,text,mime){
    const blob=new Blob([text],{type:mime});const url=URL.createObjectURL(blob);
    const a=document.createElement("a");a.href=url;a.download=name;document.body.append(a);a.click();a.remove();URL.revokeObjectURL(url);
  }
  ui.copyAsciiButton.addEventListener("click",async()=>{
    try{await navigator.clipboard.writeText(asciiBoard());ui.copyAsciiButton.textContent="Copied";setTimeout(()=>ui.copyAsciiButton.textContent="Copy ASCII",1300);}
    catch{showError("Clipboard access was blocked. Use Download .txt instead.");}
  });
  ui.downloadAsciiButton.addEventListener("click",()=>downloadText(`go-board-${state.boardSize}x${state.boardSize}.txt`,asciiBoard()+"\n","text/plain;charset=utf-8"));
  ui.downloadSgfButton.addEventListener("click",()=>{
    const black=[],white=[];
    for(let r=0;r<state.boardSize;r++)for(let c=0;c<state.boardSize;c++){
      const point=`${String.fromCharCode(97+c)}${String.fromCharCode(97+r)}`;
      if(state.board[r][c]==="X")black.push(point);
      if(state.board[r][c]==="O")white.push(point);
    }
    const props=[];if(black.length)props.push(`AB${black.map(p=>`[${p}]`).join("")}`);if(white.length)props.push(`AW${white.map(p=>`[${p}]`).join("")}`);
    const sgf=`(;GM[1]FF[4]CA[UTF-8]AP[Go-Board-Fellow-NN:1.0]SZ[${state.boardSize}]${props.join("")})\n`;
    downloadText(`go-board-${state.boardSize}x${state.boardSize}.sgf`,sgf,"application/x-go-sgf;charset=utf-8");
  });

  ui.refreshModelsButton.addEventListener("click",refreshModels);
  refreshModels();
  window.addEventListener("beforeunload",stopCamera);
})();
