// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import { BrowserKataGo, encodeKataGoPosition, resolveBrowserKataGoSettings, resolveHumanSLProfile, HUMAN_SL_DEFAULT_VISITS, HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS } from "./lib/browser-katago.mjs";
import { PhysicalBoardController, physicalBoardDifferences } from "./physical-board.mjs";
import { appendGameTreeMove, createGameTree, createPlayGame, gameTreePath, getGameTreeNode, navigateGameTree, parseSgfGame, readSgfMetadata, scorePosition, scoreAllMethods, inferScoringHistory, sgfNeedsRootHistoryPrompt, defaultScoringHistory, endgameOfferState, engineKomiForPosition, countActivePathHistory, serializePlaySgf, editBoardIntersection } from "./play-core.mjs";
import {
  buildCustomClockConfig, clockMoveAllowed, clockReadout, completeClockMove, createGameClock,
  flagGameClock, pauseGameClock, resumeGameClock,
} from "./game-clock.mjs";
import { analysisPlayerForPosition, describePlayer, getPlayerOptions, isAiPlayer, registerCustomPlayer, resolvePhotoImportWorkflow, settingsPlayerForPosition, settingsProfileForPlayer, standardNetworkForPlayer } from "./player-config.mjs";
import { layoutMoveTree } from "./move-tree-layout.mjs";
import { kataGoCandidateOverlay, policyOverlay } from "./analysis-overlay.mjs";
import { stoneRadiusForCell, createStoneOffsetLayout, distractionFreeFrameSize, distractionFreeCanvasSize, coordinateLabelScale, boardCanvasPadding } from "./board-geometry.mjs";
import { findStoneSoundSlots, playStoneSoundSlot, STONE_SOUND_SLOT_INDEX } from "./stone-sound.mjs";
import { BOARD_ORIENTATION_LABELS, normalizeBoardOrientation, nextBoardOrientation, transformBoardPoint, inverseTransformBoardPoint, transformBoardVector, transformBoardRectangle } from "./board-orientation.mjs";
import { createSerializedDownloadQueue, downloadVerifiedModel } from "./model-download.mjs";
import { inspectKataGoNetworkFile, importedNetworkId, safeOriginalNetworkFilename } from "./network-import.mjs";
import { createHoldPassGate, createHoldPassGesture, passToastPlan } from "./pass-feedback.mjs";
import { createDistractionExitGesture } from "./distraction-exit-gesture.mjs";
import { beginDistractionFreePinch, updateDistractionFreePinch, beginDistractionFreePan, updateDistractionFreePan } from "./distraction-free-zoom.mjs";
import { DEFAULT_ANALYSIS_NETWORK, analysisNodesForGame, resolveAnalysisNetwork, winratePerspectiveColor } from "./analysis-config.mjs";
import { blackPerspectiveLead, scoreLeadGraphPoints, scoreLeadGraphLinePoints, normalizeAnalysisVisits, symmetricLeadAxis } from "./analysis-score.mjs";
import { autoPlayControlState } from "./auto-play-control.mjs";
import { analysisBranchPath } from "./analysis-branch-path.mjs";
import { solveHistoryBalance } from "./history-balance.mjs";

const $ = id => document.getElementById(id);
const ids = [
  "importPhoto","computerMode","recordPhysical","playPhysical","photoWorkflowPanel","photoWorkflowHeading","photoWorkflowDescription","photoWorkflowStatus","closePhotoWorkflow","photoFirstToMove","physicalColorWrap","physicalColor","photoOpponentWrap","photoOpponent","photoAiStartWrap","photoAiStart","photoDone","physicalSessionPanel","physicalSessionHeading","physicalSessionStatus","physicalStartCamera","physicalOpenEditor","physicalToolsDetails","physicalReviewDetails","physicalReviewStatus","physicalReviewPhoto","physicalReviewCanvas","physicalReviewWorkspace","physicalEvidenceImage","physicalCompareCanvas","physicalComparePrevious","physicalCompareNext","physicalCompareBlink","physicalCompareStatus","physicalDetectorChoices","physicalDetectorSummary","physicalDetectorNeural","physicalDetectorOriginal","physicalAcceptMove","physicalResetDetected","physicalDiscardMove","photoEngineHost","physicalControls","physicalStatus","voiceStatus","startListening","useBrowserSpeech","stopListening","physicalCapture","validatePhysical","physicalPass","redrawCorners","endPhysical","photoFrame",
  "board","boardStage","boardViewport","boardPassToast","boardPassToastText","holdPassLeft","holdPassRight","holdPassCenter","holdPassCenterFill","selectArea","areaSelectionHelp","boardSize","rules","komi","handicap","firstToMove","timeControl","customTimePanel","customClockMode","customMainMinutes","customIncrementSeconds","customPeriodSeconds","customPeriods","customCanadianMinutes","customCanadianStones","customIncrementWrap","customPeriodWrap","customPeriodsWrap","customCanadianTimeWrap","customCanadianStonesWrap","newGame",
  "positionTitle","moveCounter","undo","redo","pass","analyze","analyzeLast","analysisStop","analysisVisits","cancelMoveRange","analysisSelectionSummary","showRecommendedMoves","engineMove","stop",
  "downloadSgf","importSgf","copySgf","score","closeScore","editHistory","scorePanel","scoreSummary","endgamePrompt","endgamePromptNote","endgameScore","endgameContinue","scoringHistoryDialog","scoringHistoryHeading","scoringHistoryExplanation","historyBlackPrisoners","historyWhitePrisoners","historyBlackPasses","historyWhitePasses","historyHandicap","historyKomi","historyApply","historySkip","historyCancel","historyDefault","historyReset","physicalHistoryDialog","physicalHistoryHeading","physicalHistoryIntro","physicalHistoryPromptActions","physicalHistoryYes","physicalHistoryNo","physicalHistoryCancel","physicalHistoryForm","physicalHistoryStoneCounts","physicalHistoryFirstPlayer","physicalHistoryNextPlayer","physicalHistoryHandicap","physicalHistoryBlackPrisoners","physicalHistoryWhitePrisoners","physicalHistoryBlackPasses","physicalHistoryWhitePasses","physicalHistoryRules","physicalHistoryKomi","physicalHistoryError","physicalHistoryApply","physicalHistoryCancelForm","status","blackPlayer","whitePlayer",
  "blackName","whiteName","autoPlay","engineSettingsPlayerTabs","engineSettingsBlack","engineSettingsWhite","strength","visits","timeMs","threads","visitsLabel","timeLabel","threadsLabel","humanRank",
  "humanEra","engineBadge","analysisSummary","showHeatmap","scoreSummary",
  "variationTree","analyzeArea","analysisSpoilerNotice","settingsProfileLabel","strengthControl","territoryEstimate","territoryNote","analysisEngine","winrateHeading","scoreLeadHeading","scoreLeadGraph",
  "downloadB6","downloadB10","downloadTF3","downloadB18","downloadB20","downloadB28","downloadB40","standardModelState","tf3ModelState","downloadHuman","humanModelState","modelDownloadProgress","modelDownloadProgressBar","modelDownloadProgressText","analysisNote","importNetworkButton","networkImportFile",
  "winrateBlock","winrateGraph","blackTime","whiteTime","blackClockDetail","whiteClockDetail",
  "blackClock","whiteClock","clockPause","captures","distractionToggle","distractionExit",
  "editBoard","editBoardIcon","editTools","editNextPlayer","editCycle","addWhite","addBlack","deleteStone","rotateBoard","toggleCoordinates","toggleStoneSounds","toggleStoneOffsets","engineBackend",
];
const ui = Object.fromEntries(ids.map(id => [id, $(id)]));
function setPanelExpanded(panel, expanded) {
  if (!panel) return;
  const open = Boolean(expanded);
  panel.classList.toggle("is-collapsed", !open);
  const toggle = panel.querySelector(":scope > .panel-heading-row > .panel-collapse-toggle");
  if (toggle) {
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", `${open ? "Collapse" : "Expand"} ${toggle.dataset.panelTitle || "panel"}`);
    toggle.title = `${open ? "Collapse" : "Expand"} ${toggle.dataset.panelTitle || "panel"}`;
  }
}
function initializeCollapsibleSidePanels() {
  for (const panel of document.querySelectorAll("#sidePanel > .panel")) {
    const heading = panel.querySelector(":scope > .section-heading, :scope > .engine-settings-heading");
    if (!heading) continue;
    heading.classList.add("panel-heading-row");
    const title = heading.querySelector(":scope > h2");
    if (!title) continue;
    let titleGroup = heading.querySelector(":scope > .panel-title-group");
    if (!titleGroup) {
      titleGroup = document.createElement("div");
      titleGroup.className = "panel-title-group";
      heading.prepend(titleGroup);
      titleGroup.append(title);
      const info = [...heading.children].find(child => child.classList?.contains("info-help"));
      if (info) titleGroup.append(info);
    }
    let toggle = heading.querySelector(":scope > .panel-collapse-toggle");
    if (!toggle) {
      toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "panel-collapse-toggle";
      toggle.innerHTML = '<span aria-hidden="true">›</span>';
      toggle.dataset.panelTitle = title.textContent.trim();
      toggle.setAttribute("aria-controls", panel.id || "");
      toggle.addEventListener("click", () => setPanelExpanded(panel, panel.classList.contains("is-collapsed")));
      heading.append(toggle);
    }
    panel.classList.add("collapsible-panel");
    // Keep the player assignments visible; let the other sections start closed.
    setPanelExpanded(panel, panel.id === "playersPanel");
  }
}
initializeCollapsibleSidePanels();
const ctx = ui.board.getContext("2d");
let tree = null;
let metadata = { rules: "japanese", komi: 6.5, komiKnown: true, handicap: 0, blackName: "Black", whiteName: "White" };
let engine = null;
let latestHeat = [];
let latestOwnership = null;
let latestOwnershipNodeId = null;
let latestOwnershipSource = null;
let scoringHistory = null;
let historyDialogHandled = true;
let pendingHistoryForImport = false;
let pendingImportAutoStart = true;
let pendingScoreFromEndgame = false;
let pendingAgaFinalWhitePass = false;
let endgameOfferOpen = false;
// True only when this endgame prompt paused a running clock. A clock that the
// player had already paused manually must remain paused after choosing Resume.
let endgameClockWasRunning = false;
let endgamePromptNodeId = null;
const endgamePromptedNodes = new Set();
let showTerritory = false;
let editingBoard = false;
let boardEditMode = "cycle";
let areaSelectionMode = false;
let boardAreaSelection = null; // inclusive board-coordinate rectangle: {top,left,bottom,right}
let boardPointerGesture = null;
let moveRangeSelection = null; // inclusive move positions, including the starting position at move 0
let graphPointerGesture = null;
let busy = false;
let pendingModelDownloads = 0;
const modelDownloadQueue = createSerializedDownloadQueue({
  onPendingChange(count) {
    pendingModelDownloads = count;
    updateDownloadButtons();
  },
  onIdle() { hideModelDownloadProgress(); },
});
let searchGeneration = 0;
let autoAiPaused = false;
let autoScheduled = false;
let activeSearchAutomatic = false;
let activeSearchKind = null;
let gameClock = createGameClock({ mode: "off" });
let serviceWorkerReady = null;
let distractionFree = false;
const mobileDistractionExitGesture = createDistractionExitGesture({ minimumDistancePx: 42 });
const distractionZoomPointers = new Map();
let distractionPinchGesture = null;
let distractionPinchOccurred = false;
let distractionSingleTouchPan = null;
let distractionSingleTouchPanMoved = false;
let distractionFreeFitSize = 0;
let distractionFreeZoom = 1;
let distractionFreePanX = 0;
let distractionFreePanY = 0;
const MAX_DISTRACTION_FREE_ZOOM = 4;
let suppressNextMobileDragClick = false;
let mobileDragClickResetTimer = null;
let showCoordinates = false;
let realisticStoneOffsetsEnabled = safeLocalStorageGet("gobf-realistic-stone-offsets") === "true";
let stoneSoundsEnabled = safeLocalStorageGet("gobf-stone-sounds") === "true";
const stoneOffsetLayouts = new Map(); // One immutable layout per board size for this page session.
let stoneAudioContext = null;
let stoneAudioBuffer = null;
let stoneAudioStarts = null;
let stoneAudioLoadPromise = null;
let boardOrientation = normalizeBoardOrientation(safeLocalStorageGet("gobf-board-orientation"));
let passToastTimer = null;
let analysisSpoilerNoticeTimer = null;
const AI_PAUSED_BOARD_NOTICE = "AI is paused. Use Start AI or Resume AI to continue.";
const AI_RESUMED_BOARD_NOTICE = "AI resumed.";
const DISTRACTION_FREE_GUIDANCE_NOTICE = "Pinch the orange board to zoom; move both fingers together to pan. Press and hold either black margin beside the board to pass. Press Esc or swipe on the board to reveal Exit.";
function distractionFreeEntryNotice() {
  if (hasAssignedAiPlayer() && autoAiPaused) {
    return `${AI_PAUSED_BOARD_NOTICE} Pinch the orange board to zoom; press Esc or swipe on it to reveal Exit.`;
  }
  return DISTRACTION_FREE_GUIDANCE_NOTICE;
}
let passToastSwitchTimer = null;
const holdPassBindings = [];
const holdPassGate = createHoldPassGate();
let playMode = "computer";
let physicalController = null;
let pendingPhysicalSessionSetup = null;
let requestedPhotoWorkflow = "import";
let photoRecognitionReady = false;
let physicalReview = null;
let physicalReviewImage = null;
let physicalCompareMode = "new";
let physicalBlinkTimer = null;
let physicalPhotoEditorOpen = false;
let savedRecordPlayers = null;
let visibleSettingsProfile = null;
let engineSettingsColorOverride = null;
const ranks = ["20k","19k","18k","17k","16k","15k","14k","13k","12k","11k","10k","9k","8k","7k","6k","5k","4k","3k","2k","1k","1d","2d","3d","4d","5d","6d","7d","8d","9d"];
const clockPresets = {
  off: { mode: "off" },
  aga60: { mode: "fischer", mainMs: 60 * 60_000, incrementMs: 20_000 },
  aga20: { mode: "fischer", mainMs: 20 * 60_000, incrementMs: 15_000 },
  fischer10: { mode: "fischer", mainMs: 10 * 60_000, incrementMs: 20_000 },
  fischer30: { mode: "fischer", mainMs: 30 * 60_000, incrementMs: 10_000 },
  byo: { mode: "byoyomi", mainMs: 30 * 60_000, periodMs: 20_000, periods: 3 },
  canadian: { mode: "canadian", mainMs: 30 * 60_000, overtimeMs: 5 * 60_000, stones: 20 },
  sudden: { mode: "sudden", mainMs: 45 * 60_000 },
};
function selectedClockConfig() {
  const selected = ui.timeControl.value;
  if (selected !== "custom") return structuredClone(clockPresets[selected] || clockPresets.off);
  return buildCustomClockConfig({
    mode: ui.customClockMode.value,
    mainMinutes: ui.customMainMinutes.value,
    incrementSeconds: ui.customIncrementSeconds.value,
    periodSeconds: ui.customPeriodSeconds.value,
    periods: ui.customPeriods.value,
    canadianMinutes: ui.customCanadianMinutes.value,
    canadianStones: ui.customCanadianStones.value,
  });
}
function selectedClockLabel() {
  if (ui.timeControl.value !== "custom") return ui.timeControl.selectedOptions[0]?.textContent || "Untimed";
  const names = { fischer: "Custom Fischer", sudden: "Custom sudden death", byoyomi: "Custom Japanese byo-yomi", canadian: "Custom Canadian overtime" };
  return names[ui.customClockMode.value] || "Custom time control";
}
function syncCustomClockFields() {
  const mode = ui.customClockMode.value;
  ui.customIncrementWrap.hidden = mode !== "fischer";
  ui.customPeriodWrap.hidden = mode !== "byoyomi";
  ui.customPeriodsWrap.hidden = mode !== "byoyomi";
  ui.customCanadianTimeWrap.hidden = mode !== "canadian";
  ui.customCanadianStonesWrap.hidden = mode !== "canadian";
}
function setPlayMode(mode) {
  playMode = ["computer", "record", "play"].includes(mode) ? mode : "computer";
  for (const [id, value] of [["computerMode", "computer"], ["recordPhysical", "record"], ["playPhysical", "play"]]) {
    const button = $(id);
    button.setAttribute("aria-pressed", String(playMode === value));
    button.classList.toggle("primary", playMode === value);
  }
}

const modelCatalog = {
  b6c96: {
    label: "Small · B6/C96",
    bytes: 4_967_720,
    sha256: "48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb",
    modelFile: "model-b10c128.txt.gz", format: "katago-text-gzip", minModelVersion: 0,
    downloadFileName: "kata1-b6c96-s175395328-d26788732.txt.gz",
  },
  b10c128: {
    label: "Deeper · B10/C128",
    bytes: 14_466_254,
    sha256: "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4",
    modelFile: "model-b10c128.txt.gz", format: "katago-text-gzip", minModelVersion: 0,
    downloadFileName: "kata1-b10c128-s1141046784-d204142634.txt.gz",
  },
  humanSL: {
    label: "Human SL",
    bytes: 99_066_230,
    sha256: "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5",
    modelFile: "b18c384nbt-humanv0.bin.gz", format: "katago-binary-gzip", minModelVersion: 15,
    metaEncoderVersion: 1, kind: "humanSL", originalFileName: "b18c384nbt-humanv0.bin.gz",
  },
  tf3b11c768: {
    label: "TF3 · B11/C768",
    networkName: "kata1-tf3-b11c768-s12382M-d6533M",
    modelFile: "model-tf3-b11c768.bin.gz", format: "katago-binary-gzip", minModelVersion: 17,
    downloadFileName: "kata1-tf3-b11c768-s12382M-d6533M.bin.gz",
    rating: "14,634.2 Elo ±25.8 · 1,712 rating games · uploaded 2026-11-01",
    sizeEstimate: 250_000_000, maxBytes: 800_000_000, dynamicIntegrity: true,
    minDecompressedBytes: 200_000_000, maxDecompressedBytes: 600_000_000,
    architecture: "11-block NBT3 transformer · 768 channels · 70.44M parameters · model v17",
  },
  b18c384nbt: {
    label: "KataGo · B18/C384 NBT",
    networkName: "kata1-b18c384nbt-s9996604416-d4316597426",
    modelFile: "model-b18c384nbt.bin.gz", format: "katago-binary-gzip", minModelVersion: 14,
    downloadFileName: "kata1-b18c384nbt-s9996604416-d4316597426.bin.gz",
    rating: "Best-rated B18 network in the official network list · 13,627.4 Elo ±13.7",
    bytes: 97_898_094,
    sha256: "9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d",
    sizeEstimate: 125_000_000, maxBytes: 400_000_000, dynamicIntegrity: true,
    minDecompressedBytes: 100_000_000, maxDecompressedBytes: 650_000_000,
    architecture: "18-block nested-bottleneck convnet · 384 channels · model v14",
  },
  b20c256: {
    label: "KataGo · B20/C256",
    networkName: "kata1-b20c256x2-s5303129600-d1228401921",
    modelFile: "model-b20c256x2.bin.gz", format: "katago-binary-gzip", minModelVersion: 8,
    downloadFileName: "kata1-b20c256x2-s5303129600-d1228401921.bin.gz",
    rating: "Best-rated B20 network in the official network list",
    sizeEstimate: 110_000_000, maxBytes: 260_000_000, dynamicIntegrity: true,
    minDecompressedBytes: 70_000_000, maxDecompressedBytes: 300_000_000,
    architecture: "20-block residual convnet · 256 channels · model v8",
  },
  b28c512nbt: {
    label: "KataGo · B28/C512 NBT",
    networkName: "kata1-zhizi-b28c512nbt-muonfd2",
    modelFile: "model-b28c512nbt.bin.gz", format: "katago-binary-gzip", minModelVersion: 15,
    downloadFileName: "kata1-zhizi-b28c512nbt-muonfd2.bin.gz",
    rating: "Best-rated B28 network in the official network list",
    sizeEstimate: 310_000_000, maxBytes: 650_000_000, dynamicIntegrity: true,
    minDecompressedBytes: 240_000_000, maxDecompressedBytes: 650_000_000,
    architecture: "28-block nested-bottleneck convnet · 512 channels · model v15",
  },
  b40c768nbt: {
    label: "KataGo · B40/C768 NBT",
    networkName: "kata1-zhizi-b40c768nbt-s11272M-d5935M",
    modelFile: "model-b40c768nbt.bin.gz", format: "katago-binary-gzip", minModelVersion: 15,
    downloadFileName: "kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz",
    rating: "Best-rated B40 network in the official network list",
    sizeEstimate: 800_000_000, maxBytes: 1_500_000_000, dynamicIntegrity: true,
    minDecompressedBytes: 750_000_000, maxDecompressedBytes: 1_800_000_000,
    architecture: "40-block nested-bottleneck convnet · 768 channels · model v15 · very large",
  },
};
const MODEL_CACHE = "gobf-play-models-v1";
const CACHE_ROOT = new URL("./__model-cache__/", document.baseURI);
const MODEL_CACHE_KEY = id => new URL(`weights/${id}.gz`, CACHE_ROOT).href;
const ACTIVE_CONFIG_KEY = new URL("active.json", CACHE_ROOT).href;
const PROFILE_STORAGE_KEY = "gobf-play-engine-profiles-v1";
const PROFILE_SCHEMA_KEY = "gobf-play-engine-profiles-schema";
const PROFILE_SCHEMA_VERSION = "seat-specific-engine-profiles-v1";
const KATAGO_DEFAULT_VISITS = 500;
const ACTIVE_MODEL_STORAGE_KEY = "gobf-play-active-standard-model-v1";
const IMPORTED_NETWORKS_STORAGE_KEY = "gobf-play-imported-networks-v1";
const downloadControllers = new Map();
const ANALYSIS_NETWORK_STORAGE_KEY = "gobf-play-analysis-network-v1";
const ANALYSIS_VISITS_STORAGE_KEY = "gobf-play-analysis-visits-v1";
const ENGINE_BACKEND_STORAGE_KEY = "gobf-play-engine-backend-v1";
const defaultProfiles = {
  "katago-b6c96": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  "katago-b10c128": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  "katago-tf3b11c768": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  "katago-b18c384nbt": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  "katago-b20c256": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  "katago-b28c512nbt": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  "katago-b40c768nbt": { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 },
  // One visit is the raw Human SL policy imitation setting. Higher visit budgets
  // activate native dual-evaluator Human-SL-guided KataGo search for added strength.
  humanSL: { visits: HUMAN_SL_DEFAULT_VISITS, timeMs: 12000, threads: 8, rank: "5k", era: "modern" },
};
let profiles = loadProfiles();

function safeLocalStorageGet(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function safeLocalStorageSet(key, value) {
  try { localStorage.setItem(key, value); } catch { /* Private-mode storage can be unavailable. */ }
}
function loadImportedNetworkMetadata() {
  try {
    const saved = JSON.parse(safeLocalStorageGet(IMPORTED_NETWORKS_STORAGE_KEY) || "[]");
    if (!Array.isArray(saved)) return [];
    const accepted = [];
    for (const item of saved) {
      if (!item || !/^import-[a-f0-9]{24}$/i.test(String(item.id || "")) ||
          !["katago", "humanSL"].includes(item.kind) ||
          !["katago-binary-gzip", "katago-text-gzip"].includes(item.format) ||
          !/^[a-f0-9]{64}$/i.test(String(item.sha256 || ""))) continue;
      const meta = {
        ...item,
        label: String(item.label || item.networkName || item.id).slice(0, 100),
        modelFile: `${item.id}${item.format === "katago-binary-gzip" ? ".bin.gz" : ".txt.gz"}`,
        originalFileName: safeOriginalNetworkFilename(item.originalFileName),
        imported: true,
      };
      modelCatalog[meta.id] = meta;
      registerCustomPlayer({ id: meta.id, label: meta.label, kind: meta.kind, humanModelId: meta.kind === "humanSL" ? meta.id : null });
      const base = meta.kind === "humanSL" ? {} : { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 };
      defaultProfiles[meta.kind === "humanSL" ? meta.id : `katago-${meta.id}`] = meta.kind === "humanSL"
        ? { visits: HUMAN_SL_DEFAULT_VISITS, timeMs: 12000, threads: 8, rank: "5k", era: "modern" }
        : base;
      const profileId = meta.kind === "humanSL" ? meta.id : `katago-${meta.id}`;
      for (const color of ["B", "W"]) {
        const key = `${color}:${profileId}`;
        if (!profiles[key]) profiles[key] = { ...defaultProfiles[profileId] };
      }
      accepted.push(meta);
    }
    saveProfiles();
    return accepted;
  } catch { return []; }
}
const importedNetworkMetadata = loadImportedNetworkMetadata();
showCoordinates = safeLocalStorageGet("gobf-board-coordinates") === "true";
ui.toggleCoordinates.setAttribute("aria-pressed", String(showCoordinates));
ui.toggleCoordinates.classList.toggle("primary", showCoordinates);
ui.analysisVisits.value = String(normalizeAnalysisVisits(safeLocalStorageGet(ANALYSIS_VISITS_STORAGE_KEY) || ui.analysisVisits.value));
function loadProfiles() {
  try {
    const saved = JSON.parse(safeLocalStorageGet(PROFILE_STORAGE_KEY) || "{}");
    const legacyKataGo = saved.katago || {};
    const loaded = {
      // Keep network-wide profiles for the separate Analysis controls and as
      // migration sources. Player move settings are copied into independent
      // B:/W: seat profiles below.
      "katago-b6c96": { ...defaultProfiles["katago-b6c96"], ...legacyKataGo, ...(saved["katago-b6c96"] || {}) },
      "katago-b10c128": { ...defaultProfiles["katago-b10c128"], ...(saved["katago-b10c128"] || {}) },
      "katago-tf3b11c768": { ...defaultProfiles["katago-tf3b11c768"], ...(saved["katago-tf3b11c768"] || {}) },
      humanSL: { ...defaultProfiles.humanSL, ...(saved.humanSL || {}) },
    };
    for (const color of ["B", "W"]) for (const profileId of Object.keys(defaultProfiles)) {
      const key = `${color}:${profileId}`;
      const source = saved[key] || saved[profileId] || loaded[profileId] || defaultProfiles[profileId];
      loaded[key] = { ...defaultProfiles[profileId], ...(source || {}) };
    }
    // Imported network IDs are discovered immediately after this function is
    // called. Preserve their already-saved Analysis and seat-specific profiles
    // instead of dropping them during the built-in-profile reconstruction.
    for (const [key, profile] of Object.entries(saved)) {
      if (/^(?:katago-import-[a-f0-9]{24}|[BW]:(?:katago-)?import-[a-f0-9]{24})$/i.test(key) &&
          profile && typeof profile === "object" && !Array.isArray(profile)) {
        loaded[key] = { ...profile };
      }
    }
    const previousSchema = safeLocalStorageGet(PROFILE_SCHEMA_KEY);
    if (previousSchema !== PROFILE_SCHEMA_VERSION) {
      // Migrate values that match former defaults while preserving custom player settings.
      for (const profile of Object.values(loaded)) if (Number(profile.threads) === 2) profile.threads = 8;
      if (previousSchema === "threads-8-human-sl-policy-defaults-v1" && Number(loaded.humanSL.visits) === 64) loaded.humanSL.visits = HUMAN_SL_DEFAULT_VISITS;
      if (previousSchema === "human-sl-guided-visits-v3-tf3") {
        for (const id of ["katago-b6c96", "katago-b10c128", "katago-tf3b11c768", "katago-b18c384nbt", "katago-b20c256", "katago-b28c512nbt", "katago-b40c768nbt"]) {
          if (Number(loaded[id].visits) === 250) loaded[id].visits = KATAGO_DEFAULT_VISITS;
        }
      }
      if (previousSchema === "threads-8-human-sl-policy-defaults-v1" && Number(loaded.humanSL.timeMs) === 8000) loaded.humanSL.timeMs = 12000;
      safeLocalStorageSet(PROFILE_SCHEMA_KEY, PROFILE_SCHEMA_VERSION);
      safeLocalStorageSet(PROFILE_STORAGE_KEY, JSON.stringify(loaded));
    }
    return loaded;
  } catch {
    return structuredClone(defaultProfiles);
  }
}
function saveProfiles() { safeLocalStorageSet(PROFILE_STORAGE_KEY, JSON.stringify(profiles)); safeLocalStorageSet(PROFILE_SCHEMA_KEY, PROFILE_SCHEMA_VERSION); }
for (const rank of ranks) {
  const option = document.createElement("option");
  option.value = rank;
  option.textContent = rank;
  if (rank === "5k") option.selected = true;
  ui.humanRank.append(option);
}

function hideBoardPassToast() {
  if (passToastTimer !== null) clearTimeout(passToastTimer);
  if (passToastSwitchTimer !== null) clearTimeout(passToastSwitchTimer);
  passToastTimer = null; passToastSwitchTimer = null;
  if (ui.boardPassToast) ui.boardPassToast.hidden = true;
}
function showBoardNotice(message, durationMs = 4200) {
  if (passToastTimer !== null) clearTimeout(passToastTimer);
  if (passToastSwitchTimer !== null) clearTimeout(passToastSwitchTimer);
  passToastTimer = null; passToastSwitchTimer = null;
  ui.boardPassToastText.textContent = String(message);
  ui.boardPassToast.hidden = false;
  passToastTimer = setTimeout(hideBoardPassToast, durationMs);
}
function showBoardPassToast(color, consecutivePasses = 1) {
  const plan = passToastPlan(color, consecutivePasses);
  if (passToastTimer !== null) clearTimeout(passToastTimer);
  if (passToastSwitchTimer !== null) clearTimeout(passToastSwitchTimer);
  ui.boardPassToastText.textContent = plan.message;
  ui.boardPassToast.hidden = false;
  if (plan.followup) {
    passToastSwitchTimer = setTimeout(() => {
      ui.boardPassToastText.textContent = plan.followup;
      passToastSwitchTimer = null;
    }, plan.followupAfterMs);
  }
  passToastTimer = setTimeout(hideBoardPassToast, plan.durationMs);
}
function canHoldToPass() {
  const node = current();
  if (!distractionFree || !node || busy || editingBoard || endgameOfferOpen ||
      node.agaGameFinalized || player(node.nextColor) !== "human") return false;
  if ((metadata.rules === "aga-territory" || metadata.rules === "aga-area") &&
      endgameOfferState(tree, metadata.rules).agaDisputeFinal) return false;
  return true;
}
function holdMarginAction() {
  // The black side gutters are dedicated to passing. AI pause/resume stays
  // on the separate Start/Pause AI control.
  return canHoldToPass() ? "pass" : null;
}
function syncHoldPassControls() {
  const action = holdMarginAction();
  const color = current()?.nextColor === "B" ? "Black" : "White";
  const heading = ui.holdPassCenter?.querySelector("strong");
  if (heading && action) heading.textContent = "Hold to Pass";
  for (const handle of [ui.holdPassLeft, ui.holdPassRight]) {
    if (!handle) continue;
    handle.disabled = action === null;
    const label = action === "pass"
      ? `Hold for 1.1 seconds to pass as ${color}`
      : "Hold action is unavailable in the current position";
    handle.setAttribute("aria-label", label);
    if (action === null) {
      const binding = holdPassBindings.find(item => item.handle === handle);
      binding?.cancel();
    }
  }
}
function suppressHoldPassContextMenu(event) {
  // Android Chrome can dispatch a long-press contextmenu from the document
  // even when the hold control itself prevents the bubbling event.
  if (!distractionFree || !event.target?.closest?.(".hold-pass-handle")) return;
  event.preventDefault();
  event.stopPropagation();
}
document.addEventListener("contextmenu", suppressHoldPassContextMenu, true);

function bindHoldPassHandle(handle) {
  if (!handle) return { handle, cancel() {} };
  let frame = 0, pointerId = null, keyActive = false;
  const gesture = createHoldPassGesture({
    durationMs: 1100,
    onProgress(fraction) {
      ui.holdPassCenterFill.style.width = `${Math.round(fraction * 100)}%`;
      ui.holdPassCenter.setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
      // The progress indicator is the fixed, viewport-centered overlay rather
      // than a fill attached to either gutter hit target.
    },
    onComplete() {
      // Keep this gutter locked until pointerup/keyup, so a held finger cannot
      // trigger a second action through the opposite gutter.
      ui.holdPassCenterFill.style.width = "100%";
      if (holdMarginAction() !== "pass" || !canHoldToPass()) return;
      const color = current().nextColor;
      play(color, null, "Human");
    },
  });
  const cancel = () => {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    const capturedPointer = pointerId;
    pointerId = null; keyActive = false;
    holdPassGate.release(handle);
    gesture.cancel();
    ui.holdPassCenter.hidden = true;
    ui.holdPassCenterFill.style.width = "0%";
    try {
      if (capturedPointer !== null && handle.hasPointerCapture?.(capturedPointer))
        handle.releasePointerCapture(capturedPointer);
    } catch {}
  };
  const animate = now => {
    frame = 0;
    if (!gesture.active) return;
    gesture.update(now);
    if (gesture.active) frame = requestAnimationFrame(animate);
  };
  const begin = (event, source) => {
    // Both side gutters are available, but only one hold gesture may own the
    // action. Keep the lock through completion until release, so a second
    // finger cannot trigger another action before the first finger is lifted.
    const action = holdMarginAction();
    if (!action || source === "pointer" && event.button !== 0) return;
    if (!holdPassGate.acquire(handle)) return;
    event?.preventDefault?.();
    if (source === "pointer") {
      pointerId = event.pointerId;
      try { handle.setPointerCapture?.(pointerId); } catch {}
    } else keyActive = true;
    gesture.start(performance.now());
    const heading = ui.holdPassCenter.querySelector("strong");
    if (heading) heading.textContent = "Hold to Pass";
    ui.holdPassCenter.hidden = false;
    ui.holdPassCenterFill.style.width = "0%";
    frame = requestAnimationFrame(animate);
  };
  handle.addEventListener("pointerdown", event => begin(event, "pointer"));
  handle.addEventListener("pointerup", cancel);
  handle.addEventListener("pointercancel", cancel);
  handle.addEventListener("lostpointercapture", cancel);
  handle.addEventListener("contextmenu", event => event.preventDefault());
  handle.addEventListener("click", event => event.preventDefault());
  handle.addEventListener("keydown", event => {
    if (![" ", "Enter"].includes(event.key) || event.repeat || keyActive) return;
    begin(event, "keyboard");
  });
  handle.addEventListener("keyup", event => {
    if ([" ", "Enter"].includes(event.key)) cancel();
  });
  handle.addEventListener("blur", cancel);
  return { handle, cancel };
}
function cancelAllHoldPasses() { for (const binding of holdPassBindings) binding.cancel(); }

function current() { return tree ? getGameTreeNode(tree) : null; }
function setStatus(message, type = "") {
  ui.status.textContent = message;
  ui.status.className = `status ${type}`;
  // Keep the compact physical-session panel in sync with the main status,
  // particularly while KataGo/Human SL is thinking or announcing a move.
  if (physicalController?.active && ui.physicalSessionStatus) ui.physicalSessionStatus.textContent = message;
}
function currentOwnership() {
  return Boolean(tree && latestOwnership && latestOwnershipNodeId === tree.currentId && latestOwnership.length === tree.boardSize * tree.boardSize);
}
function syncPhysicalPlayerControls() {
  const active = Boolean(physicalController?.active);
  const mode = active ? physicalController.mode : null;
  const physicalColor = mode === "play" ? ui.physicalColor.value : null;
  for (const color of ["B", "W"]) {
    const selector = color === "B" ? ui.blackPlayer : ui.whitePlayer;
    const locked = mode === "record" || (mode === "play" && color === physicalColor);
    selector.disabled = busy || locked;
    const humanOption = selector.querySelector('option[value="human"]');
    if (humanOption) humanOption.disabled = mode === "play" && color !== physicalColor;
  }
}
function clearOwnership() {
  latestOwnership = null; latestOwnershipNodeId = null; latestOwnershipSource = null; showTerritory = false;
  updateTerritoryUI();
}
function updateTerritoryUI() {
  const hasMap = currentOwnership();
  ui.territoryEstimate.disabled = busy || editingBoard || !tree;
  ui.score.disabled = busy || editingBoard || !tree || endgameOfferOpen;
  ui.territoryEstimate.textContent = hasMap ? (showTerritory ? "Hide territory map" : "Show territory map") : "Estimate territory ownership";
  const sourceLabel = latestOwnershipSource === "direct-neural"
    ? "direct neural ownership head"
    : "tree-averaged search ownership";
  ui.territoryNote.textContent = hasMap
    ? `Showing KataGo ${sourceLabel}: white circles indicate White ownership; black circles indicate Black ownership. Stronger, more opaque circles mean higher ownership confidence. Orange rings mark stones with strong opposing ownership; they are warnings for review, not automatic dead-stone rulings. Estimate score applies the rules-aware, conservative whole-group tally.`
    : "Runs a local KataGo search. If its search snapshot omits ownership, the same network's direct neural ownership head is evaluated automatically. White ownership is positive; Black ownership is negative. White/black dots show the predicted owner, and stronger opacity indicates greater confidence.";
}
function syncEditControls() {
  ui.editBoard.disabled = busy || !tree;
  ui.editBoard.setAttribute("aria-pressed", String(editingBoard));
  ui.editBoard.setAttribute("aria-expanded", String(editingBoard));
  ui.editTools.hidden = !editingBoard;
  ui.editNextPlayer.disabled = busy || !editingBoard;
  if (tree) ui.editNextPlayer.value = current().nextColor;
  ui.board.classList.toggle("is-editing", editingBoard);
  ui.board.classList.toggle("area-selecting", areaSelectionMode);
  ui.board.setAttribute("aria-label", editingBoard
    ? "Go board editor; click an intersection to apply the selected stone edit"
    : "Go board; click an intersection to play");
  if (!editingBoard) ui.editBoardIcon.textContent = "✎";
  else ui.editBoardIcon.textContent = "✓";
  for (const [id, mode] of [["editCycle","cycle"],["addWhite","white"],["addBlack","black"],["deleteStone","delete"]]) {
    $(id).setAttribute("aria-pressed", String(editingBoard && boardEditMode === mode));
    $(id).disabled = busy || !editingBoard;
  }
  ui.pass.disabled = busy || editingBoard || endgameOfferOpen || !tree || isAiPlayer(player(current().nextColor));
  ui.board.setAttribute("aria-label", editingBoard
    ? "Go board edit mode; click an intersection to cycle or apply the selected stone tool"
    : "Go board; click an empty intersection to play");
  ui.selectArea.disabled = busy || editingBoard || !tree;
  ui.analyzeArea.disabled = busy || editingBoard || !tree;
  ui.selectArea.textContent = areaSelectionMode ? "Cancel area" : "Select area";
  ui.selectArea.setAttribute("aria-pressed", String(areaSelectionMode));
  ui.areaSelectionHelp.hidden = !areaSelectionMode;
  updateTerritoryUI(); syncHoldPassControls(); syncBoardOrientationControl();
}
function syncBoardOrientationControl() {
  const label = BOARD_ORIENTATION_LABELS[boardOrientation];
  ui.rotateBoard.disabled = !tree;
  ui.rotateBoard.textContent = `Rotate / flip · ${boardOrientation + 1}/${BOARD_ORIENTATION_LABELS.length}`;
  ui.rotateBoard.title = `Change board viewpoint · ${label} · ${boardOrientation + 1} of ${BOARD_ORIENTATION_LABELS.length}`;
  ui.rotateBoard.setAttribute("aria-label", `Change board viewpoint; current orientation ${label}, ${boardOrientation + 1} of ${BOARD_ORIENTATION_LABELS.length}`);
  ui.rotateBoard.dataset.orientation = String(boardOrientation);
}
function setBusy(value) {
  busy = Boolean(value);
  if (!busy) activeSearchKind = null;
  if (busy && autoAiPaused && hasAssignedAiPlayer() &&
      ["analysis-last", "analysis-area", "analysis-all", "ownership"].includes(activeSearchKind)) {
    showBoardNotice(AI_PAUSED_BOARD_NOTICE);
  }
  syncPhysicalCaptureControl();
  ui.stop.disabled = !busy || activeSearchKind !== "ai";
  ui.analysisStop.disabled = !busy || !["analysis-last", "analysis-area", "analysis-all", "ownership"].includes(activeSearchKind);
  for (const id of ["analyze","analyzeLast","analyzeArea","selectArea","engineMove","newGame","importSgf","cancelMoveRange"]) if ($(id)) $(id).disabled = busy;
  ui.analysisVisits.disabled = busy;
  updateDownloadButtons();
  const hasSettingsProfile = Boolean(tree && settingProfile());
  for (const id of ["boardSize","rules","komi","handicap","firstToMove","timeControl","blackName","whiteName"]) {
    const element = $(id);
    if (element) element.disabled = busy;
  }
  syncPhysicalPlayerControls();
  for (const id of ["strength","visits","timeMs","threads","humanRank","humanEra"]) {
    const element = $(id);
    if (element) element.disabled = busy || !hasSettingsProfile;
  }
  ui.engineBackend.disabled = busy;
  ui.analysisEngine.disabled = busy;
  ui.showRecommendedMoves.disabled = busy;
  ui.undo.disabled = busy || !tree || current().parentId === null;
  ui.redo.disabled = busy || !tree || current().children.length === 0;
  ui.pass.disabled = busy || editingBoard || endgameOfferOpen || !tree || isAiPlayer(player(current().nextColor));
  ui.analyze.disabled = busy || editingBoard || !tree;
  ui.analyzeLast.disabled = busy || editingBoard || !tree;
  ui.engineMove.disabled = busy || editingBoard || !tree;
  updateTerritoryUI(); syncEditControls(); syncAutoPlayControl(); syncHoldPassControls();
  updateAnalysisRangeControls();
  updateVariationTree();
}
function geometry() {
  const n = tree.boardSize, size = ui.board.width;
  const pad = boardCanvasPadding(size, { showCoordinates, boardSize: n });
  const step = (size - 2 * pad) / (n - 1);
  return { n, size, pad, step };
}

function syncStoneRealismControls() {
  ui.toggleStoneSounds.textContent = stoneSoundsEnabled ? "Sound · On" : "Sound · Off";
  ui.toggleStoneSounds.setAttribute("aria-pressed", String(stoneSoundsEnabled));
  ui.toggleStoneSounds.classList.toggle("primary", stoneSoundsEnabled);
  ui.toggleStoneSounds.title = stoneSoundsEnabled
    ? "Stone placement sounds are on. Click to turn them off."
    : "Turn on the CC0 Go-stone placement click sound.";
  ui.toggleStoneOffsets.textContent = realisticStoneOffsetsEnabled ? "Realistic offsets · On" : "Realistic offsets · Off";
  ui.toggleStoneOffsets.setAttribute("aria-pressed", String(realisticStoneOffsetsEnabled));
  ui.toggleStoneOffsets.classList.toggle("primary", realisticStoneOffsetsEnabled);
  ui.toggleStoneOffsets.title = realisticStoneOffsetsEnabled
    ? "Realistic stone offsets are on: fixed collision-safe jitter, 95% stone diameter. Click to turn them off."
    : "Add realistic stone offsets: fixed jitter up to 7.5% of stone diameter, with guaranteed room for every future intersection.";
}
function stoneOffsetLayoutForBoardSize(boardSize) {
  const n = Number(boardSize);
  if (!stoneOffsetLayouts.has(n)) stoneOffsetLayouts.set(n, createStoneOffsetLayout(n));
  return stoneOffsetLayouts.get(n);
}
/** The layout is created for every intersection before any stone is played. It never changes during this page session. */
function boardIntersectionPosition(row, col, boardSize, pad, step) {
  let gridRow = row, gridCol = col;
  if (realisticStoneOffsetsEnabled) {
    const offset = stoneOffsetLayoutForBoardSize(boardSize)[row][col];
    gridRow += offset.y;
    gridCol += offset.x;
  }
  const [displayRow, displayCol] = transformBoardPoint(gridRow, gridCol, boardSize, boardOrientation);
  return [pad + displayCol * step, pad + displayRow * step];
}
function ensureStoneSoundReady() {
  if (!stoneSoundsEnabled) return Promise.resolve(false);
  // Resume synchronously on the placement/toggle gesture, even when a fetch
  // started earlier during page initialization and is still pending.
  if (stoneAudioContext?.state === "suspended") void stoneAudioContext.resume().catch(() => {});
  if (stoneAudioBuffer && stoneAudioStarts?.length > STONE_SOUND_SLOT_INDEX) return Promise.resolve(true);
  if (stoneAudioLoadPromise) return stoneAudioLoadPromise;
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (typeof AudioContextClass !== "function") return Promise.resolve(false);
  try {
    stoneAudioContext ||= new AudioContextClass();
    if (stoneAudioContext.state === "suspended") void stoneAudioContext.resume().catch(() => {});
  } catch { return Promise.resolve(false); }
  stoneAudioLoadPromise = fetch(new URL("./audio/stone-placement-sprite.mp3", import.meta.url))
    .then(response => {
      if (!response.ok) throw new Error(`Stone sound asset returned HTTP ${response.status}.`);
      return response.arrayBuffer();
    })
    .then(bytes => stoneAudioContext.decodeAudioData(bytes))
    .then(buffer => {
      const starts = findStoneSoundSlots(buffer);
      if (starts.length <= STONE_SOUND_SLOT_INDEX)
        throw new Error("The selected fifth Go-stone placement slot was not found in the audio sprite.");
      stoneAudioBuffer = buffer;
      stoneAudioStarts = starts;
      return true;
    })
    .catch(() => { stoneAudioLoadPromise = null; return false; });
  return stoneAudioLoadPromise;
}
function playLoadedStoneSound() {
  if (!stoneSoundsEnabled || !stoneAudioContext || !stoneAudioBuffer || !stoneAudioStarts) return;
  const play = () => {
    if (stoneSoundsEnabled && stoneAudioContext?.state === "running")
      playStoneSoundSlot(stoneAudioContext, stoneAudioBuffer, stoneAudioStarts, STONE_SOUND_SLOT_INDEX);
  };
  if (stoneAudioContext.state === "suspended") void stoneAudioContext.resume().then(play).catch(() => {});
  else play();
}
function playStonePlacementSound() {
  if (!stoneSoundsEnabled) return;
  const ready = ensureStoneSoundReady();
  if (stoneAudioBuffer && stoneAudioStarts) playLoadedStoneSound();
  else void ready.then(loaded => { if (loaded && stoneSoundsEnabled) playLoadedStoneSound(); });
}

function starCoords(n) {
  const c = n === 9 ? [2,4,6] : n === 13 ? [3,6,9] : [3,9,15];
  if (n === 9) return c.flatMap(r => c.map(col => [r,col]));
  if (n === 13) return [[3,3],[3,9],[9,3],[9,9],[6,6]];
  return [[3,3],[3,9],[3,15],[9,3],[9,9],[9,15],[15,3],[15,9],[15,15]];
}
function drawBoard() {
  if (!tree) return;
  if (distractionFree) {
    const stage = ui.boardStage.getBoundingClientRect();
    // The pass handles are real side gutters (grid columns), not overlays.
    // Exclude their measured widths before sizing the square orange canvas.
    const leftPassGutter = ui.holdPassLeft.getBoundingClientRect().width;
    const rightPassGutter = ui.holdPassRight.getBoundingClientRect().width;
    const availableWidth = Math.max(0, stage.width - leftPassGutter - rightPassGutter);
    const squareSize = distractionFreeCanvasSize(availableWidth, stage.height);
    distractionFreeFitSize = squareSize;
    applyDistractionFreeBoardView();
  } else {
    distractionFreeFitSize = 0;
    ui.board.style.removeProperty("--df-board-size");
    ui.boardViewport.style.removeProperty("--df-pan-x");
    ui.boardViewport.style.removeProperty("--df-pan-y");
  }
  const { n, size, pad, step } = geometry(), node = current();
  stoneOffsetLayoutForBoardSize(n); // Reserve a collision-safe center for every intersection, including all future moves.
  const renderedBoardWidth = ui.board.getBoundingClientRect().width;
  if (renderedBoardWidth > 0) ui.boardStage.style.setProperty("--board-cell-size", `${step * renderedBoardWidth / size}px`);
  ctx.clearRect(0, 0, size, size);
  const grad = ctx.createLinearGradient(0, 0, size, size);
  grad.addColorStop(0, "#e8c58a"); grad.addColorStop(1, "#c99c5d");
  ctx.fillStyle = grad; ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = "#604a2f"; ctx.lineWidth = Math.max(1.4, size / 650);
  for (let i = 0; i < n; i++) {
    const p = pad + i * step;
    ctx.beginPath(); ctx.moveTo(pad, p); ctx.lineTo(size - pad, p); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(p, pad); ctx.lineTo(p, size - pad); ctx.stroke();
  }
  for (const [r, c] of starCoords(n)) {
    ctx.beginPath(); ctx.arc(pad + c * step, pad + r * step, Math.max(3, size / 145), 0, Math.PI * 2); ctx.fillStyle = "#604a2f"; ctx.fill();
  }
  if (showCoordinates) {
    const scale = renderedBoardWidth > 0 ? renderedBoardWidth / size : 1;
    const fontSize = Math.max(8, (11 * coordinateLabelScale(n)) / Math.max(0.2, scale));
    ctx.save();
    ctx.fillStyle = "rgba(52,63,48,.92)";
    ctx.font = `700 ${fontSize}px system-ui,sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const columns = "ABCDEFGHJKLMNOPQRST";
    const drawCoordinateLabel = (row, col, label, normalRow, normalCol) => {
      const [displayRow, displayCol] = transformBoardPoint(row, col, n, boardOrientation);
      const [edgeRow, edgeCol] = transformBoardVector(normalRow, normalCol, boardOrientation);
      let x = pad + displayCol * step, y = pad + displayRow * step;
      if (edgeRow < 0) y = pad * 0.43;
      else if (edgeRow > 0) y = size - pad * 0.43;
      else if (edgeCol < 0) x = pad * 0.43;
      else if (edgeCol > 0) x = size - pad * 0.43;
      ctx.fillText(label, x, y);
    };
    for (let c = 0; c < n; c++) {
      drawCoordinateLabel(0, c, columns[c], -1, 0);
      drawCoordinateLabel(n - 1, c, columns[c], 1, 0);
    }
    for (let r = 0; r < n; r++) {
      const label = String(n - r);
      drawCoordinateLabel(r, 0, label, 0, -1);
      drawCoordinateLabel(r, n - 1, label, 0, 1);
    }
    ctx.restore();
  }
  if (showTerritory && currentOwnership()) {
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      // Empty-point ownership is drawn as a compact black/white marker. The
      // opacity tracks |ownership|, while a contrasting outline keeps both
      // colors legible on the wood and over grid lines. Stones are handled below.
      if (node.board[r][c] !== ".") continue;
      const owner = Number(latestOwnership[r * n + c]);
      const magnitude = Math.min(1, Math.abs(owner));
      if (!Number.isFinite(magnitude) || magnitude < 0.12) continue;
      const [displayRow, displayCol] = transformBoardPoint(r, c, n, boardOrientation);
      const x = pad + displayCol * step, y = pad + displayRow * step;
      // Keep even low-confidence ownership clearly visible; strong estimates
      // approach opaque white/black while remaining smaller than a stone.
      const alpha = 0.38 + 0.57 * magnitude;
      const radius = step * (0.25 + 0.055 * magnitude);
      const whiteOwned = owner > 0;
      ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = whiteOwned ? `rgba(255,255,255,${alpha})` : `rgba(5,7,6,${alpha})`;
      ctx.fill();
      ctx.strokeStyle = whiteOwned ? "rgba(38,43,38,.88)" : "rgba(255,255,255,.9)";
      ctx.lineWidth = Math.max(1.5, step * 0.027);
      ctx.stroke();
    }
  }
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const stone = node.board[r][c]; if (stone === ".") continue;
    const [x, y] = boardIntersectionPosition(r, c, n, pad, step);
    const rad = stoneRadiusForCell(step, { realisticOffsets: realisticStoneOffsetsEnabled });
    const gradient = ctx.createRadialGradient(x - rad * 0.3, y - rad * 0.35, rad * 0.08, x, y, rad);
    if (stone === "X") { gradient.addColorStop(0, "#555"); gradient.addColorStop(0.35, "#202020"); gradient.addColorStop(1, "#050505"); }
    else { gradient.addColorStop(0, "#fff"); gradient.addColorStop(0.75, "#eee"); gradient.addColorStop(1, "#aaa"); }
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fillStyle = gradient; ctx.fill();
    ctx.strokeStyle = stone === "X" ? "#111" : "#777"; ctx.lineWidth = 1; ctx.stroke();
    if (showTerritory && currentOwnership()) {
      const owner = latestOwnership[r * n + c];
      const opposed = stone === "X" ? owner >= 0.7 : owner <= -0.7;
      if (opposed) {
        ctx.beginPath(); ctx.arc(x, y, rad * 1.11, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(196,75,38,.95)"; ctx.lineWidth = Math.max(2, step * 0.045); ctx.stroke();
      }
    }
  }
  const path = gameTreePath(tree), last = path.at(-1);
  if (last?.move) {
    const [r, c] = last.move;
    const [x, y] = boardIntersectionPosition(r, c, n, pad, step);
    ctx.strokeStyle = last.color === "B" ? "#eee" : "#111"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x, y, step * 0.14, 0, Math.PI * 2); ctx.stroke();
  }
  if (ui.showRecommendedMoves.checked && latestHeat.length) {
    const showDetails = ui.showHeatmap.checked;
    const humanPolicy = latestHeat[0]?.kind === "policy";
    for (const item of latestHeat) {
      const [x, y] = boardIntersectionPosition(item.row, item.col, n, pad, step);
      const radius = step * (0.39 + 0.06 * Math.max(0, Math.min(1, item.weight)));
      ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = humanPolicy
        ? `rgba(238,248,255,${0.78 + 0.16 * item.weight})`
        : item.fillColor;
      ctx.fill();
      ctx.strokeStyle = humanPolicy ? "rgba(30,95,170,.98)" : item.strokeColor;
      ctx.lineWidth = Math.max(1.7, step * 0.04); ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      if (showDetails && humanPolicy) {
        ctx.fillStyle = "#17221b";
        ctx.font = `700 ${Math.max(8, Math.min(13, step * 0.25))}px ui-monospace,monospace`;
        ctx.fillText(item.percentLabel, x, y);
      } else if (showDetails) {
        const fontSize = Math.max(6, Math.min(10, step * 0.17));
        const line = fontSize * 0.96;
        ctx.fillStyle = item.textColor;
        ctx.font = `800 ${fontSize}px ui-monospace,monospace`;
        ctx.fillText(item.visitLabel, x, y - line);
        ctx.font = `800 ${Math.max(6, fontSize * 0.98)}px ui-monospace,monospace`;
        ctx.fillText(item.pointLossLabel, x, y);
        ctx.font = `700 ${Math.max(6, fontSize * 0.92)}px ui-monospace,monospace`;
        ctx.fillText(item.percentLabel, x, y + line);
      }
    }
  }
  if (areaSelectionMode && boardAreaSelection) {
    const { top, left, bottom, right } = transformBoardRectangle(boardAreaSelection, n, boardOrientation);
    const x = pad + (left - 0.5) * step, y = pad + (top - 0.5) * step;
    const width = (right - left + 1) * step, height = (bottom - top + 1) * step;
    ctx.save();
    ctx.fillStyle = "rgba(210,24,34,.10)"; ctx.fillRect(x, y, width, height);
    ctx.strokeStyle = "rgba(255,255,255,.96)"; ctx.lineWidth = Math.max(9, size / 95); ctx.strokeRect(x, y, width, height);
    ctx.strokeStyle = "#c51f2b"; ctx.lineWidth = Math.max(5, size / 150); ctx.strokeRect(x, y, width, height);
    ctx.restore();
  }
  ui.positionTitle.textContent = `${n} × ${n} · ${node.nextColor === "B" ? "Black" : "White"} to play`;
  ui.moveCounter.textContent = `Move ${path.length}${node.consecutivePasses >= 2 ? " · two passes" : ""}`;
  const nextProfile = settingsDisplayKey();
  if (nextProfile !== visibleSettingsProfile) loadSettingsProfile();
  updateVariationTree(); updateCaptures(); drawWinrateGraph(); updateAnalysisRangeControls(); updateClockUI();
  ui.undo.disabled = busy || current().parentId === null;
  ui.redo.disabled = busy || current().children.length === 0;
  ui.pass.disabled = busy || editingBoard || endgameOfferOpen || isAiPlayer(player(current().nextColor));
  updateTerritoryUI(); syncEditControls(); syncHoldPassControls();
}
function updateCaptures() {
  if (!tree) return;
  let whiteCaptured = 0, blackCaptured = 0;
  for (const node of gameTreePath(tree)) {
    const count = Number(node.captures || 0);
    if (node.color === "B") whiteCaptured += count;
    if (node.color === "W") blackCaptured += count;
  }
  ui.captures.textContent = `Captured · White stones: ${whiteCaptured} · Black stones: ${blackCaptured}`;
}
function updateVariationTree() {
  if (!tree) return;
  const layout = layoutMoveTree(tree, { xGap: 27.5, yGap: 26.5, margin: 18, yMargin: 41.75, minHeight: 83.5 });
  const canvas = document.createElement("div");
  canvas.className = "tree-canvas";
  canvas.style.width = `${layout.width}px`;
  canvas.style.height = `${layout.height}px`;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "tree-connections");
  svg.setAttribute("viewBox", `0 0 ${layout.width} ${layout.height}`);
  svg.setAttribute("width", String(layout.width));
  svg.setAttribute("height", String(layout.height));
  svg.setAttribute("aria-hidden", "true");
  for (const edge of layout.edges) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    if (edge.branch) {
      const midX = (edge.from.x + edge.to.x) / 2;
      path.setAttribute("d", `M ${edge.from.x} ${edge.from.y} L ${midX} ${edge.from.y} L ${midX} ${edge.to.y} L ${edge.to.x} ${edge.to.y}`);
    } else {
      path.setAttribute("d", `M ${edge.from.x} ${edge.from.y} L ${edge.to.x} ${edge.to.y}`);
    }
    path.setAttribute("class", "tree-connection");
    svg.append(path);
  }
  canvas.append(svg);
  const depthById = new Map(layout.nodes.map(item => [item.id, item.depth]));
  for (const item of layout.nodes) {
    const node = getGameTreeNode(tree, item.id);
    const button = document.createElement("button");
    button.type = "button";
    button.className = `tree-stone ${node.id === tree.rootId ? "tree-root" : node.color === "B" ? "black-stone" : "white-stone"}`;
    button.dataset.nodeId = String(node.id);
    button.style.left = `${item.x}px`;
    button.style.top = `${item.y}px`;
    button.setAttribute("role", "treeitem");
    button.setAttribute("aria-current", String(node.id === tree.currentId));
    const moveNumber = depthById.get(node.id);
    button.textContent = node.id === tree.rootId ? "" : String(moveNumber);
    button.style.fontSize = moveNumber >= 100 ? "7px" : moveNumber >= 10 ? "9px" : "10px";
    const colorName = node.color === "B" ? "Black" : "White";
    const coordinate = node.move === null || node.move === undefined
      ? "passed"
      : `${"ABCDEFGHJKLMNOPQRST"[node.move[1]] || "?"}${tree.boardSize - node.move[0]}`;
    const moveDescription = node.id === tree.rootId
      ? "Starting position"
      : `Move ${moveNumber}: ${colorName} ${coordinate}. Click to review this position.`;
    const moveComment = String(node.comment || "").trim();
    const moveDetails = moveComment ? `${moveDescription}\n\n${moveComment}` : moveDescription;
    button.setAttribute("aria-label", node.id === tree.rootId ? "Starting position" : moveDetails);
    button.title = moveDetails;
    button.disabled = busy || editingBoard;
    button.addEventListener("click", () => {
      if (!tree || busy || editingBoard || tree.currentId === node.id) return;
      if (!endPhysicalSessionForGameTreeChange("Switching to another move or variation")) return;
      autoAiPaused = true;
      moveRangeSelection = null;
      searchGeneration++; endgameOfferOpen = false; ui.endgamePrompt.hidden = true; navigateGameTree(tree, node.id); latestHeat = ui.showRecommendedMoves.checked ? (node.analysis?.candidates || []) : []; clearOwnership(); ui.scorePanel.hidden = true; syncClockToPosition(); drawBoard(); syncAutoPlayControl();
      maybeOfferEndgameScore(current());
      setStatus(`Selected ${moveDescription.replace(/\. Click to review this position\.$/, "")}. Clocks paused while reviewing this variation.`);
    });
    canvas.append(button);
  }
  ui.variationTree.replaceChildren(canvas);
}
function scrollMoveTreeToNode(nodeId) {
  const viewport = ui.variationTree;
  if (!viewport || nodeId === null || nodeId === undefined) return;
  const stone = [...viewport.querySelectorAll(".tree-stone")]
    .find(button => button.dataset.nodeId === String(nodeId));
  if (!stone) return;
  const nodeCenter = stone.offsetLeft + stone.offsetWidth / 2;
  const maxScrollLeft = Math.max(0, viewport.scrollWidth - viewport.clientWidth);
  const target = Math.max(0, Math.min(maxScrollLeft, nodeCenter - viewport.clientWidth / 2));
  if (Math.abs(target - viewport.scrollLeft) > 1) {
    viewport.scrollTo({ left: target, behavior: "smooth" });
  }
}
function applySettingsToMeta() {
  metadata = {
    ...metadata,
    rules: ui.rules.value,
    komi: String(ui.komi.value ?? "").trim() ? Number(ui.komi.value) : (Number.isFinite(metadata.komi) ? metadata.komi : 6.5),
    komiKnown: String(ui.komi.value ?? "").trim() !== "", handicap: Number(ui.handicap.value), handicapKnown: true,
    blackName: ui.blackName.value.trim() || "Black", whiteName: ui.whiteName.value.trim() || "White",
    scoringHistory,
  };
  if (tree) tree.metadata = { ...(tree.metadata || {}), ...metadata, scoringHistory };
}
function bothPlayersAreAi() {
  return Boolean(tree && isAiPlayer(player("B")) && isAiPlayer(player("W")));
}
function syncEngineSettingsPlayerTabs() {
  if (!ui.engineSettingsPlayerTabs) return;
  const visible = bothPlayersAreAi();
  ui.engineSettingsPlayerTabs.hidden = !visible;
  if (!visible) {
    engineSettingsColorOverride = null;
    return;
  }
  for (const [color, button] of [["B", ui.engineSettingsBlack], ["W", ui.engineSettingsWhite]]) {
    const selected = selectedSettingsColor() === color;
    const assigned = describePlayer(player(color));
    button.setAttribute("aria-selected", String(selected));
    button.title = `Edit ${color === "B" ? "Black" : "White"} · ${assigned.label} settings`;
  }
}
function selectedSettingsColor() {
  if (!tree) return null;
  if (bothPlayersAreAi() && engineSettingsColorOverride) return engineSettingsColorOverride;
  const toPlay = current().nextColor;
  if (isAiPlayer(player(toPlay))) return toPlay;
  const other = toPlay === "B" ? "W" : "B";
  return isAiPlayer(player(other)) ? other : null;
}
function ensureSeatProfile(color, value = player(color)) {
  const key = settingsProfileForPlayer(value, color);
  if (!key) return null;
  if (!profiles[key]) {
    const descriptor = describePlayer(value);
    const legacy = profiles[descriptor.profileId] || defaultProfiles[descriptor.profileId] || {};
    profiles[key] = { ...legacy };
    saveProfiles();
  }
  return key;
}
function settingProfile() {
  const color = selectedSettingsColor();
  return color ? ensureSeatProfile(color) : null;
}
function settingsDisplayKey() {
  const color = selectedSettingsColor(), profile = settingProfile();
  return color && profile ? `${color}:${profile}` : null;
}
function analysisPlayer() {
  if (!tree) return describePlayer("katago-b6c96");
  return analysisPlayerForPosition({ toPlay: current().nextColor, black: player("B"), white: player("W") });
}
function loadSettingsProfile() {
  syncEngineSettingsPlayerTabs();
  const color = selectedSettingsColor(), profile = settingProfile();
  if (!profile) {
    visibleSettingsProfile = null;
    if (ui.visitsLabel) ui.visitsLabel.textContent = "Visits";
    if (ui.timeLabel) ui.timeLabel.textContent = "Search time (ms)";
    if (ui.threadsLabel) ui.threadsLabel.textContent = "Search threads";
    ui.visits.min = "1"; ui.timeMs.min = "1000";
    ui.settingsProfileLabel.textContent = "Human vs. human · no move-engine profile";
    document.body.classList.remove("human-mode");
    document.body.classList.add("no-engine-mode");
    for (const id of ["strength", "visits", "timeMs", "threads", "humanRank", "humanEra"]) $(id).disabled = true;
    return;
  }
  const selected = describePlayer(player(color));
  const saved = profiles[profile];
  ui.settingsProfileLabel.textContent = `${color === "B" ? "Black" : "White"} · ${selected.label} settings`;
  document.body.classList.toggle("human-mode", selected.kind === "humanSL");
  document.body.classList.remove("no-engine-mode");
  const isHumanSL = selected.kind === "humanSL";
  if (ui.visitsLabel) ui.visitsLabel.textContent = isHumanSL ? "Human SL visits" : "Visits (maximum)";
  if (ui.timeLabel) ui.timeLabel.textContent = isHumanSL ? "Guided search time (ms)" : "Search time (ms)";
  if (ui.threadsLabel) ui.threadsLabel.textContent = "Search threads";
  ui.visits.min = "1";
  ui.timeMs.min = "1000";
  for (const id of ["strength", "visits", "timeMs", "threads", "humanRank", "humanEra"]) $(id).disabled = false;
  ui.strength.value = saved.strength || "casual";
  const configuredVisits = Number(saved.visits) || (isHumanSL ? HUMAN_SL_DEFAULT_VISITS : KATAGO_DEFAULT_VISITS);
  const configuredTimeMs = Number(saved.timeMs) || 12000;
  ui.visits.value = String(Math.max(1, configuredVisits));
  ui.timeMs.value = String(Math.max(1000, configuredTimeMs));
  ui.threads.value = String(saved.threads || 8);
  if (isHumanSL && (Number(saved.visits) !== Number(ui.visits.value) || Number(saved.timeMs) !== Number(ui.timeMs.value))) {
    profiles[profile] = { ...saved, visits: Number(ui.visits.value), timeMs: Number(ui.timeMs.value) };
    saveProfiles();
  }
  ui.humanRank.value = saved.rank || "5k"; ui.humanEra.value = saved.era || "modern";
  visibleSettingsProfile = `${color}:${profile}`;
}
function persistSettingsProfile() {
  const profile = settingProfile();
  if (!profile) return;
  let visits = Number(ui.visits.value), timeMs = Number(ui.timeMs.value);
  const color = selectedSettingsColor();
  const isHumanSLProfile = color ? describePlayer(player(color)).kind === "humanSL" : false;
  if (isHumanSLProfile) {
    // One is the raw-policy imitation mode; >1 selects native guided search.
    visits = Math.max(1, Number.isFinite(visits) ? visits : HUMAN_SL_DEFAULT_VISITS);
    timeMs = Math.max(1000, Number.isFinite(timeMs) ? timeMs : 12000);
    ui.visits.value = String(visits); ui.timeMs.value = String(timeMs);
  }
  profiles[profile] = isHumanSLProfile
    ? { visits, timeMs, threads: Number(ui.threads.value), rank: ui.humanRank.value, era: ui.humanEra.value }
    : { strength: ui.strength.value, visits, timeMs, threads: Number(ui.threads.value) };
  saveProfiles();
}
function player(color) { return $(color === "B" ? "blackPlayer" : "whitePlayer").value; }
function hasAssignedAiPlayer() {
  return Boolean(tree) && (isAiPlayer(player("B")) || isAiPlayer(player("W")));
}
function syncAutoPlayControl() {
  const hasAiPlayer = Boolean(tree) && (isAiPlayer(player("B")) || isAiPlayer(player("W")));
  const state = autoPlayControlState({
    hasAiPlayer,
    paused: autoAiPaused,
    busy,
    searchKind: activeSearchKind,
    moveCount: tree ? gameTreePath(tree).length : 0,
  });
  ui.autoPlay.disabled = state.disabled;
  ui.autoPlay.textContent = state.label;
  ui.autoPlay.title = state.label === "Start AI"
    ? "Start automatic AI play. The assigned AI player will make a move whenever its color is to play."
    : state.label === "Resume AI"
      ? "Resume automatic AI play from the current position using the players and engine settings selected above."
      : busy && activeSearchKind === "ai"
        ? "Stop the AI search currently in progress and pause automatic play. No move is committed if the search is stopped before it finishes."
        : "Pause automatic AI moves. You can still use AI move now to request one move without resuming automatic play.";
  ui.autoPlay.classList.toggle("primary", state.label === "Start AI");
}
function playerInfo(color) { return describePlayer(player(color)); }
function formatMove(loc) {
  if (loc === -1) return "pass";
  if (loc === undefined || loc === null) return "—";
  const n = tree.boardSize;
  return `${"ABCDEFGHJKLMNOPQRST"[loc % n]}${n - Math.floor(loc / n)}`;
}
function position() {
  const rules = ui.rules.value;
  const komi = engineKomiForPosition(tree, rules, Number(metadata.komi), scoringHistory || inferScoringHistory(tree, metadata));
  return encodeKataGoPosition(tree, tree.currentId, komi, rules);
}

// The service worker substitutes a cached, hash-verified network at the engine's
// existing expected URL. The compiler and BrowserKataGo loader remain untouched.
async function ensureModelServiceWorker() {
  if (serviceWorkerReady) return serviceWorkerReady;
  serviceWorkerReady = (async () => {
    if (!("serviceWorker" in navigator) || !globalThis.caches) throw new Error("This browser does not support the model cache service worker. Use a current browser over HTTPS or localhost.");
    const expectedWorkerUrl = new URL("./model-cache-sw.js", document.baseURI).href;
    const hasExpectedController = () => {
      const scriptUrl = navigator.serviceWorker.controller?.scriptURL;
      return Boolean(scriptUrl && new URL(scriptUrl, document.baseURI).href === expectedWorkerUrl);
    };
    await navigator.serviceWorker.register("./model-cache-sw.js", { scope: "./" });
    await navigator.serviceWorker.ready;
    // A broader service worker (for example, one registered by a site shell)
    // may already control this page. Do not mistake that for our model router:
    // without this exact worker, the engine's model request could fall through
    // to the site's bundled 100+ MB network path.
    if (!hasExpectedController()) {
      await new Promise((resolve, reject) => {
        let timeout;
        const cleanup = () => {
          clearTimeout(timeout);
          navigator.serviceWorker.removeEventListener("controllerchange", finish);
        };
        const finish = () => {
          if (!hasExpectedController()) return false;
          cleanup(); resolve(); return true;
        };
        timeout = setTimeout(() => {
          cleanup();
          reject(new Error("The Play model-cache service worker did not take control of this page. Reload the Play site and try again."));
        }, 8000);
        navigator.serviceWorker.addEventListener("controllerchange", finish);
        queueMicrotask(finish);
      });
    }
    if (!hasExpectedController()) throw new Error("The Play model-cache service worker is not controlling this page; engine startup is blocked to avoid downloading a large model from the site host.");
    return true;
  })();
  try { return await serviceWorkerReady; }
  catch (error) { serviceWorkerReady = null; throw error; }
}
async function modelCache() { await ensureModelServiceWorker(); return caches.open(MODEL_CACHE); }
async function cacheHasModel(id) { const cache = await modelCache(); return Boolean(await cache.match(MODEL_CACHE_KEY(id))); }
async function readActiveEngineConfig() {
  const cache = await modelCache();
  const response = await cache.match(ACTIVE_CONFIG_KEY);
  if (!response) return {};
  try { const value = await response.json(); return value && typeof value === "object" ? value : {}; }
  catch { return {}; }
}
async function writeActiveEngineConfig(patch) {
  const cache = await modelCache();
  const current = await readActiveEngineConfig();
  await cache.put(ACTIVE_CONFIG_KEY, new Response(JSON.stringify({ ...current, ...patch }), { headers: { "Content-Type": "application/json" } }));
}
async function activeStandardModel() {
  const config = await readActiveEngineConfig();
  if (modelCatalog[config.standardModelId] && await cacheHasModel(config.standardModelId)) return config.standardModelId;
  const saved = safeLocalStorageGet(ACTIVE_MODEL_STORAGE_KEY);
  if (modelCatalog[saved] && await cacheHasModel(saved)) {
    await writeActiveEngineConfig({ standardModelId: saved });
    return saved;
  }
  return null;
}
async function setActiveStandardModel(id) {
  const meta = modelCatalog[id];
  if (!meta || meta.kind === "humanSL" || !await cacheHasModel(id)) throw new Error("Choose a downloaded, supported standard KataGo network.");
  await writeActiveEngineConfig({
    standardModelId: id,
    modelFile: meta.modelFile,
    modelFormat: meta.format,
    modelMinVersion: Number(meta.minModelVersion || 0),
    modelFamily: meta.familyId || meta.networkFamily || id,
  });
  safeLocalStorageSet(ACTIVE_MODEL_STORAGE_KEY, id);
}
async function setActiveHumanModel(id = "humanSL") {
  const meta = modelCatalog[id];
  if (!meta || meta.kind !== "humanSL" || !await cacheHasModel(id)) throw new Error("Choose a downloaded compatible Human SL model.");
  const cache = await modelCache();
  const response = await cache.match(MODEL_CACHE_KEY(id));
  const digest = response?.headers?.get("X-Content-SHA256") || meta.sha256;
  if (!/^[a-f0-9]{64}$/i.test(String(digest || ""))) throw new Error("The Human SL network has no verified SHA-256 record.");
  await writeActiveEngineConfig({
    humanModelId: id,
    humanModelFile: meta.modelFile,
    humanModelBytes: Number(meta.bytes || response?.headers?.get("Content-Length") || 0),
    humanModelSha256: digest,
    humanModelMetaEncoderVersion: Number(meta.metaEncoderVersion ?? 1),
  });
}
async function fetchVerifiedModel(id, progressCallback = () => {}, signal = undefined) {
  const meta = modelCatalog[id];
  if (!meta) throw new Error(`Unknown model: ${id}`);
  const cache = await modelCache();
  return downloadVerifiedModel({
    id, meta, cache, cacheKey: MODEL_CACHE_KEY(id),
    endpoint: ["localhost", "127.0.0.1", "::1"].includes(globalThis.location?.hostname)
      ? `../__model-download__/${id}`
      : new URL(`./model-download.php?model=${encodeURIComponent(id)}`, document.baseURI).href,
    onProgress: progressCallback, signal,
  });
}
function withModelDownload(id, action) {
  // One shared progress indicator means downloads are serialized. Queueing also
  // lets an automatic B6 first-use fetch wait for a manually started model.
  return modelDownloadQueue.run(id, action);
}
function showModelDownloadProgress(id, event = {}) {
  // TF3 is staged by the local relay first, so its upstream-transfer progress
  // must remain visible before browser bytes are relayed. Keep the same widget
  // visible through connecting, staging, browser transfer and SHA verification.
  if (!["connecting", "downloading", "transferring", "verifying"].includes(event.stage)) {
    ui.modelDownloadProgress.hidden = true;
    return;
  }
  const label = modelCatalog[id]?.label || "Model";
  ui.modelDownloadProgress.hidden = false;
  ui.modelDownloadProgressText.textContent = event.message || `Downloading ${label}…`;
  const total = Number(event.total || modelCatalog[id]?.bytes || modelCatalog[id]?.sizeEstimate || 0);
  const loaded = Number(event.loaded || 0);
  ui.modelDownloadProgressBar.max = Math.max(1, total);
  ui.modelDownloadProgressBar.value = Math.max(0, Math.min(total || 0, loaded));
  ui.modelDownloadProgressBar.setAttribute("aria-label", `${label} download progress`);
}
function hideModelDownloadProgress() {
  ui.modelDownloadProgress.hidden = true;
  ui.modelDownloadProgressText.textContent = "";
  ui.modelDownloadProgressBar.value = 0;
}

async function ensureStandardNetwork(id = "b6c96") {
  if (!modelCatalog[id] || id === "humanSL") throw new Error(`Unsupported standard KataGo network: ${id}.`);
  try {
    await ensureModelServiceWorker();
    if (!await cacheHasModel(id)) {
      if (id !== "b6c96") throw new Error(`${modelCatalog[id].label} is not installed. Open Networks and press its Download button first.`);
      await withModelDownload(id, () => fetchVerifiedModel(id, event => showModelDownloadProgress(id, event)));
      await refreshModelStatus();
    }
  } catch (error) {
    throw new Error(`${id === "b6c96" ? "Default B6/C96 first-use download" : modelCatalog[id].label} failed: ${error.message}`);
  }
  const active = await activeStandardModel();
  if (active !== id) {
    await setActiveStandardModel(id);
    // The worker reads the selected standard network once at initialization.
    // Reopen it only when the actual base network changes.
    engine?.close();
    engine = null;
  }
  return id;
}
async function ensureHumanNetwork(id = "humanSL") {
  await ensureModelServiceWorker();
  if (!modelCatalog[id] || modelCatalog[id].kind !== "humanSL" || !await cacheHasModel(id))
    throw new Error("The selected Human SL network is not installed. Download or import it in Networks first.");
  const active = await readActiveEngineConfig();
  const changed = active.humanModelId !== id || active.humanModelFile !== modelCatalog[id].modelFile;
  await setActiveHumanModel(id);
  // Human SL is loaded lazily from the manifest captured at worker startup.
  // Reinitialize when its weights change so an imported checkpoint cannot
  // accidentally keep using a previously selected Human SL file.
  if (changed) { engine?.close(); engine = null; }
}
let modelInstalled = Object.fromEntries(Object.keys(modelCatalog).map(id => [id, false]));
function selectedAnalysisNetwork() {
  return resolveAnalysisNetwork(ui.analysisEngine?.value || DEFAULT_ANALYSIS_NETWORK, modelInstalled);
}
function selectedAnalysisSettings(networkId = selectedAnalysisNetwork()) {
  const profileId = `katago-${networkId}`;
  const savedProfile = { ...defaultProfiles[profileId], ...(profiles[profileId] || {}) };
  return resolveBrowserKataGoSettings({
    strength: savedProfile.strength || "casual",
    visits: normalizeAnalysisVisits(ui.analysisVisits.value),
    timeMs: Number(savedProfile.timeMs || 12000),
    threads: Number(savedProfile.threads || 8),
  });
}
function humanSLAssigned() {
  return playerInfo("B").kind === "humanSL" || playerInfo("W").kind === "humanSL";
}
function updateAnalyzeButtonLabel() {
  if (!ui.analyze) return;
  ui.analyze.textContent = "Analyze all moves";
  ui.analyze.title = "Evaluate the starting position and every move in every saved variation with the selected KataGo network.";
  ui.analyzeLast.title = "Evaluate the position after the selected move (normally the latest move) with KataGo on the whole board. This does not play a move.";
  ui.analyzeArea.title = "Evaluate the currently selected position with KataGo, restricting its first candidate move to empty intersections in the selected red area. Replies remain unrestricted.";
}
function updateAnalysisEngineOptions() {
  if (!ui.analysisEngine) return;
  const validIds = Object.keys(modelCatalog).filter(id => modelCatalog[id].kind !== "humanSL" && id !== "humanSL");
  for (const id of validIds) {
    let option = [...ui.analysisEngine.options].find(item => item.value === id);
    if (!option && id.startsWith("import-")) { option = document.createElement("option"); option.value = id; ui.analysisEngine.append(option); }
    if (!option) continue;
    const installed = Boolean(modelInstalled[id]);
    option.disabled = !installed;
    option.textContent = `${modelCatalog[id].label}${installed ? " · installed" : " · download in Networks first"}`;
  }
  const stored = safeLocalStorageGet(ANALYSIS_NETWORK_STORAGE_KEY) || DEFAULT_ANALYSIS_NETWORK;
  const resolved = resolveAnalysisNetwork(stored, modelInstalled);
  ui.analysisEngine.value = resolved;
  if (stored !== resolved) safeLocalStorageSet(ANALYSIS_NETWORK_STORAGE_KEY, resolved);
}
function updateAnalysisNote() {
  if (!ui.analysisNote) return;
  updateAnalyzeButtonLabel();
  const active = analysisPlayer();
  const evaluator = modelCatalog[selectedAnalysisNetwork()]?.label || "Small · B6/C96";
  ui.analysisNote.textContent = active.kind === "humanSL"
    ? `Human SL remains the move-selection policy. Analyze uses KataGo ${evaluator} for win probability, score and candidate-move evaluation; it does not change how Human SL chooses moves.`
    : `Analyze uses KataGo ${evaluator} for win probability, score and candidate-move evaluation, independently of which player or move policy is active.`;
}
function updatePlayerOptions() {
  const options = getPlayerOptions();
  for (const selectId of ["blackPlayer", "whitePlayer"]) {
    const select = $(selectId);
    for (const descriptor of options) {
      let option = [...select.options].find(item => item.value === descriptor.value);
      if (!option) { option = document.createElement("option"); option.value = descriptor.value; select.append(option); }
      if (descriptor.imported) option.textContent = descriptor.label;
      const installed = descriptor.kind === "human" || Boolean(modelInstalled[descriptor.kind === "humanSL" ? descriptor.humanModelId : descriptor.networkId]);
      option.disabled = !installed;
      option.title = installed ? "Compatible, verified network is installed in this browser." : "Download or import this network in Networks before assigning it to a player.";
    }
  }
}

function updateDownloadButtons() {
  for (const row of document.querySelectorAll(".model-row[data-model-id]")) {
    const id = row.dataset.modelId;
    const meta = modelCatalog[id];
    if (!meta) continue;
    const download = row.querySelector("[data-download-model],button[id^='download']");
    const cancel = row.querySelector(`[data-cancel-model="${CSS.escape(id)}"]`);
    const save = row.querySelector(`[data-save-model="${CSS.escape(id)}"]`);
    const installed = Boolean(modelInstalled[id]);
    const downloading = downloadControllers.has(id);
    if (download) {
      download.hidden = downloading;
      download.disabled = busy || pendingModelDownloads > 0 || installed;
      download.textContent = installed ? "Installed ✓" : "Download";
      download.classList.toggle("is-installed", installed);
      download.title = installed ? "Installed and SHA-256 verified in this browser." : `Download and verify ${meta.label}.`;
    }
    if (cancel) { cancel.hidden = !downloading; cancel.disabled = false; }
    if (save) { save.hidden = !installed; save.disabled = !installed; }
  }
}
async function refreshModelStatus() {
  try {
    await ensureModelServiceWorker();
    modelInstalled = {};
    for (const id of Object.keys(modelCatalog)) modelInstalled[id] = await cacheHasModel(id).catch(() => false);
    ui.standardModelState.textContent = `KataGo networks: ${Object.entries(modelInstalled).filter(([id, installed]) => installed && modelCatalog[id].kind !== "humanSL").map(([id]) => modelCatalog[id].label).join(", ") || "none installed"}.`;
    ui.tf3ModelState.textContent = modelInstalled.tf3b11c768 ? "TF3 installed and verified." : "TF3 not downloaded.";
    ui.humanModelState.textContent = modelInstalled.humanSL ? "Human SL installed and verified." : "Human SL not downloaded.";
    renderImportedNetworkRows();
  } catch (error) {
    modelInstalled = Object.fromEntries(Object.keys(modelCatalog).map(id => [id, false]));
    ui.standardModelState.textContent = `Model cache unavailable: ${error.message}`;
    ui.tf3ModelState.textContent = "Model cache unavailable.";
    ui.humanModelState.textContent = "Model cache unavailable.";
  }
  updatePlayerOptions(); updateAnalysisEngineOptions(); updateAnalysisNote(); updateDownloadButtons();
}
async function runNetworkDownload(id) {
  const controller = new AbortController();
  downloadControllers.set(id, controller);
  updateDownloadButtons();
  try {
    const result = await withModelDownload(id, async () => {
      if (controller.signal.aborted) { const error = new Error("Download cancelled."); error.name = "AbortError"; throw error; }
      await ensureModelServiceWorker();
      return fetchVerifiedModel(id, event => showModelDownloadProgress(id, event), controller.signal);
    });
    setStatus(`${modelCatalog[id].label} ${result.alreadyInstalled ? "was already installed" : "downloaded"}, SHA-256 verified, and cached. Assign it under Players or Analysis.`, "success");
  } catch (error) {
    if (error?.name === "AbortError") setStatus(`${modelCatalog[id].label} download cancelled. You can choose another network or retry this one.`, "warning");
    else setStatus(`Network download failed: ${error.message}`, "error");
  } finally {
    if (downloadControllers.get(id) === controller) downloadControllers.delete(id);
    await refreshModelStatus();
  }
}
function downloadStandard(id) { return runNetworkDownload(id); }
function downloadHuman() { return runNetworkDownload("humanSL"); }
function cancelNetworkDownload(id) {
  const controller = downloadControllers.get(id);
  if (!controller) return;
  controller.abort();
  updateDownloadButtons();
}
async function saveNetworkAs(id) {
  const meta = modelCatalog[id];
  if (!meta || !modelInstalled[id]) throw new Error("Download or import the network before saving it.");
  const cache = await modelCache();
  const response = await cache.match(MODEL_CACHE_KEY(id));
  if (!response) throw new Error("The verified network cache entry is missing. Download it again before saving.");
  const blob = await response.blob();
  const filename = safeOriginalNetworkFilename(meta.originalFileName || meta.downloadFileName || meta.modelFile);
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = url; anchor.download = filename; anchor.style.display = "none";
    document.body.append(anchor); anchor.click(); anchor.remove();
    setStatus(`Saved ${filename} in its original compressed ${meta.format === "katago-text-gzip" ? "text" : "binary"} format.`, "success");
  } finally { setTimeout(() => URL.revokeObjectURL(url), 1500); }
}
function persistImportedNetworkMetadata() {
  const records = Object.values(modelCatalog).filter(meta => meta.imported).map(meta => ({
    id: meta.id, kind: meta.kind, label: meta.label, networkName: meta.networkName,
    modelVersion: meta.modelVersion, inputChannels: meta.inputChannels, globalChannels: meta.globalChannels,
    metaEncoderVersion: meta.metaEncoderVersion, format: meta.format, minModelVersion: meta.minModelVersion,
    originalFileName: meta.originalFileName, bytes: meta.bytes, sha256: meta.sha256, familyId: meta.familyId,
  }));
  safeLocalStorageSet(IMPORTED_NETWORKS_STORAGE_KEY, JSON.stringify(records));
}
async function importNetworkFile(file) {
  if (!file) return;
  setStatus(`Inspecting ${file.name} for a supported KataGo architecture…`);
  const details = await inspectKataGoNetworkFile(file);
  const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
  const sha256 = [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, "0")).join("");
  const id = importedNetworkId(sha256);
  if (modelCatalog[id]) {
    setStatus(`${modelCatalog[id].label} is already in your Networks list.`, "success"); return;
  }
  const modelFile = `${id}${details.extension}`;
  const meta = {
    id, ...details, modelFile,
    label: `${details.label} · ${file.name.replace(/\.(?:bin|txt)\.gz$/i, "").slice(0, 34)}`,
    sha256, imported: true,
  };
  const cache = await modelCache();
  await cache.put(MODEL_CACHE_KEY(id), new Response(await file.arrayBuffer(), {
    headers: {
      "Content-Type": "application/gzip", "Content-Length": String(file.size),
      "X-Content-SHA256": sha256, "X-Model-Source": "user-import",
      "X-Model-Format": details.format, "X-Model-FileName": modelFile,
    },
  }));
  modelCatalog[id] = meta;
  registerCustomPlayer({ id, label: meta.label, kind: meta.kind, humanModelId: meta.kind === "humanSL" ? id : null });
  const profileId = meta.kind === "humanSL" ? id : `katago-${id}`;
  defaultProfiles[profileId] = meta.kind === "humanSL"
    ? { visits: HUMAN_SL_DEFAULT_VISITS, timeMs: 12000, threads: 8, rank: "5k", era: "modern" }
    : { strength: "casual", visits: KATAGO_DEFAULT_VISITS, timeMs: 12000, threads: 8 };
  for (const color of ["B", "W"]) profiles[`${color}:${profileId}`] = { ...defaultProfiles[profileId] };
  saveProfiles(); persistImportedNetworkMetadata();
  modelInstalled[id] = true;
  renderImportedNetworkRows(); updatePlayerOptions(); updateAnalysisEngineOptions(); updateDownloadButtons();
  setStatus(`Imported ${details.label}: model v${details.modelVersion}, ${details.format === "katago-binary-gzip" ? "binary" : "text"} weights, ${(file.size / 1_000_000).toFixed(1)} MB. SHA-256 verified. Assign it to either player or select it for Analysis.`, "success");
}
function renderImportedNetworkRows() {
  const host = $("importedNetworksList");
  if (!host) return;
  host.replaceChildren();
  for (const meta of Object.values(modelCatalog).filter(item => item.imported)) {
    const row = document.createElement("div"); row.className = "model-row imported-model-row"; row.dataset.modelId = meta.id;
    const label = document.createElement("div"); const strong = document.createElement("strong"); strong.textContent = meta.label;
    const detail = document.createElement("small"); detail.textContent = `model v${meta.modelVersion} · ${meta.format === "katago-binary-gzip" ? "binary" : "text"} · ${(meta.bytes / 1_000_000).toFixed(1)} MB`;
    label.append(strong, detail);
    const actions = document.createElement("div"); actions.className = "model-actions";
    const installed = Boolean(modelInstalled[meta.id]);
    const save = document.createElement("button"); save.type = "button"; save.className = "model-download-button model-save-button"; save.textContent = "Save"; save.disabled = !installed; save.dataset.saveModel = meta.id;
    actions.append(save); row.append(label, actions); host.append(row);
  }
}
const backendOption = ui.engineBackend.querySelector('option[value="webgpu"]');
if (backendOption && !navigator.gpu) backendOption.disabled = true;
const storedBackend = safeLocalStorageGet(ENGINE_BACKEND_STORAGE_KEY);
const initialBackend = storedBackend || (new URLSearchParams(location.search).has("webgpu") ? "webgpu" : "cpu");
ui.engineBackend.value = initialBackend === "webgpu" && navigator.gpu ? "webgpu" : "cpu";
function getEngine() {
  if (!engine) engine = new BrowserKataGo({
    baseUrl: "engine/",
    forceCpu: ui.engineBackend.value !== "webgpu" || !navigator.gpu,
    onStatus: status => {
      if (typeof status === "string") {
        ui.engineBadge.textContent = status;
        // A GPU backend which failed either initialization or search is not
        // retried on every subsequent turn or page reload. Persist safe CPU.
        if (/WebGPU (?:initialization|search) failed/i.test(status)) {
          ui.engineBackend.value = "cpu";
          safeLocalStorageSet(ENGINE_BACKEND_STORAGE_KEY, "cpu");
        }
      } else if (status?.progress) ui.engineBadge.textContent = status.message || `Searching · ${status.nv || 0} visits`;
    },
  });
  return engine;
}
function storeKataGoEvaluation(node, result, networkId = null) {
  const wr = Number(result.wr);
  if (!Number.isFinite(wr) || wr < 0 || wr > 1) return false;
  // KataGo's root winrate and scoreLead are from the side-to-move perspective.
  // Persist score lead as Black-positive so every graph node has one consistent sign.
  const rawScoreLead = result.score ?? result.scoreLead;
  const scoreLead = rawScoreLead === null || rawScoreLead === undefined ? Number.NaN : Number(rawScoreLead);
  node.analysis = {
    blackWinrate: node.nextColor === "B" ? wr : 1 - wr,
    score: Number.isFinite(scoreLead) ? scoreLead : null,
    blackLead: blackPerspectiveLead(scoreLead, node.nextColor),
    visits: Number(result.nv || 0), networkId,
  };
  return true;
}
function currentAnalysisPath() {
  if (!tree) return [];
  // The selected node identifies a branch, not merely a truncated prefix:
  // include its ancestry and then its uninterrupted first-child continuation.
  // This keeps later moves visible after clicking an earlier dot and switches
  // graph data when a dot in a different variation is selected.
  return analysisBranchPath(tree, tree.currentId);
}
function graphStoneStyle(node) {
  if (!node || !node.color) return { fill: "#738176", stroke: "#536155" };
  return node.color === "B"
    ? { fill: "#171a18", stroke: "#050605" }
    : { fill: "#fff", stroke: "#566057" };
}
function drawGraphRangeOverlay(graph, w, h, maxPly, left, right, top, bottom) {
  if (!moveRangeSelection) return;
  const plotWidth = w - left - right, x1 = left + plotWidth * moveRangeSelection.start / Math.max(1, maxPly);
  const x2 = left + plotWidth * moveRangeSelection.end / Math.max(1, maxPly);
  graph.save();
  graph.fillStyle = "rgba(50,105,160,.13)";
  graph.fillRect(Math.min(x1, x2), top, Math.max(3, Math.abs(x2 - x1)), h - top - bottom);
  graph.strokeStyle = "#3976a8"; graph.lineWidth = 2;
  for (const x of [x1, x2]) { graph.beginPath(); graph.moveTo(x, top); graph.lineTo(x, h - bottom); graph.stroke(); }
  graph.fillStyle = "#3976a8";
  for (const x of [x1, x2]) graph.fillRect(x - 4, top, 8, 12);
  graph.restore();
}
function updateAnalysisRangeControls() {
  if (!ui.analyze || !ui.cancelMoveRange) return;
  const path = currentAnalysisPath(), maxPly = Math.max(0, path.length - 1);
  if (moveRangeSelection) {
    moveRangeSelection.start = Math.max(0, Math.min(maxPly, moveRangeSelection.start));
    moveRangeSelection.end = Math.max(moveRangeSelection.start, Math.min(maxPly, moveRangeSelection.end));
    ui.analyze.textContent = "Analyze selected moves";
    ui.analyze.title = `Evaluate moves ${moveRangeSelection.start}–${moveRangeSelection.end} on the currently displayed variation with the selected KataGo network.`;
    ui.analysisSelectionSummary.hidden = false;
    ui.analysisSelectionSummary.textContent = `Selected moves · move ${moveRangeSelection.start}–${moveRangeSelection.end} (${moveRangeSelection.end - moveRangeSelection.start + 1} positions)`;
    ui.cancelMoveRange.hidden = false;
    ui.cancelMoveRange.disabled = busy;
  } else {
    ui.analyze.textContent = "Analyze all moves";
    ui.analyze.title = "Evaluate the starting position and every move in every saved variation with the selected KataGo network.";
    ui.analysisSelectionSummary.hidden = true;
    ui.analysisSelectionSummary.textContent = "";
    ui.cancelMoveRange.hidden = true;
  }
}
function drawWinrateGraph() {
  const canvas = ui.winrateGraph, graph = canvas.getContext("2d");
  graph.clearRect(0, 0, canvas.width, canvas.height);
  ui.winrateBlock.hidden = false;
  const blackPlayer = player("B"), whitePlayer = player("W");
  const perspectiveColor = winratePerspectiveColor(blackPlayer, whitePlayer);
  const oneHuman = (blackPlayer === "human") !== (whitePlayer === "human");
  const perspectiveLabel = oneHuman
    ? `Human (${perspectiveColor === "B" ? "Black" : "White"})`
    : "Black";
  ui.winrateHeading.textContent = `${perspectiveLabel} win probability`;
  canvas.setAttribute("aria-label", `${perspectiveLabel} win probability by move; click a dot to jump to that position or drag to select a move range`);
  canvas.classList.add("analysis-graph");
  const active = analysisPlayer();
  const evaluator = modelCatalog[selectedAnalysisNetwork()]?.label || "Small · B6/C96";
  ui.analysisNote.textContent = active.kind === "humanSL"
    ? `Human SL remains the move-selection policy. Analyze uses KataGo ${evaluator} for win probability, score and candidate-move evaluation; it does not change how Human SL chooses moves.`
    : `Analyze uses KataGo ${evaluator} for win probability, score and candidate-move evaluation, independently of which player or move policy is active.`;
  const path = currentAnalysisPath();
  const points = path.map((node, index) => {
    const blackWinrate = Number(node.analysis?.blackWinrate);
    return { move: index, value: perspectiveColor === "B" ? blackWinrate : 1 - blackWinrate, nodeId: node.id, color: node.color, node };
  }).filter(point => Number.isFinite(point.value));
  drawScoreLeadGraph();
  const w = canvas.width, h = canvas.height, left = 42, right = 14, top = 12, bottom = 42;
  graph.fillStyle = "#fbfcfa"; graph.fillRect(0, 0, w, h);
  graph.strokeStyle = "#dfe5dd"; graph.lineWidth = 1; graph.font = "12px system-ui"; graph.fillStyle = "#607065";
  for (let p = 0; p <= 100; p += 25) {
    const y = top + (h - top - bottom) * (1 - p / 100);
    graph.beginPath(); graph.moveTo(left, y); graph.lineTo(w - right, y); graph.stroke();
    graph.fillText(`${p}%`, 4, y + 4);
  }
  const maxMove = Math.max(0, path.length - 1), plotMaxMove = Math.max(1, maxMove);
  const tickCount = Math.min(4, maxMove);
  const ticks = maxMove === 0 ? [0] : Array.from({ length: tickCount + 1 }, (_, index) => Math.round(maxMove * index / tickCount));
  for (const move of ticks) {
    const x = left + (w - left - right) * move / plotMaxMove;
    graph.strokeStyle = "#e5eae3"; graph.beginPath(); graph.moveTo(x, top); graph.lineTo(x, h - bottom); graph.stroke();
    graph.fillStyle = "#607065"; graph.textAlign = "center"; graph.fillText(String(move), x, h - 23);
  }
  graph.strokeStyle = "#6e7b70"; graph.beginPath(); graph.moveTo(left, top); graph.lineTo(left, h - bottom); graph.lineTo(w - right, h - bottom); graph.stroke();
  graph.fillStyle = "#607065"; graph.textAlign = "center"; graph.fillText("Move", (left + w - right) / 2, h - 6); graph.textAlign = "left";
  drawGraphRangeOverlay(graph, w, h, plotMaxMove, left, right, top, bottom);
  if (points.length < 1) {
    graph.fillStyle = "#6f7b71"; graph.textAlign = "center";
    graph.fillText("Analyze positions to build the win-probability graph", w / 2, h / 2);
    graph.textAlign = "left"; return;
  }
  const xy = points.map(point => ({
    ...point,
    x: left + (w - left - right) * point.move / plotMaxMove,
    y: top + (h - top - bottom) * (1 - point.value),
  }));
  if (xy.length > 1) {
    graph.strokeStyle = "#286343"; graph.lineWidth = 3; graph.beginPath();
    xy.forEach((point, i) => i ? graph.lineTo(point.x, point.y) : graph.moveTo(point.x, point.y)); graph.stroke();
  }
  for (const point of xy) {
    const style = graphStoneStyle(point.node);
    graph.beginPath(); graph.arc(point.x, point.y, 5, 0, Math.PI * 2);
    graph.fillStyle = style.fill; graph.fill(); graph.lineWidth = 1.8; graph.strokeStyle = style.stroke; graph.stroke();
    if (point.nodeId === tree?.currentId) {
      graph.beginPath(); graph.arc(point.x, point.y, 9.5, 0, Math.PI * 2);
      graph.lineWidth = 2.8; graph.strokeStyle = "#d12b2b"; graph.stroke();
    }
  }
}
function drawScoreLeadGraph() {
  const canvas = ui.scoreLeadGraph;
  if (!canvas) return;
  const graph = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  graph.clearRect(0, 0, w, h);
  graph.fillStyle = "#fbfcfa"; graph.fillRect(0, 0, w, h);
  canvas.classList.add("analysis-graph");
  const blackPlayer = player("B"), whitePlayer = player("W");
  const perspectiveColor = winratePerspectiveColor(blackPlayer, whitePlayer);
  const oneHuman = (blackPlayer === "human") !== (whitePlayer === "human");
  const perspectiveLabel = oneHuman
    ? `Human (${perspectiveColor === "B" ? "Black" : "White"})`
    : "Black";
  ui.scoreLeadHeading.textContent = `Estimated point lead · ${perspectiveLabel}`;
  canvas.setAttribute("aria-label", `Estimated point lead for ${perspectiveLabel} by move; click a dot to jump to that position or drag to select a move range`);
  const path = currentAnalysisPath();
  const points = scoreLeadGraphPoints(path, perspectiveColor);
  const values = points.map(point => point.lead).filter(Number.isFinite);
  const axis = symmetricLeadAxis(values);
  const left = 48, right = 14, top = 12, bottom = 42;
  graph.font = "12px system-ui"; graph.lineWidth = 1;
  for (const value of [axis.min, -axis.step, 0, axis.step, axis.max]) {
    const y = top + (h - top - bottom) * (axis.max - value) / (axis.max - axis.min);
    graph.strokeStyle = value === 0 ? "#91a096" : "#e2e8e1";
    graph.beginPath(); graph.moveTo(left, y); graph.lineTo(w - right, y); graph.stroke();
    graph.fillStyle = "#607065"; graph.textAlign = "right";
    graph.fillText(`${value > 0 ? "+" : ""}${Number.isInteger(value) ? value : value.toFixed(1)}`, left - 7, y + 4);
  }
  const maxMove = Math.max(0, path.length - 1), plotMaxMove = Math.max(1, maxMove);
  const tickCount = Math.min(4, maxMove);
  const ticks = maxMove === 0 ? [0] : Array.from({ length: tickCount + 1 }, (_, index) => Math.round(maxMove * index / tickCount));
  for (const move of ticks) {
    const x = left + (w - left - right) * move / plotMaxMove;
    graph.strokeStyle = "#eef1ed"; graph.beginPath(); graph.moveTo(x, top); graph.lineTo(x, h - bottom); graph.stroke();
    graph.fillStyle = "#607065"; graph.textAlign = "center"; graph.fillText(String(move), x, h - 23);
  }
  graph.strokeStyle = "#6e7b70"; graph.beginPath(); graph.moveTo(left, top); graph.lineTo(left, h - bottom); graph.lineTo(w - right, h - bottom); graph.stroke();
  graph.fillStyle = "#607065"; graph.textAlign = "center"; graph.fillText("Move", (left + w - right) / 2, h - 6); graph.textAlign = "left";
  drawGraphRangeOverlay(graph, w, h, plotMaxMove, left, right, top, bottom);
  if (values.length === 0) {
    graph.fillStyle = "#6f7b71"; graph.textAlign = "center";
    graph.fillText("Analyze positions to estimate point lead", w / 2, h / 2);
    graph.textAlign = "left"; return;
  }
  // Join real estimates across unevaluated plies; only actual evaluations get markers.
  const linePoints = scoreLeadGraphLinePoints(points);
  if (linePoints.length > 1) {
    graph.strokeStyle = "#a36524"; graph.lineWidth = 2.5; graph.beginPath();
    linePoints.forEach((point, index) => {
      const x = left + (w - left - right) * point.ply / plotMaxMove;
      const y = top + (h - top - bottom) * (axis.max - point.lead) / (axis.max - axis.min);
      if (index === 0) graph.moveTo(x, y); else graph.lineTo(x, y);
    }); graph.stroke();
  }
  for (const point of points) {
    if (!Number.isFinite(point.lead)) continue;
    const x = left + (w - left - right) * point.ply / plotMaxMove;
    const y = top + (h - top - bottom) * (axis.max - point.lead) / (axis.max - axis.min);
    const style = graphStoneStyle(path[point.ply]);
    graph.beginPath(); graph.arc(x, y, 5, 0, Math.PI * 2);
    graph.fillStyle = style.fill; graph.fill(); graph.lineWidth = 1.8; graph.strokeStyle = style.stroke; graph.stroke();
    if (path[point.ply]?.id === tree?.currentId) {
      graph.beginPath(); graph.arc(x, y, 9.5, 0, Math.PI * 2);
      graph.lineWidth = 2.8; graph.strokeStyle = "#d12b2b"; graph.stroke();
    }
  }
}

function graphDataPoints(canvas) {
  const path = currentAnalysisPath();
  const blackPlayer = player("B"), whitePlayer = player("W");
  const perspectiveColor = winratePerspectiveColor(blackPlayer, whitePlayer);
  const w = canvas.width, h = canvas.height;
  if (canvas === ui.winrateGraph) {
    const left = 42, right = 14, top = 12, bottom = 42, maxPly = Math.max(1, path.length - 1);
    return path.map((node, ply) => {
      const wr = Number(node.analysis?.blackWinrate);
      if (!Number.isFinite(wr)) return null;
      const value = perspectiveColor === "B" ? wr : 1 - wr;
      return { ply, nodeId: node.id, x: left + (w-left-right)*ply/maxPly, y: top+(h-top-bottom)*(1-value) };
    }).filter(Boolean);
  }
  if (canvas === ui.scoreLeadGraph) {
    const left=48,right=14,top=12,bottom=42,maxPly=Math.max(1,path.length-1);
    const points=scoreLeadGraphPoints(path,perspectiveColor),axis=symmetricLeadAxis(points.map(p=>p.lead).filter(Number.isFinite));
    return points.filter(p=>Number.isFinite(p.lead)).map(p=>({ply:p.ply,nodeId:path[p.ply].id,
      x:left+(w-left-right)*p.ply/maxPly,
      y:top+(h-top-bottom)*(axis.max-p.lead)/(axis.max-axis.min)}));
  }
  return [];
}
function graphPlyAtPointer(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * canvas.width / rect.width;
  const left = canvas === ui.winrateGraph ? 42 : 48, right = 14;
  const maxPly = Math.max(0, currentAnalysisPath().length - 1);
  const plotX = Math.max(left, Math.min(canvas.width - right, x));
  return { x, ply: Math.max(0, Math.min(maxPly, Math.round((plotX-left) / Math.max(1, canvas.width-left-right) * Math.max(1,maxPly)))) };
}
function navigateToAnalysisNode(nodeId) {
  if (!tree || busy || editingBoard || !nodeId) return;
  if (tree.currentId === nodeId) {
    scrollMoveTreeToNode(nodeId);
    return;
  }
  if (!endPhysicalSessionForGameTreeChange("Jumping to an analyzed move")) return;
  const node = getGameTreeNode(tree, nodeId);
  if (!node) return;
  // Selecting a historical point is review, not a request for the AI to
  // continue from that point. Pause autoplay until the user explicitly resumes.
  autoAiPaused = true;
  searchGeneration++; endgameOfferOpen = false; ui.endgamePrompt.hidden = true;
  navigateGameTree(tree, node.id);
  moveRangeSelection = null; latestHeat = ui.showRecommendedMoves.checked ? (node.analysis?.candidates || []) : []; clearOwnership(); ui.scorePanel.hidden = true;
  syncClockToPosition(); drawBoard(); syncAutoPlayControl(); maybeOfferEndgameScore(current());
  updateAnalysisRangeControls(); drawWinrateGraph(); scrollMoveTreeToNode(node.id);
  setStatus(`Selected analyzed position · ${gameTreePath(tree).length === 0 ? "starting position" : `move ${gameTreePath(tree).length}`}. Clocks paused while reviewing this variation.`);
}
function handleGraphPointerDown(canvas, event) {
  if (!tree || busy || editingBoard || event.button !== 0) return;
  const pos = graphPlyAtPointer(canvas, event), hits = graphDataPoints(canvas);
  const hit = hits.map(point => ({...point, distance:Math.hypot(point.x-pos.x, point.y-(event.clientY-canvas.getBoundingClientRect().top)*canvas.height/canvas.getBoundingClientRect().height)}))
    .filter(point=>point.distance<=13).sort((a,b)=>a.distance-b.distance)[0] || null;
  let edge = null;
  // Selection edges are vertical across the full plot; either can be grabbed
  // at any height, not only at the small handle drawn near the top edge.
  if (moveRangeSelection) {
    const left = canvas===ui.winrateGraph?42:48, right=14, maxPly=Math.max(1,currentAnalysisPath().length-1);
    const leftX=left+(canvas.width-left-right)*moveRangeSelection.start/maxPly;
    const rightX=left+(canvas.width-left-right)*moveRangeSelection.end/maxPly;
    if (Math.abs(pos.x-leftX)<=12) edge="start";
    else if (Math.abs(pos.x-rightX)<=12) edge="end";
  }
  graphPointerGesture = {canvas,pointerId:event.pointerId,startX:pos.x,startPly:pos.ply,hit,mode:edge?"edge":"pending",edge, moved:false};
  canvas.setPointerCapture?.(event.pointerId);
  event.preventDefault();
}
function handleGraphPointerMove(canvas,event) {
  const g=graphPointerGesture;if(!g||g.canvas!==canvas||g.pointerId!==event.pointerId)return;
  const pos=graphPlyAtPointer(canvas,event);
  if(Math.abs(pos.x-g.startX)>4)g.moved=true;
  if(g.mode==="pending"&&g.moved){g.mode="range";moveRangeSelection={start:Math.min(g.startPly,pos.ply),end:Math.max(g.startPly,pos.ply)};}
  else if(g.mode==="range"&&moveRangeSelection){moveRangeSelection={start:Math.min(g.startPly,pos.ply),end:Math.max(g.startPly,pos.ply)};}
  else if(g.mode==="edge"&&moveRangeSelection){
    const maxPly=Math.max(0,currentAnalysisPath().length-1),ply=Math.max(0,Math.min(maxPly,pos.ply));
    moveRangeSelection=g.edge==="start"?{start:Math.min(ply,moveRangeSelection.end),end:moveRangeSelection.end}:{start:moveRangeSelection.start,end:Math.max(ply,moveRangeSelection.start)};
  }
  if(g.mode!=="pending"){drawWinrateGraph();updateAnalysisRangeControls();}
}
function handleGraphPointerUp(canvas,event) {
  const g=graphPointerGesture;if(!g||g.canvas!==canvas||g.pointerId!==event.pointerId)return;
  if((g.mode==="pending"||g.mode==="edge")&&!g.moved&&g.hit)navigateToAnalysisNode(g.hit.nodeId);
  graphPointerGesture=null;
  if(g.mode!=="pending"){drawWinrateGraph();updateAnalysisRangeControls();}
  canvas.releasePointerCapture?.(event.pointerId);
}
function cancelGraphPointerGesture(canvas,event) {
  const g=graphPointerGesture;if(!g||g.canvas!==canvas||g.pointerId!==event.pointerId)return;
  graphPointerGesture=null;
  canvas.releasePointerCapture?.(event.pointerId);
  drawWinrateGraph();updateAnalysisRangeControls();
}

function showAnalysisSpoilerNotice() {
  if (!ui.analysisSpoilerNotice || ui.showRecommendedMoves.checked) return;
  ui.analysisSpoilerNotice.hidden = false;
  if (analysisSpoilerNoticeTimer !== null) clearTimeout(analysisSpoilerNoticeTimer);
  analysisSpoilerNoticeTimer = setTimeout(() => {
    ui.analysisSpoilerNotice.hidden = true;
    analysisSpoilerNoticeTimer = null;
  }, 4000);
}

function showAnalysis(result, label, modeAtStart, nodeAtStart, networkId = null) {
  const candidates = modeAtStart === "humanSL"
    ? policyOverlay(result.humanPolicy || result.policy, tree.boardSize)
    : kataGoCandidateOverlay(result.cand || [], tree.boardSize);
  if (modeAtStart !== "humanSL") {
    storeKataGoEvaluation(nodeAtStart, result, networkId);
    nodeAtStart.analysis.candidates = candidates;
  }
  latestHeat = ui.showRecommendedMoves.checked ? candidates : [];
  ui.analysisSummary.textContent = modeAtStart === "humanSL"
    ? `${label} complete. The board shows the Human SL policy distribution only when recommended-move spoilers are enabled; Human SL does not provide win-rate or score estimates.`
    : ui.showRecommendedMoves.checked
      ? `${label} complete. Recommended next moves are shown on the board.`
      : `${label} complete. Candidate recommendations are saved for this position. Turn on “Show recommended next moves on board (spoiler)” to reveal them.`;
  ui.scorePanel.hidden = true;
  drawBoard();
  drawWinrateGraph();
}
function clockExpired() {
  if (!tree || gameClock.config.mode === "off" || gameClock.paused || gameClock.flaggedColor) return;
  const color = current().nextColor;
  if (!clockMoveAllowed(gameClock, color, performance.now())) {
    gameClock = flagGameClock(gameClock, color);
    autoAiPaused = true; syncAutoPlayControl();
    cancelAutomaticSearch(`${color === "B" ? "Black" : "White"} ran out of time. The clock is flagged; resume only after starting a new game or correcting the time control.`);
    setStatus(`${color === "B" ? "Black" : "White"} ran out of time.`, "error");
    updateClockUI();
  }
}
function updateClockUI() {
  if (!tree) return;
  const now = performance.now();
  for (const [color, key, panel, time, detail] of [
    ["B", "black", ui.blackClock, ui.blackTime, ui.blackClockDetail],
    ["W", "white", ui.whiteClock, ui.whiteTime, ui.whiteClockDetail],
  ]) {
    const readout = clockReadout(gameClock, color, now);
    panel.classList.toggle("active", readout.active);
    panel.classList.toggle("flagged", readout.flagged);
    time.textContent = readout.milliseconds === null ? "--:--" : formatClock(readout.milliseconds);
    detail.textContent = readout.milliseconds === null ? "Untimed" : readout.detail;
  }
  ui.clockPause.disabled = gameClock.config.mode === "off" || Boolean(gameClock.flaggedColor);
  ui.clockPause.textContent = gameClock.paused ? "Resume clock" : "Pause clock";
}
function formatClock(ms) {
  const totalSeconds = Math.ceil(Math.max(0, ms) / 1000);
  const hours = Math.floor(totalSeconds / 3600), minutes = Math.floor((totalSeconds % 3600) / 60), seconds = totalSeconds % 60;
  return hours > 0 ? `${hours}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}` : `${minutes}:${String(seconds).padStart(2, "0")}`;
}
function syncClockToPosition() {
  if (gameClock.config.mode === "off" || !tree) return;
  gameClock = { ...pauseGameClock(gameClock, performance.now()), activeColor: current().nextColor, startedAt: null, elapsedThisTurnMs: 0, paused: true };
  updateClockUI();
}
function startNew() {
  hideBoardPassToast(); cancelAllHoldPasses();
  if (busy) return;
  searchGeneration++;
  try {
    applySettingsToMeta();
    if (!metadata.komiKnown || !Number.isFinite(metadata.komi) || Math.abs(metadata.komi) > 100 || !Number.isInteger(metadata.komi * 2))
      throw new Error("Enter a valid half-point komi before starting a new game.");
    const nextTree = createPlayGame({ boardSize: Number(ui.boardSize.value), ...metadata, firstToMove: ui.firstToMove.value });
    scoringHistory = inferScoringHistory(nextTree);
    nextTree.metadata = { ...metadata, scoringHistory };
    metadata.scoringHistory = scoringHistory;
    historyDialogHandled = true; pendingScoreFromEndgame = false; pendingAgaFinalWhitePass = false; endgameOfferOpen = false; endgamePromptNodeId = null; endgamePromptedNodes.clear();
    ui.endgamePrompt.hidden = true; ui.endgameContinue.disabled = false; ui.scoringHistoryDialog.hidden = true;
    const nextClock = createGameClock(selectedClockConfig(), getGameTreeNode(nextTree).nextColor, performance.now());
    tree = nextTree;
    latestHeat = []; clearOwnership(); editingBoard = false; boardEditMode = "cycle"; moveRangeSelection=null; areaSelectionMode=false; boardAreaSelection=null; boardPointerGesture=null; syncEditControls();
    ui.analysisSummary.textContent = "No analysis yet."; ui.scoreSummary.textContent = "Not calculated."; ui.scorePanel.hidden = true;
    gameClock = nextClock;
    autoAiPaused = true;
    drawBoard();
    const clockLabel = selectedClockLabel();
    setStatus(`${metadata.handicap ? `${metadata.handicap} handicap stones placed; White plays next. ` : "New game ready. "}${clockLabel}. AI is paused; press Start AI when you want automatic play.`, "success");
    syncAutoPlayControl();
    if (hasAssignedAiPlayer()) showBoardNotice("Press Start AI button to begin play.");
  } catch (error) { setStatus(error.message, "error"); }
}
function hitTest(event) {
  const rect = ui.board.getBoundingClientRect(), { n, size, pad, step } = geometry();
  const sx = ui.board.width / rect.width, sy = ui.board.height / rect.height;
  const x = (event.clientX - rect.left) * sx, y = (event.clientY - rect.top) * sy;
  const displayCol = Math.round((x - pad) / step), displayRow = Math.round((y - pad) / step);
  if (displayRow < 0 || displayRow >= n || displayCol < 0 || displayCol >= n || Math.hypot(x - (pad + displayCol * step), y - (pad + displayRow * step)) > step * 0.49) return null;
  return inverseTransformBoardPoint(displayRow, displayCol, n, boardOrientation);
}
function play(color, move, source = "Human", { force = false, bypassClock = false, suppressEndgamePrompt = false, suppressSchedule = false } = {}) {
  if (busy && !force) return null;
  if (endgameOfferOpen && !force) return null;
  if (!force && current()?.agaGameFinalized) {
    setStatus("This AGA game has been finalized. Undo to an earlier position to explore another continuation, or start a new game.", "error");
    return null;
  }
  if (!force && (metadata.rules === "aga-territory" || metadata.rules === "aga-area") && endgameOfferState(tree, metadata.rules).agaDisputeFinal) {
    setStatus("The AGA dispute procedure has ended this game. Review the score or start a new game; no further moves may be played.", "error");
    return null;
  }
  try {
    const moveTimestamp = performance.now();
    if (!bypassClock && !clockMoveAllowed(gameClock, color, moveTimestamp)) {
      gameClock = flagGameClock(gameClock, color); updateClockUI();
      throw new Error(`${color === "B" ? "Black" : "White"} has no time remaining.`);
    }
    const nodesBeforeMove = tree.nodes.length;
    const node = appendGameTreeMove(tree, color, move, source);
    const moveWasCreated = tree.nodes.length > nodesBeforeMove;
    if (!bypassClock) gameClock = completeClockMove(gameClock, color, node.nextColor, moveTimestamp);
    else if (gameClock.config.mode !== "off") {
      // AGA Rule 11's balancing White pass is a procedural final move, not a
      // move made during a player's thinking time. Keep the clock stopped.
      gameClock = { ...gameClock, activeColor: node.nextColor, startedAt: null,
        elapsedThisTurnMs: 0, paused: true };
      updateClockUI();
    }
    latestHeat = []; clearOwnership();
    ui.analysisSummary.textContent = "No analysis recorded for this position yet.";
    ui.scorePanel.hidden = true;
    drawBoard();
    if (move !== null && moveWasCreated) playStonePlacementSound();
    if (move === null) showBoardPassToast(color, node.consecutivePasses);
    setStatus(`${source}: ${color === "B" ? "Black" : "White"} ${move ? `played ${"ABCDEFGHJKLMNOPQRST"[move[1]]}${tree.boardSize - move[0]}` : "passed"}. ${node.nextColor === "B" ? "Black" : "White"} to play.`, node.consecutivePasses >= 2 ? "success" : "");
    if (physicalController?.active && physicalController.mode === "play" && source !== "Physical board" && source !== "Human")
      void physicalController.announceEngineMove(node, source);
    if (!suppressEndgamePrompt) maybeOfferEndgameScore(node);
    if (!suppressSchedule) scheduleAutomaticMove();
    return node;
  } catch (error) { setStatus(error.message, "error"); return null; }
}
async function runFullGameAnalysis() {
  if (!tree || busy || editingBoard) return;
  const treeAtStart = tree;
  const selectedNodeId = tree.currentId;
  const selectedRangeAtStart = moveRangeSelection ? { ...moveRangeSelection } : null;
  const selectedPath = currentAnalysisPath();
  const nodes = selectedRangeAtStart
    ? selectedPath.slice(selectedRangeAtStart.start, selectedRangeAtStart.end + 1)
    : analysisNodesForGame(treeAtStart);
  if (!nodes.length) return;
  const boardSizeAtStart = treeAtStart.boardSize;
  const rulesAtStart = ui.rules.value;
  const baseKomiAtStart = Number(metadata.komi);
  const historyAtStart = scoringHistory || inferScoringHistory(treeAtStart, metadata);
  const networkIdAtStart = selectedAnalysisNetwork();
  const settingsNow = selectedAnalysisSettings(networkIdAtStart);
  const generation = ++searchGeneration;
  activeSearchKind = "analysis-all";
  activeSearchAutomatic = false;
  let completed = 0, currentResult = null;
  setBusy(true);
  try {
    await ensureStandardNetwork(networkIdAtStart);
    if (generation !== searchGeneration) return;
    const engineLabel = modelCatalog[networkIdAtStart].label;
    for (let index = 0; index < nodes.length; index++) {
      if (generation !== searchGeneration) return;
      if (tree !== treeAtStart || treeAtStart.boardSize !== boardSizeAtStart)
        throw new Error("The game changed during whole-game analysis. Remaining positions were not analyzed.");
      const node = nodes[index];
      const moveNumber = gameTreePath(treeAtStart, node.id).length;
      ui.analysisSummary.textContent = `Analyzing ${moveNumber === 0 ? "starting position" : `move ${moveNumber}`} · position ${index + 1} of ${nodes.length} · KataGo ${engineLabel}…`;
      setStatus(`${selectedRangeAtStart ? "Analyzing selected positions" : "Analyzing the complete game"} with KataGo ${engineLabel} · position ${index + 1}/${nodes.length}${nodes.length > 1 ? ` · move ${moveNumber}` : " · starting position"}.`);
      // AGA-territory pass-stone compensation depends on the evaluated node's
      // own root-to-node path, not whichever variation happens to be selected.
      const positionKomi = engineKomiForPosition(treeAtStart, rulesAtStart, baseKomiAtStart, historyAtStart, node.id);
      const nodePosition = encodeKataGoPosition(treeAtStart, node.id, positionKomi, rulesAtStart);
      const result = await getEngine().search(nodePosition, { settings: settingsNow, noPonder: true });
      if (generation !== searchGeneration) return;
      if (tree !== treeAtStart) throw new Error("The game was replaced during whole-game analysis. Remaining positions were not analyzed.");
      if (!storeKataGoEvaluation(node, result, networkIdAtStart))
        throw new Error(`KataGo did not return a valid win probability for ${moveNumber === 0 ? "the starting position" : `move ${moveNumber}`}.`);
      completed++;
      if (node.id === selectedNodeId) currentResult = result;
      drawWinrateGraph();
    }
    if (currentResult) {
      const selectedNode = getGameTreeNode(treeAtStart, selectedNodeId);
      showAnalysis(currentResult, `KataGo · ${modelCatalog[networkIdAtStart].label}`, "katago", selectedNode, networkIdAtStart);
    } else {
      latestHeat = [];
      drawBoard();
    }
    ui.analysisSummary.textContent = selectedRangeAtStart
      ? `KataGo ${engineLabel} analyzed ${completed} selected positions (moves ${selectedRangeAtStart.start}–${selectedRangeAtStart.end}) on the current variation. Other positions retain their previous evaluation status.`
      : `KataGo ${engineLabel} analyzed ${completed} positions: the starting position and every move in all game variations. The win-probability graph follows the currently selected variation.`;
    setStatus(`${selectedRangeAtStart ? "Selected-move" : "Whole-game"} analysis complete · ${completed} positions evaluated with KataGo ${engineLabel} · ${Number(currentResult?.nv || 0).toLocaleString()} visits on the selected position.`, "success");
  } catch (error) {
    if (generation === searchGeneration) {
      ui.analysisSummary.textContent = completed
        ? `Analysis stopped after ${completed} of ${nodes.length} ${selectedRangeAtStart ? "selected " : ""}positions. Completed evaluations remain available in the move tree.`
        : "Analysis did not complete.";
      drawWinrateGraph();
      setStatus(`Whole-game KataGo analysis error: ${error.message}`, "error");
    }
  } finally {
    if (generation === searchGeneration) {
      setBusy(false); activeSearchAutomatic = false;
      // An analysis pass must never commit a move as a side effect. Playing is
      // resumed explicitly, or scheduled after a real move is committed.
    }
  }
}

function selectedAreaRootMoves() {
  if (!areaSelectionMode || !boardAreaSelection) throw new Error("Select an area first: press Select area, then drag a rectangle on the board.");
  const { top, left, bottom, right } = boardAreaSelection;
  const board = current().board, moves = [];
  for (let row = top; row <= bottom; row++) for (let col = left; col <= right; col++)
    if (board[row]?.[col] === ".") moves.push(row * tree.boardSize + col);
  if (!moves.length) throw new Error("The selected area has no empty intersections. Expand the red rectangle or cancel the area selection.");
  return moves;
}
function boardPointerPoint(event) {
  const rect=ui.board.getBoundingClientRect(),{n,size,pad,step}=geometry();
  const x=(event.clientX-rect.left)*size/rect.width,y=(event.clientY-rect.top)*size/rect.height;
  const displayRow=(y-pad)/step,displayCol=(x-pad)/step;
  const [row,col]=inverseTransformBoardPoint(displayRow,displayCol,n,boardOrientation);
  return {row,col,n};
}
function boardRegionEdgesHit(point, region) {
  if(!region)return null;
  const edges={};
  if(Math.abs(point.row-(region.top-.5))<=.38)edges.top=true;
  if(Math.abs(point.row-(region.bottom+.5))<=.38)edges.bottom=true;
  if(Math.abs(point.col-(region.left-.5))<=.38)edges.left=true;
  if(Math.abs(point.col-(region.right+.5))<=.38)edges.right=true;
  return Object.keys(edges).length?edges:null;
}
function beginBoardAreaGesture(event) {
  if(!areaSelectionMode||!tree||busy||editingBoard||event.button!==0)return;
  const p=boardPointerPoint(event),edges=boardRegionEdgesHit(p,boardAreaSelection);
  const cellRow=Math.max(0,Math.min(p.n-1,Math.round(p.row))),cellCol=Math.max(0,Math.min(p.n-1,Math.round(p.col)));
  boardPointerGesture={pointerId:event.pointerId,kind:edges?"resize":"new",edges,startRow:cellRow,startCol:cellCol};
  if(!edges)boardAreaSelection={top:cellRow,bottom:cellRow,left:cellCol,right:cellCol};
  ui.board.setPointerCapture?.(event.pointerId);drawBoard();event.preventDefault();
}
function moveBoardAreaGesture(event) {
  const g=boardPointerGesture;if(!g||g.pointerId!==event.pointerId||!areaSelectionMode)return;
  const p=boardPointerPoint(event),r=Math.max(0,Math.min(p.n-1,Math.round(p.row))),c=Math.max(0,Math.min(p.n-1,Math.round(p.col)));
  if(g.kind==="new")boardAreaSelection={top:Math.min(g.startRow,r),bottom:Math.max(g.startRow,r),left:Math.min(g.startCol,c),right:Math.max(g.startCol,c)};
  else {
    const next={...boardAreaSelection},e=g.edges;
    if(e.top)next.top=Math.min(next.bottom,Math.max(0,Math.min(p.n-1,Math.round(p.row+.5))));
    if(e.bottom)next.bottom=Math.max(next.top,Math.max(0,Math.min(p.n-1,Math.round(p.row-.5))));
    if(e.left)next.left=Math.min(next.right,Math.max(0,Math.min(p.n-1,Math.round(p.col+.5))));
    if(e.right)next.right=Math.max(next.left,Math.max(0,Math.min(p.n-1,Math.round(p.col-.5))));
    boardAreaSelection=next;
  }
  drawBoard();
}
function endBoardAreaGesture(event) {
  if(!boardPointerGesture||boardPointerGesture.pointerId!==event.pointerId)return;
  ui.board.releasePointerCapture?.(event.pointerId);boardPointerGesture=null;
  if(boardAreaSelection)setStatus(`Analysis area · rows ${boardAreaSelection.top+1}–${boardAreaSelection.bottom+1}, columns ${boardAreaSelection.left+1}–${boardAreaSelection.right+1}. Analyze area will restrict KataGo’s first move to empty points inside the red rectangle; replies remain unrestricted.`);
}

async function runAnalysis(makeMove = false, { automatic = false, analyzeArea = false } = {}) {
  if (!tree || busy) return;
  let areaRootMoves = null;
  if (analyzeArea) {
    try { areaRootMoves = selectedAreaRootMoves(); }
    catch (error) { setStatus(error.message, "warning"); return; }
  }
  let searchCompleted = false;
  const treeAtStart = tree, nodeAtStart = current(), nodeIdAtStart = tree.currentId, boardSizeAtStart = tree.boardSize;
  const positionAtStart = position();
  // Move selection and position evaluation are separate jobs. Analyze always
  // invokes standard KataGo, even when the player to move is Human SL. Only an
  // actual AI move uses the assigned player's policy/search implementation.
  const assignedPlayer = analysisPlayer();
  const moveModeAtStart = assignedPlayer.kind;
  const modeAtStart = makeMove ? moveModeAtStart : "katago";
  const networkIdAtStart = makeMove
    ? (standardNetworkForPlayer(assignedPlayer.value) || "b6c96")
    : selectedAnalysisNetwork();
  const profileIdAtStart = makeMove
    ? (settingsProfileForPlayer(assignedPlayer.value, nodeAtStart.nextColor) || `katago-${networkIdAtStart}`)
    : `katago-${networkIdAtStart}`;
  const savedProfile = { ...defaultProfiles[profileIdAtStart], ...(profiles[profileIdAtStart] || {}) };
  const settingsNow = makeMove ? resolveBrowserKataGoSettings({
    strength: savedProfile.strength || "casual",
    visits: Number(savedProfile.visits || (modeAtStart === "humanSL" ? HUMAN_SL_DEFAULT_VISITS : KATAGO_DEFAULT_VISITS)),
    timeMs: Number(savedProfile.timeMs || 12000),
    threads: Number(savedProfile.threads || 8),
  }) : selectedAnalysisSettings(networkIdAtStart);
  const rankAtStart = savedProfile.rank || "5k";
  const eraAtStart = savedProfile.era || "modern";
  const generation = ++searchGeneration;
  activeSearchKind = makeMove ? "ai" : analyzeArea ? "analysis-area" : "analysis-last";
  activeSearchAutomatic = automatic;
  setBusy(true);
  if (makeMove && physicalController?.active && physicalController.mode === "play") {
    setPhysicalStatus("AI is choosing its move. The physical action will become Capture next move as soon as the AI move is committed. This does not require microphone activation; the first search may take longer while the engine/model initializes.");
  }
  try {
    await ensureStandardNetwork(networkIdAtStart);
    if (generation !== searchGeneration) return;
    if (makeMove && modeAtStart === "humanSL") { await ensureHumanNetwork(assignedPlayer.humanModelId || "humanSL"); if (generation !== searchGeneration) return; }
    if (!makeMove) {
      const activeLabel = moveModeAtStart === "humanSL" ? " · Human SL remains the move policy" : "";
      setStatus(`Analyzing ${analyzeArea ? "the selected area" : "the whole board"} with KataGo ${modelCatalog[networkIdAtStart].label}${activeLabel}…`);
    } else {
      setStatus(modeAtStart === "humanSL"
        ? (settingsNow.visits > 1
          ? `Starting Human SL · ${rankAtStart} · ${eraAtStart} · ${settingsNow.visits} visits · dual-evaluator strength-guided search…`
          : `Starting Human SL · ${rankAtStart} · ${eraAtStart} · raw policy averaged over two symmetries at T=1 · B6/C96 pass-safety…`)
        : `Starting local KataGo · ${modelCatalog[networkIdAtStart].label}…`);
    }
    let result;
    if (makeMove && modeAtStart === "humanSL") {
      result = await getEngine().searchHuman(positionAtStart, { settings: settingsNow, rank: rankAtStart, era: eraAtStart });
    } else {
      result = await getEngine().search(positionAtStart, { settings: settingsNow, noPonder: true, allowedRootMoves: !makeMove && analyzeArea ? areaRootMoves : null });
    }
    if (generation !== searchGeneration) return;
    if (tree !== treeAtStart || tree.boardSize !== boardSizeAtStart || tree.currentId !== nodeIdAtStart || current()?.id !== nodeAtStart.id)
      throw new Error("The game or selected variation changed while the engine was thinking. The stale result was discarded.");
    const analysisLabel = makeMove && modeAtStart === "humanSL"
      ? `Human SL · ${rankAtStart} · ${eraAtStart}`
      : `KataGo · ${modelCatalog[networkIdAtStart].label}`;
    showAnalysis(result, analysisLabel, modeAtStart, nodeAtStart, networkIdAtStart);
    let physicalAnnouncementActive = false;
    if (makeMove) {
      const best = Number(result.best);
      if (!Number.isInteger(best) || best < -1 || best >= boardSizeAtStart * boardSizeAtStart) throw new Error(`Engine returned an invalid move index: ${String(result.best)}.`);
      const move = best === -1 ? null : [Math.floor(best / boardSizeAtStart), best % boardSizeAtStart];
      const sourceLabel = modeAtStart === "humanSL" ? "Human SL" : `KataGo ${modelCatalog[networkIdAtStart]?.label || networkIdAtStart}`;
      const committed = play(nodeAtStart.nextColor, move, sourceLabel, { force: true });
      if (!committed) throw new Error("Engine move could not be committed to the game tree.");
      // PhysicalBoardController.announceEngineMove() sets the coordinate and
      // placement instruction synchronously before playing audio. Do not
      // overwrite that actionable instruction with the generic search status.
      physicalAnnouncementActive = Boolean(physicalController?.active && physicalController.mode === "play");
    }
    searchCompleted = true;
    if (generation === searchGeneration && !physicalAnnouncementActive) {
      const passNote = result.humanPassGuardInsufficientVisits
        ? ` KataGo suggested passing after ${result.passSafetyVisits} visits, below the 51-visit confirmation threshold; that suggestion was ignored and a non-pass Human SL policy move was sampled.`
        : "";
      const humanSearchNote = result.humanGuidedSearch
        ? ` · ${Number(result.nv) || 0}/${settingsNow.visits} visits actually completed (visit and time limits are upper bounds)`
        : "";
      setStatus(makeMove
        ? `Engine search completed · ${modeAtStart === "humanSL" ? "Human SL policy" : modelCatalog[networkIdAtStart].label}${humanSearchNote} · ${getEngine().backend || "local WASM"}.${passNote}`
        : `KataGo analysis complete · ${modelCatalog[networkIdAtStart].label} · ${Number(result.nv || 0).toLocaleString()} visits · ${getEngine().backend || "local WASM"}.`, "success");
    }
  } catch (error) {
    if (generation === searchGeneration) {
      setStatus(`${makeMove ? "Engine" : "KataGo analysis"} error: ${error.message}`, "error");
      if (makeMove && physicalController?.active && physicalController.mode === "play")
        setPhysicalStatus(`AI move failed: ${error.message} Click Start AI move to retry. Microphone activation is not required.`, "error");
    }
  } finally {
    if (generation === searchGeneration) {
      setBusy(false); activeSearchAutomatic = false;
      if (searchCompleted && makeMove) scheduleAutomaticMove();
    }
  }
}
async function runOwnershipAnalysis(purpose = "territory") {
  if (!tree || busy || editingBoard) return;
  const treeAtStart = tree, nodeAtStart = current(), nodeIdAtStart = tree.currentId, boardSizeAtStart = tree.boardSize;
  const positionAtStart = position();
  const networkId = selectedAnalysisNetwork();
  const profileId = `katago-${networkId}`;
  const savedProfile = { ...defaultProfiles[profileId], ...(profiles[profileId] || {}) };
  const settings = resolveBrowserKataGoSettings({
    strength: savedProfile.strength || "casual", visits: Number(savedProfile.visits || 250),
    timeMs: Number(savedProfile.timeMs || 12000), threads: Number(savedProfile.threads || 8),
  });
  const generation = ++searchGeneration;
  activeSearchKind = "ownership";
  setBusy(true);
  try {
    await ensureStandardNetwork(networkId);
    if (generation !== searchGeneration) return;
    setStatus("Requesting KataGo ownership: search-tree map first, with direct neural-head fallback…");
    const result = await getEngine().search(positionAtStart, { settings, noPonder: true, wantOwnership: true });
    if (generation !== searchGeneration) return;
    if (tree !== treeAtStart || tree.boardSize !== boardSizeAtStart || tree.currentId !== nodeIdAtStart || current()?.id !== nodeAtStart.id)
      throw new Error("The board changed while ownership was being estimated. The stale map was discarded.");
    if (!(result.ownership instanceof Float32Array) || result.ownership.length !== boardSizeAtStart * boardSizeAtStart)
      throw new Error("Search and direct neural ownership returned no complete map. Check worker diagnostics; this can indicate a stale engine deployment.");
    latestOwnership = result.ownership;
    latestOwnershipNodeId = nodeIdAtStart;
    latestOwnershipSource = result.ownershipSource || "tree-averaged";
    showTerritory = purpose !== "score";
    drawBoard();
    if (purpose === "score") renderScoreEstimate();
    const ownershipDescription = latestOwnershipSource === "direct-neural" ? "direct neural ownership head" : "tree-averaged search ownership";
    setStatus(`KataGo ownership map complete (${ownershipDescription}) · ${Number(result.nv || 0).toLocaleString()} visits · ${getEngine().backend || "local WASM"}.`, "success");
  } catch (error) {
    if (generation === searchGeneration) setStatus(`Territory estimate failed: ${error.message}`, "error");
  } finally {
    if (generation === searchGeneration) setBusy(false);
  }
}
function setHistoryInput(input, value) {
  input.value = Number.isInteger(value) && value >= 0 ? String(value) : "";
}
function setDefaultHistoryInputs() {
  if (!tree) return;
  const defaults = defaultScoringHistory(tree);
  setHistoryInput(ui.historyBlackPrisoners, defaults.blackPrisonersBeforeRoot);
  setHistoryInput(ui.historyWhitePrisoners, defaults.whitePrisonersBeforeRoot);
  setHistoryInput(ui.historyBlackPasses, defaults.blackPassesBeforeRoot);
  setHistoryInput(ui.historyWhitePasses, defaults.whitePassesBeforeRoot);
  setHistoryInput(ui.historyHandicap, 0);
  ui.historyKomi.value = String(defaultKomiForRules(metadata.rules));
}
function resetHistoryInputs() {
  for (const input of [ui.historyBlackPrisoners, ui.historyWhitePrisoners, ui.historyBlackPasses,
    ui.historyWhitePasses, ui.historyHandicap, ui.historyKomi]) input.value = "";
}

function openScoringHistoryDialog({ fromEndgame = false, forImport = false } = {}) {
  pendingScoreFromEndgame = Boolean(fromEndgame);
  pendingHistoryForImport = Boolean(forImport);
  ui.scoringHistoryHeading.textContent = forImport
    ? "Imported position · known history before this position"
    : "Known history before this position";
  ui.scoringHistoryExplanation.textContent = forImport
    ? "The first position may be a setup diagram rather than a complete game record. By default, the app assumes no passes, standard komi, no handicap, and that only one color captured stones as implied by the stone-count imbalance (Black started). These are editable estimates, not known facts. Use Reset to mark every value unknown, Default to restore the assumptions, or × to clear one field."
    : "By default, a non-empty starting position assumes no passes, standard komi, no handicap, and one-sided captures inferred from the stone-count imbalance (Black started). These are editable estimates, not known facts. Use Reset to mark every value unknown, Default to restore the assumptions, or × to clear one field.";
  ui.historyApply.textContent = forImport ? "Apply and continue" : "Use these known values";
  ui.historySkip.textContent = forImport ? "Continue with unknown history" : "Estimate calculable scores";
  const known = scoringHistory || inferScoringHistory(tree, metadata);
  setHistoryInput(ui.historyBlackPrisoners, known.blackPrisonersBeforeRoot);
  setHistoryInput(ui.historyWhitePrisoners, known.whitePrisonersBeforeRoot);
  setHistoryInput(ui.historyBlackPasses, known.blackPassesBeforeRoot);
  setHistoryInput(ui.historyWhitePasses, known.whitePassesBeforeRoot);
  setHistoryInput(ui.historyHandicap, known.handicap);
  ui.historyKomi.value = metadata.komiKnown === false ? "" : String(metadata.komi ?? ui.komi.value ?? 6.5);
  ui.scoringHistoryDialog.hidden = false;
  ui.scoringHistoryDialog.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  ui.historyBlackPrisoners.focus?.();
}
function readOptionalCount(input, label, maximum = 100000) {
  const raw = String(input.value ?? "").trim();
  if (!raw) return null;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0 || value > maximum)
    throw new Error(`${label} must be a whole number from 0 to ${maximum}, or left blank if unknown.`);
  return value;
}
function scoringHistoryComplete(history) {
  return [history.blackPrisonersBeforeRoot, history.whitePrisonersBeforeRoot,
    history.blackPassesBeforeRoot, history.whitePassesBeforeRoot, history.handicap]
    .every(value => Number.isInteger(value) && value >= 0);
}
function finishImportedHistoryDialog({ unknown = false } = {}) {
  if (!tree || !pendingHistoryForImport) return;
  pendingHistoryForImport = false;
  pendingScoreFromEndgame = false;
  pendingAgaFinalWhitePass = false;
  historyDialogHandled = true;
  ui.scoringHistoryDialog.hidden = true;
  autoAiPaused = !pendingImportAutoStart;
  pendingImportAutoStart = true;
  syncAutoPlayControl();
  drawBoard();
  maybeOfferEndgameScore(current());
  setStatus(unknown
    ? `Imported position ready. Unknown historical counts${metadata.komiKnown ? "" : " or komi"} remain unknown; affected score totals will show N/A. The engine uses the selected ruleset's default komi only as a provisional play assumption. You can edit History later.`
    : "Imported position ready. The supplied historical counts and komi will be used for scoring and engine evaluation.", "success");
  scheduleAutomaticMove();
}
function proceedWithScoreEstimate() {
  if (!tree) return;
  // Capture this before clearing the flag: an AGA-final White pass may have
  // advanced the current node beyond the node that opened the endgame offer.
  const wasEndgameEstimate = pendingScoreFromEndgame;
  if (pendingAgaFinalWhitePass) {
    const finalPass = play("W", null, "AGA Rule 11 final White pass", { force: true, bypassClock: true, suppressEndgamePrompt: true, suppressSchedule: true });
    if (!finalPass) return;
    pendingAgaFinalWhitePass = false;
  }
  pendingScoreFromEndgame = false;
  ui.scoringHistoryDialog.hidden = true;
  historyDialogHandled = true;
  if (wasEndgameEstimate || endgamePromptNodeId === tree.currentId) endgamePromptedNodes.add(tree.currentId);
  if (wasEndgameEstimate && (metadata.rules === "aga-area" || metadata.rules === "aga-territory"))
    current().agaGameFinalized = true;
  endgameOfferOpen = false; endgameClockWasRunning = false; ui.endgamePrompt.hidden = true;
  if (currentOwnership()) renderScoreEstimate();
  else void runOwnershipAnalysis("score");
}
function applyScoringHistoryFromDialog() {
  try {
    const komiRaw = String(ui.historyKomi.value ?? "").trim();
    const komi = komiRaw === "" ? null : Number(komiRaw);
    if (komi !== null && (!Number.isFinite(komi) || Math.abs(komi) > 100 || !Number.isInteger(komi * 2)))
      throw new Error("Komi must be a half-point value between -100 and 100, or left blank if unknown.");
    scoringHistory = {
      blackPrisonersBeforeRoot: readOptionalCount(ui.historyBlackPrisoners, "White stones already captured by Black"),
      whitePrisonersBeforeRoot: readOptionalCount(ui.historyWhitePrisoners, "Black stones already captured by White"),
      blackPassesBeforeRoot: readOptionalCount(ui.historyBlackPasses, "Black passes before this position"),
      whitePassesBeforeRoot: readOptionalCount(ui.historyWhitePasses, "White passes before this position"),
      handicap: readOptionalCount(ui.historyHandicap, "Black handicap stones", 9),
      source: "user-entered-import-history",
    };
    scoringHistory.unknownFields = ["blackPrisonersBeforeRoot", "whitePrisonersBeforeRoot",
      "blackPassesBeforeRoot", "whitePassesBeforeRoot", "handicap"]
      .filter(key => scoringHistory[key] === null);
    scoringHistory.complete = scoringHistoryComplete(scoringHistory);
    metadata.scoringHistory = scoringHistory;
    metadata.handicapKnown = Number.isInteger(scoringHistory.handicap);
    metadata.handicap = metadata.handicapKnown ? scoringHistory.handicap : 0;
    if (tree) tree.handicap = metadata.handicapKnown ? scoringHistory.handicap : null;
    ui.handicap.value = String(metadata.handicap);
    if (komi !== null) metadata.komi = komi;
    else if (Number.isInteger(scoringHistory.handicap)) {
      // If the imported handicap becomes known here, update the provisional
      // engine komi to the correct handicap-game convention. Keep it unknown
      // for scoring until the user explicitly supplies or confirms KM.
      metadata.komi = Number(defaultKomiForSelectedRules());
    }
    metadata.komiKnown = komi !== null;
    ui.komi.value = komi === null ? "" : String(komi);
    if (tree) tree.metadata = { ...(tree.metadata || {}), ...metadata, scoringHistory };
    if (pendingHistoryForImport) finishImportedHistoryDialog({ unknown: !scoringHistory.complete || !metadata.komiKnown });
    else proceedWithScoreEstimate();
  } catch (error) { setStatus(error.message, "error"); }
}
function formatScoreNumber(value) { return Number(value).toFixed(1); }
function makeScoreCell(value, className = "") {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  cell.textContent = value;
  return cell;
}
function scoreBreakdownText(row, score, history) {
  const lines = [];
  const count = value => Number.isInteger(value) && value >= 0 ? String(value) : "unknown";
  if (row.kind === "area") {
    lines.push(`Black: ${row.blackStones} living stones + ${row.blackTerritory} territory = ${row.blackStones + row.blackTerritory} area.`);
    lines.push(`White: ${row.whiteStones} living stones + ${row.whiteTerritory} territory = ${row.whiteStones + row.whiteTerritory} area.`);
    lines.push(`Captured stones are not added to area scoring. Recorded captures on this line: Black ${row.recordedCapturesBlack}; White ${row.recordedCapturesWhite}.`);
  } else {
    if (Number.isInteger(row.capturedBlack) && Number.isInteger(row.capturedWhite)) {
      lines.push(`Black: ${row.blackTerritory} territory + ${row.capturedBlack} prisoners = ${row.blackTerritory + row.capturedBlack} before komi.`);
      lines.push(`White: ${row.whiteTerritory} territory + ${row.capturedWhite} prisoners = ${row.whiteTerritory + row.capturedWhite} before komi.`);
    } else {
      lines.push(`Territory estimate: Black ${row.blackTerritory}; White ${row.whiteTerritory}. Complete prisoner totals are unavailable because pre-position captures are unknown.`);
    }
    lines.push(`Black prisoners: ${count(row.historicalPrisonersBlack)} before this position + ${row.recordedCapturesBlack} captured on this line + ${row.estimatedDeadWhite} estimated dead White stones = ${count(row.capturedBlack)}.`);
    lines.push(`White prisoners: ${count(row.historicalPrisonersWhite)} before this position + ${row.recordedCapturesWhite} captured on this line + ${row.estimatedDeadBlack} estimated dead Black stones = ${count(row.capturedWhite)}.`);
  }
  if (row.passStonesIncluded || row.passStonesTracked) {
    lines.push(`Passes: Black ${count(row.historicalPassesBlack)} before this position + ${row.pathPassesBlack} on this line; White ${count(row.historicalPassesWhite)} before this position + ${row.pathPassesWhite} on this line.`);
    if (Number.isInteger(row.passStonesBlack) && Number.isInteger(row.passStonesWhite)) {
      lines.push(`Pass stones received: Black ${row.passStonesBlack} (from White passes); White ${row.passStonesWhite} (from Black passes).${row.passStonesIncluded ? " Added to the AGA territory totals." : " Tracked for AGA procedure; not added to the AGA area totals."}`);
    } else {
      lines.push(`Complete pass-stone balances are unavailable because historical pass totals are unknown. Current-line passes are shown above.${row.passStonesTracked ? " AGA area records pass stones procedurally but does not add them to area totals." : " AGA territory adds each received pass stone to its territory total."}`);
    }
    if (history.projectedAgaFinalWhitePass) lines.push("The AGA comparison projects the Rule 11 final White pass because Black passed last. In a non-AGA game it is shown for comparison only; it is not inserted into that game's move tree.");
    if (history.agaDisputeFinal) lines.push("After play resumed following an earlier two-pass offer, a later pair of consecutive passes ended the AGA dispute. All remaining stones are deemed alive and stay on the board; they are not removed or converted into prisoners.");
  } else if (row.kind === "territory") lines.push("Pass stones are not counted under Japanese territory scoring.");
  else lines.push("Pass stones are not added under Chinese area scoring.");
  lines.push(score.komiKnown
    ? `White komi: ${score.komi >= 0 ? "+" : "−"}${formatScoreNumber(Math.abs(score.komi))}.`
    : "White komi: unknown; the final score including komi is N/A.");
  lines.push(row.handicapKnown
    ? `Additional White handicap compensation (${row.handicapBonusRule}): +${formatScoreNumber(row.whiteHandicapBonus)}.`
    : row.handicapRequired
      ? `White handicap compensation (${row.handicapBonusRule}): N/A because the initial handicap count is unknown.`
      : "Additional White handicap compensation: +0.0 under this scoring method.");
  lines.push(`Neutral points: ${row.dame}.`);
  if (!row.available) lines.push(`Final total unavailable: ${row.reason}`);
  return lines.join("\n");
}

function renderScoreEstimate() {
  if (!tree || !currentOwnership()) return;
  applySettingsToMeta();
  const score = scoreAllMethods(tree, {
    komi: metadata.komiKnown === false ? null : metadata.komi, ownership: latestOwnership, history: scoringHistory,
    selectedRules: metadata.rules,
    finalizeAga: endgameOfferState(tree, "aga-territory").ready,
  });
  const confidence = score.ownershipConfidence == null ? "n/a" : `${Math.round(score.ownershipConfidence * 100)}%`;
  const ownershipDescription = latestOwnershipSource === "direct-neural" ? "direct neural ownership head" : "tree-averaged search ownership";
  const context = document.createElement("p"); context.className = "score-context";
  context.textContent = `KataGo ${ownershipDescription} · provisional.\nArea estimate (living stones + territory): Black ${score.area.blackStones} + ${score.area.blackTerritory} = ${score.area.black}; White ${score.area.whiteStones} + ${score.area.whiteTerritory} = ${score.area.white}. Territory estimate: Black ${score.area.blackTerritory}; White ${score.area.whiteTerritory}; neutral ${score.area.dame}.\nLikely dead (high-confidence model estimate): Black ${score.deadBlack}; White ${score.deadWhite}. Unresolved groups: ${score.unresolvedGroups.length}. Ownership confidence on empty points: ${confidence}.${score.agaDisputeFinal ? "\nAGA dispute-ending pass pair: all stones remaining on the board are deemed alive and retained for AGA counting." : ""}`;
  const wrapper = document.createElement("div"); wrapper.className = "score-table-wrap";
  const table = document.createElement("table"); table.className = "score-table";
  const thead = document.createElement("thead"), header = document.createElement("tr");
  for (const label of ["Scoring system", "Black", "White (incl. komi)", "White lead"]) {
    const th = document.createElement("th"); th.textContent = label; header.append(th);
  }
  thead.append(header); table.append(thead);
  const body = document.createElement("tbody");
  for (const row of score.methods) {
    const tr = document.createElement("tr"); tr.dataset.available = String(row.available);
    const labelCell = document.createElement("td");
    const label = document.createElement("strong"); label.className = "score-method-caption"; label.textContent = row.label; labelCell.append(label);
    const details = document.createElement("details");
    const summary = document.createElement("summary"); summary.textContent = row.available ? "Breakdown" : "Why N/A?"; details.append(summary);
    const breakdown = document.createElement("p"); breakdown.className = "score-breakdown";
    breakdown.textContent = scoreBreakdownText(row, score, score.history);
    details.append(breakdown); labelCell.append(details); tr.append(labelCell);
    if (!row.available) {
      tr.append(makeScoreCell("N/A", "score-na"), makeScoreCell("N/A", "score-na"), makeScoreCell("N/A", "score-na"));
    } else {
      const outcome = Math.abs(row.lead) < 0.05 ? "Tie" : `${row.lead > 0 ? "White" : "Black"} +${Math.abs(row.lead).toFixed(1)}`;
      tr.append(makeScoreCell(formatScoreNumber(row.black)), makeScoreCell(formatScoreNumber(row.white)), makeScoreCell(outcome, "score-lead"));
    }
    body.append(tr);
  }
  table.append(body); wrapper.append(table);
  const footer = document.createElement("p"); footer.className = "score-context";
  const known = score.history;
  const unknown = [];
  if (!known.capturesKnown) unknown.push("pre-position prisoner counts");
  if (!known.passesKnown) unknown.push("pre-position pass counts");
  if (!known.handicapKnown) unknown.push("initial handicap count");
  if (!score.komiKnown) unknown.push("game komi");
  footer.textContent = `${unknown.length ? `Unknown: ${unknown.join(", ")}. Methods requiring those facts show N/A.` : "Historical prisoner, pass, handicap and komi inputs are complete for the imported/setup root."}\nOnly the selected root-to-current variation is counted; alternative SGF branches and undone continuations are excluded. All rows share the selected ruleset's KataGo ownership estimate; each row applies its own prisoner, pass-stone and handicap-counting formula. The estimate removes only high-confidence likely-dead groups except after an AGA resumed-dispute ending, where Rule 10 deems all remaining stones alive. Ambiguous groups, seki and Japanese encore need human agreement or actual cleanup play and are not formally adjudicated here.`;
  ui.scoreSummary.replaceChildren(context, wrapper, footer);
  ui.scorePanel.hidden = false;
  ui.scorePanel.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  if (endgamePromptNodeId === tree.currentId || pendingScoreFromEndgame) {
    endgamePromptedNodes.add(tree.currentId);
    endgameOfferOpen = false; ui.endgamePrompt.hidden = true; pendingScoreFromEndgame = false;
  }
}
function maybeOfferEndgameScore(node = current()) {
  if (!tree || !node) return false;
  if (node.agaGameFinalized) { endgameOfferOpen = false; ui.endgamePrompt.hidden = true; updateTerritoryUI(); syncEditControls(); return false; }
  const state = endgameOfferState(tree, metadata.rules);
  if (!state.ready || endgamePromptedNodes.has(node.id)) {
    if (node.id === endgamePromptNodeId || !state.ready) { endgameOfferOpen = false; ui.endgamePrompt.hidden = true; ui.endgameContinue.disabled = false; }
    updateTerritoryUI(); syncEditControls(); return false;
  }
  const sameOpenPrompt = endgameOfferOpen && endgamePromptNodeId === node.id;
  endgameOfferOpen = true; endgamePromptNodeId = node.id;
  if (!sameOpenPrompt && gameClock.config.mode !== "off" && !gameClock.paused) {
    gameClock = pauseGameClock(gameClock, performance.now());
    endgameClockWasRunning = true;
    updateClockUI();
  } else if (!sameOpenPrompt) endgameClockWasRunning = false;
  ui.endgameContinue.disabled = !state.canResume;
  ui.endgamePromptNote.textContent = state.agaDisputeFinal
    ? "The players resumed after an earlier two-pass offer and have now passed again. Under AGA Rule 10, all remaining stones are deemed alive and stay on the board. If Black passed last, AGA Rule 11 still requires White’s final pass; it is recorded only when you confirm scoring."
    : state.requiresAgaWhitePass
      ? "Both players have passed, but Black passed last. If you finalize this AGA game, AGA Rule 11 requires White to make the final move (an additional pass). Continue playing resumes the game instead."
      : state.isAga
        ? "Both players have passed. Review the estimates now, or continue playing to resolve disputed groups or play more endgame moves. Continuing records that the AGA dispute procedure resumed; a later pair of passes ends it under Rule 10."
        : "Both players have passed. Review the estimates now, or continue playing if you want to dispute dead stones or play more endgame moves. Continuing simply resumes this game; a later pair of passes offers scoring again. The AGA comparison projects White’s required final pass if Black passed last.";
  ui.endgameScore.textContent = state.agaDisputeFinal ? "Score with stones left on board" : "Estimate all four scores";
  ui.endgamePrompt.hidden = false;
  ui.scorePanel.hidden = true;
  updateTerritoryUI(); syncEditControls();
  return true;
}
function estimateScore({ fromEndgame = false } = {}) {
  if (!tree || busy || editingBoard) return;
  pendingScoreFromEndgame = Boolean(fromEndgame);
  const endgame = endgameOfferState(tree, metadata.rules);
  if (endgame.requiresAgaWhitePass && (metadata.rules === "aga-area" || metadata.rules === "aga-territory"))
    pendingAgaFinalWhitePass = true;
  if (!historyDialogHandled) { openScoringHistoryDialog({ fromEndgame }); return; }
  proceedWithScoreEstimate();
}
function continueAfterPasses() {
  const state = endgameOfferState(tree, metadata.rules);
  if (!state.canResume) return;
  const nodeId = endgamePromptNodeId;
  if (nodeId) {
    endgamePromptedNodes.add(nodeId);
    // Only mark an AGA dispute if the selected game is actually being played
    // under AGA rules. In Japanese/Chinese games, Continue simply resumes play.
    if (state.isAga) {
      const resumedNode = getGameTreeNode(tree, nodeId);
      resumedNode.agaDisputeResumed = true;
      // AGA Rule 10 resumes with the opponent of the last player to pass.
      // The game tree already has that color in nextColor; preserve it in the
      // clock as well (it is normally Black in an even game, but not always).
      gameClock = { ...gameClock, activeColor: resumedNode.nextColor, startedAt: null,
        elapsedThisTurnMs: 0, paused: true };
    }
  }
  endgameOfferOpen = false; endgamePromptNodeId = null; pendingScoreFromEndgame = false;
  ui.endgamePrompt.hidden = true;
  if (endgameClockWasRunning && gameClock.paused) gameClock = resumeGameClock(gameClock, performance.now());
  endgameClockWasRunning = false;
  updateClockUI(); updateTerritoryUI(); syncEditControls();
  setStatus("Play resumed after the pass offer. The next move may be a placement or another pass.");
  scheduleAutomaticMove();
}
function scoreAfterPasses() {
  if (!tree || busy || !endgameOfferOpen || tree.currentId !== endgamePromptNodeId) return;
  const state = endgameOfferState(tree, metadata.rules);
  pendingAgaFinalWhitePass = Boolean(state.requiresAgaWhitePass && (metadata.rules === "aga-area" || metadata.rules === "aga-territory"));
  estimateScore({ fromEndgame: true });
}

function toggleTerritoryMap() {
  if (!tree || busy || editingBoard) return;
  if (!currentOwnership()) { void runOwnershipAnalysis("territory"); return; }
  showTerritory = !showTerritory;
  drawBoard();
}

function cancelAutomaticSearch(message) {
  if (!busy || activeSearchKind !== "ai" || !activeSearchAutomatic) return;
  const stoppedGeneration = ++searchGeneration;
  activeSearchAutomatic = false;
  void engine?.stop();
  setBusy(false);
  if (message) setStatus(message);
  return stoppedGeneration;
}
async function pauseAndStopAiSearch(message = AI_PAUSED_BOARD_NOTICE) {
  autoAiPaused = true;
  if (hasAssignedAiPlayer()) showBoardNotice(AI_PAUSED_BOARD_NOTICE);
  if (!busy || activeSearchKind !== "ai") {
    syncAutoPlayControl(); syncHoldPassControls();
    setStatus("Automatic AI play paused.");
    return;
  }
  const generation = ++searchGeneration;
  activeSearchKind = "ai-stopping";
  activeSearchAutomatic = false;
  syncAutoPlayControl(); syncHoldPassControls();
  try { await engine?.stop(); }
  catch (error) { if (generation === searchGeneration) setStatus(`Engine stop reported: ${error.message}`, "error"); }
  if (generation === searchGeneration) {
    setBusy(false);
    setStatus(message, "success");
  }
}
async function stopAnalysisSearch() {
  if (!busy || !["analysis-last", "analysis-area", "analysis-all", "ownership"].includes(activeSearchKind)) return;
  const generation = ++searchGeneration;
  const wasFullGame = activeSearchKind === "analysis-all";
  const wasOwnership = activeSearchKind === "ownership";
  activeSearchAutomatic = false;
  activeSearchKind = "analysis-stopping";
  ui.analysisStop.disabled = true;
  ui.analysisStop.title = "Stopping analysis…";
  // Invalidate the awaiting search before requesting stop; any late response is ignored.
  try { await engine?.stop(); }
  catch (error) { if (generation === searchGeneration) setStatus(`Analysis stop reported: ${error.message}`, "error"); }
  if (generation === searchGeneration) {
    setBusy(false);
    ui.analysisStop.title = "Stop analysis";
    if (wasOwnership) {
      ui.analysisSummary.textContent = "Territory analysis stopped. No new ownership map was applied.";
      setStatus("KataGo ownership analysis stopped.", "success");
    } else {
      drawWinrateGraph();
      ui.analysisSummary.textContent = wasFullGame
        ? "Analysis stopped. Completed move evaluations remain available in the game tree."
        : "Analysis stopped before the current position was evaluated.";
      setStatus("KataGo analysis stopped.", "success");
    }
  }
}
function scheduleAutomaticMove() {
  if (autoScheduled || autoAiPaused || busy || endgameOfferOpen || !tree || gameTreePath(tree).length >= 500 || !isAiPlayer(player(current().nextColor))) return;
  autoScheduled = true;
  queueMicrotask(() => {
    autoScheduled = false;
    if (!autoAiPaused && !busy && !endgameOfferOpen && tree && isAiPlayer(player(current().nextColor))) void runAnalysis(true, { automatic: true });
  });
}
async function toggleAutoPause() {
  if (!tree || (!isAiPlayer(player("B")) && !isAiPlayer(player("W")))) {
    syncAutoPlayControl(); return;
  }
  if (busy && activeSearchKind === "ai-stopping") return;
  // An in-flight AI search always means this control is a Stop/Pause action,
  // including a one-shot AI move started while automatic play was paused.
  if (busy && activeSearchKind === "ai") {
    await pauseAndStopAiSearch();
    return;
  }
  if (!autoAiPaused) {
    await pauseAndStopAiSearch();
  } else {
    autoAiPaused = false;
    syncAutoPlayControl(); syncHoldPassControls();
    if (distractionFree) showBoardNotice(AI_RESUMED_BOARD_NOTICE);
    setStatus("Automatic AI play resumed. The current player and selected network will be used.", "success");
    scheduleAutomaticMove();
  }
}
function undo() {
  if (!tree || busy || current().parentId === null) return;
  if (!endPhysicalSessionForGameTreeChange("Undoing a move")) return;
  autoAiPaused = true;
  searchGeneration++; const node = current();
  endgameOfferOpen = false; endgameClockWasRunning = false; ui.endgamePrompt.hidden = true;
  navigateGameTree(tree, node.parentId); latestHeat = []; clearOwnership(); ui.scorePanel.hidden = true;
  syncClockToPosition(); drawBoard(); syncAutoPlayControl(); maybeOfferEndgameScore(current()); setStatus("Moved back one ply; the old continuation remains in the variation tree. Clock paused while reviewing.");
}
function redo() {
  if (!tree || busy || current().children.length === 0) return;
  if (!endPhysicalSessionForGameTreeChange("Redoing a move")) return;
  autoAiPaused = true;
  searchGeneration++; const node = current();
  endgameOfferOpen = false; endgameClockWasRunning = false; ui.endgamePrompt.hidden = true;
  navigateGameTree(tree, node.children[0]); latestHeat = []; clearOwnership(); ui.scorePanel.hidden = true;
  syncClockToPosition(); drawBoard(); syncAutoPlayControl(); maybeOfferEndgameScore(current()); setStatus("Moved forward along the first saved continuation. Clock paused while reviewing.");
}
function downloadSgf() {
  if (!tree) return;
  applySettingsToMeta();
  const sgf = serializePlaySgf(tree, metadata);
  const blob = new Blob([sgf], { type: "application/x-go-sgf;charset=utf-8" }), url = URL.createObjectURL(blob), anchor = document.createElement("a");
  anchor.href = url; anchor.download = `go-${tree.boardSize}x${tree.boardSize}.sgf`; anchor.click(); URL.revokeObjectURL(url);
}
async function copySgf() {
  if (!tree) return;
  try {
    if (!navigator.clipboard?.writeText) throw new Error("Clipboard API is unavailable; use Export SGF.");
    await navigator.clipboard.writeText(serializePlaySgf(tree, metadata)); setStatus("SGF copied to clipboard.", "success");
  } catch (error) { setStatus(error.message, "error"); }
}
function bounceEditIcon() {
  ui.editBoardIcon.classList.remove("edit-icon-bounce");
  void ui.editBoardIcon.offsetWidth;
  ui.editBoardIcon.classList.add("edit-icon-bounce");
}
function setEditingBoard(enabled) {
  if (busy || !tree) return;
  editingBoard = Boolean(enabled);
  if (editingBoard) {
    areaSelectionMode = false; boardAreaSelection = null; boardPointerGesture = null;
    endgameOfferOpen = false; ui.endgamePrompt.hidden = true;
    autoAiPaused = true;
    if (gameClock.config.mode !== "off" && !gameClock.paused) gameClock = pauseGameClock(gameClock, performance.now());
    boardEditMode = "cycle";
    ui.editNextPlayer.value = current().nextColor;
    ui.scorePanel.hidden = true;
    setStatus(`Board editing is active. Choose who plays next independently of stone counts, then edit intersections. Setup edits create a new root and clear the old move/capture history. ${ui.editNextPlayer.value === "B" ? "Black" : "White"} is currently selected to play next.`);
  } else {
    boardEditMode = "cycle";
    const resumeLabel = gameTreePath(tree).length === 0 ? "Start AI" : "Resume AI";
  setStatus(`Board editing closed. Automatic AI play remains paused; use ${resumeLabel} when ready.`);
  }
  syncEditControls();
  // Re-run the keyframe on both entry and exit, so the pencil/check icon visibly
  // bounces back to its resting pencil state when Edit board is toggled off.
  ui.editBoardIcon.classList.remove("edit-icon-bounce");
  void ui.editBoardIcon.offsetWidth;
  ui.editBoardIcon.classList.add("edit-icon-bounce");
  updateClockUI(); drawBoard(); syncAutoPlayControl();
  if (!editingBoard) maybeOfferEndgameScore(current());
}
function replaceEditedSetup(board, nextColor) {
  if (!tree || !["B", "W"].includes(nextColor)) throw new Error("Choose Black or White to play next.");
  applySettingsToMeta(); metadata.handicap = 0; metadata.handicapKnown = false; ui.handicap.value = "0";
  metadata.komi = Number(defaultKomiForRules(metadata.rules, 0)); metadata.komiKnown = true; ui.komi.value = String(metadata.komi);
  // A manual setup is a new root, not a continuation of the previous game's
  // historical prisoners/passes. Clear those values before inference.
  delete metadata.scoringHistory;
  tree = createGameTree(board.map(row => [...row]), nextColor);
  tree.handicap = null; tree.metadata = { ...metadata, handicap: 0, handicapKnown: false };
  scoringHistory = inferScoringHistory(tree, { handicap: 0, handicapKnown: false });
  tree.metadata.scoringHistory = scoringHistory; metadata.scoringHistory = scoringHistory;
  historyDialogHandled = scoringHistory.complete; endgameOfferOpen = false; endgamePromptNodeId = null; endgameClockWasRunning = false; endgamePromptedNodes.clear(); ui.endgamePrompt.hidden = true; ui.scoringHistoryDialog.hidden = true;
  latestHeat = []; clearOwnership(); ui.scorePanel.hidden = true;
  ui.analysisSummary.textContent = "Board setup changed; analyze this new position to refresh evaluations.";
  gameClock = { ...pauseGameClock(gameClock, performance.now()), activeColor: nextColor, startedAt: null, elapsedThisTurnMs: 0, paused: true };
  ui.editNextPlayer.value = nextColor;
  syncEditControls(); updateVariationTree(); updateClockUI(); drawBoard(); syncAutoPlayControl();
}
function changeEditNextPlayer() {
  if (!editingBoard || !tree || busy) return;
  const node = current(), nextColor = ui.editNextPlayer.value;
  if (!["B", "W"].includes(nextColor) || nextColor === node.nextColor) return;
  try { replaceEditedSetup(node.board, nextColor); }
  catch (error) { ui.editNextPlayer.value = node.nextColor; setStatus(error.message, "error"); return; }
  setStatus(`${nextColor === "B" ? "Black" : "White"} is now explicitly set to play next. The board stones were preserved; move and capture history was reset because this is now a setup position.`, "success");
}
function applyBoardEdit(move) {
  if (!editingBoard || !tree || busy) return;
  const [r, c] = move, node = current(), nextColor = ui.editNextPlayer.value;
  const hadStone = node.board[r][c] !== ".";
  let edited;
  try { edited = editBoardIntersection(node.board, r, c, boardEditMode); }
  catch (error) { setStatus(`${error.message} The board is unchanged.`, "error"); return; }
  if (!edited.changed) return;
  try { replaceEditedSetup(edited.board, nextColor); }
  catch (error) { setStatus(`${error.message} The board is unchanged.`, "error"); return; }
  if (!hadStone && edited.board[r][c] !== ".") playStonePlacementSound();
  const label = boardEditMode === "cycle" ? "cycled" : boardEditMode === "white" ? "set to white" : boardEditMode === "black" ? "set to black" : "deleted";
  const captured = [edited.capturedBlack ? `captured ${edited.capturedBlack} black` : "", edited.capturedWhite ? `captured ${edited.capturedWhite} white` : ""].filter(Boolean).join(" and ");
  setStatus(`Intersection ${"ABCDEFGHJKLMNOPQRST"[c]}${tree.boardSize-r} ${label}${captured ? `; ${captured}` : ""}. This is now a new setup root with ${nextColor === "B" ? "Black" : "White"} explicitly to play next; previous moves/captures were cleared.`, "success");
}
function setBoardEditMode(mode) {
  if (!editingBoard || busy || !["cycle","white","black","delete"].includes(mode)) return;
  boardEditMode = mode; syncEditControls();
  const label = { cycle: "Cycle empty / black / white", white: "Add white stones", black: "Add black stones", delete: "Delete stones" }[mode];
  setStatus(`${label} mode. Click any intersection to edit it.`);
}

function syncDistractionFreeViewportFit() {
  const root = document.documentElement;
  if (!distractionFree) {
    root.style.removeProperty("--df-frame-size");
    root.style.removeProperty("--df-top-inset");
    return;
  }

  // visualViewport tracks the genuinely visible area on mobile and during
  // browser chrome changes; innerWidth/innerHeight cover desktop/fullscreen.
  const viewport = window.visualViewport;
  const width = Number(viewport?.width) || window.innerWidth || root.clientWidth;
  const height = Number(viewport?.height) || window.innerHeight || root.clientHeight;
  let topInset = 0;
  const panel = ui.physicalSessionPanel;
  if (panel && !panel.hidden) {
    const rect = panel.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) topInset = Math.ceil(Math.max(0, rect.bottom) + 8);
  }
  const frameSize = distractionFreeFrameSize(width, height, { topInset, margin: 8 });
  root.style.setProperty("--df-frame-size", `${frameSize}px`);
  root.style.setProperty("--df-top-inset", `${topInset}px`);
}
function refreshDistractionFreeViewportFit() {
  if (!distractionFree) return;
  syncDistractionFreeViewportFit();
  requestAnimationFrame(() => { if (distractionFree) drawBoard(); });
}

// Refit for browser resizing, F11/fullscreen, device rotation, and changes to
// the floating physical-session panel (including its expanded review state).
window.addEventListener("resize", refreshDistractionFreeViewportFit, { passive: true });
window.addEventListener("orientationchange", refreshDistractionFreeViewportFit, { passive: true });
document.addEventListener("fullscreenchange", refreshDistractionFreeViewportFit);
window.visualViewport?.addEventListener("resize", refreshDistractionFreeViewportFit, { passive: true });
if (typeof ResizeObserver !== "undefined") {
  const distractionFitObserver = new ResizeObserver(refreshDistractionFreeViewportFit);
  distractionFitObserver.observe(ui.boardStage);
  distractionFitObserver.observe(ui.physicalSessionPanel);
}

function distractionFreeBoardCanPan() {
  if (!distractionFree || distractionFreeFitSize <= 0) return false;
  const viewport = ui.boardViewport.getBoundingClientRect();
  const boardSize = distractionFreeFitSize * distractionFreeZoom;
  return boardSize > viewport.width + 1 || boardSize > viewport.height + 1;
}

function applyDistractionFreeBoardView() {
  if (!distractionFree || distractionFreeFitSize <= 0) return;
  const viewport = ui.boardViewport.getBoundingClientRect();
  const boardSize = Math.round(distractionFreeFitSize * distractionFreeZoom);
  const maxPanX = Math.max(0, (boardSize - viewport.width) / 2);
  const maxPanY = Math.max(0, (boardSize - viewport.height) / 2);
  distractionFreePanX = Math.max(-maxPanX, Math.min(maxPanX, distractionFreePanX));
  distractionFreePanY = Math.max(-maxPanY, Math.min(maxPanY, distractionFreePanY));
  ui.board.style.setProperty("--df-board-size", `${boardSize}px`);
  ui.boardViewport.style.setProperty("--df-pan-x", `${distractionFreePanX}px`);
  ui.boardViewport.style.setProperty("--df-pan-y", `${distractionFreePanY}px`);
}

function scheduleMobileBoardClickSuppression() {
  suppressNextMobileDragClick = true;
  if (mobileDragClickResetTimer !== null) clearTimeout(mobileDragClickResetTimer);
  mobileDragClickResetTimer = setTimeout(() => {
    suppressNextMobileDragClick = false;
    mobileDragClickResetTimer = null;
  }, 0);
}

function clearDistractionPinchPointers() {
  distractionZoomPointers.clear();
  distractionPinchGesture = null;
  distractionPinchOccurred = false;
  distractionSingleTouchPan = null;
  distractionSingleTouchPanMoved = false;
}

function bindMobileDistractionExitGesture() {
  // A single-finger swipe reveals Exit. A second touch cancels that gesture
  // and is reserved for pinch-zoom; the side gutters remain hold-to-pass.
  document.addEventListener("pointerdown", event => {
    if (event.pointerType !== "touch" || !distractionFree) return;
    if (!event.isPrimary) { mobileDistractionExitGesture.cancel(); return; }
    const target = event.target;
    if (areaSelectionMode || !ui.boardViewport.contains(target) ||
        target.closest?.(".hold-pass-handle") || target.closest?.("#distractionExit") ||
        distractionFreeBoardCanPan()) {
      // Exit is a one-finger swipe affordance only while the whole board fits.
      // Once enlarged, a one-finger swipe is reserved for panning the board.
      mobileDistractionExitGesture.cancel();
      return;
    }
    mobileDistractionExitGesture.start({
      pointerId: event.pointerId, pointerType: event.pointerType, isPrimary: event.isPrimary,
      clientX: event.clientX, clientY: event.clientY,
    });
  }, { capture: true, passive: true });
  document.addEventListener("pointermove", event => {
    if (event.pointerType !== "touch" || !distractionFree) return;
    const revealed = mobileDistractionExitGesture.move({
      pointerId: event.pointerId, clientX: event.clientX, clientY: event.clientY,
    });
    if (revealed) ui.distractionExit.hidden = false;
  }, { capture: true, passive: true });
  document.addEventListener("pointerup", event => {
    if (event.pointerType === "touch" && mobileDistractionExitGesture.end(event.pointerId))
      scheduleMobileBoardClickSuppression();
  }, true);
  document.addEventListener("pointercancel", event => {
    if (event.pointerType === "touch") mobileDistractionExitGesture.cancel();
  }, true);
}
bindMobileDistractionExitGesture();

function bindDistractionFreePinchZoom() {
  document.addEventListener("pointerdown", event => {
    if (!distractionFree || event.pointerType !== "touch" || areaSelectionMode ||
        !ui.boardViewport.contains(event.target)) return;
    distractionZoomPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (distractionZoomPointers.size === 1 && distractionFreeBoardCanPan()) {
      // At zoom > fit, a single finger drags the board instead of revealing Exit.
      distractionSingleTouchPan = beginDistractionFreePan({
        point: { x: event.clientX, y: event.clientY },
        panX: distractionFreePanX,
        panY: distractionFreePanY,
      });
      distractionSingleTouchPan.pointerId = event.pointerId;
      distractionSingleTouchPanMoved = false;
      mobileDistractionExitGesture.cancel();
    }
    if (distractionZoomPointers.size === 2 && distractionFreeFitSize > 0) {
      distractionSingleTouchPan = null;
      distractionSingleTouchPanMoved = false;
      const [first, second] = [...distractionZoomPointers.values()];
      const startDistance = Math.hypot(second.x - first.x, second.y - first.y);
      const rect = ui.boardViewport.getBoundingClientRect();
      mobileDistractionExitGesture.cancel();
      distractionPinchGesture = startDistance >= 1 ? beginDistractionFreePinch({
        first, second,
        viewport: { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
        fitSize: distractionFreeFitSize,
        zoom: distractionFreeZoom,
        panX: distractionFreePanX,
        panY: distractionFreePanY,
      }) : null;
      // Even a two-finger tap must not become a stone-placement click.
      distractionPinchOccurred = true;
      event.preventDefault();
    } else if (distractionZoomPointers.size > 2) {
      distractionPinchGesture = null;
      mobileDistractionExitGesture.cancel();
    }
  }, { capture: true, passive: false });

  document.addEventListener("pointermove", event => {
    if (!distractionFree || event.pointerType !== "touch" ||
        !distractionZoomPointers.has(event.pointerId)) return;
    distractionZoomPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (distractionSingleTouchPan && distractionZoomPointers.size === 1 &&
        distractionSingleTouchPan.pointerId === event.pointerId) {
      const rect = ui.boardViewport.getBoundingClientRect();
      const nextPan = updateDistractionFreePan(distractionSingleTouchPan, {
        point: { x: event.clientX, y: event.clientY },
        viewport: { width: rect.width, height: rect.height },
        fitSize: distractionFreeFitSize,
        zoom: distractionFreeZoom,
      });
      distractionFreePanX = nextPan.panX;
      distractionFreePanY = nextPan.panY;
      distractionSingleTouchPanMoved ||= nextPan.moved;
      applyDistractionFreeBoardView();
      event.preventDefault();
      return;
    }
    if (!distractionPinchGesture || distractionZoomPointers.size !== 2) return;
    const [first, second] = [...distractionZoomPointers.values()];
    if (Math.hypot(second.x - first.x, second.y - first.y) < 1) {
      event.preventDefault();
      return;
    }
    const rect = ui.boardViewport.getBoundingClientRect();
    const next = updateDistractionFreePinch(distractionPinchGesture, {
      first, second,
      viewport: { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
      fitSize: distractionFreeFitSize,
      maxZoom: MAX_DISTRACTION_FREE_ZOOM,
    });
    distractionFreeZoom = next.zoom;
    distractionFreePanX = next.panX;
    distractionFreePanY = next.panY;
    applyDistractionFreeBoardView();
    event.preventDefault();
  }, { capture: true, passive: false });

  document.addEventListener("pointerup", event => {
    if (event.pointerType !== "touch" || !distractionZoomPointers.has(event.pointerId)) return;
    if (distractionSingleTouchPan?.pointerId === event.pointerId) {
      if (distractionSingleTouchPanMoved) scheduleMobileBoardClickSuppression();
      distractionSingleTouchPan = null;
      distractionSingleTouchPanMoved = false;
    }
    distractionZoomPointers.delete(event.pointerId);
    if (distractionZoomPointers.size < 2) distractionPinchGesture = null;
    if (distractionZoomPointers.size === 1 && distractionFreeBoardCanPan()) {
      // Continue with one-finger panning if the user lifts one finger after a pinch.
      const [remainingId, remainingPoint] = [...distractionZoomPointers.entries()][0];
      distractionSingleTouchPan = beginDistractionFreePan({
        point: remainingPoint,
        panX: distractionFreePanX,
        panY: distractionFreePanY,
      });
      distractionSingleTouchPan.pointerId = remainingId;
      distractionSingleTouchPanMoved = false;
    }
    if (distractionZoomPointers.size === 0) {
      if (distractionPinchOccurred) scheduleMobileBoardClickSuppression();
      distractionPinchOccurred = false;
      distractionSingleTouchPan = null;
      distractionSingleTouchPanMoved = false;
    }
  }, true);

  document.addEventListener("pointercancel", event => {
    if (event.pointerType === "touch" && distractionZoomPointers.has(event.pointerId))
      clearDistractionPinchPointers();
  }, true);
}
bindDistractionFreePinchZoom();

function toggleDistraction(force = !distractionFree) {
  mobileDistractionExitGesture.cancel();
  clearDistractionPinchPointers();
  distractionFreeZoom = 1;
  distractionFreePanX = 0;
  distractionFreePanY = 0;
  ui.distractionExit.hidden = true;
  suppressNextMobileDragClick = false;
  if (mobileDragClickResetTimer !== null) clearTimeout(mobileDragClickResetTimer);
  mobileDragClickResetTimer = null;
  distractionFree = Boolean(force);
  document.body.classList.toggle("distraction-free", distractionFree);
  ui.distractionToggle.setAttribute("aria-pressed", String(distractionFree));
  ui.distractionToggle.textContent = distractionFree ? "Exit distraction-free" : "Distraction-free";
  if (distractionFree) {
    syncDistractionFreeViewportFit();
    ui.board.focus?.();
  } else {
    cancelAllHoldPasses();
    syncDistractionFreeViewportFit();
  }
  requestAnimationFrame(() => {
    if (tree) drawBoard();
    if (distractionFree && tree) {
      const notice = distractionFreeEntryNotice();
      showBoardNotice(notice, 5200);
    }
  });
  syncHoldPassControls();
}

// The photo recognizer is embedded as a same-origin sibling page. Its narrow
// bridge returns corrected 19.34.3 results; only this module writes game-tree moves.
function setPhysicalReviewRequired(required) {
  const showComparison = Boolean(required);
  ui.physicalSessionPanel?.classList.toggle("needs-review", showComparison);
  if (ui.physicalReviewWorkspace) ui.physicalReviewWorkspace.hidden = !showComparison;
  document.body.classList.toggle("has-physical-review", showComparison);
  if (ui.physicalControls) ui.physicalControls.hidden = true;
  if (!showComparison) stopPhysicalBlink();
}
function setPhysicalStatus(message, type = "") {
  if (/^(?:Snapshot captured|Capturing photograph)\b/i.test(message)) {
    // Never leave an old photograph/overlay visible while a new frame is being
    // processed; that can make a stale board look like the pending result.
    clearPhysicalReview();
    if (ui.physicalReviewDetails) ui.physicalReviewDetails.open = false;
    if (ui.validatePhysical) ui.validatePhysical.disabled = true;
    setPhysicalReviewRequired(false);
  }
  if (ui.physicalStatus) ui.physicalStatus.textContent = message;
  if (ui.physicalSessionStatus) ui.physicalSessionStatus.textContent = message;
  syncPhysicalCaptureControl();
  setStatus(message, type || (/does not match|error/i.test(message) ? "error" : /warning|uncertain|low-confidence/i.test(message) ? "warning" : "success"));
}
function syncPhysicalCaptureControl() {
  const controller = physicalController;
  if (!ui.physicalCapture) return;
  if (!controller?.active) { ui.physicalCapture.disabled = true; return; }
  let cameraReady = false;
  try { cameraReady = Boolean(controller.bridge().cameraReady()); } catch {}
  const currentPosition = tree ? current() : null;
  const aiOwnsTurn = controller.mode === "play" && currentPosition &&
    isAiPlayer(player(currentPosition.nextColor)) && !controller.pendingEnginePlacement;
  const photoPending = Boolean(controller.pendingSnapshot);
  // The same prominent action is context-sensitive: on the AI's turn it can
  // explicitly start/retry the engine move (no camera or microphone needed);
  // on the human's turn it captures the physical reply. This also gives the
  // user a manual escape hatch if automatic AI scheduling was delayed.
  const disabled = photoPending || (aiOwnsTurn ? Boolean(busy) : !cameraReady);
  ui.physicalCapture.disabled = disabled;
  ui.physicalCapture.textContent = photoPending ? "Processing photograph…"
    : aiOwnsTurn ? (busy ? "AI thinking…" : "Start AI move")
    : "Capture next move";
  ui.physicalCapture.setAttribute("aria-label", photoPending ? "Physical-board photograph is processing"
    : aiOwnsTurn ? (busy ? "AI is thinking" : "Start the AI move") : "Capture the board after the next physical move");
  ui.physicalCapture.title = photoPending
    ? "The current photograph is still being captured, recognized or reviewed."
    : aiOwnsTurn
      ? (busy ? "The AI is thinking. The button will become Capture next move when its move is ready."
        : "Start or retry the AI move now. This does not require the microphone or camera; after the AI move, place its stone and your reply, then capture.")
      : !cameraReady
        ? "Enable the camera before capturing the next physical-board position"
        : "Capture and recognize the next physical-board position. Microphone activation is not required.";
}

function resetDetectedBoardToComparisonBaseline() {
  if (!physicalReview || !physicalController?.active) return;
  try {
    const reference = physicalController.resetReviewToComparisonBaseline();
    physicalReview.board = reference.board.map(row => [...row]);
    physicalReview.originalBoard = reference.board.map(row => [...row]);
    physicalReview.uncertain.clear();
    physicalReview.edited = true;
    setPhysicalCompareMode("new");
    refreshPhysicalCandidate();
    if (ui.physicalResetDetected) ui.physicalResetDetected.textContent = reference.kind === "after-ai-move"
      ? "Reset detected board to after-AI position" : "Reset detected board to previous photo";
    setPhysicalStatus(`Detected board reset to ${reference.label.toLowerCase()}. Add or correct only the new physical move on the right-hand board; validation updates after every edit.`, "warning");
  } catch (error) {
    ui.physicalCompareStatus.textContent = error.message;
    setPhysicalStatus(error.message, "warning");
  }
}

function configurePhotoFrame() {
  try {
    const doc = ui.photoFrame.contentDocument;
    if (!doc) return;
    if (!doc.getElementById("gbf-integrated-style")) {
      const style = doc.createElement("style"); style.id = "gbf-integrated-style";
      style.textContent = `
        body{background:#f2f4ef!important} .topbar,#gamePanel,#blankGameButton,footer{display:none!important}
        main{width:100%!important;max-width:none!important;margin:0!important;gap:12px!important}
        main>.panel{box-shadow:none!important;border-radius:10px!important}
        #debugPanel{display:none!important} .panel{padding:14px!important}
        .workarea{grid-template-columns:minmax(0,1.45fr) minmax(220px,.8fr)!important}
        #modelStatus{max-height:130px;overflow:auto}
        #gbfAdvancedDiagnostics{margin:12px 0;border:1px solid #dce3da;border-radius:9px;background:#f8faf7;padding:10px 12px}
        #gbfAdvancedDiagnostics>summary{cursor:pointer;font-weight:700;color:#34463a}
        @media(max-width:720px){.workarea,.results{grid-template-columns:1fr!important}}
      `;
      doc.head.append(style);
    }
    const result = doc.getElementById("resultPanel"), debug = doc.getElementById("debugPanel");
    if (result && debug) {
      let advanced = doc.getElementById("gbfAdvancedDiagnostics");
      if (!advanced) {
        advanced = doc.createElement("details"); advanced.id = "gbfAdvancedDiagnostics";
        const summary = doc.createElement("summary"); summary.textContent = "Advanced · recognition diagnostics and debug images";
        const note = doc.createElement("p"); note.className = "note";
        note.textContent = "Optional diagnostics from the full 19.34.3 recognition pipeline: heatmaps, geometric fits, distortion rectification, state overlays and occlusion probabilities.";
        advanced.append(summary, note);
        result.after(advanced);
        advanced.addEventListener("toggle", () => {
          debug.style.setProperty("display", advanced.open ? "block" : "none", "important");
          ui.photoFrame.style.height = advanced.open ? "min(90vh,1300px)" : "";
        });
      }
      advanced.hidden = result.hidden;
      debug.style.setProperty("display", advanced.open && !advanced.hidden ? "block" : "none", "important");
      ui.photoFrame.style.height = advanced.open && !advanced.hidden ? "min(90vh,1300px)" : "";
      // Keep the diagnostics panel immediately after the rendered SGF/review panel.
      if (advanced.previousElementSibling !== result) result.after(advanced);
    }
  } catch { /* The iframe is not yet same-origin-ready. */ }
}
function openPhotoWorkflow(mode) {
  if (physicalController?.active) endPhysicalWorkflow();
  document.body.classList.add("photo-workflow-active");
  // The recognizer iframe stays mounted in one permanent DOM parent. Only its
  // presentation changes; reparenting an iframe reloads it in Chromium and
  // would reset its camera stream/calibration between physical-board turns.
  ui.physicalSessionPanel.hidden = true;
  ui.photoEngineHost.classList.remove("expanded");
  ui.photoEngineHost.classList.add("initial");
  physicalPhotoEditorOpen = false;
  setPlayMode(mode === "record" ? "record" : mode === "play" ? "play" : "computer");
  requestedPhotoWorkflow = mode;
  photoRecognitionReady = false;
  // Reuse an already detected current photograph, but never allow the user to
  // hand off an empty/stale frame. A fresh detection-ready message re-enables
  // Done after each newly loaded photograph.
  try {
    const bridge = ui.photoFrame.contentWindow.GoBoardFellowPhotoBridge;
    bridge?.getSnapshot();
    photoRecognitionReady = Boolean(bridge);
  } catch { photoRecognitionReady = false; }
  ui.photoFirstToMove.value = "B";
  ui.photoDone.disabled = !photoRecognitionReady;
  ui.photoDone.textContent = mode === "import" ? "Done · import position" : "Done · start physical session";
  if (ui.photoWorkflowStatus) ui.photoWorkflowStatus.textContent = photoRecognitionReady
    ? "A previously detected board is ready. Review it, then click Done. Next to play defaults to Black; change it to White when appropriate."
    : "First load a photograph, select the whole photograph or four board-area corners, run recognition, and review the detected board. Done becomes available only after successful detection.";
  const blackAssigned = ui.blackPlayer.value, whiteAssigned = ui.whitePlayer.value;
  ui.physicalColor.value = blackAssigned === "human" && isAiPlayer(whiteAssigned) ? "B"
    : whiteAssigned === "human" && isAiPlayer(blackAssigned) ? "W" : "B";
  try { ui.photoFrame.contentWindow.GoBoardFellowPhotoBridge?.setPhysicalSession(mode !== "import"); } catch {}
  ui.photoWorkflowPanel.hidden = false;
  ui.physicalControls.hidden = true;
  ui.physicalColorWrap.hidden = !["import", "play"].includes(mode);
  ui.photoOpponentWrap.hidden = mode !== "import";
  ui.photoAiStartWrap.hidden = mode !== "import";
  if (mode === "import") { ui.photoOpponent.value = "ai"; ui.photoAiStart.value = "auto"; }
  syncPhotoImportOptions();
  ui.photoWorkflowHeading.textContent = mode === "import" ? "Import a physical Go position"
    : mode === "record" ? "Record a game played on a physical board" : "Play against your selected engine on a physical board";
  ui.photoWorkflowDescription.textContent = mode === "import"
    ? "Recognize and correct a photographed position, choose who plays first and which color you control. The main Play site's selected KataGo or Human SL opponent is assigned to the opposite color automatically; its network and rank settings are preserved."
    : mode === "record"
      ? "Capture the initial position, choose who plays first, then capture or say Next after every physical move. Both players are recorded in the same main SGF tree."
      : "Capture the initial position and select which color you play. The opposite color uses the currently selected KataGo or Human SL player; engine moves are spoken for placement on the physical board.";
  ui.photoDone.textContent = mode === "import" ? "Done · import position" : "Done · start physical session";
  ui.photoWorkflowPanel.scrollIntoView?.({ behavior: "smooth", block: "start" });
  configurePhotoFrame();
}

function stopPhysicalBlink() {
  if (physicalBlinkTimer !== null) {
    clearInterval(physicalBlinkTimer);
    physicalBlinkTimer = null;
  }
  if (ui.physicalCompareBlink) ui.physicalCompareBlink.textContent = "Blink comparison";
}

function setPhysicalCompareMode(mode) {
  physicalCompareMode = mode === "previous" ? "previous" : "new";
  ui.physicalComparePrevious?.classList.toggle("active", physicalCompareMode === "previous");
  ui.physicalCompareNext?.classList.toggle("active", physicalCompareMode === "new");
  if (ui.physicalCompareCanvas) ui.physicalCompareCanvas.classList.toggle("read-only", physicalCompareMode !== "new");
  drawPhysicalComparison();
}

function clearPhysicalReview() {
  stopPhysicalBlink();
  physicalCompareMode = "new";
  physicalReview = null;
  physicalReviewImage = null;
  ui.physicalEvidenceImage?.removeAttribute("src");
  ui.physicalReviewPhoto?.removeAttribute("src");
  for (const canvas of [ui.physicalReviewCanvas, ui.physicalCompareCanvas])
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  if (ui.physicalReviewStatus) ui.physicalReviewStatus.textContent = "The latest physical-board photograph and rectified position will appear here after capture.";
  if (ui.physicalCompareStatus) ui.physicalCompareStatus.textContent = "Review the detected position against the previous physical board.";
  if (ui.physicalAcceptMove) ui.physicalAcceptMove.hidden = true;
  if (ui.physicalDetectorChoices) ui.physicalDetectorChoices.hidden = true;
  if (ui.physicalReviewWorkspace) ui.physicalReviewWorkspace.hidden = true;
  document.body.classList.remove("has-physical-review");
}

function drawPhysicalReview() {
  const canvas = ui.physicalReviewCanvas, review = physicalReview;
  if (!canvas || !review || !physicalReviewImage?.complete) return;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(physicalReviewImage, 0, 0, canvas.width, canvas.height);
  const n = review.boardSize, pitch = (review.gridLast - review.gridFirst) / (n - 1);
  const radius = Math.max(4, pitch * .34);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const x = review.gridFirst + pitch * c, y = review.gridFirst + pitch * r;
    const state = review.board[r][c], original = review.originalBoard[r][c];
    if (state === "X" || state === "O") {
      context.save(); context.shadowColor = "#0008"; context.shadowBlur = 4; context.shadowOffsetY = 1;
      context.beginPath(); context.arc(x, y, radius, 0, Math.PI * 2);
      context.fillStyle = state === "X" ? "rgba(18,20,19,.94)" : "rgba(250,250,244,.97)";
      context.fill(); context.shadowColor = "transparent"; context.lineWidth = Math.max(1.5, pitch * .055);
      context.strokeStyle = state === "X" ? "#e9eee9" : "#343a36"; context.stroke(); context.restore();
    } else if (original !== ".") {
      context.beginPath(); context.arc(x, y, radius * 1.12, 0, Math.PI * 2);
      context.fillStyle = "rgba(255,247,224,.92)"; context.fill();
      context.lineWidth = Math.max(1.5, pitch * .055); context.strokeStyle = "#c87934"; context.stroke();
      context.beginPath(); context.moveTo(x - radius * .42, y); context.lineTo(x + radius * .42, y);
      context.strokeStyle = "#a34b2b"; context.lineWidth = Math.max(2, pitch * .08); context.stroke();
    }
    if (review.uncertain.has(`${r},${c}`)) {
      context.beginPath(); context.arc(x, y, radius * 1.5, 0, Math.PI * 2);
      context.lineWidth = Math.max(1.5, pitch * .06); context.strokeStyle = "#d58a25"; context.stroke();
    }
  }
}

function drawPhysicalComparison() {
  const canvas = ui.physicalCompareCanvas, review = physicalReview;
  if (!canvas || !review) return;
  const context = canvas.getContext("2d"), n = review.boardSize;
  const previous = review.previousBoard || physicalController?.lastPhysicalBoard || review.originalBoard;
  const current = physicalCompareMode === "previous" ? previous : review.board;
  const first = 44, last = 468, pitch = (last - first) / (n - 1), differences = new Set();
  try { for (const [r,c] of physicalBoardDifferences(previous, review.board)) differences.add(`${r},${c}`); } catch {}
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#d9b77e"; context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = "#49351f"; context.lineWidth = n === 19 ? 1.05 : 1.35;
  for (let i = 0; i < n; i++) {
    const q = first + i * pitch;
    context.beginPath(); context.moveTo(first, q); context.lineTo(last, q); context.stroke();
    context.beginPath(); context.moveTo(q, first); context.lineTo(q, last); context.stroke();
  }
  const star = n === 9 ? [2,6] : n === 13 ? [3,6,9] : [3,9,15];
  context.fillStyle = "#49351f";
  for (const r of star) for (const c of star) { context.beginPath(); context.arc(first+c*pitch, first+r*pitch, Math.max(2.2,pitch*.075),0,Math.PI*2); context.fill(); }
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const x = first + c*pitch, y = first + r*pitch, stone = current[r][c];
    if (stone === "X" || stone === "O") {
      context.save(); context.shadowColor = "#0008"; context.shadowBlur = Math.max(2,pitch*.1); context.shadowOffsetY = 1.5;
      context.beginPath(); context.arc(x,y,pitch*.36,0,Math.PI*2);
      context.fillStyle = stone === "X" ? "#171918" : "#fafaf5"; context.fill(); context.shadowColor = "transparent";
      context.lineWidth = Math.max(1,pitch*.045); context.strokeStyle = stone === "X" ? "#f3f4ed" : "#4a4a43"; context.stroke(); context.restore();
    }
    if (physicalCompareMode === "new" && differences.has(`${r},${c}`)) {
      context.beginPath(); context.arc(x,y,pitch*.48,0,Math.PI*2);
      context.lineWidth = Math.max(2,pitch*.09); context.strokeStyle = "#e3262e"; context.stroke();
    }
    if (physicalCompareMode === "new" && review.uncertain.has(`${r},${c}`)) {
      context.beginPath(); context.arc(x,y,pitch*.57,0,Math.PI*2);
      context.lineWidth = Math.max(1.5,pitch*.055); context.strokeStyle = "#d18a16"; context.setLineDash([3,2]); context.stroke(); context.setLineDash([]);
    }
  }
  context.fillStyle = "#49351f"; context.font = "11px system-ui"; context.textAlign = "center";
  for (let c = 0; c < n; c++) { const label = "ABCDEFGHJKLMNOPQRST"[c]; context.fillText(label, first+c*pitch, 28); context.fillText(label, first+c*pitch, 492); }
  context.textAlign = "right";
  for (let r = 0; r < n; r++) { context.fillText(String(n-r), 31, first+r*pitch+4); context.textAlign = "left"; context.fillText(String(n-r), 480, first+r*pitch+4); context.textAlign = "right"; }
  canvas.dataset.view = physicalCompareMode;
}

function updatePhysicalReview(data, { editable = true, label = "Latest physical-board photograph" } = {}) {
  if (!data || ![9, 13, 19].includes(Number(data.boardSize)) || !Array.isArray(data.board) || !data.rectifiedDataUrl) return;
  const comparisonReference = physicalController?.getComparisonReference?.();
  physicalReview = {
    boardSize: Number(data.boardSize), board: data.board.map(row => [...row]),
    originalBoard: data.board.map(row => [...row]),
    // In AI-play mode the previous view is the current SGF position AFTER the
    // engine move. Thus only the human reply is expected from the right pane;
    // it is one ply from this reference and two physical placements since the
    // last accepted photograph. Record mode still compares to the prior photo.
    previousBoard: comparisonReference?.board?.map(row => [...row]) || physicalController?.lastPhysicalBoard?.map(row => [...row]) || data.board.map(row => [...row]),
    comparisonReference,
    uncertain: new Set((data.uncertain || []).map(([r,c]) => `${r},${c}`)),
    gridFirst: Number(data.gridFirst), gridLast: Number(data.gridLast),
    edited: false, editable: Boolean(editable),
  };
  ui.physicalReviewCanvas?.classList.toggle("read-only", !physicalReview.editable);
  ui.physicalCompareCanvas?.classList.toggle("read-only", !physicalReview.editable);
  const evidenceUrl = data.rectifiedOverlayDataUrl || data.rectifiedDataUrl;
  if (ui.physicalEvidenceImage) ui.physicalEvidenceImage.src = evidenceUrl;
  if (data.photoDataUrl) ui.physicalReviewPhoto.src = data.photoDataUrl;
  physicalReviewImage = new Image();
  physicalReviewImage.onload = drawPhysicalReview;
  physicalReviewImage.src = data.rectifiedDataUrl;
  const uncertaintyCount = physicalReview.uncertain.size;
  const wb = data.whiteBalance;
  const wbLabel = wb && Number.isInteger(Number(wb.target_temperature_kelvin))
    ? (wb.enabled ? `White balance ${wb.target_temperature_kelvin} K applied` : "White balance correction disabled")
    : "White balance target carried from initial detection";
  ui.physicalReviewStatus.textContent = `${label} · ${data.boardSize}×${data.boardSize} rectified board · ${uncertaintyCount} low-confidence intersection(s). ${wbLabel}. Low-confidence points do not block a unique legal move.`;
  ui.physicalComparePrevious.textContent = comparisonReference?.enginePass ? "← After AI pass"
    : comparisonReference?.kind === "after-ai-move" ? "← After AI move" : "← Previous photo";
  if (ui.physicalResetDetected) ui.physicalResetDetected.textContent = comparisonReference?.kind === "after-ai-move"
    ? "Reset detected board to after-AI position" : "Reset detected board to previous photo";
  ui.physicalCompareStatus.textContent = comparisonReference?.description || "The new detection is shown against the last accepted physical photograph. Red circles mark every changed intersection.";
  physicalController?.clearReviewCorrection();
  setPhysicalCompareMode("new");
}

function setPhysicalReviewEditable(editable) {
  if (!physicalReview) return;
  physicalReview.editable = Boolean(editable);
  ui.physicalReviewCanvas?.classList.toggle("read-only", !physicalReview.editable);
  ui.physicalCompareCanvas?.classList.toggle("read-only", !physicalReview.editable || physicalCompareMode !== "new");
  if (!editable) ui.physicalCompareStatus.textContent = "Photo accepted. The main Play board and SGF now contain this move.";
  drawPhysicalComparison();
}

function updatePhysicalDetectorChoices(assessment) {
  const candidates = assessment?.detectionCandidates;
  const visible = Boolean(candidates?.neural && candidates?.original);
  if (ui.physicalDetectorChoices) ui.physicalDetectorChoices.hidden = !visible;
  if (!visible) return;
  const format = score => Number.isFinite(score?.distance) ? `${score.distance} point${score.distance === 1 ? "" : "s"} off` : "no legal continuation";
  ui.physicalDetectorNeural.textContent = `Neural detector · ${format(candidates.neural.score)}`;
  ui.physicalDetectorOriginal.textContent = `Original Go Board Fellow · ${format(candidates.original.score)}`;
  ui.physicalDetectorNeural.setAttribute("aria-pressed", String(assessment.selectedDetectionId === "neural"));
  ui.physicalDetectorOriginal.setAttribute("aria-pressed", String(assessment.selectedDetectionId === "original"));
  ui.physicalDetectorSummary.textContent = `The original colour detector was run automatically after the neural result failed the legal next-move check. The closer result is selected by default (${assessment.selectedDetection === "Original Go Board Fellow" ? "original colour detector" : "neural detector"}); you can compare and switch before correcting.`;
}

function selectPhysicalDetector(id) {
  if (!physicalController?.active || !physicalReview) return;
  try {
    const assessment = physicalController.selectDetectionCandidate(id);
    if (assessment?.detectedBoard) {
      physicalReview.board = assessment.detectedBoard.map(row => [...row]);
      physicalReview.originalBoard = assessment.detectedBoard.map(row => [...row]);
      physicalReview.uncertain = new Set((assessment.uncertain || []).map(([r,c]) => `${r},${c}`));
      physicalReview.edited = false;
    }
    refreshPhysicalCandidate();
    drawPhysicalComparison();
    drawPhysicalReview();
  } catch (error) {
    ui.physicalCompareStatus.textContent = error.message;
  }
}

function refreshPhysicalCandidate() {
  if (!physicalReview || !physicalController?.active) return null;
  const assessment = physicalController.inspectSnapshot();
  updatePhysicalDetectorChoices(assessment);
  if (assessment.fallbackReview && !physicalReview.edited && Array.isArray(assessment.detectedBoard)) {
    physicalReview.board = assessment.detectedBoard.map(row => [...row]);
    physicalReview.originalBoard = assessment.detectedBoard.map(row => [...row]);
    physicalReview.uncertain = new Set((assessment.uncertain || []).map(([r,c]) => `${r},${c}`));
  }
  const confirmedFallbackMatch = assessment.kind === "mismatch" && assessment.fallbackReview && assessment.candidate;
  if (assessment.kind === "match" || confirmedFallbackMatch) {
    const color = assessment.current.nextColor === "B" ? "Black" : "White";
    const [r,c] = assessment.candidate.move, n = assessment.current.boardSize;
    const coordinate = `${"ABCDEFGHJKLMNOPQRST"[c]}${n-r}`;
    ui.physicalAcceptMove.hidden = false;
    ui.physicalAcceptMove.textContent = `Accept ${color} ${coordinate}`;
    const sequenceNote = assessment.comparison?.kind === "after-ai-move"
      ? assessment.comparison.engineSequenceVerified
        ? " The AI move is already in the main SGF; this is one legal human ply after the AI (two physical placements since the prior photograph)."
        : " The AI move is already in the main SGF; this is one legal human ply after the AI."
      : " This is one legal ply after the previous accepted physical photograph.";
    const detectorNote = assessment.fallbackReview
      ? ` The selected ${assessment.selectedDetection || "fallback"} result matches one legal move; review it and explicitly accept before changing the SGF.`
      : "";
    ui.physicalCompareStatus.textContent = `Single legal move detected: ${color} at ${coordinate}${assessment.candidate.captures ? ` · ${assessment.candidate.captures} capture(s)` : ""}.${sequenceNote}${detectorNote} Accept this corrected position to append it to the main SGF?`;
    ui.physicalAcceptMove.hidden = false;
    ui.validatePhysical.disabled = false;
  } else {
    ui.physicalAcceptMove.hidden = true;
    ui.validatePhysical.disabled = true;
    const referenceNote = assessment.comparison?.kind === "after-ai-move"
      ? (assessment.comparison.engineSequenceVerified
        ? "Reference is the main SGF position after the AI move: correct exactly one human move here (two physical placements since the prior photo)."
        : "Reference is the post-AI SGF position: correct exactly one human move here.")
      : "Reference is the last accepted physical photograph: correct exactly one move here.";
    const detectorNote = assessment.detectionCandidates
      ? ` Selected: ${assessment.selectedDetection || "detector"}. Mismatch score: ${assessment.selectedDetectionId === "original" ? assessment.legacyScore?.distance : assessment.neuralScore?.distance} point(s) from the nearest legal move. Choose either detector above, then correct the red-circled points.`
      : "";
    const fallbackFailureNote = assessment.fallbackError
      ? ` The original Go Board Fellow fallback could not run: ${assessment.fallbackError.message || assessment.fallbackError}. The original detection and manual correction remain available.`
      : "";
    ui.physicalCompareStatus.textContent = `${assessment.error?.message || "This position does not yet match one legal move. Correct the red-circled points on the new board."} ${referenceNote}${detectorNote}${fallbackFailureNote}`;
  }
  drawPhysicalComparison();
  drawPhysicalReview();
  return assessment;
}

function editPhysicalReviewAt(event) {
  if (!physicalReview || !physicalReview.editable || !physicalController?.active || physicalPhotoEditorOpen) return;
  if (physicalCompareMode !== "new") {
    ui.physicalCompareStatus.textContent = "Switch to New position → before editing detected stones.";
    return;
  }
  const canvas = ui.physicalCompareCanvas, rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const x = (event.clientX - rect.left) * canvas.width / rect.width;
  const y = (event.clientY - rect.top) * canvas.height / rect.height;
  const n = physicalReview.boardSize, first = 44, last = 468, pitch = (last - first) / (n - 1);
  const c = Math.round((x-first)/pitch), r = Math.round((y-first)/pitch);
  if (r < 0 || r >= n || c < 0 || c >= n) return;
  const gx = first+c*pitch, gy = first+r*pitch;
  if (Math.hypot(x-gx,y-gy) > pitch*.46) return;
  const values = [".", "X", "O"], currentValue = physicalReview.board[r][c];
  physicalReview.board[r][c] = values[(values.indexOf(currentValue)+1)%values.length];
  physicalReview.uncertain.delete(`${r},${c}`);
  physicalReview.edited = true;
  physicalController.setReviewCorrection(physicalReview.board, [...physicalReview.uncertain].map(key => key.split(",").map(Number)));
  refreshPhysicalCandidate();
}

function acceptPhysicalReview() {
  try {
    const result = physicalController?.validate();
    if (!result?.node) throw new Error("The corrected photograph did not produce a legal next move.");
    ui.physicalReviewDetails.open = false;
    ui.physicalToolsDetails.open = false;
    setPhysicalReviewEditable(false);
    setPhysicalReviewRequired(false);
    clearPhysicalReview();
    setPhysicalStatus(`Accepted ${result.coordinate || "move"} · the main Play board and SGF have been updated.${result.uncertainCount ? ` ${result.uncertainCount} low-confidence point(s) were accepted using their best guesses.` : ""}`, result.uncertainCount ? "warning" : "success");
    return result;
  } catch (error) {
    setPhysicalStatus(error.message, "warning");
    setPhysicalReviewRequired(true);
    ui.physicalCompareStatus.textContent = error.message;
    return null;
  }
}

function discardPhysicalReview() {
  physicalController?.discardPendingSnapshot({ keepEnginePlacement: true });
  setPhysicalReviewRequired(false);
  clearPhysicalReview();
  setPhysicalStatus("Photograph discarded. The SGF was not changed. Place/correct the physical stones, then capture again.", "warning");
  syncPhysicalCaptureControl();
}

function togglePhysicalPhotoEditor(force = !physicalPhotoEditorOpen) {
  if (!physicalController?.active) return;
  physicalPhotoEditorOpen = Boolean(force);
  ui.photoEngineHost.classList.toggle("expanded", physicalPhotoEditorOpen);
  ui.physicalOpenEditor.textContent = physicalPhotoEditorOpen ? "Close full photo editor" : "Full photo editor…";
  if (physicalPhotoEditorOpen) {
    // The iframe's built-in result-board editor becomes authoritative while
    // open. Drop any local compact-preview correction so validation reads its
    // latest edited snapshot.
    physicalController.clearReviewCorrection();
    ui.photoEngineHost.scrollIntoView?.({ behavior: "smooth", block: "start" });
    configurePhotoFrame();
  } else {
    try {
      updatePhysicalReview(physicalController.bridge().getReviewData?.(), {
        editable: Boolean(physicalController.pendingSnapshot && physicalController.snapshotReadyForValidation),
      });
    } catch {}
  }
}
function setPhotoWorkflowStatus(message, type = "") {
  if (!ui.photoWorkflowStatus) return;
  ui.photoWorkflowStatus.textContent = message;
  ui.photoWorkflowStatus.dataset.state = type;
}
function syncPhotoImportOptions() {
  const humanOpponent = ui.photoOpponent.value === "human";
  ui.photoAiStart.disabled = humanOpponent;
  if (humanOpponent) ui.photoAiStart.title = "Automatic AI starts do not apply when both players are human.";
  else ui.photoAiStart.removeAttribute("title");
}
function importRecognizedPosition(snapshot, nextColor, userColor, { assignPlayers = false, opponentType = "ai", autoStart = true, promptForHistory = true } = {}) {
  if (busy) throw new Error("Wait for the current engine request to finish before importing a photo position.");
  let assignment = null;
  if (assignPlayers) {
    if (userColor !== "B" && userColor !== "W") throw new Error("Choose whether you play Black or White before importing the photo position.");
    // Keep the selected opponent identity/profile but move it onto the color
    // opposite the human player. This affects the real main-site selectors, not
    // just an import-dialog label, so normal AI-turn scheduling starts correctly.
    assignment = resolvePhotoImportWorkflow({
      userColor, firstToMove: nextColor,
      black: ui.blackPlayer.value, white: ui.whitePlayer.value,
      opponentType, autoStart,
    });
    ui.blackPlayer.value = assignment.black;
    ui.whitePlayer.value = assignment.white;
  }
  applySettingsToMeta();
  // A recognized photograph has no inherited captures or passes. Never carry
  // a previous game's root-history values onto this new setup position.
  delete metadata.scoringHistory; scoringHistory = null;
  metadata.handicap = 0; metadata.handicapKnown = false; ui.handicap.value = "0";
  // A setup image starts with editable default history assumptions, including
  // the standard komi for the selected ruleset.
  metadata.komi = Number(defaultKomiForSelectedRules()); metadata.komiKnown = true; ui.komi.value = String(metadata.komi);
  const nextTree = createGameTree(snapshot.board.map(row => [...row]), nextColor);
  nextTree.handicap = null; nextTree.metadata = { ...metadata, handicap: 0, handicapKnown: false };
  scoringHistory = inferScoringHistory(nextTree, { ...metadata, handicap: 0, handicapKnown: false });
  metadata.scoringHistory = scoringHistory; nextTree.metadata.scoringHistory = scoringHistory;
  const needsImportHistory = !scoringHistory.complete || metadata.komiKnown === false;
  historyDialogHandled = !needsImportHistory; pendingHistoryForImport = false;
  pendingImportAutoStart = assignment?.aiPaused !== true;
  pendingScoreFromEndgame = false; pendingAgaFinalWhitePass = false; endgameOfferOpen = false;
  endgamePromptNodeId = null; endgameClockWasRunning = false; endgamePromptedNodes.clear();
  const nextClock = createGameClock(selectedClockConfig(), nextColor, performance.now(), { paused: true });
  ui.boardSize.value = String(snapshot.boardSize);
  ui.firstToMove.value = nextColor;
  tree = nextTree;
  latestHeat = []; clearOwnership(); editingBoard = false; boardEditMode = "cycle";
  ui.analysisSummary.textContent = "Photo-imported setup position; analyze to refresh evaluations.";
  ui.scoreSummary.textContent = "Not calculated."; ui.scorePanel.hidden = true;
  ui.editNextPlayer.value = nextColor;
  gameClock = nextClock;
  syncEditControls(); updateVariationTree(); updateClockUI(); drawBoard();
  // Resolve the displayed settings against the new imported node and the
  // already-remapped Black/White assignments, not the previous game's turn.
  loadSettingsProfile();
  // A photographed position has no literal move record, so the new root has
  // already received the editable default history assumptions (one-sided
  // captures from the stone-count/turn imbalance, no passes, no handicap and
  // standard selected-rules komi). Do not open a blocking history prompt over
  // the physical-session handoff; the user can inspect, reset or edit History
  // later before estimating a score.
  autoAiPaused = promptForHistory && needsImportHistory ? true : (assignment?.aiPaused ?? false);
  syncAutoPlayControl();
  if (promptForHistory && needsImportHistory) openScoringHistoryDialog({ forImport: true });
  const uncertaintyNote = snapshot.uncertain?.length
    ? ` The recognizer flagged ${snapshot.uncertain.length} low-confidence intersection(s); the current best-guess position was accepted without point-by-point confirmation. You can correct any visible mistakes later with Edit Board.`
    : "";
  if (assignment) {
    const userLabel = userColor === "B" ? "Black" : "White";
    const opponentLabel = assignment.opponent === "human" ? "Human" : assignment.opponent === "humanSL" ? "Human SL" : assignment.opponent === "katago-b10c128" ? "KataGo B10/C128" : assignment.opponent === "katago-tf3b11c768" ? "KataGo TF3 B11/C768" : "KataGo B6/C96";
    const opponentColorLabel = assignment.opponentColor === "B" ? "Black" : "White";
    const autoplayLabel = assignment.opponent === "human" ? "two-human game" : autoAiPaused ? "AI initially paused" : "AI starts automatically when its color is next";
    setStatus(`Imported ${snapshot.boardSize}×${snapshot.boardSize} photographed position · ${userLabel} = Human · ${opponentLabel} = ${opponentColorLabel} · ${nextColor === "B" ? "Black" : "White"} to play next · ${autoplayLabel}. The selected opponent and its saved profile were preserved; no earlier moves were inferred.${uncertaintyNote}`, uncertaintyNote ? "warning" : "success");
  } else {
    setStatus(`Imported ${snapshot.boardSize}×${snapshot.boardSize} photographed position as an SGF setup root · ${nextColor === "B" ? "Black" : "White"} to play next · no earlier moves were inferred.${uncertaintyNote}`, uncertaintyNote ? "warning" : "success");
  }
  return assignment;
}
function endPhysicalWorkflow() {
  physicalController?.end();
  // Release the recognizer's session-wide white-balance target when physical
  // tracking ends, so a later imported photo or new session can choose anew.
  try { ui.photoFrame.contentWindow.GoBoardFellowPhotoBridge?.setPhysicalSession(false); } catch {}
  document.body.classList.remove("physical-session-active", "physical-game-settled", "photo-workflow-active");
  ui.physicalSessionPanel.hidden = true;
  setPhysicalReviewRequired(false);
  ui.physicalControls.hidden = true;
  ui.photoEngineHost.classList.remove("expanded", "initial");
  physicalPhotoEditorOpen = false;
  ui.physicalOpenEditor.textContent = "Open full photo editor…";
  ui.photoWorkflowPanel.hidden = true;
  clearPhysicalReview();
  if (savedRecordPlayers) {
    ui.blackPlayer.value = savedRecordPlayers.black; ui.whitePlayer.value = savedRecordPlayers.white;
    savedRecordPlayers = null; loadSettingsProfile();
  }
  ui.physicalControls.hidden = true;
  ui.photoDone.disabled = false;
  ui.physicalColor.disabled = false;
  ui.board.style.pointerEvents = "";
  ui.recordPhysical.disabled = false; ui.playPhysical.disabled = false;
  setPlayMode("computer");
  syncPhysicalPlayerControls();
}
function endPhysicalSessionForGameTreeChange(action) {
  if (!physicalController?.active) return true;
  const accepted = window.confirm(`${action} will end physical-board tracking and stop the camera and microphone. The currently accepted SGF game will remain available. Continue?`);
  if (!accepted) return false;
  endPhysicalWorkflow();
  return true;
}
function startPhysicalWorkflow(mode) {
  if (!tree) throw new Error("Import or start a position first.");
  if (mode === "record") {
    savedRecordPlayers = { black: ui.blackPlayer.value, white: ui.whitePlayer.value };
    ui.blackPlayer.value = "human"; ui.whitePlayer.value = "human";
    loadSettingsProfile();
  } else {
    const physicalColor = ui.physicalColor.value;
    const engineColor = physicalColor === "B" ? "W" : "B";
    if (player(physicalColor) !== "human" || !isAiPlayer(player(engineColor)))
      throw new Error(`For physical play, assign ${physicalColor === "B" ? "Black" : "White"} to Human and the opposite color to KataGo or Human SL in the Players panel. Your selected engine/profile will be retained.`);
  }
  physicalController = new PhysicalBoardController({
    frame: ui.photoFrame,
    getCurrent: () => ({ ...current(), boardSize: tree.boardSize, board: current().board.map(row => [...row]) }),
    onMove: (color, move) => {
      const node = play(color, move, "Physical board");
      if (node) document.body.classList.add("physical-game-settled");
      return node;
    },
    onPass: color => {
      const node = play(color, null, "Physical board");
      if (node) document.body.classList.add("physical-game-settled");
      return node;
    },
    setStatus: setPhysicalStatus,
    setVoiceStatus: message => {
      ui.voiceStatus.textContent = message;
      const controller = physicalController;
      const listening = Boolean(controller?.listening);
      const setupBusy = Boolean(controller?.voiceSetupPending || controller?.localSpeechInstallInProgress);
      const unavailable = Boolean(controller?.voiceUnavailable);
      ui.startListening.disabled = listening || setupBusy || unavailable;
      ui.startListening.textContent = listening ? "Listening…"
        : setupBusy ? "Preparing voice…"
        : unavailable ? "Voice unavailable"
        : controller?.localSpeechCheckRetryReady ? "Retry offline speech check"
        : controller?.localSpeechInstallReady ? (controller?.localSpeechInstallTimedOut ? "Retry offline speech model" : "Install offline speech model")
        : controller?.localSpeechPackInstalled ? "Start local listening"
        : controller?.voiceStartAttempted ? "Retry microphone" : "Enable microphone";
      ui.useBrowserSpeech.hidden = !controller?.browserSpeechFallbackAvailable || listening;
      ui.useBrowserSpeech.disabled = setupBusy || listening;
      ui.stopListening.hidden = !listening;
      ui.stopListening.disabled = !listening;
    },
    getPlayer: color => player(color),
    getPhysicalColor: () => ui.physicalColor.value,
    onRedraw: () => togglePhysicalPhotoEditor(true),
  });

  // Reveal the real session controls before calling into the iframe bridge.
  // If the bridge is stale/missing, the handoff must still visibly change
  // state and surface the connection error instead of looking like a dead Done.
  document.body.classList.add("physical-session-active");
  document.body.classList.remove("physical-game-settled", "photo-workflow-active");
  ui.photoEngineHost.classList.remove("initial", "expanded");
  physicalPhotoEditorOpen = false;
  ui.physicalOpenEditor.textContent = "Open full photo editor…";
  ui.physicalSessionPanel.hidden = false;
  setPhysicalReviewRequired(false);
  ui.physicalToolsDetails.open = false;
  ui.photoWorkflowPanel.hidden = true;
  ui.physicalReviewDetails.open = false;
  clearPhysicalReview();
  ui.physicalSessionHeading.textContent = mode === "record"
    ? "Recording your physical game" : "Playing against AI on your physical board";
  ui.physicalColor.disabled = mode !== "play";
  ui.board.style.pointerEvents = "none";
  ui.validatePhysical.disabled = true;
  ui.startListening.disabled = false;
  ui.startListening.textContent = "Enable microphone";
  ui.useBrowserSpeech.hidden = true;
  ui.useBrowserSpeech.disabled = true;
  ui.voiceStatus.textContent = "Microphone is off. Click Enable microphone to start. The browser chooses whether speech is processed locally or online; this page cannot force that choice. Online recognition may send audio to the browser provider. Chromium on Linux may select its on-device SODA engine; if it returns no transcript, download the Linux launcher below and run it from a terminal. The launcher uses a separate persistent browser profile.";
  ui.stopListening.hidden = true; ui.stopListening.disabled = true;
  ui.recordPhysical.disabled = true; ui.playPhysical.disabled = true;

  let bridgeError = null;
  try {
    physicalController.begin(mode);
    try {
      updatePhysicalReview(physicalController.bridge().getReviewData?.(), {
        editable: false, label: "Initial position photograph",
      });
    } catch { /* A bridge may not have produced an optional review preview. */ }
  } catch (error) {
    bridgeError = error instanceof Error ? error : new Error(String(error));
    console.error("[Go Board Fellow] physical session bridge initialization failed", bridgeError);
  }
  syncPhysicalPlayerControls();

  let cameraReady = false;
  try { cameraReady = Boolean(physicalController.bridge().cameraReady()); }
  catch (error) { bridgeError ||= error instanceof Error ? error : new Error(String(error)); }
  ui.physicalStartCamera.hidden = cameraReady;
  ui.physicalCapture.disabled = !cameraReady;
  ui.physicalCapture.textContent = "Capture next move";
  ui.physicalCapture.title = cameraReady
    ? "Capture and recognize the next physical-board position. Microphone activation is not required."
    : "Enable the camera first to capture subsequent moves";
  if (bridgeError) {
    setPhysicalStatus(`Physical session controls are open, but the photo-recognition connection failed: ${bridgeError.message} Open the full photo editor below; the microphone control is available independently.`);
    ui.physicalToolsDetails.open = true;
  } else if (!cameraReady) {
    setPhysicalStatus("Physical session ready. Click Enable camera before capturing the next move. You can enable the microphone separately.");
  }
  if (mode === "play") {
    // Preserve the AI-start choice made in the physical-play setup. Automatic
    // remains the default; when the user selected Paused, the explicit Start
    // AI move action is available immediately and never depends on the mic.
    syncAutoPlayControl();
    scheduleAutomaticMove();
  }
  syncPhysicalCaptureControl();
  return { cameraReady, bridgeError };
}

function detectedRootStoneCounts() {
  const root = tree ? getGameTreeNode(tree, tree.rootId) : null;
  if (!root?.board) throw new Error("Detect a valid board before entering its game history.");
  let black = 0, white = 0;
  for (const row of root.board) for (const stone of row) {
    if (stone === "X") black++;
    else if (stone === "O") white++;
  }
  return { black, white };
}
function physicalHistoryManualCheckbox(name) {
  return document.querySelector(`[data-physical-history-manual="${name}"]`);
}
function physicalHistoryFieldIsManual(name) {
  return Boolean(physicalHistoryManualCheckbox(name)?.checked);
}
function syncPhysicalHistoryManualFields() {
  const fields = {
    firstPlayer: ui.physicalHistoryFirstPlayer, nextPlayer: ui.physicalHistoryNextPlayer,
    handicap: ui.physicalHistoryHandicap, blackPrisoners: ui.physicalHistoryBlackPrisoners,
    whitePrisoners: ui.physicalHistoryWhitePrisoners, blackPasses: ui.physicalHistoryBlackPasses,
    whitePasses: ui.physicalHistoryWhitePasses, rules: ui.physicalHistoryRules, komi: ui.physicalHistoryKomi,
  };
  for (const [name, field] of Object.entries(fields)) field.disabled = !physicalHistoryFieldIsManual(name);
  if (!physicalHistoryFieldIsManual("firstPlayer")) {
    const h = physicalHistoryFieldIsManual("handicap") ? Number(ui.physicalHistoryHandicap.value) : 0;
    ui.physicalHistoryFirstPlayer.value = h >= 2 ? "W" : "B";
  }
}
function openPhysicalHistoryPrompt(pending) {
  pendingPhysicalSessionSetup = pending;
  const counts = detectedRootStoneCounts();
  const fromSgf = pending.mode === "sgf";
  ui.physicalHistoryHeading.textContent = fromSgf
    ? "This SGF starts from a setup position. Enter its earlier history?"
    : "Enter the history before this position?";
  ui.physicalHistoryIntro.textContent = fromSgf
    ? "The SGF begins with stones already on the board instead of a complete game from an empty board. You can enter the earlier captures, passes and handicap, or use the stated defaults."
    : "The photograph shows the current board, not the moves that led to it. Do you want to enter the earlier captures, passes and handicap before continuing?";
  ui.physicalHistoryStoneCounts.textContent = `${fromSgf ? "SGF starting position" : "Detected starting board"}: ${counts.black} Black stones and ${counts.white} White stones (${tree.boardSize}×${tree.boardSize}); ${pending.nextColor === "B" ? "Black" : "White"} is selected to play next. ${fromSgf ? "Stone counts come from the SGF root setup." : "Board counts are read from the recognized intersections; correct detection errors with Edit Board before continuing."}`;
  ui.physicalHistoryNextPlayer.value = pending.nextColor;
  ui.physicalHistoryFirstPlayer.value = "B";
  ui.physicalHistoryHandicap.value = "0";
  ui.physicalHistoryBlackPrisoners.value = "";
  ui.physicalHistoryWhitePrisoners.value = "";
  ui.physicalHistoryBlackPasses.value = "0";
  ui.physicalHistoryWhitePasses.value = "0";
  const defaultRules = pending.defaultRules || ui.rules.value;
  ui.physicalHistoryRules.value = defaultRules;
  const defaultKomi = Number.isFinite(pending.defaultKomi)
    ? pending.defaultKomi : Number(defaultKomiForRules(defaultRules, 0));
  ui.physicalHistoryKomi.value = String(defaultKomi);
  for (const checkbox of ui.physicalHistoryDialog.querySelectorAll("[data-physical-history-manual]")) checkbox.checked = false;
  syncPhysicalHistoryManualFields();
  ui.physicalHistoryError.hidden = true;
  ui.physicalHistoryError.textContent = "";
  ui.physicalHistoryPromptActions.hidden = false;
  ui.physicalHistoryForm.hidden = true;
  ui.physicalHistoryDialog.hidden = false;
  if (!fromSgf) ui.photoWorkflowPanel.hidden = true;
  ui.physicalHistoryYes.focus?.();
}
function closePhysicalHistoryPrompt() {
  const pending = pendingPhysicalSessionSetup;
  ui.physicalHistoryDialog.hidden = true;
  pendingPhysicalSessionSetup = null;
  if (pending?.mode !== "sgf") {
    ui.photoWorkflowPanel.hidden = false;
    ui.photoDone.disabled = false;
    ui.photoDone.textContent = requestedPhotoWorkflow === "import" ? "Done · import position" : "Done · start physical session";
  }
  if (pending?.mode === "import") {
    autoAiPaused = true;
    syncAutoPlayControl();
    setPhotoWorkflowStatus("History entry cancelled. The recognized position remains loaded with provisional history assumptions; click Done to reopen history setup or close this panel to review the position.", "warning");
  } else if (pending?.mode === "sgf") {
    autoAiPaused = true;
    syncAutoPlayControl();
    setStatus("SGF imported, but history setup was cancelled. Automatic play remains paused; use History… to review or enter the history before continuing.", "warning");
  } else {
    setPhotoWorkflowStatus("History setup cancelled. Review the detected board and settings, then click Done when ready.", "warning");
  }
}
function rulesLabel(rules) {
  return ({ japanese: "Japanese territory", chinese: "Chinese area", "aga-territory": "AGA territory", "aga-area": "AGA area" })[rules] || rules;
}
function beginPhysicalSessionWithHistory(solution, rules, komi, { usedDefaults = false } = {}) {
  const pending = pendingPhysicalSessionSetup;
  if (!pending || !tree) throw new Error("The history setup is no longer available. Please detect the board again.");
  const root = getGameTreeNode(tree, tree.rootId);
  if (pending.mode === "sgf") {
    const firstRecordedMoves = (root.children || []).map(id => getGameTreeNode(tree, id));
    if (firstRecordedMoves.some(node => node.color !== solution.nextPlayer)) {
      const firstColor = firstRecordedMoves[0]?.color === "W" ? "White" : "Black";
      throw new Error(`The selected next player conflicts with the first recorded SGF move (${firstColor}). Keep the SGF's root turn, or correct the SGF move sequence before importing.`);
    }
  }
  root.nextColor = solution.nextPlayer;
  // An SGF import may include moves after its setup root. Reconcile the
  // pre-root history without moving the user's selected SGF node back to the
  // beginning of the imported record.
  if (pending.mode !== "sgf") tree.currentId = tree.rootId;
  tree.handicap = solution.history.handicap;
  scoringHistory = solution.history;
  metadata = { ...metadata, rules, komi: Number(komi), komiKnown: true,
    handicap: solution.history.handicap, handicapKnown: true,
    firstPlayer: solution.firstPlayer, scoringHistory };
  root.metadata = { ...(root.metadata || {}), ...metadata, scoringHistory };
  tree.metadata = { ...(tree.metadata || {}), ...metadata, scoringHistory };
  ui.rules.value = rules;
  ui.komi.value = String(komi);
  ui.handicap.value = String(solution.history.handicap);
  ui.firstToMove.value = solution.nextPlayer;
  const selectedNodeNextColor = pending.mode === "sgf" ? current().nextColor : solution.nextPlayer;
  ui.editNextPlayer.value = selectedNodeNextColor;
  gameClock = createGameClock(selectedClockConfig(), selectedNodeNextColor, performance.now(), { paused: true });
  historyDialogHandled = true;
  pendingHistoryForImport = false;
  pendingImportAutoStart = true;
  clearOwnership(); latestHeat = [];
  syncEditControls(); updateVariationTree(); updateClockUI(); drawBoard();
  const summary = usedDefaults
    ? `Defaults used: Black started, no handicap and no prior passes; the minimum one-sided capture count was inferred from the detected stones and next player. ${solution.nextPlayer === "B" ? "Black" : "White"} is to play next. ${rulesLabel(rules)} rules; komi ${Number(komi).toFixed(1)}.`
    : `History reconciled: ${solution.blackMoves} Black turns and ${solution.whiteMoves} White turns before this position; ${solution.firstPlayer === "B" ? "Black" : "White"} started; ${solution.history.handicap} handicap stones; ${solution.history.blackPassesBeforeRoot} Black and ${solution.history.whitePassesBeforeRoot} White passes; ${solution.history.blackPrisonersBeforeRoot} White stones captured by Black and ${solution.history.whitePrisonersBeforeRoot} Black stones captured by White. ${solution.nextPlayer === "B" ? "Black" : "White"} is to play next. ${rulesLabel(rules)} rules; komi ${Number(komi).toFixed(1)}.`;
  ui.physicalHistoryDialog.hidden = true;
  pendingPhysicalSessionSetup = null;
  if (pending.mode === "import") {
    // The ordinary photo import is complete only now: the root history, rules
    // and komi have been confirmed. Preserve the chosen opponent/autoplay
    // semantics, but never start its first move before this point.
    ui.photoWorkflowPanel.hidden = true;
    document.body.classList.remove("photo-workflow-active");
    ui.photoEngineHost.classList.remove("initial", "expanded");
    ui.photoDone.disabled = false;
    autoAiPaused = Boolean(pending.importWorkflow?.aiPaused);
    syncAutoPlayControl(); drawBoard();
    setStatus(`Photo position imported. ${summary}`, usedDefaults ? "warning" : "success");
    if (pending.importWorkflow?.shouldScheduleAi) scheduleAutomaticMove();
    return;
  }
  if (pending.mode === "sgf") {
    autoAiPaused = false;
    syncAutoPlayControl();
    drawBoard();
    setStatus(`Imported SGF history reconciled. ${summary} The imported move tree was preserved.`, usedDefaults ? "warning" : "success");
    maybeOfferEndgameScore(current());
    scheduleAutomaticMove();
    return;
  }
  autoAiPaused = false;
  ui.photoDone.disabled = true;
  const physicalStart = startPhysicalWorkflow(pending.mode);
  setPhysicalStatus(`${summary} ${physicalStart.cameraReady ? "Camera is ready; capture after each physical move." : "Enable the camera before capturing subsequent moves."}`, usedDefaults ? "warning" : "success");
  setStatus(`Physical session started. ${summary}`, usedDefaults ? "warning" : "success");
  if (pending.snapshot.uncertain?.length)
    setPhysicalStatus(`Starting position accepted using the recognizer’s best guesses. It flagged ${pending.snapshot.uncertain.length} low-confidence intersection(s); correct visible mistakes with Edit Board or the photo editor. ${summary}`, "warning");
  ui.physicalSessionPanel.scrollIntoView?.({ behavior: "smooth", block: "start" });
}
function applyPhysicalHistoryChoice({ usedDefaults = false } = {}) {
  const { black, white } = detectedRootStoneCounts();
  const readCount = (name, input, label, maximum = 100000) => {
    if (!physicalHistoryFieldIsManual(name)) return null;
    const raw = String(input.value ?? "").trim();
    const value = Number(raw);
    if (!raw || !Number.isInteger(value) || value < 0 || value > maximum)
      throw new Error(`${label} must be a whole number from 0 to ${maximum}.`);
    return value;
  };
  const firstPlayer = physicalHistoryFieldIsManual("firstPlayer") ? ui.physicalHistoryFirstPlayer.value : null;
  const nextPlayer = physicalHistoryFieldIsManual("nextPlayer") ? ui.physicalHistoryNextPlayer.value : pendingPhysicalSessionSetup?.nextColor;
  const handicap = readCount("handicap", ui.physicalHistoryHandicap, "Handicap", 9);
  const blackPrisoners = readCount("blackPrisoners", ui.physicalHistoryBlackPrisoners, "White stones captured by Black");
  const whitePrisoners = readCount("whitePrisoners", ui.physicalHistoryWhitePrisoners, "Black stones captured by White");
  const blackPasses = readCount("blackPasses", ui.physicalHistoryBlackPasses, "Black passes");
  const whitePasses = readCount("whitePasses", ui.physicalHistoryWhitePasses, "White passes");
  const rulesWasChanged = physicalHistoryFieldIsManual("rules");
  const rules = rulesWasChanged ? ui.physicalHistoryRules.value : (pendingPhysicalSessionSetup?.defaultRules || ui.rules.value);
  if (!["japanese", "chinese", "aga-territory", "aga-area"].includes(rules))
    throw new Error("Choose Japanese, Chinese, AGA territory or AGA area rules.");
  const result = solveHistoryBalance({ blackStones: black, whiteStones: white, firstPlayer, nextPlayer, handicap,
    blackPrisonersBeforeRoot: blackPrisoners, whitePrisonersBeforeRoot: whitePrisoners,
    blackPassesBeforeRoot: blackPasses, whitePassesBeforeRoot: whitePasses });
  if (!result.ok) throw new Error(result.error);
  let komi = !rulesWasChanged && Number.isFinite(pendingPhysicalSessionSetup?.defaultKomi)
    ? Number(pendingPhysicalSessionSetup.defaultKomi)
    : Number(defaultKomiForRules(rules, result.history.handicap));
  if (physicalHistoryFieldIsManual("komi")) {
    const raw = String(ui.physicalHistoryKomi.value ?? "").trim();
    const value = Number(raw);
    if (!raw || !Number.isFinite(value) || Math.abs(value) > 100 || !Number.isInteger(value * 2))
      throw new Error("Komi must be a half-point value between -100 and 100.");
    komi = value;
  }
  beginPhysicalSessionWithHistory(result, rules, komi, { usedDefaults });
}
for (const checkbox of ui.physicalHistoryDialog.querySelectorAll("[data-physical-history-manual]")) {
  checkbox.addEventListener("change", () => { syncPhysicalHistoryManualFields(); ui.physicalHistoryError.hidden = true; });
}
ui.physicalHistoryHandicap.addEventListener("input", syncPhysicalHistoryManualFields);
ui.physicalHistoryYes.addEventListener("click", () => {
  ui.physicalHistoryPromptActions.hidden = true;
  ui.physicalHistoryForm.hidden = false;
  syncPhysicalHistoryManualFields();
  ui.physicalHistoryApply.focus?.();
});
ui.physicalHistoryNo.addEventListener("click", () => {
  try { applyPhysicalHistoryChoice({ usedDefaults: true }); }
  catch (error) {
    // A detected board/turn combination can make even the default assumptions
    // impossible. Reveal the form and explain the contradiction so it can be
    // corrected rather than hiding the warning behind the closed form.
    ui.physicalHistoryPromptActions.hidden = true;
    ui.physicalHistoryForm.hidden = false;
    syncPhysicalHistoryManualFields();
    ui.physicalHistoryError.hidden = false;
    ui.physicalHistoryError.textContent = error instanceof Error ? error.message : String(error);
    ui.physicalHistoryError.scrollIntoView?.({ block: "nearest" });
  }
});
ui.physicalHistoryApply.addEventListener("click", () => {
  try { ui.physicalHistoryError.hidden = true; applyPhysicalHistoryChoice(); }
  catch (error) {
    ui.physicalHistoryError.hidden = false;
    ui.physicalHistoryError.textContent = error instanceof Error ? error.message : String(error);
    ui.physicalHistoryError.scrollIntoView?.({ block: "nearest" });
  }
});
for (const button of [ui.physicalHistoryCancel, ui.physicalHistoryCancelForm])
  button.addEventListener("click", closePhysicalHistoryPrompt);

ui.importPhoto.addEventListener("click", () => openPhotoWorkflow("import"));
ui.computerMode.addEventListener("click", () => {
  if (physicalController?.active) endPhysicalWorkflow();
  else { try { const bridge = ui.photoFrame.contentWindow.GoBoardFellowPhotoBridge; bridge?.setPhysicalSession(false); bridge?.stopCamera(); } catch {} }
  ui.photoWorkflowPanel.hidden = true;
  ui.physicalSessionPanel.hidden = true;
  document.body.classList.remove("physical-session-active", "physical-game-settled", "photo-workflow-active");
  ui.photoEngineHost.classList.remove("initial", "expanded");
  requestedPhotoWorkflow = "import";
  setPlayMode("computer");
  ui.board.style.pointerEvents = "";
  setStatus("Computer play selected. Make moves on the digital board; engine turns play automatically unless paused.", "success");
});
ui.recordPhysical.addEventListener("click", () => openPhotoWorkflow("record"));
ui.playPhysical.addEventListener("click", () => openPhotoWorkflow("play"));
ui.closePhotoWorkflow.addEventListener("click", () => {
  if (physicalController?.active) endPhysicalWorkflow();
  else { try { const bridge = ui.photoFrame.contentWindow.GoBoardFellowPhotoBridge; bridge?.setPhysicalSession(false); bridge?.stopCamera(); } catch {} }
  ui.photoWorkflowPanel.hidden = true;
  ui.physicalSessionPanel.hidden = true;
  document.body.classList.remove("physical-session-active", "physical-game-settled", "photo-workflow-active");
  ui.photoEngineHost.classList.remove("initial", "expanded");
  photoRecognitionReady = false;
  setPlayMode("computer");
});
ui.photoFrame.addEventListener("load", configurePhotoFrame);
window.addEventListener("message", event => {
  if (event.origin !== location.origin || event.source !== ui.photoFrame.contentWindow) return;
  if (event.data?.type === "gbf-camera-ready") {
    if (physicalController?.active) {
      ui.physicalStartCamera.hidden = true;
      syncPhysicalCaptureControl();
      setPhysicalStatus("Camera ready. After the next physical move, click Capture next move. It works independently of the microphone.");
    }
    return;
  }
  if (event.data?.type === "gbf-camera-stopped") {
    if (physicalController?.active) {
      ui.physicalStartCamera.hidden = false;
      ui.physicalCapture.disabled = true;
      setPhysicalStatus("Camera stopped. Enable the camera before capturing another physical move.");
    }
    return;
  }
  if (event.data?.type === "gbf-photo-position-invalidated") {
    photoRecognitionReady = false;
    if (!physicalController?.active) {
      ui.photoDone.disabled = true;
      setPhotoWorkflowStatus("A new photograph was loaded. Select the whole photograph or four board-area corners, run recognition, and review the detected board before clicking Done.");
    } else {
      setPhysicalStatus("New camera photograph loaded · applying the saved board calibration and running recognition automatically.");
    }
    return;
  }
  if (event.data?.type === "gbf-photo-capture-started") {
    if (physicalController?.active)
      setPhysicalStatus("Camera frame captured · loading the photograph and starting board recognition.");
    else if (requestedPhotoWorkflow)
      setPhotoWorkflowStatus("Camera frame captured. Select the board area and run recognition before continuing.");
    return;
  }
  if (event.data?.type === "gbf-photo-position-error") {
    if (physicalController?.active) {
      physicalController.snapshotFailed(event.data.message || "The recognition pipeline failed without a result.");
      setPhysicalReviewRequired(false);
      clearPhysicalReview();
      syncPhysicalCaptureControl();
    } else {
      photoRecognitionReady = false;
      ui.photoDone.disabled = true;
      setPhotoWorkflowStatus(`Photo recognition failed: ${event.data.message || "Unknown recognition error."}`, "error");
    }
    return;
  }
  if (event.data?.type === "gbf-photo-position-ready") {
    configurePhotoFrame();
  if (requestedPhotoWorkflow === "import" || !physicalController?.active) {
    photoRecognitionReady = true;
    ui.photoDone.disabled = false;
    setPhotoWorkflowStatus(`Board detected. ${ui.photoFirstToMove.value === "W" ? "White" : "Black"} is set as the next player to move. Review the detected position, then click Done.`, "success");
    setStatus("Photo recognition complete. Review the detected position and click Done when ready.", "success");
    return;
  }

  physicalController.snapshotReady();
  try {
    updatePhysicalReview(physicalController.bridge().getReviewData?.(), { editable: true });
    const assessment = physicalController.inspectSnapshot();
    if (assessment.kind === "engine-only") {
      physicalController.discardPendingSnapshot({ keepEnginePlacement: true });
      setPhysicalReviewRequired(false);
      clearPhysicalReview();
      setPhysicalStatus("The photo shows the engine's move on the physical board, but no human reply yet. The main Play board already contains the engine move. Place that stone, make your move on the real board, then capture once more.", "warning");
      return;
    }
    if (assessment.kind === "match") {
      const result = physicalController.acceptSnapshot();
      ui.physicalReviewDetails.open = false;
      ui.physicalToolsDetails.open = false;
      setPhysicalReviewRequired(false);
      clearPhysicalReview();
      setPhysicalStatus(`Move ${result.coordinate} automatically accepted · the main Play board and SGF were updated.${result.uncertainCount ? ` ${result.uncertainCount} uncertain point(s) were accepted using the detector's best guess.` : ""}`, result.uncertainCount ? "warning" : "success");
      return;
    }
    // Unmatched/ambiguous photos are a comparison task, not a modal blocker.
    // Keep the main SGF untouched until a corrected board matches one legal ply.
    setPhysicalReviewRequired(true);
    setPhysicalReviewEditable(true);
    refreshPhysicalCandidate();
    setPhysicalStatus(`Comparison needed · ${assessment.error?.message || "The photograph does not match exactly one legal next move."}`, "warning");
  } catch (error) {
    setPhysicalReviewRequired(true);
    setPhysicalReviewEditable(true);
    setPhysicalStatus(`Photo comparison could not be prepared: ${error.message}`, "error");
    ui.physicalCompareStatus.textContent = error.message;
  }
  }

});
ui.photoFirstToMove.addEventListener("change", () => {
  const color = ui.photoFirstToMove.value === "W" ? "White" : "Black";
  if (photoRecognitionReady && !physicalController?.active)
    setPhotoWorkflowStatus(`Board detected. ${color} is next to play. Click Done to continue.`);
});
ui.photoOpponent.addEventListener("change", syncPhotoImportOptions);
ui.photoAiStart.addEventListener("change", syncPhotoImportOptions);
ui.photoDone.addEventListener("click", () => {
  if (!photoRecognitionReady) {
    ui.photoDone.disabled = true;
    setPhotoWorkflowStatus("Board recognition is not ready. Run photo recognition and review the detected board first.", "warning");
    return;
  }
  const mode = requestedPhotoWorkflow;
  const originalLabel = mode === "import" ? "Done · import position" : "Done · start physical session";
  ui.photoDone.disabled = true;
  ui.photoDone.textContent = "Starting…";
  setPhotoWorkflowStatus("Checking the detected board and starting the selected workflow…");
  try {
    if (!["B", "W"].includes(ui.photoFirstToMove.value))
      throw new Error("Choose Black or White as the next player to move.");
    const bridge = ui.photoFrame.contentWindow.GoBoardFellowPhotoBridge;
    if (!bridge) throw new Error("The photo-recognition frame is not connected yet. Wait for it to finish loading, then click Done again.");
    const userColor = ui.physicalColor.value;
    const assignPlayers = ["import", "play"].includes(mode);
    if (assignPlayers && !["B", "W"].includes(userColor))
      throw new Error("Choose whether you play Black or White before continuing.");
    // getSnapshot() is the final authority: a ready postMessage is helpful for
    // status, but never a prerequisite for this click to work.
    let snapshot;
    try { snapshot = bridge.getSnapshot(); }
    catch (error) {
      photoRecognitionReady = false;
      ui.photoDone.disabled = true;
      throw error;
    }
    const opponentType = mode === "import" ? ui.photoOpponent.value : "ai";
    const autoStart = mode !== "import" || ui.photoAiStart.value === "auto";
    const nextColor = ui.photoFirstToMove.value;
    const importWorkflow = importRecognizedPosition(snapshot, nextColor, userColor, {
      assignPlayers, opponentType, autoStart, promptForHistory: false,
    });
    if (mode === "import") {
      bridge.setPhysicalSession(false); bridge.stopCamera();
      setPlayMode("computer");
    }
    openPhysicalHistoryPrompt({ mode, snapshot, nextColor, userColor, importWorkflow });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ui.photoDone.disabled = !photoRecognitionReady;
    ui.photoDone.textContent = originalLabel;
    setPhotoWorkflowStatus(`Could not continue: ${message}`, "error");
    setStatus(`Physical/photo workflow could not start: ${message}`, "error");
    console.error("[Go Board Fellow] photo workflow handoff failed", error);
  }
});
ui.startListening.addEventListener("click", () => {
  // The local-model path may take an asynchronous availability check, and its
  // install step must be invoked synchronously from this trusted click.
  physicalController?.startListening();
});
ui.useBrowserSpeech.addEventListener("click", () => {
  physicalController?.startBrowserSpeechFallback();
});
ui.stopListening.addEventListener("click", () => {
  physicalController?.stopListening();
});
ui.physicalCapture.addEventListener("click", () => {
  try {
    if (ui.physicalCapture.disabled) return;
    const controller = physicalController;
    const currentPosition = tree ? current() : null;
    const aiOwnsTurn = controller?.active && controller.mode === "play" && currentPosition &&
      isAiPlayer(player(currentPosition.nextColor)) && !controller.pendingEnginePlacement;
    if (aiOwnsTurn) {
      // Do not make the user enable voice or wait for an opaque autoplay queue
      // to start the engine's turn. This button is also the explicit AI-move
      // action while the engine owns the turn.
      setPhysicalStatus("Starting the AI move now. No microphone or camera action is needed until you have played your physical reply.");
      void runAnalysis(true, { automatic: false });
      return;
    }
    if (!physicalController?.bridge().cameraReady()) {
      setPhysicalStatus("No live camera is active. The first photo does not provide a video feed for later turns. Click Enable camera, then capture the next move.");
      ui.physicalStartCamera.focus();
      return;
    }
    physicalController?.capture();
    ui.validatePhysical.disabled = true;
    syncPhysicalCaptureControl();
  } catch (error) { setPhysicalStatus(error.message, "warning"); }
});
ui.validatePhysical.addEventListener("click", () => { acceptPhysicalReview(); });
ui.physicalAcceptMove.addEventListener("click", () => { acceptPhysicalReview(); });
ui.physicalDetectorNeural.addEventListener("click", () => selectPhysicalDetector("neural"));
ui.physicalDetectorOriginal.addEventListener("click", () => selectPhysicalDetector("original"));
ui.physicalResetDetected.addEventListener("click", resetDetectedBoardToComparisonBaseline);
ui.physicalDiscardMove.addEventListener("click", discardPhysicalReview);
ui.physicalComparePrevious.addEventListener("click", () => { stopPhysicalBlink(); setPhysicalCompareMode("previous"); });
ui.physicalCompareNext.addEventListener("click", () => { stopPhysicalBlink(); setPhysicalCompareMode("new"); });
ui.physicalCompareBlink.addEventListener("click", () => {
  if (physicalBlinkTimer !== null) { stopPhysicalBlink(); setPhysicalCompareMode("new"); return; }
  setPhysicalCompareMode("new");
  ui.physicalCompareBlink.textContent = "Stop blinking";
  physicalBlinkTimer = setInterval(() => setPhysicalCompareMode(physicalCompareMode === "new" ? "previous" : "new"), 650);
});
ui.physicalCompareCanvas.addEventListener("click", editPhysicalReviewAt);
ui.physicalCompareCanvas.addEventListener("keydown", event => {
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault(); stopPhysicalBlink();
    setPhysicalCompareMode(event.key === "ArrowLeft" ? "previous" : "new");
  }
});
ui.physicalPass.addEventListener("click", () => { try { physicalController?.pass(); } catch (error) { setPhysicalStatus(error.message); void physicalController?.speak(error.message); } });
ui.redrawCorners.addEventListener("click", () => {
  try {
    physicalController?.redrawCorners(); ui.validatePhysical.disabled = true;
    togglePhysicalPhotoEditor(true);
  } catch (error) { setPhysicalStatus(error.message); void physicalController?.speak(error.message); }
});
ui.endPhysical.addEventListener("click", endPhysicalWorkflow);
ui.physicalStartCamera.addEventListener("click", async () => {
  try {
    ui.physicalStartCamera.disabled = true;
    setPhysicalStatus("Requesting camera permission…");
    await physicalController?.bridge().startCamera();
    const ready = physicalController?.bridge().cameraReady();
    ui.physicalStartCamera.hidden = Boolean(ready);
    ui.physicalCapture.disabled = !ready;
    ui.physicalStartCamera.disabled = false;
    if (ready) {
      ui.physicalCapture.title = "Capture and recognize the next physical-board position";
      setPhysicalStatus("Camera ready. After the next stone is played, click Capture next move or say Next if voice listening is active.");
    } else {
      setPhysicalStatus("The camera did not start. Open Camera setup below to choose a device and allow camera access.");
      ui.physicalToolsDetails.open = true;
      togglePhysicalPhotoEditor(true);
    }
  } catch (error) {
    ui.physicalStartCamera.disabled = false;
    setPhysicalStatus(`Camera could not start: ${error.message}. Open Camera setup below to choose a device.`);
    ui.physicalToolsDetails.open = true;
    togglePhysicalPhotoEditor(true);
  }
});
ui.physicalOpenEditor.addEventListener("click", () => togglePhysicalPhotoEditor());


// Board interaction and game controls.
ui.board.addEventListener("pointerdown", beginBoardAreaGesture);
ui.board.addEventListener("pointermove", moveBoardAreaGesture);
ui.board.addEventListener("pointerup", endBoardAreaGesture);
ui.board.addEventListener("pointercancel", endBoardAreaGesture);
ui.board.addEventListener("click", event => {
  if (suppressNextMobileDragClick) { suppressNextMobileDragClick = false; event.preventDefault(); return; }
  if (areaSelectionMode) return;
  if (!tree || busy || distractionFree && event.button !== 0) return;
  const move = hitTest(event); if (!move) return;
  if (editingBoard) { applyBoardEdit(move); return; }
  const node = current();
  if (isAiPlayer(player(node.nextColor))) { setStatus(`${node.nextColor === "B" ? "Black" : "White"} is controlled by ${playerInfo(node.nextColor).label}. It will move automatically unless Pause AI is active.`, "error"); return; }
  play(node.nextColor, move);
});
ui.newGame.addEventListener("click", () => {
  if (!endPhysicalSessionForGameTreeChange("Starting a new game")) return;
  startNew();
});
ui.undo.addEventListener("click", undo); ui.redo.addEventListener("click", redo);
ui.pass.addEventListener("click", () => {
  if (physicalController?.active) {
    try { physicalController.pass(); } catch (error) { setPhysicalStatus(error.message, "warning"); void physicalController.speak(error.message); }
    return;
  }
  if (!busy && tree && player(current().nextColor) === "human") play(current().nextColor, null);
});
ui.winrateGraph.addEventListener("pointerdown", event => handleGraphPointerDown(ui.winrateGraph,event));
ui.winrateGraph.addEventListener("pointermove", event => handleGraphPointerMove(ui.winrateGraph,event));
ui.winrateGraph.addEventListener("pointerup", event => handleGraphPointerUp(ui.winrateGraph,event));
ui.winrateGraph.addEventListener("pointercancel", event => cancelGraphPointerGesture(ui.winrateGraph,event));
ui.scoreLeadGraph.addEventListener("pointerdown", event => handleGraphPointerDown(ui.scoreLeadGraph,event));
ui.scoreLeadGraph.addEventListener("pointermove", event => handleGraphPointerMove(ui.scoreLeadGraph,event));
ui.scoreLeadGraph.addEventListener("pointerup", event => handleGraphPointerUp(ui.scoreLeadGraph,event));
ui.scoreLeadGraph.addEventListener("pointercancel", event => cancelGraphPointerGesture(ui.scoreLeadGraph,event));
ui.cancelMoveRange.addEventListener("click", () => { moveRangeSelection=null; drawWinrateGraph(); updateAnalysisRangeControls(); });
ui.selectArea.addEventListener("click", () => {
  if(areaSelectionMode){areaSelectionMode=false;boardAreaSelection=null;boardPointerGesture=null;}
  else {areaSelectionMode=true;boardAreaSelection=null;setStatus("Drag on the board to draw an analysis area. Drag a red edge or corner to resize it; begin a new drag away from the border to replace it.");}
  syncEditControls();drawBoard();
});
ui.showRecommendedMoves.addEventListener("change", () => {
  latestHeat = ui.showRecommendedMoves.checked ? (current()?.analysis?.candidates || []) : [];
  drawBoard();
});
ui.analyzeLast.addEventListener("click", () => { showAnalysisSpoilerNotice(); void runAnalysis(false); });
ui.analyzeArea.addEventListener("click", () => { showAnalysisSpoilerNotice(); void runAnalysis(false, { analyzeArea: true }); });
ui.analyze.addEventListener("click", () => void runFullGameAnalysis());
ui.analysisStop.addEventListener("click", () => void stopAnalysisSearch());
ui.engineMove.addEventListener("click", () => void runAnalysis(true));
ui.stop.addEventListener("click", () => void pauseAndStopAiSearch("AI move stopped. No move was committed; Resume AI will calculate it again."));
ui.autoPlay.addEventListener("click", () => void toggleAutoPause());
ui.showHeatmap.addEventListener("change", drawBoard);
ui.downloadSgf.addEventListener("click", downloadSgf); ui.copySgf.addEventListener("click", () => void copySgf()); ui.score.addEventListener("click", () => estimateScore()); ui.closeScore.addEventListener("click", () => { ui.scorePanel.hidden = true; scheduleAutomaticMove(); });
ui.editHistory.addEventListener("click", () => openScoringHistoryDialog());
ui.endgameScore.addEventListener("click", scoreAfterPasses);
ui.endgameContinue.addEventListener("click", continueAfterPasses);
ui.historyApply.addEventListener("click", applyScoringHistoryFromDialog);
ui.historyDefault.addEventListener("click", () => setDefaultHistoryInputs());
ui.historyReset.addEventListener("click", () => resetHistoryInputs());
ui.scoringHistoryDialog.addEventListener("click", event => {
  const clear = event.target.closest?.("[data-history-clear]");
  if (!clear) return;
  const input = $(clear.dataset.historyClear);
  if (input) { input.value = ""; input.focus(); }
});
ui.toggleCoordinates.addEventListener("click", () => {
  showCoordinates = !showCoordinates;
  safeLocalStorageSet("gobf-board-coordinates", String(showCoordinates));
  ui.toggleCoordinates.setAttribute("aria-pressed", String(showCoordinates));
  ui.toggleCoordinates.classList.toggle("primary", showCoordinates);
  drawBoard();
});
ui.toggleStoneSounds.addEventListener("click", () => {
  stoneSoundsEnabled = !stoneSoundsEnabled;
  safeLocalStorageSet("gobf-stone-sounds", String(stoneSoundsEnabled));
  syncStoneRealismControls();
  if (stoneSoundsEnabled) void ensureStoneSoundReady();
});
ui.toggleStoneOffsets.addEventListener("click", () => {
  realisticStoneOffsetsEnabled = !realisticStoneOffsetsEnabled;
  safeLocalStorageSet("gobf-realistic-stone-offsets", String(realisticStoneOffsetsEnabled));
  syncStoneRealismControls();
  drawBoard();
});
ui.historySkip.addEventListener("click", () => {
  // The user explicitly chose the unknown/partial path. Apply the current
  // inputs (including Reset and any per-field × clears) before proceeding.
  applyScoringHistoryFromDialog();
});
ui.historyCancel.addEventListener("click", () => {
  const wasImportHistory = pendingHistoryForImport;
  pendingHistoryForImport = false;
  ui.scoringHistoryDialog.hidden = true;
  if (wasImportHistory) {
    historyDialogHandled = false;
    autoAiPaused = true; syncAutoPlayControl();
    setStatus(`Imported position loaded, but automatic play remains paused. Enter History before scoring, or ${gameTreePath(tree).length === 0 ? "start" : "resume"} AI with incomplete historical information.`);
    return;
  }
  const wasEndgame = pendingScoreFromEndgame; pendingScoreFromEndgame = false; pendingAgaFinalWhitePass = false;
  if (wasEndgame) maybeOfferEndgameScore(current());
});
ui.analysisEngine.addEventListener("change", () => {
  const selected = resolveAnalysisNetwork(ui.analysisEngine.value, modelInstalled);
  ui.analysisEngine.value = selected;
  safeLocalStorageSet(ANALYSIS_NETWORK_STORAGE_KEY, selected);
  updateAnalysisNote();
  drawWinrateGraph();
});
ui.analysisVisits.addEventListener("change", () => {
  const visits = normalizeAnalysisVisits(ui.analysisVisits.value);
  ui.analysisVisits.value = String(visits);
  safeLocalStorageSet(ANALYSIS_VISITS_STORAGE_KEY, String(visits));
});
ui.territoryEstimate.addEventListener("click", toggleTerritoryMap);
ui.editBoard.addEventListener("click", () => {
  if (!endPhysicalSessionForGameTreeChange("Editing the board manually")) return;
  setEditingBoard(!editingBoard);
});
ui.rotateBoard.addEventListener("click", () => {
  if (!tree) return;
  boardOrientation = nextBoardOrientation(boardOrientation);
  safeLocalStorageSet("gobf-board-orientation", String(boardOrientation));
  drawBoard();
});
ui.editNextPlayer.addEventListener("change", changeEditNextPlayer);
ui.editCycle.addEventListener("click", () => setBoardEditMode("cycle"));
ui.addWhite.addEventListener("click", () => setBoardEditMode("white"));
ui.addBlack.addEventListener("click", () => setBoardEditMode("black"));
ui.deleteStone.addEventListener("click", () => setBoardEditMode("delete"));
ui.engineBackend.addEventListener("change", () => {
  const next = ui.engineBackend.value === "webgpu" && navigator.gpu ? "webgpu" : "cpu";
  ui.engineBackend.value = next; safeLocalStorageSet(ENGINE_BACKEND_STORAGE_KEY, next);
  engine?.close(); engine = null;
  setStatus(next === "cpu" ? "Compute backend set to Eigen CPU (safe default)." : "WebGPU selected. If a GPU validation/device failure occurs, the engine will automatically retry once on Eigen CPU.", "success");
});
ui.clockPause.addEventListener("click", () => {
  if (gameClock.config.mode === "off" || gameClock.flaggedColor) return;
  gameClock = gameClock.paused ? resumeGameClock(gameClock, performance.now()) : pauseGameClock(gameClock, performance.now());
  updateClockUI();
});
ui.timeControl.addEventListener("change", () => {
  ui.customTimePanel.hidden = ui.timeControl.value !== "custom";
  if (ui.timeControl.value === "custom") syncCustomClockFields();
  setStatus(`${selectedClockLabel()} applies to the next New game. The current game's clock is unchanged.`);
});
ui.customClockMode.addEventListener("change", () => {
  syncCustomClockFields();
  setStatus(`${selectedClockLabel()} selected. Its settings apply to the next New game.`);
});
ui.distractionToggle.addEventListener("click", () => toggleDistraction());
ui.distractionExit.addEventListener("click", () => toggleDistraction(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && distractionFree) toggleDistraction(false);
  else if (event.key.toLowerCase() === "d" && !["INPUT","TEXTAREA","SELECT"].includes(document.activeElement?.tagName)) toggleDistraction();
});
ui.importSgf.addEventListener("change", async () => {
  const file = ui.importSgf.files?.[0]; if (!file || busy) return;
  const importGeneration = ++searchGeneration;
  try {
    const source = await file.text(); if (importGeneration !== searchGeneration) return;
    hideBoardPassToast(); cancelAllHoldPasses();
    const clockConfig = selectedClockConfig();
    const meta = readSgfMetadata(source), imported = parseSgfGame(source);
    const sourceKomiKnown = meta.komiKnown;
    const importedRoot = getGameTreeNode(imported, imported.rootId);
    const importedRootNonempty = importedRoot.board.some(row => row.some(stone => stone !== "."));
    if (importedRootNonempty && !meta.komiKnown && !meta.komiExplicitlyUnknown) {
      meta.komi = Number(defaultKomiForRules(meta.rules, meta.handicapKnown ? meta.handicap : 0));
      meta.komiKnown = true;
    }
    if (importGeneration !== searchGeneration) return;
    if (!endPhysicalSessionForGameTreeChange("Importing an SGF file")) return;
    imported.handicap = meta.handicapKnown ? meta.handicap : null; tree = imported; metadata = meta;
    scoringHistory = inferScoringHistory(imported, meta);
    tree.metadata = { ...meta, scoringHistory }; metadata.scoringHistory = scoringHistory;
    const needsSgfRootHistory = sgfNeedsRootHistoryPrompt(imported, meta);
    historyDialogHandled = !needsSgfRootHistory && scoringHistory.complete && metadata.komiKnown !== false; pendingHistoryForImport = false; pendingImportAutoStart = true; pendingScoreFromEndgame = false; pendingAgaFinalWhitePass = false; endgameOfferOpen = false; endgamePromptNodeId = null; endgameClockWasRunning = false; endgamePromptedNodes.clear();
    ui.endgamePrompt.hidden = true; ui.endgameContinue.disabled = false; ui.scoringHistoryDialog.hidden = true;
    for (const [id, value] of [["boardSize",tree.boardSize],["rules",meta.rules],["komi",meta.komiKnown ? meta.komi : ""],["handicap",meta.handicap],["blackName",meta.blackName],["whiteName",meta.whiteName]]) $(id).value = String(value);
    latestHeat = []; clearOwnership(); editingBoard = false; boardEditMode = "cycle"; moveRangeSelection=null; areaSelectionMode=false; boardAreaSelection=null; boardPointerGesture=null; syncEditControls(); ui.analysisSummary.textContent = "No analysis yet.";
    gameClock = createGameClock(clockConfig, current().nextColor, performance.now(), { paused: true });
    loadSettingsProfile(); drawBoard();
    if (needsSgfRootHistory) {
      autoAiPaused = true; syncAutoPlayControl();
      setStatus(`Imported SGF · ${tree.boardSize}×${tree.boardSize} · ${meta.rules} · ${tree.nodes.length - 1} moves. Its root is a setup position, not a complete record from an empty board. Choose whether to enter its earlier history or use defaults.`, "warning");
      const defaultRules = meta.rules;
      // Preserve an explicitly recorded KM. Without one, the new-history
      // solver applies the selected ruleset's default for the resolved
      // handicap (the imported metadata's provisional guess may assume a
      // handicap that the user chooses not to use).
      const defaultKomi = sourceKomiKnown ? Number(meta.komi) : null;
      openPhysicalHistoryPrompt({
        mode: "sgf",
        nextColor: importedRoot.nextColor,
        defaultRules,
        defaultKomi,
      });
    } else if (!scoringHistory.complete || !metadata.komiKnown) {
      autoAiPaused = true; syncAutoPlayControl();
      setStatus(`Imported SGF · ${tree.boardSize}×${tree.boardSize} · ${meta.rules} · ${tree.nodes.length - 1} nodes. Enter known history (or explicitly continue with unknown history) before automatic play.`, "success");
      openScoringHistoryDialog({ forImport: true });
    } else {
      autoAiPaused = false; syncAutoPlayControl();
      maybeOfferEndgameScore(current());
      setStatus(`Imported SGF · ${tree.boardSize}×${tree.boardSize} · ${meta.rules} · ${tree.nodes.length - 1} nodes. Clock reset and paused; SGF did not include a live clock.`, "success");
      scheduleAutomaticMove();
    }
  } catch (error) { if (importGeneration === searchGeneration) setStatus(`SGF import failed: ${error.message}`, "error"); }
  finally { ui.importSgf.value = ""; }
});

// Each network has an independent remembered profile. Setting edits are live
// for the next request and deliberately do not require starting a new game.
for (const id of ["strength","visits","timeMs","threads","humanRank","humanEra"]) {
  $(id).addEventListener("change", () => { persistSettingsProfile(); });
  $(id).addEventListener("input", () => { persistSettingsProfile(); });
}
for (const id of ["blackPlayer","whitePlayer"]) {
  $(id).addEventListener("change", () => {
    engineSettingsColorOverride = null;
    syncPhysicalPlayerControls(); loadSettingsProfile(); updateAnalysisNote(); syncAutoPlayControl(); scheduleAutomaticMove(); drawWinrateGraph();
  });
}
ui.engineSettingsBlack.addEventListener("click", () => {
  if (!bothPlayersAreAi()) return;
  engineSettingsColorOverride = "B";
  loadSettingsProfile();
});
ui.engineSettingsWhite.addEventListener("click", () => {
  if (!bothPlayersAreAi()) return;
  engineSettingsColorOverride = "W";
  loadSettingsProfile();
});
ui.downloadB6.addEventListener("click", () => void downloadStandard("b6c96"));
ui.downloadB10.addEventListener("click", () => void downloadStandard("b10c128"));
ui.downloadTF3.addEventListener("click", () => void downloadStandard("tf3b11c768"));
ui.downloadB18.addEventListener("click", () => void downloadStandard("b18c384nbt"));
ui.downloadB20.addEventListener("click", () => void downloadStandard("b20c256"));
ui.downloadB28.addEventListener("click", () => void downloadStandard("b28c512nbt"));
ui.downloadB40.addEventListener("click", () => void downloadStandard("b40c768nbt"));
ui.downloadHuman.addEventListener("click", () => void downloadHuman());
ui.importNetworkButton.addEventListener("click", () => ui.networkImportFile.click());
ui.networkImportFile.addEventListener("change", async () => {
  const file = ui.networkImportFile.files?.[0];
  try { await importNetworkFile(file); }
  catch (error) { setStatus(`Network import rejected: ${error.message}`, "error"); }
  finally { ui.networkImportFile.value = ""; }
});
$("networksPanel").addEventListener("click", event => {
  const cancel = event.target.closest("[data-cancel-model]");
  if (cancel) { cancelNetworkDownload(cancel.dataset.cancelModel); return; }
  const save = event.target.closest("[data-save-model]");
  if (save) void saveNetworkAs(save.dataset.saveModel).catch(error => setStatus(`Save network failed: ${error.message}`, "error"));
});
function defaultKomiForRules(rules = ui.rules.value, handicap = 0) {
  // The engine's selected preset contributes its own handicap compensation:
  // Chinese N, AGA area N-1, Japanese/AGA territory 0. Handicap komi is the
  // half-point tie-breaker; do not combine the normal even-game komi with N.
  if (Number(handicap) >= 2) return "0.5";
  return rules === "chinese" || rules === "aga-area" || rules === "aga-territory" ? "7.5" : "6.5";
}
function defaultKomiForSelectedRules() {
  return defaultKomiForRules(ui.rules.value, Number(ui.handicap.value || 0));
}
function refreshDefaultKomiAfterSetupChange() {
  // A missing imported komi stays unknown when the user changes only rules or
  // handicap. Update the engine's provisional fallback, not the score fact.
  const komiWasKnown = metadata.komiKnown !== false && String(ui.komi.value ?? "").trim() !== "";
  const nextDefault = Number(defaultKomiForSelectedRules());
  metadata.komi = nextDefault;
  metadata.komiKnown = komiWasKnown;
  ui.komi.value = komiWasKnown ? String(nextDefault) : "";
  applySettingsToMeta();
  if (!komiWasKnown) {
    metadata.komiKnown = false;
    if (tree) tree.metadata = { ...(tree.metadata || {}), komi: nextDefault, komiKnown: false };
  }
}
ui.rules.addEventListener("change", refreshDefaultKomiAfterSetupChange);
ui.handicap.addEventListener("change", refreshDefaultKomiAfterSetupChange);
ui.komi.addEventListener("change", () => {
  const raw = String(ui.komi.value ?? "").trim();
  if (!raw) { metadata.komiKnown = false; setStatus("Komi is unknown. Final score totals will show N/A until you enter the game's komi.", "error"); return; }
  const value = Number(raw);
  if (!Number.isFinite(value) || Math.abs(value) > 100 || !Number.isInteger(value * 2)) {
    setStatus("Komi must be a half-point value between -100 and 100.", "error"); return;
  }
  metadata.komi = value; metadata.komiKnown = true;
});
ui.blackName.addEventListener("change", () => { metadata.blackName = ui.blackName.value.trim() || "Black"; });
ui.whiteName.addEventListener("change", () => { metadata.whiteName = ui.whiteName.value.trim() || "White"; });

setInterval(() => { if (!tree) return; clockExpired(); updateClockUI(); }, 250);
syncCustomClockFields(); ui.customTimePanel.hidden = ui.timeControl.value !== "custom";
setPlayMode("computer");
holdPassBindings.push(bindHoldPassHandle(ui.holdPassLeft), bindHoldPassHandle(ui.holdPassRight));
window.addEventListener("blur", cancelAllHoldPasses);
syncStoneRealismControls();
startNew(); loadSettingsProfile(); syncEditControls(); updateTerritoryUI(); syncAutoPlayControl(); syncHoldPassControls(); drawBoard();
if (stoneSoundsEnabled) void ensureStoneSoundReady();
ui.photoDone.disabled = false; ui.validatePhysical.disabled = true;
window.addEventListener("beforeunload", () => physicalController?.end());
setStatus("Choose a concrete player for each color. The first B6/C96 use displays its verified download progress; B10/C128 and Human SL must be installed in Networks first.");
void refreshModelStatus();


let activeTooltipWrapper = null;
let sharedInfoTooltip = null;
function getSharedInfoTooltip() {
  if (sharedInfoTooltip?.isConnected) return sharedInfoTooltip;
  sharedInfoTooltip = document.createElement("div");
  sharedInfoTooltip.id = "gbfSharedInfoTooltip";
  sharedInfoTooltip.className = "info-tooltip tooltip-portal";
  sharedInfoTooltip.setAttribute("role", "tooltip");
  sharedInfoTooltip.hidden = true;
  document.body.append(sharedInfoTooltip);
  return sharedInfoTooltip;
}
function refreshTooltipStacking(wrapper, active) {
  wrapper.classList.toggle("tooltip-open", active);
  if (!active && activeTooltipWrapper === wrapper) {
    const portal = getSharedInfoTooltip();
    portal.classList.remove("tooltip-visible", "tooltip-above");
    portal.hidden = true;
    activeTooltipWrapper = null;
  }
}
function tooltipContentForWrapper(wrapper) {
  const source = wrapper.querySelector(":scope > .info-tooltip");
  const describedTarget = wrapper.matches("[aria-describedby]")
    ? wrapper
    : wrapper.querySelector("[aria-describedby]");
  const describedIds = (describedTarget?.getAttribute("aria-describedby") || "").split(/\s+/).filter(Boolean);
  const describedSource = describedIds.map(id => document.getElementById(id)).find(element => element?.classList?.contains("info-tooltip"));
  const content = source || describedSource;
  const currentTitle = wrapper.getAttribute("title");
  if (currentTitle) {
    wrapper.dataset.tooltipText = currentTitle;
    wrapper.removeAttribute("title");
  }
  const html = currentTitle
    ? escapeTooltipText(currentTitle)
    : content?.innerHTML || escapeTooltipText(wrapper.dataset.tooltipText || "");
  if (!html) return null;
  if (describedTarget) {
    const ids = (describedTarget.getAttribute("aria-describedby") || "").split(/\s+/)
      .filter(id => id && id !== content?.id && id !== "gbfSharedInfoTooltip");
    ids.push("gbfSharedInfoTooltip");
    describedTarget.setAttribute("aria-describedby", [...new Set(ids)].join(" "));
  } else {
    wrapper.setAttribute("aria-describedby", "gbfSharedInfoTooltip");
  }
  return { html, isMode: wrapper.matches(".mode-choice > button") };
}
function escapeTooltipText(value) {
  return String(value).replace(/[&<>"']/g, char => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}
function positionInfoTooltip(wrapper) {
  const content = tooltipContentForWrapper(wrapper);
  if (!content) return;
  const portal = getSharedInfoTooltip();
  portal.innerHTML = content.html;
  portal.classList.toggle("mode-tooltip", content.isMode);
  portal.classList.remove("tooltip-above");
  portal.hidden = false;
  portal.classList.add("tooltip-visible");
  activeTooltipWrapper = wrapper;
  wrapper.classList.add("tooltip-open");

  // The shared popup lives directly under body and uses fixed viewport
  // coordinates. It is therefore outside every panel, scrolling region and
  // stacking context; no parent overflow or neighboring button can clip it.
  const anchor = wrapper.getBoundingClientRect();
  const viewportWidth = document.documentElement.clientWidth || window.innerWidth;
  const viewportHeight = window.visualViewport?.height || window.innerHeight;
  const gutter = 12;
  const maxWidth = Math.max(120, Math.min(content.isMode ? 310 : 360, viewportWidth - gutter * 2));
  portal.style.width = `${maxWidth}px`;
  portal.style.maxWidth = `${maxWidth}px`;
  portal.style.left = "0px";
  portal.style.top = "0px";
  portal.style.fontSize = content.isMode ? "11px" : "12px";
  portal.style.lineHeight = content.isMode ? "1.4" : "1.5";
  portal.style.maxHeight = "none";
  portal.style.overflow = "visible";

  // Keep informational bubbles free of inner scrollbars. On an unusually
  // short viewport, progressively compact typography until the whole message
  // fits instead of turning the popup into a nested scroll container.
  let popupHeight = portal.getBoundingClientRect().height;
  for (const size of [11.5, 11, 10.5, 10, 9.5]) {
    if (popupHeight <= viewportHeight - gutter * 2) break;
    portal.style.fontSize = `${size}px`;
    portal.style.lineHeight = "1.3";
    popupHeight = portal.getBoundingClientRect().height;
  }

  const roomBelow = viewportHeight - anchor.bottom - gutter;
  const roomAbove = anchor.top - gutter;
  const placeAbove = wrapper.classList.contains("tree-stone") || (popupHeight + 8 > roomBelow && roomAbove > roomBelow);
  let top = placeAbove ? anchor.top - popupHeight - 8 : anchor.bottom + 8;
  top = Math.max(gutter, Math.min(viewportHeight - popupHeight - gutter, top));
  const left = Math.max(gutter, Math.min(viewportWidth - maxWidth - gutter, anchor.left));
  portal.style.left = `${left}px`;
  portal.style.top = `${top}px`;
  portal.style.setProperty("--tooltip-arrow-left", `${Math.max(10, Math.min(maxWidth - 18, anchor.left + anchor.width / 2 - left))}px`);
  portal.classList.toggle("tooltip-above", placeAbove);
}
function installInfoTooltipPositioning() {
  // Delegation covers static help icons and dynamically rendered move stones.
  const selector = ".info-help, .mode-choice > button, button[title], label[title], button[data-tooltip-text], label[data-tooltip-text]";
  const findWrapper = target => target?.closest?.(selector) || null;
  const closeIfInactive = wrapper => {
    if (wrapper.matches(":hover") || wrapper.contains(document.activeElement)) return;
    refreshTooltipStacking(wrapper, false);
  };
  document.addEventListener("pointerover", event => {
    const wrapper = findWrapper(event.target);
    if (!wrapper || wrapper.contains(event.relatedTarget)) return;
    if (activeTooltipWrapper && activeTooltipWrapper !== wrapper) refreshTooltipStacking(activeTooltipWrapper, false);
    positionInfoTooltip(wrapper);
  });
  document.addEventListener("pointerout", event => {
    const wrapper = findWrapper(event.target);
    if (!wrapper || wrapper.contains(event.relatedTarget)) return;
    closeIfInactive(wrapper);
  });
  document.addEventListener("focusin", event => {
    const wrapper = findWrapper(event.target);
    if (wrapper) {
      if (activeTooltipWrapper && activeTooltipWrapper !== wrapper) refreshTooltipStacking(activeTooltipWrapper, false);
      positionInfoTooltip(wrapper);
    }
  });
  document.addEventListener("focusout", event => {
    const wrapper = findWrapper(event.target);
    if (wrapper) window.setTimeout(() => closeIfInactive(wrapper), 0);
  });
  const repositionActive = () => {
    const wrapper = activeTooltipWrapper;
    if (wrapper?.isConnected && (wrapper.matches(":hover") || wrapper.contains(document.activeElement))) positionInfoTooltip(wrapper);
    else if (wrapper) refreshTooltipStacking(wrapper, false);
  };
  window.addEventListener("resize", repositionActive, { passive: true });
  window.addEventListener("scroll", repositionActive, { passive: true, capture: true });
  window.visualViewport?.addEventListener("resize", repositionActive, { passive: true });
  window.visualViewport?.addEventListener("scroll", repositionActive, { passive: true });
}
installInfoTooltipPositioning();

