// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import { applyGoMove, boardSignature } from "./lib/go-game.mjs";

const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const STONE = { B: "X", W: "O" };
const cloneBoard = board => board.map(row => [...row]);

function audioUrl(name) { return new URL(`./audio/${name}.wav`, import.meta.url).href; }

/**
 * Parse one speech-recognition result. Browsers provide alternatives for the
 * same utterance; they are competing hypotheses, not separate words. Using
 * only the best matching alternative avoids turning "next" plus a weaker
 * alternative such as "pass" into one accidental command string.
 */
export function parsePhysicalVoiceCommand(alternatives = []) {
  const ranked = Array.from(alternatives || []).map((item, index) => ({
    text: String(item?.transcript ?? item ?? "").trim().toLowerCase().replace(/[.,!?;:]/g, " ").replace(/\s+/g, " "),
    confidence: Number.isFinite(Number(item?.confidence)) ? Number(item.confidence) : 0,
    index,
  })).filter(item => item.text).sort((a, b) => b.confidence - a.confidence || a.index - b.index);
  for (const item of ranked) {
    const text = item.text;
    if (/\bstop listening\b/.test(text)) return { command: "stop", transcript: text };
    if (/\b(redraw|recalibrate)\b.*\b(corners|points|roi)\b/.test(text) || /\b(redraw|recalibrate)\s+(the\s+)?roi\b/.test(text))
      return { command: "redraw", transcript: text };
    if (/\b(pass|pass now)\b/.test(text)) return { command: "pass", transcript: text };
    if (/\b(next|capture|snap|take (a )?(photo|picture))\b/.test(text)) return { command: "next", transcript: text };
  }
  return null;
}

/**
 * Match one recognized photograph against exactly one legal next SGF move.
 * It tests the rules-correct board (captured stones removed) and, separately,
 * the same placement with captured stones still physically visible. The latter
 * is accepted only as a capture-residue warning; the game tree always receives
 * the legal rules-correct move.
 */
export function physicalBoardDifferences(previous, next) {
  if (!Array.isArray(previous) || !Array.isArray(next) || previous.length !== next.length ||
      previous.some((row, r) => !Array.isArray(row) || !Array.isArray(next[r]) || row.length !== next[r].length))
    throw new Error("Physical comparison needs two boards of the same size.");
  const points = [];
  for (let r = 0; r < previous.length; r++) for (let c = 0; c < previous.length; c++)
    if (previous[r][c] !== next[r][c]) points.push([r, c]);
  return points;
}

/**
 * Match a photographed position against exactly one legal next SGF move.
 * Captured stones may be removed all at once, left on the board, or removed
 * only partially: any subset of the stones captured by this move may still be
 * visible, but no unrelated intersection may change.
 */
export function reconcilePhysicalPosition(current, detectedBoard, uncertain = [], { allowedResidue = [] } = {}) {
  if (!current || !Array.isArray(current.board) || ![9, 13, 19].includes(current.board.length))
    throw new Error("The active SGF position is invalid.");
  const n = current.board.length;
  if (!Array.isArray(detectedBoard) || detectedBoard.length !== n || detectedBoard.some(row =>
    !Array.isArray(row) || row.length !== n || row.some(cell => !['.', 'X', 'O'].includes(cell))))
    throw new Error("The recognition result is not a valid Go position.");
  const detected = boardSignature(detectedBoard), previous = boardSignature(current.board);
  const allowedResidueMap = new Map((allowedResidue || []).map(([r, c, stone]) => [`${r},${c}`, stone]));
  if (detected === previous) throw new Error("The recognized position is unchanged. This is not automatically a pass; say or click Pass explicitly.");
  if (current.consecutivePasses >= 2) throw new Error("This SGF line has ended after two passes. Select an earlier node or start a new game.");
  const color = current.nextColor;
  const candidates = [];
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    if (current.board[r][c] !== '.' || detectedBoard[r][c] !== STONE[color]) continue;
    let result;
    try { result = applyGoMove(current.board, color, [r,c], current.koBanSignature); }
    catch { continue; }
    const capturedPoints = [];
    let matches = true, residue = false;
    for (let rr = 0; rr < n && matches; rr++) for (let cc = 0; cc < n; cc++) {
      const before = current.board[rr][cc], after = result.board[rr][cc], observed = detectedBoard[rr][cc];
      // A captured stone may still be sitting on the physical board, or may
      // already have been removed. Partial cleanup is therefore also valid.
      if (before !== '.' && after === '.' && before !== STONE[color]) {
        capturedPoints.push([rr, cc]);
        if (observed !== '.' && observed !== before) { matches = false; break; }
        if (observed === before) residue = true;
      } else if (observed !== after) {
        // In AI-play mode the engine may have captured stones one ply before
        // the photographed human reply. The photo arrives after both physical
        // placements, so allow only known stones from the prior accepted photo
        // that the engine has since removed from the SGF board.
        const residueStone = allowedResidueMap.get(`${rr},${cc}`);
        if (residueStone && observed === residueStone && after === '.') residue = true;
        else { matches = false; break; }
      }
    }
    if (matches) candidates.push({ move:[r,c], captures:result.captures, residue });
  }
  if (candidates.length !== 1) {
    const explanation = candidates.length > 1
      ? "More than one legal move matches this photograph; the application will not guess."
      : "No legal single-move transition matches the photograph. The board may contain an extra/missing stone, a wrong-color stone, a missed move, or more than one new move.";
    const confidenceNote = uncertain?.length
      ? ` The recognizer flagged ${uncertain.length} low-confidence intersection(s); its current best-guess position did not match a unique legal move.`
      : "";
    throw new Error(`${explanation}${confidenceNote} Compare the previous and new boards, then correct only the changed intersections. The SGF was not changed.`);
  }
  return candidates[0];
}


/**
 * Rank an imperfect detector board by its minimum cell disagreement with any
 * legal one-move continuation of the same SGF reference. Captured-stone
 * residue allowances exactly mirror reconcilePhysicalPosition(). Lower is
 * better; this function never changes or accepts the SGF position.
 */
/** Only a true zero-candidate/unchanged result may trigger the original detector.
 * Ambiguous matches, invalid sequences and all other failures retain the manual
 * correction path without running another classifier.
 */
export function isLegacyFallbackSequenceMismatch(error) {
  const message = String(error?.message || error || "");
  return /^No legal single-move transition matches/.test(message) ||
    /^The recognized position is unchanged\./.test(message);
}

export function scorePhysicalDetection(current, detectedBoard, { allowedResidue = [] } = {}) {
  if (!current || !Array.isArray(current.board) || ![9, 13, 19].includes(current.board.length))
    throw new Error("The active SGF position is invalid.");
  const n = current.board.length;
  if (!Array.isArray(detectedBoard) || detectedBoard.length !== n || detectedBoard.some(row =>
    !Array.isArray(row) || row.length !== n || row.some(cell => !['.', 'X', 'O'].includes(cell))))
    throw new Error("The recognition result is not a valid Go position.");
  if (current.consecutivePasses >= 2) return { distance: Infinity, bestMove: null, legalMovesScored: 0 };
  const color = current.nextColor;
  const placedStone = STONE[color];
  const allowedResidueMap = new Map((allowedResidue || []).map(([r,c,stone]) => [`${r},${c}`, stone]));
  let distance = Infinity, bestMove = null, tiedBestMoves = 0, legalMovesScored = 0;
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    if (current.board[r][c] !== '.') continue;
    let result;
    try { result = applyGoMove(current.board, color, [r,c], current.koBanSignature); }
    catch { continue; }
    legalMovesScored++;
    let mismatches = 0;
    for (let rr = 0; rr < n; rr++) for (let cc = 0; cc < n; cc++) {
      const before = current.board[rr][cc], after = result.board[rr][cc], observed = detectedBoard[rr][cc];
      if (before !== '.' && after === '.' && before !== placedStone) {
        // Any subset of stones captured by this move may remain physically.
        if (observed !== '.' && observed !== before) mismatches++;
      } else if (after === '.') {
        // A previously captured physical stone can remain until lifted.
        const residueStone = allowedResidueMap.get(`${rr},${cc}`);
        if (residueStone && observed === residueStone) continue;
        if (observed !== '.') mismatches++;
      } else if (observed !== after) mismatches++;
    }
    if (mismatches < distance) {
      distance = mismatches;
      bestMove = [r,c];
      tiedBestMoves = 1;
    } else if (mismatches === distance) tiedBestMoves++;
  }
  return { distance, bestMove, tiedBestMoves, legalMovesScored };
}

/**
 * Physical camera/voice adapter. The SGF tree remains in site-play/app.mjs;
 * this controller only reads corrected 19.34.3 snapshots and requests moves
 * through callbacks supplied by the main application.
 */
export class PhysicalBoardController {
  constructor({ frame, getCurrent, onMove, onPass, setStatus, setVoiceStatus, getPlayer, getPhysicalColor, onRedraw = null,
    speechAvailabilityTimeoutMs = 15000, speechInstallTimeoutMs = 60000 }) {
    this.frame = frame;
    this.getCurrent = getCurrent;
    this.onMove = onMove;
    this.onPass = onPass;
    this.setStatus = setStatus;
    this.setVoiceStatus = setVoiceStatus;
    this.getPlayer = getPlayer;
    this.getPhysicalColor = getPhysicalColor;
    this.onRedraw = onRedraw;
    this.mode = null;
    this.active = false;
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.recognition = null;
    this.listening = false;
    this.recognitionRestartTimer = null;
    this.recognitionRestartCount = 0;
    this.busy = false;
    this.lastAccepted = null;
    this.acceptedPhysicalTurns = 0;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    this.lastPhysicalBoard = null;
    // SGF position corresponding to the last accepted physical photograph.
    // Retained separately because the AI may advance the SGF before the next photo.
    this.lastPhysicalSgfBoard = null;
    this.lastPhysicalSgfKoBanSignature = null;
    this.lastVoiceActionAt = 0;
    this.pendingEnginePlacement = null;
    this.reviewCorrection = null;
    // Firefox 160+ uses the newer on-device Web Speech API when available.
    // Chromium stays on the established Web Speech path by default: the
    // browser may expose install()/available() even when its speech component
    // download is unavailable or never settles on a given desktop build.
    this.voiceSetupPending = false;
    this.localSpeechApi = null;
    this.localSpeechInstallReady = false;
    this.localSpeechInstallInProgress = false;
    this.localSpeechPackInstalled = false;
    this.voiceSetupId = 0;
    this.voiceStartAttempted = false;
    this.voiceUnavailable = false;
    this.localSpeechCheckRetryReady = false;
    this.localSpeechInstallTimedOut = false;
    this.browserSpeechFallbackAvailable = false;
    this.browserSpeechFallbackActive = false;
    this.speechAvailabilityTimeoutMs = Math.max(100, Number(speechAvailabilityTimeoutMs) || 15000);
    this.speechInstallTimeoutMs = Math.max(100, Number(speechInstallTimeoutMs) || 60000);
    this.voiceSetupTimer = null;
  }

  clearVoiceSetupTimer() {
    if (this.voiceSetupTimer !== null) {
      clearTimeout(this.voiceSetupTimer);
      this.voiceSetupTimer = null;
    }
  }

  speechBrowserFamily() {
    const ua = String(globalThis.window?.navigator?.userAgent || globalThis.navigator?.userAgent || "");
    if (/Firefox\//i.test(ua)) return "Firefox";
    if (/(?:Chrome|Chromium|CriOS)\//i.test(ua)) return "Chromium";
    return "this browser";
  }

  localSpeechInstallPendingMessage() {
    const browser = this.speechBrowserFamily();
    if (browser === "Firefox")
      return "Requesting the English offline speech model from Firefox. Firefox may show a site permission prompt for the model download.";
    if (browser === "Chromium")
      return "Requesting the English offline speech model from Chromium. Chromium may download it without showing a separate permission prompt; this page will report when the request finishes.";
    return "Requesting the English offline speech model. A separate browser permission prompt may not appear; this page will report when the request finishes.";
  }

  bridge() {
    const bridge = this.frame?.contentWindow?.GoBoardFellowPhotoBridge;
    if (!bridge) throw new Error("The photo-recognition page is not ready. Wait for it to finish loading.");
    return bridge;
  }

  begin(mode) {
    if (!['record', 'play'].includes(mode)) throw new Error("Choose a supported physical-board mode.");
    this.mode = mode;
    this.active = true;
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.lastAccepted = null;
    this.acceptedPhysicalTurns = 0;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    this.pendingEnginePlacement = null;
    this.reviewCorrection = null;
    this.bridge().setPhysicalSession(true);
    const current = this.getCurrent();
    this.lastPhysicalSgfBoard = cloneBoard(current.board);
    this.lastPhysicalSgfKoBanSignature = current.koBanSignature || null;
    try { this.lastPhysicalBoard = cloneBoard(this.bridge().getSnapshot().board); } catch { this.lastPhysicalBoard = cloneBoard(current.board); }
    this.setStatus(mode === 'record'
      ? "Recording physical game · both players use the physical board. Capture each move or say Next."
      : "Playing on the physical board · your selected KataGo/Human SL player will respond automatically.");
    if (this.bridge().cameraReady()) this.setStatus("Camera ready · after each physical move, click Capture next move or say Next when voice listening is active.");
    else this.setStatus("Starting photo imported · enable the live camera before capturing subsequent moves.");
  }

  end() {
    this.stopListening();
    this.active = false;
    this.mode = null;
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.pendingEnginePlacement = null;
    this.reviewCorrection = null;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    this.acceptedPhysicalTurns = 0;
    this.lastPhysicalBoard = null;
    this.lastPhysicalSgfBoard = null;
    this.lastPhysicalSgfKoBanSignature = null;
    try { this.bridge().setPhysicalSession(false); this.bridge().stopCamera(); } catch {}
    this.setStatus("Physical-board session ended. The accepted SGF game remains open in the main board.");
  }

  capture() {
    if (!this.active) throw new Error("Start a physical-board session first.");
    if (this.pendingSnapshot) throw new Error("A physical-board photograph is already being processed or reviewed.");
    const current = this.getCurrent();
    if (this.mode === "play" && this.getPlayer(current.nextColor) !== "human" && !this.pendingEnginePlacement)
      throw new Error("The AI is still to play. Wait for its move to appear on the main board, place it on the physical board, then capture your reply.");
    const bridge = this.bridge();
    if (typeof bridge.cameraReady === "function" && !bridge.cameraReady())
      throw new Error("No live camera is active. Enable the camera before capturing the next physical move.");
    // Mark the photo pending before invoking the iframe. Chrome may emit a
    // no-speech event at the same time as the synthetic capture click; that
    // idle microphone event must not overwrite the capture status.
    this.pendingSnapshot = true;
    this.snapshotReadyForValidation = false;
    this.reviewCorrection = null;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    this.setStatus("Capturing photograph… the 19.34.3 grid and stone pipeline will start automatically. Microphone activation is not required.");
    try { bridge.triggerCapture(); }
    catch (error) {
      this.pendingSnapshot = false;
      this.snapshotReadyForValidation = false;
      throw error;
    }
    return true;
  }

  snapshotFailed(message) {
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.reviewCorrection = null;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    const detail = String(message || "The photo-recognition pipeline did not complete.");
    this.setStatus(`Photo capture/recognition failed: ${detail} You can retry Capture next move; microphone activation is not required.`, "error");
    return false;
  }

  getComparisonReference() {
    const current = this.getCurrent();
    if (this.mode === "play") {
      // The normal path is the explicit placement set by announceEngineMove.
      // Also recover it from the current SGF node: some engine/UI transitions
      // can complete the SGF append before the announcement callback runs.
      // In that case the node itself is the authoritative record of the AI
      // ply, and the physical comparison must still include that stone.
      const inferredEngineMove = current?.color && current?.source &&
        current.source !== "Physical board" && current.source !== "Human" &&
        this.getPlayer(current.color) !== "human"
        ? {
            nodeId: current.id,
            signature: boardSignature(current.board),
            board: cloneBoard(current.board),
            color: current.color,
            pass: Boolean(current.pass || !current.move),
            move: current.move || null,
            coordinate: null,
          }
        : null;
      const pending = this.pendingEnginePlacement || inferredEngineMove;
      if (!pending) {
        return {
          board: cloneBoard(this.lastPhysicalBoard || current.board),
          kind: "last-physical-photo",
          expectedLegalPlies: 1,
          physicalPliesSincePhoto: 1,
          engineSequenceVerified: true,
          currentIsAfterEngine: false,
          label: "Last accepted physical photograph",
          description: "One physical move is expected from the last accepted photograph.",
        };
      }
      const currentIsAfterEngine = boardSignature(current.board) === pending.signature;
      // In this unified app the engine move is already committed to the main
      // SGF before announceEngineMove() runs. Therefore the visible Previous
      // board is the post-AI position and the photograph must be exactly one
      // human ply beyond it. Relative to the last photograph it is a two-ply
      // physical sequence (AI move, then human reply).
      const previousSgf = this.lastPhysicalSgfBoard || this.lastPhysicalBoard || current.board;
      let engineSequenceVerified = false;
      try {
        const replay = applyGoMove(previousSgf, pending.color, pending.pass ? null : pending.move, this.lastPhysicalSgfKoBanSignature);
        engineSequenceVerified = boardSignature(replay.board) === pending.signature;
      } catch {}
      return {
        board: cloneBoard(currentIsAfterEngine ? current.board : pending.board || current.board),
        kind: "after-ai-move",
        enginePass: Boolean(pending.pass),
        expectedLegalPlies: 1,
        physicalPliesSincePhoto: engineSequenceVerified ? (pending.pass ? 1 : 2) : null,
        engineSequenceVerified,
        currentIsAfterEngine,
        label: pending.pass ? "Position after AI pass" : "Position after AI move",
        description: pending.pass
          ? "The AI passed, so no AI stone is added to the photograph. One human move is expected from this unchanged board."
          : engineSequenceVerified
            ? "The previous view includes the AI move. One human move is expected from this position (two physical placements since the last photograph)."
            : "The previous view is the AI move's SGF position. One human move is expected from this position.",
      };
    }
    return {
      board: cloneBoard(this.lastPhysicalBoard || current.board),
      kind: "last-physical-photo",
      expectedLegalPlies: 1,
      physicalPliesSincePhoto: 1,
      engineSequenceVerified: true,
      currentIsAfterEngine: true,
      label: "Last accepted physical photograph",
      description: "One physical move is expected from the last accepted photograph.",
    };
  }

  resetReviewToComparisonBaseline() {
    if (!this.active || !this.pendingSnapshot || !this.snapshotReadyForValidation)
      throw new Error("Capture and finish recognizing a photograph before resetting its detected position.");
    const reference = this.getComparisonReference();
    this.setReviewCorrection(reference.board, []);
    return reference;
  }

  redrawCorners() {
    this.bridge().redrawRegion();
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.reviewCorrection = null;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    this.setStatus("Board region cleared. Select four approximate ROI points again, or use the whole photograph; then detect the board.");
    // A redraw command clears the recognizer's ROI, so the full editor must be
    // brought back into view immediately; otherwise the next capture would
    // run with no visible way to select the replacement region.
    this.onRedraw?.();
  }

  snapshotReady() {
    if (!this.active) return;
    this.pendingSnapshot = true;
    this.snapshotReadyForValidation = true;
    this.setStatus("Recognition complete · inspect/correct the board, then click Validate detected move. No SGF change has been made yet.");
  }

  setReviewCorrection(board, uncertain = []) {
    if (!Array.isArray(board)) throw new Error("The corrected physical-board position is invalid.");
    this.reviewCorrection = { board: cloneBoard(board), uncertain: uncertain.map(point => [...point]) };
  }

  clearReviewCorrection() { this.reviewCorrection = null; }

  selectDetectionCandidate(id) {
    if (!this.detectionCandidates?.[id]) throw new Error("That detector result is no longer available. Capture the board again.");
    this.selectedDetectionId = id;
    this.reviewCorrection = null;
    return this.inspectSnapshot();
  }

  inspectSnapshot() {
    if (!this.active) return { kind: "error", error: new Error("No physical-board session is active.") };
    if (!this.pendingSnapshot) return { kind: "error", error: new Error("Capture a new physical-board image before checking a move.") };
    if (!this.snapshotReadyForValidation) return { kind: "error", error: new Error("Wait for the new physical-board image to finish recognition.") };
    let snap;
    try { snap = this.bridge().getSnapshot(); }
    catch (error) { return { kind: "error", error }; }
    const current = this.getCurrent();
    const comparison = this.getComparisonReference();
    if (this.mode === "play" && comparison.kind === "after-ai-move" && !comparison.currentIsAfterEngine)
      return { kind: "mismatch", snapshot: snap, detectedBoard: this.reviewCorrection?.board || snap.board,
        comparison, error: new Error("The AI move is not yet reflected in the current SGF position. Wait for the engine move to finish committing before validating the physical reply.") };
    if (this.mode === "play" && comparison.kind === "after-ai-move" && !comparison.engineSequenceVerified)
      return { kind: "mismatch", snapshot: snap, detectedBoard: this.reviewCorrection?.board || snap.board,
        comparison, error: new Error("The AI move in the current SGF cannot be verified as the next move after the last accepted physical photograph. The comparison must be exactly one AI move plus one human reply (or one human reply after an AI pass). Check the previous position and selected game line before accepting.") };
    if (snap.boardSize !== current.boardSize)
      return { kind: "mismatch", snapshot: snap, detectedBoard: this.reviewCorrection?.board || snap.board,
        comparison, error: new Error(`Detected board is ${snap.boardSize}×${snap.boardSize}; the active SGF is ${current.boardSize}×${current.boardSize}. Correct the detector's board-size selection.`) };

    const allowedResidue = [];
    // Keep the existing captured-stone allowances unchanged. The scorer and
    // both detector candidates receive this exact same set.
    if (Array.isArray(this.lastPhysicalBoard) && this.lastPhysicalBoard.length === current.boardSize) {
      for (let r = 0; r < current.boardSize; r++) for (let c = 0; c < current.boardSize; c++) {
        const oldPhysicalStone = this.lastPhysicalBoard[r][c];
        if (oldPhysicalStone !== '.' && current.board[r][c] === '.')
          allowedResidue.push([r, c, oldPhysicalStone]);
      }
    }

    const selectedStored = this.detectionCandidates?.[this.selectedDetectionId || this.detectionCandidates.defaultId];
    const detectedBoard = this.reviewCorrection?.board || selectedStored?.board || snap.board;
    const uncertain = this.reviewCorrection?.uncertain || selectedStored?.uncertain || snap.uncertain || [];
    const runFallback = !this.reviewCorrection && !this.detectionCandidates &&
      (this.mode === "record" || this.mode === "play") && this.acceptedPhysicalTurns >= 1;

    // In physical-vs-AI mode the engine move is already in the SGF. If the
    // photo contains only that move, do not treat it as a bad detector result
    // and do not run the fallback: the user has not made a physical reply yet.
    if (this.mode === "play" && comparison.kind === "after-ai-move") {
      const normalized = cloneBoard(detectedBoard);
      for (const [r, c, stone] of allowedResidue)
        if (normalized[r]?.[c] === stone) normalized[r][c] = '.';
      if (boardSignature(normalized) === boardSignature(current.board)) {
        const engineOnlyMessage = comparison.enginePass
          ? "The engine passed. A pass does not change the photographed stones. Now play your physical move or use Pass; capture only after you have made a human move."
          : "The photograph shows the engine's move, but no human reply yet. Place the engine stone, play your move on the physical board, then capture again.";
        return { kind: "engine-only", snapshot: snap, detectedBoard, uncertain, comparison,
          error: new Error(engineOnlyMessage) };
      }
    }

    const assessBoard = (board, points) => {
      try { return { candidate: reconcilePhysicalPosition(current, board, points, { allowedResidue }), error: null }; }
      catch (error) { return { candidate: null, error }; }
    };

    // First evaluate the primary neural result. The original algorithm is only
    // invoked for a genuine zero-candidate sequence mismatch, never for a
    // correct, ambiguous, unchanged, engine-only, first-turn or invalid-sequence
    // state. The existing SGF reference and one-ply rule remain authoritative.
    let primary = assessBoard(detectedBoard, uncertain);
    const primaryIsSequenceMismatch = primary.error && isLegacyFallbackSequenceMismatch(primary.error);
    if (!this.reviewCorrection && !this.detectionCandidates && runFallback && primaryIsSequenceMismatch) {
      try {
        const fallbackRunner = this.bridge().runLegacyStoneDetectionFallback;
        if (typeof fallbackRunner !== "function")
          throw new Error("The photo recognizer does not expose the original Go Board Fellow detector.");
        const fallback = fallbackRunner.call(this.bridge());
        if (!fallback || fallback.boardSize !== current.boardSize || !Array.isArray(fallback.board))
          throw new Error("The original Go Board Fellow detector returned an invalid board or mismatched board size.");
        const neuralScore = scorePhysicalDetection(current, snap.board, { allowedResidue });
        const legacyScore = scorePhysicalDetection(current, fallback.board, { allowedResidue });
        const defaultId = legacyScore.distance < neuralScore.distance ? "original" : "neural";
        this.detectionCandidates = {
          neural: { id: "neural", label: "Neural detector", board: cloneBoard(snap.board), uncertain: (snap.uncertain || []).map(point => [...point]), score: neuralScore },
          original: { id: "original", label: "Original Go Board Fellow", board: cloneBoard(fallback.board), uncertain: (fallback.uncertain || []).map(point => [...point]), score: legacyScore, diagnostics: fallback.diagnostics || null },
          defaultId,
        };
        this.selectedDetectionId = defaultId;
        const selected = this.detectionCandidates[defaultId];
        const selectedAssessment = assessBoard(selected.board, selected.uncertain);
        // A fallback result is deliberately presented for confirmation even
        // if it already matches exactly. Do not silently accept a second
        // detector's result; the user sees the comparison and chooses Accept.
        return {
          kind: "mismatch", fallbackReview: true, snapshot: snap,
          detectedBoard: selected.board, uncertain: selected.uncertain,
          candidate: selectedAssessment.candidate,
          error: selectedAssessment.error || new Error("The original detector found a unique legal move. Review the two detector results and explicitly accept the selected board."),
          comparison, current, allowedResidue, detectionCandidates: this.detectionCandidates,
          selectedDetectionId: defaultId, selectedDetection: selected.label,
          neuralScore, legacyScore, fallbackDiagnostics: fallback.diagnostics || null,
        };
      } catch (fallbackError) {
        // Keep the original failure and manual-correction workflow available.
        // A legacy fallback failure must never prevent a user from correcting
        // the neural result by hand.
        this.fallbackError = fallbackError;
      }
    }

    // If the user selected one of the stored detector candidates, keep its
    // comparison chooser open. If a manual edit now validates, use the normal
    // strict match result so the existing Accept control behaves unchanged.
    if (this.detectionCandidates && !this.reviewCorrection) {
      const selected = this.detectionCandidates[this.selectedDetectionId || this.detectionCandidates.defaultId];
      const assessment = assessBoard(selected.board, selected.uncertain);
      return {
        kind: "mismatch", fallbackReview: true, snapshot: snap,
        detectedBoard: selected.board, uncertain: selected.uncertain,
        candidate: assessment.candidate, error: assessment.error || new Error("The selected detector result is a unique legal move. Explicitly accept it after reviewing the comparison."),
        comparison, current, allowedResidue, detectionCandidates: this.detectionCandidates,
        selectedDetectionId: selected.id, selectedDetection: selected.label,
        neuralScore: this.detectionCandidates.neural.score,
        legacyScore: this.detectionCandidates.original.score,
        fallbackDiagnostics: this.detectionCandidates.original.diagnostics || null,
      };
    }

    if (this.reviewCorrection) primary = assessBoard(this.reviewCorrection.board, this.reviewCorrection.uncertain);
    const selectedCandidate = this.detectionCandidates?.[this.selectedDetectionId || this.detectionCandidates.defaultId];
    const detectorMeta = this.detectionCandidates ? {
      detectionCandidates: this.detectionCandidates,
      selectedDetectionId: selectedCandidate?.id || this.selectedDetectionId,
      selectedDetection: selectedCandidate?.label || null,
      neuralScore: this.detectionCandidates.neural.score,
      legacyScore: this.detectionCandidates.original.score,
      fallbackDiagnostics: this.detectionCandidates.original.diagnostics || null,
    } : {};
    if (primary.candidate)
      return { kind: "match", snapshot: snap, detectedBoard, uncertain, candidate: primary.candidate, current, comparison, ...detectorMeta };
    return { kind: "mismatch", snapshot: snap, detectedBoard, uncertain, comparison, current, ...detectorMeta,
      fallbackError: this.fallbackError || null, error: primary.error };
  }

  discardPendingSnapshot({ keepEnginePlacement = true } = {}) {
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.reviewCorrection = null;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    if (!keepEnginePlacement) this.pendingEnginePlacement = null;
  }

  acceptSnapshot() {
    if (this.busy) throw new Error("A physical-board validation is already in progress.");
    const assessment = this.inspectSnapshot();
    const confirmedFallbackMatch = assessment.kind === "mismatch" && assessment.fallbackReview && assessment.candidate;
    if (assessment.kind !== "match" && !confirmedFallbackMatch)
      throw assessment.error || new Error("The photographed position is not a unique legal next move.");
    const { current, detectedBoard, candidate, uncertain } = assessment;
    const color = current.nextColor;
    if (this.mode === 'play' && this.getPlayer(color) !== 'human')
      throw new Error(`${color === 'B' ? 'Black' : 'White'} is controlled by the engine. Wait for its response, place that stone on the physical board, play your move, then capture.`);
    this.busy = true;
    try {
      const node = this.onMove(color, candidate.move);
      if (!node) throw new Error("The main game tree rejected the detected move; the SGF was not advanced.");
      this.lastPhysicalBoard = cloneBoard(detectedBoard);
      this.acceptedPhysicalTurns++;
      this.detectionCandidates = null;
      this.selectedDetectionId = null;
      this.fallbackError = null;
      this.lastPhysicalSgfBoard = cloneBoard(this.getCurrent().board);
      this.lastPhysicalSgfKoBanSignature = this.getCurrent().koBanSignature || null;
      this.pendingEnginePlacement = null;
      this.reviewCorrection = null;
      this.pendingSnapshot = false;
      this.snapshotReadyForValidation = false;
      const coordinate = `${COLUMNS[candidate.move[1]]}${current.boardSize-candidate.move[0]}`;
      const confidenceNote = uncertain?.length
        ? ` The recognizer flagged ${uncertain.length} low-confidence intersection(s), but its best-guess board matched exactly one legal move; no point-by-point confirmation was needed.`
        : "";
      if (candidate.residue) {
        const warning = `${color === 'B' ? 'Black' : 'White'} played ${coordinate}. ${candidate.captures} captured stone(s) remain partly or wholly on the physical board. Remove any captured stones before the next turn.${confidenceNote}`;
        this.setStatus(warning, "warning");
        void this.speak(warning);
      } else {
        const message = `${color === 'B' ? 'Black' : 'White'} ${coordinate} accepted and added to the main SGF game.${candidate.captures ? ` ${candidate.captures} captured stone(s) removed.` : ""}${confidenceNote}`;
        this.setStatus(message, confidenceNote ? "warning" : "success");
      }
      return { node, ...candidate, coordinate, uncertainCount: uncertain?.length || 0 };
    } finally { this.busy = false; }
  }

  validate() { return this.acceptSnapshot(); }

  pass() {
    if (!this.active) throw new Error("No physical-board session is active.");
    const current = this.getCurrent();
    if (this.mode === 'play' && this.getPlayer(current.nextColor) !== 'human')
      throw new Error("The engine is to play; wait for its move rather than passing for it.");
    const node = this.onPass(current.nextColor);
    if (!node) throw new Error("The pass could not be committed.");
    this.acceptedPhysicalTurns++;
    this.detectionCandidates = null;
    this.selectedDetectionId = null;
    this.fallbackError = null;
    this.pendingSnapshot = false;
    this.snapshotReadyForValidation = false;
    this.pendingEnginePlacement = null;
    this.reviewCorrection = null;
    const afterPass = this.getCurrent();
    this.lastPhysicalSgfBoard = cloneBoard(afterPass.board);
    this.lastPhysicalSgfKoBanSignature = afterPass.koBanSignature || null;
    this.setStatus(`${current.nextColor === 'B' ? 'Black' : 'White'} passed and the SGF was updated.`);
    void this.sayPass(current.nextColor);
    return node;
  }

  async announceEngineMove(node, playerName = 'KataGo') {
    if (!this.active || this.mode !== 'play' || !node) return;
    const pass = Boolean(node.pass || !node.move);
    const coordinate = !pass && node.move
      ? `${COLUMNS[node.move[1]]}${node.board.length-node.move[0]}` : null;
    this.pendingEnginePlacement = {
      nodeId: node.id,
      signature: boardSignature(node.board),
      board: cloneBoard(node.board),
      color: node.color,
      pass,
      move: node.move || null,
      coordinate,
    };
    if (node.pass || !node.move) {
      await this.sayPass(node.color);
      this.setStatus(`${playerName} passed. Record the pass on the physical board (no stone placement), then continue.`);
      return;
    }
    const [r,c] = node.move, coord = `${COLUMNS[c]}${node.board.length-r}`;
    this.setStatus(`${playerName} plays ${coord}. Place ${node.color === 'B' ? 'Black' : 'White'} at ${coord} on the physical board before your next turn.`);
    await this.playFragments([node.color === 'B' ? 'black' : 'white', COLUMNS[c].toLowerCase(), String(node.board.length-r)]);
    if (!this.lastAudioWorked) await this.speak(`${node.color === 'B' ? 'Black' : 'White'} plays ${coord}`);
  }

  async sayPass(color) {
    await this.playFragments([color === 'B' ? 'black' : 'white', 'pass']);
    if (!this.lastAudioWorked) await this.speak(`${color === 'B' ? 'Black' : 'White'} passes`);
  }

  async playFragments(names) {
    this.lastAudioWorked = true;
    try {
      for (const name of names) {
        const audio = new Audio(audioUrl(name));
        await new Promise((resolve, reject) => {
          audio.addEventListener('ended', resolve, { once:true });
          audio.addEventListener('error', reject, { once:true });
          audio.play().catch(reject);
        });
      }
    } catch { this.lastAudioWorked = false; }
  }

  async speak(message) {
    this.lastAudioWorked = false;
    if ('speechSynthesis' in window && 'SpeechSynthesisUtterance' in window) {
      try {
        const utterance = new SpeechSynthesisUtterance(message);
        utterance.lang = 'en-US'; utterance.rate = 0.94;
        window.speechSynthesis.cancel(); window.speechSynthesis.speak(utterance);
        this.lastAudioWorked = true;
      } catch {}
    }
    if (!this.lastAudioWorked) {
      const fragments = /captured stone/i.test(message) && /remove/i.test(message)
        ? ['warning', 'remove-captured'] : ['warning'];
      await this.playFragments(fragments);
    }
  }

  createRecognition(API, localOnly = false) {
    const recognition = new API();
    recognition.lang = 'en-US';
    recognition.continuous = true;
    // Match the original Go-Board-Fellow configuration: ask the browser for
    // complete utterances, not streaming interim fragments. This command UI
    // only needs short, end-of-utterance results such as “next” and “pass”.
    // Chromium's original working path used continuous=true/interimResults=false.
    recognition.interimResults = false;
    // Restore the exact tested v3.0.2 short-command settings. Five alternatives
    // gives the parser a little more room for short words without enabling
    // interim fragments; commands are still executed only from final results.
    recognition.maxAlternatives = 5;
    // Match v3.0.2: only opt into the strict local path when requested.
    // The browser-selected path leaves the property alone except where the
    // Chromium compatibility branch explicitly requests processLocally=false.
    if (localOnly && 'processLocally' in recognition) recognition.processLocally = true;

    const debug = (event, detail = '') => {
      // Keep diagnostics useful without writing recognized speech into logs.
      try { console.info(`[Go Board Fellow voice] ${event}${detail ? ` · ${detail}` : ''}`); } catch {}
    };
    const commandHelp = 'Say Next, Pass, Redraw four corners, or Stop listening.';
    const browserSelectedSpeechNotice = this.speechBrowserFamily() === 'Chromium'
      ? "Chromium chooses whether to process speech on-device or online; this page cannot force that choice. If it uses online recognition, audio is sent to Google's speech service."
      : "The browser chooses its speech-recognition engine; online processing may send microphone audio to its provider.";
    let sessionSpeechStarted = false;
    let sessionReceivedResult = false;
    recognition.onstart = () => {
      sessionSpeechStarted = false;
      sessionReceivedResult = false;
      this.recognitionRestartCount = 0;
      debug('recognition started', localOnly ? 'on-device requested' : 'browser-selected engine (local or online)');
      if (this.listening && this.recognition === recognition)
        this.setVoiceStatus(localOnly
          ? `Microphone ready · on-device recognition is required for this session. ${commandHelp}`
          : `Microphone ready · ${browserSelectedSpeechNotice} ${commandHelp}`);
    };
    recognition.onaudiostart = () => {
      debug('audio capture started');
      if (this.listening && this.recognition === recognition)
        this.setVoiceStatus('Microphone capture started · waiting for speech…');
    };
    recognition.onsoundstart = () => {
      debug('browser sound-start event (some sound detected; not necessarily speech)');
    };
    recognition.onsoundend = () => {
      debug('browser sound-end event (sound is no longer detected)');
    };
    recognition.onspeechstart = () => {
      sessionSpeechStarted = true;
      debug('browser speech-start event (recognition service classified input as speech; no transcript yet)');
      if (this.listening && this.recognition === recognition)
        this.setVoiceStatus('Browser speech detector reports speech activity · waiting for recognized words…');
    };
    recognition.onspeechend = () => {
      debug('browser speech-end event (recognition service stopped detecting speech; no transcript implied)');
      if (this.listening && this.recognition === recognition && !this.pendingSnapshot)
        this.setVoiceStatus('Browser speech detector reports speech has ended · waiting for transcript text…');
    };
    recognition.onaudioend = () => debug('audio capture ended');
    recognition.onnomatch = () => {
      sessionReceivedResult = true;
      debug('recognizer returned no match');
      if (this.listening && this.recognition === recognition && !this.pendingSnapshot)
        this.setVoiceStatus(`The browser processed speech but could not match words. Try again. ${commandHelp}`);
    };

    recognition.onresult = event => {
      sessionReceivedResult = true;
      // Never log transcript text: the visible status is sufficient feedback.
      debug('recognition result event', `${event.results?.length ?? 0} result(s)`);
      for (let i = event.resultIndex ?? 0; i < event.results.length; i++) {
        const result = event.results[i];
        const best = result?.[0];
        const spoken = String(best?.transcript ?? '').trim();
        if (!result.isFinal) {
          if (spoken && this.listening && this.recognition === recognition && !this.pendingSnapshot)
            this.setVoiceStatus(`Hearing: “${spoken}” · waiting for you to finish…`);
          continue;
        }
        debug('final recognition result received');
        const parsed = parsePhysicalVoiceCommand(result);
        if (!parsed) {
          this.setVoiceStatus(spoken
            ? `Recognized speech: “${spoken}” · not a Go command. ${commandHelp}`
            : `A final speech result arrived without transcript text. ${commandHelp}`);
          continue;
        }
        const now = Date.now();
        if (now - this.lastVoiceActionAt < 1100) {
          this.setVoiceStatus(`Recognized “${spoken || parsed.transcript}” · duplicate command ignored.`);
          continue;
        }
        this.lastVoiceActionAt = now;
        if (parsed.command === "next") {
          const current = this.getCurrent();
          if (this.mode === "play" && !this.pendingEnginePlacement && this.getPlayer(current.nextColor) !== "human") {
            this.setVoiceStatus(`Recognized “${spoken || parsed.transcript}”, but ${current.nextColor === "B" ? "Black" : "White"} (AI) is thinking. Say Next after its move has been announced and placed.`);
            continue;
          }
          this.setVoiceStatus(`Recognized “${spoken || parsed.transcript}” · running Next (capture)…`);
          this.safeAction(() => this.capture());
        } else if (parsed.command === "pass") {
          this.setVoiceStatus(`Recognized “${spoken || parsed.transcript}” · running Pass…`);
          this.safeAction(() => this.pass());
        } else if (parsed.command === "redraw") {
          this.setVoiceStatus(`Recognized “${spoken || parsed.transcript}” · reopening the corner editor…`);
          this.safeAction(() => this.redrawCorners());
        } else if (parsed.command === "stop") {
          this.stopListening();
        }
      }
    };
    recognition.onerror = event => {
      const code = String(event.error || 'unknown');
      debug('recognition error', code);
      const localOnlyMode = localOnly;
      if (localOnlyMode && code === 'language-not-supported') {
        this.localSpeechPackInstalled = false;
        this.localSpeechInstallReady = true;
      }
      let message = `Voice recognition error: ${code}. Use Capture / Next or Pass manually.`;
      if (localOnlyMode && code === 'language-not-supported') {
        message = 'The English on-device speech model is not installed. Click Install offline speech model to retry the download.';
      } else if (localOnlyMode && code === 'service-not-allowed') {
        message = 'The browser blocked on-device speech recognition. Check its speech-recognition settings and this site’s permissions, then try again.';
      } else if (code === 'not-allowed') {
        message = 'Microphone permission was blocked. Use the site-permissions control beside the address bar to allow Microphone, then click Retry microphone.';
      } else if (code === 'service-not-allowed') {
        message = 'This browser did not allow its speech service. Check the browser speech-recognition setting, or use Capture next move manually.';
      } else if (code === 'network') {
        message = 'The browser speech service reported a network error. Check connectivity to its speech provider; no transcript was returned.';
      } else if (code === 'no-speech') {
        message = 'This listening window returned no recognized speech. Keep the microphone enabled and try again.';
        // Match the v3.0.2 behavior: a quiet no-speech interval is not fatal
        // and should not stop/restart the recognizer while capture is active.
        if (this.listening && this.recognition === recognition && !this.pendingSnapshot)
          this.setVoiceStatus(`${message} ${commandHelp}`);
        return;
      } else if (code === 'audio-capture') {
        message = 'The browser could not capture microphone audio. Check the selected input device and microphone permissions.';
      }
      if (code === 'not-allowed' || code === 'service-not-allowed' ||
          (localOnlyMode && code === 'language-not-supported')) {
        this.stopListening();
        this.setVoiceStatus(message);
        return;
      }
      if (this.listening && this.recognition === recognition) {
        if (!this.pendingSnapshot) this.setVoiceStatus(`${message} Reconnecting speech recognition…`);
        // Match the upstream Go-Board-Fellow error recovery: stop the current
        // recognition session and re-arm it asynchronously, rather than
        // trying start() while Chromium is still tearing the old session down.
        try { recognition.stop(); } catch {}
        this.scheduleRecognitionRestart(recognition, `error ${code}`, code === 'network' ? 700 : 150);
      }
    };
    recognition.onend = () => {
      debug('recognition session ended');
      if (!this.listening) {
        debug('recognition will not restart', 'listening was disabled');
        return;
      }
      if (this.recognition !== recognition) {
        debug('recognition will not restart', 'recognizer instance was replaced');
        return;
      }
      if (sessionSpeechStarted && !sessionReceivedResult) {
        debug('speech segment ended without transcript result');
        if (!this.pendingSnapshot) {
          const hint = this.speechBrowserFamily() === 'Chromium'
            ? 'Chromium returned no transcript. It may have selected its built-in on-device SODA engine even though this page requests browser-selected processing. A website cannot disable that browser feature. On Linux, relaunch with --disable-features=OnDeviceWebSpeech or use the supplied launch_chromium_speech.sh helper. That tested workaround uses online recognition and sends speech audio to Google.'
            : 'The browser reported speech activity but returned no transcript. This is upstream of Go-command matching; check the browser speech service or run the standalone Speech test.';
          this.setVoiceStatus(hint);
        }
      }
      // Some Chromium builds end a session after each utterance. Re-arm only
      // after the old session has fully unwound; deduplication prevents races
      // between onerror and onend from starting twice.
      this.scheduleRecognitionRestart(recognition, 'session ended', 200);
    };
    return recognition;
  }

  scheduleRecognitionRestart(recognition, reason, delayMs = 200) {
    if (!this.listening || this.recognition !== recognition) return false;
    if (this.recognitionRestartTimer !== null) return true;
    const delay = Math.max(0, Number(delayMs) || 0);
    console.info(`[Go Board Fellow voice] recognition restart scheduled · ${reason}; ${delay} ms`);
    this.recognitionRestartTimer = setTimeout(() => {
      this.recognitionRestartTimer = null;
      if (!this.listening || this.recognition !== recognition) return;
      try {
        recognition.start();
        this.recognitionRestartCount++;
        console.info('[Go Board Fellow voice] recognition restart started');
      } catch (error) {
        const detail = `${error?.name || 'Error'}: ${error?.message || String(error)}`;
        console.error('[Go Board Fellow voice] recognition restart failed', detail);
        this.listening = false;
        this.recognition = null;
        this.setVoiceStatus(`Voice recognition could not restart (${detail}). Click Retry microphone; the browser did not return a transcript.`);
      }
    }, delay);
    return true;
  }

  activateRecognition(recognition, localOnly = false, browserServiceFallback = false) {
    this.recognition = recognition;
    this.voiceSetupPending = false;
    this.listening = true;
    try {
      recognition.start();
      this.setVoiceStatus(localOnly
        ? "Listening · Speech is being processed locally on this device. Say Next, Pass, Redraw four corners, or Stop listening."
        : browserServiceFallback
          ? `${this.speechBrowserFamily() === 'Chromium' ? "Chromium selects the recognition engine (on-device or online); the website cannot force remote processing. Online recognition sends audio to Google." : "The browser selects its recognition engine; online recognition may send audio to its provider."} Say Next, Pass, Redraw four corners, or Stop listening.`
          : "Listening · say Next, Pass, Redraw four corners, or Stop listening.");
      return true;
    } catch (error) {
      this.listening = false;
      this.recognition = null;
      if (localOnly && /language-not-supported/i.test(`${error?.name || ''} ${error?.message || ''}`)) {
        this.localSpeechPackInstalled = false;
        this.localSpeechInstallReady = true;
        this.setVoiceStatus("The English on-device speech model is not installed. Click Install offline speech model to install it.");
      } else if (localOnly && /not.?allowed|permission/i.test(`${error?.name || ''} ${error?.message || ''}`)) {
        this.setVoiceStatus("The browser blocked on-device speech recognition. Check its speech-recognition settings and microphone permission for this site.");
      } else {
        this.setVoiceStatus(`Could not start voice recognition: ${error.message}`);
      }
      return false;
    }
  }

  installLocalSpeechPack() {
    const API = this.localSpeechApi;
    if (!API || typeof API.install !== 'function' || !this.localSpeechInstallReady || this.localSpeechInstallInProgress)
      return false;

    // Call install() synchronously in the explicit button click. Firefox may
    // show a model-download consent doorhanger; Chromium generally reports the
    // operation through the returned Promise and may show no separate prompt.
    let installation;
    try {
      installation = API.install({ langs: ['en-US'], processLocally: true, quality: 'command' });
    } catch (error) {
      this.localSpeechInstallReady = true;
      this.browserSpeechFallbackAvailable = true;
      this.setVoiceStatus(`Could not request the English offline speech model: ${error.message}. Retry the offline install or choose the explicitly labeled browser-speech option (which may send audio online).`);
      return false;
    }

    this.localSpeechInstallReady = false;
    this.localSpeechInstallInProgress = true;
    this.localSpeechInstallTimedOut = false;
    this.browserSpeechFallbackAvailable = false;
    const requestId = ++this.voiceSetupId;
    this.setVoiceStatus(this.localSpeechInstallPendingMessage());
    this.clearVoiceSetupTimer();
    this.voiceSetupTimer = setTimeout(() => {
      this.voiceSetupTimer = null;
      if (requestId !== this.voiceSetupId || !this.localSpeechInstallInProgress) return;
      this.localSpeechInstallInProgress = false;
      this.localSpeechInstallReady = true;
      this.localSpeechInstallTimedOut = true;
      this.browserSpeechFallbackAvailable = true;
      const browser = this.speechBrowserFamily();
      const detail = browser === "Firefox"
        ? "Firefox has not completed the model download. Check Settings → Firefox AI and whether the download permission prompt is blocked."
        : `${browser} has not reported completion. This can happen when its speech component download is stalled or blocked; no microphone has started, and a separate permission prompt may not appear.`;
      this.setVoiceStatus(`${detail} Click Retry offline speech model, or choose Use browser speech below. That compatibility option may send audio to the browser's speech provider.`);
    }, this.speechInstallTimeoutMs);

    Promise.resolve(installation).then(installed => {
      if (requestId !== this.voiceSetupId) return;
      this.clearVoiceSetupTimer();
      this.localSpeechInstallInProgress = false;
      if (installed) {
        this.localSpeechPackInstalled = true;
        this.localSpeechInstallReady = false;
        this.localSpeechInstallTimedOut = false;
        this.browserSpeechFallbackAvailable = false;
        this.setVoiceStatus('English offline speech model installed. Click Start local listening to begin.');
      } else {
        this.localSpeechInstallReady = true;
        this.browserSpeechFallbackAvailable = true;
        this.setVoiceStatus('The browser did not install the English offline speech model. You can retry the offline download or choose Use browser speech below; that compatibility option may send audio to the browser provider.');
      }
    }).catch(error => {
      if (requestId !== this.voiceSetupId) return;
      this.clearVoiceSetupTimer();
      this.localSpeechInstallInProgress = false;
      this.localSpeechInstallReady = true;
      this.browserSpeechFallbackAvailable = true;
      this.setVoiceStatus(`The offline speech-model request failed: ${error.message}. Retry the offline download or choose Use browser speech below; that compatibility option may send audio to the browser provider.`);
    });
    return true;
  }

  checkLocalSpeechAvailability(API = this.localSpeechApi) {
    if (!API || typeof API.available !== 'function') return false;
    this.localSpeechApi = API;
    this.localSpeechCheckRetryReady = false;
    this.voiceSetupPending = true;
    this.voiceUnavailable = false;
    const requestId = ++this.voiceSetupId;
    this.setVoiceStatus('Checking whether the English offline speech model is ready…');
    let availability;
    try {
      availability = API.available({ langs: ['en-US'], processLocally: true, quality: 'command' });
    } catch (error) {
      this.voiceSetupPending = false;
      this.localSpeechCheckRetryReady = true;
      this.browserSpeechFallbackAvailable = true;
      this.setVoiceStatus(`Could not check offline speech-model availability: ${error.message}. Retry the check or choose Use browser speech below; that compatibility option may send audio online.`);
      return false;
    }

    this.clearVoiceSetupTimer();
    this.voiceSetupTimer = setTimeout(() => {
      this.voiceSetupTimer = null;
      if (requestId !== this.voiceSetupId || !this.voiceSetupPending) return;
      this.voiceSetupPending = false;
      this.localSpeechCheckRetryReady = true;
      this.browserSpeechFallbackAvailable = true;
      this.setVoiceStatus(`The browser did not answer the offline speech-model check within ${Math.round(this.speechAvailabilityTimeoutMs / 1000)} seconds. Retry the offline check or choose Use browser speech below; that compatibility option may send audio to the browser provider.`);
    }, this.speechAvailabilityTimeoutMs);

    Promise.resolve(availability).then(status => {
      if (requestId !== this.voiceSetupId) return;
      this.clearVoiceSetupTimer();
      this.voiceSetupPending = false;
      if (status === 'available') {
        this.localSpeechPackInstalled = true;
        this.localSpeechInstallReady = false;
        this.localSpeechCheckRetryReady = false;
        this.browserSpeechFallbackAvailable = false;
        this.setVoiceStatus('English offline speech model is ready. Click Start local listening to begin.');
      } else if (status === 'downloadable' || status === 'downloading') {
        this.localSpeechPackInstalled = false;
        this.localSpeechInstallReady = true;
        this.localSpeechCheckRetryReady = false;
        this.browserSpeechFallbackAvailable = false;
        this.setVoiceStatus(status === 'downloading'
          ? 'The browser reports that the English offline speech model is downloading. Click Install offline speech model to ask the browser to complete or verify the installation.'
          : 'The English offline speech model is not installed. Click Install offline speech model to download it.');
      } else {
        this.localSpeechPackInstalled = false;
        this.localSpeechInstallReady = false;
        this.localSpeechCheckRetryReady = true;
        this.browserSpeechFallbackAvailable = true;
        this.setVoiceStatus('This browser reports that an English offline speech model is unavailable. Retry the check later, or choose Use browser speech below; that compatibility option may send audio to the browser provider.');
      }
    }).catch(error => {
      if (requestId !== this.voiceSetupId) return;
      this.clearVoiceSetupTimer();
      this.voiceSetupPending = false;
      this.localSpeechCheckRetryReady = true;
      this.browserSpeechFallbackAvailable = true;
      this.setVoiceStatus(`Could not check offline speech recognition: ${error.message}. Retry the check or choose Use browser speech below; that compatibility option may send audio online.`);
    });
    return true;
  }

  startBrowserSpeechFallback() {
    const API = globalThis.window?.SpeechRecognition || globalThis.window?.webkitSpeechRecognition;
    if (!API) {
      this.setVoiceStatus('This browser does not expose standard speech recognition. Use Capture next move and Pass manually.');
      return false;
    }
    this.stopListening();
    this.voiceUnavailable = false;
    this.localSpeechCheckRetryReady = false;
    this.localSpeechInstallReady = false;
    this.localSpeechInstallInProgress = false;
    this.localSpeechInstallTimedOut = false;
    this.browserSpeechFallbackAvailable = false;
    this.browserSpeechFallbackActive = true;
    const recognition = this.createRecognition(API, false);
    if ('processLocally' in recognition) recognition.processLocally = false;
    return this.activateRecognition(recognition, false, true);
  }

  startListening() {
    if (this.localSpeechInstallInProgress || this.voiceSetupPending) return false;
    this.voiceStartAttempted = true;
    this.voiceUnavailable = false;

    const API = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!API) {
      this.voiceUnavailable = true;
      this.setVoiceStatus("This browser does not expose speech recognition. Use Capture next move and Pass; no microphone is being used.");
      return false;
    }

    // Keep Chromium's previously working Web Speech behavior as the default.
    // The newer on-device API can be present while its local SODA component
    // install/check is unavailable or hangs on desktop distributions. Do not
    // make a working physical-game microphone depend on that download. The
    // status explicitly discloses that the standard browser service may send
    // audio to the browser provider. Firefox 160+ keeps the local-first path.
    if (this.speechBrowserFamily() === "Chromium") {
      this.stopListening(); // also invalidates any stale local-model request
      this.localSpeechApi = null;
      this.localSpeechPackInstalled = false;
      this.localSpeechInstallReady = false;
      this.localSpeechInstallTimedOut = false;
      this.localSpeechCheckRetryReady = false;
      this.browserSpeechFallbackAvailable = false;
      this.browserSpeechFallbackActive = true;
      const recognition = this.createRecognition(API, false);
      if ('processLocally' in recognition) recognition.processLocally = false;
      return this.activateRecognition(recognition, false, true);
    }

    if (this.localSpeechInstallReady) return this.installLocalSpeechPack();
    if (this.localSpeechCheckRetryReady && this.localSpeechApi)
      return this.checkLocalSpeechAvailability(this.localSpeechApi);

    // After availability has been checked (or installation completed), start
    // directly from this fresh user gesture. This also keeps microphone
    // permission prompts attached to an explicit click.
    if (this.localSpeechPackInstalled && this.localSpeechApi) {
      const recognition = this.createRecognition(this.localSpeechApi, true);
      return this.activateRecognition(recognition, true);
    }

    this.stopListening();
    const localOnDeviceSupported = typeof API.available === 'function' &&
      typeof API.install === 'function';
    if (localOnDeviceSupported) {
      const recognition = this.createRecognition(API, true);
      // Do not offer strict local mode unless the instance exposes the property.
      if (!('processLocally' in recognition)) {
        this.voiceUnavailable = true;
        this.browserSpeechFallbackAvailable = true;
        this.setVoiceStatus("This browser exposes language-pack methods but not strict local processing. Choose Use browser speech below to use its standard service (which may send audio online). No cloud service was started automatically.");
        return false;
      }
      return this.checkLocalSpeechAvailability(API);
    }

    // Browsers without the local language-pack API retain the original
    // browser-dependent Web Speech behavior, which may use a remote service.
    const recognition = this.createRecognition(API, false);
    return this.activateRecognition(recognition, false);
  }

  stopListening() {
    if (this.recognitionRestartTimer !== null) {
      clearTimeout(this.recognitionRestartTimer);
      this.recognitionRestartTimer = null;
    }
    this.voiceSetupId++;
    this.clearVoiceSetupTimer();
    this.voiceSetupPending = false;
    this.localSpeechInstallInProgress = false;
    this.listening = false;
    const current = this.recognition; this.recognition = null;
    try { current?.stop(); } catch {}
    this.setVoiceStatus("Voice recognition stopped.");
  }

  safeAction(action) {
    try { action(); }
    catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.setStatus(message, "error");
      this.setVoiceStatus(`Voice command was recognized, but its action failed: ${message}`);
      try { console.warn("[Go Board Fellow voice] recognized command action failed", message); } catch {}
      void this.speak(message);
    }
  }
}
