// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { applyGoMove, createGameTree } from '../lib/go-game.mjs';
import { serializePlaySgf } from '../play-core.mjs';
import { reconcilePhysicalPosition } from '../physical-board.mjs';

const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
const app = await readFile(new URL('../app.mjs', import.meta.url), 'utf8');
const physical = await readFile(new URL('../physical-board.mjs', import.meta.url), 'utf8');
const css = await readFile(new URL('../styles.css', import.meta.url), 'utf8');
const photo = await readFile(new URL('../../site-browser/app.js', import.meta.url), 'utf8');
const server = await readFile(new URL('../../tools/serve_play_site.py', import.meta.url), 'utf8');

for (const id of ['importPhoto','computerMode','recordPhysical','playPhysical','photoWorkflowPanel','photoWorkflowStatus','photoFirstToMove','photoOpponent','photoAiStart','photoFrame','physicalSessionPanel','physicalSessionHeading','physicalStartCamera','physicalOpenEditor','physicalReviewDetails','physicalReviewPhoto','physicalReviewCanvas','photoEngineHost','physicalControls','validatePhysical'])
  assert.match(html, new RegExp(`id="${id}"`), `${id} UI exists`);
assert.match(html, /<select id="photoFirstToMove"><option value="B" selected>Black<\/option><option value="W">White<\/option><\/select>/, "first player has an explicit editable Black default so Done is not disabled by an unchosen placeholder");
assert.match(html, /class="photo-workflow-controls"[\s\S]*?<label>Next to play[\s\S]*?<label id="physicalColorWrap"[^>]*>You play[\s\S]*?<label id="photoOpponentWrap"[^>]*>Opponent[\s\S]*?<option value="ai" selected>AI<\/option>[\s\S]*?<label id="photoAiStartWrap"[^>]*>AI starts[\s\S]*?<option value="auto" selected>Automatically<\/option>[\s\S]*?<option value="paused">Paused<\/option>/, "next-player, user-color, opponent and AI-start controls share the import control row with requested defaults");
assert.match(app, /const humanOpponent = ui\.photoOpponent\.value === "human";\s*ui\.photoAiStart\.disabled = humanOpponent;/, "AI start is disabled for a two-human imported game");
assert.match(app, /photoRecognitionReady = false/);
assert.match(app, /ui\.photoDone\.disabled = false/, "Done remains clickable; getSnapshot validates recognition and reports errors inline");
assert.match(app, /Could not continue: \$\{message\}/, "photo handoff failures are shown beside Done instead of only below the iframe");
assert.match(app, /promptForHistory: false/, "both photo import and physical sessions defer history finalization to the unified prompt");
assert.match(app, /const needsSgfRootHistory = sgfNeedsRootHistoryPrompt\(imported, meta\)/,
  "SGF import detects a setup root that lacks the game history from an empty board");
assert.match(app, /if \(needsSgfRootHistory\)[\s\S]*?openPhysicalHistoryPrompt\(\{[\s\S]*?mode: "sgf"/,
  "an SGF setup root opens the same enter-history/use-defaults prompt as photo-based workflows");
assert.match(app, /if \(pending\.mode === "sgf"\)[\s\S]*?The imported move tree was preserved[\s\S]*?scheduleAutomaticMove\(\)/,
  "confirming an SGF root history preserves all imported variations and resumes the imported game at its selected node");
assert.match(app, /firstRecordedMoves\.some\(node => node\.color !== solution\.nextPlayer\)/,
  "manual next-player correction cannot silently make the retained SGF move tree illegal at its root");
assert.match(html, /id="physicalHistoryDialog"[\s\S]*?Enter the history before this position\?[\s\S]*?id="physicalHistoryYes"[\s\S]*?id="physicalHistoryNo"/, "photo imports and record/play sessions offer a dedicated history yes/no prompt after the initial board is detected");
assert.match(html, /Black stones − handicap[\s\S]*?Black stones captured by White[\s\S]*?White stones captured by Black[\s\S]*?Black passes[\s\S]*?White passes/, "the history UI documents the full move-balance equation");
assert.match(html, /data-physical-history-manual="rules"[\s\S]*?data-physical-history-manual="komi"/, "the user can choose ruleset and komi among manually supplied values");
assert.match(app, /function openPhysicalHistoryPrompt\([\s\S]*?function closePhysicalHistoryPrompt/);
assert.match(app, /function applyPhysicalHistoryChoice\([\s\S]*?solveHistoryBalance\([\s\S]*?if \(!result\.ok\) throw new Error\(result\.error\)/, "history consistency is checked only when Apply is clicked and impossible combinations return actionable explanations");
assert.match(app, /openPhysicalHistoryPrompt\(\{ mode, snapshot, nextColor, userColor, importWorkflow \}\)/, "photo imports and physical sessions wait for a history choice after first detection");
assert.match(app, /Choose Black or White as the next player to move/);
assert.match(html, /src="\.\.\/site-browser\/index\.html\?physical=1&amp;integrated=1"/);
assert.doesNotMatch(html, /Advanced · recognition diagnostics and debug images/);
assert.match(app, /gbfAdvancedDiagnostics/);
assert.match(app, /result\.after\(advanced\)/);
assert.match(app, /createGameTree\(snapshot\.board\.map\(row => \[\.\.\.row\]\), nextColor\)/);
assert.match(app, /resolvePhotoImportWorkflow\(/, 'photo import resolves assignment, pause and initial scheduling as one workflow');
assert.match(app, /ui\.blackPlayer\.value = assignment\.black/);
assert.match(app, /ui\.whitePlayer\.value = assignment\.white/);
assert.match(app, /const assignPlayers = \[\"import\", \"play\"\]\.includes\(mode\)/);
assert.match(html, /id=\"physicalColorWrap\"[^>]*>You play/);
assert.match(app, /selected opponent and its saved profile were preserved/);
assert.match(app, /autoAiPaused = false; syncAutoPlayControl\(\);/, "imported SGF start state uses the same Start/Pause/Resume label resolver as new games");
assert.match(app, /if \(mode === "play"\) \{\s*\/\/ Preserve the AI-start choice made in the physical-play setup\.[\s\S]*?syncAutoPlayControl\(\);\s*scheduleAutomaticMove\(\);/, "physical-play handoff preserves the user Auto/Paused choice; the explicit Start AI move button remains available when paused");
assert.match(app, /if \(pending\.importWorkflow\?\.shouldScheduleAi\) scheduleAutomaticMove\(\);/, "photo import schedules the initial AI move only after history is finalized and only when the selected AI owns the first turn");
assert.match(html, /id="computerMode"[^>]*aria-pressed="true"/);
assert.match(html, /id="recordPhysical"[^>]*aria-pressed="false"/);
assert.match(html, /id="playPhysical"[^>]*aria-pressed="false"/);
assert.match(app, /physicalController\?\.validate\(\)/);
assert.match(app, /physicalController\.announceEngineMove\(node, source\)/);
assert.match(html, /id="boardPanel"[\s\S]*?id="physicalReviewWorkspace"[\s\S]*?id="sidePanel"/, 'the main Play board remains the authoritative board before the physical-photo comparison workspace');
assert.match(html, /id="physicalEvidenceImage"[\s\S]*?id="physicalCompareCanvas"/, 'the comparison workspace places rectified detector evidence beside the previous/new Go-board view');
assert.match(app, /physicalBoardDifferences\(previous, review\.board\)/, 'red comparison rings are derived from every changed point between accepted photos');
assert.match(app, /previousBoard:\s*comparisonReference\?\.board\?\.map\(row => \[\.\.\.row\]\)/, 'AI-mode Previous is the post-AI SGF board, not the image two plies back');
assert.match(app, /physicalResetDetected/, 'the shared compare workspace exposes a one-click detected-board reset in both physical modes');
assert.match(app, /resetReviewToComparisonBaseline\(\)/, 'reset restores the comparison baseline: post-AI SGF in AI mode, last accepted photo in Record mode');
assert.match(app, /physicalReview\.originalBoard = reference\.board\.map\(row => \[\.\.\.row\]\)/, 'reset clears false-positive display residue as well as the editable board');
assert.match(physical, /inferredEngineMove/, 'AI post-move reference is recovered from the current SGF node even if its announcement callback was missed');
assert.match(physical, /expectedLegalPlies: 1[\s\S]*?physicalPliesSincePhoto: engineSequenceVerified \? \(pending\.pass \? 1 : 2\)/, 'AI photo criterion is one legal human ply from after-AI SGF, verified as two physical plies from the last photo');
assert.match(app, /setPhysicalCompareMode\(event\.key === "ArrowLeft" \? "previous" : "new"\)/, 'keyboard arrows switch the previous/new board comparison');
assert.match(app, /physicalCompareBlink.addEventListener\("click"/, 'a blink control toggles the two boards without changing the SGF');
assert.match(photo, /rectifiedOverlayDataUrl:state\.latestDebug\?\.stateOverlay\?\.toDataURL/, 'the left evidence pane uses the exact debug stone-state overlay');
assert.match(html, /id="photoEngineHost"[\s\S]*?id="photoFrame"/, 'recognizer iframe stays in a permanent host throughout the workflow');
assert.doesNotMatch(app, /(?:append|prepend|replaceWith)\(ui\.photoFrame\)/, 'the camera/recognizer iframe must never be reparented and reloaded');
assert.match(app, /ui\.physicalSessionPanel\.hidden = false/);
assert.match(app, /document\.body\.classList\.add\("physical-session-active"\);[\s\S]*?physicalController\.begin\(mode\);/, 'physical-session controls reveal the focused physical view before bridge initialization');
assert.doesNotMatch(app.slice(app.indexOf('function startPhysicalWorkflow'), app.indexOf('ui.importPhoto.addEventListener')), /physicalController\.startListening\(\)/, 'the microphone is never activated implicitly by Done');
assert.match(app, /ui\.startListening\.addEventListener\("click", \(\) => \{[\s\S]*?physicalController\?\.startListening\(\)/, 'voice recognition starts only from the explicit microphone button');
assert.match(app, /const disabled = photoPending \|\| \(aiOwnsTurn \? Boolean\(busy\) : !cameraReady\)/, 'AI-turn action does not require camera readiness; capture is gated only on the human turn');
assert.match(app, /ui\.physicalCapture\.textContent = photoPending \? "Processing photograph…"\s*: aiOwnsTurn \? \(busy \? "AI thinking…" : "Start AI move"\)/, 'the physical action clearly starts/retries AI, shows thinking, and changes to Capture after the AI move');
assert.match(app, /if \(aiOwnsTurn\) \{[\s\S]*?runAnalysis\(true, \{ automatic: false \}\)/, 'clicking the physical Next action starts an AI move directly without requiring microphone activation');
assert.match(app, /AI is choosing its move[\s\S]*?first search may take longer while the engine\/model initializes/, 'the physical session explains AI search delay independently of microphone status');
assert.match(app, /AI move failed: \$\{error\.message\} Click Start AI move to retry/, 'engine errors give the physical session an actionable retry');
assert.match(app, /Capture and recognize the next physical-board position\. Microphone activation is not required\./, 'human physical capture is explicitly microphone-independent');
assert.match(app, /gbf-camera-ready/, 'camera permission/setup reports readiness back to the physical session');
assert.match(app, /physicalToolsDetails\.open = true/, 'camera and correction setup is revealed when needed');
assert.match(app, /const listening = Boolean\(controller\?\.listening\)/, 'voice controls track actual recognition state even while transient status messages change');
assert.match(app, /const setupBusy = Boolean\(controller\?\.voiceSetupPending \|\| controller\?\.localSpeechInstallInProgress\)/, 'voice controls also stay disabled while checking/installing the local model');
assert.match(app, /ui\.startListening\.disabled = listening \|\| setupBusy/);
assert.match(app, /ui\.stopListening\.disabled = !listening/);
assert.match(app, /physicalController\.bridge\(\)\.getReviewData\?\.\(\)/, 'compact session receives original photo and rectified-board previews');
assert.match(app, /Initial position photograph/, 'the first detection photo and rectified board are retained after the full detector is tucked away');
assert.match(app, /editable: false, label: "Initial position photograph"/, 'the already-imported root preview cannot be mistaken for a pending next move');
assert.match(app, /physicalReviewCanvas\?\.classList\.toggle\("read-only", !physicalReview\.editable\)/, 'read-only root/accepted previews are visually non-editable');
assert.match(css, /physical-review-grid canvas\.read-only\{cursor:default\}/, 'read-only previews do not show an edit cursor');
assert.match(app, /if \(!physicalReview \|\| !physicalReview\.editable \|\| !physicalController\?\.active \|\| physicalPhotoEditorOpen\) return/, 'only a pending physical move can be edited in the compact preview');
assert.match(app, /physicalController\.setReviewCorrection\(/, 'the rectified preview can correct the pending board before move validation');
assert.match(app, /togglePhysicalPhotoEditor\(true\)/, 'full recognition editor remains available for recalibration');
assert.match(app, /onRedraw: \(\) => togglePhysicalPhotoEditor\(true\)/, 'voice and button redraw both reveal the otherwise stowed corner editor');
assert.match(css, /physical-session-panel\.needs-review \.physical-review-details/, 'distraction-free mode reveals compact photo corrections after a recognition error');
assert.match(app, /event\.origin !== location\.origin/);
assert.match(css, /\.photo-engine-host iframe/);
assert.match(css, /body\.physical-session-active\.physical-game-settled:not\(.has-physical-review\) #sidePanel \{[\s\S]*?display:grid!important/, 'the standard Play side panel appears after a physical move/pass is committed');
assert.match(css, /body\.physical-session-active\.has-physical-review #physicalReviewWorkspace \{[\s\S]*?grid-column:2/, 'failed legal-transition checks bring up the previous/new-board comparison beside the board');
assert.ok(html.indexOf('id="physicalSessionPanel"') < html.indexOf('class="toolbar panel"'), 'physical-session actions are placed before the normal Play setup toolbar');
assert.match(css, /body\.physical-session-active:not\(.physical-game-settled\) \.toolbar/, 'normal game settings remain hidden until a physical move is settled');
assert.match(css, /body\.physical-session-active \.workflow-toolbar \{display:none!important\}/, 'the mode chooser is replaced by the physical-session actions during the active physical session');
assert.match(app, /onMove: \(color, move\) => \{[\s\S]*?classList\.add\("physical-game-settled"\)/, 'a legal physical move accepted into the SGF reveals the full Play interface');
assert.match(app, /onPass: color => \{[\s\S]*?classList\.add\("physical-game-settled"\)/, 'an explicit physical pass also settles the workspace into full Play mode');
assert.match(html, /id="redrawCorners"[^>]*>Adjust board outline<\/button>/, 'board-region adjustment is a first-row physical-session action');
assert.match(app, /function endPhysicalSessionForGameTreeChange\([\s\S]*?window\.confirm\([\s\S]*?endPhysicalWorkflow\(\)/, 'potential game-tree-changing controls explicitly end physical tracking before mutating its reference position');
assert.match(app, /ui\.pass\.addEventListener\("click", \(\) => \{\s*if \(physicalController\?\.active\) \{\s*try \{ physicalController\.pass\(\)/, 'the normal Play pass button delegates to the physical controller while tracking is active');
assert.match(app, /function syncPhysicalPlayerControls\([\s\S]*?mode === \"record\"[\s\S]*?mode === \"play\"/, 'player selectors preserve the required human/AI assignment in physical sessions');
assert.match(css, /\.photo-engine-host\.initial/);
assert.match(css, /body\.distraction-free \.workflow-toolbar,body\.distraction-free #photoWorkflowPanel/);
assert.ok(!html.includes('class="workflow-intro"><strong>Physical board</strong>'), 'legacy Physical board intro panel is not part of the unified toolbar');
assert.ok(css.includes('body.distraction-free .workflow-toolbar,body.distraction-free #photoWorkflowPanel'), 'distraction-free mode hides the complete play-mode toolbar');
assert.match(photo, /window\.GoBoardFellowPhotoBridge/);
assert.match(photo, /gbf-camera-ready/);
assert.match(photo, /gbf-camera-stopped/);
assert.match(photo, /triggerCapture\(\)[\s\S]*?if\(!state\.stream\|\|!ui\.cameraVideo\.videoWidth\)throw new Error/);
assert.match(photo, /getReviewData\(\)/, 'photo bridge exposes review-only original/rectified image data for compact physical play');
assert.match(photo, /whiteBalance:rect\.whiteBalance\|\|null/, 'the initial/per-capture correction report reaches the integrated session');
assert.match(photo, /physicalWhiteBalanceSession\.resolve\(selected\)/, 'each detection resolves the currently selected white-balance target');
assert.match(photo, /updateWhiteBalanceControlNote\(\)[\s\S]*?whiteBalanceTemperature\.disabled = false/, 'the target control is never disabled during a physical session');
assert.match(photo, /adaptiveWhiteBalanceCanvas\([\s\S]*?whiteBalanceTarget\)/, 'the current selected target is passed to adaptive correction before inference');
assert.match(photo, /setPhysicalSession\(enabled\)[\s\S]*?physicalWhiteBalanceSession\.setEnabled\(physicalSessionEnabled\)/, 'physical-session changes update explanatory UI state without locking the control');
assert.match(app, /setPhysicalSession\(mode !== "import"\)/, 'the integrated recognizer tracks whether a physical session is active');
assert.match(app, /function endPhysicalWorkflow\([\s\S]*?setPhysicalSession\(false\)/, 'ending physical tracking resets the session UI state');
assert.match(photo, /preserveCalibration:physicalSessionEnabled/);
assert.match(photo, /physicalSessionEnabled&&preserveCalibration/);
assert.match(server, /Cross-Origin-Opener-Policy/);
assert.match(server, /Cross-Origin-Embedder-Policy/);
assert.match(server, /Cache-Control/);
assert.match(server, /If-Modified-Since/);
assert.match(server, /Location.*site-play\//);
assert.match(app, /Reveal the real session controls before calling into the iframe bridge/, "physical UI appears even if the embedded recognizer bridge initialization fails");


const photoDoneHandlerStart = app.indexOf('ui.photoDone.addEventListener("click"');
const photoDoneHandlerEnd = app.indexOf('ui.startListening.addEventListener', photoDoneHandlerStart);
assert.ok(photoDoneHandlerStart >= 0 && photoDoneHandlerEnd > photoDoneHandlerStart, "photo-import completion handler is present");
const photoDoneHandler = app.slice(photoDoneHandlerStart, photoDoneHandlerEnd);
assert.match(photoDoneHandler, /const opponentType = mode === "import" \? ui\.photoOpponent\.value : "ai"/);
assert.match(photoDoneHandler, /const autoStart = mode !== "import" \|\| ui\.photoAiStart\.value === "auto"/);
assert.match(photoDoneHandler, /const importWorkflow = importRecognizedPosition\([\s\S]*?opponentType, autoStart[\s\S]*?setPlayMode\("computer"\)[\s\S]*?openPhysicalHistoryPrompt/,
  "after image import the main app selects computer mode and opens history setup before any initial AI turn is scheduled");

// The imported photo must be an SGF setup root with explicit player-to-move.
const root = createGameTree(Array.from({length:9},()=>Array(9).fill('.')),'W');
const sgf = serializePlaySgf(root, {rules:'japanese',komi:6.5,handicap:0,blackName:'Black',whiteName:'White'});
assert.match(sgf, /PL\[W\]/);

// The photo checker uses a legal move outcome and tests a second residue case.
const board=Array.from({length:9},()=>Array(9).fill('.'));
board[4][4]='O'; board[3][4]='X'; board[5][4]='X'; board[4][3]='X';
const captureTree=createGameTree(board,'B');
const legal=applyGoMove(board,'B',[4,5]);
assert.equal(legal.captures,1);
assert.equal(reconcilePhysicalPosition(captureTree.nodes[0],legal.board).residue,false);
const residual=board.map(row=>[...row]); residual[4][5]='X';
assert.equal(reconcilePhysicalPosition(captureTree.nodes[0],residual).residue,true);
console.log('Unified import, camera, read-only recognition bridge, main-SGF, voice/physical UI and same-origin server contract tests passed.');

// Photo positions with low-confidence intersections are accepted using the
// detector's best guesses; the app reports a warning rather than blocking Done.
assert.doesNotMatch(app, /Resolve the \$\{snapshot\.uncertain\.length\} uncertain intersection/);
assert.match(app, /current best-guess position was accepted without point-by-point confirmation/);
assert.match(app, /Starting position accepted using the recognizer’s best guesses/);
