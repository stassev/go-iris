// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
const app = await readFile(new URL("../app.mjs", import.meta.url), "utf8");
const physical = await readFile(new URL("../physical-board.mjs", import.meta.url), "utf8");
const modelDownload = await readFile(new URL("../model-download.mjs", import.meta.url), "utf8");
const css = await readFile(new URL("../styles.css", import.meta.url), "utf8");
const clock = await readFile(new URL("../game-clock.mjs", import.meta.url), "utf8");
const distractionExitGesture = await readFile(new URL("../distraction-exit-gesture.mjs", import.meta.url), "utf8");
const engine = await readFile(new URL("../lib/browser-katago.mjs", import.meta.url), "utf8");
const patcher = await readFile(new URL("../../tools/patch_katago_webgpu.py", import.meta.url), "utf8");
const browserBuild = await readFile(new URL("../../tools/build_browser_katago.sh", import.meta.url), "utf8");
const tf3License = await readFile(new URL("../TF3-NETWORK-LICENSE.txt", import.meta.url), "utf8");
const autoPlayControl = await readFile(new URL("../auto-play-control.mjs", import.meta.url), "utf8");
const speechDiagnostic = await readFile(new URL("../speech-diagnostic.html", import.meta.url), "utf8");

const rootPage = await readFile(new URL("../../index.html", import.meta.url), "utf8");
const photoPage = await readFile(new URL("../../site-browser/index.html", import.meta.url), "utf8");
const photoCss = await readFile(new URL("../../site-browser/styles.css", import.meta.url), "utf8");

assert.ok(html.includes("<title>GO IRIS — Go Offline Image Recognition &amp; Intelligence System</title>"),
  "browser tab title spells out the GO IRIS name");
assert.ok(html.includes("<h1>GO IRIS — Go Offline Image Recognition &amp; Intelligence System</h1>"), "visible Play heading uses the full GO IRIS name");
assert.ok(html.includes("PLAY · STUDY · RECOGNIZE"), "the Play page describes both study and play");
assert.ok(rootPage.includes("<title>GO IRIS — Go Offline Image Recognition &amp; Intelligence System</title>"),
  "the root redirect has the GO IRIS browser title");
assert.ok(rootPage.includes('<a href="site-play/">GO IRIS</a>'),
  "the root fallback link uses the GO IRIS name");
assert.ok(photoPage.includes("<title>GO IRIS — Physical-board Recognition</title>"),
  "the standalone photo-recognition page uses the GO IRIS name");
assert.ok(photoPage.includes("<h1>GO IRIS</h1>"),
  "the photo-recognition page heading uses the GO IRIS name");

const tipLink = '<a class="tip-link" href="https://donate.stripe.com/eVa6pK4XQ5Qg6vmbII" target="_blank" rel="noopener noreferrer" aria-label="Leave a Tip for GO IRIS">Leave a Tip</a>';
const playHeaderStart = html.indexOf('<header class="topbar" id="topbar">');
const playHeaderEnd = html.indexOf("</header>", playHeaderStart);
const photoHeaderStart = photoPage.indexOf('<header class="topbar">');
const photoHeaderEnd = photoPage.indexOf("</header>", photoHeaderStart);
const playHeader = playHeaderStart >= 0 && playHeaderEnd > playHeaderStart
  ? html.slice(playHeaderStart, playHeaderEnd)
  : "";
const photoHeader = photoHeaderStart >= 0 && photoHeaderEnd > photoHeaderStart
  ? photoPage.slice(photoHeaderStart, photoHeaderEnd)
  : "";
assert.ok(playHeader.includes(tipLink), "the Play title banner includes the Leave a Tip link");
assert.ok(photoHeader.includes(tipLink), "the physical-recognition title banner includes the Leave a Tip link");
assert.ok(playHeader.indexOf('id="distractionToggle"') < playHeader.indexOf(tipLink),
  "Leave a Tip is the rightmost Play banner control");
assert.ok(photoHeader.indexOf('id="runtimeStatus"') < photoHeader.indexOf(tipLink),
  "Leave a Tip is the rightmost physical-recognition banner control");
assert.ok(css.includes(".tip-link{") && photoCss.includes(".tip-link{"),
  "both banner variants style the tip link");
assert.ok(css.includes("background:#ffb433") && photoCss.includes("background:#ffb433"),
  "the tip link uses a bright, saturated orange matched to the board hue");
assert.ok(css.includes(".tip-link:hover{background:#ffc766") && photoCss.includes(".tip-link:hover{background:#ffc766"),
  "the tip link hover state stays in the same bright orange hue");

for (const id of ["blackPlayer", "whitePlayer"]) {
  const match = html.match(new RegExp(`<select id="${id}">([\\s\\S]*?)</select>`));
  assert.ok(match, `${id} select exists`);
  for (const value of ["human", "katago-b6c96", "katago-b10c128", "katago-tf3b11c768", "humanSL"])
    assert.match(match[1], new RegExp(`value="${value}"`), `${id} offers ${value}`);
}
assert.doesNotMatch(html, /<select[^>]+id="standardModel"/i, "Networks must not have a competing network selector");
assert.doesNotMatch(html, /id="candidateList"/, "candidate list must not be displayed");
for (const id of ["downloadB6", "downloadB10", "downloadHuman"]) assert.match(html, new RegExp(`id="${id}"`));
assert.match(app, /download\.disabled = busy \|\| pendingModelDownloads > 0 \|\| installed/);
assert.match(app, /download\.textContent = installed \? "Installed ✓"/);
assert.match(app, /function updatePlayerOptions\(/);
assert.match(app, /function cancelAutomaticSearch\(message\)/);
assert.match(app, /autoPlayControlState\(/);
assert.match(autoPlayControl, /busy && searchKind === "ai"[\s\S]*?disabled: false[\s\S]*?action: "pause"/,
  "Pause AI must remain enabled during any in-flight AI search");
assert.match(app, /if \(busy && activeSearchKind === "ai"\) \{[\s\S]*?await pauseAndStopAiSearch\(\)/,
  "the Players-panel button stops an active one-shot or automatic AI search before consulting paused state");
assert.match(app, /const nextTree = createPlayGame[\s\S]*?autoAiPaused = true;/,
  "every newly-created game starts with automatic AI play paused");
assert.match(app, /activeSearchAutomatic = false;/);
assert.match(app, /option\.disabled = !installed/);
assert.match(app, /analysisPlayerForPosition\(/);
assert.match(app, /settingsProfileForPlayer\(value, color\)/);
assert.match(app, /const savedProfile = \{ \.\.\.defaultProfiles\[profileIdAtStart\]/);
assert.match(app, /rankAtStart = savedProfile\.rank/);
assert.match(app, /eraAtStart = savedProfile\.era/);
assert.match(app, /const ranks = \["20k"[\s\S]*?"9d"\]/);
assert.match(html, /id="analysisEngine"/);
const analysisPanelMarkup = html.match(/<section class="panel" id="analysisPanel">([\s\S]*?)<\/section>/)?.[1] || "";
const analysisHeadingIndex = analysisPanelMarkup.indexOf('<h2>Analysis</h2>');
const analysisActionsIndex = analysisPanelMarkup.indexOf('<div class="analysis-actions"');
const analysisActionsMarkup = analysisPanelMarkup.match(/<div class="analysis-actions"[^>]*>([\s\S]*?)<\/div>/)?.[1] || "";
assert.ok(analysisHeadingIndex >= 0 && analysisActionsIndex > analysisHeadingIndex,
  "Analysis heading must precede its action buttons");
assert.ok(analysisActionsMarkup.indexOf('id="analyzeLast"') >= 0 && analysisActionsMarkup.indexOf('id="analyze"') > analysisActionsMarkup.indexOf('id="analyzeLast"') && analysisActionsMarkup.indexOf('id="analysisStop"') > analysisActionsMarkup.indexOf('id="analyze"'),
  "Analyze last move, Analyze all moves, and Stop must share the action row beneath the Analysis heading");
assert.match(analysisPanelMarkup, /<label for="analysisVisits">Analysis visits<\/label>[\s\S]*?<input id="analysisVisits" type="number" min="1" max="100000"/,
  "analysis visits must be configurable independently in the Analysis panel");
assert.match(analysisPanelMarkup, /Independent of the engine used to play\./,
  "the independence note should refer only to the player engine");
assert.match(css, /\.analysis-actions\{display:grid;grid-template-columns:auto minmax\(0,1fr\) 30px/,
  "the Analysis action row reserves a small Stop square on the right");
assert.match(css, /\.analysis-stop-button>span\{display:block;width:9px;height:9px/,
  "the Stop affordance is a compact red square");
assert.match(app, /visits: normalizeAnalysisVisits\(ui\.analysisVisits\.value\)/,
  "analysis searches use their own independent visit budget");
assert.match(app, /ui\.analysisVisits\.addEventListener\("change"/,
  "analysis visit budget is persisted separately from player settings");
assert.match(app, /ui\.analyzeLast\.addEventListener\("click", \(\) => \{ showAnalysisSpoilerNotice\(\); void runAnalysis\(false\); \}\)/,
  "Analyze last move evaluates the whole current position and reminds users how to reveal recommendations");
assert.match(app, /ui\.analyzeArea\.addEventListener\("click", \(\) => \{ showAnalysisSpoilerNotice\(\); void runAnalysis\(false, \{ analyzeArea: true \}\); \}\)/,
  "Analyze area is a separate action and does not change Analyze last move");
assert.match(app, /allowedRootMoves: !makeMove && analyzeArea \? areaRootMoves : null/,
  "only the explicit Analyze area action may restrict the root candidates");
assert.match(app, /import \{ analysisBranchPath \} from "\.\/analysis-branch-path\.mjs"/,
  "graph branch selection is handled by the dedicated analysis path model");
assert.match(app, /return analysisBranchPath\(tree, tree\.currentId\)/,
  "the analysis graph follows the selected node ancestry and its straight continuation");
assert.doesNotMatch(app, /analysisPathSnapshot/,
  "graphs must not rely on stale snapshots of a previously selected branch");
assert.match(app, /strokeStyle = "#d12b2b"/,
  "the selected graph position is highlighted with a red ring");
assert.match(app, /graph\.fillText\("Move", \(left \+ w - right\) \/ 2, h - 6\)/,
  "both graph x-axes identify move number with a centered Move label");
assert.match(app, /const left = 48, right = 14, top = 12, bottom = 42/,
  "the point-lead graph reserves a separate row for its Move axis label");
assert.match(app, /const left=48,right=14,top=12,bottom=42/,
  "the point-lead hit targets use the same plot geometry as the visible markers");
assert.match(app, /function getSharedInfoTooltip\([\s\S]*?document\.body\.append\(sharedInfoTooltip\)/,
  "all help bubbles are portalled directly under body to escape clipping and local stacking contexts");
assert.match(app, /positionInfoTooltip\(wrapper\)[\s\S]*?const viewportHeight[\s\S]*?portal\.style\.overflow = "visible"/,
  "help bubbles are positioned in the viewport and do not create vertical scrollbars");
assert.match(css, /\.info-tooltip\.tooltip-portal[\s\S]*?position: fixed[\s\S]*?overflow: visible !important/,
  "the shared help bubble is fixed above all panels and cannot be clipped by their overflow");
assert.match(css, /\.info-tooltip\.tooltip-portal\.tooltip-above::before[\s\S]*?bottom: -6px/,
  "an above-positioned tooltip has its pointer on the lower edge");
assert.match(html, /<section class="panel" id="moveTreePanel">/);
assert.match(css, /#scoreLeadBlock \{ margin-top: 24px; \}/,
  "the estimated point-lead graph has additional space above its heading");
assert.match(app, /ui\.analyze\.addEventListener\("click", \(\) => void runFullGameAnalysis\(\)\)/,
  "Analyze all moves evaluates the game tree");
assert.match(app, /activeSearchKind = "analysis-stopping"[\s\S]*?ui\.analysisStop\.disabled = true/,
  "Stop disables itself immediately while the analysis worker acknowledges cancellation");
assert.match(app, /ui\.analysisStop\.disabled = !busy \|\| !\["analysis-last", "analysis-area", "analysis-all", "ownership"\]\.includes\(activeSearchKind\)/,
  "the Analysis Stop control must also remain available for a territory-ownership search");
assert.match(app, /async function stopAnalysisSearch\(\)[\s\S]*?const wasOwnership = activeSearchKind === "ownership"[\s\S]*?Territory analysis stopped/,
  "stopping ownership analysis must invalidate the result instead of applying a stale map");
assert.match(app, /function finishImportedHistoryDialog[\s\S]*?syncAutoPlayControl\(\)/,
  "an imported setup with zero moves must display Start AI rather than Resume AI when paused");
assert.match(app, /function replaceEditedSetup[\s\S]*?syncAutoPlayControl\(\)/,
  "changing a manually edited setup root must refresh Start/Pause/Resume AI state");
assert.doesNotMatch(html.match(/<div class="board-actions">([\s\S]*?)<\/div>/)?.[1] || "", /id="analyze"|id="selectArea"/,
  "analysis controls belong in the Analysis panel rather than the main board action row");
assert.match(html, /id="selectArea"[\s\S]*?id="analyzeArea"/, "area selection and its own Analyze area action are grouped in Analysis");
assert.match(html, /id="analysisSpoilerNotice"[^>]+role="status"/, "the spoiler reminder is accessible and transient");
assert.match(app, /analysisNodesForGame\(treeAtStart\)/,
  "Human SL Analyze must collect the root and all positions from the game tree");
assert.match(app, /for \(let index = 0; index < nodes\.length; index\+\+\)/,
  "Human SL Analyze must run a standard KataGo evaluation for each game-tree position");
assert.match(app, /engineKomiForPosition\(treeAtStart, rulesAtStart, baseKomiAtStart, historyAtStart, node\.id\)/,
  "historical evaluation must use the AGA pass/capture history for the node being evaluated");
assert.match(app, /ui\.analyze\.addEventListener\("click", \(\) => void runFullGameAnalysis\(\)\)/,
  "Analyze all moves is explicit and available independently of the move policy");
assert.match(html, /option value="b6c96" selected/);
assert.match(html, /option value="b10c128" disabled/);
assert.match(app, /function selectedAnalysisNetwork\(\)/);
assert.match(app, /resolveAnalysisNetwork\(ui\.analysisEngine\.value, modelInstalled\)/);
assert.match(app, /if \(!makeMove\) \{[\s\S]*?Analyzing \$\{analyzeArea \? "the selected area" : "the whole board"\}/);
assert.match(app, /if \(makeMove && modeAtStart === "humanSL"\) \{ await ensureHumanNetwork\(assignedPlayer\.humanModelId \|\| "humanSL"\)/);
assert.match(app, /ui\.winrateBlock\.hidden = false/);
assert.match(app, /winratePerspectiveColor\(blackPlayer, whitePlayer\)/);
assert.match(app, /scoreLeadGraphLinePoints\(points\)/, "estimated point-lead graph must bridge missing evaluations like the win-probability graph");
assert.doesNotMatch(app, /ui\.winrateBlock\.hidden = isHumanSL/);
assert.doesNotMatch(html, /this timeline is hidden while Human SL is the selected analysis player/);
assert.doesNotMatch(app, /timeline remains visible/);
const playTestManifest = browserBuild.match(/PLAY_BROWSER_TESTS=\(([\s\S]*?)\)/)?.[1] || "";
assert.match(playTestManifest, /test_play_ui_contract\.mjs/,
  "the current Play-site UI contract suite is part of the explicit regression manifest");
assert.match(browserBuild, /for test_name in "\$\{PLAY_BROWSER_TESTS\[@\]\}"/,
  "the KataGo build runs only the declared Play-site regression manifest");
assert.doesNotMatch(browserBuild, /site-play\/tests\/\*\.mjs/,
  "unrelated files left in an existing test directory must not be executed");
const photoTestManifest = browserBuild.match(/PHOTO_BROWSER_TESTS=\(([\s\S]*?)\)/)?.[1] || "";
assert.match(browserBuild, /for test_name in "\$\{PHOTO_BROWSER_TESTS\[@\]\}"/,
  "the KataGo build runs only the declared photo-site regression manifest");
assert.doesNotMatch(browserBuild, /site-browser\/tests\/test-\*\.mjs/,
  "unrelated photo-site files must not be executed during the build");
assert.match(html, /id="humanRank"/);
assert.doesNotMatch(app, /candidateList/);
assert.match(html, /id="variationTree"[^>]+role="tree"/);
assert.match(app, /button\.textContent = node\.id === tree\.rootId \? "" : String\(moveNumber\)/, "every move-tree stone contains its move number");
assert.match(app, /Move \$\{moveNumber\}: \$\{colorName\} \$\{coordinate\}/, "move-tree hover help identifies the move number, color and board coordinate");
assert.match(css, /min-height: 83\.5px[\s\S]*?overflow-y: hidden/, "move-tree viewport starts at 4.5 dot diameters and grows with its content without vertical scrolling");
assert.match(app, /function scrollMoveTreeToNode\(nodeId\)[\s\S]*?scrollTo\(\{ left: target, behavior: "smooth" \}\)/, "graph selection scrolls the corresponding move-tree stone horizontally into view");
assert.match(app, /if \(tree\.currentId === nodeId\) \{[\s\S]*?scrollMoveTreeToNode\(nodeId\)/, "clicking the already-selected graph dot also reveals it in the move tree");
assert.match(css, /\.quiet-button:hover:not\(:disabled\),\.quiet-button:focus-visible\{background:#27362c;border-color:#536354;color:#f5f7f1\}/, "the distraction-free button keeps its base colors on hover and focus");
assert.match(css, /\.tree-stone \{[\s\S]*?width: 19px[\s\S]*?height: 19px/, "move-tree stones are reduced by approximately thirty percent");
assert.match(css, /\.tree-stone\.black-stone:hover:not\(:disabled\)[\s\S]*?background:[^;]*#858b84/, "hovering a black move keeps it visibly gray/black");
assert.match(app, /function positionInfoTooltip\([\s\S]*?viewportWidth[\s\S]*?Math\.min\(viewportWidth - maxWidth - gutter, anchor\.left\)/, "tooltips are horizontally clamped to the viewport");
assert.match(app, /const gutter = 12/, "help bubbles retain a visible margin from the viewport edge");
assert.match(app, /className = `tree-stone/);
assert.match(app, /navigateGameTree\(tree, node\.id\)/);
assert.match(app, /item\.visitLabel/);
assert.match(app, /item\.percentLabel/);

// Model download feedback is transient and is shown only for active downloads.
// Development uses the root-level Python relay; deployed sites use the same-origin PHP streaming endpoint.
assert.match(app, /endpoint:\s*\["localhost",\s*"127\.0\.0\.1",\s*"::1"\]\.includes\(globalThis\.location\?\.hostname\)/, "local model relay selection is restricted to loopback hosts");
assert.match(app, /\?\s*`\.\.\/__model-download__\/\$\{id\}`/, "local development streams models through the Python relay");
assert.match(app, /:\s*new URL\(`\.\/model-download\.php\?model=\$\{encodeURIComponent\(id\)\}`[,]\s*document\.baseURI\)\.href/, "hosted model downloads use the same-origin PHP endpoint");
assert.match(html, /id="modelDownloadProgress"[^>]*hidden/);
assert.match(html, /id="modelDownloadProgressBar"/);
assert.doesNotMatch(html, /firstUseNotice|firstUseProgress/);

assert.match(app, /hideModelDownloadProgress\(\)/);
assert.doesNotMatch(app, /https:\/\/(?:media\.katagotraining\.org|github\.com\/lightvector\/KataGo\/releases|huggingface\.co\/salty-flower)/, "the browser must never fetch model hosts directly");
assert.match(app, /createSerializedDownloadQueue/);
assert.match(modelDownload, /export function createSerializedDownloadQueue/);
assert.match(app, /onIdle\(\) \{ hideModelDownloadProgress\(\); \}/);
assert.match(modelDownload, /if \(pending === 0\) onIdle\(id\)/);

// Territory is a real worker ownership request, not a decorative overlay.
assert.match(html, /id="territoryEstimate" type="button"/);
assert.doesNotMatch(html, /id="territoryEstimate"[^>]*disabled/);
assert.match(app, /territoryEstimate\.addEventListener\("click", toggleTerritoryMap\)/);
assert.match(app, /wantOwnership: true/);
assert.match(app, /result\.ownership instanceof Float32Array/);
assert.match(app, /scoreAllMethods\(tree, \{/);
assert.match(app, /engineKomiForPosition\(tree, rules, Number\(metadata\.komi\)/);
assert.match(engine, /async evaluateOwnership\(position\)/);
assert.match(engine, /this\.#request\("eval",[\s\S]*?owner: true/);
assert.match(engine, /ownershipSource: "direct-neural"/);
assert.match(engine, /this\.evaluateOwnership\(position\)/);
assert.match(app, /latestOwnershipSource = result\.ownershipSource/);
assert.match(patcher, /getAverageTreeOwnership/);
assert.match(patcher, /kgeSetWantOwnership\(int enabled\)/);
assert.match(patcher, /req\.wantOwnership \? 1 : 0/);
assert.match(patcher, /M\.HEAPF32\.slice/);
assert.match(engine, /ownershipApiVersion !== "tree-direct-nn-v2"/);
assert.match(engine, /lacks the direct neural ownership fallback/);
assert.match(patcher, /direct neural evaluator returned no ownership head/);
assert.match(patcher, /req\.owner \? oPtr : 0/);

// Edit-board controls expose all four editing modes and apply them directly on
// board clicks. The pencil/check icon animates on entry and exit.
for (const id of ["editBoard", "editTools", "editNextPlayer", "editCycle", "addWhite", "addBlack", "deleteStone", "editBoardIcon"])
  assert.match(html, new RegExp(`id="${id}"`));
const actionRow = html.match(/<div class="board-actions secondary-actions">([\s\S]*?)<\/div>/)?.[1] || "";
const editToolsRow = html.match(/<div class="board-actions edit-actions">([\s\S]*?)<\/div>/)?.[1] || "";
assert.ok(actionRow.indexOf('id="score"') >= 0 && actionRow.indexOf('id="editBoard"') > actionRow.indexOf('id="score"'), "Edit Board shares the Estimate score action row");
assert.match(editToolsRow, /id="editTools"/);
assert.doesNotMatch(actionRow, /id="editTools"/, "secondary edit tools remain on the following line");
const editBoardActionIndex = actionRow.indexOf('id="editBoard"');
const rotateBoardActionIndex = actionRow.indexOf('id="rotateBoard"');
assert.ok(editBoardActionIndex >= 0 && rotateBoardActionIndex > editBoardActionIndex,
  "Rotate / flip follows Edit board in the secondary action row");
assert.equal(actionRow.slice(editBoardActionIndex, rotateBoardActionIndex).split("<button").length - 1, 1,
  "Rotate / flip is immediately beside Edit board");

const realismControls = html.match(/<div class="stone-realism-controls"[^>]*>([\s\S]*?)<\/div>/)?.[1] || "";
const realismControlOrder = ["toggleCoordinates", "toggleStoneSounds", "toggleStoneOffsets"].map(id => realismControls.indexOf(`id="${id}"`));
assert.ok(realismControls && realismControlOrder.every(index => index >= 0) &&
  realismControlOrder[0] < realismControlOrder[1] && realismControlOrder[1] < realismControlOrder[2],
  "Coordinates, Sound and Realistic offsets stay in one adjacent control group");
assert.equal((realismControls.match(/<button/g) || []).length, 3,
  "the three board realism controls share one non-wrapping group");
assert.match(css, /\.secondary-actions > \.stone-realism-controls[\s\S]*?flex-wrap: nowrap/,
  "the three board realism controls remain on one row");
assert.match(app, /safeLocalStorageGet\("gobf-stone-sounds"\) === "true"/);
assert.match(app, /safeLocalStorageGet\("gobf-realistic-stone-offsets"\) === "true"/);
assert.match(app, /stoneRadiusForCell\(step, \{ realisticOffsets: realisticStoneOffsetsEnabled \}\)/);
assert.match(app, /if \(move !== null && moveWasCreated\) playStonePlacementSound\(\)/,
  "the placement click plays only when a new move node is added, not when revisiting a variation");
assert.match(app, /STONE_SOUND_SLOT_INDEX/);
assert.ok(app.includes('from "./board-orientation.mjs";'));
const orientedRenderer = app.slice(app.indexOf("function drawBoard()"), app.indexOf("function updateCaptures()"));
assert.ok(orientedRenderer.includes("transformBoardPoint(r, c, n, boardOrientation)"));
assert.ok(orientedRenderer.includes("transformBoardVector(normalRow, normalCol, boardOrientation)"));
assert.ok(orientedRenderer.includes("transformBoardRectangle(boardAreaSelection, n, boardOrientation)"));
assert.ok(app.includes("return inverseTransformBoardPoint(displayRow, displayCol, n, boardOrientation);"));
assert.ok(app.includes("const [row,col]=inverseTransformBoardPoint(displayRow,displayCol,n,boardOrientation);"));
assert.ok(app.includes('ui.rotateBoard.addEventListener("click"'));
assert.ok(app.includes("ui.rotateBoard.textContent = `Rotate / flip · ${boardOrientation + 1}/${BOARD_ORIENTATION_LABELS.length}`;"),
  "the cycle position remains visible even when a symmetric/empty board looks unchanged");
assert.ok(css.includes(".secondary-actions > :not(#rotateBoard)"),
  "physical-board sessions keep the orientation control visible while hiding other actions");
assert.match(app, /function changeEditNextPlayer\(/);
assert.match(app, /replaceEditedSetup\(node\.board, nextColor\)/);
assert.match(app, /const \[r, c\] = move, node = current\(\), nextColor = ui\.editNextPlayer\.value/);
assert.match(css, /\.side-panel>\.panel\{min-width:0;max-width:100%;overflow:visible\}/);
assert.match(css, /\.variation-tree\{[^}]*overflow-x:auto/);
assert.match(app, /ui\.editBoard\.addEventListener\("click", \(\) => \{[\s\S]*?endPhysicalSessionForGameTreeChange\("Editing the board manually"\)[\s\S]*?setEditingBoard\(!editingBoard\)/);
assert.match(app, /if \(editingBoard\) \{ applyBoardEdit\(move\); return; \}/);
assert.match(app, /editBoardIntersection\(node\.board, r, c, boardEditMode\)/);
assert.match(patcher, /kgeSetInitialPosition/);
assert.match(app, /ui\.editTools\.hidden = !editingBoard/);
assert.match(app, /ui\.editBoardIcon\.classList\.add\("edit-icon-bounce"\)/);
assert.match(css, /\.edit-icon-bounce[^{]*\{[^}]*animation:edit-bounce/);

// Strength presets do not cap the explicitly configured search budget.
assert.doesNotMatch(html, /KataGo's strength preset controls move selection only/);
assert.match(html, /Compute backend/);
assert.match(html, /Eigen CPU · safe default/);
assert.match(engine, /visits: 0, temp: preset\.chosenMoveTemp/);
assert.match(engine, /visits: visitBudget/);
assert.match(app, /profiles\[profile\] = isHumanSLProfile[\s\S]*?\{ strength: ui\.strength\.value, visits, timeMs, threads: Number\(ui\.threads\.value\) \}/);
assert.match(engine, /WebGPU initialization failed/);
assert.match(engine, /WebGPU search failed/);
assert.match(engine, /this\.forceCpu = true/);

assert.match(html, /id="scorePanel" class="score-popover" hidden/);
assert.match(html, /class="info-tooltip" id="scoreInfoText"/);
assert.doesNotMatch(html, /<p class="note">AI moves automatically whenever/);
assert.doesNotMatch(html, /<p class="note">Download and verify models here/);
assert.doesNotMatch(html, /<p class="note">Each stone represents one move/);
assert.match(app, /Area estimate \(living stones \+ territory\)/);
assert.match(app, /Captured stones are not added to area scoring/);
assert.match(app, /territory \+ .*prisoners/);
assert.match(app, /Unresolved groups: /);
assert.match(app, /Japanese encore need human agreement or actual cleanup play/);
assert.match(app, /players resumed after an earlier two-pass offer/);
assert.match(app, /AGA Rule 11 final White pass/);
assert.match(app, /row.passStonesIncluded || row.passStonesTracked/);
assert.match(html, /value="aga-territory"/);
assert.match(html, /value="aga-area"/);
assert.match(html, /id="scoringHistoryDialog"/);
assert.match(html, /id="endgamePrompt"/);
assert.match(html, /every pass gives the opponent a pass stone/);
assert.match(html, /a second consecutive pair of passes \(four consecutive passes in total\) ends the game/);
assert.match(html, /all stones still on the board are deemed alive/);
assert.match(app, /const komiRaw = String\(ui\.historyKomi\.value/);
assert.match(app, /const komi = komiRaw === "" \? null : Number\(komiRaw\)/);
assert.match(app, /komi: metadata\.komiKnown === false \? null : metadata\.komi/);
assert.match(app, /Unknown historical counts.*or komi/);
assert.match(app, /function refreshDefaultKomiAfterSetupChange\(\)/);
assert.match(app, /A missing imported komi stays unknown/);
assert.match(app, /bypassClock: true/);
assert.match(app, /endgameClockWasRunning/);
assert.match(html, /pass stones are tracked but not added/);
assert.match(html, /class="info-tooltip" id="playersInfoText"/);
assert.match(html, /class="info-tooltip" id="networksInfoText"/);
assert.match(html, /class="info-tooltip" id="moveTreeInfoText"/);
assert.match(html, /id="territoryNote" class="info-tooltip"/);
assert.match(html, /aria-describedby="analysisInfoText"/);
assert.match(html, /aria-describedby="winrateInfoText"/);
assert.match(html, /Downloads and imports are verified before use/,
  "the Networks help tooltip should retain only a concise verification note");
assert.match(html, /KataGo · TF3 B11\/C768/);
assert.match(html, /id="downloadTF3"/);
assert.match(html, /id="tf3ModelState" class="sr-only"/);
assert.match(html, /id="humanModelState" class="sr-only"/);
assert.doesNotMatch(html, /<small>kata1-tf3|<small>14,634|Not downloaded\. About 250 MB/,
  "model rows must not render long descriptions or status paragraphs");
assert.equal((html.match(/class="model-row(?: [^"]*)?"/g) || []).length, 8,
  "each model should have one compact row");
assert.match(app, /tf3b11c768: \{/);
assert.match(app, /kata1-tf3-b11c768-s12382M-d6533M/);
assert.match(app, /14,634\.2 Elo/);
assert.doesNotMatch(html, /kata1-tf3-b11c768-s12382M-d6533M/,
  "the Networks panel should show only a compact model name and size");
assert.doesNotMatch(html, /14,634\.2 Elo|NBT3 transformer|70\.44M parameters|model v17/,
  "long TF3 architecture/rating details stay out of the Networks panel");
assert.doesNotMatch(html, /Current game settings|engineGameSettings|engineNetworkDetails|settingsExplanation/,
  "Engine settings must not duplicate the setup toolbar or show dynamic network descriptions");
assert.match(html, /id="engineSettingsPlayerTabs"[^>]*role="tablist"/,
  "AI-vs-AI exposes color tabs for choosing which player's engine settings to edit");
assert.match(html, /id="engineSettingsBlack"[^>]*role="tab"/);
assert.match(html, /id="engineSettingsWhite"[^>]*role="tab"/);
assert.match(app, /function bothPlayersAreAi\(\)/);
assert.match(app, /function syncEngineSettingsPlayerTabs\(\)/);
assert.match(app, /engineSettingsColorOverride = "B"/);
assert.match(app, /engineSettingsColorOverride = "W"/);
assert.match(css, /\.engine-settings-player-tab\[aria-selected="true"\]/,
  "the active Black/White engine-settings tab is clearly indicated");
assert.match(css, /body\.photo-workflow-active #photoWorkflowPanel[\s\S]*?background:#e9eee8/,
  "photo-import controls use a shared tinted panel surface");
assert.match(css, /body\.photo-workflow-active #photoEngineHost\.initial[\s\S]*?border-top:0[\s\S]*?background:#e9eee8/,
  "photo-recognition editor is visually grouped with the photo workflow controls");
assert.match(css, /body\.physical-session-active \.physical-session-panel[\s\S]*?background:#e9eee8/,
  "physical-session controls receive a distinct tinted group surface");
assert.match(css, /body\.physical-session-active \.photo-engine-host\.expanded[\s\S]*?background:#e9eee8/,
  "expanded physical photo tools remain visually part of the physical-session group");
assert.match(css, /\.engine-settings-player-tabs[\s\S]*?background:#f0f4ef/,
  "AI-vs-AI tabs are visually grouped within Engine settings");
assert.match(html, /This preset changes move-selection variety, not search effort\. A search stops at whichever limit is reached first: maximum visits or time\./);
assert.match(html, /Eight threads is the browser worker limit/);
assert.match(html, /KataGo · B6\/C96 <span class="model-size">4\.7MB<\/span>/);
assert.match(html, /KataGo · B10\/C128 <span class="model-size">13\.8MB<\/span>/);
assert.match(html, /KataGo · B18\/C384 NBT <span class="model-size">≈125MB<\/span>/);
assert.match(html, /KataGo · B20\/C256 <span class="model-size">≈110MB<\/span>/);
assert.match(html, /KataGo · B28\/C512 NBT <span class="model-size">≈310MB<\/span>/);
assert.match(html, /KataGo · B40\/C768 NBT <span class="model-size">≈800MB<\/span>/);
assert.match(html, /KataGo · TF3 B11\/C768 <span class="model-size">≈250MB<\/span>/);
assert.match(html, /Human SL · B18\/C384 <span class="model-size">99\.1MB<\/span>/);
assert.doesNotMatch(html.match(/<section class="panel" id="networksPanel">([\s\S]*?)<\/section>/)?.[1] || "", /<span class="model-size">[^<]*(?:estimate|compressed|very large|MB )/i,
  "network size labels must be concise numbers only, without descriptive words");
assert.doesNotMatch(html, />Save as<\/button>/, "save controls use the compact Save label");
assert.match(html, /data-save-model="b40c768nbt"[^>]*>Save<\/button>/,
  "the Save control sits in the same model-actions row as Installed");
assert.match(app, /save\.textContent = "Save"/, "dynamically-added imported networks use the same Save label");
assert.match(css, /grid-template-columns:minmax\(0,1fr\) max-content[\s\S]*?flex-wrap:nowrap[\s\S]*?width:max-content/,
  "network action buttons remain on one compact line beside the network name");
assert.match(html, /TF3-NETWORK-LICENSE\.txt/);
assert.match(tf3License, /Copyright 2026 David J Wu/);
assert.match(tf3License, /Permission is hereby granted, free of charge/);
const boardSizeOptions = html.match(/<select id="boardSize">([\s\S]*?)<\/select>/)?.[1] || "";
for (const size of [9, 13, 19]) assert.match(boardSizeOptions, new RegExp(`<option[^>]*>${size}<\/option>`));
for (const rules of ["japanese", "chinese", "aga-territory", "aga-area"]) assert.match(html, new RegExp(`option value="${rules}"`));
assert.match(app, /dynamicIntegrity: true/);
assert.match(app, /ui\.downloadTF3\.addEventListener\("click", \(\) => void downloadStandard\("tf3b11c768"\)\)/);
assert.match(app, /ui\.downloadB18\.addEventListener\("click", \(\) => void downloadStandard\("b18c384nbt"\)\)/);
assert.doesNotMatch(html, /<p class="note">Downloads use the official KataGo training-media host/);
assert.doesNotMatch(html, /class="model-download-button primary"/, "network Download/Installed buttons stay neutral, never primary");
assert.match(app, /download\.classList\.toggle\("is-installed", installed\)/, "installed model state receives a stable style hook");
assert.match(css, /\.model-download-button\.is-installed,\s*\.model-download-button\.is-installed:disabled/,
  "Installed model buttons remain light even though the installed model cannot be downloaded again");
assert.match(css, /\.model-download-button:disabled\s*\{[^}]*opacity:1/,
  "disabled/installed network buttons remain light rather than dimming unpredictably");
for (const id of ["engineMove", "analyzeLast", "analyze"]) {
  assert.match(html, new RegExp(`<button id="${id}"(?![^>]*class="[^"]*primary)[^>]*>`), `${id} is not a primary/dark button`);
}
for (const id of ["downloadB6", "downloadB10", "downloadTF3", "downloadB18", "downloadB20", "downloadB28", "downloadB40", "downloadHuman"]) {
  assert.match(html, new RegExp(`<button id="${id}" class="model-download-button"`), `${id} uses the neutral network-button treatment`);
}
assert.match(html, /<button id="newGame" class="primary">New game<\/button>/, "New game remains a dark primary action");
assert.match(app, /ui\.autoPlay\.classList\.toggle\("primary", state\.label === "Start AI"\)/,
  "only the Start AI state receives the dark primary treatment");
assert.match(app, /ui\.toggleCoordinates\.classList\.toggle\("primary", showCoordinates\)/,
  "Coordinates retains its dark selected/on state");
assert.match(app, /button\.classList\.toggle\("primary", playMode === value\)/,
  "the selected Play mode retains its dark selected/on state");
assert.match(css, /#engineMove,[\s\S]*?#analyzeLast,[\s\S]*?#analyze \{[\s\S]*?background:#f6f8f5!important/,
  "AI move now and both analysis actions have explicit neutral/light styling");
assert.match(css, /\.model-actions\{display:flex;align-items:center;justify-content:flex-end;gap:4px/);
assert.match(css, /\.model-download-button\{width:auto;min-width:55px;height:29px/);
assert.match(css, /\.model-row strong\{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap/);
assert.match(css, /\.info-help:hover \.info-tooltip,[\s\S]*?\.info-help:focus-within \.info-tooltip/);
assert.match(css, /\.info-tooltip\{[^}]*pointer-events:auto/);
assert.match(css, /\.side-panel>\.panel\{min-width:0;max-width:100%;overflow:visible\}/);
assert.match(app, /Human SL visits/);
assert.match(app, /HUMAN_SL_DEFAULT_VISITS/);
assert.match(html, /id="visitsLabel" for="visits"/);
assert.match(html, /id="timeLabel" for="timeMs"/);
assert.match(html, /id="threadsLabel" for="threads"/);
assert.match(app, /previousSchema === "threads-8-human-sl-policy-defaults-v1" && Number\(loaded\.humanSL\.visits\) === 64\) loaded\.humanSL\.visits = HUMAN_SL_DEFAULT_VISITS/);
assert.match(app, /previousSchema === "threads-8-human-sl-policy-defaults-v1" && Number\(loaded\.humanSL\.timeMs\) === 8000\) loaded\.humanSL\.timeMs = 12000/);
assert.match(app, /PROFILE_SCHEMA_VERSION = "seat-specific-engine-profiles-v1"/);
assert.match(app, /const KATAGO_DEFAULT_VISITS = 500/);
assert.match(html, /<input id="visits" type="number" min="1" max="100000" value="500">/,
  "the visible standard-engine starting budget is 500 maximum visits");
assert.match(html, /<input id="timeMs" type="number" min="1000" max="300000" step="1000" value="12000">/,
  "the standard engine keeps the requested 12-second time cap");
assert.match(app, /previousSchema === "human-sl-guided-visits-v3-tf3"[\s\S]*?Number\(loaded\[id\]\.visits\) === 250/,
  "the exact former 250-visit default migrates to 500 without changing custom budgets");
assert.match(app, /white circles indicate White ownership; black circles indicate Black ownership/);
assert.match(app, /const alpha = 0\.38 \+ 0\.57 \* magnitude/);
assert.match(app, /const radius = step \* \(0\.25 \+ 0\.055 \* magnitude\)/);
assert.match(app, /item\.pointLossLabel/);
assert.match(app, /item\.fillColor/);
assert.match(app, /ui\.winrateBlock\.hidden = false/);
assert.match(html, /id="computerMode"[^>]*aria-pressed="true"/);
assert.match(html, /class="info-tooltip" id="playModesInfo"/);
assert.match(html, /class="info-tooltip" id="recordModeInfo"/);
assert.match(html, /class="info-tooltip" id="physicalModeInfo"/);
assert.match(html, /<button id="computerMode"[^>]*>[\s\S]*?<span class="mode-info-indicator"[\s\S]*?<span class="info-tooltip" id="computerModeInfo"/,
  "computer-mode help belongs inside its button");
assert.match(html, /<button id="recordPhysical"[^>]*>[\s\S]*?<span class="mode-info-indicator"[\s\S]*?<span class="info-tooltip" id="recordModeInfo"/,
  "record-mode help belongs inside its button");
assert.match(html, /<button id="playPhysical"[^>]*>[\s\S]*?<span class="mode-info-indicator"[\s\S]*?<span class="info-tooltip" id="physicalModeInfo"/,
  "physical-play help belongs inside its button");
assert.match(css, /\.mode-info-indicator\{[^}]*width:14px;[^}]*font:800 9px/,
  "Play mode info circles are small and contained in their buttons");
assert.match(css, /\.mode-choice>button:hover \.info-tooltip,[\s\S]*?\.mode-choice>button:focus-visible \.info-tooltip/,
  "the help text opens by hovering/focusing the button itself");
assert.match(app, /function setPlayMode\(mode\)/);
assert.match(app, /ui\.computerMode\.addEventListener\("click"/);
assert.match(app, /setPlayMode\("computer"\);[\s\S]*?scheduleAutomaticMove\(\);/);
assert.match(app, /function selectedClockConfig\(\)/);
assert.match(html, /<option value="custom">Custom…<\/option>/);
for (const id of ["customClockPanel", "customClockMode", "customMainMinutes", "customIncrementSeconds", "customPeriodSeconds", "customPeriods", "customCanadianMinutes", "customCanadianStones"])
  if (id !== "customClockPanel") assert.match(html, new RegExp(`id="${id}"`));
assert.match(app, /buildCustomClockConfig\(/);
assert.match(clock, /export function buildCustomClockConfig\(/);
assert.match(clock, /if \(mode === "fischer"\)/);
assert.match(clock, /mode === "sudden"/);
assert.match(clock, /mode === "byoyomi"/);
assert.match(clock, /mode === "canadian"/);
assert.match(css, /body\.distraction-free \.workflow-toolbar,body\.distraction-free #photoWorkflowPanel,body\.distraction-free #customTimePanel/);

assert.match(app, /step \* 0\.49/, "intersection hit target contains the 97%-diameter stone without touching adjacent hit targets");
// Pass feedback overlays the center of the board in every play mode. The
// distraction-free side gutters are real hold controls, not an instant tap.
for (const id of ["boardStage", "boardPassToast", "boardPassToastText", "holdPassLeft", "holdPassRight"])
  assert.match(html, new RegExp(`id="${id}"`), `${id} is present in the board stage`);
assert.match(app, /showBoardPassToast\(color, node\.consecutivePasses\)/);
assert.match(app, /if \(move === null\) showBoardPassToast/);
assert.match(app, /passToastTimer = setTimeout\(hideBoardPassToast, plan\.durationMs\)/);
assert.match(app, /durationMs: 1100/);
assert.match(app, /player\(node\.nextColor\) !== "human"/, "hold-to-pass is available only to the locally controlled human player");
assert.match(app, /holdPassGate\.acquire\(handle\)/, "a single hold gate prevents overlap across both gutters");
assert.ok(css.includes("touch-action:none;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none;-webkit-tap-highlight-color:transparent"),
  "mobile pass gutters disable native touch callouts, selection and tap highlighting");
assert.ok(app.includes('function suppressHoldPassContextMenu(event) {') &&
  app.includes('if (!distractionFree || !event.target?.closest?.(".hold-pass-handle")) return;') &&
  app.includes('event.preventDefault();') && app.includes('event.stopPropagation();'),
  "a capture-phase handler prevents Android long-press context menus over pass gutters");
assert.ok(app.includes('document.addEventListener("contextmenu", suppressHoldPassContextMenu, true);'),
  "context menus are intercepted before the browser's default handling");
assert.match(app, /Keep the lock through completion until release/, "a completed hold remains locked until pointerup/keyup");
assert.match(app, /requestAnimationFrame\(animate\)/);
assert.match(app, /function canHoldToPass\(\)/);
assert.match(app, /distractionFree \|\| !node \|\| busy \|\| editingBoard/);
assert.match(app, /function holdMarginAction\(\)\s*\{\s*\/\/ The black side gutters are dedicated to passing\.[\s\S]*?return canHoldToPass\(\) \? "pass" : null;/,
  "both black side gutters are pass-only controls");
assert.doesNotMatch(app, /canHoldToPauseAi|pause-ai/,
  "AI pause/resume is never bound to the side gutters");
assert.doesNotMatch(app, /Press and hold the black margin beside the board to pause AI/,
  "the side gutters are never described as AI pause controls");
assert.match(app, /Press Start AI button to begin play\./);
assert.match(app, /AI is paused\. Use Start AI or Resume AI to continue\./);
assert.match(app, /const AI_RESUMED_BOARD_NOTICE = "AI resumed\."/);
assert.ok(app.includes('const DISTRACTION_FREE_GUIDANCE_NOTICE = "Pinch the orange board to zoom; move both fingers together to pan. Press and hold either black margin beside the board to pass. Press Esc or swipe on the board to reveal Exit.";'));
assert.ok(app.includes("function distractionFreeEntryNotice() {") && app.includes("return DISTRACTION_FREE_GUIDANCE_NOTICE;") && app.includes("Press Esc or swipe on the board to reveal Exit."));
assert.ok(app.includes('return `${AI_PAUSED_BOARD_NOTICE} Pinch the orange board to zoom; press Esc or swipe on it to reveal Exit.`;'), "paused AI guidance includes zoom and both exit methods");
assert.ok(!app.includes("isMobileTouchDevice") && !app.includes("minimumPressMs"));
assert.ok(app.includes("const notice = distractionFreeEntryNotice();"));
assert.doesNotMatch(app, /AI_ACTIVE_BOARD_NOTICE/);
assert.match(app, /showBoardNotice\(AI_PAUSED_BOARD_NOTICE\)/);
assert.match(app, /showBoardNotice\(AI_RESUMED_BOARD_NOTICE\)/);
assert.match(app, /function showBoardNotice\(message, durationMs = 4200\)[\s\S]*?ui\.boardPassToastText\.textContent = String\(message\)[\s\S]*?ui\.boardPassToast\.hidden = false/,
  "AI state notices use the same centered board toast as pass feedback");
assert.match(app, /Press and hold either black margin beside the board to pass\./);
assert.match(css, /body\.distraction-free #boardStage #boardViewport\{[^}]*touch-action:none/,
  "the clipped board viewport owns touch gestures in distraction-free mode so Android does not cancel the swipe for page navigation");
assert.match(css, /body\.distraction-free #boardStage #boardViewport #board\{[^}]*touch-action:none;[^}]*user-select:none/,
  "the zoomed canvas also blocks native touch handling and text selection");

assert.match(css, /body\.distraction-free #boardStage\{position:relative;display:grid;grid-template-columns:clamp\(18px,2vw,26px\) minmax\(0,1fr\) clamp\(18px,2vw,26px\)/,
  "distraction-free board stage reserves pass-control gutters outside its center column");
assert.match(css, /body\.distraction-free \.hold-pass-handle\{display:block/);
assert.match(css, /body\.distraction-free main\{[^}]*height:100dvh/);
assert.match(css, /body\.distraction-free \.layout\{[^}]*var\(--df-frame-size/);
assert.match(css, /body\.distraction-free \.hold-pass-handle\{display:block;position:relative/,
  "pass handles are grid items, not absolute overlays");
assert.match(css, /body\.distraction-free #boardStage #boardViewport\{[^}]*grid-column:2;[^}]*overflow:hidden/,
  "the clipped zoom viewport occupies only the center grid column");
assert.match(css, /body\.distraction-free #boardStage #boardViewport #board\{[^}]*position:absolute;[^}]*width:var\(--df-board-size,100%\);height:var\(--df-board-size,auto\)/,
  "the square canvas is sized and positioned inside its clipped viewport");

assert.match(css, /#board\{[^}]*width:min\(100%,840px,calc\(100dvh - 24px\),calc\(100vw - 24px\)\);height:auto;[^}]*aspect-ratio:1/,
  "normal play retains its original responsive square-canvas CSS sizing");
assert.match(css, /#board\{[^}]*aspect-ratio:1/);
assert.match(css, /#board\{[^}]*calc\(100dvh - 24px\)[^}]*calc\(100vw - 24px\)/, "normal mode board is capped by the smaller viewport dimension");
assert.match(app, /function syncDistractionFreeViewportFit\(\)/);
assert.ok(app.includes("boardCanvasPadding(size, { showCoordinates, boardSize: n })"),
  "coordinate visibility and board size select the correct uniform inset in both play modes");
assert.doesNotMatch(app, /boardCanvasPadding\(size, \{ distractionFree, showCoordinates \}\)/,
  "distraction-free mode does not gate coordinate clearance");
assert.ok(app.includes("if (edgeRow < 0) y = pad * 0.43;"),
  "top/bottom coordinate-label placement remains unchanged relative to the canvas edge");
assert.ok(app.includes("else if (edgeCol < 0) x = pad * 0.43;"),
  "side coordinate-label placement remains unchanged");
assert.match(app, /distractionFreeFrameSize\(width, height, \{ topInset, margin: 8 \}\)/);
assert.match(app, /window\.visualViewport\?\.addEventListener\("resize"/);
assert.match(app, /window\.addEventListener\("orientationchange"/);
assert.match(app, /document\.addEventListener\("fullscreenchange"/);
assert.match(app, /window\.addEventListener\("resize"/);
assert.match(app, /new ResizeObserver\(refreshDistractionFreeViewportFit\)/);
assert.match(app, /window\.addEventListener\("resize", refreshDistractionFreeViewportFit/);
const boardRendererForSquareFit = app.slice(app.indexOf("function drawBoard()"), app.indexOf("function hitTest("));
assert.match(boardRendererForSquareFit, /if \(distractionFree\)/,
  "only distraction-free mode needs renderer-managed canvas dimensions");
assert.match(boardRendererForSquareFit, /distractionFreeCanvasSize\(availableWidth, stage\.height\)/,
  "the distraction-free canvas is fitted after reserving both pass-control gutters");
assert.match(boardRendererForSquareFit, /leftPassGutter[\s\S]*?rightPassGutter[\s\S]*?stage\.width - leftPassGutter - rightPassGutter/,
  "the measured pass-control widths are excluded from the square canvas width");
assert.match(boardRendererForSquareFit, /removeProperty\("--df-board-size"\)/,
  "leaving distraction-free mode restores the original responsive CSS sizing");

assert.match(css, /board-pass-toast[^{]*\{[^}]*position:absolute/);
assert.match(html, /id="holdPassCenter"[^>]*hidden/);
assert.match(css, /\.hold-pass-center\{[^}]*position:fixed[^}]*left:50%[^}]*top:50%/);
assert.match(css, /\.hold-pass-center-track>span\{[^}]*width:0/);
assert.ok(html.includes('<button id="distractionExit" class="distraction-exit-button" type="button" hidden aria-label="Exit distraction-free mode">Exit</button>'));
assert.ok(css.includes(".distraction-exit-button{") && css.includes("env(safe-area-inset-top"));
assert.ok(app.includes('import { createDistractionExitGesture } from "./distraction-exit-gesture.mjs";'));
assert.ok(app.includes("createDistractionExitGesture({ minimumDistancePx: 42 })"));
assert.ok(app.includes("function bindMobileDistractionExitGesture()") && app.includes('document.addEventListener("pointerdown"') && app.includes('document.addEventListener("pointermove"'));
assert.ok(app.includes("mobileDistractionExitGesture.end(event.pointerId)"));
assert.ok(app.includes('ui.distractionExit.addEventListener("click", () => toggleDistraction(false));'));
assert.ok(distractionExitGesture.includes("minimumDistancePx") && !distractionExitGesture.includes("minimumPressMs"));

assert.match(html, /<select id="threads">[\s\S]*?<option selected>8<\/option>/, "eight threads is the visible default");
assert.match(app, /PROFILE_SCHEMA_VERSION = "seat-specific-engine-profiles-v1"/);
assert.match(app, /const KATAGO_DEFAULT_VISITS = 500/);
assert.match(app, /Number\(profile\.threads\) === 2\) profile\.threads = 8/);
assert.match(engine, /threads = 8/);
assert.match(engine, /threadCount > 8/);



assert.match(html, /id="modelDownloadProgress"[^>]*hidden/);
assert.match(html, /id="modelDownloadProgressBar"/);
assert.doesNotMatch(html, /firstUseNotice|firstUseProgress/);
assert.match(app, /!\["connecting",\s*"downloading",\s*"transferring",\s*"verifying"\]\.includes\(event\.stage\)/, "download progress remains visible during upstream staging and browser relay");
assert.match(app, /onIdle\(\) \{ hideModelDownloadProgress\(\); \}/);
assert.doesNotMatch(app, /finally\s*\{\s*hideModelDownloadProgress\(\);/, "one queued download must not hide another download's progress");

assert.match(modelDownload, /mode:\s*"same-origin"/);
assert.match(modelDownload, /SHA-256 mismatch/);
assert.match(modelDownload, /__model-download-progress__/);
assert.match(modelDownload, /stage: "connecting"/);
assert.match(html, /id="holdPassCenter"[^>]*hidden/);
assert.match(css, /\.hold-pass-center\{[^}]*position:fixed[^}]*left:50%[^}]*top:50%/);
assert.doesNotMatch(css, /hold-pass-label/, "hold progress is shown only in the centered viewport overlay");
assert.match(html, /id="historyDefault"/);
assert.match(html, /id="historyReset"/);
assert.equal((html.match(/class="history-clear-field"/g) || []).length, 6,
  "every scoring-history input has its own clear-to-unknown control");
assert.match(html, /id="toggleCoordinates"/);
assert.match(app, /safeLocalStorageGet\("gobf-board-coordinates"\)/);
const boardRenderer = app.slice(app.indexOf("function drawBoard()"), app.indexOf("function hitTest("));
assert.match(boardRenderer, /if \(showCoordinates\)/);
assert.match(boardRenderer, /ABCDEFGHJKLMNOPQRST/);
const boardSizingBranch = boardRenderer.slice(
  0,
  boardRenderer.indexOf("const { n, size, pad, step } = geometry()"),
);
assert.match(boardSizingBranch, /if \(distractionFree\)/,
  "only distraction-free mode needs renderer-managed canvas dimensions");
assert.match(boardSizingBranch, /distractionFreeCanvasSize\(availableWidth, stage\.height\)/,
  "the distraction-free canvas is sized after reserving both pass-control gutters");
assert.match(boardSizingBranch, /leftPassGutter[\s\S]*?rightPassGutter[\s\S]*?stage\.width - leftPassGutter - rightPassGutter/,
  "the measured side-control widths are excluded from the canvas width");
assert.doesNotMatch(boardSizingBranch, /showCoordinates/,
  "square canvas sizing is independent of coordinate visibility");
assert.match(app, /ui\.historyDefault\.addEventListener\("click"/);
assert.match(app, /ui\.historyReset\.addEventListener\("click"/);
assert.match(app, /data-history-clear/);
assert.match(html, /id="toggleCoordinates"/);
assert.match(app, /gobf-board-coordinates/);
assert.match(app, /ABCDEFGHJKLMNOPQRST/);
console.log("Transient network-download progress and same-origin relay contracts passed");

assert.match(app, /const needsImportHistory = !scoringHistory\.complete \|\| metadata\.komiKnown === false/,
  "photographed imports must detect incomplete pre-root history or unknown komi");
assert.match(app, /autoAiPaused = promptForHistory && needsImportHistory \? true/,
  "ordinary imports pause only when imported history is incomplete; physical sessions can start immediately");
assert.match(app, /if \(promptForHistory && needsImportHistory\) openScoringHistoryDialog\(\{ forImport: true \}\)/,
  "ordinary photo imports show history prompt; physical sessions defer it");
assert.match(app, /metadata\.komi = Number\(defaultKomiForSelectedRules\(\)\);\s*metadata\.komiKnown = true/,
  "photo imports must apply the selected-ruleset default komi as a known starting-history assumption");
assert.match(app, /else if \(Number\.isInteger\(scoringHistory\.handicap\)\)[\s\S]*?metadata\.komi = Number\(defaultKomiForSelectedRules\(\)\)/,
  "a supplied imported handicap must update the selected-rules komi assumption");
assert.match(app, /autoAiPaused = !pendingImportAutoStart/,
  "confirming imported history must preserve the import workflow's AI-start preference");
assert.match(app, /if \(Number\(handicap\) >= 2\) return "0\.5"/,
  "handicap komi default must take precedence over the Chinese even-game komi");

// Firefox on-device voice setup remains a progressive enhancement, with the
// language-pack install action bound to the explicit Enable microphone click.
assert.match(app, /const setupBusy = Boolean\(controller\?\.voiceSetupPending \|\| controller\?\.localSpeechInstallInProgress\)/);
assert.match(app, /controller\?\.localSpeechInstallReady \? \(controller\?\.localSpeechInstallTimedOut \? "Retry offline speech model" : "Install offline speech model"\)/);
assert.match(app, /ui\.useBrowserSpeech\.hidden = !controller\?\.browserSpeechFallbackAvailable/);
assert.match(app, /ui\.useBrowserSpeech\.addEventListener\("click", \(\) => \{[\s\S]*?startBrowserSpeechFallback\(\)/);
assert.match(html, /id="useBrowserSpeech"[^>]*>Use browser speech \(may send audio online\)/);
assert.match(app, /ui\.startListening\.addEventListener\("click", \(\) => \{[\s\S]*?physicalController\?\.startListening\(\)/);
assert.doesNotMatch(app.slice(app.indexOf('function startPhysicalWorkflow'), app.indexOf('ui.importPhoto.addEventListener')), /physicalController\.startListening\(\)/);
assert.match(html, /id="physicalCapture"[^>]*class="primary physical-capture-button"[^>]*>Capture next move/);
assert.match(html, /id="physicalResetDetected"[^>]*>Reset detected board to previous position<\/button>/,
  'both physical workflows share a reset-to-reference action inside comparison review');
for (const id of ["physicalDetectorChoices", "physicalDetectorSummary", "physicalDetectorNeural", "physicalDetectorOriginal"])
  assert.match(html, new RegExp(`id="${id}"`), `physical detector comparison control ${id} exists`);
assert.match(app, /function updatePhysicalDetectorChoices\([\s\S]*?Mismatch score/,
  "both detector results are presented with the same legal-position mismatch score");
assert.match(app, /physicalController\.selectDetectionCandidate\(id\)/,
  "the user can switch between the neural and original colour-classifier boards before correction");
assert.match(physical, /this\.acceptedPhysicalTurns >= 1/,
  "the original colour fallback is not eligible until after the first accepted physical turn");
assert.match(physical, /scorePhysicalDetection\(current, snap\.board, \{ allowedResidue \}\)[\s\S]*?scorePhysicalDetection\(current, fallback\.board, \{ allowedResidue \}\)/,
  "both detectors are scored against the same SGF reference and captured-stone residue allowances");
assert.match(app, /ui\.physicalCapture\.textContent = photoPending \? "Processing photograph…"[\s\S]*?"Start AI move"[\s\S]*?"Capture next move"/,
  'the main physical action changes from Start AI move to Capture next move when the human turn begins');
assert.match(html, /id="startListening"[^>]*class="physical-voice-button"[^>]*>Enable microphone/);
assert.match(html, /browser chooses whether speech is processed locally or online; this page cannot force that choice/i, "the UI must not falsely claim that Chromium always uses remote speech");
assert.match(physical, /if \(localOnly && 'processLocally' in recognition\) recognition\.processLocally = true/, "strict local recognition is requested only for the local-only path");
assert.match(physical, /const recognition = this\.createRecognition\(API, false\);\s*if \('processLocally' in recognition\) recognition\.processLocally = false/, "Chromium requests browser-selected recognition without claiming this disables SODA");
assert.match(physical, /A website cannot disable that browser feature/);
assert.match(html, /href="\.\.\/tools\/launch_chromium_speech\.sh" download/,
  "the Linux workaround is downloadable from the deployed site when the documented tools file is hosted");
assert.match(html, /id="physicalToolsDetails" class="physical-tools-details"/);
assert.match(css, /body\.physical-session-active\.physical-game-settled:not\(.has-physical-review\) #sidePanel \{[\s\S]*?display:grid!important/,
  'the standard Play side panel is restored only after a physical move/pass is committed');
assert.match(css, /body\.physical-session-active\.has-physical-review #physicalReviewWorkspace \{[\s\S]*?grid-column:2/,
  'an unmatched photograph restores the prominent side-by-side validation workspace');
assert.match(css, /body\.physical-session-active:not\(.physical-game-settled\) \.toolbar/,
  'the ordinary setup toolbar remains tucked away until the first physical move is settled');
assert.match(css, /body\.physical-session-active \.workflow-toolbar \{display:none!important\}/);
assert.match(html, /id="redrawCorners"[^>]*>Adjust board outline<\/button>/);
assert.match(app, /ui\.startListening\.textContent = listening \? "Listening…"/);
assert.match(app, /ui\.stopListening\.hidden = !listening/);
assert.match(app, /The local-model path may take an asynchronous availability check/);
console.log("browser-neutral on-device voice UI and explicit fallback contract passed");

assert.match(html, /id="showRecommendedMoves" type="checkbox"/);
const spoilerMarkup = html.match(/<label class="check analysis-recommendations-option"[^>]*>([\s\S]*?)<\/label>/)?.[1] || "";
assert.ok(spoilerMarkup && !/\bchecked\b/.test(spoilerMarkup), "recommended next moves must be hidden by default");
assert.match(html, /Show recommended next moves on board \(spoiler\)/);
assert.match(html, /id="selectArea"[^>]*>Select area<\/button>/);
assert.match(html, /id="analyzeArea"[^>]*>Analyze area<\/button>/);
assert.match(html, /id="areaSelectionHelp"[^>]*hidden/);
assert.match(html, /id="analysisSelectionSummary"[^>]*hidden/);
assert.match(html, /id="cancelMoveRange"[^>]*hidden/);
assert.match(app, /function navigateToAnalysisNode\(nodeId\)/);
assert.match(app, /function handleGraphPointerDown\(canvas, event\)/);
assert.match(app, /function handleGraphPointerMove\(canvas,event\)/);
assert.match(app, /function graphDataPoints\(canvas\)/);
assert.match(app, /graphStoneStyle\(point\.node\)/);
assert.match(app, /moveRangeSelection=\{start:Math\.min\(g\.startPly,pos\.ply\),end:Math\.max\(g\.startPly,pos\.ply\)\}/);
assert.match(app, /Analyze selected moves/);
assert.match(app, /nodes = selectedRangeAtStart[\s\S]*?selectedPath\.slice/);
assert.match(app, /function selectedAreaRootMoves\(\)/);
assert.match(app, /function showAnalysisSpoilerNotice\(\)/);
assert.match(app, /return analysisBranchPath\(tree, tree\.currentId\)/);
assert.match(app, /allowedRootMoves: !makeMove && analyzeArea \? areaRootMoves : null/);
assert.match(app, /function beginBoardAreaGesture\(event\)/);
assert.match(app, /function moveBoardAreaGesture\(event\)/);
assert.match(app, /left - 0\.5/);
assert.match(app, /areaSelectionMode = false; boardAreaSelection = null; boardPointerGesture = null/);
assert.match(app, /if \(ui\.showRecommendedMoves\.checked && latestHeat\.length\)/);
assert.match(app, /if \(showDetails && humanPolicy\)/);
assert.match(engine, /areaOfInterestApiVersion !== "one-ply-root-allow-moves-v1"/);
assert.match(engine, /Board-area analysis needs the native KataGo area-of-interest API/);
assert.match(browserBuild, /areaOfInterestApiVersion.*one-ply-root-allow-moves-v1/);
assert.match(patcher, /setAvoidMoveUntilByLoc\(blackBans, whiteBans\)/);
assert.match(patcher, /setAvoidMoveUntilRescaleRoot\(gAreaRootRestrictionEnabled\)/);
assert.match(patcher, /gBot->setAvoidMoveUntilByLoc/);
assert.match(patcher, /gBot->setAvoidMoveUntilRescaleRoot/);
assert.match(css, /\.analysis-engine-row\{min-width:0;width:100%;box-sizing:border-box;/);
assert.match(css, /\.analysis-engine-row select\{width:100%;min-width:0;max-width:100%;box-sizing:border-box;/);
assert.match(app, /ctx\.strokeStyle = "#c51f2b"/, "the selected board area retains its red boundary");

// Reviewing or evaluating a historical position must not create a new game-tree
// branch by silently scheduling the AI after an analysis-only search.
const lastMoveAnalysis = app.slice(app.indexOf("async function runAnalysis("), app.indexOf("async function runOwnershipAnalysis("));
assert.match(lastMoveAnalysis, /if \(searchCompleted && makeMove\) scheduleAutomaticMove\(\)/,
  "only an actual engine move can schedule the next automatic move; Analyze last move and Analyze area are evaluation-only");
const fullGameAnalysis = app.slice(app.indexOf("async function runFullGameAnalysis("), app.indexOf("function selectedAreaRootMoves("));
assert.doesNotMatch(fullGameAnalysis, /scheduleAutomaticMove\(\)/,
  "finishing a range/full-game analysis must not auto-play from the reviewed position");
assert.match(app, /autoAiPaused = true;[\s\S]*?navigateGameTree\(tree, node\.id\)/,
  "selecting a move-tree position pauses automatic play while reviewing");
assert.match(app, /analysisBranchPath\(tree, tree\.currentId\)/,
  "single-position analysis leaves the graph on the selected branch rather than a stale path snapshot");
assert.doesNotMatch(app, /plottedPathAtStart|preservePlottedPath/,
  "analysis completion does not pin or truncate a stale variation snapshot");

assert.match(app, /function tooltipContentForWrapper\(wrapper\)/);
assert.match(app, /document\.addEventListener\("pointerover"/);
assert.match(app, /button\[title\], label\[title\]/);
assert.match(app, /wrapper\.classList\.contains\("tree-stone"\)[\s\S]*?placeAbove/,
  "move-tree stone explanations are deliberately placed above their stones");
assert.match(css, /\.info-tooltip\.tooltip-portal[\s\S]*?z-index: 2147483647/,
  "Analyze area and other help bubbles share the topmost viewport layer");
assert.match(css, /\.area-selection-help\{[^}]*background:#f3f5eb[^}]*color:#465640/,
  "area-selection guidance must use a calm informational color, not an error red");
assert.match(html, /id="toggleCoordinates"[^>]*title="Show or hide Go coordinates/);
assert.match(html, /id="selectArea"[^>]*title="Turn on area selection/);
assert.match(html, /id="analyzeLast"[^>]*title="Evaluate the position after the selected move[^"]*whole board/);
assert.match(html, /id="analyzeArea"[^>]*title="Analyze the current position[^"]*selected red rectangle/);
assert.match(css, /#scoreLeadBlock \{ margin-top: 24px; \}/);
assert.match(css, /\.side-panel > \.panel > \.section-heading,[\s\S]*?margin: 0 0 7px/);
assert.match(html, /id="scoreLeadInfoText"[^>]*>[\s\S]*?positive value means that side is ahead/);
assert.match(html, /a second consecutive pair of passes \(four consecutive passes in total\) ends the game/);
assert.match(html, /pass stones are tracked but not added/);
assert.match(app, /graph\.arc\(x, y, 9\.5, 0, Math\.PI \* 2\)/);
assert.match(app, /return analysisBranchPath\(tree, tree\.currentId\)/);
assert.match(app, /button\.textContent = node\.id === tree\.rootId \? "" : String\(moveNumber\)/);

// Per-seat engine profiles use a distinct storage key even when both players
// select the exact same network; move generation reads the color-specific key.
assert.match(app, /settingsProfileForPlayer\(assignedPlayer\.value, nodeAtStart\.nextColor\)/);
assert.match(app, /PROFILE_SCHEMA_VERSION = "seat-specific-engine-profiles-v1"/);
assert.match(app, /profiles\[key\] = \{ \.\.\.defaultProfiles\[profileId\] \}/);
assert.match(app, /cancelNetworkDownload\(id\)/);
assert.match(app, /controller\.abort\(\)/);
assert.match(app, /async function saveNetworkAs\(id\)/);
assert.match(app, /data-save-model/);
assert.match(html, /id="importNetworkButton"/);
for (const id of ["downloadB18", "downloadB20", "downloadB28", "downloadB40"]) assert.match(html, new RegExp(`id="${id}"`));
assert.match(app, /b18c384nbt: \{/);
assert.match(app, /b20c256: \{/);
assert.match(app, /b28c512nbt: \{/);
assert.match(app, /b40c768nbt: \{/);
assert.match(css, /tree-stone\.tree-root::before[^}]*top:calc\(50% - 6px\)[^}]*translateX\(-50%\)/, "the root triangle centroid is vertically and horizontally centered in its circle");

assert.match(app, /const moveComment = String\(node\.comment \|\| ""\)\.trim\(\)/, "move-tree comments must be included in the hover text");
assert.match(app, /const moveDetails = moveComment \? `\$\{moveDescription\}\\n\\n\$\{moveComment\}` : moveDescription/,
  "move-tree comment hover text must retain a readable separation from the move description");
assert.match(app, /button\.setAttribute\("aria-label", node\.id === tree\.rootId \? "Starting position" : moveDetails\)/,
  "move-tree comments must be available to assistive technology");
assert.match(app, /button\.title = moveDetails/,
  "move-tree comments must be available from the native tooltip");
assert.match(app, /function initializeCollapsibleSidePanels\(\)/,
  "the sidebar sections must be independently collapsible");


assert.match(speechDiagnostic, /new API\(\)/, "standalone speech diagnostic uses the browser SpeechRecognition API directly");
assert.match(speechDiagnostic, /engine selection to the browser.*on-device processing or send audio to a remote provider/i, "diagnostic does not imply processLocally=false forces a remote service");
assert.match(speechDiagnostic, /disable-features=OnDeviceWebSpeech/);
assert.match(speechDiagnostic, /instance\.continuous = appCompatible/,
  "the diagnostic offers a continuous mode matching the application");
assert.match(speechDiagnostic, /instance\.continuous = appCompatible;[\s\S]*?instance\.interimResults = !appCompatible/,
  "the diagnostic contrasts continuous/final-only with one-phrase/interim recognition");
assert.match(speechDiagnostic, /instance\.lang = 'en-US'/);
assert.doesNotMatch(speechDiagnostic, /maxAlternatives\s*=|processLocally\s*=/,
  "standalone diagnostic does not add settings absent from the upstream working implementation");
assert.match(speechDiagnostic, /getUserMedia\(constraints\)/,
  "the diagnostic measures a real microphone stream independently of speech recognition");
assert.match(speechDiagnostic, /getFloatTimeDomainData/);
assert.match(speechDiagnostic, /INTERIM RESULT/);
assert.match(speechDiagnostic, /FINAL RESULT/);
assert.match(speechDiagnostic, /soundstart/);
assert.match(speechDiagnostic, /soundend/);
assert.match(speechDiagnostic, /no interim\/final result or nomatch/);

assert.match(html, /href="speech-diagnostic\.html"[^>]*>Test browser speech recognition separately/);


// The center viewport clips the zoomed board without taking over the pass gutters.
assert.ok(html.includes('id="boardViewport" class="board-viewport"'), "board has a dedicated zoom viewport");
assert.match(html, /id="boardViewport"[\s\S]*?id="board"/);
assert.match(css, /body\.distraction-free #boardStage #boardViewport\{[^}]*overflow:hidden[^}]*touch-action:none/,
  "pinch gestures are captured in the clipped center viewport");
assert.match(app, /bindDistractionFreePinchZoom\(\)/);
assert.match(app, /beginDistractionFreePinch\([\s\S]*?updateDistractionFreePinch\(/,
  "two-finger movement updates zoom around a focal board point");
assert.match(app, /function applyDistractionFreeBoardView\([\s\S]*?--df-pan-x[\s\S]*?--df-pan-y/,
  "zoom and pan are applied without changing board backing coordinates");


// When the board overflows, one-finger swipes pan rather than reveal Exit;
// the Exit gesture is retained only for the fit-to-screen board.
assert.match(app, /function distractionFreeBoardCanPan\(\)/);
assert.match(app, /target\.closest\?\.\("#distractionExit"\) \|\|\s*distractionFreeBoardCanPan\(\)/,
  "the Exit swipe recognizer is disabled while the board has pan room");
assert.match(app, /distractionSingleTouchPan = beginDistractionFreePan/);
assert.match(app, /updateDistractionFreePan\(distractionSingleTouchPan/);
assert.match(app, /distractionSingleTouchPan\.pointerId = event\.pointerId/,
  "the single-finger pan state is associated with the touch that started it");
assert.match(app, /if \(distractionSingleTouchPanMoved\) scheduleMobileBoardClickSuppression\(\)/,
  "a one-finger pan cannot synthesize a stone-placement click");

console.log("Play UI, autoplay, import, engine settings, network-panel and distraction-free contracts passed");
