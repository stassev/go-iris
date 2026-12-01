// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import { applyGoMove, createGameTree, getGameTreeNode } from '../lib/go-game.mjs';
import { PhysicalBoardController, parsePhysicalVoiceCommand, reconcilePhysicalPosition, scorePhysicalDetection, physicalBoardDifferences, isLegacyFallbackSequenceMismatch } from '../physical-board.mjs';

const empty = n => Array.from({length:n},()=>Array(n).fill('.'));
const detected = (tree, color, move, keepCaptured = false) => {
  const current = getGameTreeNode(tree);
  const result = applyGoMove(current.board,color,move,current.koBanSignature);
  if (!keepCaptured) return result.board;
  const board = current.board.map(row=>[...row]);
  board[move[0]][move[1]] = color === 'B' ? 'X' : 'O';
  return board;
};

// A plain placement matches one legal move and reports the correct coordinate index.
{
  const tree=createGameTree(empty(9),'B'), current=getGameTreeNode(tree), board=detected(tree,'B',[0,0]);
  const match=reconcilePhysicalPosition(current,board);
  assert.deepEqual(match,{move:[0,0],captures:0,residue:false});
}

// Captures removed: compare against the complete legal result including captured stones.
{
  const board=empty(9); board[4][4]='O'; board[3][4]='X'; board[5][4]='X'; board[4][3]='X';
  const tree=createGameTree(board,'B'), current=getGameTreeNode(tree);
  const legal=applyGoMove(current.board,'B',[4,5],current.koBanSignature);
  assert.equal(legal.captures,1);
  const match=reconcilePhysicalPosition(current,legal.board);
  assert.deepEqual(match,{move:[4,5],captures:1,residue:false});
}

// The identical move with the captured stone still visible is explicitly recognized as residue.
{
  const board=empty(9); board[4][4]='O'; board[3][4]='X'; board[5][4]='X'; board[4][3]='X';
  const tree=createGameTree(board,'B'), current=getGameTreeNode(tree);
  const withCaptured=detected(tree,'B',[4,5],true);
  const match=reconcilePhysicalPosition(current,withCaptured);
  assert.deepEqual(match,{move:[4,5],captures:1,residue:true});
}

// A multi-stone capture remains a legal one-move match when cleanup is
// partial: one captured stone may remain while another has been removed.
{
  const board = empty(9);
  board[4][4] = 'O'; board[4][5] = 'O';
  for (const [r,c] of [[3,4],[5,4],[4,3],[3,5],[5,5]]) board[r][c] = 'X';
  const tree = createGameTree(board, 'B'), current = getGameTreeNode(tree);
  const legal = applyGoMove(current.board, 'B', [4,6], current.koBanSignature);
  assert.equal(legal.captures, 2);
  const partialResidue = legal.board.map(row => [...row]);
  partialResidue[4][4] = 'O'; // The second captured stone has already been lifted.
  const match = reconcilePhysicalPosition(current, partialResidue);
  assert.deepEqual(match, { move: [4,6], captures: 2, residue: true });
}

// Difference rendering is based on photo-to-photo change, not SGF ply count.
{
  const previous = empty(9), next = empty(9);
  next[0][0] = 'X'; next[0][1] = 'O';
  assert.deepEqual(physicalBoardDifferences(previous, next), [[0,0],[0,1]]);
}

// Uncertainty is a non-blocking confidence warning when the best-guess board
// still matches exactly one legal move. Unchanged, multiple and wrong moves remain blocked.
{
  const tree=createGameTree(empty(9),'B'), current=getGameTreeNode(tree);
  assert.throws(()=>reconcilePhysicalPosition(current,current.board),/not automatically a pass/);
  assert.deepEqual(reconcilePhysicalPosition(current,detected(tree,'B',[0,0]),[[0,0]]),
    {move:[0,0],captures:0,residue:false},
    'low-confidence metadata must not require point-by-point correction when the best guess is an exact legal move');
  const two=empty(9); two[0][0]='X'; two[0][1]='X';
  assert.throws(()=>reconcilePhysicalPosition(current,two),/No legal single-move transition/);
  const wrong=empty(9); wrong[8][8]='O';
  assert.throws(()=>reconcilePhysicalPosition(current,wrong),/No legal single-move transition/);
}

// The controller cannot revalidate a stale frame after a previous move; a fresh capture is required.
{
  const initial=empty(9), next=empty(9); next[0][0]='X';
  let captures=0, committed=null, physicalStatus="", physicalStatusType="";
  const bridge={
    getSnapshot:()=>({boardSize:9,board:next,uncertain:[[0,0]]}),
    setPhysicalSession:()=>true, cameraReady:()=>true,
    triggerCapture:()=>{captures++;return true;},
    stopCamera:()=>true,
  };
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({boardSize:9,board:initial,nextColor:'B',koBanSignature:null,consecutivePasses:0}),
    onMove:(color,move)=>{committed={color,move};return {id:'move-1'};},
    onPass:()=>({id:'pass'}),setStatus:(message,type)=>{physicalStatus=message;physicalStatusType=type;},setVoiceStatus:()=>{},getPlayer:()=> 'human',getPhysicalColor:()=> 'B',
  });
  controller.begin('record');
  assert.throws(()=>controller.validate(),/Capture a new/);
  controller.capture();
  assert.equal(captures,1);
  assert.throws(()=>controller.validate(),/Wait for the new/);
  controller.snapshotReady();
  const accepted=controller.validate();
  assert.equal(accepted.coordinate,'A9');
  assert.deepEqual(committed,{color:'B',move:[0,0]});
  assert.equal(controller.pendingSnapshot,false);
  assert.match(physicalStatus,/flagged 1 low-confidence intersection/);
  assert.equal(physicalStatusType,"warning");
}


// A static uploaded starting image is not a live camera. Never pretend that a
// subsequent Next/capture can succeed until the user explicitly enables one.
{
  const initial=empty(9);
  let captures=0, status='';
  const bridge={
    cameraReady:()=>false,
    triggerCapture:()=>{captures++;},
    setPhysicalSession:()=>true,
    stopCamera:()=>true,
  };
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({boardSize:9,board:initial,nextColor:'B'}),
    onMove:()=>({id:'move'}),onPass:()=>({id:'pass'}),
    setStatus:message=>{status=message;},setVoiceStatus:()=>{},
    getPlayer:()=> 'human',getPhysicalColor:()=> 'B',
  });
  controller.begin('record');
  assert.match(status,/enable the live camera/i);
  assert.throws(()=>controller.capture(),/No live camera is active/);
  assert.equal(captures,0,'a missing camera never triggers a silent no-op capture');
}

console.log('Physical-board tests passed (legal move/capture/residue matching, non-blocking uncertainty, stale-frame guard, pass/multi-move/wrong-color rejection).');

// Speech alternatives are competing hypotheses, not text to concatenate.
assert.deepEqual(parsePhysicalVoiceCommand([
  { transcript: 'next', confidence: .91 },
  { transcript: 'pass', confidence: .42 },
]), { command: 'next', transcript: 'next' });
assert.equal(parsePhysicalVoiceCommand([{ transcript: 'please pass', confidence: .8 }]).command, 'pass');
assert.equal(parsePhysicalVoiceCommand([{ transcript: 'redraw four corners', confidence: .8 }]).command, 'redraw');
assert.equal(parsePhysicalVoiceCommand([{ transcript: 'stop listening', confidence: .8 }]).command, 'stop');

// Physical-vs-AI mode uses two references: the last accepted physical photo
// (for a two-ply visual delta) and the current SGF after the engine move (for
// exact one-human-ply legality). A photo showing only the engine move is not
// accepted as a completed turn.
{
  const initial = empty(9);
  const engineResult = applyGoMove(initial, 'B', [0,0]);
  const engineBoard = engineResult.board;
  const aiNode = { id: 'ai-node-1', board: engineBoard, color: 'B', move: [0,0], pass: false };
  const humanResult = applyGoMove(engineBoard, 'W', [0,1]);
  const finalBoard = humanResult.board;
  let snapshotBoard = initial.map(row => [...row]);
  let current = { id: 'root', board: initial, boardSize: 9, nextColor: 'B', consecutivePasses: 0, koBanSignature: null };
  let committed = null;
  const bridge = {
    getSnapshot: () => ({ boardSize: 9, board: snapshotBoard.map(row => [...row]), uncertain: [] }),
    setPhysicalSession: () => true, cameraReady: () => true,
    triggerCapture: () => true, stopCamera: () => true,
  };
  const controller = new PhysicalBoardController({
    frame: { contentWindow: { GoBoardFellowPhotoBridge: bridge } },
    getCurrent: () => ({ ...current, board: current.board.map(row => [...row]) }),
    onMove: (color, move) => {
      const result = applyGoMove(current.board, color, move, current.koBanSignature);
      current = { id: 'human-node', board: result.board, boardSize: 9, nextColor: color === 'B' ? 'W' : 'B', consecutivePasses: 0, koBanSignature: null };
      committed = { color, move };
      return { id: current.id, board: current.board };
    },
    onPass: () => { throw new Error('a photographed move must not be recorded as a pass'); },
    setStatus: () => {}, setVoiceStatus: () => {},
    getPlayer: color => color === 'B' ? 'katago-b6c96' : 'human', getPhysicalColor: () => 'W',
  });
  controller.begin('play');
  assert.deepEqual(controller.lastPhysicalBoard, initial, 'the visual baseline is the last photographed position');

  // The engine move is appended to the SGF and shown on the main Play board.
  current = { id: aiNode.id, parentId: 'root', board: engineBoard, boardSize: 9, nextColor: 'W',
    color: 'B', move: [0,0], pass: false, source: 'KataGo B6/C96', consecutivePasses: 0, koBanSignature: null };
  controller.playFragments = async () => { controller.lastAudioWorked = true; };
  await controller.announceEngineMove(aiNode, 'KataGo');
  const comparisonReference = controller.getComparisonReference();
  assert.equal(comparisonReference.kind, 'after-ai-move');
  assert.deepEqual(comparisonReference.board, engineBoard,
    'the Previous position in AI mode is the SGF board after the AI move, not the board two plies back');
  assert.equal(comparisonReference.expectedLegalPlies, 1,
    'the photograph must contain exactly one human ply after the post-AI SGF reference');
  assert.equal(comparisonReference.physicalPliesSincePhoto, 2,
    'the engine move plus human reply are two physical placements since the last accepted photograph');
  assert.equal(comparisonReference.engineSequenceVerified, true,
    'the AI move is replayed from the last accepted physical SGF baseline');

  // Recover the post-AI reference from the current SGF node even if a UI
  // transition missed the transient announceEngineMove callback.
  const pendingEnginePlacement = controller.pendingEnginePlacement;
  controller.pendingEnginePlacement = null;
  const inferredReference = controller.getComparisonReference();
  assert.equal(inferredReference.kind, 'after-ai-move');
  assert.deepEqual(inferredReference.board, engineBoard);
  assert.equal(inferredReference.engineSequenceVerified, true);
  // A one-ply human match is not enough if the AI position itself cannot be
  // replayed as the next SGF move after the previously accepted photo.
  const validPhotoSgfBaseline = controller.lastPhysicalSgfBoard;
  controller.lastPhysicalSgfBoard = empty(9);
  controller.lastPhysicalSgfBoard[8][8] = 'O';
  snapshotBoard = finalBoard.map(row => [...row]);
  controller.capture(); controller.snapshotReady();
  const brokenSequence = controller.inspectSnapshot();
  assert.equal(brokenSequence.kind, 'mismatch');
  assert.equal(brokenSequence.comparison.engineSequenceVerified, false);
  assert.match(brokenSequence.error.message, /exactly one AI move plus one human reply/i);
  controller.discardPendingSnapshot({ keepEnginePlacement: true });
  controller.lastPhysicalSgfBoard = validPhotoSgfBaseline;
  snapshotBoard = engineBoard.map(row => [...row]);
  controller.capture(); controller.snapshotReady();
  assert.equal(controller.inspectSnapshot().kind, 'engine-only',
    'the SGF-node fallback must keep the correct one-ply acceptance gate even without an announcement callback');
  controller.discardPendingSnapshot({ keepEnginePlacement: true });
  controller.pendingEnginePlacement = pendingEnginePlacement;

  // A premature photograph with only the engine stone is not a human reply.
  snapshotBoard = engineBoard.map(row => [...row]);
  controller.capture(); controller.snapshotReady();
  const engineOnly = controller.inspectSnapshot();
  assert.equal(engineOnly.kind, 'engine-only');
  assert.throws(() => controller.validate(), /no human reply yet/i);
  assert.equal(committed, null);
  assert.equal(controller.pendingEnginePlacement?.nodeId, aiNode.id, 'the pending engine placement survives this photo');
  assert.deepEqual(physicalBoardDifferences(controller.lastPhysicalBoard, snapshotBoard), [[0,0]], 'the first visual delta is engine-only');
  controller.discardPendingSnapshot({ keepEnginePlacement: true });

  // After the human plays, the photo is two plies beyond the prior photograph,
  // but exactly one legal ply beyond the current SGF position.
  snapshotBoard = finalBoard.map(row => [...row]);
  controller.capture(); controller.snapshotReady();
  const resetReference = controller.resetReviewToComparisonBaseline();
  assert.equal(resetReference.kind, 'after-ai-move');
  assert.deepEqual(controller.reviewCorrection.board, engineBoard,
    'Reset detected board in AI mode must retain the engine move and clear the noisy detector guesses');
  assert.deepEqual(controller.reviewCorrection.uncertain, []);
  controller.clearReviewCorrection();
  const assessment = controller.inspectSnapshot();
  assert.equal(assessment.kind, 'match');
  assert.deepEqual(assessment.candidate.move, [0,1]);
  assert.deepEqual(physicalBoardDifferences(controller.lastPhysicalBoard, snapshotBoard), [[0,0],[0,1]], 'visual comparison shows both engine and human placements');
  const accepted = controller.validate();
  assert.equal(accepted.coordinate, 'B9');
  assert.deepEqual(committed, { color: 'W', move: [0,1] });
  assert.equal(controller.pendingEnginePlacement, null);
  assert.deepEqual(controller.lastPhysicalBoard, finalBoard, 'the accepted photograph becomes the next visual baseline');
  controller.end();
}

// Redraw must reopen the full photo editor because the physical-session iframe
// is otherwise intentionally stowed offscreen.
{
  let redraws = 0;
  const bridge = {
    getSnapshot: () => ({ boardSize: 9, board: empty(9), uncertain: [] }),
    setPhysicalSession: () => true, cameraReady: () => true,
    triggerCapture: () => true, redrawRegion: () => true, stopCamera: () => true,
  };
  const controller = new PhysicalBoardController({
    frame: { contentWindow: { GoBoardFellowPhotoBridge: bridge } },
    getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B', koBanSignature: null, consecutivePasses: 0 }),
    onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }),
    setStatus: () => {}, setVoiceStatus: () => {}, getPlayer: () => 'human', getPhysicalColor: () => 'B',
    onRedraw: () => { redraws++; },
  });
  controller.begin('record');
  const initial = empty(9); initial[0][0] = 'X';
  // Record mode reset uses the last accepted photograph as its baseline.
  controller.lastPhysicalBoard = initial.map(row => [...row]);
  controller.capture(); controller.snapshotReady();
  const resetReference = controller.resetReviewToComparisonBaseline();
  assert.equal(resetReference.kind, 'last-physical-photo');
  assert.deepEqual(controller.reviewCorrection.board, initial,
    'Reset detected board in Record mode must restore the previous accepted photo');
  assert.deepEqual(controller.reviewCorrection.uncertain, []);
  controller.discardPendingSnapshot();
  controller.redrawCorners();
  assert.equal(redraws, 1, 'redraw must reveal the ROI corner editor');
  controller.end();
}

// In physical-vs-AI play, voice "Next" is enabled after the engine has
// announced its move and requests a fresh physical capture.
{
  const oldWindow = globalThis.window;
  class FakeSpeechRecognition {
    static instances = [];
    constructor() { FakeSpeechRecognition.instances.push(this); }
    start() { this.started = true; }
    stop() { this.stopped = true; }
  }
  globalThis.window = { SpeechRecognition: FakeSpeechRecognition };
  try {
    const board = empty(9); board[0][0] = 'X'; board[1][1] = 'O';
    const aiNode = { id: 'ai-node-voice', board, color: 'W', move: [1,1], pass: false };
    const current = { id: aiNode.id, board, boardSize: 9, nextColor: 'B', consecutivePasses: 0, koBanSignature: null };
    let captures = 0, voiceStatus = '';
    const bridge = {
      getSnapshot: () => ({ boardSize: 9, board: board.map(row => [...row]), uncertain: [] }),
      setPhysicalSession: () => true, cameraReady: () => true,
      triggerCapture: () => { captures++; return true; }, stopCamera: () => true,
    };
    const controller = new PhysicalBoardController({
      frame: { contentWindow: { GoBoardFellowPhotoBridge: bridge } },
      getCurrent: () => ({ ...current, board: current.board.map(row => [...row]) }),
      onMove: () => { throw new Error('an announced AI move must not be appended again'); },
      onPass: () => { throw new Error('Next must not become a pass'); },
      setStatus: () => {}, setVoiceStatus: message => { voiceStatus = message; },
      getPlayer: color => color === 'B' ? 'human' : 'katago-b6c96', getPhysicalColor: () => 'B',
    });
    controller.begin('play');
    controller.playFragments = async () => { controller.lastAudioWorked = true; };
    await controller.announceEngineMove(aiNode, 'KataGo');
    assert.equal(controller.startListening(), true);
    const recognition = FakeSpeechRecognition.instances.at(-1);
    assert.equal(recognition.started, true);
    const alternative = [{ transcript: 'Next', confidence: 0.98 }];
    alternative.isFinal = true;
    recognition.onresult({ resultIndex: 0, results: [alternative] });
    assert.equal(captures, 1, 'voice Next must trigger a fresh camera capture after the AI placement');
    assert.equal(controller.pendingSnapshot, true);
    assert.equal(controller.listening, true, 'recognition remains active after the transient Next status is displayed');
    assert.match(voiceStatus, /Recognized “Next”/);
    recognition.onerror({ error: 'no-speech' });
    assert.match(voiceStatus, /Recognized “Next”/, 'a no-speech gap during capture must not overwrite the capture-in-progress status');
    controller.end();
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

console.log("Physical-board voice Next, AI-placement two-ply comparison and redraw-editor handoff tests passed.");

// A quiet no-speech event is non-fatal, matching v3.0.2; session-end recovery
// re-arms recognition after Chromium has closed the old session.
{
  const oldWindow = globalThis.window;
  class FakeSpeechRecognition {
    start() { this.started = true; this.startCount = (this.startCount || 0) + 1; }
    stop() { this.stopped = true; this.stopCount = (this.stopCount || 0) + 1; }
  }
  globalThis.window = { SpeechRecognition: FakeSpeechRecognition };
  try {
    const voiceStatuses = [];
    const bridge = { setPhysicalSession: () => true, cameraReady: () => true, triggerCapture: () => true, stopCamera: () => true };
    const controller = new PhysicalBoardController({
      frame: { contentWindow: { GoBoardFellowPhotoBridge: bridge } },
      getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
      onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
      setVoiceStatus: message => voiceStatuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
    });
    controller.begin('record');
    assert.equal(controller.startListening(), true);
    const recognition = controller.recognition;
    recognition.onerror({ error: 'no-speech' });
    assert.equal(controller.listening, true);
    assert.equal(recognition.stopCount || 0, 0, 'quiet no-speech does not explicitly stop the listening session');
    assert.equal(recognition.startCount, 1, 'no restart is attempted before the session ends');
    recognition.onend();
    await new Promise(resolve => setTimeout(resolve, 240));
    assert.equal(recognition.startCount, 2, 'the completed session is re-armed after teardown');
    controller.end();
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}


// Voice diagnostics distinguish microphone capture, raw browser speech
// boundary events, final transcripts, unmatched speech, and command actions.
{
  const oldWindow = globalThis.window;
  class FakeSpeechRecognition {
    start() { this.started = true; }
    stop() { this.stopped = true; }
  }
  globalThis.window = { SpeechRecognition: FakeSpeechRecognition, navigator: { userAgent: 'Mozilla/5.0 Chrome/157.0.0.0 Safari/537.36' } };
  try {
    const statuses = [];
    let captures = 0;
    const bridge = { setPhysicalSession: () => true, cameraReady: () => true,
      triggerCapture: () => { captures++; return true; }, stopCamera: () => true };
    const controller = new PhysicalBoardController({
      frame: { contentWindow: { GoBoardFellowPhotoBridge: bridge } },
      getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
      onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
      setVoiceStatus: message => statuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
    });
    controller.begin('record');
    assert.equal(controller.startListening(), true);
    const recognition = controller.recognition;
    assert.equal(recognition.continuous, true, 'recognition remains continuous, as in the working original');
    assert.equal(recognition.interimResults, false, 'commands arrive as complete utterances, matching the working original');
    assert.equal(recognition.maxAlternatives, 5, 'restore the v3.0.2 five-alternative setting for short physical commands');
    recognition.onaudiostart();
    assert.match(statuses.at(-1), /Microphone capture started/);
    recognition.onspeechstart();
    assert.match(statuses.at(-1), /speech activity.*recognized words/i,
      'a browser speech boundary event must not be presented as a transcript');
    assert.equal(captures, 0, 'a speech-start event alone must never execute a Go command');
    recognition.onspeechend();
    recognition.onend();
    assert.match(statuses.at(-1), /returned no transcript/i,
      'the controller identifies a browser speech segment with no returned transcript');
    assert.match(statuses.at(-1), /OnDeviceWebSpeech/,
      'Chromium users are shown the browser-level SODA workaround');
    const unrelated = [{ transcript: 'turn left', confidence: 0.9 }]; unrelated.isFinal = true;
    recognition.onresult({ resultIndex: 0, results: [unrelated] });
    assert.match(statuses.at(-1), /Recognized speech: “turn left”.*not a Go command/);
    controller.end();
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

// Chromium uses the old, working browser speech path by default. It must not
// stall on the new local model installer merely because those methods exist.
{
  const oldWindow = globalThis.window;
  class FakeChromiumSpeechRecognition {
    static availableCalls = 0;
    static installCalls = 0;
    constructor() { this.processLocally = true; FakeChromiumSpeechRecognition.instance = this; }
    start() { this.started = true; }
    stop() { this.stopped = true; }
    static available() { FakeChromiumSpeechRecognition.availableCalls++; return new Promise(() => {}); }
    static install() { FakeChromiumSpeechRecognition.installCalls++; return new Promise(() => {}); }
  }
  const statuses = [];
  globalThis.window = {
    SpeechRecognition: FakeChromiumSpeechRecognition,
    navigator: { userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/143.0.0.0 Safari/537.36' },
  };
  try {
    const controller = new PhysicalBoardController({
      frame: { contentWindow: {} }, getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
      onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
      setVoiceStatus: message => statuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
    });
    assert.equal(controller.startListening(), true, 'Chromium microphone starts immediately');
    assert.equal(FakeChromiumSpeechRecognition.availableCalls, 0, 'Chromium does not wait for available()');
    assert.equal(FakeChromiumSpeechRecognition.installCalls, 0, 'Chromium does not request a model install');
    assert.equal(FakeChromiumSpeechRecognition.instance.started, true);
    assert.equal(FakeChromiumSpeechRecognition.instance.interimResults, false,
      'Chromium follows the original final-utterance recognition mode');
    assert.equal(FakeChromiumSpeechRecognition.instance.maxAlternatives, 5,
      'Chromium restores the exact v3.0.2 setting used by the last known-working release');
    assert.equal(typeof FakeChromiumSpeechRecognition.instance.onaudiostart, 'function');
    assert.equal(typeof FakeChromiumSpeechRecognition.instance.onspeechstart, 'function');
    assert.equal(typeof FakeChromiumSpeechRecognition.instance.onsoundstart, 'function');
    assert.equal(typeof FakeChromiumSpeechRecognition.instance.onsoundend, 'function');
    assert.equal(FakeChromiumSpeechRecognition.instance.processLocally, false,
      'Chromium is explicitly asked for browser-selected processing as in v3.0.2; false still permits SODA');
    assert.equal(controller.listening, true);
    assert.match(statuses.at(-1), /cannot force remote processing/i,
      'the status accurately explains that the browser may select local or online processing');
    controller.stopListening();
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

// Firefox 160+ local-only recognition must check the en-US command pack,
// explicitly set processLocally, and never fall back to cloud recognition.
{
  const oldWindow = globalThis.window;
  class FakeLocalSpeechRecognition {
    static instances = [];
    static availableCalls = [];
    static installCalls = [];
    static availability = 'available';
    static installResult = true;
    static installResolver = null;
    constructor() { FakeLocalSpeechRecognition.instances.push(this); }
    start() { this.started = true; }
    stop() { this.stopped = true; }
    static available(options) {
      FakeLocalSpeechRecognition.availableCalls.push(options);
      return Promise.resolve(FakeLocalSpeechRecognition.availability);
    }
    static install(options) {
      FakeLocalSpeechRecognition.installCalls.push(options);
      if (FakeLocalSpeechRecognition.installResolver)
        return new Promise(resolve => { FakeLocalSpeechRecognition.installResolver = resolve; });
      return Promise.resolve(FakeLocalSpeechRecognition.installResult);
    }
  }
  FakeLocalSpeechRecognition.prototype.processLocally = false;
  const makeController = (statusSink = () => {}) => new PhysicalBoardController({
    frame: { contentWindow: {} }, getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
    onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }),
    setStatus: () => {}, setVoiceStatus: statusSink, getPlayer: () => 'human', getPhysicalColor: () => 'B',
  });
  const flush = () => new Promise(resolve => setImmediate(resolve));
  globalThis.window = { SpeechRecognition: FakeLocalSpeechRecognition, navigator: { userAgent: 'Mozilla/5.0 Firefox/160.0' } };
  try {
    FakeLocalSpeechRecognition.instances = [];
    FakeLocalSpeechRecognition.availableCalls = [];
    FakeLocalSpeechRecognition.installCalls = [];
    FakeLocalSpeechRecognition.availability = 'available';
    const statuses = [];
    const controller = makeController(message => statuses.push(message));
    assert.equal(controller.startListening(), true, 'local availability check is accepted');
    assert.equal(controller.voiceSetupPending, true);
    await flush();
    assert.deepEqual(FakeLocalSpeechRecognition.availableCalls[0], {
      langs: ['en-US'], processLocally: true, quality: 'command',
    });
    assert.equal(controller.localSpeechPackInstalled, true);
    assert.equal(controller.listening, false, 'availability check waits for a fresh Start voice click');
    assert.match(statuses.at(-1), /Click Start local listening/);
    assert.equal(controller.startListening(), true, 'fresh click starts local recognition');
    const recognition = FakeLocalSpeechRecognition.instances.at(-1);
    assert.equal(recognition.processLocally, true);
    assert.equal(recognition.started, true);
    assert.equal(controller.listening, true);
    recognition.onerror({ error: 'service-not-allowed' });
    assert.equal(controller.listening, false);
    assert.match(statuses.at(-1), /browser.*speech-recognition settings/i,
      'browser-neutral local-recognition diagnostics remain visible after the recognizer stops');
    assert.doesNotMatch(statuses.join(' '), /Firefox/, 'local-recognition diagnostics do not expose a browser-specific hard-coded label');
    controller.startListening();
    const missingPackRecognition = FakeLocalSpeechRecognition.instances.at(-1);
    missingPackRecognition.onerror({ error: 'language-not-supported' });
    assert.equal(controller.listening, false, 'a missing local pack stops rather than entering an automatic restart loop');
    assert.equal(controller.localSpeechInstallReady, true);
    assert.match(statuses.at(-1), /Install offline speech model/);
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

// A missing English pack requires a second, direct click for install(), then
// a third click for microphone recognition after model installation completes.
{
  const oldWindow = globalThis.window;
  class FakeLocalSpeechRecognition {
    static instances = [];
    static availableCalls = [];
    static installCalls = [];
    static installResolve = null;
    constructor() { FakeLocalSpeechRecognition.instances.push(this); }
    start() { this.started = true; }
    stop() { this.stopped = true; }
    static available(options) {
      FakeLocalSpeechRecognition.availableCalls.push(options);
      return Promise.resolve('downloadable');
    }
    static install(options) {
      FakeLocalSpeechRecognition.installCalls.push(options);
      if (options.processLocally !== true) return Promise.resolve(false);
      return new Promise(resolve => { FakeLocalSpeechRecognition.installResolve = resolve; });
    }
  }
  FakeLocalSpeechRecognition.prototype.processLocally = false;
  const statuses = [];
  const controller = new PhysicalBoardController({
    frame: { contentWindow: {} }, getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
    onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
    setVoiceStatus: message => statuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
  });
  const flush = () => new Promise(resolve => setImmediate(resolve));
  globalThis.window = { SpeechRecognition: FakeLocalSpeechRecognition, navigator: { userAgent: 'Mozilla/5.0 Firefox/160.0' } };
  try {
    controller.startListening();
    await flush();
    assert.equal(controller.localSpeechInstallReady, true);
    assert.equal(FakeLocalSpeechRecognition.installCalls.length, 0, 'checking availability does not start the download');
    assert.match(statuses.at(-1), /Click Install offline speech model to download it/);
    assert.doesNotMatch(statuses.at(-1), /permission prompt/);

    controller.startListening();
    assert.equal(FakeLocalSpeechRecognition.installCalls.length, 1, 'install() runs synchronously during the second click');
    assert.deepEqual(FakeLocalSpeechRecognition.installCalls[0], { langs: ['en-US'], processLocally: true, quality: 'command' },
      'the local-only install path requests the English command model with processLocally:true');
    assert.equal(controller.localSpeechInstallInProgress, true);
    FakeLocalSpeechRecognition.installResolve(true);
    await flush();
    assert.equal(controller.localSpeechPackInstalled, true);
    assert.equal(controller.localSpeechInstallInProgress, false);
    assert.equal(controller.listening, false, 'download completion does not try to start the microphone without a fresh gesture');
    assert.match(statuses.at(-1), /installed.*Click Start local listening/);

    controller.startListening();
    assert.equal(FakeLocalSpeechRecognition.instances.at(-1).processLocally, true);
    assert.equal(FakeLocalSpeechRecognition.instances.at(-1).started, true);
    controller.stopListening();
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

// An unsupported/blocked local pack fails closed; the legacy service is
// offered as a separate explicit user action, never as an automatic fallback.
{
  const oldWindow = globalThis.window;
  class FakeLocalSpeechRecognition {
    static instances = [];
    constructor() { FakeLocalSpeechRecognition.instances.push(this); }
    start() { this.started = true; }
    stop() { this.stopped = true; }
    static available() { return Promise.resolve('unavailable'); }
    static install() { throw new Error('must not install unavailable language'); }
  }
  FakeLocalSpeechRecognition.prototype.processLocally = false;
  const statuses = [];
  globalThis.window = { SpeechRecognition: FakeLocalSpeechRecognition };
  try {
    const controller = new PhysicalBoardController({
      frame: { contentWindow: {} }, getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
      onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
      setVoiceStatus: message => statuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
    });
    controller.startListening();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(controller.listening, false);
    assert.equal(FakeLocalSpeechRecognition.instances.at(-1).started, undefined);
    assert.match(statuses.at(-1), /Use browser speech below/);
    assert.doesNotMatch(statuses.at(-1), /started automatically/);
    assert.doesNotMatch(statuses.join(' '), /Firefox/, 'on-device diagnostics are browser-neutral');
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}


// A Firefox local-model install may never settle. The app must
// release its disabled state, explain that a separate prompt may not appear,
// and offer an explicit (potentially network-based) compatibility choice.
{
  const oldWindow = globalThis.window;
  class FakeHangingSpeechRecognition {
    static available() { return Promise.resolve('downloadable'); }
    static installCalls = [];
    static install() {
      FakeHangingSpeechRecognition.installCalls.push([...arguments]);
      return new Promise(() => {}); // Reproduces a browser install Promise that never settles.
    }
    constructor() { this.processLocally = false; }
    start() { this.started = true; }
    stop() { this.stopped = true; }
  }
  const statuses = [];
  globalThis.window = {
    SpeechRecognition: FakeHangingSpeechRecognition,
    navigator: { userAgent: 'Mozilla/5.0 Firefox/160.0' },
  };
  const controller = new PhysicalBoardController({
    frame: { contentWindow: {} }, getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
    onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
    setVoiceStatus: message => statuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
    speechAvailabilityTimeoutMs: 120, speechInstallTimeoutMs: 120,
  });
  try {
    controller.startListening();
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(controller.localSpeechInstallReady, true);
    controller.startListening();
    assert.equal(controller.localSpeechInstallInProgress, true);
    await new Promise(resolve => setTimeout(resolve, 160));
    assert.equal(controller.localSpeechInstallInProgress, false, 'a hanging install cannot leave Preparing voice disabled forever');
    assert.equal(controller.localSpeechInstallReady, true, 'offline install can be retried');
    assert.equal(controller.localSpeechInstallTimedOut, true);
    assert.equal(controller.browserSpeechFallbackAvailable, true, 'explicit browser-speech compatibility control appears after timeout');
    assert.match(statuses.at(-1), /Firefox has not completed the model download/i);

    assert.equal(controller.startBrowserSpeechFallback(), true, 'fallback requires an explicit method call/button click');
    const recognition = controller.recognition;
    assert.equal(recognition.processLocally, false, 'fallback leaves the browser default unchanged when it is already false');
    assert.equal(recognition.started, true);
    assert.match(statuses.at(-1), /online recognition may send audio/i, 'privacy consequence is clearly disclosed after activation');
    controller.stopListening();
  } finally {
    controller.stopListening();
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

// Availability can hang too; its own timeout restores both retry and fallback
// controls rather than leaving the button stuck on Preparing voice.
{
  const oldWindow = globalThis.window;
  class FakeHangingAvailability {
    static available() { return new Promise(() => {}); }
    static install() { throw new Error('install must not run when availability has not returned'); }
    constructor() { this.processLocally = false; }
    start() { this.started = true; }
    stop() {}
  }
  const statuses = [];
  globalThis.window = { SpeechRecognition: FakeHangingAvailability, navigator: { userAgent: 'Firefox/160.0' } };
  const controller = new PhysicalBoardController({
    frame: { contentWindow: {} }, getCurrent: () => ({ boardSize: 9, board: empty(9), nextColor: 'B' }),
    onMove: () => ({ id: 'move' }), onPass: () => ({ id: 'pass' }), setStatus: () => {},
    setVoiceStatus: message => statuses.push(message), getPlayer: () => 'human', getPhysicalColor: () => 'B',
    speechAvailabilityTimeoutMs: 120, speechInstallTimeoutMs: 120,
  });
  try {
    controller.startListening();
    assert.equal(controller.voiceSetupPending, true);
    await new Promise(resolve => setTimeout(resolve, 160));
    assert.equal(controller.voiceSetupPending, false);
    assert.equal(controller.localSpeechCheckRetryReady, true);
    assert.equal(controller.browserSpeechFallbackAvailable, true);
    assert.match(statuses.at(-1), /did not answer.*offline speech-model check/i);
    controller.stopListening();
  } finally {
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
  }
}

console.log('Voice tests passed (Chromium browser-selected path and v3.0.2 settings; Firefox local-only API, install timeouts and explicit compatibility fallback).');

// Captured stones left from an earlier accepted photo may remain visible in
// later photos. This applies across subsequent moves in Record mode, not just
// to the move that made the capture.
{
  const initial = empty(9);
  initial[4][4] = 'O'; initial[3][4] = 'X'; initial[5][4] = 'X'; initial[4][3] = 'X';
  let current = { id:'root', board:initial, boardSize:9, nextColor:'B', consecutivePasses:0, koBanSignature:null };
  let snapshotBoard = initial.map(row => [...row]);
  const bridge = {
    getSnapshot: () => ({ boardSize:9, board:snapshotBoard.map(row => [...row]), uncertain:[] }),
    setPhysicalSession:()=>true, cameraReady:()=>true, triggerCapture:()=>true, stopCamera:()=>true,
  };
  const controller = new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:(color,move)=>{
      const result=applyGoMove(current.board,color,move,current.koBanSignature);
      current={id:`${current.id}-next`,board:result.board,boardSize:9,nextColor:color==='B'?'W':'B',consecutivePasses:0,koBanSignature:result.koBanSignature};
      return {id:current.id,board:current.board};
    },
    onPass:()=>({id:'pass'}),setStatus:()=>{},setVoiceStatus:()=>{},getPlayer:()=> 'human',getPhysicalColor:()=> 'B',
  });
  controller.speak = async () => {};
  controller.begin('record');
  // Black captures White, but White's physical stone is not removed yet.
  snapshotBoard=initial.map(row=>[...row]); snapshotBoard[4][5]='X';
  controller.capture(); controller.snapshotReady();
  const first=controller.validate();
  assert.equal(first.captures,1);
  assert.equal(first.residue,true);
  assert.equal(controller.lastPhysicalBoard[4][4],'O');
  // White now plays elsewhere while the previously captured White stone is
  // still visible. That known residue must not block the next legal ply.
  const white=applyGoMove(current.board,'W',[0,0],current.koBanSignature);
  snapshotBoard=white.board.map(row=>[...row]); snapshotBoard[4][4]='O';
  controller.capture(); controller.snapshotReady();
  const second=controller.inspectSnapshot();
  assert.equal(second.kind,'match');
  assert.deepEqual(second.candidate.move,[0,0]);
  assert.equal(second.candidate.residue,true);
  controller.validate();
  assert.equal(current.board[0][0],'O');
  assert.deepEqual(controller.lastPhysicalBoard,snapshotBoard);
  controller.end();
}

// In physical-vs-AI mode an engine capture can also remain on the board when
// the photo is taken after the human reply. The final photo is two plies from
// the previous physical photo, but one legal human ply from the current SGF.
{
  const initial=empty(9);
  initial[4][4]='O'; initial[3][4]='X'; initial[5][4]='X'; initial[4][3]='X';
  let current={id:'root',board:initial,boardSize:9,nextColor:'B',consecutivePasses:0,koBanSignature:null};
  const engine=applyGoMove(initial,'B',[4,5]);
  assert.equal(engine.captures,1);
  const aiNode={id:'ai-capture',board:engine.board,color:'B',move:[4,5],pass:false};
  const human=applyGoMove(engine.board,'W',[0,0],engine.koBanSignature);
  const finalPhoto=human.board.map(row=>[...row]);
  finalPhoto[4][4]='O'; // engine-captured White stone remains physically present
  let snapshotBoard=initial.map(row=>[...row]),committed=null;
  const bridge={
    getSnapshot:()=>({boardSize:9,board:snapshotBoard.map(row=>[...row]),uncertain:[]}),
    setPhysicalSession:()=>true,cameraReady:()=>true,triggerCapture:()=>true,stopCamera:()=>true,
  };
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:(color,move)=>{
      const result=applyGoMove(current.board,color,move,current.koBanSignature);
      current={id:'human-after-ai-capture',board:result.board,boardSize:9,nextColor:'B',consecutivePasses:0,koBanSignature:result.koBanSignature};
      committed={color,move};return {id:current.id,board:current.board};
    },
    onPass:()=>null,setStatus:()=>{},setVoiceStatus:()=>{},
    getPlayer:color=>color==='B'?'katago-b6c96':'human',getPhysicalColor:()=> 'W',
  });
  controller.speak = async () => {};
  controller.begin('play');
  controller.playFragments=async()=>{controller.lastAudioWorked=true;};
  // Initial photo baseline is the pre-engine position; the main SGF then
  // advances to the AI node before its announcement.
  current={id:aiNode.id,board:engine.board,boardSize:9,nextColor:'W',color:'B',move:[4,5],pass:false,source:'KataGo B6/C96',consecutivePasses:0,koBanSignature:engine.koBanSignature};
  await controller.announceEngineMove(aiNode,'KataGo');
  // Even with the previously captured White stone still on the board, a photo
  // containing only the engine capture/placement is recognized as premature.
  snapshotBoard=engine.board.map(row=>[...row]); snapshotBoard[4][4]='O';
  controller.capture();controller.snapshotReady();
  const engineOnly=controller.inspectSnapshot();
  assert.equal(engineOnly.kind,'engine-only');
  assert.match(engineOnly.error.message,/no human reply yet/i);
  controller.discardPendingSnapshot({keepEnginePlacement:true});

  snapshotBoard=finalPhoto;
  controller.capture();controller.snapshotReady();
  const assessment=controller.inspectSnapshot();
  assert.equal(assessment.kind,'match');
  assert.deepEqual(assessment.candidate.move,[0,0]);
  assert.equal(assessment.candidate.captures,0);
  assert.equal(assessment.candidate.residue,true);
  assert.deepEqual(physicalBoardDifferences(initial,finalPhoto),[[0,0],[4,5]]);
  const accepted=controller.validate();
  assert.equal(accepted.coordinate,'A9');
  assert.deepEqual(committed,{color:'W',move:[0,0]});
  controller.end();
}

// An engine pass is already in the SGF and requires no stone placement/photo.
// The unchanged physical board is therefore an engine-pass waiting state,
// not a failed instruction to place an AI stone.
{
  const board=empty(9);
  const current={id:'ai-pass',board,boardSize:9,nextColor:'W',color:'B',move:null,pass:true,source:'KataGo B6/C96',consecutivePasses:1,koBanSignature:null};
  const bridge={getSnapshot:()=>({boardSize:9,board:board.map(row=>[...row]),uncertain:[]}),setPhysicalSession:()=>true,cameraReady:()=>true,triggerCapture:()=>true,stopCamera:()=>true};
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:()=>null,onPass:()=>({id:'pass'}),setStatus:()=>{},setVoiceStatus:()=>{},
    getPlayer:color=>color==='B'?'katago-b6c96':'human',getPhysicalColor:()=> 'W',
  });
  controller.begin('play');
  controller.playFragments=async()=>{controller.lastAudioWorked=true;};
  await controller.announceEngineMove({id:'ai-pass',board,color:'B',move:null,pass:true},'KataGo');
  controller.capture();controller.snapshotReady();
  let assessment=controller.inspectSnapshot();
  assert.equal(assessment.kind,'engine-only');
  assert.equal(assessment.comparison.enginePass,true);
  assert.match(assessment.error.message,/engine passed.*play your physical move or use Pass/i);
  controller.discardPendingSnapshot({keepEnginePlacement:true});
  // If the announcement callback is delayed/missed, infer the pass from the
  // authoritative SGF node and keep the same no-stone-placement instruction.
  controller.pendingEnginePlacement=null;
  controller.capture();controller.snapshotReady();
  assessment=controller.inspectSnapshot();
  assert.equal(assessment.kind,'engine-only');
  assert.equal(assessment.comparison.enginePass,true);
  assert.equal(assessment.comparison.expectedLegalPlies,1);
  assert.equal(assessment.comparison.physicalPliesSincePhoto,1);
  assert.match(assessment.error.message,/engine passed.*play your physical move or use Pass/i);
  controller.end();
}


// Only a genuine zero-candidate/unchanged sequence result may trigger a
// fallback. Ambiguous legal matches deliberately stay on manual correction.
{
  assert.equal(isLegacyFallbackSequenceMismatch(new Error('No legal single-move transition matches the photograph.')), true);
  assert.equal(isLegacyFallbackSequenceMismatch(new Error('The recognized position is unchanged.')), true);
  assert.equal(isLegacyFallbackSequenceMismatch(new Error('More than one legal move matches this photograph; the application will not guess.')), false);
  assert.equal(isLegacyFallbackSequenceMismatch(new Error('Detected board is 13×13; the active SGF is 9×9.')), false);
  assert.equal(isLegacyFallbackSequenceMismatch(new Error('The AI move cannot be verified.')), false);
}

// The optional original Go Board Fellow detector is only a fallback after at
// least one accepted physical turn. Its board is scored against the same legal
// SGF one-ply reference; an exact fallback remains a user-confirmed review.
{
  const initial = empty(9);
  let current = { id:'root', board:initial, boardSize:9, nextColor:'B', consecutivePasses:0, koBanSignature:null };
  let snapshotBoard = empty(9), fallbackBoard = empty(9), fallbackCalls = 0, committed = [];
  const bridge = {
    getSnapshot:()=>({boardSize:9,board:snapshotBoard.map(row=>[...row]),uncertain:[]}),
    runLegacyStoneDetectionFallback:()=>{fallbackCalls++;return {boardSize:9,board:fallbackBoard.map(row=>[...row]),uncertain:[],diagnostics:{algorithm:'original-go-board-fellow-lab-kmeans'}};},
    setPhysicalSession:()=>true,cameraReady:()=>true,triggerCapture:()=>true,stopCamera:()=>true,
  };
  const controller = new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:(color,move)=>{
      const result=applyGoMove(current.board,color,move,current.koBanSignature);
      current={id:`move-${committed.length+1}`,board:result.board,boardSize:9,nextColor:color==='B'?'W':'B',consecutivePasses:0,koBanSignature:result.koBanSignature};
      committed.push({color,move});return {id:current.id,board:current.board};
    },
    onPass:()=>({id:'pass'}),setStatus:()=>{},setVoiceStatus:()=>{},getPlayer:()=> 'human',getPhysicalColor:()=> 'B',
  });
  controller.begin('record');
  // First photographed turn: even a broken neural result follows the existing
  // manual-repair path; the original classifier must not run yet.
  snapshotBoard=empty(9);snapshotBoard[8][8]='O';
  fallbackBoard=empty(9);fallbackBoard[0][0]='X';
  controller.capture();controller.snapshotReady();
  const firstMismatch=controller.inspectSnapshot();
  assert.equal(firstMismatch.kind,'mismatch');
  assert.equal(firstMismatch.detectionCandidates,undefined);
  assert.equal(fallbackCalls,0,'fallback is forbidden on the first physical turn');
  controller.setReviewCorrection(fallbackBoard,[]);
  const firstAccepted=controller.validate();
  assert.equal(firstAccepted.coordinate,'A9');
  assert.equal(controller.acceptedPhysicalTurns,1);

  // Second turn: neural output is off by an extra white stone, while the
  // original Lab/k-means candidate is the exact legal continuation.
  const second=applyGoMove(current.board,'W',[0,1],current.koBanSignature);
  fallbackBoard=second.board.map(row=>[...row]);
  snapshotBoard=second.board.map(row=>[...row]);snapshotBoard[8][8]='O';
  controller.capture();controller.snapshotReady();
  const fallbackReview=controller.inspectSnapshot();
  assert.equal(fallbackCalls,1);
  assert.equal(fallbackReview.kind,'mismatch','fallback result is offered for review rather than silently accepted');
  assert.equal(fallbackReview.fallbackReview,true);
  assert.equal(fallbackReview.selectedDetectionId,'original','the lower-distance detector is selected by default');
  assert.equal(fallbackReview.legacyScore.distance,0);
  assert.ok(fallbackReview.neuralScore.distance>0);
  assert.deepEqual(fallbackReview.candidate.move,[0,1]);
  assert.equal(controller.acceptedPhysicalTurns,1,'fallback analysis itself never changes game history');
  const neuralChoice=controller.selectDetectionCandidate('neural');
  assert.equal(neuralChoice.selectedDetectionId,'neural','the user can explicitly compare/select the primary detector');
  assert.ok(neuralChoice.neuralScore.distance>neuralChoice.legacyScore.distance);
  const originalChoice=controller.selectDetectionCandidate('original');
  assert.equal(originalChoice.selectedDetectionId,'original','the user can return to the better-scoring original detector');
  assert.deepEqual(originalChoice.candidate.move,[0,1]);
  const secondAccepted=controller.validate();
  assert.equal(secondAccepted.coordinate,'B9');
  assert.equal(controller.acceptedPhysicalTurns,2);
  assert.deepEqual(committed,[{color:'B',move:[0,0]},{color:'W',move:[0,1]}]);
  controller.end();
}


// An unchanged primary board is also a sequence mismatch: the neural model
// may simply have missed the newly placed stone, which the fallback recovers.
{
  const initial=empty(9);
  let current={id:'root',board:initial,boardSize:9,nextColor:'B',consecutivePasses:0,koBanSignature:null};
  let snapshotBoard=empty(9),fallbackBoard=empty(9),fallbackCalls=0;
  const bridge={
    getSnapshot:()=>({boardSize:9,board:snapshotBoard.map(row=>[...row]),uncertain:[]}),
    runLegacyStoneDetectionFallback:()=>{fallbackCalls++;return {boardSize:9,board:fallbackBoard.map(row=>[...row]),uncertain:[]};},
    setPhysicalSession:()=>true,cameraReady:()=>true,triggerCapture:()=>true,stopCamera:()=>true,
  };
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:(color,move)=>{
      const result=applyGoMove(current.board,color,move,current.koBanSignature);
      current={id:'accepted',board:result.board,boardSize:9,nextColor:color==='B'?'W':'B',consecutivePasses:0,koBanSignature:result.koBanSignature};
      return {id:current.id,board:current.board};
    },
    onPass:()=>({id:'pass'}),setStatus:()=>{},setVoiceStatus:()=>{},getPlayer:()=> 'human',getPhysicalColor:()=> 'B',
  });
  controller.begin('record');
  snapshotBoard=empty(9);snapshotBoard[0][0]='X';
  controller.capture();controller.snapshotReady();controller.validate();
  const legalNext=applyGoMove(current.board,'W',[0,1],current.koBanSignature).board;
  snapshotBoard=current.board.map(row=>[...row]);fallbackBoard=legalNext.map(row=>[...row]);
  controller.capture();controller.snapshotReady();
  const review=controller.inspectSnapshot();
  assert.equal(fallbackCalls,1,'an unchanged primary result must trigger the later-turn fallback');
  assert.equal(review.fallbackReview,true);
  assert.equal(review.selectedDetectionId,'original');
  assert.equal(review.neuralScore.distance,1);
  assert.equal(review.legacyScore.distance,0);
  assert.equal(controller.validate().coordinate,'B9');
  controller.end();
}

// A failure inside the legacy detector must not block the pre-existing manual
// correction path or mutate the SGF/reference position.
{
  const initial=empty(9);
  let current={id:'root',board:initial,boardSize:9,nextColor:'B',consecutivePasses:0,koBanSignature:null};
  let snapshotBoard=empty(9),fallbackCalls=0;
  const bridge={
    getSnapshot:()=>({boardSize:9,board:snapshotBoard.map(row=>[...row]),uncertain:[]}),
    runLegacyStoneDetectionFallback:()=>{fallbackCalls++;throw new Error('synthetic k-means failure');},
    setPhysicalSession:()=>true,cameraReady:()=>true,triggerCapture:()=>true,stopCamera:()=>true,
  };
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:(color,move)=>{
      const result=applyGoMove(current.board,color,move,current.koBanSignature);
      current={id:'accepted',board:result.board,boardSize:9,nextColor:color==='B'?'W':'B',consecutivePasses:0,koBanSignature:result.koBanSignature};
      return {id:current.id,board:current.board};
    },
    onPass:()=>({id:'pass'}),setStatus:()=>{},setVoiceStatus:()=>{},getPlayer:()=> 'human',getPhysicalColor:()=> 'B',
  });
  controller.begin('record');
  snapshotBoard=empty(9);snapshotBoard[0][0]='X';
  controller.capture();controller.snapshotReady();controller.validate();
  const legalSecond=applyGoMove(current.board,'W',[0,1],current.koBanSignature).board;
  snapshotBoard=legalSecond.map(row=>[...row]);snapshotBoard[8][8]='O';
  controller.capture();controller.snapshotReady();
  const mismatch=controller.inspectSnapshot();
  assert.equal(fallbackCalls,1);
  assert.equal(mismatch.kind,'mismatch');
  assert.equal(mismatch.fallbackError.message,'synthetic k-means failure');
  controller.setReviewCorrection(legalSecond,[]);
  assert.equal(controller.validate().coordinate,'B9','manual repair still works when fallback throws');
  assert.equal(controller.acceptedPhysicalTurns,2);
  controller.end();
}

// The fallback in physical-vs-AI mode keeps the existing two-physical-ply
// reference while scoring both detections against the post-AI SGF position.
{
  const initial=empty(9);
  let current={id:'root',board:initial,boardSize:9,nextColor:'B',consecutivePasses:0,koBanSignature:null};
  let snapshotBoard=empty(9),fallbackBoard=empty(9),fallbackCalls=0;
  const bridge={
    getSnapshot:()=>({boardSize:9,board:snapshotBoard.map(row=>[...row]),uncertain:[]}),
    runLegacyStoneDetectionFallback:()=>{fallbackCalls++;return {boardSize:9,board:fallbackBoard.map(row=>[...row]),uncertain:[]};},
    setPhysicalSession:()=>true,cameraReady:()=>true,triggerCapture:()=>true,stopCamera:()=>true,
  };
  const controller=new PhysicalBoardController({
    frame:{contentWindow:{GoBoardFellowPhotoBridge:bridge}},
    getCurrent:()=>({...current,board:current.board.map(row=>[...row])}),
    onMove:(color,move)=>{
      const result=applyGoMove(current.board,color,move,current.koBanSignature);
      current={id:`${color}-${move}`,board:result.board,boardSize:9,nextColor:color==='B'?'W':'B',color,move,source:color==='B'?'KataGo':'Physical board',pass:false,consecutivePasses:0,koBanSignature:result.koBanSignature};
      return {id:current.id,board:current.board};
    },
    onPass:()=>({id:'pass'}),setStatus:()=>{},setVoiceStatus:()=>{},
    getPlayer:color=>color==='B'?'katago-b6c96':'human',getPhysicalColor:()=> 'W',
  });
  controller.begin('play');
  controller.playFragments=async()=>{controller.lastAudioWorked=true;};
  // First AI move + first physical reply. The first human turn must not use fallback.
  const aiOne=applyGoMove(current.board,'B',[0,0],current.koBanSignature);
  current={id:'ai-1',board:aiOne.board,boardSize:9,nextColor:'W',color:'B',move:[0,0],source:'KataGo',pass:false,consecutivePasses:0,koBanSignature:aiOne.koBanSignature};
  await controller.announceEngineMove({id:'ai-1',...current},'KataGo');
  const humanOne=applyGoMove(current.board,'W',[0,1],current.koBanSignature);
  snapshotBoard=humanOne.board.map(row=>[...row]);fallbackBoard=humanOne.board.map(row=>[...row]);
  controller.capture();controller.snapshotReady();
  assert.equal(controller.inspectSnapshot().kind,'match');
  assert.equal(fallbackCalls,0,'first human turn in physical-vs-AI does not invoke fallback');
  controller.validate();
  assert.equal(controller.acceptedPhysicalTurns,1);

  // Second AI move then second physical reply. This is two physical placements
  // since the previous photo, but exactly one move beyond the current SGF node.
  const aiTwo=applyGoMove(current.board,'B',[1,0],current.koBanSignature);
  current={id:'ai-2',board:aiTwo.board,boardSize:9,nextColor:'W',color:'B',move:[1,0],source:'KataGo',pass:false,consecutivePasses:0,koBanSignature:aiTwo.koBanSignature};
  await controller.announceEngineMove({id:'ai-2',...current},'KataGo');
  const humanTwo=applyGoMove(current.board,'W',[1,1],current.koBanSignature);
  fallbackBoard=humanTwo.board.map(row=>[...row]);
  snapshotBoard=humanTwo.board.map(row=>[...row]);snapshotBoard[8][8]='X';
  controller.capture();controller.snapshotReady();
  const compared=controller.inspectSnapshot();
  assert.equal(fallbackCalls,1);
  assert.equal(compared.fallbackReview,true);
  assert.equal(compared.comparison.kind,'after-ai-move');
  assert.equal(compared.comparison.physicalPliesSincePhoto,2);
  assert.equal(compared.comparison.engineSequenceVerified,true);
  assert.equal(compared.legacyScore.distance,0);
  assert.deepEqual(compared.candidate.move,[1,1]);
  controller.validate();
  controller.end();
}

// Lower distance means fewer differing intersections from the closest legal
// next-position, and exact capture residue remains an allowed discrepancy.
{
  const board=empty(9), current={board,nextColor:'B',koBanSignature:null,consecutivePasses:0};
  const legal=applyGoMove(board,'B',[2,3]).board;
  const noisy=legal.map(row=>[...row]);noisy[8][8]='O';
  assert.equal(scorePhysicalDetection(current,legal).distance,0);
  assert.ok(scorePhysicalDetection(current,noisy).distance>0);
}
