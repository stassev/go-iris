#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Real Chromium integration test for photo import and the complete Play flow.

A disposable copy of the real project is served by tools/serve_play_site.py.
Only KataGo's native Worker is deterministic/faked; the production UI, model
cache, HTTP headers, photo iframe bridge, SGF/game-tree and interaction logic
are exercised in Chromium.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
HUMAN_SHA = "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"
B10_SHA = "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4"

WORKER = """load-human human-policy kgeSetHumanSLSearch kgeSetWantOwnership;
policySymmetrySamples: 2; req.owner ? oPtr : 0;
owner: req.owner ? M.HEAPF32.slice;
ownership: nOwn > 0 ? M.HEAPF32.slice;
pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl;
new URL('kataeval-mt.js', self.location.href).href"""
MODULE = 'Module["pthreadMainScriptUrlOrBlob"]||_scriptName'
WASM = b"\x00asm\x01\x00\x00\x00fake-test-wasm"

INIT_SCRIPT = r"""(() => {
  const NativeWorker = window.Worker;
  window.__gbfFakeEngineMessages = [];
  let fakeSearchMoveCounter = 0, fakeHumanPolicyCounter = 0;
  try { Object.defineProperty(window, 'crossOriginIsolated', { configurable: true, value: true }); } catch {}
  const nativeFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const url = new URL(typeof input === 'string' || input instanceof URL ? input : input.url, document.baseURI);
    const responses = {
      'engine-assets.json': JSON.stringify({
        engine:'KataGo WebGPU', threadedSearch:true, modelId:'g170e-b10c128-s1141046784-d204142634',
        rulesApiVersion:'japanese-chinese-aga-v2', humanSLSearchApiVersion:'dual-evaluator-human-search-v3-restorable',
        humanSLPolicySymmetrySamples:2, humanSLDefaultMode:'raw-policy-t1', ownershipApiVersion:'tree-direct-nn-v2',
        pthreadPoolSize:14, searchThreadsMax:8, threadPoolBudget:{minimumRequiredWorkers:12,poolSize:14},
        pthreadWorkerBootstrap:'module-url-v1', modelFormat:'katago-text-gzip', worker:'kata-worker.js',
        module:'kataeval-mt.js', wasm:'kataeval-mt.wasm', model:'model-b10c128.txt.gz',
        humanModel:'b18c384nbt-humanv0.bin.gz', humanModelBytes:99066230, humanModelId:'b18c384nbt-humanv0',
        sha256:{worker:'__WORKER_SHA__',module:'__MODULE_SHA__',wasm:'__WASM_SHA__',model:'__B10_SHA__',humanModel:'__HUMAN_SHA__'}
      }),
      'kata-worker.js': __WORKER_TEXT__,
      'kataeval-mt.js': __MODULE_TEXT__,
      'kataeval-mt.wasm': '__WASM_BASE64__',
      'model-b10c128.txt.gz': 'test-model',
      'b18c384nbt-humanv0.bin.gz': 'test-human',
    };
    const name = url.pathname.split('/').pop();
    if (Object.prototype.hasOwnProperty.call(responses, name)) {
      const value = responses[name];
      if (name === 'kataeval-mt.wasm') {
        const raw = atob(value); const bytes = Uint8Array.from(raw, c => c.charCodeAt(0));
        return new Response(bytes, {status:200, headers:{'Content-Type':'application/wasm'}});
      }
      return new Response(value, {status:200, headers:{'Content-Type':name.endsWith('.json')?'application/json':'application/octet-stream'}});
    }
    return nativeFetch(input, init);
  };
  class FakeKataWorker {
    constructor(url, options) { this.url = String(url); this.options = options; this.terminated = false; }
    postMessage(message) {
      window.__gbfFakeEngineMessages.push({ ...message });
      let response = {};
      const n = Number(message.boardSize || 9);
      if (message.type === 'init') response = { backend: 'CPU (Eigen)', version: 8 };
      else if (message.type === 'load-human') response = { modelId: 'b18c384nbt-humanv0' };
      else if (message.type === 'search') {
        const best = Math.min(n*n-1, 40 + fakeSearchMoveCounter++);
        response = {
        best, nv: Math.max(1, Number(message.visits || 64)), wr: 0.55, score: 1.25,
        cand: [{ loc: best, visits: Math.max(1, Number(message.visits || 64)), wr: 0.55, scoreLead: 1.25, prior: 0.2, lcb: 0.1, stdev: 0.2 }],
        pv: [], ownership: message.wantOwnership ? new Float32Array(n*n).fill(0.25) : undefined,
        };
      }
      else if (message.type === 'human-policy') {
        const policy = new Float32Array(n*n + 1);
        const pick = Math.min(n*n-2, 50 + fakeHumanPolicyCounter++ * 2);
        policy[pick] = 0.75; policy[pick+1] = 0.25;
        response = { policy, profile: message.profile, policyQueries: 1, policySymmetrySamples: 2, policyEvaluations: 2 };
      }
      else if (message.type === 'eval') response = { owner: new Float32Array(n*n).fill(0.25) };
      else if (message.type === 'stop' || message.type === 'strength') response = {};
      else throw new Error('Unexpected test worker request: ' + message.type);
      const deliver = () => { if (!this.terminated) this.onmessage?.({ data: { id: message.id, ok: true, ...response } }); };
      const delay = message.type === 'search' ? Number(window.__gbfFakeEngineDelayMs || 0) : 0;
      if (delay > 0) setTimeout(deliver, delay); else queueMicrotask(deliver);
    }
    terminate() { this.terminated = true; }
  }
  window.Worker = class extends NativeWorker {
    constructor(url, options) {
      const path = new URL(String(url), location.href).pathname;
      if (path.endsWith('/site-play/engine/kata-worker.js') || path.endsWith('/engine/kata-worker.js'))
        return new FakeKataWorker(url, options);
      super(url, options);
    }
  };
})();"""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_temp_project(tmp: Path) -> Path:
    project = tmp / "project"
    import shutil
    shutil.copytree(ROOT / "site-play", project / "site-play", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "site-browser", project / "site-browser", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "tools", project / "tools", ignore=shutil.ignore_patterns("__pycache__", ".venv", "build-logs"))
    engine = project / "site-play" / "engine"
    engine.mkdir(parents=True, exist_ok=True)
    (engine / "kata-worker.js").write_text(WORKER)
    (engine / "kataeval-mt.js").write_text(MODULE)
    (engine / "kataeval-mt.wasm").write_bytes(WASM)
    (engine / "model-b10c128.txt.gz").write_bytes(b"fake-model-payload")
    (engine / "b18c384nbt-humanv0.bin.gz").write_bytes(b"fake-human-payload")
    manifest = {
        "engine": "KataGo WebGPU", "threadedSearch": True,
        "modelId": "g170e-b10c128-s1141046784-d204142634",
        "rulesApiVersion": "japanese-chinese-aga-v2",
        "humanSLSearchApiVersion": "dual-evaluator-human-search-v3-restorable",
        "humanSLPolicySymmetrySamples": 2, "humanSLDefaultMode": "raw-policy-t1",
        "ownershipApiVersion": "tree-direct-nn-v2",
        "pthreadPoolSize": 14, "searchThreadsMax": 8,
        "threadPoolBudget": {"minimumRequiredWorkers": 12, "poolSize": 14},
        "pthreadWorkerBootstrap": "module-url-v1", "modelFormat": "katago-text-gzip",
        "worker": "kata-worker.js", "module": "kataeval-mt.js", "wasm": "kataeval-mt.wasm",
        "model": "model-b10c128.txt.gz", "humanModel": "b18c384nbt-humanv0.bin.gz",
        "humanModelBytes": 99066230, "humanModelId": "b18c384nbt-humanv0",
        "sha256": {"worker": sha(WORKER.encode()), "module": sha(MODULE.encode()),
                   "wasm": sha(WASM), "model": B10_SHA, "humanModel": HUMAN_SHA},
    }
    (engine / "engine-assets.json").write_text(json.dumps(manifest))
    return project


def seed_model_cache(page) -> None:
    page.evaluate("""async () => {
      const c = await caches.open('gobf-play-models-v1');
      const base = new URL('./__model-cache__/', document.baseURI);
      const entries = [
        ['weights/b6c96.gz', 'fake-b6'],
        ['weights/b10c128.gz', 'fake-b10'],
        ['weights/humanSL.gz', 'fake-human'],
        ['active.json', JSON.stringify({standardModelId:'b6c96'})],
      ];
      for (const [name, value] of entries)
        await c.put(new URL(name, base), new Response(value, {headers:{'Content-Type':'application/octet-stream'}}));
    }""")


def initial_photo_board():
    board = [["." for _ in range(9)] for _ in range(9)]
    board[0][0] = "X"; board[8][8] = "O"
    return board


def install_photo_bridge(page, button: str = "#importPhoto", *, camera_ready: bool = True, send_ready: bool = True) -> None:
    page.locator(button).click()
    frame = page.frame_locator("#photoFrame")
    frame.locator("body").wait_for()
    # Moving an iframe between DOM parents can reload it and reset its camera
    # stream/calibration. The unified physical workflow must only toggle the
    # permanent host's presentation classes, never reparent the frame.
    page.evaluate("""() => {
      window.__gbfPhotoFrameReloads = 0;
      document.querySelector("#photoFrame").addEventListener("load", () => window.__gbfPhotoFrameReloads++);
    }""")
    frame.locator("body").evaluate("""body => {
      window.__gbfPhotoSnapshot = {boardSize:9, board:Array.from({length:9}, () => Array(9).fill('.')), uncertain:[]};
      window.__gbfFakeCameraReady = __CAMERA_READY__;
      window.__gbfPhotoSnapshot.board[0][0] = 'X'; window.__gbfPhotoSnapshot.board[8][8] = 'O';
      const ready = () => window.parent.postMessage({type:'gbf-photo-position-ready'}, window.location.origin);
      window.GoBoardFellowPhotoBridge = {
        getSnapshot() { return {boardSize:9, board:window.__gbfPhotoSnapshot.board.map(row => [...row]), uncertain:[...(window.__gbfPhotoSnapshot.uncertain || [])]}; },
        getReviewData() {
          const snapshot = this.getSnapshot();
          const pixel = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScL/rwAAAABJRU5ErkJggg==";
          return { ...snapshot, photoDataUrl:pixel, rectifiedDataUrl:pixel, gridFirst:54, gridLast:458, workflow:"test" };
        },
        setSnapshot(board, uncertain=[]) { window.__gbfPhotoSnapshot = {boardSize:9, board:board.map(row => [...row]), uncertain}; },
        setPhysicalSession() {}, stopCamera() { window.__gbfFakeCameraReady = false; },
        cameraReady() { return window.__gbfFakeCameraReady; },
        startCamera() { window.__gbfFakeCameraReady = true; window.parent.postMessage({type:'gbf-camera-ready'}, window.location.origin); return Promise.resolve(true); },
        triggerCapture() { if (!window.__gbfFakeCameraReady) throw new Error('Camera not active'); queueMicrotask(ready); }, redrawRegion() {},
      };
      if (__SEND_READY__) ready();
    }""".replace("__CAMERA_READY__", "true" if camera_ready else "false")
       .replace("__SEND_READY__", "true" if send_ready else "false"))
    if send_ready:
        page.wait_for_function("document.querySelector('#status').textContent.includes('Photo recognition complete')")
    else:
        page.wait_for_function("!!document.querySelector('#photoFrame').contentWindow.GoBoardFellowPhotoBridge")


def capture_physical_board(page, board):
    frame = page.frame_locator("#photoFrame")
    frame.locator("body").evaluate("(body, board) => window.GoBoardFellowPhotoBridge.setSnapshot(board)", board)
    page.locator("#physicalCapture").click()


def click_physical_compare_intersection(page, row: int, col: int, clicks: int = 1) -> None:
    canvas = page.locator("#physicalCompareCanvas")
    position = canvas.evaluate("""(element, rc) => {
      const rect = element.getBoundingClientRect(), first = 44, last = 468, n = 9;
      const pitch = (last-first)/(n-1), x = first + rc[1]*pitch, y = first + rc[0]*pitch;
      return {x:(x/element.width)*rect.width, y:(y/element.height)*rect.height};
    }""", [row, col])
    for _ in range(clicks):
        canvas.click(position=position)


def complete_photo_import(page, *, user_color: str, first: str, opponent: str = "ai", ai_start: str = "auto") -> None:
    install_photo_bridge(page)
    page.locator("#physicalColor").select_option(user_color)
    page.locator("#photoFirstToMove").select_option(first)
    page.locator("#photoOpponent").select_option(opponent)
    if opponent == "human":
        expect(page.locator("#photoAiStart")).to_be_disabled()
    else:
        expect(page.locator("#photoAiStart")).to_be_enabled()
        page.locator("#photoAiStart").select_option(ai_start)
    expect(page.locator("#photoDone")).to_be_enabled()
    page.locator("#photoDone").click()
    expect(page.locator("#photoWorkflowPanel")).to_be_hidden()


def play_board_intersection(page, row: int, col: int) -> None:
    board = page.locator("#board")
    board.scroll_into_view_if_needed()
    xy = board.evaluate("""(canvas, rc) => {
      const r=canvas.getBoundingClientRect(), n=9, pad=0.055, step=(1-2*pad)/(n-1);
      return {x:r.left+(pad+rc.col*step)*r.width, y:r.top+(pad+rc.row*step)*r.height};
    }""", {"row": row, "col": col})
    page.mouse.click(xy["x"], xy["y"])


def pause_if_running(page) -> None:
    button = page.locator("#autoPlay")
    if button.is_enabled() and button.inner_text().strip() == "Pause AI":
        button.click()
        expect(button).to_have_text("Resume AI")


def set_players(page, user_color: str, opponent_value: str) -> None:
    pause_if_running(page)
    if user_color == "B":
        page.locator("#blackPlayer").select_option("human")
        page.locator("#whitePlayer").select_option(opponent_value)
    else:
        page.locator("#blackPlayer").select_option(opponent_value)
        page.locator("#whitePlayer").select_option("human")


def do_ai_matrix(page) -> None:
    # Exercise all 8 AI combinations in the actual dialog and Play app:
    # both user colors × both first-to-play colors × automatic/paused.
    for user_color in ("B", "W"):
        for first in ("B", "W"):
            for ai_start in ("auto", "paused"):
                print(f"[play-e2e] AI case user={user_color}, first={first}, auto={ai_start}", flush=True)
                set_players(page, user_color, "katago-b6c96")
                complete_photo_import(page, user_color=user_color, first=first, opponent="ai", ai_start=ai_start)
                ai_color = "W" if user_color == "B" else "B"
                should_start = first == ai_color and ai_start == "auto"
                if should_start:
                    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'")
                else:
                    expect(page.locator("#moveCounter")).to_have_text("Move 0")
                if ai_start == "paused":
                    expect(page.locator("#autoPlay")).to_have_text("Resume AI")
                else:
                    expect(page.locator("#autoPlay")).to_have_text("Pause AI")
                # If the human owns the opening move, the engine must wait.
                # After the human plays, auto mode replies; paused mode waits
                # until Resume AI is explicitly pressed.
                if first == user_color:
                    play_board_intersection(page, 3, 3)
                    if ai_start == "auto":
                        try:
                            page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 2'", timeout=8000)
                        except Exception:
                            print("[play-e2e] AI reply diagnostic:", page.evaluate("({counter:document.querySelector('#moveCounter')?.textContent,status:document.querySelector('#status')?.textContent,black:document.querySelector('#blackPlayer')?.value,white:document.querySelector('#whitePlayer')?.value,auto:document.querySelector('#autoPlay')?.textContent,disabled:document.querySelector('#autoPlay')?.disabled,moves:window.__gbfFakeEngineMessages})"), flush=True)
                            raise
                    else:
                        expect(page.locator("#moveCounter")).to_have_text("Move 1")
                        page.locator("#autoPlay").click()
                        page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 2'")
                elif ai_start == "paused":
                    page.locator("#autoPlay").click()
                    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'")
                expect(page.locator("#autoPlay")).to_be_enabled()
                expect(page.locator("#blackPlayer")).to_have_value("human" if user_color == "B" else "katago-b6c96")
                expect(page.locator("#whitePlayer")).to_have_value("katago-b6c96" if user_color == "B" else "human")


def do_two_human_matrix(page) -> None:
    # A human opponent disables the AI-start choice and produces two human
    # player assignments for both user colors and both first-to-play colors.
    for user_color in ("B", "W"):
        for first in ("B", "W"):
            set_players(page, user_color, "katago-b6c96")
            complete_photo_import(page, user_color=user_color, first=first, opponent="human")
            expect(page.locator("#blackPlayer")).to_have_value("human")
            expect(page.locator("#whitePlayer")).to_have_value("human")
            expect(page.locator("#autoPlay")).to_be_disabled()
            expect(page.locator("#autoPlay")).to_have_text("No AI player")
            play_board_intersection(page, 2, 2)
            play_board_intersection(page, 2, 3)
            expect(page.locator("#moveCounter")).to_have_text("Move 2")


def do_physical_record_workflow(page) -> None:
    print("[play-e2e] testing physical handoff without relying on a cross-frame readiness message", flush=True)
    install_photo_bridge(page, "#recordPhysical", camera_ready=False, send_ready=False)
    expect(page.locator("#photoDone")).to_be_enabled()
    expect(page.locator("#photoFirstToMove")).to_have_value("B")
    page.locator("#photoDone").click()
    expect(page.locator("#photoWorkflowPanel")).to_be_hidden()
    expect(page.locator("#physicalSessionPanel")).to_be_visible()
    expect(page.locator("#startListening")).to_be_visible()
    expect(page.locator("#physicalStartCamera")).to_be_visible()
    expect(page.locator("#physicalCapture")).to_be_disabled()
    expect(page.locator("#scoringHistoryDialog")).to_be_hidden()
    expect(page.locator("#boardPanel")).to_be_visible()
    expect(page.locator("#sidePanel")).to_be_hidden()
    expect(page.locator(".toolbar")).to_be_hidden()
    page.set_viewport_size({"width":1440,"height":1000})
    page.locator("#distractionToggle").click()
    expect(page.locator("body")).to_have_class(re.compile("distraction-free"))
    physical_fit = page.evaluate("""() => ({
      panelBottom:document.querySelector('#physicalSessionPanel').getBoundingClientRect().bottom,
      boardTop:document.querySelector('#boardPanel').getBoundingClientRect().top,
      boardBottom:document.querySelector('#boardPanel').getBoundingClientRect().bottom,
      viewportHeight:window.innerHeight
    })""")
    assert physical_fit["boardTop"] >= physical_fit["panelBottom"], f"distraction-free board overlaps its floating physical controls: {physical_fit}"
    assert physical_fit["boardBottom"] <= physical_fit["viewportHeight"] + 1, f"physical-session board exceeds visible viewport: {physical_fit}"
    assert physical_fit["boardBottom"] - physical_fit["boardTop"] <= physical_fit["viewportHeight"] - physical_fit["panelBottom"] - 20, f"physical-session board did not reserve room for its floating controls: {physical_fit}"
    page.keyboard.press("Escape")
    expect(page.locator("body")).not_to_have_class(re.compile("distraction-free"))
    page.locator("#endPhysical").click()

    print("[play-e2e] testing physical record, automatic legal commit, visual comparison, live correction and explicit pass", flush=True)
    original_players = (page.locator("#blackPlayer").input_value(), page.locator("#whitePlayer").input_value())
    install_photo_bridge(page, "#recordPhysical", camera_ready=False)
    expect(page.locator("#photoFirstToMove")).to_have_value("B")
    page.evaluate("""() => {
      window.__gbfSpeechStarts = 0;
      window.SpeechRecognition = undefined;
      window.webkitSpeechRecognition = class {
        constructor() { window.__gbfActiveRecognizer = this; }
        start() { window.__gbfSpeechStarts++; }
        stop() {}
      };
    }""")
    page.locator("#photoDone").click()
    expect(page.locator("#photoWorkflowPanel")).to_be_hidden()
    expect(page.locator("#physicalSessionPanel")).to_be_visible()
    expect(page.locator("body")).to_have_class(re.compile("physical-session-active"))
    expect(page.locator("#physicalControls")).to_be_hidden()
    expect(page.locator("#startListening")).to_have_text("Enable microphone")
    expect(page.locator("#stopListening")).to_be_hidden()
    expect(page.locator("#physicalCapture")).to_be_disabled()
    expect(page.locator("#physicalStartCamera")).to_be_visible()
    expect(page.locator(".toolbar")).to_be_hidden()
    physical_ui_order = page.evaluate("""() => {
      const rect = selector => document.querySelector(selector).getBoundingClientRect();
      const session = rect('#physicalSessionPanel'), board = rect('#boardPanel');
      return { sessionBottom: session.bottom, boardTop: board.top };
    }""")
    assert physical_ui_order["sessionBottom"] <= physical_ui_order["boardTop"], f"focused physical board must follow its special controls: {physical_ui_order}"
    expect(page.locator("#analysisPanel")).to_be_hidden()
    expect(page.locator("#autoPlay")).to_be_hidden()
    expect(page.locator("#redrawCorners")).to_have_text("Adjust board outline")
    assert page.evaluate("window.__gbfSpeechStarts") == 0, "Done must not silently request microphone access"
    assert page.evaluate("window.__gbfPhotoFrameReloads") == 0, "entering physical-session mode must not reload the recognizer iframe"
    page.locator("#physicalStartCamera").click()
    expect(page.locator("#physicalCapture")).to_be_enabled()
    expect(page.locator("#physicalStartCamera")).to_be_hidden()
    page.locator("#startListening").click()
    expect(page.locator("#startListening")).to_have_text("Listening…")
    expect(page.locator("#stopListening")).to_be_visible()
    assert page.evaluate("window.__gbfSpeechStarts") == 1, "the explicit microphone button starts recognition"
    page.locator("#stopListening").click()
    expect(page.locator("#stopListening")).to_be_hidden()
    expect(page.locator("#blackPlayer")).to_have_value("human")
    expect(page.locator("#whitePlayer")).to_have_value("human")
    expect(page.locator("#physicalCapture")).to_be_enabled()
    expect(page.locator("#physicalCapture")).to_have_text("Capture next move")
    expect(page.locator("#physicalPass")).to_be_enabled()
    expect(page.locator("#board")).to_be_visible()
    expect(page.locator("#sidePanel")).to_be_hidden()
    assert page.locator("#photoFrame").evaluate("frame => frame.parentElement.id") == "photoEngineHost"

    # One legal Black placement is detected and automatically appended to the
    # main Play board/SGF. The compact review workspace remains closed.
    board = initial_photo_board(); board[4][4] = "X"
    capture_physical_board(page, board)
    expect(page.locator("#moveCounter")).to_have_text("Move 1")
    expect(page.locator("#physicalReviewWorkspace")).to_be_hidden()
    expect(page.locator("body")).to_have_class(re.compile("physical-game-settled"))
    expect(page.locator(".toolbar")).to_be_visible()
    expect(page.locator("#sidePanel")).to_be_visible()
    expect(page.locator("#status")).to_contain_text("automatically accepted")

    # An unchanged photo is not a pass. It reopens the focused previous/new
    # comparison and temporarily hides the normal Play settings until validated.
    capture_physical_board(page, board)
    expect(page.locator("#moveCounter")).to_have_text("Move 1")
    expect(page.locator("#physicalReviewWorkspace")).to_be_visible()
    expect(page.locator("#physicalEvidenceImage")).to_have_attribute("src", re.compile("^data:image/"))
    expect(page.locator("#physicalCompareStatus")).to_contain_text("unchanged")
    expect(page.locator("#boardPanel")).to_be_visible()
    expect(page.locator("#sidePanel")).to_be_hidden()
    expect(page.locator(".toolbar")).to_be_hidden()
    page.locator("#physicalComparePrevious").click()
    expect(page.locator("#physicalCompareCanvas")).to_have_attribute("data-view", "previous")
    page.locator("#physicalCompareCanvas").focus()
    page.locator("#physicalCompareCanvas").press("ArrowRight")
    expect(page.locator("#physicalCompareCanvas")).to_have_attribute("data-view", "new")
    page.locator("#physicalCompareBlink").click()
    expect(page.locator("#physicalCompareBlink")).to_have_text("Stop blinking")
    page.locator("#physicalCompareBlink").click()

    # Cycle the empty next intersection twice (empty -> black -> white). Each
    # edit reruns legal-move reconciliation; the second edit exposes Accept.
    click_physical_compare_intersection(page, 4, 5, clicks=2)
    expect(page.locator("#physicalAcceptMove")).to_be_visible()
    expect(page.locator("#physicalAcceptMove")).to_have_text("Accept White E5")
    page.locator("#physicalAcceptMove").click()
    expect(page.locator("#moveCounter")).to_have_text("Move 2")
    expect(page.locator("#physicalReviewWorkspace")).to_be_hidden()
    expect(page.locator("#sidePanel")).to_be_visible()
    expect(page.locator(".toolbar")).to_be_visible()
    expect(page.locator("#status")).to_contain_text("Accepted E5")

    # Pass is explicit and changes SGF without requiring another photo.
    page.locator("#physicalPass").click()
    expect(page.locator("#moveCounter")).to_have_text("Move 3")
    expect(page.locator("#status")).to_contain_text("passed and the SGF was updated")

    # A history-changing action ends tracking before it mutates the SGF, so the
    # physical comparison baseline can never silently become stale.
    page.evaluate("window.__gbfConfirmMessage = ''; window.confirm = message => { window.__gbfConfirmMessage = message; return true; }")
    page.locator("#undo").click()
    expect(page.locator("#physicalSessionPanel")).to_be_hidden()
    expect(page.locator("body")).not_to_have_class(re.compile("physical-session-active"))
    expect(page.locator("#moveCounter")).to_have_text("Move 2")
    assert "end physical-board tracking" in page.evaluate("window.__gbfConfirmMessage").lower()
    expect(page.locator("#physicalControls")).to_be_hidden()
    expect(page.locator("#blackPlayer")).to_have_value(original_players[0])
    expect(page.locator("#whitePlayer")).to_have_value(original_players[1])


def do_physical_play_workflow(page) -> None:
    print("[play-e2e] testing Play handoff without a cross-frame ready message", flush=True)
    set_players(page, "B", "katago-b6c96")
    install_photo_bridge(page, "#playPhysical", camera_ready=False, send_ready=False)
    expect(page.locator("#photoDone")).to_be_enabled()
    expect(page.locator("#photoFirstToMove")).to_have_value("B")
    page.locator("#photoDone").click()
    expect(page.locator("#photoWorkflowPanel")).to_be_hidden()
    expect(page.locator("#physicalSessionPanel")).to_be_visible()
    expect(page.locator("#startListening")).to_be_visible()
    expect(page.locator("#physicalStartCamera")).to_be_visible()
    expect(page.locator("#physicalCapture")).to_be_disabled()
    page.locator("#endPhysical").click()

    print("[play-e2e] testing paused AI opening: Start AI move works with microphone and camera both off", flush=True)
    set_players(page, "W", "katago-b6c96")
    install_photo_bridge(page, "#playPhysical", camera_ready=False)
    page.locator("#physicalColor").select_option("W")
    page.locator("#photoFirstToMove").select_option("B")
    page.locator("#photoAiStart").select_option("paused")
    page.locator("#photoDone").click()
    expect(page.locator("#photoWorkflowPanel")).to_be_hidden()
    expect(page.locator("#physicalSessionPanel")).to_be_visible()
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    expect(page.locator("#startListening")).to_have_text("Enable microphone")
    expect(page.locator("#physicalCapture")).to_be_enabled()
    expect(page.locator("#physicalCapture")).to_have_text("Start AI move")
    page.locator("#physicalCapture").click()
    expect(page.locator("#startListening")).to_have_text("Enable microphone")
    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'", timeout=8000)
    expect(page.locator("#physicalCapture")).to_have_text("Capture next move")
    expect(page.locator("#physicalCapture")).to_be_disabled()  # camera intentionally remains off
    page.locator("#endPhysical").click()

    print("[play-e2e] testing AI-placement plus human reply with a two-ply photo diff and one-ply SGF validation", flush=True)
    set_players(page, "B", "katago-b6c96")
    install_photo_bridge(page, "#playPhysical")
    page.locator("#physicalColor").select_option("B")
    expect(page.locator("#photoFirstToMove")).to_have_value("B")
    page.locator("#photoDone").click()
    expect(page.locator("#photoWorkflowPanel")).to_be_hidden()
    expect(page.locator("#physicalSessionPanel")).to_be_visible()
    expect(page.locator("#physicalControls")).to_be_hidden()
    expect(page.locator("#startListening")).to_be_visible()
    expect(page.locator("#blackPlayer")).to_have_value("human")
    expect(page.locator("#whitePlayer")).to_have_value("katago-b6c96")
    expect(page.locator("#boardPanel")).to_be_visible()
    expect(page.locator("#sidePanel")).to_be_hidden()
    expect(page.locator(".toolbar")).to_be_hidden()

    # The human opens with Black. That legal move is detected and appended;
    # KataGo then commits White to the same SGF and speaks the coordinate.
    board = initial_photo_board(); board[2][2] = "X"
    capture_physical_board(page, board)
    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'", timeout=8000)
    page.wait_for_function("document.querySelector('#status').textContent.includes('Place White at')", timeout=8000)
    expect(page.locator("#physicalReviewWorkspace")).to_be_hidden()
    expect(page.locator("#sidePanel")).to_be_visible()
    expect(page.locator(".toolbar")).to_be_visible()
    expect(page.locator("#physicalCapture")).to_be_enabled()
    expect(page.locator("#physicalCapture")).to_have_text("Capture next move")
    expect(page.locator("#autoPlay")).to_have_text("Pause AI")
    page.locator("#autoPlay").click()
    expect(page.locator("#autoPlay")).to_have_text("Resume AI")
    instruction = page.locator("#status").inner_text()
    coordinate = re.search(r"Place White at ([A-HJ-T])(\d+)", instruction)
    assert coordinate, f"physical-play instruction did not include a Go coordinate: {instruction}"
    columns = "ABCDEFGHJKLMNOPQRST"
    engine_col = columns.index(coordinate.group(1))
    engine_row = 9 - int(coordinate.group(2))

    # Do not take an intermediate photograph after the engine placement alone.
    # Add the AI stone, make the human reply, and introduce one spurious detected
    # stone so the comparison pane proves the two-photo/two-ply delta.
    board[engine_row][engine_col] = "O"
    board[3][3] = "X"
    board[7][7] = "O"
    capture_physical_board(page, board)
    expect(page.locator("#moveCounter")).to_have_text("Move 2")
    expect(page.locator("#physicalReviewWorkspace")).to_be_visible()
    expect(page.locator("#physicalEvidenceImage")).to_have_attribute("src", re.compile("^data:image/"))
    expect(page.locator("#physicalCompareStatus")).to_contain_text("No legal single-move transition")
    expect(page.locator("#sidePanel")).to_be_hidden()
    expect(page.locator(".toolbar")).to_be_hidden()
    expect(page.locator("#physicalComparePrevious")).to_have_text("← After AI move")
    expect(page.locator("#physicalResetDetected")).to_have_text("Reset detected board to after-AI position")
    expect(page.locator("#physicalCompareCanvas")).to_have_attribute("data-view", "new")
    # Reset the noisy detector result to the post-AI SGF reference, then redraw
    # only the human reply. This proves the AI stone remains in Previous and
    # the final acceptance is exactly one ply beyond that reference.
    page.locator("#physicalResetDetected").click()
    expect(page.locator("#physicalAcceptMove")).to_be_hidden()
    click_physical_compare_intersection(page, 3, 3)
    expect(page.locator("#physicalAcceptMove")).to_be_visible()
    expect(page.locator("#physicalAcceptMove")).to_have_text("Accept Black D6")
    page.locator("#physicalAcceptMove").click()
    expect(page.locator("#moveCounter")).to_have_text("Move 3")
    expect(page.locator("#physicalReviewWorkspace")).to_be_hidden()
    expect(page.locator("#sidePanel")).to_be_visible()
    expect(page.locator(".toolbar")).to_be_visible()
    expect(page.locator("#status")).to_contain_text("Accepted D6")
    page.locator("#endPhysical").click()
    expect(page.locator("#blackPlayer")).to_have_value("human")
    expect(page.locator("#whitePlayer")).to_have_value("katago-b6c96")


def do_new_game_settings(page, temp_dir: Path) -> None:
    print("[play-e2e] testing new-game setup, handicap, rules, metadata and board sizes", flush=True)
    set_players(page, "B", "human")
    page.locator("#blackPlayer").select_option("human")
    page.locator("#whitePlayer").select_option("human")
    page.locator("#boardSize").select_option("9")
    page.locator("#rules").select_option("chinese")
    expect(page.locator("#komi")).to_have_value("7.5")
    page.locator("#handicap").select_option("2")
    page.locator("#firstToMove").select_option("B")
    page.locator("#blackName").fill("Alice")
    page.locator("#whiteName").fill("Bob")
    page.locator("#newGame").click()
    expect(page.locator("#positionTitle")).to_contain_text("White to play")
    expect(page.locator("#status")).to_contain_text("2 handicap stones placed; White plays next")
    play_board_intersection(page, 4, 4)
    expect(page.locator("#moveCounter")).to_have_text("Move 1")
    expect(page.locator("#status")).to_contain_text("White played")
    with page.expect_download() as download_info:
        page.locator("#downloadSgf").click()
    sgf_path = temp_dir / "handicap-metadata.sgf"
    download_info.value.save_as(str(sgf_path))
    serialized = sgf_path.read_text(encoding="utf-8")
    for expected in ("RU[Chinese]", "KM[7.5]", "HA[2]", "PB[Alice]", "PW[Bob]", "PL[W]", "AB["):
        assert expected in serialized, f"exported SGF omitted new-game metadata {expected!r}: {serialized}"

    # A non-standard one-stone handicap is intentionally absent from the user
    # interface. The core validation test separately verifies programmatic
    # attempts are rejected without mutating a game.
    expect(page.locator('#handicap option[value="1"]')).to_have_count(0)
    expect(page.locator("#moveCounter")).to_have_text("Move 1")

    # Ensure selectable board sizes take effect in the visible title and are
    # resettable without leaving the imported handicap/setup state behind.
    page.locator("#handicap").select_option("0")
    page.locator("#boardSize").select_option("13")
    page.locator("#newGame").click()
    expect(page.locator("#positionTitle")).to_contain_text("13 × 13")
    page.locator("#boardSize").select_option("19")
    page.locator("#newGame").click()
    expect(page.locator("#positionTitle")).to_contain_text("19 × 19")


def do_new_game_paused_ai_control(page) -> None:
    print("[play-e2e] verifying New game starts paused and Pause AI interrupts/restarts an in-flight opening search", flush=True)
    page.locator("#blackPlayer").select_option("katago-b6c96")
    page.locator("#whitePlayer").select_option("human")
    page.locator("#firstToMove").select_option("B")
    page.evaluate("window.__gbfFakeEngineDelayMs = 1100")
    page.locator("#newGame").click()
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    expect(page.locator("#autoPlay")).to_have_text("Start AI")
    expect(page.locator("#autoPlay")).to_be_enabled()
    page.locator("#autoPlay").click()
    expect(page.locator("#autoPlay")).to_have_text("Pause AI")
    expect(page.locator("#autoPlay")).to_be_enabled()
    # This is deliberately pressed while the worker is still thinking. The
    # control must stop the request and leave the current node unchanged.
    page.locator("#autoPlay").click()
    expect(page.locator("#autoPlay")).to_have_text("Resume AI")
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    page.wait_for_timeout(1200)
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    page.evaluate("window.__gbfFakeEngineDelayMs = 0")
    page.locator("#autoPlay").click()
    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'", timeout=8000)
    # The interrupted AI ply was recomputed from the same position, then play
    # returned to the human without any skipped/duplicated move.
    expect(page.locator("#autoPlay")).to_have_text("Pause AI")
    expect(page.locator("#moveCounter")).to_have_text("Move 1")
    page.locator("#autoPlay").click()
    expect(page.locator("#autoPlay")).to_have_text("Resume AI")

    # Both sides can be AI too. A new game must still remain paused, even
    # when White is the first player; starting play is always an explicit act.
    print("[play-e2e] verifying both-AI games also start paused", flush=True)
    page.locator("#blackPlayer").select_option("katago-b6c96")
    page.locator("#whitePlayer").select_option("katago-b6c96")
    page.locator("#firstToMove").select_option("W")
    page.evaluate("window.__gbfFakeEngineDelayMs = 400")
    page.locator("#newGame").click()
    expect(page.locator("#positionTitle")).to_contain_text("White to play")
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    expect(page.locator("#autoPlay")).to_have_text("Start AI")
    page.wait_for_timeout(150)
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    page.locator("#autoPlay").click()
    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'", timeout=8000)
    # With both sides automated, Pause remains immediately actionable after
    # the first move and prevents the next AI ply from committing.
    expect(page.locator("#autoPlay")).to_have_text("Pause AI")
    expect(page.locator("#autoPlay")).to_be_enabled()
    page.locator("#autoPlay").click()
    expect(page.locator("#autoPlay")).to_have_text("Resume AI")
    page.wait_for_timeout(650)
    expect(page.locator("#moveCounter")).to_have_text("Move 1")
    page.evaluate("window.__gbfFakeEngineDelayMs = 0")


def do_ai_manual_move_and_stop(page) -> None:
    print("[play-e2e] testing manual AI move while paused and stale-result cancellation", flush=True)
    set_players(page, "B", "katago-b6c96")
    complete_photo_import(page, user_color="B", first="W", opponent="ai", ai_start="paused")
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    expect(page.locator("#autoPlay")).to_have_text("Resume AI")
    page.locator("#engineMove").click()
    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'")
    expect(page.locator("#autoPlay")).to_have_text("Resume AI")

    # Delay one fake search result, stop it through the real UI, then prove that
    # the late result is discarded instead of committing a stale engine move.
    page.locator("#blackPlayer").select_option("katago-b6c96")
    page.locator("#whitePlayer").select_option("human")
    page.locator("#firstToMove").select_option("B")
    page.evaluate("window.__gbfFakeEngineDelayMs = 1400")
    page.locator("#newGame").click()
    expect(page.locator("#autoPlay")).to_have_text("Start AI")
    page.locator("#autoPlay").click()
    expect(page.locator("#stop")).to_be_enabled()
    page.locator("#stop").click()
    expect(page.locator("#status")).to_contain_text("Search stopped. No move was committed")
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    page.wait_for_timeout(1600)
    expect(page.locator("#moveCounter")).to_have_text("Move 0")
    page.evaluate("window.__gbfFakeEngineDelayMs = 0")


def start_server(project: Path, port: int) -> subprocess.Popen:
    command = [sys.executable, str(project / "tools" / "serve_play_site.py"), "--bind", "127.0.0.1", "--port", str(port)]
    process = subprocess.Popen(command, cwd=project, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError(f"Play server exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/site-play/", timeout=0.5) as response:
                if response.status == 200:
                    return process
        except Exception:
            time.sleep(0.05)
    process.terminate()
    raise RuntimeError("Temporary Play server did not become ready")


def main() -> None:
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="gbf-play-e2e-") as td:
        print("[play-e2e] preparing disposable project", flush=True)
        project = make_temp_project(Path(td))
        port = free_port()
        server = start_server(project, port)
        base_url = f"http://127.0.0.1:{port}"
        print(f"[play-e2e] server ready at {base_url}", flush=True)
        try:
            with sync_playwright() as p:
                print("[play-e2e] launching Chromium", flush=True)
                chromium_path = os.environ.get("GBF_CHROMIUM_EXECUTABLE") or shutil.which("chromium") or shutil.which("chromium-browser")
                launch_args = ["--disable-dev-shm-usage"]
                if hasattr(os, "geteuid") and os.geteuid() == 0:
                    launch_args.append("--no-sandbox")
                launch_options = {"headless": True, "args": launch_args}
                if chromium_path:
                    launch_options["executable_path"] = chromium_path
                browser = p.chromium.launch(**launch_options)
                context = browser.new_context(service_workers="allow", viewport={"width":1440,"height":1000})
                context.set_default_timeout(5000)
                page_timeout = 10000
                script = INIT_SCRIPT.replace("__WORKER_SHA__", sha(WORKER.encode()))
                script = script.replace("__MODULE_SHA__", sha(MODULE.encode()))
                script = script.replace("__WASM_SHA__", sha(WASM))
                script = script.replace("__B10_SHA__", B10_SHA)
                script = script.replace("__HUMAN_SHA__", HUMAN_SHA)
                script = script.replace("__WORKER_TEXT__", json.dumps(WORKER))
                script = script.replace("__MODULE_TEXT__", json.dumps(MODULE))
                script = script.replace("__WASM_BASE64__", base64.b64encode(WASM).decode())
                context.add_init_script(script)
                # The photo recognizer's optional ONNX Runtime web bundle is
                # normally fetched from jsDelivr. This integration test feeds
                # a deterministic corrected-position bridge instead of running
                # neural recognition, so stub only that unrelated CDN script.
                context.route("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.js",
                              lambda route: route.fulfill(status=200, content_type="application/javascript", body="window.ort = window.ort || {};"))
                page = context.new_page()
                page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
                page.on("console", lambda msg: errors.append(f"console.error: {msg.text}") if msg.type == "error" else None)
                page.on("requestfailed", lambda req: errors.append(f"requestfailed: {req.url} ({req.failure})"))
                print("[play-e2e] navigating to Play", flush=True)
                response = page.goto(base_url + "/site-play/", wait_until="domcontentloaded", timeout=page_timeout)
                assert response and response.status == 200
                page.locator("#board").wait_for()
                print("[play-e2e] initial page loaded; waiting for SW controller", flush=True)
                page.wait_for_function("navigator.serviceWorker && navigator.serviceWorker.ready", timeout=page_timeout)
                sw_info = page.evaluate("({hasSW:!!navigator.serviceWorker, controller:!!navigator.serviceWorker?.controller, ready:!!navigator.serviceWorker?.ready, caches:!!window.caches, status:document.querySelector('#status')?.textContent})")
                print("[play-e2e] service worker installed and controlling the test page", flush=True)
                print("[play-e2e] seeding fake model cache and reloading", flush=True)
                seed_model_cache(page)
                page.reload(wait_until="domcontentloaded", timeout=page_timeout)
                page.locator("#board").wait_for()
                page.wait_for_function("navigator.serviceWorker && navigator.serviceWorker.controller", timeout=page_timeout)
                sw_info = page.evaluate("({controller:navigator.serviceWorker.controller?.scriptURL, model:document.querySelector('#standardModelState')?.textContent, status:document.querySelector('#status')?.textContent})")
                print("[play-e2e] service worker controls page after reload", flush=True)
                page.wait_for_function("document.querySelector('#standardModelState').textContent.toLowerCase().includes('installed')", timeout=page_timeout)
                print("[play-e2e] app initialized and model cache recognized", flush=True)
                print("[play-e2e] testing distraction-free viewport fit across landscape/portrait/resizing", flush=True)
                page.locator("#distractionToggle").click()
                expect(page.locator("body")).to_have_class(re.compile("distraction-free"))
                for viewport_size in ({"width":1440,"height":1000},{"width":1600,"height":700},{"width":700,"height":1200}):
                    page.set_viewport_size(viewport_size)
                    expected_frame = min(viewport_size["width"] - 16, viewport_size["height"] - 16)
                    page.wait_for_function(
                        "expected => Math.abs(parseFloat(getComputedStyle(document.querySelector('.layout')).width) - expected) < 2",
                        arg=expected_frame,
                    )
                    fit = page.evaluate("""() => {
                      const panel = document.querySelector('#boardPanel').getBoundingClientRect();
                      const board = document.querySelector('#board').getBoundingClientRect();
                      return {
                        viewport:{width:window.innerWidth,height:window.innerHeight},
                        frame:{width:panel.width,height:panel.height,left:panel.left,top:panel.top,right:panel.right,bottom:panel.bottom},
                        board:{width:board.width,height:board.height,left:board.left,top:board.top,right:board.right,bottom:board.bottom}
                      };
                    }""")
                    assert abs(fit["frame"]["width"] - fit["frame"]["height"]) < 1.5, f"distraction-free frame is not square: {fit}"
                    assert fit["frame"]["left"] >= -1 and fit["frame"]["top"] >= -1, f"frame starts outside viewport: {fit}"
                    assert fit["frame"]["right"] <= viewport_size["width"] + 1 and fit["frame"]["bottom"] <= viewport_size["height"] + 1, f"frame overflows viewport: {fit}"
                    assert abs(fit["board"]["width"] - fit["board"]["height"]) < 1.5, f"Go canvas is not square: {fit}"
                    assert fit["board"]["left"] >= fit["frame"]["left"] and fit["board"]["right"] <= fit["frame"]["right"], f"board overflows frame: {fit}"
                page.keyboard.press("Escape")
                expect(page.locator("body")).not_to_have_class(re.compile("distraction-free"))
                page.wait_for_function('!document.querySelector("#blackPlayer option[value=humanSL]").disabled')

                # Import selectors are truly on one responsive row at desktop
                # width; AI and Automatic are defaults; Human disables AI starts.
                page.locator("#importPhoto").click()
                expect(page.locator("#photoOpponent")).to_have_value("ai")
                expect(page.locator("#photoAiStart")).to_have_value("auto")
                expect(page.locator("#photoAiStart")).to_be_enabled()
                row_tops = page.locator(".photo-workflow-controls label").evaluate_all(
                    "els => els.filter(e => !e.hidden).map(e => e.getBoundingClientRect().top)")
                assert row_tops and max(row_tops) - min(row_tops) < 12, f"import selectors are not on one line: {row_tops}"
                page.locator("#photoOpponent").select_option("human")
                expect(page.locator("#photoAiStart")).to_be_disabled()
                page.locator("#photoOpponent").select_option("ai")
                expect(page.locator("#photoAiStart")).to_be_enabled()
                page.locator("#closePhotoWorkflow").click()

                print("[play-e2e] testing import control row", flush=True)
                do_ai_matrix(page)
                print("[play-e2e] AI import matrix passed", flush=True)
                do_two_human_matrix(page)
                print("[play-e2e] two-human import matrix passed", flush=True)

                print("[play-e2e] testing Human SL and B10 profile preservation", flush=True)
                # The selected Human SL identity/profile survives import. The
                # first automatic move must use raw policy; one visit must not
                # enter the optional dual-evaluator stronger search.
                set_players(page, "B", "humanSL")
                complete_photo_import(page, user_color="B", first="W", opponent="ai", ai_start="auto")
                page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'")
                expect(page.locator("#whitePlayer")).to_have_value("humanSL")
                messages = page.evaluate("window.__gbfFakeEngineMessages")
                assert any(m.get("type") == "load-human" for m in messages), "Human SL weights must load on demand"
                assert any(m.get("type") == "human-policy" for m in messages), "default Human SL move must come from raw policy"
                assert not any(m.get("type") == "search" and m.get("humanSLStrong") for m in messages), "default Human SL must not use stronger guided search"

                # Build a two-move human line first, then assign Human SL to
                # White while Black is to play. Analyze must cover root + both
                # historical moves (three KataGo searches), not only Move 2.
                print("[play-e2e] testing full-game Human SL analysis", flush=True)
                set_players(page, "B", "human")
                page.locator("#boardSize").select_option("9")
                page.locator("#firstToMove").select_option("B")
                page.locator("#newGame").click()
                play_board_intersection(page, 3, 3)
                play_board_intersection(page, 3, 4)
                expect(page.locator("#moveCounter")).to_have_text("Move 2")
                page.locator("#whitePlayer").select_option("humanSL")
                expect(page.locator("#settingsProfileLabel")).to_contain_text("Human SL · B18/C384 settings")
                expect(page.locator("#visits")).to_have_value("1")
                expect(page.locator("#analyze")).to_have_text("Analyze all moves")
                expect(page.locator("#analysisEngine")).to_have_value("b6c96")
                expect(page.locator("#analysisEngine option[value=b10c128]")).to_be_enabled()
                # Analysis visits are independent from the Human SL player visits
                # (one) and from the selected player engine's profile.
                page.locator("#analysisVisits").fill("73")
                last_position_start = len(page.evaluate("window.__gbfFakeEngineMessages"))
                page.locator("#analyzeLast").click()
                expect(page.locator("#analysisSummary")).to_contain_text("KataGo analysis complete")
                last_position_messages = page.evaluate("window.__gbfFakeEngineMessages")[last_position_start:]
                last_searches = [m for m in last_position_messages if m.get("type") == "search" and "humanSLStrong" not in m]
                assert len(last_searches) == 1, "Analyze last move must search only the selected current position"
                assert last_searches[0].get("visits") == 73, "analysis uses its separate visit budget, not the Human SL one-visit profile"
                analysis_message_start = len(page.evaluate("window.__gbfFakeEngineMessages"))
                page.locator("#analyze").click()
                expect(page.locator("#analysisSummary")).to_contain_text("every move in all game variations")
                expect(page.locator("#winrateBlock")).to_be_visible()
                expect(page.locator("#winrateHeading")).to_contain_text("Human (Black)")
                analysis_messages = page.evaluate("window.__gbfFakeEngineMessages")[analysis_message_start:]
                assert sum(m.get("type") == "search" and "humanSLStrong" not in m for m in analysis_messages) == 3, "Analyze must search the starting position and both played moves with standard KataGo"
                assert not any(m.get("type") == "human-policy" for m in analysis_messages), "Analyze must not substitute Human SL move-policy output for evaluation"
                page.locator("#analysisEngine").select_option("b10c128")
                b10_analysis_start = len(page.evaluate("window.__gbfFakeEngineMessages"))
                page.locator("#analyze").click()
                expect(page.locator("#analysisSummary")).to_contain_text("every move in all game variations")
                b10_analysis_messages = page.evaluate("window.__gbfFakeEngineMessages")[b10_analysis_start:]
                assert sum(m.get("type") == "search" and "humanSLStrong" not in m for m in b10_analysis_messages) == 3, "installed B10 must evaluate the full game independently of the Human SL move policy"
                # The compact red-square stop control must be active for either
                # analysis command and leave completed/previous node data intact.
                page.evaluate("window.__gbfFakeEngineDelayMs = 1200")
                page.locator("#analyzeLast").click()
                expect(page.locator("#analysisStop")).to_be_enabled()
                page.locator("#analysisStop").click()
                expect(page.locator("#analysisStop")).to_be_disabled()
                expect(page.locator("#analysisSummary")).to_contain_text("Analysis stopped")
                page.wait_for_timeout(1250)
                page.evaluate("window.__gbfFakeEngineDelayMs = 0")
                page.locator("#analysisEngine").select_option("b6c96")
                # Restart a clean line before testing Human SL's unchanged
                # move-selection behavior and its opt-in stronger visit mode.
                page.locator("#newGame").click()
                start_policy_count = sum(m.get("type") == "human-policy" for m in page.evaluate("window.__gbfFakeEngineMessages"))
                play_board_intersection(page, 3, 3)
                page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 2'")
                play_board_intersection(page, 3, 4)
                page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 4'")
                msgs = page.evaluate("window.__gbfFakeEngineMessages")
                policy_count = sum(m.get("type") == "human-policy" for m in msgs)
                assert policy_count >= start_policy_count + 2, "two consecutive default Human SL turns must each query the raw policy"
                assert any(m.get("type") == "search" and m.get("humanSLStrong") is False for m in msgs), "default Human SL retains the separate pass-safety search"
                assert not any(m.get("type") == "search" and bool(m.get("humanSLStrong")) for m in msgs), "one-visit default must not use stronger search"
                page.locator("#visits").fill("64")
                play_board_intersection(page, 3, 5)
                page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 6'")
                msgs = page.evaluate("window.__gbfFakeEngineMessages")
                assert any(m.get("type") == "search" and bool(m.get("humanSLStrong")) for m in msgs), ">1 Human SL visits must activate optional guided search"
                page.locator("#visits").fill("1")
                play_board_intersection(page, 3, 6)
                try:
                    page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 8'", timeout=8000)
                except Exception:
                    print("[play-e2e] return-to-raw diagnostic:", page.evaluate("({counter:document.querySelector('#moveCounter').textContent,status:document.querySelector('#status').textContent,visits:document.querySelector('#visits').value,profile:document.querySelector('#settingsProfileLabel').textContent,last:window.__gbfFakeEngineMessages.slice(-8)})"), flush=True)
                    raise
                msgs = page.evaluate("window.__gbfFakeEngineMessages")
                assert sum(m.get("type") == "human-policy" for m in msgs) >= policy_count + 1, "returning to one visit must restore raw Human SL sampling"

                # Explicitly preserve B10/C128 as the selected opponent too.
                set_players(page, "W", "katago-b10c128")
                complete_photo_import(page, user_color="W", first="B", opponent="ai", ai_start="auto")
                page.wait_for_function("document.querySelector('#moveCounter').textContent === 'Move 1'")
                expect(page.locator("#blackPlayer")).to_have_value("katago-b10c128")

                do_new_game_settings(page, Path(td))
                do_new_game_paused_ai_control(page)
                do_ai_manual_move_and_stop(page)

                print("[play-e2e] testing digital play, variations and pass/undo/redo", flush=True)
                # Digital Play: two passes end the line; undo/redo restores the
                # previous node; an alternate move creates a second variation.
                set_players(page, "B", "human")
                page.locator("#blackPlayer").select_option("human")
                page.locator("#whitePlayer").select_option("human")
                page.locator("#boardSize").select_option("9")
                page.locator("#newGame").click()
                page.locator("#pass").click()
                page.locator("#pass").click()
                expect(page.locator("#moveCounter")).to_contain_text("Move 2")
                expect(page.locator("#pass")).to_be_disabled()
                page.locator("#undo").click()
                expect(page.locator("#moveCounter")).to_have_text("Move 1")
                page.locator("#redo").click()
                expect(page.locator("#moveCounter")).to_contain_text("Move 2")
                page.locator("#undo").click()
                play_board_intersection(page, 4, 4)
                expect(page.locator("#moveCounter")).to_have_text("Move 2")
                branch_nodes = page.locator('#variationTree button[aria-label^="Move 2, White"]')
                expect(branch_nodes).to_have_count(2)
                branch_nodes.nth(0).click()
                expect(page.locator("#status")).to_contain_text("Selected move 2")
                branch_nodes.nth(1).click()
                expect(page.locator("#status")).to_contain_text("Selected move 2")

                print("[play-e2e] testing SGF import/export and editor", flush=True)
                # New game resets the tree. SGF import retains root setup and
                # first-player metadata, then export produces a downloadable SGF.
                page.locator("#newGame").click()
                expect(page.locator("#moveCounter")).to_have_text("Move 0")
                sgf = "(;GM[1]FF[4]CA[UTF-8]SZ[9]KM[6.5]RU[Japanese]AB[aa]AW[ii]PL[W];W[ee];B[de])"
                page.locator("#importSgf").set_input_files({"name":"workflow.sgf","mimeType":"application/x-go-sgf","buffer":sgf.encode()})
                expect(page.locator("#moveCounter")).to_have_text("Move 2")
                expect(page.locator("#positionTitle")).to_contain_text("White to play")
                with page.expect_download() as download_info:
                    page.locator("#downloadSgf").click()
                assert download_info.value.suggested_filename.endswith(".sgf")

                # Board editor adds a stone and closes cleanly. Custom time
                # control and pause state are wired; next New game applies it.
                page.locator("#editBoard").click()
                expect(page.locator("#editTools")).to_be_visible()
                page.locator("#addBlack").click()
                play_board_intersection(page, 1, 1)
                expect(page.locator("#status")).to_contain_text("set to black")
                page.locator("#editBoard").click()
                expect(page.locator("#editTools")).to_be_hidden()
                page.locator("#timeControl").select_option("custom")
                expect(page.locator("#customTimePanel")).to_be_visible()
                page.locator("#customClockMode").select_option("fischer")
                expect(page.locator("#customIncrementWrap")).to_be_visible()
                expect(page.locator("#customPeriodWrap")).to_be_hidden()
                page.locator("#customClockMode").select_option("sudden")
                expect(page.locator("#customIncrementWrap")).to_be_hidden()
                expect(page.locator("#customPeriodWrap")).to_be_hidden()
                page.locator("#customClockMode").select_option("byoyomi")
                expect(page.locator("#customPeriodWrap")).to_be_visible()
                expect(page.locator("#customPeriodsWrap")).to_be_visible()
                page.locator("#customClockMode").select_option("canadian")
                expect(page.locator("#customCanadianTimeWrap")).to_be_visible()
                expect(page.locator("#customCanadianStonesWrap")).to_be_visible()
                page.locator("#newGame").click()
                expect(page.locator("#clockPause")).to_be_enabled()
                page.locator("#clockPause").click()
                expect(page.locator("#clockPause")).to_have_text("Resume clock")
                page.locator("#timeControl").select_option("off")
                page.locator("#newGame").click()

                print("[play-e2e] testing clocks and analysis/ownership overlay", flush=True)
                # Analysis and territory estimation use the engine API and
                # produce a complete ownership surface for the board overlay.
                page.locator("#analyze").click()
                expect(page.locator("#analysisSummary")).to_contain_text("KataGo")
                page.locator("#territoryEstimate").click()
                page.wait_for_function("document.querySelector('#territoryEstimate').textContent.toLowerCase().includes('hide')")
                assert any(m.get("type") == "eval" or (m.get("type") == "search" and m.get("wantOwnership"))
                           for m in page.evaluate("window.__gbfFakeEngineMessages")), "territory estimate must call ownership API"
                page.locator("#score").click()
                expect(page.locator("#scorePanel")).to_be_visible()
                expect(page.locator("#scoreSummary")).to_contain_text("provisional")
                expect(page.locator("#scoreSummary")).to_contain_text("ownership")
                page.locator("#closeScore").click()
                expect(page.locator("#scorePanel")).to_be_hidden()

                do_physical_record_workflow(page)
                do_physical_play_workflow(page)
                assert not errors, "Browser JavaScript errors:\n" + "\n".join(errors)
                browser.close()
                print("[play-e2e] Chromium completed without JS errors", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
    print("PASS: Chromium exercised the real Play server, all photo-import color/first-player/autoplay combinations, two-human import, Human SL and B10 opponent preservation, manual AI moves and stopped-search stale-result rejection, handicap/rules/komi/player metadata and board sizes, move-tree branching, pass/undo/redo, SGF import/export, board editing, clocks, KataGo analysis and ownership/territory overlay, plus physical-board record/play flows, independent Analyze last/all visits and Stop, and paused/resumable in-flight AI interruption.")


if __name__ == "__main__":
    main()
