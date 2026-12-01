// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Browser client for the threaded KataGo WASM worker built by tools/build_browser_katago.sh.
// The worker runs KataGo's real AsyncBot search; no position is sent to a remote engine.
import { applyGoMove, boardSignature, gameTreePath, getGameTreeNode, otherColor } from "./go-game.mjs";

const HUMAN_SL_RANKS = Object.freeze([
  "20k", "19k", "18k", "17k", "16k", "15k", "14k", "13k", "12k", "11k",
  "10k", "9k", "8k", "7k", "6k", "5k", "4k", "3k", "2k", "1k",
  "1d", "2d", "3d", "4d", "5d", "6d", "7d", "8d", "9d",
]);

/** Convert the UI rank and opening era into KataGo's exact SGFMetadata profile. */
export function resolveHumanSLProfile(rank = "5k", era = "modern") {
  const normalized = String(rank).trim().toLowerCase();
  if (!HUMAN_SL_RANKS.includes(normalized)) throw new Error(`Unsupported Human SL rank: ${String(rank)}.`);
  if (!['modern', 'preaz'].includes(era)) throw new Error(`Unsupported Human SL opening era: ${String(era)}.`);
  return `${era === 'modern' ? 'rank_' : 'preaz_'}${normalized}`;
}

/** Sample one board move from KataGo's raw Human SL policy, optionally allowing pass. */
export function sampleHumanSLMove(policy, boardSize, { random = Math.random, allowPass = false } = {}) {
  const n = Number(boardSize), expected = n * n + 1;
  if (![9, 13, 19].includes(n) || !policy || policy.length !== expected)
    throw new Error(`Human SL policy must contain ${expected} probabilities for a ${n}x${n} board (plus pass).`);
  if (typeof random !== 'function') throw new Error('Human SL move sampler requires a random-number function.');
  const limit = allowPass ? expected : expected - 1;
  let total = 0;
  for (let i = 0; i < limit; i++) {
    const value = Number(policy[i]);
    if (!Number.isFinite(value) || value < 0) throw new Error(`Human SL returned an invalid policy probability at index ${i}.`);
    total += value;
  }
  if (!Number.isFinite(total) || total <= 0) throw new Error('Human SL returned no probability for a legal non-pass move.');
  const draw = Math.min(0.9999999999999999, Math.max(0, Number(random()))) * total;
  let cumulative = 0;
  for (let i = 0; i < limit; i++) {
    cumulative += Number(policy[i]);
    if (draw < cumulative && Number(policy[i]) > 0) return i;
  }
  for (let i = limit - 1; i >= 0; i--) if (Number(policy[i]) > 0) return i;
  throw new Error('Human SL policy sampling failed unexpectedly.');
}

export const BROWSER_KATAGO_STRENGTHS = Object.freeze({
  beginner: Object.freeze({ label: "Beginner", visitsCap: 60, chosenMoveTemp: 0.45, policyTemp: 1.35 }),
  casual: Object.freeze({ label: "Casual", visitsCap: 250, chosenMoveTemp: 0.25, policyTemp: 1.18 }),
  club: Object.freeze({ label: "Club", visitsCap: 900, chosenMoveTemp: 0.10, policyTemp: 1.07 }),
  strong: Object.freeze({ label: "Strong", visitsCap: 3000, chosenMoveTemp: 0.025, policyTemp: 1.0 }),
  maximum: Object.freeze({ label: "Maximum", visitsCap: 0, chosenMoveTemp: 0, policyTemp: 1.0 }),
});

function assertRootSetupHasLiberties(board) {
  const n = board.length;
  const seen = new Set();
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const color = board[r][c], key = r * n + c;
    if (color === "." || seen.has(key)) continue;
    const stack = [[r, c]], group = [], liberties = new Set();
    while (stack.length) {
      const [rr, cc] = stack.pop(), index = rr * n + cc;
      if (seen.has(index)) continue;
      seen.add(index); group.push([rr, cc]);
      for (const [nr, nc] of [[rr - 1, cc], [rr + 1, cc], [rr, cc - 1], [rr, cc + 1]]) {
        if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
        if (board[nr][nc] === ".") liberties.add(nr * n + nc);
        else if (board[nr][nc] === color && !seen.has(nr * n + nc)) stack.push([nr, nc]);
      }
    }
    if (liberties.size === 0) {
      const label = group.slice(0, 4).map(([rr, cc]) => `(${rr + 1},${cc + 1})`).join(", ");
      throw new Error(`The starting setup contains a ${color === "X" ? "black" : "white"} group with no liberties near ${label}. Correct the board before asking KataGo to analyze it.`);
    }
  }
}

/**
 * Convert the selected SGF-tree node into the browser worker's compact protocol.
 * Root AB/AW setup stones are passed as an initial board through the tiny C-API
 * extension applied by tools/patch_katago_webgpu.py. The actual branch remains a
 * normal move history, preserving captures, ko and recent-move features.
 */
export function encodeKataGoPosition(tree, nodeId = tree?.currentId, komi = 6.5, rules = "japanese") {
  if (!tree || ![9, 13, 19].includes(Number(tree.boardSize))) throw new Error("Browser KataGo supports 9×9, 13×13 and 19×19 Go boards.");
  const n = Number(tree.boardSize);
  const root = getGameTreeNode(tree, tree.rootId);
  const selected = getGameTreeNode(tree, nodeId);
  if (!Array.isArray(root.board) || root.board.length !== n || root.board.some(row => !Array.isArray(row) || row.length !== n || row.some(cell => ![".", "X", "O"].includes(cell))))
    throw new Error("The SGF root setup is malformed; refusing to send an incomplete position to KataGo.");
  assertRootSetupHasLiberties(root.board);
  const path = gameTreePath(tree, selected.id);
  let replay = root.board.map(row => [...row]);
  let expectedColor = root.nextColor;
  let koBanSignature = null;
  const moves = path.map(node => {
    if (node.color !== expectedColor) throw new Error("The selected SGF branch has inconsistent move colours; KataGo analysis was stopped.");
    const move = node.move === null ? null : [...node.move];
    const applied = applyGoMove(replay, node.color, move, koBanSignature);
    replay = applied.board;
    koBanSignature = applied.koBanSignature;
    if (boardSignature(replay) !== boardSignature(node.board)) throw new Error("The selected SGF branch does not replay to its stored board; refusing to analyze a desynchronized tree.");
    expectedColor = otherColor(expectedColor);
    return { loc: move === null ? -1 : move[0] * n + move[1], col: node.color === "B" ? 1 : 2 };
  });
  if (expectedColor !== selected.nextColor || boardSignature(replay) !== boardSignature(selected.board))
    throw new Error("The selected SGF node does not match its move history; refusing to analyze it.");
  const komiValue = Number(komi);
  if (!Number.isFinite(komiValue) || komiValue < -100 || komiValue > 100) throw new Error("Komi must be a finite value between -100 and 100.");
  if (!["japanese", "chinese"].includes(String(rules))) throw new Error("Rules must be Japanese or Chinese.");
  const stones = root.board.flat().map(cell => cell === "X" ? 1 : cell === "O" ? 2 : 0);
  return {
    boardSize: n,
    stones,
    initialToPlay: root.nextColor === "B" ? 1 : 2,
    toPlay: selected.nextColor === "B" ? 1 : 2,
    moves,
    komi: komiValue,
    rules: String(rules),
    handicap: Number(tree.handicap || 0),
  };
}

export function resolveBrowserKataGoSettings({ strength = "club", visits = 600, timeMs = 30000, threads = 2 } = {}) {
  const preset = BROWSER_KATAGO_STRENGTHS[strength];
  if (!preset) throw new Error(`Unknown browser KataGo strength preset: ${strength}.`);
  const visitBudget = Number(visits), timeBudget = Number(timeMs), threadCount = Number(threads);
  if (!Number.isInteger(visitBudget) || visitBudget < 1 || visitBudget > 100000) throw new Error("KataGo search visits must be an integer from 1 to 100000.");
  if (!Number.isInteger(timeBudget) || timeBudget < 1000 || timeBudget > 300000) throw new Error("KataGo thinking time must be between 1,000 and 300,000 milliseconds.");
  if (!Number.isInteger(threadCount) || threadCount < 1 || threadCount > 8) throw new Error("KataGo search threads must be an integer from 1 to 8 (the browser worker-pool limit).");
  return {
    visits: visitBudget,
    ms: timeBudget,
    threads: threadCount,
    strength: { visits: preset.visitsCap, temp: preset.chosenMoveTemp, policyTemp: preset.policyTemp },
    strengthLabel: preset.label,
  };
}

export function kataGoIndexToMove(index, boardSize) {
  if (index === -1 || index === null || index === undefined) return null;
  const loc = Number(index), n = Number(boardSize);
  if (!Number.isInteger(loc) || !Number.isInteger(n) || loc < 0 || loc >= n * n) throw new Error(`KataGo returned an invalid move index: ${String(index)}.`);
  return [Math.floor(loc / n), loc % n];
}

export class BrowserKataGo {
  constructor({ baseUrl = "engine/", onStatus = () => {}, WorkerImpl = globalThis.Worker, fetchImpl = globalThis.fetch, forceCpu = new URLSearchParams(globalThis.location?.search || "").has("cpu") } = {}) {
    this.baseUrl = new URL(baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`, document.baseURI).href;
    this.onStatus = onStatus;
    this.WorkerImpl = WorkerImpl;
    this.fetchImpl = fetchImpl;
    this.forceCpu = Boolean(forceCpu);
    this.worker = null;
    this.boardSize = null;
    this.workerMode = null;
    this.backend = null;
    this.modelVersion = null;
    this.manifest = null;
    this.humanModelLoaded = false;
    this.nextId = 1;
    this.pending = new Map();
    this.initializing = null;
  }

  async #fetchAsset(name) {
    const url = new URL(name, this.baseUrl);
    const response = await this.fetchImpl.call(globalThis, url, { cache: "no-cache" });
    if (!response.ok) throw new Error(`Browser KataGo asset ${name} is unavailable (HTTP ${response.status}). Build the engine with tools/build_browser_katago.sh and deploy the contents of site-browser/.`);
    return response;
  }

  async #verifySha256(buffer, expected, name) {
    if (!expected) throw new Error(`The browser KataGo asset manifest has no checksum for ${name}. Rebuild the engine assets.`);
    if (!globalThis.crypto?.subtle) throw new Error("Secure Web Crypto is unavailable; load this site over HTTPS or localhost.");
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    const actual = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
    if (actual.toLowerCase() !== String(expected).toLowerCase()) throw new Error(`SHA-256 mismatch for Browser KataGo ${name}. Rebuild or re-download the engine assets.`);
  }

  async #request(type, payload = {}, transfer = []) {
    if (!this.worker) throw new Error("Browser KataGo worker has not been initialized.");
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        const message = type === "init"
          ? "Browser KataGo initialization timed out after 60 seconds. Check the engine diagnostics for each 'pthread worker N: creating <URL>' and 'module initialized' message. A worker created without the initialized handshake did not enter Emscripten's pthread bootstrap; verify the manifest says pthreadWorkerBootstrap=module-url-v1 and that the child URL ends in /kataeval-mt.js."
          : `Browser KataGo ${type} request timed out.`;
        reject(new Error(message));
      }, type === "init" ? 60000 : type === "load-human" ? 900000 : type === "human-policy" ? 240000 : 360000);
      this.pending.set(id, { resolve, reject, timer, type });
      try { this.worker.postMessage({ id, type, ...payload }, transfer); }
      catch (error) { clearTimeout(timer); this.pending.delete(id); reject(error); }
    });
  }

  #handleMessage(message) {
    if (message?.diag) { this.onStatus(String(message.diag)); return; }
    if (message?.progress) { this.onStatus(message); return; }
    const pending = this.pending.get(message?.id);
    if (!pending) return;
    this.pending.delete(message.id);
    clearTimeout(pending.timer);
    if (message.ok) pending.resolve(message);
    else pending.reject(new Error(message.error || `Browser KataGo ${pending.type} failed.`));
  }

  async initialize(boardSize, { mode = "standard" } = {}) {
    const n = Number(boardSize);
    if (![9, 13, 19].includes(n)) throw new Error("Browser KataGo supports 9×9, 13×13 and 19×19 boards.");
    if (!["standard", "human"].includes(mode)) throw new Error(`Unknown Browser KataGo mode: ${mode}.`);
    if (this.worker && this.boardSize === n && this.workerMode === mode)
      return { backend: this.backend, modelVersion: this.modelVersion, mode };
    if (this.initializing) await this.initializing;
    if (this.worker && this.boardSize === n && this.workerMode === mode)
      return { backend: this.backend, modelVersion: this.modelVersion, mode };
    if (this.worker) this.close();
    if (!this.WorkerImpl) throw new Error("This browser does not support Web Workers.");
    if (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer === "undefined")
      throw new Error("Browser KataGo's real threaded search requires HTTPS (or localhost) plus COOP: same-origin and COEP: require-corp response headers. Deploy site-browser/_headers on a host that supports these headers. Choose a host that provides cross-origin isolation to use threaded search.");
    this.initializing = (async () => {
      const manifestResponse = await this.#fetchAsset("engine-assets.json");
      const manifest = await manifestResponse.json();
      if (manifest?.engine !== "KataGo WebGPU" || manifest?.threadedSearch !== true || manifest?.modelId !== "g170e-b10c128-s1141046784-d204142634")
        throw new Error("The installed browser engine manifest is missing, uses an unexpected standard model, or is not the supported threaded KataGo build.");
      if (manifest?.rulesApiVersion !== "japanese-chinese-v1")
        throw new Error("This browser engine predates the Japanese/Chinese rules API. Rebuild with this release using tools/setup_browser_katago.sh before using the Play site.");
      if (Number(manifest?.pthreadPoolSize) !== 10 || Number(manifest?.searchThreadsMax) !== 8)
        throw new Error("This browser engine uses the old oversized pthread pool. Rebuild with this release using tools/setup_browser_katago.sh (10-worker pool, maximum 8 search threads) before starting KataGo.");
      if (manifest?.pthreadWorkerBootstrap !== "module-url-v1")
        throw new Error("This browser engine has the old pthread bootstrap that recursively launches kata-worker.js. Rebuild with this release using tools/setup_browser_katago.sh so pthreads launch kataeval-mt.js directly.");
      if (manifest?.modelFormat !== "katago-text-gzip" || manifest?.model !== "model-b10c128.txt.gz")
        throw new Error("The installed standard KataGo network must retain its .txt.gz text-float format. Rebuild with tools/build_browser_katago.sh; do not relabel it as .bin.gz.");
      for (const key of ["worker", "module", "wasm", "model"]) {
        if (typeof manifest[key] !== "string" || !manifest[key] || manifest[key].includes("/") || manifest[key].includes("\\"))
          throw new Error(`The Browser KataGo manifest has an unsafe ${key} asset path.`);
      }
      if (mode === "human") {
        if (manifest.humanModelId !== "b18c384nbt-humanv0" || manifest.humanModel !== "b18c384nbt-humanv0.bin.gz" ||
            Number(manifest.humanModelBytes) !== 99066230 || manifest.sha256?.humanModel !== "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5")
          throw new Error("This deployment has no verified Human SL model entry. Rebuild with tools/build_browser_katago.sh before selecting Human SL.");
      }
      const [workerResponse, wasmResponse, jsResponse] = await Promise.all([
        this.#fetchAsset(manifest.worker), this.#fetchAsset(manifest.wasm), this.#fetchAsset(manifest.module),
      ]);
      const [workerBytes, wasmBinary, moduleBytes] = await Promise.all([
        workerResponse.arrayBuffer(), wasmResponse.arrayBuffer(), jsResponse.arrayBuffer(),
      ]);
      await Promise.all([
        this.#verifySha256(workerBytes, manifest.sha256?.worker, manifest.worker),
        this.#verifySha256(wasmBinary, manifest.sha256?.wasm, manifest.wasm),
        this.#verifySha256(moduleBytes, manifest.sha256?.module, manifest.module),
      ]);
      const decoder = new TextDecoder("utf-8", { fatal: true });
      const workerText = decoder.decode(workerBytes);
      const jsText = decoder.decode(moduleBytes);
      if (!workerText.includes("load-human") || !workerText.includes("human-policy"))
        throw new Error("The installed KataGo worker does not expose the Human SL API. Rebuild the browser engine assets.");
      if (!workerText.includes("pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl") ||
          !workerText.includes("new URL('kataeval-mt.js', self.location.href).href") ||
          !jsText.includes('Module["pthreadMainScriptUrlOrBlob"]||_scriptName'))
        throw new Error("The installed KataGo pthread bootstrap is inconsistent: the wrapper and Emscripten module must both point pthread workers at kataeval-mt.js. Rebuild the Browser KataGo assets with ./tools/setup_browser_katago.sh.");
      const workerUrl = new URL(manifest.worker, this.baseUrl);
      const worker = new this.WorkerImpl(workerUrl, { name: mode === "human" ? "Go-Board-Fellow-KataGo-HumanSL" : "Go-Board-Fellow-KataGo" });
      this.worker = worker;
      worker.onmessage = event => this.#handleMessage(event.data);
      worker.onerror = event => this.#failWorker(new Error(event.message || "Browser KataGo worker crashed."));
      worker.onmessageerror = () => this.#failWorker(new Error("Browser KataGo worker sent an unreadable message."));
      const forceCpu = this.forceCpu || mode === "human";
      this.onStatus(mode === "human"
        ? "Starting KataGo in CPU/Eigen mode for Human SL metadata support…"
        : "Starting the local KataGo WebAssembly worker and neural network…");
      const ready = await this.#request("init", {
        netFile: new URL(manifest.model, this.baseUrl).href,
        boardSize: n,
        wasmBinary,
        forceCpu,
        fp16: false,
        optimism: 0,
        netSha256: manifest.sha256?.model,
      }, [wasmBinary]);
      this.boardSize = n;
      this.workerMode = mode;
      this.backend = ready.backend;
      this.modelVersion = ready.version;
      this.manifest = manifest;
      this.humanModelLoaded = false;
      if (mode === "human" && !String(this.backend).toLowerCase().includes("cpu"))
        throw new Error("Human SL needs the Eigen CPU backend because the current WebGPU path does not support SGF metadata.");
      this.onStatus(`Browser KataGo ready · ${this.backend} · model v${this.modelVersion}${mode === "human" ? " · Human SL-capable worker" : ""}`);
      return { backend: this.backend, modelVersion: this.modelVersion, mode };
    })();
    try { return await this.initializing; }
    catch (error) { this.close(); throw error; }
    finally { this.initializing = null; }
  }

  async #ensureHumanModel() {
    if (this.humanModelLoaded) return;
    const manifest = this.manifest;
    if (!manifest?.humanModel || !manifest?.sha256?.humanModel)
      throw new Error("Human SL model is not listed in engine-assets.json. Rebuild and redeploy the site.");
    const deviceMemory = Number(globalThis.navigator?.deviceMemory);
    const memoryWarning = Number.isFinite(deviceMemory) && deviceMemory > 0 && deviceMemory <= 4
      ? ` This browser reports approximately ${deviceMemory} GB device memory; Human SL may fail to allocate its larger CPU model. Standard KataGo remains available.`
      : " The Human SL model needs substantially more memory than the standard 10-block model.";
    this.onStatus({ progress: true, state: "downloading-human-model", bytes: Number(manifest.humanModelBytes || 0), message: `Downloading the optional 99 MB Human SL model (one time per browser profile)…${memoryWarning}` });
    const result = await this.#request("load-human", {
      url: new URL(manifest.humanModel, this.baseUrl).href,
      sha256: manifest.sha256.humanModel,
      modelId: manifest.humanModelId,
    });
    this.humanModelLoaded = true;
    this.onStatus(`Human SL model loaded and SHA-256 verified · ${result.modelId || manifest.humanModelId}`);
  }

  async analyzeHumanPolicy(position, { rank = "5k", era = "modern" } = {}) {
    // Validate first: malformed rank/style choices must never trigger a large download.
    const profile = resolveHumanSLProfile(rank, era);
    await this.initialize(position.boardSize, { mode: "human" });
    await this.#ensureHumanModel();
    const result = await this.#request("human-policy", {
      boardSize: position.boardSize,
      stones: position.stones,
      initialToPlay: position.initialToPlay,
      toPlay: position.toPlay,
      moves: position.moves,
      komi: position.komi,
      rules: position.rules || "japanese",
      handicap: Number(position.handicap || 0),
      profile,
    });
    const policy = result.policy instanceof Float32Array ? result.policy : new Float32Array(result.policy || []);
    if (policy.length !== position.boardSize * position.boardSize + 1)
      throw new Error("Human SL worker returned a policy with the wrong board size.");
    return { ...result, policy, profile, modelId: this.manifest?.humanModelId };
  }

  async searchHuman(position, options = {}) {
    const settings = options.settings || resolveBrowserKataGoSettings(options);
    // Validate rank and era before starting the worker or doing the safety search.
    const humanProfile = resolveHumanSLProfile(options.rank || "5k", options.era || "modern");
    await this.initialize(position.boardSize, { mode: "human" });
    // KataGo's own recommendation: use >50 standard-search visits to prevent a
    // weaker Human SL profile from passing too early, then sample the Human policy.
    const safetySettings = {
      visits: Math.max(64, Number(settings.visits) || 64),
      ms: Math.max(8000, Number(settings.ms) || 8000),
      threads: Math.min(4, Math.max(1, Number(settings.threads) || 1)),
      strength: { visits: 0, temp: 0, policyTemp: 1 },
    };
    await this.#request("strength", safetySettings.strength);
    this.onStatus(`Human SL pass-safety search · at least 64 visits requested · ${safetySettings.threads} CPU threads…`);
    const safety = await this.#request("search", {
      boardSize: position.boardSize, stones: position.stones, initialToPlay: position.initialToPlay,
      toPlay: position.toPlay, moves: position.moves, komi: position.komi,
      rules: position.rules || "japanese", handicap: Number(position.handicap || 0),
      visits: safetySettings.visits, ms: safetySettings.ms, threads: safetySettings.threads, noPonder: true,
    });
    if (!Number.isInteger(Number(safety.nv)) || Number(safety.nv) < 51)
      throw new Error(`KataGo's pass-safety search returned only ${Number(safety.nv) || 0} visits; refusing to make a Human SL move or pass without the recommended >50-visit check.`);
    if (Number(safety.best) === -1)
      return { ...safety, mode: "human", best: -1, humanPassGuard: true, humanProfile, humanModelLoaded: this.humanModelLoaded };
    const human = await this.analyzeHumanPolicy(position, { rank: options.rank || "5k", era: options.era || "modern" });
    const best = sampleHumanSLMove(human.policy, position.boardSize, { random: options.random || Math.random, allowPass: false });
    return { ...safety, best, mode: "human", humanStyle: true, humanProfile: human.profile, humanPolicy: human.policy, humanModelLoaded: true, humanPassGuard: false };
  }

  #failWorker(error) {
    for (const pending of this.pending.values()) { clearTimeout(pending.timer); pending.reject(error); }
    this.pending.clear();
    this.worker?.terminate(); this.worker = null; this.boardSize = null; this.workerMode = null;
    this.manifest = null; this.humanModelLoaded = false;
    this.onStatus(`Browser KataGo stopped: ${error.message}`);
  }

  async search(position, options = {}) {
    await this.initialize(position.boardSize);
    const settings = options.settings || resolveBrowserKataGoSettings(options);
    const strength = settings.strength || resolveBrowserKataGoSettings(options).strength;
    await this.#request("strength", strength);
    const result = await this.#request("search", {
      boardSize: position.boardSize,
      stones: position.stones,
      initialToPlay: position.initialToPlay,
      toPlay: position.toPlay,
      moves: position.moves,
      komi: position.komi,
      rules: position.rules || "japanese",
      handicap: Number(position.handicap || 0),
      visits: settings.visits,
      ms: settings.ms,
      threads: settings.threads,
      noPonder: Boolean(options.noPonder),
    });
    return result;
  }

  async stop() {
    if (!this.worker) return;
    try { await this.#request("stop"); }
    catch (error) { this.onStatus(`Browser KataGo stop request failed: ${error.message}`); }
  }

  close() {
    this.worker?.terminate(); this.worker = null; this.boardSize = null; this.workerMode = null;
    this.manifest = null; this.humanModelLoaded = false;
    for (const pending of this.pending.values()) { clearTimeout(pending.timer); pending.reject(new Error("Browser KataGo worker was closed.")); }
    this.pending.clear(); this.backend = null; this.modelVersion = null;
  }
}
