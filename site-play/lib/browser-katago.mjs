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

/**
 * KataGo's default human-imitation temperature: use the raw Human SL policy
 * without sharpening/flattening it, then sample proportionally to its weights.
 */
export const HUMAN_SL_DEFAULT_POLICY_TEMPERATURE = 1.0;
export const HUMAN_SL_DEFAULT_VISITS = 1;
export const HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS = Object.freeze({ visits: 64, timeMs: 8000, threads: 8 });

/** Sample one board move from KataGo's raw Human SL policy, optionally allowing pass. */
export function sampleHumanSLMove(policy, boardSize, { random = Math.random, allowPass = false, temperature = HUMAN_SL_DEFAULT_POLICY_TEMPERATURE } = {}) {
  const n = Number(boardSize), expected = n * n + 1;
  if (![9, 13, 19].includes(n) || !policy || policy.length !== expected)
    throw new Error(`Human SL policy must contain ${expected} probabilities for a ${n}x${n} board (plus pass).`);
  if (typeof random !== 'function') throw new Error('Human SL move sampler requires a random-number function.');
  const policyTemperature = Number(temperature);
  if (!Number.isFinite(policyTemperature) || policyTemperature <= 0 || policyTemperature > 10)
    throw new Error('Human SL policy temperature must be greater than 0 and at most 10.');
  const limit = allowPass ? expected : expected - 1;
  const weights = new Float64Array(limit);
  let total = 0;
  for (let i = 0; i < limit; i++) {
    const value = Number(policy[i]);
    if (!Number.isFinite(value) || value < 0) throw new Error(`Human SL returned an invalid policy probability at index ${i}.`);
    // T=1 is the documented full-temperature behavior: retain raw model
    // probabilities exactly. Other values are available for future experiments.
    const weight = policyTemperature === 1 ? value : value === 0 ? 0 : Math.pow(value, 1 / policyTemperature);
    weights[i] = weight;
    total += weight;
  }
  if (!Number.isFinite(total) || total <= 0) throw new Error('Human SL returned no probability for a legal non-pass move.');
  const draw = Math.min(0.9999999999999999, Math.max(0, Number(random()))) * total;
  let cumulative = 0;
  for (let i = 0; i < limit; i++) {
    cumulative += weights[i];
    if (draw < cumulative && weights[i] > 0) return i;
  }
  for (let i = limit - 1; i >= 0; i--) if (weights[i] > 0) return i;
  throw new Error('Human SL policy sampling failed unexpectedly.');
}

const STANDARD_NETWORK_FORMATS = Object.freeze({
  b6c96: Object.freeze({ format: "katago-text-gzip", file: "model-b10c128.txt.gz", minModelVersion: 0 }),
  b10c128: Object.freeze({ format: "katago-text-gzip", file: "model-b10c128.txt.gz", minModelVersion: 0 }),
  tf3b11c768: Object.freeze({ format: "katago-binary-gzip", file: "model-tf3-b11c768.bin.gz", minModelVersion: 17 }),
  b18c384nbt: Object.freeze({ format: "katago-binary-gzip", file: "model-b18c384nbt.bin.gz", minModelVersion: 14 }),
  b20c256: Object.freeze({ format: "katago-binary-gzip", file: "model-b20c256x2.bin.gz", minModelVersion: 8 }),
  b28c512nbt: Object.freeze({ format: "katago-binary-gzip", file: "model-b28c512nbt.bin.gz", minModelVersion: 15 }),
  b40c768nbt: Object.freeze({ format: "katago-binary-gzip", file: "model-b40c768nbt.bin.gz", minModelVersion: 15 }),
});

export const BROWSER_KATAGO_STRENGTHS = Object.freeze({
  // Presets tune move selection, not the independently configured visit/time budgets.
  // The old hard cap silently overrode a saved Visits field (450 -> 250 under Casual).
  beginner: Object.freeze({ label: "Beginner", chosenMoveTemp: 0.45, policyTemp: 1.35 }),
  casual: Object.freeze({ label: "Casual", chosenMoveTemp: 0.25, policyTemp: 1.18 }),
  club: Object.freeze({ label: "Club", chosenMoveTemp: 0.10, policyTemp: 1.07 }),
  strong: Object.freeze({ label: "Strong", chosenMoveTemp: 0.025, policyTemp: 1.0 }),
  maximum: Object.freeze({ label: "Maximum", chosenMoveTemp: 0, policyTemp: 1.0 }),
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
  // KataGo's territory rules enter their cleanup phase after two consecutive
  // passes. Under AGA, those passes are a provisional score offer; the players
  // may resume under Rule 10, and a later pair may end the dispute. Feeding an
  // earlier AGA pass pair to KataGo would therefore make its cleanup state
  // disagree with the application's still-live game. Remove each complete,
  // alternating AGA pass pair from the engine replay. The pair leaves the board
  // and side-to-play unchanged, so removing both plies preserves the position.
  // Process non-overlapping pairs: for a W-B-W ending, the first W-B pair is
  // the endgame offer and the final W pass is the separate Rule 11 move.
  const omittedAgaPassNodes = new Set();
  if (rules === "aga-territory" || rules === "aga-area") {
    const isPass = node => node && (node.move === null || node.pass === true);
    for (let i = 0; i + 1 < path.length;) {
      const first = path[i], second = path[i + 1];
      if (isPass(first) && isPass(second) && first.color !== second.color) {
        omittedAgaPassNodes.add(first.id);
        omittedAgaPassNodes.add(second.id);
        i += 2;
      } else i++;
    }
  }
  let replay = root.board.map(row => [...row]);
  let expectedColor = root.nextColor;
  let koBanSignature = null;
  const moves = [];
  for (const node of path) {
    if (node.color !== expectedColor) throw new Error("The selected SGF branch has inconsistent move colours; KataGo analysis was stopped.");
    const move = node.move === null ? null : [...node.move];
    const applied = applyGoMove(replay, node.color, move, koBanSignature);
    replay = applied.board;
    koBanSignature = applied.koBanSignature;
    if (boardSignature(replay) !== boardSignature(node.board)) throw new Error("The selected SGF branch does not replay to its stored board; refusing to analyze a desynchronized tree.");
    expectedColor = otherColor(expectedColor);
    if (!omittedAgaPassNodes.has(node.id))
      moves.push({ loc: move === null ? -1 : move[0] * n + move[1], col: node.color === "B" ? 1 : 2 });
  }
  if (expectedColor !== selected.nextColor || boardSignature(replay) !== boardSignature(selected.board))
    throw new Error("The selected SGF node does not match its move history; refusing to analyze it.");
  const komiValue = Number(komi);
  if (!Number.isFinite(komiValue) || komiValue < -100 || komiValue > 100) throw new Error("Komi must be a finite value between -100 and 100.");
  if (!["japanese", "chinese", "aga-territory", "aga-area"].includes(String(rules))) throw new Error("Rules must be Japanese, Chinese, AGA Territory or AGA Area.");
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

export function resolveBrowserKataGoSettings({ strength = "casual", visits = 500, timeMs = 12000, threads = 8 } = {}) {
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
    strength: { visits: 0, temp: preset.chosenMoveTemp, policyTemp: preset.policyTemp },
    strengthLabel: preset.label,
  };
}

export function kataGoIndexToMove(index, boardSize) {
  if (index === -1 || index === null || index === undefined) return null;
  const loc = Number(index), n = Number(boardSize);
  if (!Number.isInteger(loc) || !Number.isInteger(n) || loc < 0 || loc >= n * n) throw new Error(`KataGo returned an invalid move index: ${String(index)}.`);
  return [Math.floor(loc / n), loc % n];
}

function assertHumanSLRuntimeManifest(manifest) {
  if (manifest?.humanSLSearchApiVersion !== "dual-evaluator-human-search-v3-restorable" ||
      Number(manifest?.humanSLPolicySymmetrySamples) !== 2 || manifest?.humanSLDefaultMode !== "raw-policy-t1") {
    throw new Error("Human SL requires the lazy dual-evaluator search and two-symmetry raw-policy runtime. The installed engine is older or incomplete; rebuild with ./tools/setup_browser_katago.sh before selecting Human SL. Standard KataGo does not require this optional API.");
  }
}

function assertHumanModelEntry(manifest) {
  const id = String(manifest?.humanModelId || "");
  const file = String(manifest?.humanModel || "");
  const bytes = Number(manifest?.humanModelBytes);
  const sha = String(manifest?.sha256?.humanModel || "");
  const metaEncoder = Number(manifest?.humanModelMetaEncoderVersion ?? 1);
  const builtIn = id === "humanSL" || id === "b18c384nbt-humanv0";
  if (!(builtIn || /^import-[a-f0-9]{24}$/i.test(id)) || !/^[A-Za-z0-9._-]+\.bin\.gz$/i.test(file) ||
      !Number.isSafeInteger(bytes) || bytes <= 0 || !/^[a-f0-9]{64}$/i.test(sha) || metaEncoder !== 1)
    throw new Error("This deployment has no verified, supported Human SL model entry. Import a compatible B18/C384 Human SL v15 model or rebuild the browser assets.");
  if (builtIn && (file !== "b18c384nbt-humanv0.bin.gz" || bytes !== 99066230 ||
      sha !== "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"))
    throw new Error("The built-in Human SL network fingerprint does not match the verified release model.");
  return true;
}

export class BrowserKataGo {
  constructor({ baseUrl = "engine/", onStatus = () => {}, WorkerImpl = globalThis.Worker, fetchImpl = globalThis.fetch, forceCpu = !new URLSearchParams(globalThis.location?.search || "").has("webgpu") } = {}) {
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
    this.activeNetworkId = null;
    this.humanModelLoaded = false;
    this.workerSupportsHumanSL = false;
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

    // Human SL's direct policy and B6 pass guard both run on the Eigen CPU
    // backend. A standard game may already have initialized that same CPU
    // worker (the default deployment), and its patched worker contains the
    // Human SL handlers even in standard mode. Reuse it rather than tearing
    // down and bootstrapping a second 14-worker Emscripten pthread pool on the
    // first Human SL turn. A WebGPU worker is never reused for Human SL.
    if (this.worker && this.boardSize === n && this.workerMode === "standard" && mode === "human" &&
        /cpu|eigen/i.test(String(this.backend || ""))) {
      // A worker initialized for ordinary KataGo can be reused only when its
      // manifest advertises the new dual-evaluator/two-symmetry Human SL ABI.
      // Older standard engines (including the v2.0.5 10-worker runtime) remain
      // perfectly usable for ordinary play but must not be silently reused here.
      assertHumanSLRuntimeManifest(this.manifest);
      if (!this.workerSupportsHumanSL)
        throw new Error("The initialized standard KataGo worker does not expose the current lazy Human SL worker handlers. Rebuild the browser engine assets before selecting Human SL.");
      assertHumanModelEntry(this.manifest);
      this.workerMode = "human";
      this.humanModelLoaded = false;
      this.onStatus("Reusing the initialized Eigen CPU KataGo worker for Human SL; keeping the existing pthread pool running…");
      return { backend: this.backend, modelVersion: this.modelVersion, mode };
    }
    if (this.worker) this.close();
    if (!this.WorkerImpl) throw new Error("This browser does not support Web Workers.");
    if (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer === "undefined")
      throw new Error("Browser KataGo's real threaded search requires HTTPS (or localhost) plus COOP: same-origin and COEP: require-corp response headers. Deploy site-browser/_headers on a host that supports these headers. Choose a host that provides cross-origin isolation to use threaded search.");
    this.initializing = (async () => {
      const manifestResponse = await this.#fetchAsset("engine-assets.json");
      const manifest = await manifestResponse.json();
      if (manifest?.engine !== "KataGo WebGPU" || manifest?.threadedSearch !== true || manifest?.modelId !== "g170e-b10c128-s1141046784-d204142634")
        throw new Error("The installed browser engine manifest is missing, uses an unexpected standard model, or is not the supported threaded KataGo build.");
      if (manifest?.rulesApiVersion !== "japanese-chinese-aga-v2")
        throw new Error("This browser engine predates the four-ruleset API (Japanese, Chinese, AGA area and AGA territory). Rebuild with this release using tools/setup_browser_katago.sh before using the Play site.");
      if (manifest?.ownershipApiVersion !== "tree-direct-nn-v2")
        throw new Error("This browser engine does not expose the tree-averaged ownership API required for territory and AI-assisted scoring. Rebuild with this release using tools/setup_browser_katago.sh.");
      const threadBudget = manifest?.threadPoolBudget || {};
      const poolSize = Number(manifest?.pthreadPoolSize);
      const searchThreadsMax = Number(manifest?.searchThreadsMax);
      if (!Number.isFinite(poolSize) || poolSize < 10 || searchThreadsMax !== 8)
        throw new Error("The installed Browser KataGo standard engine has an incompatible pthread/search-thread budget. Rebuild with tools/setup_browser_katago.sh (at least 10 pthread workers and a maximum of 8 search threads).");
      // v2.0.5's 10-worker runtime is sufficient for ordinary one-evaluator
      // KataGo. The 14-worker budget and new native Human SL ABI are required
      // only when the user actually selects Human SL.
      if (mode === "human") {
        assertHumanSLRuntimeManifest(manifest);
        if (poolSize !== 14 || Number(threadBudget.minimumRequiredWorkers) !== 12 || Number(threadBudget.poolSize) !== 14)
          throw new Error("Human SL requires the 14-worker pthread pool (12 minimum) and a maximum of 8 search threads. Rebuild with ./tools/setup_browser_katago.sh before selecting Human SL.");
      }
      if (manifest?.pthreadWorkerBootstrap !== "module-url-v1")
        throw new Error("This browser engine has the old pthread bootstrap that recursively launches kata-worker.js. Rebuild with this release using tools/setup_browser_katago.sh so pthreads launch kataeval-mt.js directly.");
      // The static engine build keeps the g170 B10 text-float file as its
      // manifest baseline. The Play service worker substitutes the selected
      // cached network and changes both filename and format. TF3 must remain
      // binary gzip so KataGo's filename-selected binary parser is used.
      const activeNetworkId = manifest?.activeModelId || "b10c128";
      const registeredNetwork = STANDARD_NETWORK_FORMATS[activeNetworkId];
      const customNetwork = /^import-[a-f0-9]{24}$/i.test(String(activeNetworkId)) ? manifest?.activeNetwork : null;
      const expectedNetwork = registeredNetwork || (customNetwork && {
        format: customNetwork.format, file: customNetwork.file,
        minModelVersion: Number(customNetwork.minModelVersion || 0),
      });
      if (!expectedNetwork || manifest?.modelFormat !== expectedNetwork.format || manifest?.model !== expectedNetwork.file ||
          (customNetwork && customNetwork.id !== activeNetworkId))
        throw new Error(`The selected KataGo network ${activeNetworkId} has an unexpected model format or filename. Expected ${expectedNetwork?.format || "a supported model format"} / ${expectedNetwork?.file || "a supported model file"}. Download or import a compatible network again.`);
      if (!manifest.sha256?.model || !/^[a-f0-9]{64}$/i.test(String(manifest.sha256.model)))
        throw new Error(`The selected KataGo network ${activeNetworkId} has no valid SHA-256 fingerprint. Download it again from Networks.`);
      for (const key of ["worker", "module", "wasm", "model"]) {
        if (typeof manifest[key] !== "string" || !manifest[key] || manifest[key].includes("/") || manifest[key].includes("\\"))
          throw new Error(`The Browser KataGo manifest has an unsafe ${key} asset path.`);
      }
      if (mode === "human") assertHumanModelEntry(manifest);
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
      if (expectedNetwork.format === "katago-binary-gzip" &&
          (manifest.standardModelLoader !== "suffix-aware-v1" ||
           !workerText.includes("function standardModelPath(netFile, netFormat)") ||
           !workerText.includes("katago-binary-gzip") ||
           !workerText.includes("katago-text-gzip") ||
           !workerText.includes("M.FS.writeFile(modelPath") ||
           !workerText.includes("[modelPath, N]")))
        throw new Error("The installed Browser KataGo worker still forces standard networks through the text-float loader. Run python3 tools/patch_existing_browser_katago_assets.py from the project root (no WASM rebuild required), then restart the server and reload.");
      if (mode === "human" &&
          (!workerText.includes("load-human") || !workerText.includes("human-policy") ||
           !workerText.includes("kgeSetHumanSLSearch") || !workerText.includes("policySymmetrySamples: 2")))
        throw new Error("Human SL requires the current lazy dual-evaluator worker API and two-symmetry raw-policy implementation. Rebuild the browser engine assets before selecting Human SL. Standard KataGo does not require these handlers.");
      if (!workerText.includes("kgeSetWantOwnership") ||
          !workerText.includes("ownership: nOwn > 0 ? M.HEAPF32.slice"))
        throw new Error("The installed KataGo worker does not implement the native per-request tree-ownership ABI. Rebuild the browser engine assets before using territory or score estimation.");
      if (!workerText.includes("req.owner ? oPtr : 0") ||
          !workerText.includes("owner: req.owner ? M.HEAPF32.slice"))
        throw new Error("The installed KataGo worker lacks the direct neural ownership fallback. Rebuild the Browser KataGo assets with ./tools/setup_browser_katago.sh before estimating territory or score.");
      if (!workerText.includes("pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl") ||
          !workerText.includes("new URL('kataeval-mt.js', self.location.href).href") ||
          !jsText.includes('Module["pthreadMainScriptUrlOrBlob"]||_scriptName'))
        throw new Error("The installed KataGo pthread bootstrap is inconsistent: the wrapper and Emscripten module must both point pthread workers at kataeval-mt.js. Rebuild the Browser KataGo assets with ./tools/setup_browser_katago.sh.");
      this.workerSupportsHumanSL = workerText.includes("load-human") && workerText.includes("human-policy") &&
        workerText.includes("kgeSetHumanSLSearch") && workerText.includes("policySymmetrySamples: 2");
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
        netFormat: manifest.modelFormat,
      }, [wasmBinary]);
      const modelVersion = Number(ready.version);
      if (expectedNetwork.minModelVersion > 0 && modelVersion < expectedNetwork.minModelVersion)
        throw new Error(`${activeNetworkId} requires KataGo model version ${expectedNetwork.minModelVersion} or newer for this network architecture; the installed WebAssembly engine loaded model version ${modelVersion}. Rebuild Browser KataGo with a runtime that supports this model version using ./tools/setup_browser_katago.sh.`);
      this.boardSize = n;
      this.workerMode = mode;
      this.backend = ready.backend;
      this.modelVersion = modelVersion;
      this.manifest = manifest;
      const minimumVersion = Number(expectedNetwork.minModelVersion || manifest.modelMinVersion || 0);
      if (modelVersion < minimumVersion)
        throw new Error(`${activeNetworkId} requires KataGo model version ${minimumVersion} or newer; the installed WebAssembly engine loaded v${modelVersion}. Rebuild with tools/setup_browser_katago.sh.`);
      this.activeNetworkId = activeNetworkId;
      this.humanModelLoaded = false;
      if (mode === "human" && !String(this.backend).toLowerCase().includes("cpu"))
        throw new Error("Human SL needs the Eigen CPU backend because the current WebGPU path does not support SGF metadata.");
      this.onStatus(`Browser KataGo ready · ${activeNetworkId} · ${this.backend} · model v${this.modelVersion}${mode === "human" ? " · Human SL-capable worker" : ""}`);
      return { backend: this.backend, modelVersion: this.modelVersion, mode, networkId: activeNetworkId };
    })();
    try { return await this.initializing; }
    catch (error) {
      this.close();
      const message = String(error?.message || error);
      // Capability checks can succeed even though adapter/device creation or
      // Emscripten's nested pthread bootstrap later fails. Retry that *startup*
      // failure once with Eigen CPU, just as search-time GPU validation failures
      // are retried below. Never loop: forceCpu stays latched for this instance.
      const gpuStartupFailure = /webgpu|gpu|adapter|device|command buffer|validation|uncaptured|pthread|worker pool/i.test(message);
      if (!this.forceCpu && mode === "standard" && gpuStartupFailure) {
        this.forceCpu = true;
        this.initializing = null;
        this.onStatus(`WebGPU initialization failed (${message}). Retrying once with the safe Eigen CPU backend…`);
        return await this.initialize(n, { mode });
      }
      throw error;
    } finally { this.initializing = null; }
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
    this.onStatus({ progress: true, state: "downloading-human-model", bytes: Number(manifest.humanModelBytes || 0), message: `Loading the selected Human SL model (one time per browser profile)…${memoryWarning}` });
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
    // One logical raw-policy query, averaged over two model symmetries as the
    // official guide recommends. No MCTS/utility move selection is involved.
    return { ...result, policy, profile, modelId: this.manifest?.humanModelId,
      policyQueries: 1, policySymmetrySamples: 2, policyEvaluations: 2,
      policyTemperature: HUMAN_SL_DEFAULT_POLICY_TEMPERATURE };
  }

  async searchHuman(position, options = {}) {
    const settings = options.settings || resolveBrowserKataGoSettings({
      ...options,
      visits: options.visits ?? HUMAN_SL_DEFAULT_VISITS,
      timeMs: options.timeMs ?? 12000,
      threads: options.threads ?? 8,
    });
    const humanVisits = Number(settings.visits ?? HUMAN_SL_DEFAULT_VISITS);
    if (!Number.isInteger(humanVisits) || humanVisits < 1 || humanVisits > 100000)
      throw new Error("Human SL visits must be an integer from 1 to 100000.");
    const humanProfile = resolveHumanSLProfile(options.rank || "5k", options.era || "modern");
    await this.initialize(position.boardSize, { mode: "human" });
    await this.#ensureHumanModel();

    if (humanVisits > 1) {
      // Higher-visit Human SL uses KataGo's native dual-evaluator search. The
      // Human network guides weightless root exploration, while KataGo's value
      // model filters candidates. This is the documented stronger mode for
      // profiles where a single raw human-policy inference is not strong enough.
      await this.#request("strength", { visits: 0, temp: 1.0, policyTemp: 1.0 });
      this.onStatus(`Human SL strength-guided search · ${humanProfile} · ${humanVisits} visits · human-policy exploration…`);
      const result = await this.#request("search", {
        boardSize: position.boardSize, stones: position.stones,
        initialToPlay: position.initialToPlay, toPlay: position.toPlay,
        moves: position.moves, komi: position.komi, rules: position.rules || "japanese",
        handicap: Number(position.handicap || 0), visits: humanVisits,
        ms: Number(settings.ms) || 12000, threads: Number(settings.threads) || 8,
        noPonder: true, humanSLProfile: humanProfile, humanSLStrong: true,
      });
      const completedVisits = Number(result.nv);
      const best = Number(result.best);
      if (!Number.isInteger(completedVisits) || completedVisits < 1)
        throw new Error(`Native Human SL search completed without a usable visit (${Number(result.nv) || 0}); refusing to commit a move.`);
      if (!Number.isInteger(best) || best < -1 || best >= position.boardSize * position.boardSize)
        throw new Error(`Native Human SL search returned an invalid move index: ${String(result.best)}.`);
      return { ...result, nv: completedVisits, best, mode: "human", humanStyle: true, humanGuidedSearch: true,
        humanProfile, requestedHumanVisits: humanVisits, humanModelLoaded: true };
    }

    // Pure imitation: one logical raw Human SL policy query (2-symmetry average) at T=1. A separate
    // standard B6 search (>50 visits) is only a pass-safety check, as recommended
    // by KataGo; it never selects a non-pass move.
    const safetySettings = {
      visits: HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS.visits,
      ms: HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS.timeMs,
      threads: HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS.threads,
      strength: { visits: 0, temp: 0, policyTemp: 1 },
    };
    await this.#request("strength", safetySettings.strength);
    this.onStatus(`Human SL imitation · ${humanProfile} · raw policy averaged over 2 symmetries · T=1 · B6/C96 ${safetySettings.visits}-visit pass-safety check…`);
    const safety = await this.#request("search", {
      boardSize: position.boardSize, stones: position.stones,
      initialToPlay: position.initialToPlay, toPlay: position.toPlay,
      moves: position.moves, komi: position.komi, rules: position.rules || "japanese",
      handicap: Number(position.handicap || 0), visits: safetySettings.visits,
      ms: safetySettings.ms, threads: safetySettings.threads, noPonder: true,
      // Explicitly leave optional dual-evaluator mode before this standard
      // B6 pass check; the native layer restores the simple KataGo AsyncBot.
      humanSLStrong: false,
    });
    const passSafetyVisits = Number(safety.nv);
    const safetyBest = Number(safety.best);
    if (!Number.isInteger(passSafetyVisits) || passSafetyVisits < 1)
      throw new Error(`KataGo's pass-safety search returned ${Number(safety.nv) || 0} visits; refusing to make a Human SL move because the search did not complete a usable result.`);
    if (!Number.isInteger(safetyBest) || safetyBest < -1 || safetyBest >= position.boardSize * position.boardSize)
      throw new Error(`KataGo's pass-safety search returned an invalid best-move index: ${String(safety.best)}.`);
    // KataGo recommends >50 visits before trusting a *pass* recommendation.
    // This search is not allowed to select ordinary moves: those always come
    // from the raw Human SL policy below. A time-limited safety search that has
    // fewer than 51 visits may still safely decline to pass; it must not block
    // the Human SL move. If it suggests pass too early, ignore that suggestion
    // and sample a legal non-pass move from Human SL instead.
    const passSuggested = safetyBest === -1;
    const passConfirmed = passSuggested && passSafetyVisits > 50;
    if (passConfirmed)
      return { ...safety, mode: "human", best: -1, humanPassGuard: true,
        humanProfile, requestedHumanVisits: 1, passSafetyVisits,
        humanPassGuardConfirmed: true, humanModelLoaded: true };
    const human = await this.analyzeHumanPolicy(position, { rank: options.rank || "5k", era: options.era || "modern" });
    const best = sampleHumanSLMove(human.policy, position.boardSize, {
      random: options.random || Math.random, allowPass: false,
      temperature: HUMAN_SL_DEFAULT_POLICY_TEMPERATURE,
    });
    return { ...safety, best, mode: "human", humanStyle: true, humanProfile: human.profile,
      requestedHumanVisits: 1, passSafetyVisits, humanPassGuard: false,
      humanPassGuardCandidate: passSuggested,
      humanPassGuardInsufficientVisits: passSuggested && !passConfirmed,
      humanPolicy: human.policy,
      humanPolicyQueries: human.policyQueries, humanPolicySymmetrySamples: human.policySymmetrySamples,
      humanPolicyEvaluations: human.policyEvaluations, humanPolicyTemperature: human.policyTemperature,
      humanModelLoaded: true, humanPassGuard: false };
  }

  #failWorker(error) {
    for (const pending of this.pending.values()) { clearTimeout(pending.timer); pending.reject(error); }
    this.pending.clear();
    this.worker?.terminate(); this.worker = null; this.boardSize = null; this.workerMode = null;
    this.manifest = null; this.humanModelLoaded = false; this.workerSupportsHumanSL = false;
    this.onStatus(`Browser KataGo stopped: ${error.message}`);
  }

  async evaluateOwnership(position) {
    // kgePollAll's tree map is a best-effort snapshot: it is available only after
    // the current tree has owner-bearing NN evaluations. The same worker already
    // exposes kgeEvalSeqKata's direct NN ownership head via evalPos(req.owner).
    // Use that exact model output as a reliable fallback instead of failing the
    // territory tool when a search snapshot contains no ownership buffer.
    await this.initialize(position.boardSize);
    const result = await this.#request("eval", {
      boardSize: position.boardSize,
      stones: position.stones,
      initialToPlay: position.initialToPlay,
      toPlay: position.toPlay,
      moves: position.moves,
      komi: position.komi,
      rules: position.rules || "japanese",
      handicap: Number(position.handicap || 0),
      owner: true,
      wantOwnership: false,
    });
    const ownership = result.owner instanceof Float32Array
      ? result.owner
      : new Float32Array(result.owner || []);
    const expected = position.boardSize * position.boardSize;
    if (ownership.length !== expected)
      throw new Error(`KataGo's direct neural ownership evaluation returned ${ownership.length} values; expected ${expected}. Rebuild the Browser KataGo worker assets.`);
    for (let i = 0; i < ownership.length; i++) {
      if (!Number.isFinite(ownership[i]) || ownership[i] < -1.001 || ownership[i] > 1.001)
        throw new Error(`KataGo's direct neural ownership evaluation returned an invalid value at intersection ${i}.`);
    }
    return { ...result, ownership, ownershipSource: "direct-neural" };
  }

  async #searchOnce(position, options, settings) {
    await this.initialize(position.boardSize);
    const allowedRootMoves = Array.isArray(options.allowedRootMoves) ? options.allowedRootMoves : [];
    const boardAreaSize = position.boardSize * position.boardSize;
    if (allowedRootMoves.length) {
      if (allowedRootMoves.length > boardAreaSize || allowedRootMoves.some(loc =>
        !Number.isInteger(loc) || loc < 0 || loc >= boardAreaSize))
        throw new Error("Board-area analysis contains an invalid intersection list.");
      if (this.manifest?.areaOfInterestApiVersion !== "one-ply-root-allow-moves-v1")
        throw new Error("Board-area analysis needs the native KataGo area-of-interest API. Rebuild and redeploy Browser KataGo with ./tools/setup_browser_katago.sh; the installed WASM engine is older than this feature.");
    }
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
      wantOwnership: Boolean(options.wantOwnership),
      // Optional KataGo-native area-of-interest restriction: only these flat
      // board locations are allowed at the root. Later search plies are free.
      allowedRootMoves,
    });
    if (options.wantOwnership) {
      let ownership = result.ownership instanceof Float32Array
        ? result.ownership
        : new Float32Array(result.ownership || []);
      const expected = position.boardSize * position.boardSize;
      const valid = ownership.length === expected && [...ownership].every(value =>
        Number.isFinite(value) && value >= -1.001 && value <= 1.001);
      if (valid) {
        result.ownershipSource = "tree-averaged";
      } else {
        const missingCount = ownership.length;
        this.onStatus(`Search ownership snapshot unavailable (${missingCount}/${expected} intersections). Requesting the same network's direct ownership head…`);
        const direct = await this.evaluateOwnership(position);
        ownership = direct.ownership;
        result.ownershipSource = direct.ownershipSource;
        result.ownershipFallbackReason = `Tree snapshot contained ${missingCount} of ${expected} ownership values.`;
      }
      result.ownership = ownership;
    }
    return result;
  }

  async search(position, options = {}) {
    const settings = options.settings || resolveBrowserKataGoSettings(options);
    await this.initialize(position.boardSize);
    try {
      return await this.#searchOnce(position, options, settings);
    } catch (error) {
      // A WebGPU device can pass capability checks yet fail later during command
      // validation. Opt-in GPU searches get one replay on the safe Eigen backend.
      const message = String(error?.message || error);
      const gpuFailure = /webgpu|gpu|command buffer|validation|device lost|uncaptured|pthread|worker pool|worker crashed|message deserialization/i.test(message);
      if (this.forceCpu || !gpuFailure) throw error;
      this.onStatus(`WebGPU search failed (${message}). Reinitializing with the safe Eigen CPU backend and retrying once…`);
      this.forceCpu = true;
      this.close();
      return this.#searchOnce(position, options, settings);
    }
  }

  async stop() {
    if (!this.worker) return;
    try { await this.#request("stop"); }
    catch (error) { this.onStatus(`Browser KataGo stop request failed: ${error.message}`); }
  }

  close() {
    this.worker?.terminate(); this.worker = null; this.boardSize = null; this.workerMode = null;
    this.manifest = null; this.humanModelLoaded = false; this.workerSupportsHumanSL = false;
    for (const pending of this.pending.values()) { clearTimeout(pending.timer); pending.reject(new Error("Browser KataGo worker was closed.")); }
    this.pending.clear(); this.backend = null; this.modelVersion = null;
  }
}
