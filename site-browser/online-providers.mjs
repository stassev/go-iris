// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Direct browser integrations. No project server, proxy or API key is required.
import { createGameTree, appendGameTreeMove, getGameTreeNode } from "./go-game.mjs";

const OGS = "https://online-go.com";
const OGS_API = `${OGS}/api/v1`;
const OGS_WS = "wss://online-go.com/ws"; // Official raw-JSON Goban realtime protocol.
const TOKEN_KEY = "gbf_ogs_oauth_tokens_v1";
const PKCE_KEY = "gbf_ogs_pkce_v1";

function secureStorage(storage) {
  if (!storage) throw new Error("Session storage is unavailable; OGS authorization cannot be kept safely in this browser tab.");
  return storage;
}
function randomUrlSafe(bytes = 32) {
  const value = new Uint8Array(bytes);
  crypto.getRandomValues(value);
  return btoa(String.fromCharCode(...value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}
async function sha256Base64Url(value) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return btoa(String.fromCharCode(...new Uint8Array(digest))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

export function parseOgsGameId(raw) {
  let url;
  try { url = new URL(String(raw || "")); } catch { throw new Error("Enter a valid OGS game URL, such as https://online-go.com/game/12345678."); }
  if (url.protocol !== "https:" || url.hostname !== "online-go.com") throw new Error("For safety, connect only to https://online-go.com/game/ID.");
  const match = /^\/game\/(?:view\/)?(\d+)(?:\/|$)/.exec(url.pathname);
  if (!match) throw new Error("Live OGS connection requires a live game URL (/game/ID).");
  return Number(match[1]);
}

// OGS Goban's JGOFNumericPlayerColor enum is EMPTY=0, BLACK=1, WHITE=2.
// Keep this translation centralized: the enum is not the application's B/W index.
export function ogsNumericColorToPlayerColor(value) {
  if (value == null || value === 0 || value === "0" || String(value).toLowerCase() === "empty") return null;
  if (value === 1 || value === "1") return "B";
  if (value === 2 || value === "2") return "W";
  if (typeof value === "string") {
    const normalized = value.trim().toLowerCase();
    if (["b", "black"].includes(normalized)) return "B";
    if (["w", "white"].includes(normalized)) return "W";
  }
  throw new Error(`Unsupported OGS player color: ${String(value)}`);
}

export function ogsCoordinateToMove(value, boardSize) {
  if (value == null || value === "pass" || value === "PASS" || value === "..") return null;
  if (typeof value === "string") {
    const v = value.toLowerCase();
    if (v.length !== 2 || !/^[a-s]{2}$/.test(v)) throw new Error(`Unsupported OGS move coordinate: ${value}`);
    const col = v.charCodeAt(0) - 97, row = v.charCodeAt(1) - 97;
    if (col >= boardSize || row >= boardSize) throw new Error(`OGS move ${value} is outside the ${boardSize}×${boardSize} board.`);
    return [row, col];
  }
  if (Array.isArray(value) && value.length >= 2) {
    const [x, y] = value;
    if (x === -1 && y === -1) return null;
    if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= boardSize || y >= boardSize)
      throw new Error(`Unsupported OGS numeric move: ${JSON.stringify(value)}`);
    return [y, x];
  }
  if (typeof value === "object" && Number.isInteger(value.x) && Number.isInteger(value.y)) {
    if (value.x === -1 && value.y === -1) return null;
    return ogsCoordinateToMove([value.x, value.y], boardSize);
  }
  throw new Error(`Unsupported OGS move payload: ${JSON.stringify(value)}`);
}

function setupStringToStones(value, boardSize, stone) {
  const text = String(value || "").toLowerCase();
  if (text.length % 2) throw new Error("OGS initial handicap/setup coordinates are malformed.");
  for (let i = 0; i < text.length; i += 2) {
    const move = ogsCoordinateToMove(text.slice(i, i + 2), boardSize);
    if (!move) continue;
    const [r, c] = move;
    stone(r, c);
  }
}

export function ogsGameDataToTree(data) {
  if (!data || typeof data !== "object") throw new Error("OGS did not provide game data.");
  const width = Number(data.width || data.height), height = Number(data.height || data.width);
  if (width !== height || ![9, 13, 19].includes(width)) throw new Error(`This application supports square 9×9, 13×13 and 19×19 OGS games; received ${width}×${height}.`);
  const n = width;
  const board = Array.from({ length: n }, () => Array(n).fill("."));
  const setup = data.initial_state || {};
  setupStringToStones(setup.black, n, (r, c) => { board[r][c] = "X"; });
  setupStringToStones(setup.white, n, (r, c) => { if (board[r][c] !== ".") throw new Error("OGS initial setup has overlapping black and white stones."); board[r][c] = "O"; });
  const initialColor = String(data.initial_player || "black").toLowerCase().startsWith("w") ? "W" : "B";
  const tree = createGameTree(board, initialColor);
  const moves = Array.isArray(data.moves) ? data.moves : [];
  for (const packed of moves) {
    let coord = packed, explicitColor = null;
    if (Array.isArray(packed)) {
      coord = packed;
      // OGS AdHocPackedMove may include a numeric player color at index 3.
      if (packed.length > 3) explicitColor = ogsNumericColorToPlayerColor(packed[3]);
    } else if (packed && typeof packed === "object") {
      coord = packed.move ?? packed;
      if (packed.color != null) explicitColor = ogsNumericColorToPlayerColor(packed.color);
    }
    const parent = getGameTreeNode(tree);
    const color = explicitColor || parent.nextColor;
    const move = ogsCoordinateToMove(coord, n);
    if (color !== parent.nextColor) throw new Error("OGS game history contains an unexpected move color; refusing to silently desynchronize the board.");
    appendGameTreeMove(tree, color, move, "OGS");
  }
  tree.ogsGameId = Number(data.game_id || data.id || 0);
  tree.ogsGameData = data;
  return tree;
}

export class OgsClient {
  constructor({ clientId, redirectUri, storage = globalThis.sessionStorage, fetchImpl = globalThis.fetch,
    WebSocketImpl = globalThis.WebSocket, onEvent = () => {}, timeoutMs = 20000 } = {}) {
    this.clientId = String(clientId || "").trim();
    this.redirectUri = String(redirectUri || globalThis.location?.href?.split(/[?#]/)[0] || "");
    this.storage = secureStorage(storage);
    this.fetch = fetchImpl;
    this.WebSocketImpl = WebSocketImpl;
    this.onEvent = onEvent;
    this.timeoutMs = timeoutMs;
    this.socket = null;
    this.user = null;
    this.gameId = null;
    this.pending = new Map();
    this.nextRequestId = 1;
    this.pingTimer = null;
  }
  async authorize() {
    if (!this.clientId) throw new Error("OGS OAuth client ID is not configured. Register a Public OAuth application with PKCE and add its client ID in site-browser/config.js or below.");
    const params = new URLSearchParams(globalThis.location?.search || "");
    if (params.has("error")) {
      const error = params.get("error_description") || params.get("error");
      this.cleanCallbackUrl(); throw new Error(`OGS authorization failed: ${error}`);
    }
    if (params.has("code")) {
      const saved = JSON.parse(this.storage.getItem(PKCE_KEY) || "null");
      if (!saved || params.get("state") !== saved.state || saved.clientId !== this.clientId || saved.redirectUri !== this.redirectUri) {
        this.cleanCallbackUrl(); throw new Error("OGS OAuth state did not match this browser session. Please connect again.");
      }
      const body = new URLSearchParams({ grant_type: "authorization_code", client_id: this.clientId,
        code: params.get("code"), redirect_uri: this.redirectUri, code_verifier: saved.verifier });
      const response = await this.fetch.call(globalThis, `${OGS}/oauth2/token/`, { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body, cache: "no-store" });
      const token = await response.json().catch(() => ({}));
      if (!response.ok || !token.access_token) { this.cleanCallbackUrl(); throw new Error(`OGS token exchange failed (HTTP ${response.status}). ${token.error_description || token.error || "Check that this is a Public OAuth app and the redirect URI matches exactly."}`); }
      this.saveTokens(token); this.storage.removeItem(PKCE_KEY); this.cleanCallbackUrl();
      return token.access_token;
    }
    const savedToken = JSON.parse(this.storage.getItem(TOKEN_KEY) || "null");
    if (savedToken?.access_token && Date.now() < Number(savedToken.expires_at || 0) - 60000) return savedToken.access_token;
    if (savedToken?.refresh_token) {
      const body = new URLSearchParams({ grant_type: "refresh_token", client_id: this.clientId, refresh_token: savedToken.refresh_token });
      const response = await this.fetch.call(globalThis, `${OGS}/oauth2/token/`, { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body, cache: "no-store" });
      const token = await response.json().catch(() => ({}));
      if (response.ok && token.access_token) { this.saveTokens(token); return token.access_token; }
      this.storage.removeItem(TOKEN_KEY);
    }
    await this.beginAuthorization();
    return null;
  }
  saveTokens(token) {
    const old = JSON.parse(this.storage.getItem(TOKEN_KEY) || "null");
    const expires = Date.now() + Math.max(60, Number(token.expires_in || 2592000)) * 1000;
    this.storage.setItem(TOKEN_KEY, JSON.stringify({ access_token: token.access_token, refresh_token: token.refresh_token || old?.refresh_token || "", expires_at: expires }));
  }
  cleanCallbackUrl() {
    if (globalThis.history?.replaceState && globalThis.location) globalThis.history.replaceState({}, "", this.redirectUri);
  }
  async beginAuthorization() {
    const verifier = randomUrlSafe(48), state = randomUrlSafe(24), challenge = await sha256Base64Url(verifier);
    this.storage.setItem(PKCE_KEY, JSON.stringify({ verifier, state, clientId: this.clientId, redirectUri: this.redirectUri }));
    const params = new URLSearchParams({ client_id: this.clientId, response_type: "code", redirect_uri: this.redirectUri,
      scope: "read write", state, code_challenge: challenge, code_challenge_method: "S256" });
    globalThis.location.assign(`${OGS}/oauth2/authorize/?${params}`);
  }
  async connectGame(rawUrl) {
    const gameId = parseOgsGameId(rawUrl);
    const token = await this.authorize();
    if (!token) return { redirecting: true, gameId };
    if (!this.WebSocketImpl) throw new Error("This browser does not support WebSockets.");
    const response = await this.fetch.call(globalThis, `${OGS_API}/ui/config`, { headers: { Authorization: `Bearer ${token}` }, cache: "no-store" });
    const config = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(`Could not load OGS user configuration (HTTP ${response.status}).`);
    const jwt = config.user_jwt || config.user?.user_jwt;
    if (!jwt) throw new Error("OGS did not return user_jwt from /api/v1/ui/config. Re-authorize the app and check the OGS API response.");
    this.user = config.user || config.authenticated_user || null;
    return await this.openRealtime(gameId, jwt);
  }
  async openRealtime(gameId, jwt) {
    if (this.socket) this.disconnect();
    this.gameId = gameId;
    const ws = new this.WebSocketImpl(OGS_WS);
    this.socket = ws;
    await new Promise((resolve, reject) => {
      let settled = false;
      const finish = (fn, value) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        fn(value);
      };
      const timer = setTimeout(() => {
        try { ws.close(); } catch {}
        finish(reject, new Error("Timed out connecting to OGS realtime service."));
      }, this.timeoutMs);
      ws.onopen = () => finish(resolve);
      ws.onerror = () => finish(reject, new Error("OGS WebSocket connection failed. Check network access and OGS availability."));
      ws.onclose = event => {
        if (this.socket === ws) { this.socket = null; this.stopPing(); }
        if (!event?.wasClean) this.onEvent({ type: "connection-closed", reason: event?.reason || "OGS connection closed" });
        finish(reject, new Error(`OGS connection closed: ${event?.reason || "connection closed"}`));
      };
      ws.onmessage = event => this.receive(event.data);
    });
    const authenticated = await this.command("authenticate", {
      jwt, client: "Go-Board-Fellow-NN", client_version: "2.0.11",
      language: "en", user_agent: globalThis.navigator?.userAgent || "browser",
    });
    this.user = authenticated?.id ? { ...(this.user || {}), ...authenticated } : this.user;

    // Arm the gamedata listener before subscribing: OGS may emit gamedata immediately.
    const gameDataPromise = new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        if (this.onGameData === onData) this.onGameData = null;
        reject(new Error(`OGS did not send game/${gameId}/gamedata. Check that the game is public or accessible to your account.`));
      }, this.timeoutMs);
      const onData = value => { clearTimeout(timeout); this.onGameData = null; resolve(value); };
      this.onGameData = onData;
    });
    this.send("game/connect", { game_id: gameId, chat: false });
    this.startPing();
    const data = await gameDataPromise;
    return { gameId, data, user: this.user };
  }
  send(command, data = {}) {
    if (!this.socket || this.socket.readyState !== 1) throw new Error("OGS is not connected.");
    this.socket.send(JSON.stringify([command, data]));
  }
  command(command, data = {}) {
    if (!this.socket || this.socket.readyState !== 1) return Promise.reject(new Error("OGS is not connected."));
    const id = this.nextRequestId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error(`OGS command ${command} timed out.`)); }, this.timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.socket.send(JSON.stringify([command, data, id]));
    });
  }
  receive(raw) {
    let message;
    try { message = JSON.parse(typeof raw === "string" ? raw : String(raw)); } catch { return; }
    if (!Array.isArray(message) || message.length < 2) return;
    if (typeof message[0] === "number") {
      const pending = this.pending.get(message[0]);
      if (!pending) return;
      clearTimeout(pending.timer); this.pending.delete(message[0]);
      if (message[2]?.error || message[2]?.message) pending.reject(new Error(message[2].message || message[2].error));
      else pending.resolve(message[1]);
      return;
    }
    const event = String(message[0]), data = message[1];
    if (event === `game/${this.gameId}/gamedata`) {
      if (this.onGameData) this.onGameData(data);
      else this.onEvent({ type: "gamedata", data });
    }
    // The current OGS Goban protocol publishes complete authoritative game
    // snapshots as game/{id}/gamedata. Do not consume an undocumented per-move
    // event: that can double-apply a move or drift from the authoritative state.
    if (event === `game/${this.gameId}/error`) this.onEvent({ type: "game-error", data });
    else if (event === `game/${this.gameId}/phase`) this.onEvent({ type: "phase", data });
    else if (event === `game/${this.gameId}/reset`) this.onEvent({ type: "reset", data });
    else if (event === "net/unrecoverable_error") this.onEvent({ type: "connection-error", data });
  }
  sendMove(move) {
    if (!Number.isInteger(this.gameId) || this.gameId <= 0) return Promise.reject(new Error("No OGS game is connected."));
    const encoded = move === null || move === "pass"
      ? "pass"
      : String.fromCharCode(97 + move[1]) + String.fromCharCode(97 + move[0]);
    // This acknowledgement only confirms receipt of the request; it is not
    // proof that OGS accepted the move. The caller must request/await a fresh
    // authoritative game/{id}/gamedata snapshot before presenting it as played.
    return this.command("game/move", { game_id: this.gameId, move: encoded });
  }
  refreshGame() {
    if (!Number.isInteger(this.gameId) || this.gameId <= 0) throw new Error("No OGS game is connected.");
    // Re-subscribing to the current game asks OGS to send its full current
    // gamedata snapshot. Do this after a move acknowledgement because OGS
    // acknowledgements are not authoritative move acceptance responses.
    return this.send("game/connect", { game_id: this.gameId, chat: false });
  }
  startPing() {
    this.stopPing();
    this.pingTimer = setInterval(() => { try { this.send("net/ping", { client: Date.now() }); } catch {} }, 25000);
  }
  stopPing() { if (this.pingTimer) clearInterval(this.pingTimer); this.pingTimer = null; }
  disconnect() {
    this.stopPing();
    if (this.socket?.readyState === 1 && this.gameId) { try { this.send("game/disconnect", { game_id: this.gameId }); } catch {} }
    try { this.socket?.close(); } catch {}
    this.socket = null; this.gameId = null;
    for (const pending of this.pending.values()) { clearTimeout(pending.timer); pending.reject(new Error("OGS disconnected.")); }
    this.pending.clear();
  }
  logout() { this.disconnect(); this.storage.removeItem(TOKEN_KEY); this.storage.removeItem(PKCE_KEY); }
}
