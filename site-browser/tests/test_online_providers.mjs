// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {
  parseOgsGameId, ogsCoordinateToMove, ogsNumericColorToPlayerColor, ogsGameDataToTree, OgsClient,
} from "../online-providers.mjs";
import { getGameTreeNode } from "../go-game.mjs";

function response(json, ok = true, status = 200) {
  return { ok, status, json: async () => json };
}

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.has(key) ? this.values.get(key) : null; }
  setItem(key, value) { this.values.set(key, String(value)); }
  removeItem(key) { this.values.delete(key); }
}

class FakeOgsSocket {
  static instances = [];
  constructor(url) {
    this.url = url;
    this.readyState = 0;
    this.sent = [];
    FakeOgsSocket.instances.push(this);
    queueMicrotask(() => { this.readyState = 1; this.onopen?.(); });
  }
  send(raw) {
    const message = JSON.parse(raw);
    this.sent.push(message);
    const [command, data, id] = message;
    if (command === "authenticate") {
      queueMicrotask(() => this.onmessage?.({ data: JSON.stringify([id, { id: 77, username: "tester" }]) }));
    } else if (command === "game/connect") {
      // Send immediately after subscription to catch listener-after-send races.
      const data = {
        game_id: 12345, width: 9, height: 9, initial_player: "black",
        initial_state: { black: "aa", white: "bb" },
        players: { black: { id: 77, username: "tester" }, white: { id: 88, username: "opponent" } },
        moves: [[2, 3, 1200, 1], [4, 5, 800, 2]], phase: "play",
      };
      this.onmessage?.({ data: JSON.stringify([`game/12345/gamedata`, data]) });
    } else if (command === "game/move") {
      queueMicrotask(() => this.onmessage?.({ data: JSON.stringify([id, null, null]) }));
    } else if (command === "game/disconnect") {
      // No acknowledgement is required for disconnect.
    }
  }
  close() { this.readyState = 3; this.onclose?.({ reason: "closed", wasClean: true }); }
}

assert.equal(parseOgsGameId("https://online-go.com/game/12345"), 12345);
assert.equal(parseOgsGameId("https://online-go.com/game/view/12345/"), 12345);
assert.throws(() => parseOgsGameId("https://evil.example/game/12345"), /only.*online-go\.com/i);
assert.deepEqual(ogsCoordinateToMove("aa", 9), [0, 0]);
assert.deepEqual(ogsCoordinateToMove([4, 3], 9), [3, 4]);
assert.equal(ogsCoordinateToMove("pass", 9), null);
assert.equal(ogsNumericColorToPlayerColor(0), null, "OGS EMPTY is not a player color");
assert.equal(ogsNumericColorToPlayerColor(1), "B", "OGS numeric color 1 is Black");
assert.equal(ogsNumericColorToPlayerColor(2), "W", "OGS numeric color 2 is White");
assert.equal(ogsNumericColorToPlayerColor("white"), "W");
assert.throws(() => ogsNumericColorToPlayerColor(3), /Unsupported OGS player color/);

const ogsTree = ogsGameDataToTree({
  game_id: 12345, width: 9, height: 9, initial_player: "black",
  initial_state: { black: "aa", white: "bb" },
  moves: [[2, 3, 1200, 1], [4, 5, 800, 2]],
});
assert.equal(ogsTree.boardSize, 9);
assert.equal(ogsTree.nodes.length, 3);
assert.equal(getGameTreeNode(ogsTree, ogsTree.currentId).board[0][0], "X");
assert.equal(getGameTreeNode(ogsTree, ogsTree.currentId).board[1][1], "O");
assert.equal(getGameTreeNode(ogsTree, ogsTree.currentId).board[3][2], "X");
assert.equal(getGameTreeNode(ogsTree, ogsTree.currentId).board[5][4], "O");
const objectMoveTree = ogsGameDataToTree({
  width: 9, height: 9, initial_player: "black",
  moves: [{ x: 0, y: 0, color: 1 }, { x: 1, y: 0, color: 2 }],
});
assert.equal(getGameTreeNode(objectMoveTree, objectMoveTree.currentId).board[0][0], "X");
assert.equal(getGameTreeNode(objectMoveTree, objectMoveTree.currentId).board[0][1], "O");
const storage = new MemoryStorage();
storage.setItem("gbf_ogs_oauth_tokens_v1", JSON.stringify({ access_token: "access", refresh_token: "refresh", expires_at: Date.now() + 600000 }));
const events = [];
const ogs = new OgsClient({
  clientId: "public-client-id", redirectUri: "https://example.test/index.html",
  storage, WebSocketImpl: FakeOgsSocket,
  fetchImpl: async function (url) {
    assert.equal(this, globalThis, "fetch must be called with the Window/global receiver");
    assert.equal(String(url), "https://online-go.com/api/v1/ui/config");
    return response({ user_jwt: "user-jwt", user: { id: 77, username: "tester" } });
  },
  onEvent: event => events.push(event), timeoutMs: 2000,
});
const connected = await ogs.connectGame("https://online-go.com/game/12345");
assert.equal(events.filter(event => event.type === "gamedata").length, 0, "initial gamedata must be delivered through the connect result only");
assert.equal(connected.gameId, 12345);
assert.equal(connected.data.game_id, 12345);
assert.equal(ogs.user.id, 77);
assert.equal(FakeOgsSocket.instances[0].url, "wss://online-go.com/ws");
const commands = FakeOgsSocket.instances[0].sent.map(item => item[0]);
assert.deepEqual(commands.slice(0, 2), ["authenticate", "game/connect"]);
const authMessage = FakeOgsSocket.instances[0].sent.find(item => item[0] === "authenticate");
assert.equal(authMessage[1].client_version, "2.0.11", "OGS should receive the current application release version");
const ack = await ogs.sendMove([3, 4]);
assert.equal(ack, null, "OGS protocol acknowledgement may be [request_id, null, null]; it is not move acceptance proof");
const moveMessage = FakeOgsSocket.instances[0].sent.find(item => item[0] === "game/move");
assert.deepEqual(moveMessage[1], { game_id: 12345, move: "ed" });
assert.equal(typeof moveMessage[2], "number", "move requests must ask for an acknowledgement");
await ogs.sendMove(null);
const passMessage = FakeOgsSocket.instances[0].sent.filter(item => item[0] === "game/move").at(-1);
assert.equal(passMessage[1].move, "pass", "OGS pass uses the documented coordinate token");
// A legacy/unlisted per-move event must not be consumed. The app requests
// and consumes complete authoritative game/{id}/gamedata snapshots instead.
FakeOgsSocket.instances[0].onmessage?.({ data: JSON.stringify(["game/12345/move", { move: "ed", color: 1 }]) });
assert.equal(events.filter(event => event.type === "move").length, 0, "do not double-apply an undocumented OGS move event");
ogs.refreshGame();
assert.ok(FakeOgsSocket.instances[0].sent.filter(item => item[0] === "game/connect").length >= 2);
assert.equal(events.filter(event => event.type === "gamedata").length, 1, "subsequent game refreshes must be surfaced to the app");
ogs.logout();
assert.equal(storage.getItem("gbf_ogs_oauth_tokens_v1"), null);

console.log("online providers: OGS OAuth/session, raw websocket, initial game sync, move acknowledgement and refresh passed");
