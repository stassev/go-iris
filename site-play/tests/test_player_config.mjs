// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {
  PLAYER_OPTIONS, analysisPlayerForPosition, describePlayer, getPlayerOptions, isAiPlayer, registerCustomPlayer,
  settingsPlayerForPosition, settingsProfileForPlayer, standardNetworkForPlayer, resolvePhotoImportPlayers, resolvePhotoImportWorkflow,
} from "../player-config.mjs";

assert.deepEqual(PLAYER_OPTIONS.map(player => player.value), [
  "human", "katago-b6c96", "katago-b10c128", "katago-tf3b11c768", "katago-b18c384nbt",
  "katago-b20c256", "katago-b28c512nbt", "katago-b40c768nbt", "humanSL",
]);
assert.equal(isAiPlayer("human"), false);
for (const value of ["katago-b6c96", "katago-b10c128", "katago-tf3b11c768", "katago-b18c384nbt", "katago-b20c256", "katago-b28c512nbt", "katago-b40c768nbt", "humanSL"]) assert.equal(isAiPlayer(value), true);
assert.equal(describePlayer("katago-b6c96").networkId, "b6c96");
assert.equal(describePlayer("katago-b10c128").networkId, "b10c128");
assert.equal(standardNetworkForPlayer("katago-b6c96"), "b6c96");
assert.equal(standardNetworkForPlayer("katago-b10c128"), "b10c128");
assert.equal(standardNetworkForPlayer("katago-b18c384nbt"), "b18c384nbt");
assert.equal(standardNetworkForPlayer("humanSL"), "b6c96", "Human SL pass-safety searches must use B6");
assert.equal(standardNetworkForPlayer("human"), null);

// Analysis always agrees with the engine assigned to the side that would play.
assert.equal(analysisPlayerForPosition({ toPlay: "B", black: "katago-b6c96", white: "human" }).value, "katago-b6c96");
assert.equal(analysisPlayerForPosition({ toPlay: "W", black: "katago-b6c96", white: "humanSL" }).value, "humanSL");
assert.equal(analysisPlayerForPosition({ toPlay: "B", black: "human", white: "katago-b10c128" }).value, "katago-b10c128");
assert.equal(analysisPlayerForPosition({ toPlay: "B", black: "human", white: "human" }).value, "katago-b6c96");

// The settings panel follows the active engine, but has no player profile in H-v-H.
assert.equal(settingsPlayerForPosition({ toPlay: "B", black: "katago-b6c96", white: "katago-b10c128" }).value, "katago-b6c96");
assert.equal(settingsPlayerForPosition({ toPlay: "B", black: "human", white: "humanSL" }).value, "humanSL");
assert.equal(settingsPlayerForPosition({ toPlay: "W", black: "humanSL", white: "human" }).value, "humanSL");
assert.equal(settingsPlayerForPosition({ toPlay: "B", black: "human", white: "human" }), null);
assert.equal(settingsProfileForPlayer("katago-b6c96"), "katago-b6c96");
assert.equal(settingsProfileForPlayer("katago-b10c128"), "katago-b10c128");
assert.equal(settingsProfileForPlayer("humanSL"), "humanSL");
// Identical networks assigned to both seats must keep separate search budgets.
assert.equal(settingsProfileForPlayer("katago-b6c96", "B"), "B:katago-b6c96");
assert.equal(settingsProfileForPlayer("katago-b6c96", "W"), "W:katago-b6c96");
assert.notEqual(settingsProfileForPlayer("katago-b6c96", "B"), settingsProfileForPlayer("katago-b6c96", "W"));
const customId = `import-${"a".repeat(24)}`;
registerCustomPlayer({ id: customId, label: "Imported B20 checkpoint", kind: "katago" });
assert.ok(getPlayerOptions().some(option => option.value === customId));
assert.equal(settingsProfileForPlayer(customId, "B"), `B:katago-${customId}`);
assert.equal(settingsProfileForPlayer(customId, "W"), `W:katago-${customId}`);
const customHumanId = `import-${"b".repeat(24)}`;
registerCustomPlayer({ id: customHumanId, label: "Imported Human SL", kind: "humanSL", humanModelId: customHumanId });
assert.equal(settingsProfileForPlayer(customHumanId, "B"), `B:${customHumanId}`);
assert.equal(settingsProfileForPlayer(customHumanId, "W"), `W:${customHumanId}`);
assert.throws(() => analysisPlayerForPosition({ toPlay: "X" }), /Unknown side/);
assert.throws(() => describePlayer("katago"), /Unknown player/);

// Photo import moves the currently selected opponent/profile to the color
// opposite the human, rather than resetting it to the default B6 network.
assert.deepEqual(resolvePhotoImportPlayers({ userColor: "B", black: "human", white: "humanSL" }), {
  black: "human", white: "humanSL", opponent: "humanSL", userColor: "B", opponentColor: "W",
});
assert.deepEqual(resolvePhotoImportPlayers({ userColor: "W", black: "katago-b10c128", white: "human" }), {
  black: "katago-b10c128", white: "human", opponent: "katago-b10c128", userColor: "W", opponentColor: "B",
});
assert.deepEqual(resolvePhotoImportPlayers({ userColor: "B", black: "katago-b10c128", white: "human" }), {
  black: "human", white: "katago-b10c128", opponent: "katago-b10c128", userColor: "B", opponentColor: "W",
});
assert.deepEqual(resolvePhotoImportPlayers({ userColor: "W", black: "human", white: "human" }), {
  black: "katago-b6c96", white: "human", opponent: "katago-b6c96", userColor: "W", opponentColor: "B",
});
assert.deepEqual(resolvePhotoImportPlayers({ userColor: "B", black: "katago-b10c128", white: "humanSL", opponentType: "human" }), {
  black: "human", white: "human", opponent: "human", userColor: "B", opponentColor: "W",
});
assert.throws(() => resolvePhotoImportPlayers({ userColor: "B", opponentType: "computer" }), /Unknown photo-import opponent type/);
assert.throws(() => resolvePhotoImportPlayers({ userColor: "X" }), /Unknown user color/);


// Exhaustive photo-import workflow matrix: both player colors, either first
// player, AI/human opponent, and automatic/paused AI. An initial engine move is
// scheduled only when AI is the side to play and autoplay is enabled.
for (const userColor of ["B", "W"]) {
  for (const firstToMove of ["B", "W"]) {
    for (const opponentType of ["ai", "human"]) {
      for (const autoStart of [true, false]) {
        const workflow = resolvePhotoImportWorkflow({
          userColor, firstToMove, opponentType, autoStart,
          black: "human", white: "humanSL",
        });
        const opponentColor = userColor === "B" ? "W" : "B";
        const expectedPaused = opponentType === "human" || !autoStart;
        const expectedSchedule = opponentType === "ai" && autoStart && firstToMove === opponentColor;
        assert.equal(workflow.userColor, userColor);
        assert.equal(workflow.opponentColor, opponentColor);
        assert.equal(workflow.firstToMove, firstToMove);
        assert.equal(workflow.aiPaused, expectedPaused,
          `${userColor} user / ${firstToMove} first / ${opponentType} / auto=${autoStart}: pause state`);
        assert.equal(workflow.shouldScheduleAi, expectedSchedule,
          `${userColor} user / ${firstToMove} first / ${opponentType} / auto=${autoStart}: initial scheduling`);
        assert.equal(workflow.black, userColor === "B" ? "human" : (opponentType === "human" ? "human" : "humanSL"));
        assert.equal(workflow.white, userColor === "W" ? "human" : (opponentType === "human" ? "human" : "humanSL"));
      }
    }
  }
}
assert.throws(() => resolvePhotoImportWorkflow({ firstToMove: "X" }), /Unknown first-to-move color/);

// Opponent identity is retained from either existing color selector. A saved
// B10 or Human SL selection must not be replaced with B6 during import.
for (const opponent of ["katago-b6c96", "katago-b10c128", "katago-tf3b11c768", "katago-b18c384nbt", "humanSL"]) {
  for (const userColor of ["B", "W"]) {
    const current = userColor === "B"
      ? { black: "human", white: opponent }
      : { black: opponent, white: "human" };
    const result = resolvePhotoImportWorkflow({ ...current, userColor, firstToMove: userColor === "B" ? "W" : "B" });
    assert.equal(result.opponent, opponent, `preserve ${opponent} when user plays ${userColor}`);
  }
}

console.log("Player/network/settings and exhaustive photo-import workflow matrix tests passed");
