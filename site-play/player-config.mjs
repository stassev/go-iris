// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

export const PLAYER_OPTIONS = Object.freeze([
  Object.freeze({ value: "human", label: "Human", kind: "human", networkId: null, profileId: null }),
  Object.freeze({ value: "katago-b6c96", label: "KataGo · B6/C96", kind: "katago", networkId: "b6c96", profileId: "katago-b6c96" }),
  Object.freeze({ value: "katago-b10c128", label: "KataGo · B10/C128", kind: "katago", networkId: "b10c128", profileId: "katago-b10c128" }),
  Object.freeze({ value: "katago-tf3b11c768", label: "KataGo · TF3 B11/C768", kind: "katago", networkId: "tf3b11c768", profileId: "katago-tf3b11c768" }),
  Object.freeze({ value: "katago-b18c384nbt", label: "KataGo · B18/C384 NBT", kind: "katago", networkId: "b18c384nbt", profileId: "katago-b18c384nbt" }),
  Object.freeze({ value: "katago-b20c256", label: "KataGo · B20/C256", kind: "katago", networkId: "b20c256", profileId: "katago-b20c256" }),
  Object.freeze({ value: "katago-b28c512nbt", label: "KataGo · B28/C512 NBT", kind: "katago", networkId: "b28c512nbt", profileId: "katago-b28c512nbt" }),
  Object.freeze({ value: "katago-b40c768nbt", label: "KataGo · B40/C768 NBT", kind: "katago", networkId: "b40c768nbt", profileId: "katago-b40c768nbt" }),
  Object.freeze({ value: "humanSL", label: "Human SL · B18/C384", kind: "humanSL", networkId: null, profileId: "humanSL", humanModelId: "humanSL" }),
]);

const PLAYER_BY_VALUE = new Map(PLAYER_OPTIONS.map(option => [option.value, option]));
const CUSTOM_PLAYER_VALUES = new Set();
export function registerCustomPlayer({ id, label, kind = "katago", humanModelId = null } = {}) {
  const value = String(id || "");
  if (!/^import-[a-f0-9]{12,64}$/i.test(value)) throw new Error("Imported network ID is invalid.");
  if (!["katago", "humanSL"].includes(kind)) throw new Error("Imported network kind is unsupported.");
  const profileId = kind === "humanSL" ? value : `katago-${value}`;
  const descriptor = Object.freeze({ value, label: String(label || value), kind, networkId: kind === "katago" ? value : null, profileId, humanModelId: kind === "humanSL" ? (humanModelId || value) : null, imported: true });
  PLAYER_BY_VALUE.set(value, descriptor);
  CUSTOM_PLAYER_VALUES.add(value);
  return descriptor;
}
export function getPlayerOptions() {
  return [...PLAYER_OPTIONS, ...[...CUSTOM_PLAYER_VALUES].map(value => PLAYER_BY_VALUE.get(value)).filter(Boolean)];
}

export function describePlayer(value) {
  const player = PLAYER_BY_VALUE.get(String(value));
  if (!player) throw new Error(`Unknown player selection: ${String(value)}.`);
  return player;
}

export function isAiPlayer(value) {
  return describePlayer(value).kind !== "human";
}

export function settingsProfileForPlayer(value, color = null) {
  const player = describePlayer(value);
  if (!player.profileId) return null;
  if (color === null || color === undefined) return player.profileId;
  if (color !== "B" && color !== "W") throw new Error(`Unknown settings seat: ${String(color)}.`);
  return `${color}:${player.profileId}`;
}

export function standardNetworkForPlayer(value) {
  const player = describePlayer(value);
  if (player.kind === "katago") return player.networkId;
  // Human SL uses the small standard net for its separate pass-safety search.
  if (player.kind === "humanSL") return "b6c96";
  return null;
}


/**
 * Assign the imported photo-game participants without changing the selected
 * opponent model/profile. The existing Players assignments are the source of
 * truth for the selected opponent; its color is moved to the side opposite the
 * user's chosen color. If neither side currently has an engine, use B6/C96.
 */
/**
 * Resolve the complete post-import turn workflow. The selected opponent is
 * assigned to the opposite color; automatic play is scheduled immediately
 * only when that opponent owns the first-to-play color. When the human starts,
 * the ordinary post-human-move scheduler takes over. A paused AI and a
 * two-human game never schedule an automatic move.
 */
export function resolvePhotoImportWorkflow({
  userColor = "B", firstToMove = "B", black = "human", white = "katago-b6c96",
  fallback = "katago-b6c96", opponentType = "ai", autoStart = true,
} = {}) {
  if (firstToMove !== "B" && firstToMove !== "W")
    throw new Error(`Unknown first-to-move color: ${String(firstToMove)}.`);
  const assignment = resolvePhotoImportPlayers({ userColor, black, white, fallback, opponentType });
  const aiPaused = assignment.opponent === "human" || !Boolean(autoStart);
  return Object.freeze({
    ...assignment,
    firstToMove,
    autoStart: Boolean(autoStart),
    aiPaused,
    shouldScheduleAi: !aiPaused && assignment.opponent !== "human" && assignment.opponentColor === firstToMove,
  });
}

export function resolvePhotoImportPlayers({ userColor = "B", black = "human", white = "katago-b6c96", fallback = "katago-b6c96", opponentType = "ai" } = {}) {
  if (userColor !== "B" && userColor !== "W") throw new Error(`Unknown user color: ${String(userColor)}.`);
  if (!['ai', 'human'].includes(opponentType)) throw new Error(`Unknown photo-import opponent type: ${String(opponentType)}.`);
  const opponentColor = userColor === "B" ? "W" : "B";
  if (opponentType === "human") return {
    black: "human", white: "human", opponent: "human", userColor, opponentColor,
  };
  const opponentCurrent = opponentColor === "B" ? black : white;
  const userCurrent = userColor === "B" ? black : white;
  const fallbackPlayer = describePlayer(fallback);
  const selectedOpponent = isAiPlayer(opponentCurrent) ? opponentCurrent
    : isAiPlayer(userCurrent) ? userCurrent
    : isAiPlayer(fallback) ? fallback : "katago-b6c96";
  return {
    black: userColor === "B" ? "human" : selectedOpponent,
    white: userColor === "W" ? "human" : selectedOpponent,
    opponent: selectedOpponent,
    userColor,
    opponentColor,
  };
}

/**
 * Resolve which assigned engine is responsible for the current analysis. If
 * the side to play is human, use the opponent's assigned engine/profile. In a
 * human-vs-human game, the explicit Analyze action uses the safe B6 default.
 */
export function analysisPlayerForPosition({ toPlay = "B", black = "human", white = "human" } = {}) {
  if (toPlay !== "B" && toPlay !== "W") throw new Error(`Unknown side to play: ${String(toPlay)}.`);
  const current = describePlayer(toPlay === "B" ? black : white);
  if (current.kind !== "human") return current;
  const other = describePlayer(toPlay === "B" ? white : black);
  if (other.kind !== "human") return other;
  return PLAYER_BY_VALUE.get("katago-b6c96");
}

/** The engine whose saved settings should currently be displayed, or null. */
export function settingsPlayerForPosition({ toPlay = "B", black = "human", white = "human" } = {}) {
  if (toPlay !== "B" && toPlay !== "W") throw new Error(`Unknown side to play: ${String(toPlay)}.`);
  const current = describePlayer(toPlay === "B" ? black : white);
  if (current.kind !== "human") return current;
  const other = describePlayer(toPlay === "B" ? white : black);
  return other.kind === "human" ? null : other;
}
