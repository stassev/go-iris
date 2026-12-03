// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Browser-side tournament clock primitives. All timestamps are monotonic milliseconds.

const COLORS = new Set(["B", "W"]);
const MODES = new Set(["off", "fischer", "sudden", "byoyomi", "canadian"]);

function finiteNonNegative(value, name) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) throw new Error(`${name} must be a non-negative number.`);
  return n;
}

function validateConfig(config = {}) {
  const mode = String(config.mode || "off");
  if (!MODES.has(mode)) throw new Error(`Unsupported clock mode: ${mode}.`);
  if (mode === "off") return { mode };
  const mainMs = finiteNonNegative(config.mainMs, "Main time");
  if (mainMs <= 0) throw new Error("Main time must be greater than zero.");
  if (mode === "fischer") {
    const incrementMs = finiteNonNegative(config.incrementMs ?? 0, "Fischer increment");
    return { mode, mainMs, incrementMs };
  }
  if (mode === "sudden") return { mode, mainMs };
  if (mode === "byoyomi") {
    const periodMs = finiteNonNegative(config.periodMs, "Byo-yomi period");
    const periods = Number(config.periods);
    if (periodMs <= 0 || !Number.isInteger(periods) || periods < 1 || periods > 20)
      throw new Error("Byo-yomi needs a positive period and 1–20 periods.");
    return { mode, mainMs, periodMs, periods };
  }
  const overtimeMs = finiteNonNegative(config.overtimeMs, "Canadian overtime");
  const stones = Number(config.stones);
  if (overtimeMs <= 0 || !Number.isInteger(stones) || stones < 1 || stones > 100)
    throw new Error("Canadian overtime needs positive time and 1–100 moves per block.");
  return { mode, mainMs, overtimeMs, stones };
}

/** Build and validate a user-configured clock from UI-friendly units. */
export function buildCustomClockConfig({
  mode, mainMinutes, incrementSeconds = 0, periodSeconds = 0, periods = 0,
  canadianMinutes = 0, canadianStones = 0,
} = {}) {
  const main = Number(mainMinutes);
  if (!Number.isFinite(main) || main <= 0) throw new Error("Custom main time must be greater than zero minutes.");
  const mainMs = main * 60_000;
  let config;
  if (mode === "fischer") {
    const increment = Number(incrementSeconds);
    if (!Number.isFinite(increment) || increment < 0) throw new Error("Fischer increment must be zero or more seconds.");
    config = { mode, mainMs, incrementMs: increment * 1000 };
  } else if (mode === "sudden") {
    config = { mode, mainMs };
  } else if (mode === "byoyomi") {
    const period = Number(periodSeconds), count = Number(periods);
    if (!Number.isFinite(period) || period <= 0 || !Number.isInteger(count) || count < 1 || count > 20)
      throw new Error("Japanese byo-yomi needs a positive period and 1–20 periods.");
    config = { mode, mainMs, periodMs: period * 1000, periods: count };
  } else if (mode === "canadian") {
    const overtime = Number(canadianMinutes), stones = Number(canadianStones);
    if (!Number.isFinite(overtime) || overtime <= 0 || !Number.isInteger(stones) || stones < 1 || stones > 100)
      throw new Error("Canadian overtime needs positive minutes and 1–100 moves per block.");
    config = { mode, mainMs, overtimeMs: overtime * 60_000, stones };
  } else {
    throw new Error("Choose a supported custom clock system.");
  }
  return validateConfig(config);
}

function newPlayer(config) {
  return {
    mainMs: config.mainMs || 0,
    periodsLeft: config.periods || 0,
    canadianMs: config.overtimeMs || 0,
    canadianStonesLeft: config.stones || 0,
    flagged: false,
  };
}

export function createGameClock(config, activeColor = "B", now = 0, { paused = false } = {}) {
  const safe = validateConfig(config);
  if (safe.mode !== "off" && !COLORS.has(activeColor)) throw new Error("Clock requires Black or White to move.");
  return {
    config: safe,
    black: newPlayer(safe),
    white: newPlayer(safe),
    activeColor: safe.mode === "off" ? null : activeColor,
    startedAt: safe.mode !== "off" && !paused ? finiteNonNegative(now, "Clock start time") : null,
    elapsedThisTurnMs: 0,
    paused: safe.mode === "off" || Boolean(paused),
    flaggedColor: null,
  };
}

function playerKey(color) { return color === "B" ? "black" : "white"; }

export function elapsedOnCurrentTurn(clock, now = 0) {
  if (!clock || clock.config.mode === "off" || clock.paused || !clock.activeColor || clock.startedAt === null) return Number(clock?.elapsedThisTurnMs || 0);
  return Math.max(0, Number(clock.elapsedThisTurnMs || 0) + Number(now) - clock.startedAt);
}

function evaluatePlayer(player, config, elapsedMs, { completedMove = false } = {}) {
  const next = { ...player };
  const elapsed = Math.max(0, Number(elapsedMs) || 0);
  if (next.flagged) return { player: next, expired: true, displayMs: 0, overtime: false };

  if (config.mode === "fischer" || config.mode === "sudden") {
    if (elapsed >= next.mainMs) {
      next.mainMs = 0;
      next.flagged = true;
      return { player: next, expired: true, displayMs: 0, overtime: false };
    }
    next.mainMs -= elapsed;
    if (completedMove && config.mode === "fischer") next.mainMs += config.incrementMs;
    return { player: next, expired: false, displayMs: Math.max(0, next.mainMs), overtime: false };
  }

  if (config.mode === "byoyomi") {
    if (elapsed < next.mainMs) {
      next.mainMs -= elapsed;
      return { player: next, expired: false, displayMs: next.mainMs, overtime: false };
    }
    const overtimeElapsed = elapsed - next.mainMs;
    next.mainMs = 0;
    const periodsUsed = Math.floor(overtimeElapsed / config.periodMs);
    if (periodsUsed >= next.periodsLeft) {
      next.periodsLeft = 0;
      next.flagged = true;
      return { player: next, expired: true, displayMs: 0, overtime: true };
    }
    next.periodsLeft -= periodsUsed;
    // Japanese byo-yomi restarts a fresh period after a move is completed.
    const withinPeriod = overtimeElapsed - periodsUsed * config.periodMs;
    const displayMs = completedMove ? config.periodMs : Math.max(0, config.periodMs - withinPeriod);
    return { player: next, expired: false, displayMs, overtime: true };
  }

  if (config.mode === "canadian") {
    if (elapsed <= next.mainMs) {
      next.mainMs -= elapsed;
      return { player: next, expired: false, displayMs: next.mainMs, overtime: false };
    }
    const overtimeElapsed = elapsed - next.mainMs;
    next.mainMs = 0;
    if (overtimeElapsed >= next.canadianMs) {
      next.canadianMs = 0;
      next.flagged = true;
      return { player: next, expired: true, displayMs: 0, overtime: true };
    }
    if (completedMove) {
      next.canadianMs -= overtimeElapsed;
      next.canadianStonesLeft -= 1;
      if (next.canadianStonesLeft <= 0) {
        next.canadianMs = config.overtimeMs;
        next.canadianStonesLeft = config.stones;
      }
      return { player: next, expired: false, displayMs: next.canadianMs, overtime: true };
    }
    return { player: next, expired: false, displayMs: next.canadianMs - overtimeElapsed, overtime: true };
  }
  return { player: next, expired: false, displayMs: 0, overtime: false };
}

export function clockMoveAllowed(clock, color, now = 0) {
  if (!clock || clock.config.mode === "off") return true;
  if (clock.flaggedColor || clock.activeColor !== color) return false;
  const evaluated = evaluatePlayer(clock[playerKey(color)], clock.config, elapsedOnCurrentTurn(clock, now));
  return !evaluated.expired;
}

export function completeClockMove(clock, color, nextColor, now = 0) {
  if (!clock || clock.config.mode === "off") return clock;
  if (!COLORS.has(color) || !COLORS.has(nextColor)) throw new Error("Clock move colors must be Black or White.");
  if (clock.flaggedColor || clock.activeColor !== color) throw new Error("The clock is not available for that player to move.");
  const elapsed = elapsedOnCurrentTurn(clock, now);
  const evaluated = evaluatePlayer(clock[playerKey(color)], clock.config, elapsed, { completedMove: true });
  if (evaluated.expired) return { ...clock, [playerKey(color)]: evaluated.player, flaggedColor: color, activeColor: color, paused: true, startedAt: null, elapsedThisTurnMs: elapsed };
  return {
    ...clock,
    [playerKey(color)]: evaluated.player,
    activeColor: nextColor,
    startedAt: clock.paused ? null : now,
    elapsedThisTurnMs: 0,
    paused: clock.paused,
  };
}

export function pauseGameClock(clock, now = 0) {
  if (!clock || clock.config.mode === "off" || clock.paused || clock.flaggedColor) return clock;
  const elapsed = elapsedOnCurrentTurn(clock, now);
  const key = playerKey(clock.activeColor);
  const evaluated = evaluatePlayer(clock[key], clock.config, elapsed);
  return {
    ...clock,
    ...(evaluated.expired ? { [key]: evaluated.player, flaggedColor: clock.activeColor } : {}),
    elapsedThisTurnMs: elapsed,
    startedAt: null,
    paused: true,
  };
}

export function resumeGameClock(clock, now = 0) {
  if (!clock || clock.config.mode === "off" || !clock.paused || clock.flaggedColor) return clock;
  return { ...clock, startedAt: now, paused: false };
}

export function flagGameClock(clock, color) {
  if (!clock || clock.config.mode === "off") return clock;
  return { ...clock, flaggedColor: color, activeColor: color, paused: true, startedAt: null, [playerKey(color)]: { ...clock[playerKey(color)], flagged: true, mainMs: 0 } };
}

export function clockReadout(clock, color, now = 0) {
  if (!clock || clock.config.mode === "off" || !COLORS.has(color)) return { milliseconds: null, overtime: false, active: false, flagged: false, detail: "" };
  const player = clock[playerKey(color)];
  const isCurrentPlayer = clock.activeColor === color && !clock.flaggedColor;
  const active = isCurrentPlayer && !clock.paused;
  const elapsed = isCurrentPlayer ? elapsedOnCurrentTurn(clock, now) : 0;
  const evaluated = evaluatePlayer(player, clock.config, elapsed);
  let milliseconds = evaluated.displayMs;
  let detail = "Main time";
  if (clock.config.mode === "fischer") detail = `+${Math.round(clock.config.incrementMs / 1000)}s / move`;
  else if (clock.config.mode === "sudden") detail = "Sudden death";
  else if (clock.config.mode === "byoyomi") {
    if (player.mainMs > elapsed && !evaluated.overtime) detail = "Main time";
    else detail = `${Math.max(0, player.periodsLeft - (isCurrentPlayer ? Math.floor(Math.max(0, elapsed - player.mainMs) / clock.config.periodMs) : 0))} periods left`;
  } else if (clock.config.mode === "canadian") {
    if (player.mainMs > elapsed && !evaluated.overtime) detail = "Main time";
    else detail = `${player.canadianStonesLeft}/${clock.config.stones} stones · Canadian overtime`;
  }
  return {
    milliseconds: Math.max(0, milliseconds),
    overtime: evaluated.overtime,
    active,
    flagged: Boolean(player.flagged || clock.flaggedColor === color || evaluated.expired),
    detail,
  };
}
