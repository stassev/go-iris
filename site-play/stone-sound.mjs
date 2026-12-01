// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The local sprite contains 17 half-second placements: 12 earlier CC0 samples,
 * followed by the five GoStoneSounds takes. Slot 16 (zero-based) is the fifth
 * Yunzi placement on the thin shin-kaya board selected for this project.
 */
export const STONE_SOUND_SLOT_SECONDS = 0.5;
export const STONE_SOUND_SLOT_INDEX = 16;
export const STONE_SOUND_DURATION_SECONDS = 0.45;

/** Find the first audible onset in each fixed-length sprite slot. */
export function findStoneSoundSlots(buffer, slotSeconds = STONE_SOUND_SLOT_SECONDS) {
  const sampleRate = Number(buffer?.sampleRate);
  const data = buffer?.getChannelData?.(0);
  const duration = Number(slotSeconds);
  if (!Number.isFinite(sampleRate) || sampleRate <= 0 || !data?.length ||
      !Number.isFinite(duration) || duration <= 0) return [];
  const samplesPerSlot = Math.max(1, Math.round(duration * sampleRate));
  const starts = [];
  for (let slotStart = 0; slotStart + samplesPerSlot <= data.length + samplesPerSlot / 2; slotStart += samplesPerSlot) {
    const slotEnd = Math.min(slotStart + samplesPerSlot, data.length);
    if (slotEnd <= slotStart) break;
    let peak = 0;
    for (let i = slotStart; i < slotEnd; i++) peak = Math.max(peak, Math.abs(data[i]));
    if (peak < 1e-3) continue;
    let onset = slotStart;
    while (onset < slotEnd && Math.abs(data[onset]) < peak * 0.08) onset++;
    starts.push(Math.max(slotStart, onset - Math.round(0.002 * sampleRate)) / sampleRate);
  }
  return starts;
}

/** Play one detected slot; returns false rather than throwing if audio is unavailable. */
export function playStoneSoundSlot(context, buffer, starts, slotIndex = STONE_SOUND_SLOT_INDEX, {
  duration = STONE_SOUND_DURATION_SECONDS, gainValue = 0.78, when = null,
} = {}) {
  const start = Number(starts?.[slotIndex]);
  if (!context || !buffer || !Number.isFinite(start) || start < 0 ||
      start >= Number(buffer.duration) || typeof context.createBufferSource !== "function" ||
      typeof context.createGain !== "function") return false;
  const playDuration = Math.min(Number(duration), Number(buffer.duration) - start);
  if (!Number.isFinite(playDuration) || playDuration <= 0) return false;
  try {
    const source = context.createBufferSource();
    const gain = context.createGain();
    source.buffer = buffer;
    source.playbackRate.value = 1 + (Math.random() * 0.06 - 0.03);
    gain.gain.value = gainValue;
    source.connect(gain);
    gain.connect(context.destination);
    source.start(when === null ? context.currentTime + 0.003 : when, start, playDuration);
    return true;
  } catch { return false; }
}
