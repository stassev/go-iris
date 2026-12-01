// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/** Track physical-session state without freezing the user's white-balance preference. */
export function createPhysicalWhiteBalanceSession(initiallyEnabled = false) {
  let enabled = Boolean(initiallyEnabled);
  return {
    setEnabled(value) {
      enabled = Boolean(value);
      return this.snapshot();
    },
    resolve(requestedTarget) {
      if (!Number.isInteger(requestedTarget) ||
          !(requestedTarget === 0 || (requestedTarget >= 3500 && requestedTarget <= 7000)))
        throw new Error("White-balance target must be 0 or an integer from 3500 to 7000 K.");
      return { target: requestedTarget, locked: false, newlyLocked: false };
    },
    snapshot() { return { enabled, locked: false, target: null }; },
  };
}
