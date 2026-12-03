// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createPhysicalWhiteBalanceSession } from "../physical-white-balance-session.mjs";

const session = createPhysicalWhiteBalanceSession();
assert.deepEqual(session.resolve(5500), { target: 5500, locked: false, newlyLocked: false });
session.setEnabled(true);
assert.deepEqual(session.resolve(4900), { target: 4900, locked: false, newlyLocked: false });
assert.deepEqual(session.resolve(6200), { target: 6200, locked: false, newlyLocked: false },
  "each capture uses the current user-selected target, including changes during a physical game");
assert.deepEqual(session.snapshot(), { enabled: true, locked: false, target: null });
session.setEnabled(false);
assert.deepEqual(session.snapshot(), { enabled: false, locked: false, target: null });
assert.deepEqual(session.resolve(6200), { target: 6200, locked: false, newlyLocked: false },
  "photo import and physical sessions share the same editable target behavior");
assert.throws(() => session.resolve(3000), /3500 to 7000/);
console.log("physical white-balance session tests passed");
