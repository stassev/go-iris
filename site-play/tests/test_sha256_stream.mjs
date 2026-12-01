// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createSha256 } from "../sha256-stream.mjs";

for (const input of [
  "",
  "abc",
  "The quick brown fox jumps over the lazy dog",
  "a".repeat(1_000_000),
]) {
  const bytes = new TextEncoder().encode(input);
  const actual = createSha256()
    .update(bytes.subarray(0, 13))
    .update(bytes.subarray(13, 4096))
    .update(bytes.subarray(4096))
    .digest();
  const expected = createHash("sha256").update(bytes).digest("hex");
  assert.equal(actual, expected, `SHA-256 mismatch for ${bytes.byteLength} input bytes`);
}

const bytes = Uint8Array.from({ length: 4097 }, (_, index) => index & 255);
const expected = createHash("sha256").update(bytes).digest("hex");
for (let chunkSize = 1; chunkSize <= 129; chunkSize += 8) {
  const hash = createSha256();
  for (let offset = 0; offset < bytes.length; offset += chunkSize)
    hash.update(bytes.subarray(offset, offset + chunkSize));
  assert.equal(hash.digest(), expected, `SHA-256 mismatch with chunk size ${chunkSize}`);
}
const finalized = createSha256();
finalized.digest();
assert.throws(() => finalized.digest(), /already finalized/);
console.log("Incremental SHA-256 vectors and chunk-boundary tests passed.");
