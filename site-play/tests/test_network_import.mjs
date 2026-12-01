// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { inspectKataGoNetworkFile, importedNetworkId, safeOriginalNetworkFilename } from "../network-import.mjs";

async function makeGzipFile(name, header) {
  const prefix = new TextEncoder().encode(`${header}\n@BIN@\n`);
  const noise = Uint8Array.from({ length: 2048 }, (_, index) => (index * 73 + Math.floor(index / 7) * 29) & 0xff);
  const plain = new Uint8Array(prefix.length + noise.length);
  plain.set(prefix); plain.set(noise, prefix.length);
  const compressedStream = new Blob([plain]).stream().pipeThrough(new CompressionStream("gzip"));
  const compressed = await new Response(compressedStream).arrayBuffer();
  const blob = new Blob([compressed]);
  Object.defineProperty(blob, "name", { value: name });
  return blob;
}
function v15Header(name, metaEncoder = 0) {
  // KataGo binary header's twelfth token is metaEncoderVersion for model v15+.
  return [name, 15, 22, 19, 0, 2, 3, 6, 1, 0, 0, metaEncoder].join(" ");
}

const b18 = await inspectKataGoNetworkFile(await makeGzipFile(
  "kata1-b18c384nbt-s9996604416-d4316597426.bin.gz", "kata1-b18c384nbt-s9996604416-d4316597426 14 22 19",
));
assert.equal(b18.familyId, "b18c384nbt");
assert.equal(b18.modelVersion, 14);
assert.equal(b18.metaEncoderVersion, 0);
assert.equal(b18.minModelVersion, 14);
assert.equal(b18.format, "katago-binary-gzip");

const b20 = await inspectKataGoNetworkFile(await makeGzipFile(
  "kata1-b20c256x2-new-coefficients.bin.gz", "kata1-b20c256x2-new-coefficients 8 22 19",
));
assert.equal(b20.familyId, "b20c256");
assert.equal(b20.modelVersion, 8);
assert.equal(b20.format, "katago-binary-gzip");

const b28 = await inspectKataGoNetworkFile(await makeGzipFile(
  "kata1-zhizi-b28c512nbt-next.bin.gz", v15Header("kata1-zhizi-b28c512nbt-next"),
));
assert.equal(b28.familyId, "b28c512nbt");
assert.equal(b28.minModelVersion, 15);

const b40 = await inspectKataGoNetworkFile(await makeGzipFile(
  "kata1-zhizi-b40c768nbt-new-weights.bin.gz", v15Header("kata1-zhizi-b40c768nbt-new-weights"),
));
assert.equal(b40.familyId, "b40c768nbt");

const tf3 = await inspectKataGoNetworkFile(await makeGzipFile(
  "kata1-tf3-b11c768-refresh.bin.gz", v15Header("kata1-tf3-b11c768-refresh", 0).replace(" 15 ", " 17 "),
));
assert.equal(tf3.familyId, "tf3b11c768");
assert.equal(tf3.minModelVersion, 17);

const human = await inspectKataGoNetworkFile(await makeGzipFile(
  "b18c384nbt-humanv0-refresh.bin.gz", v15Header("b18c384nbt-humanv0-refresh", 1),
));
assert.equal(human.familyId, "humanSL");
assert.equal(human.kind, "humanSL");
assert.equal(human.metaEncoderVersion, 1);

const b10 = await inspectKataGoNetworkFile(await makeGzipFile(
  "kata1-b10c128-refresh.txt.gz", "kata1-b10c128-refresh 8 22 19",
));
assert.equal(b10.familyId, "b10c128");
assert.equal(b10.format, "katago-text-gzip");

await assert.rejects(
  inspectKataGoNetworkFile(await makeGzipFile("unrecognized-new-model.bin.gz", "kata1-b12c192-unsupported 8 22 19")),
  /Unsupported KataGo architecture/,
);
await assert.rejects(
  inspectKataGoNetworkFile(await makeGzipFile("wrong-format-b28.txt.gz", v15Header("kata1-b28c512nbt"))),
  /must use .bin.gz/,
);
await assert.rejects(
  inspectKataGoNetworkFile(await makeGzipFile("human-encoder-zero.bin.gz", v15Header("b18c384nbt-humanv0", 0))),
  /requires metadata encoder 1/,
);

assert.equal(importedNetworkId("a".repeat(64)), `import-${"a".repeat(24)}`);
assert.equal(safeOriginalNetworkFilename("../../friendly-network.bin.gz"), "friendly-network.bin.gz");
assert.equal(safeOriginalNetworkFilename("evil.exe"), "katago-network.bin.gz");
console.log("KataGo network import family, model-version, metadata-encoder, format and filename validation tests passed");
