// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

const MAX_COMPRESSED_BYTES = 1_500_000_000;
const MIN_HEADER_BYTES = 128;
const MAX_HEADER_BYTES = 64 * 1024;

const FAMILY_RULES = Object.freeze([
  { id: "humanSL", kind: "humanSL", pattern: /b18c384nbt.*humanv0|humanv0.*b18c384nbt/i, minVersion: 15, format: "katago-binary-gzip", metaEncoder: 1, label: "Human SL · B18/C384" },
  { id: "b18c384nbt", kind: "katago", pattern: /b18c384nbt/i, minVersion: 14, format: "katago-binary-gzip", metaEncoder: 0, label: "KataGo · B18/C384 NBT" },
  { id: "tf3b11c768", kind: "katago", pattern: /tf3.*b11c768|b11c768.*tf3/i, minVersion: 17, format: "katago-binary-gzip", metaEncoder: 0, label: "KataGo · TF3 B11/C768" },
  { id: "b40c768nbt", kind: "katago", pattern: /b40c768nbt/i, minVersion: 15, format: "katago-binary-gzip", metaEncoder: 0, label: "KataGo · B40/C768 NBT" },
  { id: "b28c512nbt", kind: "katago", pattern: /b28c512nbt/i, minVersion: 15, format: "katago-binary-gzip", metaEncoder: 0, label: "KataGo · B28/C512 NBT" },
  { id: "b20c256", kind: "katago", pattern: /b20c256/i, minVersion: 8, format: null, metaEncoder: 0, label: "KataGo · B20/C256" },
  { id: "b10c128", kind: "katago", pattern: /b10c128/i, minVersion: 8, format: null, metaEncoder: 0, label: "KataGo · B10/C128" },
  { id: "b6c96", kind: "katago", pattern: /b6c96/i, minVersion: 8, format: null, metaEncoder: 0, label: "KataGo · B6/C96" },
]);

async function readGzipHeader(file) {
  if (typeof DecompressionStream !== "function" || typeof file?.stream !== "function")
    throw new Error("This browser cannot inspect gzip-compressed KataGo networks. Use a current Firefox, Chrome or Edge release.");
  const stream = file.stream().pipeThrough(new DecompressionStream("gzip"));
  const reader = stream.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (total < MAX_HEADER_BYTES) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      total += value.byteLength;
      const text = new TextDecoder().decode(concat(chunks, total));
      const tokens = text.trim().split(/\s+/);
      if (tokens.length >= 12 || (tokens.length >= 4 && text.includes("@BIN@"))) return tokens;
    }
  } catch (error) {
    throw new Error(`The imported file is not a readable gzip-compressed KataGo network: ${error.message}`);
  } finally {
    try { await reader.cancel(); } catch { /* Header was intentionally read only. */ }
  }
  const text = new TextDecoder().decode(concat(chunks, total));
  const tokens = text.trim().split(/\s+/);
  if (tokens.length < 4) throw new Error("The imported gzip file does not contain a readable KataGo model header.");
  return tokens;
}
function concat(chunks, length) {
  const out = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
  return out;
}

export async function inspectKataGoNetworkFile(file) {
  if (!file || typeof file.name !== "string") throw new Error("Choose a KataGo network file first.");
  const name = file.name.trim();
  const isBinary = name.toLowerCase().endsWith(".bin.gz");
  const isText = name.toLowerCase().endsWith(".txt.gz");
  if (!isBinary && !isText) throw new Error("Unsupported file extension. Import the original KataGo .bin.gz or .txt.gz network file.");
  if (!Number.isSafeInteger(file.size) || file.size < MIN_HEADER_BYTES || file.size > MAX_COMPRESSED_BYTES)
    throw new Error(`The network file must be between 128 bytes and ${(MAX_COMPRESSED_BYTES / 1e9).toFixed(1)} GB compressed.`);
  const prefix = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  if (prefix[0] !== 0x1f || prefix[1] !== 0x8b) throw new Error("The selected file is not gzip-compressed (missing gzip signature). The network was not imported.");
  const tokens = await readGzipHeader(file);
  const networkName = String(tokens[0] || "");
  const modelVersion = Number(tokens[1]);
  const inputChannels = Number(tokens[2]);
  const globalChannels = Number(tokens[3]);
  if (!networkName || !Number.isInteger(modelVersion) || modelVersion < 3 || modelVersion > 17 ||
      !Number.isInteger(inputChannels) || inputChannels < 1 || !Number.isInteger(globalChannels) || globalChannels < 1)
    throw new Error("The KataGo model header has invalid fields or uses a model version outside this browser engine's supported v3–v17 range.");
  const metaEncoderVersion = modelVersion >= 15 ? Number(tokens[11]) : 0;
  if (modelVersion >= 15 && !Number.isInteger(metaEncoderVersion))
    throw new Error("The model header is incomplete: model v15+ must declare its metadata encoder version.");
  if (![0, 1].includes(metaEncoderVersion))
    throw new Error(`Unsupported KataGo metadata encoder version ${metaEncoderVersion}. This WASM build supports only standard (0) and Human SL (1) encoding.`);

  const family = FAMILY_RULES.find(item => item.pattern.test(networkName));
  if (!family) throw new Error(`Unsupported KataGo architecture: ${networkName || "unknown model"}. Supported families are B6, B10, B18, Human SL, TF3 B11, B20, B28 and B40.`);
  const format = isBinary ? "katago-binary-gzip" : "katago-text-gzip";
  if (family.format && family.format !== format)
    throw new Error(`${family.label} must use ${family.format === "katago-binary-gzip" ? ".bin.gz" : ".txt.gz"}; this file uses ${isBinary ? ".bin.gz" : ".txt.gz"}.`);
  if (modelVersion < family.minVersion)
    throw new Error(`${family.label} requires model version ${family.minVersion} or newer; this file declares v${modelVersion}.`);
  if (metaEncoderVersion !== family.metaEncoder)
    throw new Error(`${family.label} requires metadata encoder ${family.metaEncoder}; this file declares ${metaEncoderVersion}.`);
  if (family.kind === "humanSL" && modelVersion !== 15)
    throw new Error("This Human SL runtime is validated for the B18/C384 Human SL model v15 architecture. Other versions are not yet supported.");

  return Object.freeze({
    familyId: family.id,
    kind: family.kind,
    label: family.label,
    networkName,
    modelVersion,
    inputChannels,
    globalChannels,
    metaEncoderVersion,
    format,
    extension: isBinary ? ".bin.gz" : ".txt.gz",
    minModelVersion: family.minVersion,
    originalFileName: name,
    bytes: file.size,
  });
}

export function importedNetworkId(sha256) {
  const digest = String(sha256 || "").toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(digest)) throw new Error("Cannot create an imported network ID without a valid SHA-256 digest.");
  return `import-${digest.slice(0, 24)}`;
}

export function safeOriginalNetworkFilename(value, fallback = "katago-network.bin.gz") {
  const raw = String(value || fallback).split(/[\\/]/).at(-1).replace(/[\u0000-\u001f\u007f]/g, "").trim();
  return raw && /\.(?:bin|txt)\.gz$/i.test(raw) ? raw : fallback;
}
