#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Fetch and verify the public KataGo g170e b10c128 network used by Browser KataGo.

The source is the official katagotraining.org media endpoint. The byte count and
SHA-256 are pinned from the independently published weiqi-models-v1 artifact
manifest. This is a KataGo TEXT-float network: its `.txt.gz` suffix is semantically
significant because KataGo chooses the float decoder from the filename passed to
`kgeLoad`. Never rename or relabel this file as `.bin.gz`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import urllib.error
import urllib.request

MODEL_ID = "g170e-b10c128-s1141046784-d204142634"
MODEL_URL = (
    "https://media.katagotraining.org/uploaded/networks/models/kata1/"
    "kata1-b10c128-s1141046784-d204142634.txt.gz"
)
MODEL_BYTES = 14_466_254
MODEL_SHA256 = "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4"
# Immutable Hugging Face mirror revision. Its published artifact manifest records
# this exact model's byte count and SHA-256, matching the official media URL.
MODEL_MIRROR_URL = (
    "https://huggingface.co/salty-flower/weiqi-models/resolve/"
    "4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b10c128.txt.gz"
)
USER_AGENT = "Go-Board-Fellow-NN/2.0 model-bootstrap"
CHUNK = 1024 * 1024

# Import from the same tools directory whether this file is executed directly or
# loaded by an importlib-based test harness.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from resumable_model_download import download_verified


def digest_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(path: pathlib.Path, expected_bytes: int | None = None,
             expected_sha256: str | None = None) -> tuple[int, str]:
    # Resolve defaults at call time so tests and callers can safely override the
    # pinned metadata without reloading this module.
    expected_bytes = MODEL_BYTES if expected_bytes is None else expected_bytes
    expected_sha256 = MODEL_SHA256 if expected_sha256 is None else expected_sha256
    if not path.is_file():
        raise ValueError(f"network file does not exist: {path}")
    size = path.stat().st_size
    if size != expected_bytes:
        raise ValueError(f"network size mismatch: expected {expected_bytes:,} bytes, got {size:,}")
    actual = digest_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"network SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    # Read the complete stream. gzip validates the trailer/CRC at EOF, not merely
    # the magic bytes; malformed/truncated downloads are therefore rejected.
    decompressed = 0
    with gzip.open(path, "rb") as stream:
        while True:
            block = stream.read(CHUNK)
            if not block:
                break
            decompressed += len(block)
    if decompressed < 1024 * 1024:
        raise ValueError(f"network decompressed to an implausibly small payload ({decompressed:,} bytes)")
    return size, actual


def require_text_model_suffix(output: pathlib.Path) -> None:
    if not output.name.endswith(".txt.gz"):
        raise ValueError(
            f"the approved g170e network is text-float format and must retain a .txt.gz suffix: {output}"
        )


def download(
    url: str,
    output: pathlib.Path,
    timeout: int = 90,
    retries: int = 5,
    fallback_urls: tuple[str, ...] | list[str] = (),
    retry_delay: float = 1.0,
) -> tuple[int, str]:
    """Download with HTTP Range resume, bounded retries, mirrors and full validation."""
    require_text_model_suffix(output)

    urls = list(dict.fromkeys([url, *fallback_urls]))
    # Keep the official KataGo training-media endpoint first. The immutable
    # Hugging Face artifact is a verified fallback for networks where the
    # canonical host is blocked or unavailable; custom URLs also remain first.
    print(
        f"[model] Download retry policy: {retries} attempts per source, "
        f"{timeout}s read/connect timeout; interrupted bytes are retained and resumed."
    )
    return download_verified(
        urls, output, MODEL_BYTES,
        lambda path: validate(path),
        timeout=timeout, retries=retries, retry_delay=retry_delay,
        user_agent=USER_AGENT, label="model",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path, help="destination for the verified text-format .txt.gz network")
    parser.add_argument("--source-file", type=pathlib.Path, help="verify/copy a pre-downloaded exact network instead of downloading")
    parser.add_argument("--url", default=MODEL_URL, help=argparse.SUPPRESS)
    parser.add_argument("--mirror-url", action="append", dest="mirror_urls", default=None,
                        help="additional verified-source candidate; may be repeated")
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("KATAGO_MODEL_TIMEOUT", "90")),
                        help="per-request timeout in seconds (default: 90)")
    parser.add_argument("--retries", type=int, default=int(os.environ.get("KATAGO_MODEL_RETRIES", "5")),
                        help="attempts per source before trying the next mirror (default: 5)")
    args = parser.parse_args()
    try:
        require_text_model_suffix(args.output)
        if args.source_file:
            source = args.source_file.expanduser().resolve()
            size, sha = validate(source)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if source != args.output.resolve():
                fd, tmp_name = tempfile.mkstemp(prefix=f".{args.output.name}.", suffix=".part", dir=args.output.parent)
                tmp = pathlib.Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as destination, source.open("rb") as origin:
                        shutil.copyfileobj(origin, destination, CHUNK)
                        destination.flush()
                        os.fsync(destination.fileno())
                    copied_size, copied_sha = validate(tmp)
                    if (copied_size, copied_sha) != (size, sha):
                        raise ValueError("local model changed while it was being copied")
                    os.replace(tmp, args.output)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
            (args.output.with_name(args.output.name + ".source.json")).write_text(
                json.dumps({"source_url": source.as_uri(), "bytes": size}, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(f"[model] Imported verified local network: {args.output} ({size:,} bytes; sha256={sha})")
        else:
            mirrors = args.mirror_urls if args.mirror_urls is not None else [MODEL_MIRROR_URL]
            download(args.url, args.output, timeout=args.timeout, retries=args.retries,
                     fallback_urls=mirrors)
    except Exception as exc:
        print(f"[model] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
