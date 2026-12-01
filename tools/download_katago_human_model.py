#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Download and verify KataGo's optional Human SL network.

The model is only loaded by the browser after a visitor explicitly selects the
Human SL opponent/analysis. This build-time downloader puts it on the same
origin so COEP does not block the runtime fetch.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

# Import helper robustly when this script is run directly or loaded from tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from resumable_model_download import download_verified

MODEL_ID = "b18c384nbt-humanv0"
EXPECTED_BYTES = 99_066_230
EXPECTED_SHA256 = "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"
OFFICIAL_URL = "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz"
MIRROR_URL = (
    "https://huggingface.co/salty-flower/weiqi-models/resolve/"
    "4e432c4280c6a447c264084f825ee512e91a21e3/payload/b18c384nbt-humanv0.bin.gz"
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, expected_bytes: int = EXPECTED_BYTES, expected_sha: str = EXPECTED_SHA256) -> None:
    size = path.stat().st_size
    if size != expected_bytes:
        raise ValueError(f"wrong model size: expected {expected_bytes:,} bytes, received {size:,}")
    actual = digest(path)
    if actual != expected_sha:
        raise ValueError(f"Human SL SHA-256 mismatch: expected {expected_sha}, got {actual}")
    with gzip.open(path, "rb") as stream:
        while stream.read(1024 * 1024):
            pass


def download(
    url: str,
    target: Path,
    timeout: int = 90,
    retries: int = 5,
    fallback_urls: tuple[str, ...] | list[str] = (),
    retry_delay: float = 1.0,
) -> None:
    """Download, resume and verify the exact Human SL artifact before install."""
    download_verified(
        [url, *fallback_urls], target, EXPECTED_BYTES,
        lambda path: verify(path, EXPECTED_BYTES, EXPECTED_SHA256),
        timeout=timeout, retries=retries, retry_delay=retry_delay,
        user_agent="Go-Board-Fellow-NN/2.0 Human SL model installer",
        label="human-model",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-file", type=Path, help="verify and install a pre-downloaded copy")
    parser.add_argument("--url", action="append", dest="urls", help="additional mirror URL; official and pinned Hugging Face mirror are defaults")
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("KATAGO_HUMAN_MODEL_TIMEOUT", "90")),
                        help="per-request timeout in seconds (default: 90)")
    parser.add_argument("--retries", type=int, default=int(os.environ.get("KATAGO_HUMAN_MODEL_RETRIES", "5")),
                        help="attempts per source before trying the next mirror (default: 5)")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.source_file:
            source = args.source_file.resolve()
            print(f"[human-model] verifying provided file: {source}")
            verify(source)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{MODEL_ID}.", suffix=".part", dir=output.parent)
            temp = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as destination, source.open("rb") as origin:
                    shutil.copyfileobj(origin, destination, 1024 * 1024)
                    destination.flush()
                    os.fsync(destination.fileno())
                verify(temp)
                os.replace(temp, output)
                (output.with_name(output.name + ".source.json")).write_text(
                    json.dumps({"source_url": source.as_uri(), "bytes": output.stat().st_size}, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            finally:
                temp.unlink(missing_ok=True)
        else:
            download(OFFICIAL_URL, output, timeout=args.timeout, retries=args.retries,
                     fallback_urls=[MIRROR_URL, *(args.urls or [])])
        verify(output)
        print(f"[human-model] OK installed {output} ({output.stat().st_size:,} bytes; SHA-256 {digest(output)})")
        return 0
    except Exception as exc:
        print(f"[human-model] FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
