#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Resumable, hash-verified HTTP downloader for large public model artifacts.

A deterministic .part file and validator sidecar survive interrupted runs. HTTP
Range/If-Range are used when supported; servers that ignore Range safely trigger
a clean restart. Callers remain responsible for format-specific verification
(e.g. SHA-256 plus complete gzip CRC/stream validation) before installation.
"""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import socket
import time
import urllib.error
import urllib.request
from typing import Callable, Iterable, Any

CHUNK_SIZE = 1024 * 1024
TRANSIENT_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


class DownloadProtocolError(RuntimeError):
    """The server response cannot safely be appended to the current partial."""


class _RestartFromZero(DownloadProtocolError):
    """The remote object changed; retry without using the previous byte prefix."""


def _load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save_state(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _clear_partial(part: Path, state: Path) -> None:
    part.unlink(missing_ok=True)
    state.unlink(missing_ok=True)


def _response_status(response: Any) -> int:
    status = getattr(response, "status", None)
    if status is None and hasattr(response, "getcode"):
        status = response.getcode()
    return int(status or 200)


def _content_range(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", value.strip(), re.IGNORECASE)
    return tuple(map(int, match.groups())) if match else None


def _fsync_file(stream: Any) -> None:
    stream.flush()
    os.fsync(stream.fileno())


def download_one_url(
    url: str,
    partial_path: Path,
    state_path: Path,
    expected_bytes: int,
    *,
    timeout: int = 90,
    retries: int = 5,
    retry_delay: float = 1.0,
    chunk_size: int = CHUNK_SIZE,
    user_agent: str = "Go-Board-Fellow-NN/2.0 model-bootstrap",
    label: str = "model",
) -> Path:
    """Fetch exactly expected_bytes from url, retaining a partial on network error."""
    if expected_bytes <= 0 or retries < 1 or timeout <= 0 or chunk_size <= 0:
        raise ValueError("expected_bytes, retries, timeout and chunk_size must be positive")
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    state = _load_state(state_path)
    if state.get("url") != url:
        _clear_partial(partial_path, state_path)
        state = {"url": url}
    if partial_path.exists() and partial_path.stat().st_size > expected_bytes:
        _clear_partial(partial_path, state_path)
        state = {"url": url}
    if partial_path.exists() and partial_path.stat().st_size == expected_bytes:
        return partial_path

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        offset = partial_path.stat().st_size if partial_path.exists() else 0
        headers = {"User-Agent": user_agent, "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            validator = state.get("etag") or state.get("last_modified")
            if validator:
                headers["If-Range"] = validator
        request = urllib.request.Request(url, headers=headers)
        try:
            print(
                f"[{label}] attempt {attempt}/{retries}; "
                f"{'resuming at' if offset else 'starting at'} {offset:,}/{expected_bytes:,} bytes",
                flush=True,
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = _response_status(response)
                response_headers = getattr(response, "headers", {})
                etag = response_headers.get("ETag") if response_headers else None
                last_modified = response_headers.get("Last-Modified") if response_headers else None

                # If-Range should force HTTP 200 when the object changes. Defend
                # against servers/CDNs that return 206 with a changed validator.
                saved_validator = state.get("etag") or state.get("last_modified")
                new_validator = etag or last_modified
                if offset and saved_validator and new_validator and saved_validator != new_validator and status == 206:
                    _clear_partial(partial_path, state_path)
                    state = {"url": url, "etag": etag, "last_modified": last_modified}
                    _save_state(state_path, state)
                    raise _RestartFromZero("server object validator changed during resume; restarting from byte zero")

                if status == 206:
                    content_range = _content_range(response_headers.get("Content-Range") if response_headers else None)
                    if content_range is None:
                        raise DownloadProtocolError("HTTP 206 response omitted a valid Content-Range header")
                    start, end, total = content_range
                    if start != offset or end < start or total != expected_bytes or end >= total:
                        raise DownloadProtocolError(
                            f"unexpected Content-Range {content_range}; expected start {offset} and total {expected_bytes}"
                        )
                    mode = "ab" if offset else "wb"
                    write_offset = offset
                    expected_response_bytes = expected_bytes - offset
                elif status == 200:
                    # Range unsupported or If-Range changed: server sent the full
                    # representation, so replace (never append) the old partial.
                    mode = "wb"
                    write_offset = 0
                    expected_response_bytes = expected_bytes
                else:
                    raise DownloadProtocolError(f"unexpected HTTP status {status}")

                content_length = response_headers.get("Content-Length") if response_headers else None
                if content_length:
                    try:
                        announced = int(content_length)
                    except (TypeError, ValueError) as exc:
                        raise DownloadProtocolError(f"invalid Content-Length header: {content_length!r}") from exc
                    if announced != expected_response_bytes:
                        raise DownloadProtocolError(
                            f"server Content-Length is {announced:,}, expected {expected_response_bytes:,} bytes"
                        )

                state = {"url": url, "etag": etag, "last_modified": last_modified}
                _save_state(state_path, state)
                received = write_offset
                last_reported = (received * 100 // expected_bytes // 10) * 10 - 10
                with partial_path.open(mode) as destination:
                    while True:
                        block = response.read(chunk_size)
                        if not block:
                            break
                        received += len(block)
                        if received > expected_bytes:
                            raise DownloadProtocolError(
                                f"server sent more than expected ({received:,} > {expected_bytes:,} bytes)"
                            )
                        destination.write(block)
                        # Persist each block: a process kill should lose at most
                        # the current block, not the entire response buffer.
                        _fsync_file(destination)
                        pct = received * 100 // expected_bytes
                        if pct >= last_reported + 10 or received == expected_bytes:
                            print(f"[{label}] {received:,}/{expected_bytes:,} bytes ({pct}%)", flush=True)
                            last_reported = (pct // 10) * 10

                actual = partial_path.stat().st_size if partial_path.exists() else 0
                if actual != expected_bytes:
                    raise EOFError(
                        f"server closed after {actual:,}/{expected_bytes:,} bytes; "
                        "the partial download has been retained for resume"
                    )
                return partial_path

        except _RestartFromZero as exc:
            last_error = exc
            if attempt < retries:
                continue
            raise
        except DownloadProtocolError:
            # A malformed range/length is not safely resumable. Force the next
            # process invocation to start clean instead of repeating a bad Range.
            _clear_partial(partial_path, state_path)
            raise
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 416:
                actual = partial_path.stat().st_size if partial_path.exists() else 0
                if actual == expected_bytes:
                    return partial_path
                _clear_partial(partial_path, state_path)
                state = {"url": url}
            elif exc.code not in TRANSIENT_HTTP_CODES:
                raise
        except (TimeoutError, socket.timeout, urllib.error.URLError, http.client.IncompleteRead, EOFError, ConnectionError, OSError) as exc:
            last_error = exc
            # Closing the output stream flushes Python's buffer. Sync once more
            # before reconnecting so the Range offset always reflects durable data.
            if partial_path.exists():
                with partial_path.open("ab") as durable:
                    _fsync_file(durable)
        if attempt < retries:
            delay = min(retry_delay * (2 ** (attempt - 1)), 12.0)
            print(
                f"[{label}] transient download failure: {last_error}; "
                f"retrying in {delay:g}s with resume",
                flush=True,
            )
            if delay > 0:
                time.sleep(delay)

    actual = partial_path.stat().st_size if partial_path.exists() else 0
    raise RuntimeError(
        f"download from {url} failed after {retries} attempts; kept resumable partial "
        f"{partial_path} ({actual:,}/{expected_bytes:,} bytes). Rerun the build to resume. "
        f"Last error: {last_error}"
    )


def download_verified(
    urls: Iterable[str],
    output_path: Path,
    expected_bytes: int,
    validator: Callable[[Path], Any],
    *,
    timeout: int = 90,
    retries: int = 5,
    retry_delay: float = 1.0,
    chunk_size: int = CHUNK_SIZE,
    user_agent: str = "Go-Board-Fellow-NN/2.0 model-bootstrap",
    label: str = "model",
) -> Any:
    """Try URLs in order, resume the active source, verify, then atomically install."""
    url_list = list(dict.fromkeys(urls))
    if not url_list:
        raise ValueError("at least one model URL is required")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(f".{output_path.name}.part")
    state_path = output_path.with_name(f".{output_path.name}.part.json")
    source_note = output_path.with_name(output_path.name + ".source.json")

    # Reuse a previously installed artifact only after the caller's full hash and
    # format validator accepts it. This prevents a later compile failure from
    # forcing another 14 MB/99 MB network transfer on the next build.
    if output_path.is_file():
        try:
            existing_result = validator(output_path)
        except Exception as exc:
            print(f"[{label}] existing model is not reusable; will replace after a verified download: {exc}", flush=True)
        else:
            if not source_note.exists():
                _save_state(source_note, {
                    "source_url": "pre-existing verified local artifact; original download source was not recorded",
                    "bytes": output_path.stat().st_size,
                })
            print(f"[{label}] already installed and fully verified: {output_path}", flush=True)
            return existing_result

    state = _load_state(state_path)
    active_url = state.get("url")
    if active_url in url_list:
        url_list = [active_url, *(url for url in url_list if url != active_url)]

    errors: list[str] = []
    for url in url_list:
        try:
            print(f"[{label}] source: {url}", flush=True)
            download_one_url(
                url, partial_path, state_path, expected_bytes,
                timeout=timeout, retries=retries, retry_delay=retry_delay,
                chunk_size=chunk_size, user_agent=user_agent, label=label,
            )
            try:
                result = validator(partial_path)
            except Exception:
                # A full-size file that fails its pinned digest/gzip check is not
                # resumable. Discard it and allow the next verified mirror.
                _clear_partial(partial_path, state_path)
                raise
            os.replace(partial_path, output_path)
            state_path.unlink(missing_ok=True)
            _save_state(source_note, {"source_url": url, "bytes": output_path.stat().st_size})
            print(f"[{label}] verified source used: {url}", flush=True)
            print(f"[{label}] installed verified file: {output_path}", flush=True)
            return result
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            print(f"[{label}] source failed: {type(exc).__name__}: {exc}", flush=True)
            # Keep an incomplete partial for the active URL. Switching URL on the
            # next loop iteration resets it safely; next process run tries the
            # sidecar's last URL first.

    partial_size = partial_path.stat().st_size if partial_path.exists() else 0
    resume_note = (
        f"Resumable partial retained at {partial_path} ({partial_size:,} bytes)."
        if partial_size else "No resumable bytes were retained."
    )
    raise RuntimeError(
        f"all {len(url_list)} model source(s) failed for {output_path.name}. {resume_note}\n  "
        + "\n  ".join(errors)
    )
