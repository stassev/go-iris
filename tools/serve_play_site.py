#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Serve the unified Go Board Fellow app and sibling photo recognizer.

The project root is served so /site-play/ can embed /site-browser/ same-origin.
Threaded Browser KataGo requires the COOP/COEP headers on both paths.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
import re
import secrets
import socket
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODEL_DOWNLOAD_JOBS: dict[str, dict] = {}
_MODEL_DOWNLOAD_JOBS_LOCK = threading.Lock()

# Fixed, version-pinned sources only. The browser requests these IDs from this
# same-origin server; it never supplies an arbitrary URL (no open proxy/SSRF).
MODEL_DOWNLOADS = {
    "b6c96": {
        "bytes": 4_967_720,
        "sha256": "48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb",
        "sources": (
            ("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b6c96-s175395328-d26788732.txt.gz"),
            ("pinned-mirror", "https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b6c96.txt.gz"),
        ),
    },
    "b10c128": {
        "bytes": 14_466_254,
        "sha256": "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4",
        "sources": (
            ("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b10c128-s1141046784-d204142634.txt.gz"),
            ("pinned-mirror", "https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b10c128.txt.gz"),
        ),
    },
    "humanSL": {
        "bytes": 99_066_230,
        "sha256": "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5",
        "sources": (
            ("official", "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz"),
            ("pinned-mirror", "https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/b18c384nbt-humanv0.bin.gz"),
        ),
    },
    # The current kata1 TF3, B18, B20, B28 and B40 networks are large binary-format gzip downloads. Their
    # compressed size changes only when upstream replaces the network, so the
    # relay pins the exact official filename, stages the transfer, validates
    # the entire gzip stream/CRC and computes a SHA-256 for the browser to
    # independently verify before Cache Storage accepts it.
    "tf3b11c768": {
        "filename": "kata1-tf3-b11c768-s12382M-d6533M.bin.gz",
        "dynamic_integrity": True,
        "max_bytes": 800_000_000,
        "min_decompressed_bytes": 200_000_000,
        "max_decompressed_bytes": 600_000_000,
        "sources": (
            ("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b11c768-s12382M-d6533M.bin.gz"),
        ),
    },
    "b18c384nbt": {
        "filename": "kata1-b18c384nbt-s9996604416-d4316597426.bin.gz",
        "dynamic_integrity": True, "max_bytes": 400_000_000,
        "min_decompressed_bytes": 100_000_000, "max_decompressed_bytes": 650_000_000,
        "sources": (("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"),),
    },
    "b20c256": {
        "filename": "kata1-b20c256x2-s5303129600-d1228401921.bin.gz",
        "dynamic_integrity": True, "max_bytes": 260_000_000,
        "min_decompressed_bytes": 70_000_000, "max_decompressed_bytes": 300_000_000,
        "sources": (("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b20c256x2-s5303129600-d1228401921.bin.gz"),),
    },
    "b28c512nbt": {
        "filename": "kata1-zhizi-b28c512nbt-muonfd2.bin.gz",
        "dynamic_integrity": True, "max_bytes": 650_000_000,
        "min_decompressed_bytes": 240_000_000, "max_decompressed_bytes": 650_000_000,
        "sources": (("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-zhizi-b28c512nbt-muonfd2.bin.gz"),),
    },
    "b40c768nbt": {
        "filename": "kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz",
        "dynamic_integrity": True, "max_bytes": 1_500_000_000,
        "min_decompressed_bytes": 750_000_000, "max_decompressed_bytes": 1_800_000_000,
        "sources": (("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz"),),
    },
}

def _is_play_source(path: str) -> bool:
    """Return true for mutable hand-authored app resources served by this dev server."""
    return path.startswith(("/site-play/", "/site-browser/")) and Path(path).suffix.lower() in {
        ".html", ".js", ".mjs", ".css", ".json", ".svg",
    }


class Handler(SimpleHTTPRequestHandler):
    server_version = "GoBoardFellowUnified/3.0"

    def end_headers(self):
        # Browser KataGo needs cross-origin isolation for threaded WASM. Apply
        # the headers consistently to the play app, photo iframe, JSON polling,
        # staged model files and ordinary static assets from this one origin.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        # Hand-authored browser modules must not be served stale after an update
        # or ZIP overlay; the model service worker handles verified model caches.
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def send_head(self):
        # Never let stale If-Modified-Since/If-None-Match validators mask an
        # updated hand-authored app source after a ZIP overlay. The app's model
        # service worker owns verified binary/model caching independently.
        path = urlsplit(self.path).path
        if _is_play_source(path):
            for header in ("If-Modified-Since", "If-None-Match"):
                if header in self.headers:
                    del self.headers[header]
        return super().send_head()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/__model-download-progress__/"):
            self._serve_dynamic_job_progress(path.removeprefix("/__model-download-progress__/"))
            return
        if path.startswith("/__model-download-file__/"):
            self._serve_dynamic_job_file(path.removeprefix("/__model-download-file__/"))
            return
        if path.startswith("/__model-download-cleanup__/"):
            self._cleanup_dynamic_job(path.removeprefix("/__model-download-cleanup__/"))
            return
        if path.startswith("/__model-download__/"):
            model_id = path.removeprefix("/__model-download__/")
            if "/" in model_id or not model_id:
                self.send_error(404, "Unknown model download.")
                return
            self._serve_model_download(model_id)
            return
        if self.path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/site-play/")
            self.end_headers()
            return
        super().do_GET()

    def _serve_model_download(self, model_id: str) -> None:
        """Relay one pinned model from its official source, then pinned mirror.

        The relay follows upstream redirects in Python, avoiding browser CORS.
        Content is streamed (not buffered) and the browser independently checks
        exact size and SHA-256 before placing it in Cache Storage.
        """
        spec = MODEL_DOWNLOADS.get(model_id)
        if spec is None:
            self.send_error(404, "Unknown model download ID.")
            return
        if spec.get("dynamic_integrity"):
            self._serve_dynamic_model_download(model_id, spec)
            return

        errors: list[str] = []
        upstream = None
        selected_source = None
        for source_name, source_url in spec["sources"]:
            request = Request(source_url, headers={
                "User-Agent": "Go-Board-Fellow-NN/3.0 model downloader",
                "Accept-Encoding": "identity",
            })
            try:
                candidate = urlopen(request, timeout=120)
                declared = candidate.headers.get("Content-Length")
                if declared and int(declared) != int(spec["bytes"]):
                    candidate.close()
                    raise ValueError(
                        f"{source_name} returned {declared} bytes; expected {spec['bytes']}"
                    )
                upstream = candidate
                selected_source = source_name
                break
            except Exception as exc:  # Try only the next fixed, pinned source.
                errors.append(f"{source_name}: {type(exc).__name__}: {exc}")

        if upstream is None:
            detail = " | ".join(errors)[:1600]
            body = ("Unable to download this pinned Go model from the official source "
                    "or configured mirror. Check this computer's network/firewall.\n" + detail).encode()
            self.send_response(502)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        total = 0
        self.send_response(200)
        self.send_header("Content-Type", "application/gzip")
        self.send_header("Content-Length", str(spec["bytes"]))
        self.send_header("X-Model-Source", selected_source or "official")
        self.send_header("X-Model-FileName", spec.get("filename", model_id))
        self.send_header("X-Model-SHA256", spec["sha256"])
        self.end_headers()
        try:
            with upstream:
                while True:
                    chunk = upstream.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > int(spec["bytes"]):
                        self.close_connection = True
                        return
                    self.wfile.write(chunk)
                    self.wfile.flush()
            if total != int(spec["bytes"]):
                # Headers are already sent, so deliberately terminate the body.
                # Fetch will reject the short Content-Length; it is never cached.
                self.close_connection = True
                print(
                    f"[unified-http] model {model_id} truncated: {total}/{spec['bytes']} bytes",
                    flush=True,
                )
                return
            print(
                f"[unified-http] model {model_id} relayed {total:,} bytes from {selected_source}",
                flush=True,
            )
        except (BrokenPipeError, ConnectionResetError):
            print(f"[unified-http] model {model_id} download client disconnected at {total:,} bytes", flush=True)
        except Exception as exc:
            self.close_connection = True
            print(f"[unified-http] model {model_id} relay failed after {total:,} bytes: {exc}", flush=True)


    @staticmethod
    def _valid_download_job_id(job_id: str) -> bool:
        return bool(re.fullmatch(r"[A-Za-z0-9_-]{20,100}", job_id or ""))

    def _json_response(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_dynamic_model_download(self, model_id: str, spec: dict) -> None:
        """Start the TF3 upstream fetch asynchronously and return a job ID.

        The browser polls the job while the selected official model is fetched
        and validated on this server. Only after gzip CRC/size validation does
        the browser receive a second, same-origin download stream. The browser
        independently recomputes the SHA-256 before Cache Storage accepts it.
        """
        job_id = secrets.token_urlsafe(24)
        now = time.monotonic()
        with _MODEL_DOWNLOAD_JOBS_LOCK:
            # Remove abandoned completed/error jobs after one hour. Active jobs
            # are retained; their progress is meaningful to a connected browser.
            for old_id, old in list(_MODEL_DOWNLOAD_JOBS.items()):
                if old.get("status") not in ("connecting", "downloading") and now - old.get("updated", now) > 3600:
                    old_path = old.get("path")
                    if old_path:
                        try: os.unlink(old_path)
                        except FileNotFoundError: pass
                    _MODEL_DOWNLOAD_JOBS.pop(old_id, None)
            _MODEL_DOWNLOAD_JOBS[job_id] = {
                "status": "connecting", "loaded": 0, "total": 0,
                "created": now, "updated": now, "model_id": model_id,
                "filename": spec.get("filename", f"{model_id}.bin.gz"),
                "error": None, "path": None,
                "cancel_event": threading.Event(), "upstream": None,
            }
        worker = threading.Thread(
            target=self._stage_dynamic_model_job,
            args=(job_id, model_id, dict(spec)),
            name=f"model-download-{model_id}", daemon=True,
        )
        worker.start()
        self._json_response(202, {"jobId": job_id, "status": "connecting"})

    def _stage_dynamic_model_job(self, job_id: str, model_id: str, spec: dict) -> None:
        max_bytes = int(spec.get("max_bytes", 800_000_000))
        min_uncompressed = int(spec.get("min_decompressed_bytes", 1))
        max_uncompressed = int(spec.get("max_decompressed_bytes", 1_000_000_000))
        upstream = None
        selected_source = None
        staged_path = None
        try:
            fd, staged_path = tempfile.mkstemp(prefix="gobf-tf3-", suffix=".bin.gz")
            os.close(fd)
            errors: list[str] = []
            for source_name, source_url in spec["sources"]:
                request = Request(source_url, headers={
                    "User-Agent": "Go-Board-Fellow-NN/3.0 model downloader",
                    "Accept-Encoding": "identity",
                })
                try:
                    candidate = urlopen(request, timeout=15)
                    declared = candidate.headers.get("Content-Length")
                    if declared and int(declared) > max_bytes:
                        candidate.close()
                        raise ValueError(f"{source_name} declared {declared} bytes; maximum is {max_bytes}")
                    upstream = candidate
                    selected_source = source_name
                    with _MODEL_DOWNLOAD_JOBS_LOCK:
                        job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                        if job:
                            job["upstream"] = candidate
                            cancelled = job["cancel_event"].is_set()
                        else:
                            cancelled = True
                    if cancelled:
                        candidate.close()
                        raise InterruptedError("cancelled by user")
                    try:
                        sock = getattr(getattr(getattr(candidate, "fp", None), "raw", None), "_sock", None)
                        if sock is not None: sock.settimeout(3)
                    except Exception:
                        pass
                    break
                except Exception as exc:
                    errors.append(f"{source_name}: {type(exc).__name__}: {exc}")
            if upstream is None:
                raise RuntimeError(" | ".join(errors)[:1600] or "No official model source is configured")

            declared_total = int(upstream.headers.get("Content-Length") or 0)
            with _MODEL_DOWNLOAD_JOBS_LOCK:
                job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                if job:
                    job.update(status="downloading", total=declared_total, updated=time.monotonic())

            digest = hashlib.sha256()
            total = 0
            last_progress = time.monotonic()
            with upstream, open(staged_path, "wb") as staged:
                while True:
                    with _MODEL_DOWNLOAD_JOBS_LOCK:
                        job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                        cancelled = not job or job["cancel_event"].is_set()
                    if cancelled: raise InterruptedError("cancelled by user")
                    try:
                        chunk = upstream.read(1024 * 1024)
                    except (socket.timeout, TimeoutError):
                        with _MODEL_DOWNLOAD_JOBS_LOCK:
                            job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                            cancelled = not job or job["cancel_event"].is_set()
                        if cancelled: raise InterruptedError("cancelled by user")
                        if time.monotonic() - last_progress > 180:
                            raise TimeoutError("upstream transfer stalled for more than 180 seconds")
                        continue
                    if not chunk:
                        break
                    last_progress = time.monotonic()
                    total += len(chunk)
                    if total > max_bytes or (declared_total and total > declared_total):
                        raise ValueError(f"{model_id} exceeded its declared/safety byte limit")
                    digest.update(chunk)
                    staged.write(chunk)
                    with _MODEL_DOWNLOAD_JOBS_LOCK:
                        job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                        if job:
                            job.update(status="downloading", loaded=total,
                                       total=declared_total or job.get("total", 0), updated=time.monotonic())
            if total < 1024:
                raise ValueError(f"{model_id} download is implausibly short ({total} bytes)")
            if declared_total and total != declared_total:
                raise ValueError(f"{model_id} download was truncated ({total}/{declared_total} bytes)")

            with _MODEL_DOWNLOAD_JOBS_LOCK:
                job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                if not job or job["cancel_event"].is_set(): raise InterruptedError("cancelled by user")
            decompressed = 0
            try:
                with open(staged_path, "rb") as staged, gzip.GzipFile(fileobj=staged, mode="rb") as stream:
                    while True:
                        block = stream.read(4 * 1024 * 1024)
                        if not block:
                            break
                        decompressed += len(block)
                        if decompressed > max_uncompressed:
                            raise ValueError(f"{model_id} expands beyond the {max_uncompressed:,}-byte safety limit")
            except Exception as exc:
                raise ValueError(f"{model_id} is not a complete valid gzip model: {exc}") from exc
            if decompressed < min_uncompressed:
                raise ValueError(f"{model_id} expands to only {decompressed:,} bytes; expected at least {min_uncompressed:,}")

            with _MODEL_DOWNLOAD_JOBS_LOCK:
                job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                if job and not job["cancel_event"].is_set():
                    job.update(status="complete", loaded=total, total=total, bytes=total,
                               sha256=digest.hexdigest(), source=selected_source or "official",
                               format="katago-binary-gzip", decompressedBytes=decompressed,
                               path=staged_path, updated=time.monotonic())
                else:
                    raise InterruptedError("cancelled by user")
            print(
                f"[unified-http] model {model_id} staged {total:,} bytes from {selected_source}; "
                f"gzip expands to {decompressed:,} bytes; SHA-256 {digest.hexdigest()}",
                flush=True,
            )
        except Exception as exc:
            if upstream is not None:
                try: upstream.close()
                except Exception: pass
            if staged_path:
                try: os.unlink(staged_path)
                except FileNotFoundError: pass
            with _MODEL_DOWNLOAD_JOBS_LOCK:
                job = _MODEL_DOWNLOAD_JOBS.get(job_id)
                if job:
                    cancelled = job["cancel_event"].is_set() or isinstance(exc, InterruptedError)
                    job.update(status="cancelled" if cancelled else "error",
                               error="Download cancelled by user." if cancelled else f"{type(exc).__name__}: {exc}",
                               upstream=None, path=None, updated=time.monotonic())

    def _serve_dynamic_job_progress(self, job_id: str) -> None:
        if not self._valid_download_job_id(job_id):
            self.send_error(404, "Unknown model download job.")
            return
        with _MODEL_DOWNLOAD_JOBS_LOCK:
            job = _MODEL_DOWNLOAD_JOBS.get(job_id)
            if job is not None:
                payload = {key: value for key, value in job.items() if key not in {"path", "cancel_event", "upstream"}}
            else:
                payload = None
        if payload is None:
            self.send_error(404, "Model download job expired or was cleaned up.")
            return
        self._json_response(200, payload)

    def _serve_dynamic_job_file(self, job_id: str) -> None:
        if not self._valid_download_job_id(job_id):
            self.send_error(404, "Unknown model download job.")
            return
        with _MODEL_DOWNLOAD_JOBS_LOCK:
            job = _MODEL_DOWNLOAD_JOBS.get(job_id)
            snapshot = dict(job) if job else None
        if not snapshot:
            self.send_error(404, "Model download job expired or was cleaned up.")
            return
        if snapshot.get("status") != "complete" or not snapshot.get("path"):
            self.send_error(409, "The model has not completed server-side validation.")
            return
        path = snapshot["path"]
        self.send_response(200)
        self.send_header("Content-Type", "application/gzip")
        self.send_header("Content-Length", str(snapshot["bytes"]))
        self.send_header("X-Model-Source", snapshot["source"])
        self.send_header("X-Model-SHA256", snapshot["sha256"])
        self.send_header("X-Model-Bytes", str(snapshot["bytes"]))
        self.send_header("X-Model-Format", snapshot["format"])
        self.send_header("X-Model-FileName", snapshot.get("filename", f"{snapshot['model_id']}.bin.gz"))
        self.send_header("X-Model-Decompressed-Bytes", str(snapshot["decompressedBytes"]))
        self.end_headers()
        sent = 0
        try:
            with open(path, "rb") as staged:
                while True:
                    chunk = staged.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    sent += len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            print(f"[unified-http] model {snapshot['model_id']} browser relay disconnected at {sent:,} bytes", flush=True)
        finally:
            self._remove_dynamic_job(job_id)

    def _remove_dynamic_job(self, job_id: str) -> None:
        with _MODEL_DOWNLOAD_JOBS_LOCK:
            job = _MODEL_DOWNLOAD_JOBS.pop(job_id, None)
        if job and job.get("path"):
            try: os.unlink(job["path"])
            except FileNotFoundError: pass

    def _cleanup_dynamic_job(self, job_id: str) -> None:
        if not self._valid_download_job_id(job_id):
            self.send_error(404, "Unknown model download job.")
            return
        with _MODEL_DOWNLOAD_JOBS_LOCK:
            job = _MODEL_DOWNLOAD_JOBS.get(job_id)
            if job is None:
                self._json_response(200, {"cleaned": True, "alreadyGone": True})
                return
            if job.get("status") in ("connecting", "downloading", "cancelling"):
                job["cancel_event"].set()
                upstream = job.get("upstream")
                job.update(status="cancelling", updated=time.monotonic())
                staged = None
            else:
                upstream = None
                staged = job.get("path")
                _MODEL_DOWNLOAD_JOBS.pop(job_id, None)
        if upstream is not None:
            try: upstream.close()
            except Exception: pass
        if staged:
            try: os.unlink(staged)
            except FileNotFoundError: pass
        self._json_response(200, {"cleaned": True, "cancelling": upstream is not None or staged is None})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--site", type=Path, default=PROJECT_ROOT,
                    help="Project root (or the site's site-play/ directory).")
    args = ap.parse_args()
    requested = args.site.resolve()
    project = requested.parent if requested.name == "site-play" and (requested.parent / "site-browser").is_dir() else requested
    play_site = project / "site-play" if (project / "site-play").is_dir() else project
    if not (play_site / "index.html").is_file():
        raise SystemExit(f"play site index missing: {play_site}")
    if not (play_site / "engine" / "engine-assets.json").is_file():
        browser_manifest = project / "site-browser" / "engine" / "engine-assets.json"
        if browser_manifest.is_file():
            raise SystemExit(
                "play-site engine assets are not installed, but the photo-site engine is ready.\n"
                "Run ./tools/install_play_site_assets.sh to copy the already-built, verified assets."
            )
        raise SystemExit(
            "Browser KataGo has not been built yet; site-play cannot start without the real WASM/runtime and model files.\n"
            "Run ./tools/setup_browser_katago.sh first. It builds, verifies and installs the engine into both sites.\n"
            "Do not run install_play_site_assets.sh until site-browser/engine/engine-assets.json exists."
        )
    server = ThreadingHTTPServer((args.bind, args.port), partial(Handler, directory=str(project)))
    print(f"[unified-http] Go Board Fellow unified server 3.0")
    print(f"[unified-http] Serving project root {project}")
    print(f"[unified-http] Main application: http://{args.bind}:{args.port}/site-play/")
    print(f"[unified-http] Photo recognition: http://{args.bind}:{args.port}/site-browser/")
    print("[unified-http] COOP: same-origin · COEP: require-corp on both apps")
    print("[unified-http] Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[unified-http] Stopping.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
