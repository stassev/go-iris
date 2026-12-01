# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_play_site_installer_preserves_its_dedicated_game_module_and_katago_adapter() -> None:
    with tempfile.TemporaryDirectory() as td:
        project = Path(td) / "project"
        (project / "tools").mkdir(parents=True)
        (project / "site-browser" / "engine").mkdir(parents=True)
        (project / "site-browser").mkdir(exist_ok=True)
        (project / "site-play" / "lib").mkdir(parents=True)
        for name in ("engine-assets.json", "kata-worker.js", "kataeval-mt.js", "kataeval-mt.wasm", "model-b10c128.txt.gz", "b18c384nbt-humanv0.bin.gz"):
            (project / "site-browser" / "engine" / name).write_bytes(("asset:" + name).encode())
        # The photo-site module is deliberately incompatible and must never be copied.
        (project / "site-browser" / "browser-katago.mjs").write_text("// photo-site adapter", encoding="utf-8")
        (project / "site-browser" / "go-game.mjs").write_text("// photo-site Go rules module", encoding="utf-8")
        play_game = (
            '// dedicated Play-site game module\n'
            'if (props.PL?.[0] === "B" || props.PL?.[0] === "W") node.nextColor = props.PL[0];\n'
            'if (props.XAD?.includes("1")) node.agaDisputeResumed = true;\n'
            'if (props.XAF?.includes("1")) node.agaGameFinalized = true;\n'
        )
        play_game_path = project / "site-play" / "lib" / "go-game.mjs"
        play_game_path.write_text(play_game, encoding="utf-8")
        play_adapter = (
            '// dedicated Play-site adapter\n'
            'const manifest = {};\n'
            'const fixture = { async evaluateOwnership(position) {} };\n'
            'if (manifest?.ownershipApiVersion !== "tree-direct-nn-v2") {}\n'
        )
        adapter_path = project / "site-play" / "lib" / "browser-katago.mjs"
        adapter_path.write_text(play_adapter, encoding="utf-8")
        script = project / "tools" / "install_play_site_assets.sh"
        shutil.copy2(ROOT / "tools" / "install_play_site_assets.sh", script)
        result = subprocess.run(["bash", str(script)], cwd=project, text=True, capture_output=True, timeout=10)
        assert result.returncode == 0, result.stdout + result.stderr
        for name in ("engine-assets.json", "kata-worker.js", "kataeval-mt.js", "kataeval-mt.wasm", "model-b10c128.txt.gz", "b18c384nbt-humanv0.bin.gz"):
            assert (project / "site-play" / "engine" / name).read_bytes() == (project / "site-browser" / "engine" / name).read_bytes()
        assert adapter_path.read_text(encoding="utf-8") == play_adapter
        assert play_game_path.read_text(encoding="utf-8") == play_game
        assert (project / "site-play" / "lib" / "go-game.mjs").read_text(encoding="utf-8") != (project / "site-browser" / "go-game.mjs").read_text(encoding="utf-8")


def test_play_site_installer_refuses_to_substitute_photo_adapter_when_play_adapter_missing() -> None:
    with tempfile.TemporaryDirectory() as td:
        project = Path(td) / "project"
        (project / "tools").mkdir(parents=True)
        (project / "site-browser" / "engine").mkdir(parents=True)
        (project / "site-browser").mkdir(exist_ok=True)
        (project / "site-play" / "lib").mkdir(parents=True)
        for name in ("engine-assets.json", "kata-worker.js", "kataeval-mt.js", "kataeval-mt.wasm", "model-b10c128.txt.gz", "b18c384nbt-humanv0.bin.gz"):
            (project / "site-browser" / "engine" / name).write_bytes(("asset:" + name).encode())
        (project / "site-browser" / "browser-katago.mjs").write_text("// photo-site adapter", encoding="utf-8")
        (project / "site-browser" / "go-game.mjs").write_text("// photo-site module", encoding="utf-8")
        (project / "site-play" / "lib" / "go-game.mjs").write_text(
            'if (props.PL?.[0] === "B" || props.PL?.[0] === "W") node.nextColor = props.PL[0];\n'
            'if (props.XAD?.includes("1")) node.agaDisputeResumed = true;\n'
            'if (props.XAF?.includes("1")) node.agaGameFinalized = true;\n',
            encoding="utf-8",
        )
        script = project / "tools" / "install_play_site_assets.sh"
        shutil.copy2(ROOT / "tools" / "install_play_site_assets.sh", script)
        result = subprocess.run(["bash", str(script)], cwd=project, text=True, capture_output=True, timeout=10)
        assert result.returncode != 0
        assert "Refusing to substitute" in result.stderr
        assert not (project / "site-play" / "lib" / "browser-katago.mjs").exists()


def test_play_site_is_self_contained_and_imports_local_engine_modules() -> None:
    site = ROOT / "site-play"
    assert (site / "index.html").is_file()
    assert (site / "styles.css").is_file()
    assert (site / "app.mjs").is_file()
    assert (site / "play-core.mjs").is_file()
    app = (site / "app.mjs").read_text(encoding="utf-8")
    core = (site / "play-core.mjs").read_text(encoding="utf-8")
    assert 'from "./lib/browser-katago.mjs"' in app
    assert 'from "./lib/browser-katago.mjs"' in core
    assert 'from "./lib/go-game.mjs"' in core
    assert '"japanese"' in core and '"chinese"' in core
    assert "serializePlaySgf" in core and "scorePosition" in core
    subprocess.run(["node", "--check", str(site / "app.mjs")], check=True, timeout=10)
    subprocess.run(["node", str(site / "tests" / "test_play_core.mjs")], check=True, timeout=10)


def test_play_server_explains_build_vs_copy_prerequisite() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        play = root / "site-play"
        browser_engine = root / "site-browser" / "engine"
        (play).mkdir(parents=True)
        (play / "index.html").write_text("<html></html>", encoding="utf-8")
        script = ROOT / "tools" / "serve_play_site.py"

        # Before the browser engine exists, direct the user to the complete build.
        result = subprocess.run(
            ["python3", str(script), "--site", str(play)],
            text=True, capture_output=True, timeout=10,
        )
        assert result.returncode != 0
        assert "setup_browser_katago.sh" in result.stderr
        assert "Do not run install_play_site_assets.sh" in result.stderr

        # If only the copy step is missing, the installer is the correct action.
        browser_engine.mkdir(parents=True)
        (browser_engine / "engine-assets.json").write_text("{}", encoding="utf-8")
        result = subprocess.run(
            ["python3", str(script), "--site", str(play)],
            text=True, capture_output=True, timeout=10,
        )
        assert result.returncode != 0
        assert "install_play_site_assets.sh" in result.stderr
        assert "setup_browser_katago.sh" not in result.stderr


def test_play_server_does_not_cache_hand_authored_ui_sources_after_zip_overlay() -> None:
    server = (ROOT / "tools" / "serve_play_site.py").read_text(encoding="utf-8")
    assert 'server_version = "GoBoardFellowUnified/3.0"' in server
    assert 'Cache-Control' in server and 'no-store, max-age=0' in server
    assert 'If-Modified-Since' in server and 'If-None-Match' in server
    assert '_is_play_source' in server


def test_play_server_serves_fresh_app_sources_after_overlay_even_with_old_conditional_headers() -> None:
    import socket
    import time
    from urllib.request import Request, urlopen

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        play = root / "site-play"
        (play / "engine").mkdir(parents=True)
        (play / "index.html").write_text("<html>new app</html>", encoding="utf-8")
        (play / "engine" / "engine-assets.json").write_text("{}", encoding="utf-8")
        source = play / "app.mjs"
        source.write_text("export const release = 'new';", encoding="utf-8")

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        script = ROOT / "tools" / "serve_play_site.py"
        process = subprocess.Popen(
            ["python3", str(script), "--bind", "127.0.0.1", "--port", str(port), "--site", str(root)],
            cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{port}/site-play/app.mjs"
        try:
            response = None
            for _ in range(40):
                try:
                    response = urlopen(base, timeout=1)
                    break
                except OSError:
                    time.sleep(0.05)
            assert response is not None, "unified server did not start"
            assert response.status == 200
            assert "no-store" in response.headers.get("Cache-Control", "")
            assert response.read() == b"export const release = 'new';"

            # A stale cache could send a future If-Modified-Since value and get
            # a 304 from the standard handler. UI source routes must still be 200.
            request = Request(base, headers={"If-Modified-Since": "Wed, 31 Dec 2099 23:59:59 GMT"})
            with urlopen(request, timeout=2) as refreshed:
                assert refreshed.status == 200
                assert refreshed.read() == b"export const release = 'new';"
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
