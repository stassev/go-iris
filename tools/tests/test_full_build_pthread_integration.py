# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_clean_build_applies_both_halves_of_confirmed_pthread_fix_before_install() -> None:
    builder = (ROOT / "tools/build_browser_katago.sh").read_text(encoding="utf-8")
    source_patcher = (ROOT / "tools/patch_katago_webgpu.py").read_text(encoding="utf-8")
    emscripten_patcher = (ROOT / "tools/patch_emscripten_pthread_bootstrap.py").read_text(encoding="utf-8")
    verifier = (ROOT / "tools/verify_browser_katago.py").read_text(encoding="utf-8")
    play_installer = (ROOT / "tools/install_play_site_assets.sh").read_text(encoding="utf-8")

    # Fresh build must patch the upstream wrapper before compilation, then patch
    # the generated Emscripten allocator after MT=1 linking and before smoke tests.
    assert '"$UPSTREAM/web/demo/kata-worker.js"' in builder
    assert 'python3 "$ROOT/tools/patch_katago_webgpu.py"' in builder
    mt_link = builder.index('MT=1 bash scripts/build-eval.sh')
    emscripten_patch = builder.index('patch_emscripten_pthread_bootstrap.py')
    search_smoke = builder.index('node web/test-search-mt.mjs')
    assert mt_link < emscripten_patch < search_smoke

    # The wrapper and generated module must agree on the same URL contract.
    assert "new URL('kataeval-mt.js', self.location.href).href" in source_patcher
    assert "pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl" in source_patcher
    assert 'var pthreadMainJs=Module["pthreadMainScriptUrlOrBlob"]||_scriptName;' in emscripten_patcher
    assert '"pthreadWorkerBootstrap": "module-url-v1"' in builder

    # Verification must enforce the source contract and both actual installed sites.
    assert 'manifest.get("pthreadWorkerBootstrap") == "module-url-v1"' in verifier
    assert 'manifest.get("standardModelLoader") == "suffix-aware-v1"' in verifier
    assert 'function standardModelPath(netFile, netFormat)' in verifier
    assert "Module[\"pthreadMainScriptUrlOrBlob\"]||_scriptName" in verifier
    assert "pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl" in verifier
    assert 'cp -a "$SOURCE/." "$TARGET/"' in play_installer
    assert 'PLAY_KATAGO_MODULE="$ROOT/site-play/lib/browser-katago.mjs"' in play_installer
    assert 'PLAY_GAME_MODULE="$ROOT/site-play/lib/go-game.mjs"' in play_installer
    assert 'node --check "$PLAY_GAME_MODULE"' in play_installer
    assert 'async evaluateOwnership(position)' in play_installer
    assert 'props.PL?.[0] === "B" || props.PL?.[0] === "W"' in play_installer
    assert 'props.XAD?.includes("1")' in play_installer
    assert 'props.XAF?.includes("1")' in play_installer
    assert 'install -m 0644 "$ROOT/site-browser/browser-katago.mjs" "$ROOT/site-play/lib/browser-katago.mjs"' not in play_installer
    assert 'install -m 0644 "$ROOT/site-browser/go-game.mjs" "$ROOT/site-play/lib/go-game.mjs"' not in play_installer
    play_install = builder.index('bash "$ROOT/tools/install_play_site_assets.sh"')
    play_tests = builder.index('node --check "$ROOT/site-play/lib/browser-katago.mjs"')
    assert play_install < play_tests, "Play adapter contract tests must run after asset installation"
    assert 'verify_browser_katago.py" --site "$ROOT/site-play"' in builder
    repeated_turn_smoke = builder.index('node "$ROOT/tools/test_katago_root_setup.mjs"')
    assert mt_link < repeated_turn_smoke < play_install
    root_smoke = (ROOT / "tools/test_katago_root_setup.mjs").read_text(encoding="utf-8")
    assert "second White turn after sampled Human SL move" in root_smoke
    assert root_smoke.count("runPassSafetyTurn(") >= 3
    assert root_smoke.count("queryHumanForBranch(") >= 3
    assert "M._malloc(16 * 4)" in root_smoke, "test branch buffers must fit the three-move repeat-turn line"


def test_fresh_build_does_not_depend_on_post_build_hotfix_utility() -> None:
    builder = (ROOT / "tools/build_browser_katago.sh").read_text(encoding="utf-8")
    assert "patch_existing_browser_katago_assets.py" not in builder
    assert "patch_emscripten_pthread_bootstrap.py" in builder
    assert "patch_katago_webgpu.py" in builder


def test_browser_engine_build_does_not_overwrite_maintained_readme() -> None:
    builder = (ROOT / "tools/build_browser_katago.sh").read_text(encoding="utf-8")
    engine_readme = (ROOT / "site-browser/engine/README.md").read_text(encoding="utf-8")

    assert 'cat > "$ENGINE_DIR/README.md"' not in builder
    assert "site-browser/engine/README.md as maintained source documentation" in builder
    assert "must not overwrite it" in engine_readme
    assert "engine-assets.json" in builder and "SOURCE-COMMIT.txt" in builder
