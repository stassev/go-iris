# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_higher_visit_guided_search_is_opt_in_not_an_install_gate() -> None:
    source = (ROOT / "tools" / "test_katago_root_setup.mjs").read_text(encoding="utf-8")
    gate = "if (process.env.KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH === '1') {"
    start = source.index(gate)
    call = source.index("await runNativeSearchTurn('optional higher-visit Human SL search'", start)
    otherwise = source.index("} else {", start)
    assert start < call < otherwise
    assert "SKIP optional higher-visit search" in source[otherwise:otherwise + 400]
    assert "Normal KataGo search has no best-move-confidence stop" in source


def test_setup_documents_the_opt_in_flag() -> None:
    builder = (ROOT / "tools" / "build_browser_katago.sh").read_text(encoding="utf-8")
    readme = (ROOT / "site-play" / "README.md").read_text(encoding="utf-8")
    assert 'KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH:-0' in builder
    assert "KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH=1 ./tools/setup_browser_katago.sh" in readme
