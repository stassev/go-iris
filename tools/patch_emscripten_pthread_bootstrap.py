#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Patch Emscripten's generated pthread allocator to honor an explicit module URL.

The pinned Emscripten output derives pthreadMainJs from _scriptName. In our setup,
`kataeval-mt.js` is imported into `kata-worker.js`, so _scriptName incorrectly names
the wrapper. This patch makes the allocator honor the explicit
Module.pthreadMainScriptUrlOrBlob supplied by kata-worker.js. The default remains
_unmodified for Node/root-position tests and for any caller that omits the option.
"""
from __future__ import annotations

import argparse
from pathlib import Path

OLD = 'var pthreadMainJs=_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'
NEW = 'var pthreadMainJs=Module["pthreadMainScriptUrlOrBlob"]||_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'


def patch(path: Path) -> bool:
    source = path.read_text(encoding="utf-8")
    old_count = source.count(OLD)
    new_count = source.count(NEW)
    if new_count == 1 and old_count == 0:
        print(f"[pthread-bootstrap] already patched: {path}")
        return False
    if old_count != 1 or new_count:
        raise SystemExit(
            f"Cannot patch Emscripten pthread bootstrap in {path}: "
            f"expected one pristine allocator anchor and no patched anchor; found old={old_count}, new={new_count}. "
            "The generated Emscripten runtime changed; inspect PThread.allocateUnusedWorker before proceeding."
        )
    path.write_text(source.replace(OLD, NEW, 1), encoding="utf-8")
    print(f"[pthread-bootstrap] patched allocator to honor Module.pthreadMainScriptUrlOrBlob: {path}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path, help="generated kataeval-mt.js")
    args = parser.parse_args()
    if not args.module.is_file():
        parser.error(f"generated Emscripten module not found: {args.module}")
    patch(args.module)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
