# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Exact-match resume checks plus a safe v26 phase-off 19.34.3 migration."""
from __future__ import annotations


def v19_run_config_compatible(saved: dict, current: dict) -> tuple[bool, bool]:
    """Return (compatible, migrate_config) for a truly equivalent 19.34.3 run.

    A v26 19.34.3 run was implemented by the v19.35.4 trainer with
    ``phase_loss_weight=0``. In that setting its active objective and sampled
    production-ROI views are the same as this curated trainer. The release
    renamed the module paths, removed the inactive phase side-channel, and
    changed its run manifest, so the source fingerprint is necessarily
    different. Permit that migration only when every recorded run setting and
    data/cache identity matches and the saved phase weight is exactly zero.
    """
    if saved == current:
        return True, False

    if saved.get("version") != "19.34.3" or current.get("version") != "19.34.3":
        return False, False
    try:
        phase_weight = float(saved.get("phase_loss_weight"))
    except (TypeError, ValueError):
        return False, False
    if phase_weight != 0.0:
        return False, False

    legacy = dict(saved)
    active = dict(current)
    legacy.pop("training_implementation_sha256", None)
    active.pop("training_implementation_sha256", None)
    legacy.pop("phase_loss_weight", None)
    active.pop("objective", None)
    if legacy == active:
        return True, True
    return False, False
