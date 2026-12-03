# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from argparse import Namespace
from pathlib import Path
import sys

TRAINING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_ROOT))

from curriculum_policy import CHALLENGE_PROFILES, TARGETED_PROFILES  # noqa: E402
from expand_curriculum import build_expected  # noqa: E402


def test_challenge_taxonomy_contains_both_color_crowded_profiles():
    assert CHALLENGE_PROFILES == (
        "shadow", "oblique", "underexposed", "dim", "very-dim",
        "dense-crowded", "white-crowded", "black-crowded",
    )
    assert "black-crowded" not in TARGETED_PROFILES  # Separate ordinary targeted tranche.


def test_dense_samplers_hit_realistic_size_specific_occupancy_bands_and_color_balance():
    import numpy as np
    from state_policy import (
        DENSE_OCCUPANCY_BANDS, DOMINANT_STONE_SHARE, MIXED_STONE_SHARE,
        sample_dense_state, sample_white_crowded_state, sample_black_crowded_state,
        all_groups_have_liberties, state_chain_stats,
    )

    minimum_mean_chains = {9: 5.0, 13: 9.0, 19: 13.0}
    for size, (low, high) in DENSE_OCCUPANCY_BANDS.items():
        for profile, sampler in (
            ("dense", sample_dense_state),
            ("white", sample_white_crowded_state),
            ("black", sample_black_crowded_state),
        ):
            observed_chains = []
            for seed in range(40):
                state = sampler(size, np.random.default_rng(seed + size * 1000))
                occupied = int(np.count_nonzero(state))
                fraction = occupied / float(size * size)
                assert low <= fraction <= high, (size, profile, occupied, fraction)
                assert set(np.unique(state)).issubset({0, 1, 2})
                assert np.count_nonzero(state == 1) > 0
                assert np.count_nonzero(state == 2) > 0
                assert all_groups_have_liberties(state)
                chain_stats = state_chain_stats(state)
                assert chain_stats["chain_count"] > 0
                assert chain_stats["zero_liberty_chain_count"] == 0
                observed_chains.append(chain_stats["chain_count"])
                black_share = np.count_nonzero(state == 1) / occupied
                rounding_tolerance = 0.5 / occupied
                if profile == "dense":
                    assert MIXED_STONE_SHARE[0] - rounding_tolerance <= black_share <= MIXED_STONE_SHARE[1] + rounding_tolerance
                else:
                    dominant = 2 if profile == "white" else 1
                    share = np.count_nonzero(state == dominant) / occupied
                    assert DOMINANT_STONE_SHARE[0] - rounding_tolerance <= share <= DOMINANT_STONE_SHARE[1] + rounding_tolerance
            # Sampling more groups as board area grows prevents a dense board
            # from degenerating into only a handful of giant monochrome blobs.
            assert float(np.mean(observed_chains)) >= minimum_mean_chains[size]


def test_half_stone_color_share_quantization_is_consistent_across_pipeline_validators():
    """Regression for real v19.34.3 seed outputs rejected after corpus-complete."""
    import numpy as np
    from state_policy import (
        DOMINANT_STONE_SHARE, MIXED_STONE_SHARE, DENSITY_POLICY_VERSION,
        sample_dense_state, sample_white_crowded_state, state_chain_stats,
        dense_state_issues, share_within_band_with_rounding,
    )

    # These exact seeds from the user's 6667/3333/1500 run produced a rounded
    # integer share just outside a continuous policy edge.  Every one is within
    # half a stone of the requested band; none should invalidate the corpus.
    cases = [
        (9, "dense-crowded", 20261028 + 90_000_019 + 9 * 700_003 + 341 * 104729,
         sample_dense_state, MIXED_STONE_SHARE, "black"),
        (9, "white-crowded", 20261028 + 9 * 100_003 + 6 * 700_001 + 15 * 104729,
         sample_white_crowded_state, DOMINANT_STONE_SHARE, "white"),
    ]
    for size, profile, sample_seed, sampler, band, dominant in cases:
        state = sampler(size, np.random.default_rng(sample_seed))
        occupied = int(np.count_nonzero(state))
        count = int(np.count_nonzero(state == (1 if dominant == "black" else 2)))
        assert not band[0] <= count / occupied <= band[1]
        assert share_within_band_with_rounding(count, occupied, band)
        stats = state_chain_stats(state)
        metadata = {
            "density_policy_version": DENSITY_POLICY_VERSION,
            "board_density_percent": 100.0 * occupied / (size * size),
            "black_density_percent": 100.0 * np.count_nonzero(state == 1) / (size * size),
            "white_density_percent": 100.0 * np.count_nonzero(state == 2) / (size * size),
            "dominant_color_share_of_occupied": max(np.count_nonzero(state == 1), np.count_nonzero(state == 2)) / occupied,
            **{f"board_{key}": value for key, value in stats.items()},
        }
        assert dense_state_issues(state, profile, metadata) == []

    # The tolerance is deliberately limited to half a stone; genuinely
    # out-of-policy color balance must still be rejected.
    assert not share_within_band_with_rounding(33, 61, DOMINANT_STONE_SHARE)


def test_exact_19_34_3_seed_schedule_has_no_dense_state_validation_failures():
    """Exercise all 1,671 dense samples in the user's exact generation recipe."""
    import numpy as np
    from state_policy import (
        DENSITY_POLICY_VERSION, DOMINANT_STONE_SHARE, MIXED_STONE_SHARE,
        dense_state_issues, sample_dense_state, sample_white_crowded_state,
        sample_black_crowded_state, state_chain_stats,
    )
    from expand_curriculum import distribute_cycle_profiles

    seed = 20261028
    args = Namespace(baseline_total=6667, targeted_total=3333, challenge_total=1500)
    expected = build_expected(args)
    samplers = {
        "dense-crowded": sample_dense_state,
        "white-crowded": sample_white_crowded_state,
        "black-crowded": sample_black_crowded_state,
    }
    checked = 0
    strict_continuous_edge_cases = 0

    def validate_one(size, profile, sample_seed):
        nonlocal checked, strict_continuous_edge_cases
        state = samplers[profile](size, np.random.default_rng(sample_seed))
        occupied = int(np.count_nonzero(state))
        black = int(np.count_nonzero(state == 1))
        white = int(np.count_nonzero(state == 2))
        if profile == "dense-crowded":
            numerator, band = black, MIXED_STONE_SHARE
        else:
            numerator = white if profile == "white-crowded" else black
            band = DOMINANT_STONE_SHARE
        strict_continuous_edge_cases += int(not band[0] <= numerator / occupied <= band[1])
        metadata = {
            "density_policy_version": DENSITY_POLICY_VERSION,
            "board_density_percent": 100.0 * occupied / (size * size),
            "black_density_percent": 100.0 * black / (size * size),
            "white_density_percent": 100.0 * white / (size * size),
            "dominant_color_share_of_occupied": max(black, white) / occupied,
            **{f"board_{key}": value for key, value in state_chain_stats(state).items()},
        }
        issues = dense_state_issues(state, profile, metadata)
        assert issues == [], (size, profile, sample_seed, issues)
        checked += 1

    for size in (9, 13, 19):
        for profile, count in expected["train_profiles_by_size"][str(size)].items():
            if profile not in samplers:
                continue
            run_index = (TARGETED_PROFILES.index(profile) + 1
                         if profile in TARGETED_PROFILES
                         else len(TARGETED_PROFILES) + 1)
            render_seed = seed + size * 100_003 + run_index * 700_001
            for index in range(count):
                validate_one(size, profile, render_seed + index * 104729)

    challenge_by_size = {9: 500, 13: 500, 19: 500}
    global_start = 0
    for size in (9, 13, 19):
        profile_counts = distribute_cycle_profiles(
            challenge_by_size[size], CHALLENGE_PROFILES, global_start)
        global_start += challenge_by_size[size]
        render_seed = seed + 90_000_019 + size * 700_003
        index = 0
        for profile in CHALLENGE_PROFILES:
            count = profile_counts.get(profile, 0)
            if profile in samplers:
                for sample_index in range(index, index + count):
                    validate_one(size, profile, render_seed + sample_index * 104729)
            index += count

    assert checked == 1671
    assert strict_continuous_edge_cases == 56


def test_white_and_black_dense_profiles_are_exact_color_mirrors_for_same_seed():
    import numpy as np
    from state_policy import sample_white_crowded_state, sample_black_crowded_state

    for size in (9, 13, 19):
        white = sample_white_crowded_state(size, np.random.default_rng(90210 + size))
        black = sample_black_crowded_state(size, np.random.default_rng(90210 + size))
        expected = white.copy()
        expected[white == 1] = 2
        expected[white == 2] = 1
        np.testing.assert_array_equal(black, expected)


def test_1500_challenge_distribution_is_balanced_by_size_and_profile():
    args = Namespace(baseline_total=6667, targeted_total=3333, challenge_total=1500)
    expected = build_expected(args)
    assert expected["challenge_counts_by_size"] == {"9": 500, "13": 500, "19": 500}
    totals = {profile: 0 for profile in CHALLENGE_PROFILES}
    for size, profile_counts in expected["challenge_profiles_by_size"].items():
        assert sum(profile_counts.values()) == 500
        assert set(profile_counts) == set(CHALLENGE_PROFILES)
        assert all(value in (62, 63) for value in profile_counts.values())
        for profile, count in profile_counts.items():
            totals[profile] += count
    assert sum(totals.values()) == 1500
    assert set(totals.values()).issubset({187, 188})


def test_ordinary_corpus_is_exactly_10000_and_keeps_separate_black_dense_quota():
    args = Namespace(baseline_total=6667, targeted_total=3333, challenge_total=1500)
    expected = build_expected(args)
    assert sum(expected["train_counts_by_size"].values()) == 10000
    for size, counts in expected["train_profiles_by_size"].items():
        assert sum(counts.values()) == expected["train_counts_by_size"][size]
        assert counts["normal"] > 0
        assert counts["white-crowded"] == counts["black-crowded"]
        assert set(counts) == {"normal", *TARGETED_PROFILES, "black-crowded"}


def test_launcher_owns_independent_paths_and_all_epoch_budgets():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "run_19_34_3.sh").read_text(encoding="utf-8")
    assert "GO_BOARD_SHARED_PROJECT_ROOT=\"$ROOT\"" in launcher
    assert "go-board-v19.34.3-endgame-density-v3-10000" in launcher
    assert "--baseline-total 6667" in launcher
    assert "--targeted-total 3333" in launcher
    assert "--challenge-total 1500" in launcher
    assert "--state-epochs 100" in launcher and "--epochs 100" in launcher
    assert "--state-patience 100" in launcher and "--patience 100" in launcher
    assert "go-board-v26" not in launcher



def test_source_seed_validation_uses_generation_profile_not_difficulty_label(tmp_path):
    import json
    import numpy as np
    from PIL import Image

    from expand_curriculum import inspect_partition

    size = 9
    index = 0
    seed = 20261028
    raw_size = tmp_path / "train-raw" / f"size-{size}"
    for folder in ("images", "labels", "occlusion", "meta"):
        (raw_size / folder).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 90, 80)).save(raw_size / "images" / "board_000000.png")
    from state_policy import (DENSITY_POLICY_VERSION, sample_white_crowded_state,
                              state_chain_stats)
    state = sample_white_crowded_state(size, np.random.default_rng(seed + size * 1000))
    np.save(raw_size / "labels" / "board_000000.npy", state)
    np.save(raw_size / "occlusion" / "board_000000.npy", np.zeros((size, size), dtype=np.uint8))
    # Seed provenance belongs to generation_profile; difficulty_profile is
    # independently used to account for the actual state/difficulty category.
    occupied = int(np.count_nonzero(state))
    black_count = int(np.count_nonzero(state == 1))
    white_count = int(np.count_nonzero(state == 2))
    meta = {
        "size": size,
        "width": 64,
        "height": 64,
        "generation_profile": "shadow",
        "difficulty_profile": "white-crowded",
        "density_policy_version": DENSITY_POLICY_VERSION,
        "board_density_percent": 100.0 * occupied / (size * size),
        "black_density_percent": 100.0 * black_count / (size * size),
        "white_density_percent": 100.0 * white_count / (size * size),
        "dominant_color_share_of_occupied": max(black_count, white_count) / occupied,
        **{f"board_{key}": value for key, value in state_chain_stats(state).items()},
        "seed": seed + size * 100_003 + 1 * 700_001 + index * 104729,
        "render_engine": "cycles",
        "samples": 12,
    }
    (raw_size / "meta" / "board_000000.json").write_text(json.dumps(meta), encoding="utf-8")

    report = inspect_partition(tmp_path, "train-raw", seed=seed, samples=12,
                               render_engine="cycles")
    assert report[size]["profile_counts"] == {"white-crowded": 1}



def test_source_clone_regenerates_legacy_density_profiles_but_preserves_the_source(tmp_path):
    import json
    import numpy as np
    from PIL import Image

    from expand_curriculum import clone_source
    from state_policy import (DENSE_OCCUPANCY_BANDS, DENSITY_POLICY_VERSION,
                              sample_white_crowded_state, state_chain_stats)

    source = tmp_path / "source"
    output = tmp_path / "experiment"
    size_root = source / "challenge-raw" / "size-9"
    for folder in ("images", "labels", "occlusion", "meta"):
        (size_root / folder).mkdir(parents=True, exist_ok=True)

    # Old color-dense source: no policy marker, so it must remain untouched in
    # source and be omitted from the experiment for deterministic regeneration.
    old_state = np.zeros((9, 9), dtype=np.uint8)
    old_state.flat[:55] = 1
    old_meta = {"size": 9, "generation_profile": "challenge",
                "difficulty_profile": "black-crowded", "board_density_percent": 55.0}
    # Current-policy white-dense source with exact quota-compatible density.
    current_state = sample_white_crowded_state(9, np.random.default_rng(24680))
    count = int(np.count_nonzero(current_state))
    black_count = int(np.count_nonzero(current_state == 1))
    white_count = int(np.count_nonzero(current_state == 2))
    chain_stats = state_chain_stats(current_state)
    current_meta = {"size": 9, "generation_profile": "challenge",
                    "difficulty_profile": "white-crowded",
                    "density_policy_version": DENSITY_POLICY_VERSION,
                    "board_density_percent": 100.0 * count / 81,
                    "black_density_percent": 100.0 * black_count / 81,
                    "white_density_percent": 100.0 * white_count / 81,
                    "dominant_color_share_of_occupied": max(black_count, white_count) / count,
                    **{f"board_{key}": value for key, value in chain_stats.items()}}

    for index, (state, meta) in enumerate(((old_state, old_meta), (current_state, current_meta))):
        stem = f"board_{index:06d}"
        Image.new("RGB", (64, 64), (110, 100, 90)).save(size_root / "images" / f"{stem}.png")
        np.save(size_root / "labels" / f"{stem}.npy", state)
        np.save(size_root / "occlusion" / f"{stem}.npy", np.zeros((9, 9), dtype=np.uint8))
        (size_root / "meta" / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")

    skipped = clone_source(source, output)
    assert skipped["challenge-raw/size-9/black-crowded"] == 1
    assert not (output / "challenge-raw/size-9/images/board_000000.png").exists()
    assert (output / "challenge-raw/size-9/images/board_000001.png").exists()
    # Source artifacts remain intact: omission only affects the experiment copy.
    assert (size_root / "images/board_000000.png").exists()


def test_active_state_attempt_pointer_survives_a_new_invocation(tmp_path):
    from ensure_pipeline_assets import active_state_directory, write_active_state_directory

    attempt = tmp_path / "state-9-attempt-02"
    attempt.mkdir()
    base = tmp_path / "state-9"
    selected, pointer = active_state_directory(tmp_path, 9)
    assert selected == base
    write_active_state_directory(pointer, attempt)
    selected_again, pointer_again = active_state_directory(tmp_path, 9)
    assert selected_again == attempt
    assert pointer_again == pointer


def test_active_grid_attempt_pointer_survives_a_new_invocation(tmp_path):
    import json
    import subprocess
    import sys

    training_root = Path(__file__).resolve().parents[1]
    base = tmp_path / "grid-run"
    script = r"""
import json, sys
from pathlib import Path
from run_all_training import _active_grid_directory, _write_active_grid_directory
base = Path(sys.argv[1])
config = {"epochs": 100, "seed": 20261120}
attempt, pointer, digest = _active_grid_directory(base, config)
assert attempt == base
attempt = base.with_name(f"{base.name}-attempt-{digest[:12]}")
attempt.mkdir()
_write_active_grid_directory(pointer, attempt, digest)
selected_again, pointer_again, digest_again = _active_grid_directory(base, config)
print(json.dumps({"selected": str(selected_again), "pointer": str(pointer_again), "digest": digest_again}))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", script, str(base)], cwd=training_root, text=True)
    values = json.loads(output)
    assert Path(values["selected"]) == base.with_name(f"grid-run-attempt-{values['digest'][:12]}")
    assert Path(values["pointer"]) == base.with_name("grid-run.active.json")


def _write_legacy_raw_sample(root, partition, size, profile, *, seed, index=0, category=None):
    import json
    import numpy as np
    from PIL import Image

    size_root = root / partition / f"size-{size}"
    for folder in ("images", "labels", "occlusion", "meta"):
        (size_root / folder).mkdir(parents=True, exist_ok=True)
    stem = f"board_{index:06d}"
    image_path = size_root / "images" / f"{stem}.png"
    Image.new("RGB", (64, 64), (100, 90, 80)).save(image_path)
    np.save(size_root / "labels" / f"{stem}.npy", np.zeros((size, size), dtype=np.uint8))
    np.save(size_root / "occlusion" / f"{stem}.npy", np.zeros((size, size), dtype=np.uint8))
    if partition == "train-raw":
        run_index = (0 if profile == "normal" else
                     TARGETED_PROFILES.index(profile) + 1 if profile in TARGETED_PROFILES else
                     len(TARGETED_PROFILES) + 1)
        sample_seed = seed + size * 100_003 + run_index * 700_001 + index * 104729
        generation_profile = profile
        difficulty_profile = profile
    else:
        sample_seed = seed + 90_000_019 + size * 700_003 + index * 104729
        generation_profile = "challenge"
        difficulty_profile = category or CHALLENGE_PROFILES[index % len(CHALLENGE_PROFILES)]
    meta = {
        "size": size, "width": 64, "height": 64,
        "generation_profile": generation_profile,
        "difficulty_profile": difficulty_profile,
        "seed": sample_seed, "render_engine": "cycles", "samples": 12,
    }
    (size_root / "meta" / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


def test_legacy_raw_source_without_root_manifests_is_validated_from_sample_metadata(tmp_path):
    from expand_curriculum import validate_source

    seed = 20261028
    for size in (9, 13, 19):
        _write_legacy_raw_sample(tmp_path, "train-raw", size, "normal", seed=seed)
        _write_legacy_raw_sample(tmp_path, "challenge-raw", size, "challenge", seed=seed)
    assert not (tmp_path / "curriculum-run.json").exists()
    assert not (tmp_path / "curriculum-summary.json").exists()

    info = validate_source(tmp_path, seed=seed, samples=12, render_engine="cycles")
    assert info["provenance_mode"] == "sample-metadata-only"
    assert len(info["source_fingerprint_sha256"]) == 64
    assert all(info["train"][str(size)]["count"] == 1 for size in (9, 13, 19))
    assert all(info["challenge"][str(size)]["count"] == 1 for size in (9, 13, 19))


def test_legacy_raw_source_with_wrong_sample_seed_is_rejected(tmp_path):
    import pytest
    from expand_curriculum import validate_source

    _write_legacy_raw_sample(tmp_path, "train-raw", 9, "normal", seed=123)
    with pytest.raises(RuntimeError, match="Seed/index provenance mismatch"):
        validate_source(tmp_path, seed=20261028, samples=12, render_engine="cycles")


def test_invalid_optional_source_falls_back_to_fresh_generation_without_mutating_source(tmp_path, monkeypatch):
    import json
    import sys
    import numpy as np
    from PIL import Image
    import expand_curriculum

    source = tmp_path / "legacy-source"
    raw_size = source / "train-raw" / "size-9"
    for folder in ("images", "labels", "occlusion", "meta"):
        (raw_size / folder).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64)).save(raw_size / "images" / "board_000000.png")
    np.save(raw_size / "labels" / "board_000000.npy", np.zeros((9, 9), dtype=np.uint8))
    np.save(raw_size / "occlusion" / "board_000000.npy", np.zeros((9, 9), dtype=np.uint8))
    (raw_size / "meta" / "board_000000.json").write_text(json.dumps({"size": 9}), encoding="utf-8")
    source_meta_before = (raw_size / "meta" / "board_000000.json").read_bytes()
    out = tmp_path / "new-run"  # Fresh experiment output.

    monkeypatch.setattr(expand_curriculum, "render_missing", lambda *args, **kwargs: None)
    monkeypatch.setattr(expand_curriculum, "verify_final", lambda *args, **kwargs: {"train": {}, "challenge": {}})
    monkeypatch.setattr(sys, "argv", ["expand_curriculum.py", "--out", str(out), "--source", str(source)])

    assert expand_curriculum.main() == 0
    manifest = json.loads((out / "expanded-curriculum.json").read_text(encoding="utf-8"))
    assert manifest["source"] is None
    assert (raw_size / "meta" / "board_000000.json").read_bytes() == source_meta_before


def test_empty_optional_source_is_treated_as_a_true_fresh_start(tmp_path, monkeypatch):
    import json
    import sys
    import expand_curriculum

    source = tmp_path / "empty-legacy-source"
    for partition in ("train-raw", "challenge-raw"):
        for size in (9, 13, 19):
            for folder in ("images", "labels", "occlusion", "meta"):
                (source / partition / f"size-{size}" / folder).mkdir(parents=True, exist_ok=True)
    out = tmp_path / "new-run"
    monkeypatch.setattr(expand_curriculum, "render_missing", lambda *args, **kwargs: None)
    monkeypatch.setattr(expand_curriculum, "verify_final", lambda *args, **kwargs: {"train": {}, "challenge": {}})
    monkeypatch.setattr(sys, "argv", ["expand_curriculum.py", "--out", str(out), "--source", str(source)])

    assert expand_curriculum.main() == 0
    manifest = json.loads((out / "expanded-curriculum.json").read_text(encoding="utf-8"))
    assert manifest["source"] is None


def test_source_fingerprint_is_stable_when_source_artifacts_are_hard_linked(tmp_path):
    import os
    from expand_curriculum import _source_fingerprint

    source = tmp_path / "source"
    reports = {"train-raw": {}, "challenge-raw": {}}
    for partition in ("train-raw", "challenge-raw"):
        for size in (9, 13, 19):
            stem = "board_000000"
            size_root = source / partition / f"size-{size}"
            for folder, suffix, payload in (
                ("images", ".png", b"image-bytes"),
                ("labels", ".npy", b"label-bytes"),
                ("occlusion", ".npy", b"occlusion-bytes"),
                ("meta", ".json", b"{}"),
            ):
                path = size_root / folder / f"{stem}{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            reports[partition][size] = {"stems": [stem]}

    before = _source_fingerprint(source, reports)
    linked = tmp_path / "linked-image.png"
    os.link(source / "train-raw" / "size-9" / "images" / "board_000000.png", linked)
    after = _source_fingerprint(source, reports)
    assert before == after, "hard-link creation changes ctime but not source identity/content"
