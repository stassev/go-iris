# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from go_vision.white_balance import (
    adaptive_wb_gains,
    adaptive_white_balance_rgb,
    apply_linear_rgb_gains,
    cct_to_linear_srgb_white,
    linear_to_srgb,
    estimate_board_illuminant_proxy,
    make_board_surface_sample_mask,
)


def _pale_board_with_cool_cast(size=512):
    y, x = np.mgrid[0:size, 0:size]
    base = np.empty((size, size, 3), dtype=np.float32)
    texture = 0.008 * np.sin(x / 19.0) + 0.006 * np.cos(y / 23.0)
    base[..., 0] = 0.72 + texture
    base[..., 1] = 0.69 + texture
    base[..., 2] = 0.62 + texture
    # Encode an imposed linear-light cool cast before quantizing to sRGB.
    from go_vision.white_balance import linear_to_srgb
    return linear_to_srgb(base * np.asarray([0.92, 1.0, 1.12], dtype=np.float32))


def test_target_white_points_are_valid_and_warmer_targets_have_higher_red_blue_ratio():
    targets = [cct_to_linear_srgb_white(k) for k in (3500, 4000, 5000, 5500, 6000, 7000)]
    assert all(np.isfinite(v).all() and np.all(v > 0) for v in targets)
    ratios = [float(v[0] / v[2]) for v in targets]
    assert ratios == sorted(ratios, reverse=True)
    with pytest.raises(ValueError):
        cct_to_linear_srgb_white(3000)


def test_board_surface_mask_samples_cell_interiors_not_grid_intersections():
    mask = make_board_surface_sample_mask((512, 512, 3), 9, 68, 444)
    assert mask.dtype == np.uint8
    assert mask.shape == (512, 512)
    assert 0 < np.count_nonzero(mask) < 512 * 512
    assert mask[68, 68] == 0  # first grid intersection
    assert mask[256, 256] == 0  # board centre intersection
    assert mask[91, 91] == 255  # first cell interior


def test_adaptive_white_balance_estimate_and_gain_normalization():
    image = _pale_board_with_cool_cast()
    mask = make_board_surface_sample_mask(image.shape, 9, 68, 444)
    estimate = estimate_board_illuminant_proxy(image, mask)
    gains = adaptive_wb_gains(estimate, 5500)
    assert gains.shape == (3,)
    assert np.isfinite(gains).all() and np.all(gains > 0)
    assert np.isclose(np.exp(np.mean(np.log(gains))), 1.0, atol=1e-6)
    assert estimate["sample_pixels"] == int(np.count_nonzero(mask))


def test_linear_rgb_gain_application_and_exact_disabled_path():
    image = _pale_board_with_cool_cast()
    gains = np.asarray([1.1, 1.0, 0.9], dtype=np.float32)
    changed = apply_linear_rgb_gains(image, gains)
    assert changed.shape == image.shape and changed.dtype == np.uint8
    assert np.any(changed != image)
    unchanged, info = adaptive_white_balance_rgb(image, 9, 68, 444, 0)
    assert np.array_equal(unchanged, image)
    assert info["enabled"] is False


def test_adaptive_rgb_white_balance_changes_chromaticity_not_average_log_exposure():
    image = _pale_board_with_cool_cast()
    mask = make_board_surface_sample_mask(image.shape, 9, 68, 444)
    estimate = estimate_board_illuminant_proxy(image, mask)
    corrected, info = adaptive_white_balance_rgb(image, 9, 68, 444, 5500)
    assert corrected.shape == image.shape
    assert info["enabled"] is True
    assert info["target_temperature_kelvin"] == 5500
    assert len(info["linear_srgb_gains"]) == 3
    assert np.any(corrected != image)


def _deep_orange_board_with_shadow_gradient(size=512):
    """A saturated wooden surface with a smooth dark-to-light shading gradient."""
    y, x = np.mgrid[0:size, 0:size]
    shade = (0.02 + 0.98 * x / float(size - 1)) * (0.98 + 0.02 * np.cos(y / 37.0))
    wood_linear = np.asarray([0.62, 0.25, 0.075], dtype=np.float64)
    return linear_to_srgb(np.clip(shade[..., None] * wood_linear, 0.0, 1.0))


def test_deep_orange_wood_cannot_trigger_extreme_blue_correction_and_shadows_are_protected():
    image = _deep_orange_board_with_shadow_gradient()
    corrected, report = adaptive_white_balance_rgb(image, 9, 68, 444, 5500)

    assert report["estimated_channel_gain_ratio"] > 3.0
    assert report["gain_cap_applied"] is True
    assert report["maximum_channel_gain_ratio"] == pytest.approx(1.35)
    assert report["applied_channel_gain_ratio"] <= 1.35 + 1e-12
    assert np.max(report["linear_srgb_gains"]) / np.min(report["linear_srgb_gains"]) <= 1.35 + 1e-12

    # A deep-shadow pixel is left essentially untouched; a midtone gets the
    # bounded correction. This avoids blue amplification of low-SNR regions.
    assert np.array_equal(corrected[256, 30], image[256, 30])
    from go_vision.white_balance import srgb_to_linear
    before = srgb_to_linear(image[[256, 256], [30, 480]])
    after = srgb_to_linear(corrected[[256, 256], [30, 480]])
    shadow_blue_red_shift = (after[0, 2] / after[0, 0]) / (before[0, 2] / before[0, 0])
    bright_blue_red_shift = (after[1, 2] / after[1, 0]) / (before[1, 2] / before[1, 0])
    assert shadow_blue_red_shift == pytest.approx(1.0, abs=0.015)
    assert bright_blue_red_shift > shadow_blue_red_shift
    assert bright_blue_red_shift <= 1.35 + 1e-12
