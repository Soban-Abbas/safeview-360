"""Tests for geometry/pinhole_model.py: where the pinhole distortion formula folds back."""

import numpy as np
import pytest

from safeview360.geometry.pinhole_model import (
    distorted_radius,
    max_valid_radius,
    radial_coefficients,
)


def test_radial_coefficients_pick_k_terms_from_opencv_order():
    """D = k1, k2, p1, p2, k3, k4, k5, k6: the p terms are skipped, missing k terms are 0."""
    assert radial_coefficients([1, 2, 9, 9]) == (1, 2, 0, 0, 0, 0)
    assert radial_coefficients([1, 2, 9, 9, 3, 4, 5, 6]) == (1, 2, 3, 4, 5, 6)


def test_strong_barrel_lens_limit_checked_by_hand():
    """k1 = -0.3: r_d = r - 0.3 r^3, slope 1 - 0.9 r^2 drops below 0.1 at r = 1."""
    assert max_valid_radius([-0.3, 0.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0, abs=2e-3)


def test_no_distortion_has_no_limit():
    """Without distortion r_d = r always grows: no limit (infinity)."""
    assert max_valid_radius(np.zeros(5)) == float("inf")


def test_distorted_radius_formula():
    """r_d = r (1 + k1 r^2) for a simple k1 lens, checked by hand at r = 2."""
    k = (-0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert distorted_radius(np.array([2.0]), k)[0] == pytest.approx(2.0 * (1 - 0.4))
