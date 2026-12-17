"""Checks for reactivity normalisation.

A wrong normalisation factor rescales every downstream target identically, so
it would not show up as an obvious failure anywhere else. Hence the hand-worked
cases below.
"""
import math

import numpy as np
import pytest

from rnareact.data.normalize import (
    boxplot_normalize,
    normalization_factor,
    two_eight_normalize,
)


def test_boxplot_short_construct_hand_computed():
    # 20 values 1..20. n <= 100, so drop the top 5% = 1 value (20), leaving
    # 1..19. Top decile of 19 values = round(1.9) = 2 values -> {18, 19},
    # mean 18.5.
    vals = np.arange(1.0, 21.0)
    assert normalization_factor(vals) == pytest.approx(18.5)
    out = boxplot_normalize(vals)
    assert out[0] == pytest.approx(1.0 / 18.5)
    assert out[-1] == pytest.approx(20.0 / 18.5)


def test_boxplot_removes_high_outliers_on_long_profiles():
    # 200 values of 1.0 plus one spike of 1000. n > 100, so the IQR rule
    # applies: Q1 = Q3 = 1.0, IQR = 0, cutoff = 1.0, so the spike is dropped
    # and the factor is 1.0 rather than being dragged upward.
    vals = np.concatenate([np.ones(200), [1000.0]])
    assert normalization_factor(vals) == pytest.approx(1.0)


def test_nan_positions_are_preserved():
    vals = np.array([0.1, np.nan, 0.5, 1.0, np.nan, 2.0] * 5)
    out = boxplot_normalize(vals)
    assert np.isnan(out[1]) and np.isnan(out[4])
    assert np.isfinite(out[0]) and np.isfinite(out[2])
    # The nan count must not change: a shifted profile would silently
    # misalign reactivity against the structure.
    assert np.isnan(out).sum() == np.isnan(vals).sum()


def test_all_nan_profile_returns_all_nan():
    vals = np.full(10, np.nan)
    assert np.isnan(normalization_factor(vals))
    assert np.isnan(boxplot_normalize(vals)).all()


def test_zero_profile_does_not_divide_by_zero():
    vals = np.zeros(50)
    out = boxplot_normalize(vals)
    assert np.isnan(out).all()


def test_two_eight_hand_computed():
    # 100 values 1..100, descending order 100..1.
    # Skip the top 2% (indices 0,1 -> 100, 99), take the next 8%
    # (indices 2..9 -> 98..91), mean = (98+97+...+91)/8 = 94.5.
    vals = np.arange(1.0, 101.0)
    assert normalization_factor(vals, scheme="two_eight") == pytest.approx(94.5)
    assert two_eight_normalize(vals)[-1] == pytest.approx(100.0 / 94.5)


def test_unknown_scheme_raises():
    with pytest.raises(ValueError, match="unknown normalisation scheme"):
        normalization_factor(np.arange(10.0), scheme="nope")


def test_normalisation_is_scale_invariant():
    # Doubling a trace must leave the normalised profile unchanged: that is
    # the whole point of normalising before comparing experiments.
    vals = np.array([0.05, 0.2, 0.8, 1.4, 0.1, 0.3, 2.2, 0.6] * 4)
    np.testing.assert_allclose(
        boxplot_normalize(vals), boxplot_normalize(vals * 2.0), rtol=1e-12
    )
