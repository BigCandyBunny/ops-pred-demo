"""PSI-based input drift monitoring — has the live sensor data wandered from training?

Population Stability Index compares a reference (training) distribution to the
current (live) one, feature by feature. Industry thresholds: <0.1 stable,
0.1-0.25 moderate (watch), >=0.25 significant (the inputs have shifted; the
model's predictions may no longer be trustworthy). This is the early-warning
trip wire on the perception layer.
"""
import math

import numpy as np
import pytest

from ops_pred.trust.drift import (
    DriftBand,
    FeatureDrift,
    PSI_SIGNIFICANT,
    classify_psi,
    monitor,
    psi,
    psi_from_proportions,
)


# ------------------------------------------------------------------ NaN handling
def test_psi_strips_nan_from_reference_and_still_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 4000)
    ref[::10] = np.nan  # 10% missing in the reference (e.g. a partly-dead sensor)
    cur = rng.normal(3, 1, 4000)  # genuine 3-sigma shift
    val = psi(ref, cur, n_bins=10)
    assert val > PSI_SIGNIFICANT  # shift detected, NOT masked to 0.0


def test_psi_ignores_nan_in_current_without_false_alarm():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 6000)
    cur = base.copy()
    cur[::2] = np.nan  # half the live values missing, same distribution
    val = psi(base, cur, n_bins=10)
    assert val < 0.1  # stable, NOT inflated by counting NaNs in the denominator


def test_psi_all_nan_reference_raises_not_masks():
    with pytest.raises(ValueError):
        psi([float("nan")] * 100, [1.0, 2.0, 3.0])


def test_psi_all_nan_current_raises():
    with pytest.raises(ValueError):
        psi([1.0, 2.0, 3.0] * 40, [float("nan")] * 100)


# ------------------------------------------------------------- the PSI formula
def test_psi_from_proportions_zero_when_identical():
    assert psi_from_proportions([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)


def test_psi_from_proportions_known_value():
    # (0.4-0.6)ln(0.4/0.6) + (0.6-0.4)ln(0.6/0.4) = 0.162186...
    val = psi_from_proportions([0.6, 0.4], [0.4, 0.6])
    assert val == pytest.approx(0.162186, abs=1e-5)


def test_psi_is_nonnegative():
    val = psi_from_proportions([0.7, 0.2, 0.1], [0.1, 0.2, 0.7])
    assert val > 0


# ------------------------------------------------------------------ psi() over data
def test_identical_data_has_zero_psi():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    assert psi(x, x, n_bins=10) == pytest.approx(0.0, abs=1e-9)


def test_shifted_distribution_flags_significant():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, size=5000)
    cur = rng.normal(3, 1, size=5000)  # mean shifted 3 sigma
    val = psi(ref, cur, n_bins=10)
    assert val > PSI_threshold_significant()
    assert classify_psi(val) is DriftBand.SIGNIFICANT


def test_psi_is_finite_when_current_misses_bins():
    rng = np.random.default_rng(2)
    ref = rng.uniform(0, 100, size=5000)
    cur = rng.uniform(0, 10, size=5000)  # current collapses into the low bins
    val = psi(ref, cur, n_bins=10)
    assert math.isfinite(val)
    assert val > 0


def test_psi_rejects_empty_reference():
    with pytest.raises(ValueError):
        psi([], [1.0, 2.0], n_bins=10)


# ------------------------------------------------------------ band classification
def test_classify_psi_bands():
    assert classify_psi(0.05) is DriftBand.STABLE
    assert classify_psi(0.15) is DriftBand.MODERATE
    assert classify_psi(0.40) is DriftBand.SIGNIFICANT


def test_classify_psi_boundaries_inclusive_upward():
    assert classify_psi(0.10) is DriftBand.MODERATE      # 0.1 -> moderate
    assert classify_psi(0.25) is DriftBand.SIGNIFICANT   # 0.25 -> significant


# --------------------------------------------------------------- multi-feature monitor
def test_monitor_reports_each_feature_sorted_worst_first():
    rng = np.random.default_rng(3)
    reference = {
        "vibration": rng.normal(0, 1, size=4000),
        "temperature": rng.normal(50, 5, size=4000),
    }
    current = {
        "vibration": rng.normal(0, 1, size=4000),       # stable
        "temperature": rng.normal(70, 5, size=4000),    # drifted
    }
    reports = monitor(reference, current, n_bins=10)
    assert len(reports) == 2
    assert all(isinstance(r, FeatureDrift) for r in reports)
    # sorted by psi descending -> the drifted feature is first
    assert reports[0].feature == "temperature"
    assert reports[0].psi >= reports[1].psi
    assert reports[0].band is DriftBand.SIGNIFICANT
    assert reports[1].band is DriftBand.STABLE


def test_monitor_rejects_missing_feature_in_current():
    with pytest.raises(ValueError):
        monitor({"a": [1, 2, 3]}, {"b": [1, 2, 3]}, n_bins=5)


# small helper kept local so the test reads declaratively
def PSI_threshold_significant():
    from ops_pred.trust.drift import PSI_SIGNIFICANT
    return PSI_SIGNIFICANT
