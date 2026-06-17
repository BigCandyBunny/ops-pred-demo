"""Calibrated confidence + prediction intervals — surfacing what the model doesn't know.

Two trust mechanisms live here:

* **Calibration** — a raw model score of 0.8 should mean ~80% empirically.
  ``reliability_bins`` / ``expected_calibration_error`` measure that gap, and
  ``TemperatureScaler`` corrects it. The before/after ECE is the workshop visual.
* **Prediction intervals** — surface a range, not a point estimate. ``normal_interval``
  is the parametric form; split-conformal (``conformal_*``) gives a distribution-free
  coverage guarantee, validated by ``empirical_coverage``.
"""
import math

import numpy as np
import pytest

from ops_pred.trust.uncertainty import (
    Interval,
    ReliabilityBin,
    TemperatureScaler,
    conformal_half_width,
    conformal_interval,
    empirical_coverage,
    expected_calibration_error,
    normal_interval,
    reliability_bins,
)


# ---------------------------------------------------------------- calibration
def test_perfectly_calibrated_has_near_zero_ece():
    # ECE compares mean confidence to empirical positive rate per bin:
    # 0.0-conf cases are 0% positive, 1.0-conf are 100%, 0.5-conf are 50%.
    conf = [0.0, 0.0, 1.0, 1.0, 0.5, 0.5]
    out = [0, 0, 1, 1, 1, 0]
    ece = expected_calibration_error(conf, out, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_overconfident_model_has_high_ece():
    # Always claims 0.99 but is right only half the time.
    conf = [0.99] * 100
    out = [1, 0] * 50
    ece = expected_calibration_error(conf, out, n_bins=10)
    assert ece == pytest.approx(0.49, abs=1e-9)


def test_reliability_bins_partition_and_count():
    conf = [0.05, 0.15, 0.95]
    out = [0, 0, 1]
    bins = reliability_bins(conf, out, n_bins=10)
    assert len(bins) == 10
    assert all(isinstance(b, ReliabilityBin) for b in bins)
    assert sum(b.count for b in bins) == 3
    # the top bin holds the 0.95 case, correctly classified
    top = bins[-1]
    assert top.count == 1
    assert top.accuracy == pytest.approx(1.0)
    assert top.mean_confidence == pytest.approx(0.95)


def test_ece_rejects_length_mismatch():
    with pytest.raises(ValueError):
        expected_calibration_error([0.5, 0.5], [1], n_bins=5)


# -------------------------------------------------------- temperature scaling
def test_temperature_scaler_identity_at_t_one():
    scaler = TemperatureScaler()
    scaler.temperature = 1.0
    logits = np.array([-2.0, 0.0, 2.0])
    out = np.asarray(scaler.transform(logits))
    expected = 1.0 / (1.0 + np.exp(-logits))
    assert np.allclose(out, expected)


def test_temperature_scaling_preserves_ranking():
    # Any T>0 is monotone in the logit, so the decision order is unchanged.
    scaler = TemperatureScaler()
    scaler.temperature = 2.0
    logits = np.array([-3.0, -1.0, 0.5, 2.0, 4.0])
    probs = np.asarray(scaler.transform(logits))
    assert np.all(np.diff(probs) > 0)  # strictly increasing (no saturation at T=2)
    assert list(np.argsort(probs)) == list(np.argsort(logits))


def test_fit_corrects_a_strongly_overconfident_model_above_old_ceiling():
    # Optimal softening temperature ~50 — must be reachable, not pinned at ~31.6.
    rng = np.random.default_rng(3)
    logits = rng.normal(0, 30, size=4000)
    labels = (rng.random(4000) < (1 / (1 + np.exp(-logits / 50)))).astype(int)

    def bce(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    scaler = TemperatureScaler().fit(logits, labels)
    assert scaler.temperature > 31.7  # beyond the previous grid ceiling
    uncal = 1 / (1 + np.exp(-logits))
    assert bce(np.asarray(scaler.transform(logits))) < bce(uncal)


def test_fit_warns_when_temperature_pins_to_upper_boundary():
    # Labels independent of logits -> optimal T -> infinity (flatten to 0.5).
    rng = np.random.default_rng(4)
    logits = rng.normal(0, 100, size=3000)
    labels = rng.integers(0, 2, size=3000)
    with pytest.warns(UserWarning, match="boundary"):
        TemperatureScaler().fit(logits, labels)


def test_fitting_never_increases_log_loss_vs_uncalibrated():
    rng = np.random.default_rng(0)
    # Overconfident logits: large magnitude, labels only weakly aligned.
    logits = rng.normal(0, 6, size=500)
    labels = (rng.random(500) < (1 / (1 + np.exp(-logits / 4)))).astype(int)

    def bce(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    scaler = TemperatureScaler().fit(logits, labels)
    uncal = 1 / (1 + np.exp(-logits))
    cal = np.asarray(scaler.transform(logits))
    assert bce(cal) <= bce(uncal) + 1e-9
    assert scaler.temperature > 0


# ------------------------------------------------------------ normal interval
def test_normal_interval_95_is_about_1_96_sigma():
    iv = normal_interval(mean=100.0, std=10.0, confidence=0.95)
    assert isinstance(iv, Interval)
    assert iv.low == pytest.approx(100 - 1.959963 * 10, abs=1e-3)
    assert iv.high == pytest.approx(100 + 1.959963 * 10, abs=1e-3)


def test_normal_interval_widens_with_confidence():
    narrow = normal_interval(0.0, 1.0, confidence=0.80)
    wide = normal_interval(0.0, 1.0, confidence=0.99)
    assert (wide.high - wide.low) > (narrow.high - narrow.low)


def test_zero_std_is_a_point():
    iv = normal_interval(50.0, 0.0, confidence=0.9)
    assert iv.low == pytest.approx(50.0)
    assert iv.high == pytest.approx(50.0)


# --------------------------------------------------------- conformal interval
def test_conformal_half_width_finite_sample_quantile():
    # residuals 1..99, alpha=0.1 -> rank ceil(100*0.9)=90 -> 90th smallest = 90
    residuals = list(range(1, 100))
    assert conformal_half_width(residuals, alpha=0.1) == pytest.approx(90.0)


def test_conformal_interval_is_symmetric_about_point():
    iv = conformal_interval(point=42.0, residuals=[1, 2, 3, 4, 5], alpha=0.2)
    assert iv.low == pytest.approx(42.0 - (iv.high - 42.0))


def test_higher_confidence_gives_wider_conformal_interval():
    residuals = list(range(1, 100))
    tight = conformal_half_width(residuals, alpha=0.5)
    loose = conformal_half_width(residuals, alpha=0.05)
    assert loose > tight


def test_conformal_achieves_target_coverage():
    rng = np.random.default_rng(1)
    resid_cal = np.abs(rng.normal(0, 1, size=2000))
    q = conformal_half_width(resid_cal, alpha=0.1)
    # fresh test residuals from the same distribution
    resid_test = np.abs(rng.normal(0, 1, size=5000))
    covered = np.mean(resid_test <= q)
    assert covered >= 0.88  # ~90% target, allow finite-sample slack


def test_conformal_rejects_empty_residuals():
    with pytest.raises(ValueError):
        conformal_half_width([], alpha=0.1)


# ------------------------------------------------------------------- coverage
def test_empirical_coverage_counts_contained_truths():
    intervals = [Interval(0, 10), Interval(0, 10), Interval(0, 10), Interval(0, 10)]
    truths = [5, 5, 5, 50]  # 3 of 4 inside
    assert empirical_coverage(intervals, truths) == pytest.approx(0.75)
