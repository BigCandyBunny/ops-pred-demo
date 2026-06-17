"""PSI-based input drift monitoring — has the live sensor data wandered from training?

Population Stability Index (PSI) compares a reference (training) distribution to
the current (live) one, feature by feature:

    PSI = sum_bins (cur_pct - ref_pct) * ln(cur_pct / ref_pct)

Reference quantile edges define the bins (so each reference bin holds ~equal mass),
with infinite outer edges so live values beyond the training range still land
somewhere, and epsilon smoothing so an empty bin can't produce log(0)/inf.

Industry thresholds: <0.10 stable, 0.10-0.25 moderate (watch), >=0.25 significant
(the inputs have shifted; predictions may no longer be trustworthy). This is the
early-warning trip wire on the perception layer.
"""
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25

_EPS = 1e-6  # floor for bin proportions, avoids log(0) / division by zero


class DriftBand(IntEnum):
    STABLE = 0
    MODERATE = 1
    SIGNIFICANT = 2


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    band: DriftBand


def psi_from_proportions(ref_pct, cur_pct):
    """PSI from two aligned proportion vectors (the pure formula)."""
    ref = np.clip(np.asarray(ref_pct, dtype=float), _EPS, None)
    cur = np.clip(np.asarray(cur_pct, dtype=float), _EPS, None)
    if ref.shape != cur.shape:
        raise ValueError(
            f"proportion vectors length mismatch: {ref.shape} vs {cur.shape}"
        )
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi(reference, current, n_bins=10):
    """PSI of ``current`` vs ``reference`` using reference quantile bins."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must be non-empty")

    # Drop NaNs before binning. Leaving them in masks drift (all-NaN quantile
    # edges collapse to a single bin -> PSI 0.0) and inflates it (NaNs dropped
    # from histogram counts but still counted in the denominator). A fully-NaN
    # array can't be assessed and is surfaced loudly rather than silently STABLE.
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must have finite (non-NaN) values")

    # Quantile edges of the reference; collapse duplicates (e.g. near-constant
    # features), then open the outer edges so live tails are always captured.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        # Degenerate reference (single value): one bin holds everything -> no
        # measurable distributional drift via PSI.
        return 0.0
    edges = edges.copy()
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = ref_counts / ref.size
    cur_pct = cur_counts / cur.size
    return psi_from_proportions(ref_pct, cur_pct)


def classify_psi(value):
    """Map a PSI value to its drift band (thresholds inclusive going up)."""
    if value >= PSI_SIGNIFICANT:
        return DriftBand.SIGNIFICANT
    if value >= PSI_MODERATE:
        return DriftBand.MODERATE
    return DriftBand.STABLE


def monitor(reference, current, n_bins=10):
    """Per-feature drift reports, sorted worst (highest PSI) first.

    ``reference`` and ``current`` are dicts of feature -> array-like.
    """
    reports = []
    for feature, ref_values in reference.items():
        if feature not in current:
            raise ValueError(f"feature {feature!r} missing from current data")
        value = psi(ref_values, current[feature], n_bins=n_bins)
        reports.append(FeatureDrift(feature, value, classify_psi(value)))
    reports.sort(key=lambda r: r.psi, reverse=True)
    return reports
