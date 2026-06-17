"""Calibrated confidence + prediction intervals — surfacing what the model doesn't know.

Two trust mechanisms:

* **Calibration.** A raw score of 0.8 should mean ~80% empirically. ``reliability_bins``
  and ``expected_calibration_error`` measure the gap (the workshop before/after visual);
  ``TemperatureScaler`` corrects an over/under-confident model with a single scalar T.
* **Prediction intervals.** Surface a range, not a point. ``normal_interval`` is the
  parametric (Gaussian) form for a point estimate with a known std; split-conformal
  (``conformal_half_width`` / ``conformal_interval``) gives a distribution-free, finite-sample
  coverage guarantee from held-out residuals, validated by ``empirical_coverage``.
"""
import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

# temperature search grid bounds; the upper bound matters for genuinely
# overconfident (noisy real-data) models, the lower for over-sharpening.
_T_GRID_LO, _T_GRID_HI = 1e-2, 1e3


@dataclass(frozen=True)
class Interval:
    low: float
    high: float

    @property
    def width(self):
        return self.high - self.low

    @property
    def midpoint(self):
        return (self.low + self.high) / 2.0

    def contains(self, x):
        return self.low <= x <= self.high


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    mean_confidence: float
    accuracy: float  # empirical positive rate in the bin


# --------------------------------------------------------------- calibration
def reliability_bins(confidences, outcomes, n_bins=10):
    """Partition [0, 1] into ``n_bins`` and summarise calibration per bin."""
    conf = np.asarray(confidences, dtype=float)
    out = np.asarray(outcomes, dtype=float)
    if conf.shape != out.shape:
        raise ValueError(
            f"confidences and outcomes length mismatch: {conf.shape} vs {out.shape}"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    # bin index in [0, n_bins-1]; confidence == 1.0 lands in the top bin
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    bins = []
    for i in range(n_bins):
        mask = idx == i
        count = int(mask.sum())
        if count:
            mean_conf = float(conf[mask].mean())
            acc = float(out[mask].mean())
        else:
            mean_conf = 0.0
            acc = 0.0
        bins.append(ReliabilityBin(i / n_bins, (i + 1) / n_bins, count, mean_conf, acc))
    return bins


def expected_calibration_error(confidences, outcomes, n_bins=10):
    """Count-weighted mean |mean_confidence - accuracy| across bins."""
    bins = reliability_bins(confidences, outcomes, n_bins=n_bins)
    total = sum(b.count for b in bins)
    if total == 0:
        return 0.0
    return sum(
        (b.count / total) * abs(b.mean_confidence - b.accuracy) for b in bins
    )


# ------------------------------------------------------- temperature scaling
def _sigmoid(z):
    # overflow-safe: exponentiate only non-positive values
    z = np.asarray(z, dtype=float)
    ez = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + ez), ez / (1.0 + ez))


def _bce(probs, labels):
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))


class TemperatureScaler:
    """One-parameter calibrator: p = sigmoid(logit / T). T>1 softens, T<1 sharpens.

    Fitting preserves the ranking of predictions (T>0 is monotone), so it changes
    confidences without changing the decision order.
    """

    def __init__(self):
        self.temperature = None

    def fit(self, logits, labels):
        logits = np.asarray(logits, dtype=float)
        labels = np.asarray(labels, dtype=float)
        # Log-spaced search over a wide T range, with T=1 included so fitting can
        # never do worse than the uncalibrated model. The range must be wide enough
        # that a genuinely overconfident model isn't capped (the old 31.6 ceiling
        # left such models miscalibrated).
        candidates = np.concatenate([
            np.logspace(np.log10(_T_GRID_LO), np.log10(_T_GRID_HI), 600), [1.0]
        ])
        best_t, best_loss = 1.0, math.inf
        for t in candidates:
            loss = _bce(_sigmoid(logits / t), labels)
            if loss < best_loss:
                best_loss, best_t = loss, float(t)
        self.temperature = best_t
        # Pinning to the *upper* bound means the model wanted even more softening:
        # calibration is incomplete and the probabilities stay overconfident.
        # (Pinning low on perfectly-separable data is expected and harmless.)
        if best_t >= _T_GRID_HI * 0.999:
            warnings.warn(
                f"TemperatureScaler optimum pinned to the upper grid boundary "
                f"(T={best_t:.1f}); the model may remain overconfident and "
                f"calibration is incomplete.",
                UserWarning, stacklevel=2,
            )
        return self

    def transform(self, logits):
        t = 1.0 if self.temperature is None else self.temperature
        return _sigmoid(np.asarray(logits, dtype=float) / t)


# ----------------------------------------------------------- normal interval
def normal_interval(mean, std, confidence=0.9):
    """Symmetric Gaussian interval: mean ± z(confidence) * std."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    half = z * std
    return Interval(mean - half, mean + half)


# -------------------------------------------------------- conformal interval
def conformal_half_width(residuals, alpha=0.1):
    """Split-conformal half-width for target coverage 1-alpha.

    Uses the finite-sample rank ceil((n+1)(1-alpha)) of the sorted absolute
    residuals, which guarantees marginal coverage >= 1-alpha on exchangeable data.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    r = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    n = r.size
    if n == 0:
        raise ValueError("residuals must be non-empty")
    rank = math.ceil((n + 1) * (1 - alpha))
    rank = min(rank, n)  # cap: can't exceed the largest residual
    return float(r[rank - 1])


def conformal_interval(point, residuals, alpha=0.1):
    """Symmetric interval around ``point`` with conformal coverage 1-alpha."""
    half = conformal_half_width(residuals, alpha=alpha)
    return Interval(point - half, point + half)


# ------------------------------------------------------------------ coverage
def empirical_coverage(intervals, truths):
    """Fraction of truths that fall inside their corresponding interval."""
    if len(intervals) != len(truths):
        raise ValueError("intervals and truths must be the same length")
    if not intervals:
        return 0.0
    hits = sum(1 for iv, t in zip(intervals, truths) if iv.contains(t))
    return hits / len(intervals)
