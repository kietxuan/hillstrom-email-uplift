"""Transparent uplift metrics and uncertainty utilities.

Qini uses G(k)=R_t(k)-R_c(k)*N_t(k)/N_c(k). Distinct score
blocks are the curve vertices, so binary history scores are tie invariant.
The normalized coefficient subtracts the random diagonal and divides by
the corresponding area for the outcome-sorted reference curve, with
negative_effect=True. Definitions match the scikit-uplift documentation:
https://www.uplift-modeling.com/en/latest/api/metrics/qini_auc_score.html

Implementation below is independent NumPy code; scikit-uplift is not a
runtime dependency. Tests use hand calculations and a separate slow oracle.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _arrays(y, score, treatment):
    y, score, treatment = (np.asarray(a) for a in (y, score, treatment))
    if any(a.ndim != 1 for a in (y, score, treatment)):
        raise ValueError("Metrics require one-dimensional arrays.")
    if not (len(y) == len(score) == len(treatment)) or len(y) == 0:
        raise ValueError("Metric inputs must have equal, nonzero lengths.")
    if not np.isfinite(score).all():
        raise ValueError("Scores must be finite.")
    if not np.isin(y, [0, 1]).all() or not np.isin(treatment, [0, 1]).all():
        raise ValueError("Outcome and treatment must be binary.")
    if np.unique(treatment).size != 2:
        raise ValueError("Both treatment and control must be present.")
    return y.astype(float), score.astype(float), treatment.astype(float)


def qini_curve(y, score, treatment):
    """Return selected pair-sample counts and adjusted incremental visits."""
    y, score, t = _arrays(y, score, treatment)
    order = np.argsort(-score, kind="stable")
    s, y, t = score[order], y[order], t[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    n_t = np.cumsum(t)[ends]
    n_c = (ends + 1) - n_t
    r_t = np.cumsum(y * t)[ends]
    r_c = np.cumsum(y * (1 - t))[ends]
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    return np.r_[0, ends + 1], np.r_[0.0, r_t - r_c * ratio]


def qini_score(y, score, treatment):
    """Normalized Qini coefficient, negative_effect=True convention."""
    y, score, t = _arrays(y, score, treatment)
    x, gain = qini_curve(y, score, t)
    ideal_score = np.where(t == 1, y, -y)
    px, pgain = qini_curve(y, ideal_score, t)
    random_area = 0.5 * px[-1] * pgain[-1]
    denominator = np.trapezoid(pgain, px) - random_area
    if abs(denominator) < 1e-12:
        return float("nan")
    return float((np.trapezoid(gain, x) - random_area) / denominator)


def top_fraction_weights(score, fraction):
    """Expected inclusion under random ordering inside a cutoff tie.

    Total weight is fraction*n. Inclusion uses scores only, never y or T.
    This avoids selecting arbitrary source row order for the binary rule.
    """
    score = np.asarray(score, dtype=float)
    if not 0 < fraction <= 1 or len(score) == 0 or not np.isfinite(score).all():
        raise ValueError("Require finite scores and 0 < fraction <= 1.")
    budget = fraction * len(score)
    rank = min(int(np.ceil(budget)) - 1, len(score) - 1)
    cutoff = np.sort(score)[::-1][rank]
    high, tied = score > cutoff, score == cutoff
    weights = high.astype(float)
    weights[tied] = (budget - high.sum()) / tied.sum()
    return weights


def top_fraction_effect(y, score, treatment, fraction):
    y, score, t = _arrays(y, score, treatment)
    w = top_fraction_weights(score, fraction)
    nt, nc = float(np.dot(w, t)), float(np.dot(w, 1 - t))
    if min(nt, nc) == 0:
        return float("nan"), nt, nc
    effect = np.dot(w * t, y) / nt - np.dot(w * (1 - t), y) / nc
    return float(effect), nt, nc


def wilson_interval(successes, n, confidence=0.95):
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    z = norm.ppf((1 + confidence) / 2)
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return float(center - radius), float(center + radius)


def difference_interval(y_t, y_c, confidence=0.95):
    """Newcombe independent-proportion CI using Wilson score intervals."""
    y_t, y_c = np.asarray(y_t), np.asarray(y_c)
    if min(len(y_t), len(y_c)) == 0:
        return float("nan"), float("nan"), float("nan")
    pt, pc = y_t.mean(), y_c.mean()
    lt, ut = wilson_interval(y_t.sum(), len(y_t), confidence)
    lc, uc = wilson_interval(y_c.sum(), len(y_c), confidence)
    return (float(pt - pc), float(pt - pc - np.hypot(pt - lt, uc - pc)),
            float(pt - pc + np.hypot(ut - pt, pc - lc)))


def bootstrap_means(values, repetitions, rng, chunk_size=100):
    """Nonparametric row bootstrap with bounded memory."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("Cannot bootstrap an empty group.")
    chunks = []
    for start in range(0, repetitions, chunk_size):
        size = min(chunk_size, repetitions - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        chunks.append(values[indices].mean(axis=1))
    return np.concatenate(chunks)


def percentile_interval(draws, confidence=0.95):
    tail = (1 - confidence) / 2
    draws = np.asarray(draws)
    finite = draws[np.isfinite(draws)]
    if len(finite) < 0.95 * len(draws):
        raise ValueError("Too many undefined bootstrap estimates.")
    return tuple(float(x) for x in np.quantile(finite, [tail, 1 - tail]))


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate(p_values[order] * (len(order) - np.arange(len(order))))
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result
