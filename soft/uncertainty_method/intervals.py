"""Interval procedures declared in the locked protocol."""

from __future__ import annotations

import math

import numpy as np

from uncertainty_method.normal import norm_cdf, norm_ppf

Z_95 = norm_ppf(0.975)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float, float]:
    if n <= 0:
        return math.nan, math.nan, math.nan
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    return phat, max(0.0, center - margin), min(1.0, center + margin)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC. Larger scores rank toward y = 1. Ties use average ranks."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n = int(y.size)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(score, kind="mergesort")
    y_sorted = y[order]
    score_sorted = score[order]
    distinct = np.empty(n, dtype=bool)
    distinct[0] = True
    distinct[1:] = score_sorted[1:] != score_sorted[:-1]
    group_id = np.cumsum(distinct) - 1
    starts = np.flatnonzero(distinct)
    group_ends = np.empty(starts.size, dtype=int)
    group_ends[:-1] = starts[1:] - 1
    group_ends[-1] = n - 1
    group_start = starts[group_id]
    group_end = group_ends[group_id]
    avg_rank = 0.5 * (group_start + group_end) + 1.0
    sum_pos = float(avg_rank[y_sorted == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return math.nan
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    precision = tp / np.arange(1, y.size + 1)
    return float(precision[y_sorted == 1].mean())


def bca_mean(values: np.ndarray, rng: np.random.Generator, replicates: int, alpha: float = 0.05) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    n = int(values.size)
    theta = float(values.mean())
    if n < 2:
        return theta, math.nan, math.nan
    index = rng.integers(0, n, size=(replicates, n))
    boots = values[index].mean(axis=1)
    prop = float(np.mean(boots < theta))
    prop = min(max(prop, 1.0 / (replicates + 1.0)), replicates / (replicates + 1.0))
    z0 = norm_ppf(prop)
    jack = (n * theta - values) / (n - 1.0)
    jack_bar = float(jack.mean())
    diff = jack_bar - jack
    denom = np.sum(diff ** 2) ** 1.5
    accel = float(np.sum(diff ** 3) / (6.0 * denom)) if denom > 0 else 0.0
    z_low = norm_ppf(alpha / 2.0)
    z_high = norm_ppf(1.0 - alpha / 2.0)

    def adjusted(z_level: float) -> float:
        numer = z0 + z_level
        level = norm_cdf(z0 + numer / (1.0 - accel * numer))
        return float(np.quantile(boots, min(max(level, 0.0), 1.0)))

    return theta, adjusted(z_low), adjusted(z_high)


def bc_bootstrap_auc(
    y: np.ndarray,
    score: np.ndarray,
    rng: np.random.Generator,
    replicates: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Bias-corrected percentile interval. Jackknife acceleration is fixed at 0."""
    point = auc(y, score)
    n = int(y.size)
    if not math.isfinite(point):
        return point, math.nan, math.nan
    boots = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        index = rng.integers(0, n, size=n)
        boots[replicate] = auc(y[index], score[index])
    finite = boots[np.isfinite(boots)]
    if finite.size < 0.8 * replicates:
        return point, math.nan, math.nan
    prop = float(np.mean(finite < point))
    prop = min(max(prop, 1.0 / (finite.size + 1.0)), finite.size / (finite.size + 1.0))
    z0 = norm_ppf(prop)
    z_low = norm_ppf(alpha / 2.0)
    z_high = norm_ppf(1.0 - alpha / 2.0)
    low_level = norm_cdf(2.0 * z0 + z_low)
    high_level = norm_cdf(2.0 * z0 + z_high)
    return point, float(np.quantile(finite, low_level)), float(np.quantile(finite, high_level))


def _calibration_fit(y: np.ndarray, p_hat: np.ndarray, clip: float = 1e-12):
    """IRLS for logit P(Y=1) = a + b logit(p_hat). Returns (beta, covariance) or (None, None)."""
    y = np.asarray(y, dtype=float)
    p_hat = np.clip(np.asarray(p_hat, dtype=float), clip, 1.0 - clip)
    eta = np.log(p_hat / (1.0 - p_hat))
    design = np.column_stack([np.ones(y.size), eta])
    beta = np.zeros(2, dtype=float)
    hessian = np.eye(2)
    for _ in range(30):
        linear = np.clip(design @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-linear))
        weight = np.maximum(mu * (1.0 - mu), 1e-12)
        working = linear + (y - mu) / weight
        weighted = design * weight[:, None]
        hessian = design.T @ weighted
        try:
            beta_new = np.linalg.solve(hessian, design.T @ (weight * working))
        except np.linalg.LinAlgError:
            return None, None
        if float(np.max(np.abs(beta_new - beta))) < 1e-10:
            beta = beta_new
            break
        beta = beta_new
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return None, None
    return beta, covariance


def _wald(estimate: float, variance: float) -> tuple[float, float, float]:
    se = float(np.sqrt(max(variance, 0.0)))
    if not math.isfinite(se) or se > 10.0:
        return estimate, math.nan, math.nan
    return estimate, estimate - Z_95 * se, estimate + Z_95 * se


def calibration_slope(y: np.ndarray, p_hat: np.ndarray, clip: float = 1e-12) -> tuple[float, float, float]:
    """Wald interval for the slope in logit P(Y=1) = a + b logit(p_hat)."""
    beta, covariance = _calibration_fit(y, p_hat, clip)
    if beta is None or covariance is None:
        return math.nan, math.nan, math.nan
    return _wald(float(beta[1]), float(covariance[1, 1]))


def calibration_intercept(y: np.ndarray, p_hat: np.ndarray, clip: float = 1e-12) -> tuple[float, float, float]:
    """Wald interval for the intercept in logit P(Y=1) = a + b logit(p_hat)."""
    beta, covariance = _calibration_fit(y, p_hat, clip)
    if beta is None or covariance is None:
        return math.nan, math.nan, math.nan
    return _wald(float(beta[0]), float(covariance[0, 0]))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = int(scores.size)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    ordered = np.partition(np.asarray(scores, dtype=float), k - 1)
    return float(ordered[k - 1])
