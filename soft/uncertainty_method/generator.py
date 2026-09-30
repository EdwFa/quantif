"""Prespecified data-generating processes. Scores do not read the label."""

from __future__ import annotations

import math

import numpy as np


def expit(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))


def logit(p: np.ndarray, clip: float) -> np.ndarray:
    p = np.clip(p, clip, 1.0 - clip)
    return np.log(p / (1.0 - p))


def uncertainty_score(p_hat: np.ndarray) -> np.ndarray:
    """Larger values mean less confidence. Depends only on p_hat."""
    p = np.clip(p_hat, 1e-12, 1.0 - 1e-12)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / math.log(2.0)
    margin = 1.0 - np.abs(2.0 * p - 1.0)
    return 0.5 * entropy + 0.5 * margin


def sample_binary(
    rng: np.random.Generator,
    n: int,
    signal: float,
    intercept: float,
    lam: float,
    clip: float,
    logit_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rng.normal(size=n)
    probability = expit(signal * x + intercept)
    y = rng.binomial(1, probability)
    p_hat = expit(lam * logit(probability, clip) + logit_shift)
    return y.astype(int), p_hat, (p_hat >= 0.5).astype(int)


def assign_centers(rng: np.random.Generator, n: int, counts: list[int]) -> np.ndarray:
    if sum(counts) != n:
        raise ValueError("center counts must sum to n")
    labels = np.concatenate([np.full(count, index, dtype=int) for index, count in enumerate(counts)])
    rng.shuffle(labels)
    return labels


def make_scenario(
    rng: np.random.Generator,
    protocol: dict,
    name: str,
) -> dict:
    spec = protocol["scenarios"][name]
    signal = float(protocol["signal"])
    clip = float(protocol["probability_clip"])
    lam = float(spec["lambda"])
    intercept = float(spec["intercept"])
    n_cal = int(protocol["n_cal"])
    n_test = int(spec["n_test"])
    centers = [int(count) for count in spec["centers"]]

    logit_shift = float(spec.get("logit_shift", 0.0))

    if spec["cal_from"] == "center_A":
        y_cal, p_cal, yhat_cal = sample_binary(rng, n_cal, signal, intercept, 1.0, clip, logit_shift)
        y_a, p_a, yhat_a = sample_binary(rng, centers[0], signal, intercept, 1.0, clip, logit_shift)
        y_b, p_b, yhat_b = sample_binary(
            rng,
            centers[1],
            float(spec["center_b_signal"]),
            intercept,
            signal / float(spec["center_b_signal"]),
            clip,
            logit_shift,
        )
        # The locked model always emits expit(signal * x). Center B's truth uses a weaker signal,
        # which is the same numerical map as applying λ = signal / center_b_signal to the true probability.
        y = np.concatenate([y_a, y_b])
        p_hat = np.concatenate([p_a, p_b])
        y_hat = np.concatenate([yhat_a, yhat_b])
        center = np.concatenate([
            np.zeros(centers[0], dtype=int),
            np.ones(centers[1], dtype=int),
        ])
    else:
        y_cal, p_cal, yhat_cal = sample_binary(rng, n_cal, signal, intercept, lam, clip, logit_shift)
        y, p_hat, y_hat = sample_binary(rng, n_test, signal, intercept, lam, clip, logit_shift)
        center = assign_centers(rng, n_test, centers)

    if spec["score"] == "informative":
        u_cal = uncertainty_score(p_cal)
        u_test = uncertainty_score(p_hat)
    elif spec["score"] == "random":
        u_cal = rng.random(n_cal)
        u_test = rng.random(n_test)
    else:
        raise ValueError(spec["score"])

    return {
        "y_cal": y_cal,
        "p_cal": p_cal,
        "yhat_cal": yhat_cal,
        "u_cal": u_cal,
        "y": y,
        "p_hat": p_hat,
        "y_hat": y_hat,
        "u": u_test,
        "center": center,
    }
