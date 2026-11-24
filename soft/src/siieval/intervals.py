"""Confidence intervals for binomial metrics."""

from __future__ import annotations

import math
import random
from statistics import NormalDist
from collections import defaultdict
from typing import Callable, Sequence


def normal_z(confidence: float = 0.95) -> float:
    z_table = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}
    return z_table.get(round(confidence, 2), 1.959963984540054)


def _meets_planning_target(
    low: float,
    high: float,
    max_half_width: float | None,
    threshold: float | None,
    direction: str,
) -> bool:
    if max_half_width is not None and (high - low) / 2 > max_half_width:
        return False
    if threshold is None or direction == "target-range":
        return True
    if direction == "lower-is-better":
        return high <= threshold
    return low >= threshold


def _check_planning_inputs(
    expected_value: float,
    max_half_width: float | None,
    threshold: float | None,
    direction: str,
) -> None:
    if not 0 < expected_value < 1:
        raise ValueError("Ожидаемое значение должно лежать строго между 0 и 1.")
    if max_half_width is not None and max_half_width <= 0:
        raise ValueError("Допустимая полуширина CI должна быть положительной.")
    if max_half_width is None and threshold is None:
        raise ValueError("Нужна допустимая полуширина CI или порог приемки.")
    if threshold is not None and direction == "higher-is-better" and expected_value <= threshold:
        raise ValueError("Ожидаемое значение не превышает порог: объем не существует.")
    if threshold is not None and direction == "lower-is-better" and expected_value >= threshold:
        raise ValueError("Ожидаемое значение не ниже порога: объем не существует.")


def required_binomial_n(
    expected_value: float,
    max_half_width: float | None,
    confidence: float = 0.95,
    threshold: float | None = None,
    direction: str = "higher-is-better",
    max_n: int = 200_000,
) -> int:
    """Minimal denominator for which the Wilson interval meets the planning target.

    The same interval procedure is used for planning and for inference, so the
    planned denominator guarantees the required half-width (and, when a threshold
    is given, the acceptance bound) at the expected value.
    """
    _check_planning_inputs(expected_value, max_half_width, threshold, direction)
    for trials in range(2, max_n + 1):
        successes = round(expected_value * trials)
        low, high = wilson_interval(successes, trials, confidence)
        if _meets_planning_target(low, high, max_half_width, threshold, direction):
            return trials
    raise ValueError(f"Цель планирования недостижима при n ≤ {max_n}.")


def design_effect(mean_cluster_size: float, icc: float) -> float:
    """Kish design effect for clustered observations."""
    if mean_cluster_size < 1:
        raise ValueError("Средний размер кластера должен быть не меньше 1.")
    return 1 + (mean_cluster_size - 1) * min(1.0, max(0.0, icc))


def binary_icc(clusters: Sequence[Sequence[float]]) -> float:
    """One-way ANOVA estimator of the intraclass correlation for 0/1 outcomes."""
    groups = [list(group) for group in clusters if group]
    total = sum(len(group) for group in groups)
    k = len(groups)
    if k < 2 or total <= k:
        return 0.0
    grand = sum(sum(group) for group in groups) / total
    ss_between = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups)
    ss_within = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups)
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (total - k)
    n0 = (total - sum(len(g) ** 2 for g in groups) / total) / (k - 1)
    denominator = ms_between + (n0 - 1) * ms_within
    if denominator <= 0:
        return 0.0
    return max(0.0, (ms_between - ms_within) / denominator)


def _binomial_draw(rng: random.Random, trials: int, probability: float) -> int:
    if hasattr(rng, "binomialvariate"):
        return rng.binomialvariate(trials, probability)
    return sum(rng.random() < probability for _ in range(trials))


def _binomial_bca_from_draws(
    successes: int,
    trials: int,
    confidence: float,
    replicates: int,
    rng: random.Random,
) -> tuple[float, float]:
    statistic = successes / trials
    bootstrap = [_binomial_draw(rng, trials, statistic) / trials for _ in range(replicates)]
    less = sum(value < statistic for value in bootstrap)
    equal = sum(value == statistic for value in bootstrap)
    z0 = NormalDist().inv_cdf(
        min(1 - 1e-10, max(1e-10, (less + 0.5 * equal) / replicates))
    )
    ones = successes
    zeros = trials - successes
    leave_one = [((successes - 1) / (trials - 1), ones), (successes / (trials - 1), zeros)]
    jack_mean = sum(value * count for value, count in leave_one) / trials
    squares = sum(count * (jack_mean - value) ** 2 for value, count in leave_one)
    cubes = sum(count * (jack_mean - value) ** 3 for value, count in leave_one)
    acceleration = cubes / (6 * squares**1.5) if squares else 0.0
    alpha = (1 - confidence) / 2

    def adjusted(probability: float) -> float:
        numerator = z0 + NormalDist().inv_cdf(probability)
        return NormalDist().cdf(z0 + numerator / (1 - acceleration * numerator))

    return _quantile(bootstrap, adjusted(alpha)), _quantile(bootstrap, adjusted(1 - alpha))


def simulated_bca_n(
    expected_value: float,
    threshold: float | None,
    direction: str = "higher-is-better",
    confidence: float = 0.95,
    max_half_width: float | None = None,
    assurance: float = 0.8,
    simulations: int = 200,
    replicates: int = 500,
    seed: int = 20250924,
    max_n: int = 20_000,
) -> int:
    """Minimal denominator for which the BCa interval meets the target with given assurance.

    For each candidate n, samples are generated from Binomial(n, expected_value)
    and the share of samples whose BCa interval meets the target is estimated.
    """
    _check_planning_inputs(expected_value, max_half_width, threshold, direction)
    if not 0 < assurance < 1:
        raise ValueError("Уровень assurance должен лежать в (0, 1).")

    def success_rate(trials: int) -> float:
        rng = random.Random(seed + trials)
        hits = 0
        for _ in range(simulations):
            successes = _binomial_draw(rng, trials, expected_value)
            low, high = _binomial_bca_from_draws(
                successes, trials, confidence, replicates, rng
            )
            hits += _meets_planning_target(low, high, max_half_width, threshold, direction)
        return hits / simulations

    low_n = max(2, required_binomial_n(
        expected_value, max_half_width, confidence, threshold, direction
    ) // 2)
    high_n = low_n
    while success_rate(high_n) < assurance:
        if high_n >= max_n:
            raise ValueError(f"Цель планирования недостижима при n ≤ {max_n}.")
        low_n = high_n
        high_n = min(max_n, high_n * 2)
    while high_n - low_n > max(1, low_n // 100):
        middle = (low_n + high_n) // 2
        if success_rate(middle) >= assurance:
            high_n = middle
        else:
            low_n = middle
    return high_n


def cluster_bca_interval(
    clusters: Sequence[Sequence[float]],
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 20250924,
    min_clusters: int = 10,
) -> tuple[float, float]:
    """BCa interval for a pooled proportion with resampling of whole clusters (patients)."""
    groups = [list(group) for group in clusters if group]
    if len(groups) < min_clusters:
        raise ValueError(
            f"Недостаточно независимых кластеров: {len(groups)} < {min_clusters}."
        )
    sums = [sum(group) for group in groups]
    sizes = [len(group) for group in groups]
    observed = sum(sums) / sum(sizes)
    rng = random.Random(seed)
    k = len(groups)
    bootstrap = []
    for _ in range(replicates):
        picked = [rng.randrange(k) for _ in range(k)]
        bootstrap.append(sum(sums[i] for i in picked) / sum(sizes[i] for i in picked))
    less = sum(value < observed for value in bootstrap)
    equal = sum(value == observed for value in bootstrap)
    z0 = NormalDist().inv_cdf(
        min(1 - 1e-10, max(1e-10, (less + 0.5 * equal) / replicates))
    )
    total_sum = sum(sums)
    total_size = sum(sizes)
    jackknife = [
        (total_sum - sums[i]) / (total_size - sizes[i])
        for i in range(k)
        if total_size - sizes[i] > 0
    ]
    mean = sum(jackknife) / len(jackknife)
    deviations = [mean - item for item in jackknife]
    denominator = 6 * sum(item * item for item in deviations) ** 1.5
    acceleration = sum(item**3 for item in deviations) / denominator if denominator else 0.0
    alpha = (1 - confidence) / 2

    def adjusted(probability: float) -> float:
        numerator = z0 + NormalDist().inv_cdf(probability)
        return NormalDist().cdf(z0 + numerator / (1 - acceleration * numerator))

    return _quantile(bootstrap, adjusted(alpha)), _quantile(bootstrap, adjusted(1 - alpha))


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    if trials <= 0:
        raise ValueError("Число испытаний должно быть положительным.")
    if successes < 0 or successes > trials:
        raise ValueError("Число успехов должно лежать в [0, trials].")
    # Normal quantiles are sufficient for the MVP and avoid a mandatory SciPy dependency.
    z = normal_z(confidence)
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - radius), min(1.0, centre + radius)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Bin(n, p), summed in log space for numerical stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        for i in range(k + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def clopper_pearson_interval(
    successes: int, trials: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Exact (Clopper–Pearson) interval; each tail has probability at most (1 - confidence) / 2.

    Used for the violation condition Reject (Section 3.1.2.2): the Wilson interval does not
    keep the one-sided error at the level 1 - alpha / k_R (Section 4.3, Table 4.2).
    """
    if trials <= 0:
        raise ValueError("Число испытаний должно быть положительным.")
    if successes < 0 or successes > trials:
        raise ValueError("Число успехов должно лежать в [0, trials].")
    tail = (1 - confidence) / 2

    def solve(target, condition) -> float:
        low, high = 0.0, 1.0
        for _ in range(80):
            middle = (low + high) / 2
            if condition(middle, target):
                low = middle
            else:
                high = middle
        return (low + high) / 2

    if successes == 0:
        lower = 0.0
    else:
        # P(X >= successes | p) = tail  <=>  1 - cdf(successes - 1) = tail
        lower = solve(tail, lambda q, t: 1 - _binom_cdf(successes - 1, trials, q) < t)
    if successes == trials:
        upper = 1.0
    else:
        # P(X <= successes | p) = tail
        upper = solve(tail, lambda q, t: _binom_cdf(successes, trials, q) > t)
    return lower, upper


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Нельзя вычислить квантиль пустой выборки.")
    position = (len(ordered) - 1) * min(1.0, max(0.0, probability))
    left = math.floor(position)
    right = math.ceil(position)
    if left == right:
        return ordered[left]
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def bca_binomial_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 20250924,
) -> tuple[float, float]:
    """Deterministic BCa interval for a binomial proportion."""
    if trials <= 1 or not 0 <= successes <= trials:
        raise ValueError("BCa требует trials > 1 и successes в диапазоне [0, trials].")
    values = [1.0] * successes + [0.0] * (trials - successes)
    statistic = successes / trials
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(replicates):
        sample = [values[rng.randrange(trials)] for _ in range(trials)]
        bootstrap.append(sum(sample) / trials)
    less = sum(value < statistic for value in bootstrap)
    equal = sum(value == statistic for value in bootstrap)
    bias_probability = (less + 0.5 * equal) / replicates
    bias_probability = min(1 - 1e-10, max(1e-10, bias_probability))
    z0 = NormalDist().inv_cdf(bias_probability)

    jackknife = [(sum(values) - value) / (trials - 1) for value in values]
    jack_mean = sum(jackknife) / len(jackknife)
    deviations = [jack_mean - value for value in jackknife]
    denominator = 6 * sum(item * item for item in deviations) ** 1.5
    acceleration = sum(item**3 for item in deviations) / denominator if denominator else 0.0

    alpha = (1 - confidence) / 2

    def adjusted(probability: float) -> float:
        z = NormalDist().inv_cdf(probability)
        numerator = z0 + z
        denominator = 1 - acceleration * numerator
        return NormalDist().cdf(z0 + numerator / denominator)

    return _quantile(bootstrap, adjusted(alpha)), _quantile(bootstrap, adjusted(1 - alpha))


def stratified_bca_interval(
    values: Sequence[object],
    statistic: Callable[[list[object]], float],
    strata: Sequence[str],
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 20250924,
) -> tuple[float, float]:
    """BCa interval with resampling within each prespecified stratum."""
    if len(values) != len(strata) or len(values) < 2:
        raise ValueError("Значения и страты должны иметь одинаковый размер не менее двух.")
    groups: dict[str, list[object]] = defaultdict(list)
    for value, stratum in zip(values, strata):
        groups[stratum].append(value)
    if any(len(group) < 2 for group in groups.values()):
        raise ValueError("В каждой страте требуется не менее двух наблюдений.")
    observed = statistic(list(values))
    rng = random.Random(seed)
    bootstrap = [
        statistic(
            [
                group[rng.randrange(len(group))]
                for group in groups.values()
                for _ in group
            ]
        )
        for _ in range(replicates)
    ]
    less = sum(value < observed for value in bootstrap)
    equal = sum(value == observed for value in bootstrap)
    z0 = NormalDist().inv_cdf(
        min(1 - 1e-10, max(1e-10, (less + 0.5 * equal) / replicates))
    )
    jackknife = [
        statistic([item for index, item in enumerate(values) if index != removed])
        for removed in range(len(values))
    ]
    mean = sum(jackknife) / len(jackknife)
    deviations = [mean - item for item in jackknife]
    denominator = 6 * sum(item * item for item in deviations) ** 1.5
    acceleration = sum(item**3 for item in deviations) / denominator if denominator else 0.0
    alpha = (1 - confidence) / 2

    def adjusted(probability: float) -> float:
        z = NormalDist().inv_cdf(probability)
        numerator = z0 + z
        return NormalDist().cdf(z0 + numerator / (1 - acceleration * numerator))

    return _quantile(bootstrap, adjusted(alpha)), _quantile(
        bootstrap, adjusted(1 - alpha)
    )
