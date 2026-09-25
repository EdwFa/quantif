import pytest

from siieval.intervals import (
    bca_binomial_interval,
    cluster_bca_interval,
    design_effect,
    required_binomial_n,
    simulated_bca_n,
    wilson_interval,
)


def test_wilson_interval_is_bounded():
    low, high = wilson_interval(5, 10)
    assert 0 <= low < 0.5 < high <= 1


def test_wilson_rejects_invalid_counts():
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_bca_interval_is_deterministic_and_bounded():
    first = bca_binomial_interval(80, 100, replicates=500)
    second = bca_binomial_interval(80, 100, replicates=500)
    assert first == second
    assert 0 <= first[0] <= 0.8 <= first[1] <= 1


def test_required_denominator_grows_when_precision_increases():
    assert required_binomial_n(0.8, 0.02) > required_binomial_n(0.8, 0.05)


def test_wilson_planning_meets_half_width_and_threshold():
    n = required_binomial_n(0.95, 0.03, threshold=0.9)
    low, high = wilson_interval(round(0.95 * n), n)
    assert (high - low) / 2 <= 0.03
    assert low >= 0.9
    previous_low, previous_high = wilson_interval(round(0.95 * (n - 1)), n - 1)
    assert (previous_high - previous_low) / 2 > 0.03 or previous_low < 0.9


def test_planning_rejects_expected_value_below_threshold():
    with pytest.raises(ValueError):
        required_binomial_n(0.85, 0.05, threshold=0.9)


def test_simulated_bca_n_is_deterministic():
    first = simulated_bca_n(0.9, 0.8, max_half_width=0.06, simulations=60, replicates=200)
    second = simulated_bca_n(0.9, 0.8, max_half_width=0.06, simulations=60, replicates=200)
    assert first == second > 0


def test_cluster_bca_is_wider_for_correlated_patients():
    independent = [[1.0] if i % 5 else [0.0] for i in range(300)]
    clustered = [[1.0] * 3 if i % 5 else [0.0] * 3 for i in range(100)]
    ind_low, ind_high = cluster_bca_interval(independent, replicates=1000)
    cl_low, cl_high = cluster_bca_interval(clustered, replicates=1000)
    assert cl_high - cl_low > ind_high - ind_low


def test_cluster_bca_requires_enough_patients():
    with pytest.raises(ValueError):
        cluster_bca_interval([[1.0, 0.0]] * 5)


def test_design_effect():
    assert design_effect(3, 0.5) == pytest.approx(2.0)
    assert design_effect(1, 0.9) == 1.0
