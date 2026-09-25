from fractions import Fraction
import math
import random

import pytest

from simulation import (
    METHODS,
    _split_threshold,
    generate_domain,
    hcp_equal_domain_threshold,
    run_study,
)


def test_hcp_equal_domain_is_da_scp_rule():
    from da_scp import calibrate_primary_scores

    arrays = [[0.1, 0.4], [0.2], [0.3, 0.8, 1.2]]
    alpha = Fraction(1, 4)
    assert hcp_equal_domain_threshold(
        arrays, alpha
    ) == calibrate_primary_scores(arrays, alpha).threshold


def test_flat_split_includes_infinity_atom():
    assert math.isinf(_split_threshold([1.0, 2.0, 3.0], Fraction(1, 10)))
    assert _split_threshold([1.0, 2.0, 3.0], Fraction(1, 4)) == 3.0


def test_domain_generation_is_reproducible_and_respects_fixed_sizes():
    scenario = {
        "N": {"mode": "fixed", "value": 3},
        "M": {"mode": "fixed", "value": 2},
        "rho": 0.5,
        "hard_probability": 0.0,
        "hard_scale": 2.0,
    }
    first = generate_domain(random.Random(7), scenario)
    second = generate_domain(random.Random(7), scenario)
    assert first == second
    assert len(first.sample_scores) == 3
    assert all(score >= 0 for score in first.sample_scores)


def test_informative_sizes_follow_realized_difficulty():
    scenario = {
        "N": {"mode": "informative", "easy": 8, "hard": 2},
        "M": {
            "mode": "informative",
            "easy": 1,
            "hard": 3,
            "sample_hard_probability": 1.0,
            "sample_hard_scale": 2.0,
        },
        "rho": 0.5,
        "hard_probability": 1.0,
        "hard_scale": 2.0,
    }
    domain = generate_domain(random.Random(11), scenario)
    assert domain.hard
    assert len(domain.sample_scores) == 2


def test_small_smoke_study_runs_all_methods_and_checks_identity():
    config = {
        "alpha": 0.1,
        "replications_per_seed": 3,
        "seeds": [17],
        "scenarios": [
            {
                "id": "smoke",
                "description": "unit-test smoke scenario",
                "D": 10,
                "N": {"mode": "fixed", "value": 3},
                "M": {"mode": "fixed", "value": 2},
                "rho": 0.4,
                "hard_probability": 0.2,
                "hard_scale": 1.5,
            }
        ],
    }
    result = run_study(config)
    assert {row["method"] for row in result["summary"]} == set(METHODS)
    da = next(row for row in result["summary"] if row["method"] == "DA-SCP")
    hcp = next(
        row
        for row in result["summary"]
        if row["method"] == "HCP equal-domain"
    )
    assert da == {**hcp, "method": "DA-SCP"}
    assert any("equals equal-domain HCP" in item for item in result["checks"])


def test_invalid_rho_is_rejected():
    config = {
        "alpha": 0.1,
        "replications_per_seed": 3,
        "seeds": [1],
        "scenarios": [
            {
                "id": "invalid",
                "D": 2,
                "N": {"mode": "fixed", "value": 1},
                "M": {"mode": "fixed", "value": 1},
                "rho": 1.1,
                "hard_probability": 0.0,
                "hard_scale": 1.0,
            }
        ],
    }
    with pytest.raises(ValueError, match="rho"):
        run_study(config)
