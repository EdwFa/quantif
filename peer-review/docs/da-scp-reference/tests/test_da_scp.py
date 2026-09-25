from fractions import Fraction
from itertools import permutations, product
import math

import pytest

from da_scp import (
    PATH_COVERAGE_EVENT,
    PATH_TARGET_UNIT,
    PRIMARY_COVERAGE_EVENT,
    PRIMARY_TARGET_UNIT,
    calibrate_path,
    calibrate_primary,
    calibrate_primary_scores,
    covered,
    prediction_set,
    sample_covered,
)


def domain_masses(result):
    masses = {}
    for atom in result.finite_atoms:
        masses[atom.domain] = masses.get(atom.domain, Fraction(0)) + atom.weight
    return masses


def test_exact_mass_and_equal_domain_mass_with_unequal_sizes():
    result = calibrate_primary_scores([[1], [2, 3], [4, 5, 6, 7]], Fraction(1, 4))
    assert sum(atom.weight for atom in result.finite_atoms) == Fraction(3, 4)
    assert result.infinity_atom.weight == Fraction(1, 4)
    assert sum(atom.weight for atom in result.atoms) == 1
    assert domain_masses(result) == {
        0: Fraction(1, 4),
        1: Fraction(1, 4),
        2: Fraction(1, 4),
    }


def test_float_alpha_is_interpreted_as_stable_decimal_rational():
    result = calibrate_primary_scores([[1], [2], [3], [4], [5], [6], [7], [8], [9]], 0.1)
    assert result.alpha == Fraction(1, 10)
    assert result.threshold == 9


def test_outer_infinity_atom_threshold_rule():
    domains = [[1, 2], [3], [4, 5, 6]]
    assert math.isinf(calibrate_primary_scores(domains, Fraction(1, 5)).threshold)
    assert calibrate_primary_scores(domains, Fraction(1, 4)).threshold == 6


@pytest.mark.parametrize("domain_count", [1, 2, 4, 7])
@pytest.mark.parametrize("sample_count", [1, 2, 5])
@pytest.mark.parametrize("alpha", [Fraction(1, 10), Fraction(1, 4), Fraction(2, 5)])
def test_equal_size_exact_ceiling_index(domain_count, sample_count, alpha):
    domains = [
        list(range(d * sample_count, (d + 1) * sample_count))
        for d in range(domain_count)
    ]
    flat = sorted(score for domain in domains for score in domain)
    numerator = sample_count * (domain_count + 1) * (1 - alpha)
    index = (numerator.numerator + numerator.denominator - 1) // numerator.denominator
    expected = flat[index - 1] if index <= len(flat) else math.inf
    assert calibrate_primary_scores(domains, alpha).threshold == expected


def test_boundary_is_closed_and_strictly_larger_score_is_excluded():
    threshold = calibrate_primary_scores([[1], [2], [3]], Fraction(1, 2)).threshold
    assert threshold == 2
    assert covered(2, threshold)
    assert not covered(2.0001, threshold)


def test_ties_do_not_depend_on_technical_order_and_all_boundary_ties_are_covered():
    thresholds = {
        calibrate_primary_scores(
            [list(order), [2, 4, 5]], Fraction(2, 3)
        ).threshold
        for order in set(permutations([2, 2, 3]))
    }
    assert thresholds == {2}
    assert all(covered(score, 2) for score in [2, 2, 2])


def test_primary_is_invariant_to_domain_sample_and_call_permutations():
    domains = [
        [[1, 4], [2]],
        [[7], [3, 6], [5, 5]],
        [[9, 8]],
    ]
    expected = calibrate_primary(domains, Fraction(1, 3)).threshold
    transformed = [
        [list(reversed(calls)) for calls in reversed(domain)]
        for domain in reversed(domains)
    ]
    assert calibrate_primary(transformed, Fraction(1, 3)).threshold == expected


def test_duplicating_existing_call_does_not_change_primary_maximum_or_threshold():
    original = [[[1, 4], [2]], [[3], [5, 0]]]
    duplicated = [[[1, 4, 1, 4], [2, 2]], [[3, 3], [5, 0, 5]]]
    assert (
        calibrate_primary(original, Fraction(1, 3)).threshold
        == calibrate_primary(duplicated, Fraction(1, 3)).threshold
    )


def test_adding_samples_redistributes_but_preserves_domain_mass():
    before = calibrate_primary_scores([[1], [2]], Fraction(1, 2))
    after = calibrate_primary_scores([[1, 10, 20], [2]], Fraction(1, 2))
    assert domain_masses(before) == domain_masses(after) == {
        0: Fraction(1, 3),
        1: Fraction(1, 3),
    }
    assert {atom.weight for atom in after.finite_atoms if atom.domain == 0} == {
        Fraction(1, 9)
    }


def test_threshold_is_nonincreasing_in_alpha():
    domains = [[1, 4], [2, 8], [3, 5]]
    alphas = [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    thresholds = [calibrate_primary_scores(domains, alpha).threshold for alpha in alphas]
    assert thresholds == sorted(thresholds, reverse=True)


@pytest.mark.parametrize(
    "domain_index,sample_index", list(product(range(3), range(2)))
)
def test_increasing_one_score_cannot_decrease_threshold(domain_index, sample_index):
    domains = [[1, 6], [2, 5], [3, 4]]
    baseline = calibrate_primary_scores(domains, Fraction(1, 2)).threshold
    changed = [domain.copy() for domain in domains]
    changed[domain_index][sample_index] += 100
    assert calibrate_primary_scores(changed, Fraction(1, 2)).threshold >= baseline


@pytest.mark.parametrize(
    "scores,q",
    [([1, 2, 3], 3), ([1, 2, 3], 2), ([2, 2], 2), ([-3, -2], -1)],
)
def test_sample_event_equals_maximum_event(scores, q):
    assert sample_covered(scores, q) == (max(scores) <= q)
    assert sample_covered(scores, q) == all(score <= q for score in scores)


@pytest.mark.parametrize("alpha", [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)])
def test_leave_one_domain_deterministic_lemma_on_enumerable_arrays(alpha):
    # K complete domains; calibrating on K-1 domains creates exactly q_{-k}.
    all_domain_collections = product(
        ([[0]], [[1]], [[0, 2]], [[1, 1]], [[0, 1, 2]]), repeat=3
    )
    for domains_tuple in all_domain_collections:
        domains = [list(domain[0]) for domain in domains_tuple]
        coverages = []
        for omitted in range(len(domains)):
            calibration = [
                domain for index, domain in enumerate(domains) if index != omitted
            ]
            q_minus_k = calibrate_primary_scores(calibration, alpha).threshold
            coverage = Fraction(
                sum(score <= q_minus_k for score in domains[omitted]),
                len(domains[omitted]),
            )
            coverages.append(coverage)
        assert sum(coverages, Fraction(0)) / len(domains) >= 1 - alpha


def test_target_data_cannot_leak_into_calibration_threshold():
    calibration = [[[1], [4]], [[2, 3]]]
    result = calibrate_primary(calibration, Fraction(1, 3))
    q = result.threshold
    prediction_set("target-a", ["a", "b"], lambda x, y: len(x) + len(y), q)
    prediction_set("completely-different-target", ["x"], lambda x, y: -999, q)
    assert result.threshold == q
    assert calibrate_primary(calibration, Fraction(1, 3)).threshold == q


def test_primary_and_path_have_separate_apis_metadata_weights_and_results():
    domains = [[[0, 100], [10]], [[20], [30]]]
    primary = calibrate_primary(domains, Fraction(3, 5))
    path = calibrate_path(domains, Fraction(3, 5))
    assert (primary.target_unit, primary.coverage_event) == (
        PRIMARY_TARGET_UNIT,
        PRIMARY_COVERAGE_EVENT,
    )
    assert (path.target_unit, path.coverage_event) == (
        PATH_TARGET_UNIT,
        PATH_COVERAGE_EVENT,
    )
    assert primary.aggregation_within_sample == "maximum"
    assert path.aggregation_within_sample == "none_path_weighting"
    assert primary.threshold == 30
    assert path.threshold == 20
    assert domain_masses(path) == {0: Fraction(1, 3), 1: Fraction(1, 3)}


@pytest.mark.parametrize("domain_count", range(1, 8))
@pytest.mark.parametrize("alpha", [Fraction(1, 10), Fraction(1, 3), Fraction(1, 2)])
def test_single_sample_domains_match_split_conformal_rank(domain_count, alpha):
    scores = list(range(domain_count))
    numerator = (domain_count + 1) * (1 - alpha)
    rank = (numerator.numerator + numerator.denominator - 1) // numerator.denominator
    expected = scores[rank - 1] if rank <= domain_count else math.inf
    actual = calibrate_primary_scores([[score] for score in scores], alpha).threshold
    assert actual == expected


def test_path_is_invariant_to_permutations_at_every_level():
    domains = [[[1, 5], [3]], [[8, 2], [4, 6]]]
    expected = calibrate_path(domains, Fraction(1, 2)).threshold
    transformed = [
        [list(reversed(calls)) for calls in reversed(domain)]
        for domain in reversed(domains)
    ]
    assert calibrate_path(transformed, Fraction(1, 2)).threshold == expected


@pytest.mark.parametrize(
    "bad_domains",
    [[], [[]], [[[]]], [[[1], []]]],
)
def test_malformed_hierarchies_are_rejected(bad_domains):
    with pytest.raises(ValueError):
        calibrate_primary(bad_domains, Fraction(1, 2))


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1, True])
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises((TypeError, ValueError)):
        calibrate_primary_scores([[1]], alpha)


@pytest.mark.parametrize("score", [math.inf, -math.inf, math.nan, True, "1", 1j])
def test_non_real_or_nonfinite_calibration_scores_are_rejected(score):
    with pytest.raises((TypeError, ValueError)):
        calibrate_primary_scores([[score]], Fraction(1, 2))
