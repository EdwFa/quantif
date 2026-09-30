"""Locked-decision and generator checks."""

import inspect
import math
import unittest

import numpy as np

from uncertainty_method.decision import accept_higher, aggregate_local, decide
from uncertainty_method.generator import expit, logit, sample_binary, uncertainty_score
from uncertainty_method.intervals import auc, conformal_quantile, wilson_interval
from uncertainty_method.normal import norm_ppf


def component(name: str, status: str, mandatory: bool = True) -> dict:
    return {"name": name, "mandatory": mandatory, "status": status}


class DecisionTests(unittest.TestCase):
    def test_all_pass(self):
        status, reasons = decide([component("brier", "pass"), component("slope", "pass")], ready=True)
        self.assertEqual(status, "pass")
        self.assertEqual(reasons, [])

    def test_one_fail(self):
        status, reasons = decide([component("brier", "pass"), component("slope", "fail")], ready=True)
        self.assertEqual(status, "fail")
        self.assertIn("fail:slope", reasons)

    def test_one_inconclusive(self):
        status, _ = decide([component("brier", "pass"), component("slope", "inconclusive")], ready=True)
        self.assertEqual(status, "inconclusive")

    def test_unavailable_mandatory_stays_in_the_decision(self):
        status, reasons = decide(
            [component("brier", "pass"), component("conformal", "inconclusive")],
            ready=True,
        )
        self.assertEqual(status, "inconclusive")
        self.assertIn("inconclusive:conformal", reasons)

    def test_proven_fail_dominates_unready_data(self):
        status, reasons = decide([component("brier", "fail")], ready=False)
        self.assertEqual(status, "fail")
        self.assertIn("ready_false", reasons)

    def test_local_fail_is_not_compensated(self):
        self.assertEqual(aggregate_local(["pass", "fail"]), "fail")
        status, _ = decide([component("conformal", aggregate_local(["pass", "fail"]))], ready=True)
        self.assertEqual(status, "fail")

    def test_optional_component_does_not_block(self):
        status, _ = decide(
            [component("brier", "pass"), component("ece", "fail", mandatory=False)],
            ready=True,
        )
        self.assertEqual(status, "pass")


class IntervalTests(unittest.TestCase):
    def test_normal_quantile(self):
        self.assertAlmostEqual(norm_ppf(0.975), 1.95996398454, places=8)

    def test_wilson_degenerate_success(self):
        _, low, high = wilson_interval(1, 1)
        z = norm_ppf(0.975)
        self.assertAlmostEqual(low, 1.0 / (1.0 + z * z), places=8)
        self.assertAlmostEqual(high, 1.0, places=8)

    def test_auc_ties(self):
        estimate = auc(np.array([0, 1, 1]), np.array([0.0, 0.0, 1.0]))
        self.assertAlmostEqual(estimate, 0.75, places=8)

    def test_conformal_order_statistic(self):
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(conformal_quantile(scores, 0.25), 0.4)

    def test_higher_is_better_boundaries(self):
        self.assertEqual(accept_higher(0.86, 0.94, 0.85), "pass")
        self.assertEqual(accept_higher(0.70, 0.84, 0.85), "fail")
        self.assertEqual(accept_higher(0.80, 0.90, 0.85), "inconclusive")


class GeneratorTests(unittest.TestCase):
    def test_score_has_no_label_argument(self):
        self.assertNotIn("y", inspect.signature(uncertainty_score).parameters)

    def test_hard_labels_match_across_temperature(self):
        rng = np.random.default_rng(7)
        probability = expit(1.4 * rng.normal(size=5000))
        labels = {
            lam: expit(lam * logit(probability, 1e-12)) >= 0.5
            for lam in (1.0, 3.0, 0.45)
        }
        self.assertTrue(np.array_equal(labels[1.0], labels[3.0]))
        self.assertTrue(np.array_equal(labels[1.0], labels[0.45]))

    def test_slope_target_is_inverse_temperature(self):
        from uncertainty_method.intervals import calibration_slope

        rng = np.random.default_rng(5)
        y, p_hat, _ = sample_binary(rng, 8000, 1.4, 0.0, 3.0, 1e-12)
        slope, _, _ = calibration_slope(y, p_hat)
        self.assertTrue(math.isfinite(slope))
        self.assertAlmostEqual(slope, 1.0 / 3.0, delta=0.05)

    def test_intercept_target_is_negative_logit_shift(self):
        from uncertainty_method.intervals import calibration_intercept, calibration_slope

        rng = np.random.default_rng(9)
        y, p_hat, _ = sample_binary(rng, 12000, 2.2, 0.0, 1.0, 1e-12, logit_shift=1.0)
        intercept, _, _ = calibration_intercept(y, p_hat)
        slope, _, _ = calibration_slope(y, p_hat)
        self.assertAlmostEqual(slope, 1.0, delta=0.08)
        self.assertAlmostEqual(intercept, -1.0, delta=0.08)


if __name__ == "__main__":
    unittest.main()
