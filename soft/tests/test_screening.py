"""Screening operating point and the four-part report."""

import math
import unittest

import numpy as np

from uncertainty_method.screening import evaluate_screening, hard_call, operating_threshold, screening_report


class ScreeningTests(unittest.TestCase):
    def test_operating_threshold_keeps_target_sensitivity(self):
        y = np.array([1, 1, 1, 1, 1, 0, 0, 0])
        p_hat = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.4, 0.3, 0.05])
        threshold = operating_threshold(y, p_hat, 0.80)
        called = hard_call(p_hat, threshold)
        sensitivity = np.sum((called == 1) & (y == 1)) / np.sum(y == 1)
        self.assertGreaterEqual(sensitivity, 0.80)
        self.assertAlmostEqual(threshold, 0.2)

    def test_missing_positives_leave_the_operating_point_unset(self):
        self.assertTrue(math.isnan(operating_threshold(np.zeros(4, dtype=int), np.linspace(0.1, 0.4, 4))))

    def test_report_has_four_parts(self):
        protocol = {
            "probability_clip": 1e-12,
            "confidence_level": 0.95,
            "min_class_count": 30,
            "min_accepted": 20,
            "min_center_n": 20,
            "selective_percentile": 80,
            "conformal_alpha": 0.1,
            "auc_bootstrap_replicates": 20,
            "screening_passport": {
                "target_sensitivity": 0.90,
                "min_false_negatives": 30,
                "aggregate_outside_delta_u": {
                    "sensitivity_wilson_lower_min": 0.80,
                    "npv_wilson_lower_min": 0.95,
                },
                "delta_u": {
                    "slope_range": [0.75, 1.25],
                    "auc_false_negative_lower_min": 0.60,
                    "closure_risk_upper_max": 0.05,
                    "positive_class_coverage_lower_min": 0.85,
                    "per_center_coverage_lower_min": 0.85,
                },
            },
        }
        rng = np.random.default_rng(1)
        n_cal, n_test = 400, 800
        y_cal = rng.binomial(1, 0.2, n_cal)
        p_cal = np.clip(y_cal * 0.8 + (1 - y_cal) * 0.1 + rng.normal(0, 0.05, n_cal), 0.01, 0.99)
        y = rng.binomial(1, 0.2, n_test)
        p_hat = np.clip(y * 0.8 + (1 - y) * 0.1 + rng.normal(0, 0.05, n_test), 0.01, 0.99)
        data = {
            "y_cal": y_cal,
            "p_cal": p_cal,
            "u_cal": 1.0 - np.abs(2 * p_cal - 1),
            "y": y,
            "p_hat": p_hat,
            "u": 1.0 - np.abs(2 * p_hat - 1),
            "center": np.array([0, 1] * (n_test // 2)),
        }
        report = screening_report(evaluate_screening(data, protocol, rng), system="probe")
        self.assertIn("nomenclature", report)
        self.assertIn("point_estimates", report)
        self.assertIn("interval_estimates", report)
        self.assertIn("uncertainty_quantification", report)
        self.assertEqual(
            [row["id"] for row in report["nomenclature"]],
            list(report["point_estimates"]),
        )
