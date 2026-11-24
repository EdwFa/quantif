import json
import unittest
from pathlib import Path

import numpy as np

from uncertainty_method.generator import expit
from uncertainty_method.screening import make_screening_systems
from uncertainty_method.screening_v2 import (
    calibration_in_the_large,
    evaluate_v2,
    make_systems_v2,
)

ROOT = Path(__file__).resolve().parents[1]
V1 = json.loads((ROOT / "uncertainty_article_protocol.json").read_text(encoding="utf-8"))
V2 = json.loads((ROOT / "screening_protocol_v2.json").read_text(encoding="utf-8"))


class CalibrationInTheLarge(unittest.TestCase):
    def test_recovers_constant_shift(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=40000)
        p = expit(1.5 * x - 1.0)
        y = rng.binomial(1, p)
        a, lo, hi = calibration_in_the_large(y, expit(1.5 * x - 1.0 - 0.8))
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)
        a0, lo0, hi0 = calibration_in_the_large(y, p)
        self.assertLess(lo0, 0.0)
        self.assertGreater(hi0, 0.0)


class SameDrawsAsV1(unittest.TestCase):
    def test_first_three_systems_match_v1(self):
        seed = int(V1["screening_passport"]["seed"])
        ps = V1["screening_passport"]
        v1 = make_screening_systems(np.random.default_rng(seed), V1, n_cal=ps["n_cal"], n_test=ps["n_test"],
                                    intercept=ps["intercept"], centers=ps["centers"])
        v2 = make_systems_v2(np.random.default_rng(seed), V2, np.random.default_rng(seed + 7_000_001))
        for name in ("calibrated", "overconfident", "random_score"):
            for key in ("y_cal", "p_cal", "u_cal", "y", "p_hat", "u", "center"):
                np.testing.assert_array_equal(v1[name][key], v2[name][key], err_msg=f"{name}.{key}")


class DecisionsOnIllustration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed = int(V2["seed_illustration"])
        systems = make_systems_v2(np.random.default_rng(seed), V2, np.random.default_rng(seed + 7_000_001))
        cls.r = {name: evaluate_v2(data, V2, np.random.default_rng(5), auc_replicates=199)
                 for name, data in systems.items()}

    def test_deferral_returns_misses(self):
        r = self.r["calibrated"]
        self.assertLess(r["n_closed"], r["n_negative"])
        self.assertGreater(r["n_miss_returned"], 0)
        self.assertEqual(r["v1"]["n_closed"], r["n_negative"])  # the v1 defect

    def test_risk_underestimate_fails_only_on_citl(self):
        r = self.r["risk_underestimate"]
        self.assertEqual(r["decision_v2"], "fail")
        self.assertEqual(r["reasons_v2"], ["fail:citl"])
        self.assertEqual(r["v1"]["decision"], "pass")

    def test_random_score_fails(self):
        self.assertEqual(self.r["random_score"]["decision_v2"], "fail")

    def test_quality_layer_identical_for_rescaled_systems(self):
        ref = self.r["calibrated"]["quality"]
        for name in ("overconfident", "risk_underestimate"):
            for a, b in zip(ref, self.r[name]["quality"]):
                self.assertEqual(a["estimate"], b["estimate"])


if __name__ == "__main__":
    unittest.main()
