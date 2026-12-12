import json
import unittest
from pathlib import Path

import numpy as np

from uncertainty_method.generator import expit
from uncertainty_method.real_model import (
    SYSTEMS,
    assign_parts,
    build_systems,
    hard_calls,
    one_image_per_patient,
    platt_fit,
    run,
    sha256_file,
    table_rows,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "real_model_protocol_v1.json").read_text(encoding="utf-8"))
SCREENING = json.loads((ROOT / "screening_protocol_v2.json").read_text(encoding="utf-8"))


def synthetic_table(seed: int = 3, n_patients: int = 6000) -> dict:
    """Synthetic stand-in for model outputs: a logit with a miscalibrated scale and offset."""
    rng = np.random.default_rng(seed)
    images = rng.integers(1, 6, size=n_patients)
    patient = np.repeat(np.arange(1, n_patients + 1), images)
    n = patient.size
    x = rng.normal(size=n)
    y = rng.binomial(1, expit(2.2 * x - 3.0))
    z = 0.6 * (2.2 * x - 3.0) + 0.9
    parts = assign_parts(patient, PROTOCOL["seed"], PROTOCOL["split"]["shares"])
    return {
        "patient": patient,
        "part": np.array([parts[int(p)] for p in patient]),
        "center": rng.integers(0, 2, size=n),
        "y": y,
        "logit": z,
        "raw_output": expit(z),
    }


class Split(unittest.TestCase):
    def test_patients_do_not_cross_parts(self):
        t = synthetic_table()
        seen = {}
        for p, part in zip(t["patient"], t["part"]):
            self.assertEqual(seen.setdefault(int(p), part), part)

    def test_shares_and_determinism(self):
        ids = np.arange(1, 1001)
        a = assign_parts(ids, 20261212, PROTOCOL["split"]["shares"])
        b = assign_parts(ids[::-1].copy(), 20261212, PROTOCOL["split"]["shares"])
        self.assertEqual(a, b)
        counts = {k: sum(v == k for v in a.values()) for k in ("recalibration", "calibration", "control")}
        self.assertEqual(counts, {"recalibration": 200, "calibration": 200, "control": 600})

    def test_one_image_per_patient(self):
        patient = np.array([5, 5, 5, 2, 9, 9])
        mask = one_image_per_patient(patient, np.random.default_rng(0))
        self.assertEqual(sorted(patient[mask].tolist()), [2, 5, 9])


class Recalibration(unittest.TestCase):
    def test_platt_recovers_coefficients(self):
        rng = np.random.default_rng(11)
        z = rng.normal(size=200000)
        y = rng.binomial(1, expit(-1.5 + 1.7 * z))
        a, b = platt_fit(y, z)
        self.assertAlmostEqual(a, -1.5, delta=0.05)
        self.assertAlmostEqual(b, 1.7, delta=0.05)


class Systems(unittest.TestCase):
    def test_spoiled_systems_keep_hard_results(self):
        systems, _ = build_systems(synthetic_table(), PROTOCOL, float(SCREENING["probability_clip"]))
        sens = float(SCREENING["target_sensitivity"])
        base = hard_calls(systems["base_recalibrated"], sens)
        for name in ("overconfident", "risk_underestimate", "random_score", "raw_output"):
            self.assertTrue(np.array_equal(hard_calls(systems[name], sens), base), name)

    def test_rule_separates_systems_on_synthetic_outputs(self):
        results = run(synthetic_table(), PROTOCOL, SCREENING)
        verdicts = {name: results["primary"][name]["decision_v2"] for name in SYSTEMS}
        self.assertNotEqual(verdicts["base_recalibrated"], "fail")
        for name in ("overconfident", "risk_underestimate", "random_score", "raw_output"):
            self.assertEqual(verdicts[name], "fail", name)
        self.assertTrue(all(v == 0 for v in results["descriptive"]["hard_calls_different_from_base"].values()))
        rows = table_rows(results)
        self.assertEqual({r["analysis"] for r in rows}, {"primary", "one_image_per_patient"})


class ProtocolFile(unittest.TestCase):
    def test_screening_protocol_is_the_named_version(self):
        self.assertEqual(sha256_file(ROOT / "screening_protocol_v2.json"),
                         PROTOCOL["rule"]["screening_protocol_sha256"])

    def test_spoiling_parameters_match_simulation(self):
        self.assertEqual(PROTOCOL["systems_parameters"]["overconfident_logit_factor"], 3.0)
        self.assertEqual(PROTOCOL["systems_parameters"]["risk_underestimate_logit_shift"], -1.0)


if __name__ == "__main__":
    unittest.main()
