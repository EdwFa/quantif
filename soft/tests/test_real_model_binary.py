import json
import unittest
from pathlib import Path

import numpy as np

from uncertainty_method.generator import expit
from uncertainty_method.real_model import assign_parts, one_image_per_patient, sha256_file
from uncertainty_method.real_model_binary import SYSTEMS, run, table_rows

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "real_model_protocol_v2.json").read_text(encoding="utf-8"))
RULE = json.loads((ROOT / "uncertainty_article_protocol.json").read_text(encoding="utf-8"))


def synthetic_table(seed: int = 5, n_patients: int = 3000) -> dict:
    """Synthetic stand-in for model outputs at prevalence 0.5 with a miscalibrated scale."""
    rng = np.random.default_rng(seed)
    images = rng.integers(1, 4, size=n_patients)
    patient = np.repeat(np.arange(1, n_patients + 1), images)
    n = patient.size
    parts = assign_parts(patient, PROTOCOL["seed"], PROTOCOL["split"]["shares"])
    table = {
        "patient": patient,
        "part": np.array([parts[int(p)] for p in patient]),
        "center": rng.integers(0, 2, size=n),
        "primary": one_image_per_patient(patient, np.random.default_rng(1)).astype(int),
    }
    x = rng.normal(size=n)
    table["y"] = rng.binomial(1, expit(2.2 * x))
    for i, key in enumerate(PROTOCOL["models"]):
        z = (0.4 + 0.1 * i) * 2.2 * x + 0.3
        table[f"logit_{key}"] = z
        table[f"raw_{key}"] = expit(z)
    return table


class BinaryRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run(synthetic_table(), PROTOCOL, RULE)

    def test_rule_separates_systems_on_synthetic_outputs(self):
        for model, block in self.results["primary"].items():
            verdicts = {name: block["systems"][name]["decision"] for name in SYSTEMS}
            self.assertNotEqual(verdicts["base_recalibrated"], "fail", model)
            for name in ("overconfident", "underconfident", "random_score", "raw_output"):
                self.assertEqual(verdicts[name], "fail", f"{model} {name}")

    def test_spoiled_systems_keep_binary_results(self):
        for block in self.results["primary"].values():
            for name in ("overconfident", "underconfident", "random_score"):
                self.assertEqual(block["systems"][name]["binary_results_different_from_base"], 0)

    def test_primary_set_has_one_image_per_patient(self):
        table = synthetic_table()
        primary = table["primary"].astype(bool)
        self.assertEqual(int(primary.sum()), int(np.unique(table["patient"]).size))
        self.assertEqual(sum(r["n"] for r in self.results["counts"]["primary"]), int(primary.sum()))

    def test_table_covers_both_analyses_and_all_models(self):
        rows = table_rows(self.results)
        self.assertEqual({r["analysis"] for r in rows}, {"primary", "all_images"})
        self.assertEqual({r["model"] for r in rows}, set(PROTOCOL["models"]))


class ProtocolFile(unittest.TestCase):
    def test_rule_protocol_is_the_named_version(self):
        self.assertEqual(sha256_file(ROOT / "uncertainty_article_protocol.json"),
                         PROTOCOL["rule"]["rule_protocol_sha256"])

    def test_spoiling_parameters_match_simulation(self):
        self.assertEqual(PROTOCOL["systems_parameters"]["overconfident_logit_factor"],
                         RULE["scenarios"]["overconfident"]["lambda"])
        self.assertEqual(PROTOCOL["systems_parameters"]["underconfident_logit_factor"],
                         RULE["scenarios"]["underconfident"]["lambda"])
        self.assertEqual(PROTOCOL["rule"]["accuracy_wilson_lower_min"], RULE["supplement"]["quality_accuracy_min"])


if __name__ == "__main__":
    unittest.main()
