"""Shared Streamlit configuration and demo-data helpers."""

from __future__ import annotations

from typing import Any

role_metrics = {
    "скрининг": ["Sensitivity", "NPV"],
    "подтверждение": ["Specificity", "PPV"],
    "диагностика": ["Sensitivity", "Specificity"],
    "прогноз": ["AUROC", "Brier", "Calibration-in-the-large", "Calibration slope"],
    "мониторинг": ["Sensitivity", "Specificity"],
    "СППВР": ["Brier", "Calibration-in-the-large", "Calibration slope", "PPV"],
}

base_metric_names = [
    "Sensitivity",
    "Specificity",
    "PPV",
    "NPV",
    "FPR",
    "FNR",
    "Accuracy",
    "AUROC",
    "Brier",
    "Calibration-in-the-large",
    "Calibration slope",
    "PSI",
    "Wasserstein",
    "error_AUROC",
    "error_AUPRC",
    "conformal_coverage",
]

metric_profiles = {
    "Sensitivity": {"threshold": 0.80, "direction": "higher-is-better", "expected": 0.85, "width": 0.05},
    "Specificity": {"threshold": 0.80, "direction": "higher-is-better", "expected": 0.85, "width": 0.05},
    "PPV": {"threshold": 0.70, "direction": "higher-is-better", "expected": 0.75, "width": 0.05},
    "NPV": {"threshold": 0.95, "direction": "higher-is-better", "expected": 0.97, "width": 0.03},
    "FPR": {"threshold": 0.10, "direction": "lower-is-better", "expected": 0.05, "width": 0.03},
    "FNR": {"threshold": 0.10, "direction": "lower-is-better", "expected": 0.05, "width": 0.03},
    "Accuracy": {"threshold": 0.80, "direction": "higher-is-better", "expected": 0.85, "width": 0.05},
    "AUROC": {"threshold": 0.70, "direction": "higher-is-better", "expected": 0.75, "width": 0.05},
    "Brier": {"threshold": 0.15, "direction": "lower-is-better", "expected": 0.10, "width": 0.03},
    "Calibration-in-the-large": {
        "direction": "target-range", "expected": 0.0, "width": 0.05, "target_range": (-0.10, 0.10)
    },
    "Calibration slope": {
        "direction": "target-range", "expected": 1.0, "width": 0.10, "target_range": (0.80, 1.20)
    },
    "PSI": {"threshold": 0.20, "direction": "lower-is-better", "expected": 0.10, "width": 0.05},
    "Wasserstein": {"threshold": 0.20, "direction": "lower-is-better", "expected": 0.10, "width": 0.05},
    "error_AUROC": {"threshold": 0.70, "direction": "higher-is-better", "expected": 0.75, "width": 0.10},
    "error_AUPRC": {"threshold": 0.30, "direction": "higher-is-better", "expected": 0.35, "width": 0.10},
    "conformal_coverage": {"threshold": 0.90, "direction": "higher-is-better", "expected": 0.90, "width": 0.05, "tolerance": 0.03},
}


def build_demo_payload(
    per_class: int = 300,
    multiclass: bool = False,
    classes: list[str] | None = None,
) -> dict[str, Any]:
    cases, ground_truth, predictions, probabilities = [], [], {}, {}
    classes = classes or (["class_a", "class_b", "class_c"] if multiclass else ["positive", "negative"])
    for index in range(per_class * len(classes)):
        case_id = f"demo-{index + 1:04d}"
        label = classes[index // per_class]
        if multiclass:
            error_period = 11 + classes.index(label) * 3
        else:
            error_period = 11 if label == "positive" else 17
        prediction = (
            classes[(classes.index(label) + 1) % len(classes)]
            if index % error_period == 0
            else label
        )
        cases.append({
            "case_id": case_id,
            "patient_id": f"patient-{index + 1:04d}",
            "true_label": label,
            "center": "A" if index % 2 == 0 else "B",
        })
        ground_truth.append({"case_id": case_id, "label": label, "source": "synthetic-consensus"})
        predictions[case_id] = prediction
        if not multiclass:
            probabilities[case_id] = (
                0.65 if prediction == "positive" and prediction != label
                else 0.35 if prediction == "negative" and prediction != label
                else 0.90 if prediction == "positive"
                else 0.10
            )
        else:
            if prediction == label:
                probabilities[case_id] = {
                    class_name: 0.90 if class_name == label else 0.10 / (len(classes) - 1)
                    for class_name in classes
                }
            else:
                probabilities[case_id] = {
                    class_name: (
                        0.60 if class_name == prediction
                        else 0.30 if class_name == label
                        else 0.10 / (len(classes) - 2)
                    )
                    for class_name in classes
                }
    uncertainty_score = {}
    aleatoric_uncertainty = {}
    epistemic_uncertainty = {}
    ood_score = {}
    abstentions = {}
    test_feature = []
    for case in cases:
        record = probabilities.get(case["case_id"])
        confidence = max(record.values()) if isinstance(record, dict) else max(record, 1 - record)
        uncertainty_score[case["case_id"]] = round(1.0 - confidence, 6)
        aleatoric_uncertainty[case["case_id"]] = round(1.0 - confidence, 6)
        epistemic_uncertainty[case["case_id"]] = 0.0
        ood_score[case["case_id"]] = 0.1 if case["center"] == "B" else 0.0
        abstentions[case["case_id"]] = False
        test_feature.append(0.15 + (len(test_feature) % 20) / 100)
    reference_features = {
        "demo_signal": [0.10 + (index % 20) / 100 for index in range(len(cases))]
    }
    test_features = {"demo_signal": test_feature}
    return {
        "cases": cases,
        "ground_truth": ground_truth,
        "evaluation": {
            "model_id": "demo-model",
            "model_version": "1.0",
            "predictions": predictions,
            "probabilities": probabilities,
            "uncertainty": uncertainty_score,
            "aleatoric_uncertainty": aleatoric_uncertainty,
            "epistemic_uncertainty": epistemic_uncertainty,
            "uncertainty_score": uncertainty_score,
            "ood_score": ood_score,
            "abstentions": abstentions,
            "uncertainty_method": "demo-confidence-decomposition",
            "uncertainty_version": "1.0",
            "reference_features": reference_features,
            "test_features": test_features,
            "shift_method": "PSI+Wasserstein-demo",
        },
    }
