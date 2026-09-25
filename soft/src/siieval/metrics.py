"""Diagnostic metrics for binary and one-vs-rest multiclass evaluation."""

from __future__ import annotations

from collections import Counter
from typing import Iterable


def confusion_counts(
    labels: Iterable[str], predictions: Iterable[str], positive: str | None = None
) -> tuple[int, int, int, int]:
    labels = list(labels)
    predictions = list(predictions)
    if len(labels) != len(predictions):
        raise ValueError("Число эталонных меток и прогнозов различается.")
    classes = sorted(set(labels) | set(predictions))
    if len(classes) != 2 and positive is None:
        raise ValueError("Для бинарной метрики нужен positive-класс.")
    positive = positive or classes[-1]
    tp = sum(y == positive and p == positive for y, p in zip(labels, predictions))
    fn = sum(y == positive and p != positive for y, p in zip(labels, predictions))
    fp = sum(y != positive and p == positive for y, p in zip(labels, predictions))
    tn = sum(y != positive and p != positive for y, p in zip(labels, predictions))
    return tp, tn, fp, fn


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def binary_metrics(
    labels: list[str], predictions: list[str], positive: str | None = None
) -> dict[str, tuple[float | None, int, int]]:
    tp, tn, fp, fn = confusion_counts(labels, predictions, positive)
    total = tp + tn + fp + fn
    se = _ratio(tp, tp + fn)
    sp = _ratio(tn, tn + fp)
    fpr = _ratio(fp, fp + tn)
    fnr = _ratio(fn, fn + tp)
    ppv = _ratio(tp, tp + fp)
    npv = _ratio(tn, tn + fn)
    lr_plus = se / fpr if se is not None and fpr else None
    lr_minus = fnr / sp if fnr is not None and sp else None
    dor = lr_plus / lr_minus if lr_plus is not None and lr_minus not in (None, 0) else None
    return {
        "Sensitivity": (se, tp, tp + fn),
        "Specificity": (sp, tn, tn + fp),
        "FPR": (fpr, fp, fp + tn),
        "FNR": (fnr, fn, fn + tp),
        "PPV": (ppv, tp, tp + fp),
        "NPV": (npv, tn, tn + fn),
        "Accuracy": (_ratio(tp + tn, total), tp + tn, total),
        "LR+": (lr_plus, tp, tp + fn),
        "LR-": (lr_minus, fn, fn + tp),
        "DOR": (dor, tp, total),
    }


def multiclass_metrics(
    labels: list[str], predictions: list[str]
) -> dict[str, dict[str, tuple[float | None, int, int]]]:
    classes = sorted(set(labels) | set(predictions))
    return {item: binary_metrics(labels, predictions, item) for item in classes}


def class_counts(labels: Iterable[str]) -> Counter[str]:
    return Counter(labels)
