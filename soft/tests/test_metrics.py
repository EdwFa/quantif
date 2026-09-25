from siieval.metrics import binary_metrics, confusion_counts, multiclass_metrics


def test_binary_counts_and_metrics():
    labels = ["positive", "positive", "negative", "negative"]
    predictions = ["positive", "negative", "negative", "positive"]
    assert confusion_counts(labels, predictions) == (1, 1, 1, 1)
    metrics = binary_metrics(labels, predictions)
    assert metrics["Sensitivity"] == (0.5, 1, 2)
    assert metrics["Specificity"] == (0.5, 1, 2)
    assert metrics["Accuracy"] == (0.5, 2, 4)


def test_multiclass_metrics_are_one_vs_rest():
    result = multiclass_metrics(["a", "b", "c"], ["a", "c", "c"])
    assert "a" in result
    assert result["c"]["Sensitivity"][0] == 1.0
