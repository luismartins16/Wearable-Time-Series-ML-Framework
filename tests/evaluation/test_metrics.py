"""Numerical tests for metrics retained for post-hoc analysis."""

import numpy as np
import pytest

from wearable_ml.evaluation import compute_classification_metrics


def test_comprehensive_metrics_and_confusion_are_consistent():
    true_labels = np.asarray([0, 1, 2, 2])
    predicted_labels = np.asarray([0, 1, 1, 2])
    probabilities = np.asarray(
        [
            [0.90, 0.05, 0.05],
            [0.10, 0.80, 0.10],
            [0.10, 0.70, 0.20],
            [0.05, 0.10, 0.85],
        ]
    )
    result = compute_classification_metrics(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        probabilities=probabilities,
        class_names=["a", "b", "c"],
        top_k_values=[2, 3],
    )
    assert result["global"]["accuracy"] == pytest.approx(0.75)
    assert result["global"]["macro_f1"] == pytest.approx((1.0 + 2.0 / 3.0 + 2.0 / 3.0) / 3.0)
    assert result["global"]["weighted_f1"] == pytest.approx(0.75)
    assert result["global"]["top_2_accuracy"] == pytest.approx(1.0)
    assert result["confusion_counts"].tolist() == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 1],
    ]
    assert result["per_class"][2]["support"] == 2
    assert result["per_class"][2]["recall_sensitivity"] == pytest.approx(0.5)
    assert result["global"]["negative_log_likelihood"] > 0.0
    assert result["global"]["expected_calibration_error"] >= 0.0
