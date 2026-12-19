"""Comprehensive deterministic multiclass metrics derived from stored scores."""

from typing import Any, Dict, List, Sequence

import numpy as np

from .errors import EvaluationDataError


def confusion_matrix(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_count: int,
) -> np.ndarray:
    encoded = true_labels.astype(np.int64) * class_count + predicted_labels.astype(np.int64)
    return np.bincount(encoded, minlength=class_count**2).reshape(class_count, class_count)


def _divide(numerator: Any, denominator: Any, zero_division: int):
    numerator_array = np.asarray(numerator, dtype=np.float64)
    denominator_array = np.asarray(denominator, dtype=np.float64)
    output = np.full(
        np.broadcast_shapes(numerator_array.shape, denominator_array.shape),
        float(zero_division),
        dtype=np.float64,
    )
    return np.divide(
        numerator_array,
        denominator_array,
        out=output,
        where=denominator_array != 0,
    )


def _weighted_average(values: np.ndarray, support: np.ndarray) -> float:
    total = float(support.sum())
    return float(np.sum(values * support) / total) if total else 0.0


def _binary_roc_auc(targets: np.ndarray, scores: np.ndarray):
    positives = int(targets.sum())
    negatives = int(targets.size - positives)
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = float(ranks[targets.astype(bool)].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _binary_average_precision(targets: np.ndarray, scores: np.ndarray):
    positives = int(targets.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ordered_targets = targets[order].astype(np.int64)
    ordered_scores = scores[order]
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0
    while start < targets.size:
        end = start + 1
        while end < targets.size and ordered_scores[end] == ordered_scores[start]:
            end += 1
        group = ordered_targets[start:end]
        true_positives += int(group.sum())
        false_positives += int(group.size - group.sum())
        recall = true_positives / positives
        precision = true_positives / (true_positives + false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return float(average_precision)


def calibration_table(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    bin_count: int,
) -> List[Dict[str, Any]]:
    confidence = probabilities.max(axis=1)
    correct = predicted_labels == true_labels
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    rows = []
    for index in range(bin_count):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        mask = (confidence >= lower) & (
            confidence <= upper if index == bin_count - 1 else confidence < upper
        )
        count = int(mask.sum())
        rows.append(
            {
                "bin_index": index,
                "lower_bound": lower,
                "upper_bound": upper,
                "sample_count": count,
                "mean_confidence": float(confidence[mask].mean()) if count else None,
                "empirical_accuracy": float(correct[mask].mean()) if count else None,
                "absolute_calibration_gap": (
                    float(abs(confidence[mask].mean() - correct[mask].mean())) if count else None
                ),
            }
        )
    return rows


def compute_classification_metrics(
    *,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    zero_division: int = 0,
    calibration_bin_count: int = 15,
    top_k_values: Sequence[int] = (2, 3),
) -> Dict[str, Any]:
    """Compute global, per-class, confusion, and calibration outputs."""

    true_labels = np.asarray(true_labels, dtype=np.int64).reshape(-1)
    predicted_labels = np.asarray(predicted_labels, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    class_count = len(class_names)
    sample_count = true_labels.size
    if sample_count == 0:
        raise EvaluationDataError("cannot calculate metrics for zero windows")
    if predicted_labels.shape != true_labels.shape:
        raise EvaluationDataError("true and predicted labels have different shapes")
    if probabilities.shape != (sample_count, class_count):
        raise EvaluationDataError(
            "probabilities must have shape ({}, {})".format(sample_count, class_count)
        )
    if not np.all(np.isfinite(probabilities)):
        raise EvaluationDataError("probabilities contain non-finite values")
    if np.any(true_labels < 0) or np.any(true_labels >= class_count):
        raise EvaluationDataError("true label is outside the configured class range")
    if np.any(predicted_labels < 0) or np.any(predicted_labels >= class_count):
        raise EvaluationDataError("predicted label is outside the configured class range")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1.0e-5, atol=1.0e-7):
        raise EvaluationDataError("probability rows do not sum to one")

    matrix = confusion_matrix(true_labels, predicted_labels, class_count)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted_count = matrix.sum(axis=0).astype(np.float64)
    total = float(matrix.sum())
    true_positive = np.diag(matrix).astype(np.float64)
    false_negative = support - true_positive
    false_positive = predicted_count - true_positive
    true_negative = total - true_positive - false_negative - false_positive
    precision = _divide(true_positive, true_positive + false_positive, zero_division)
    recall = _divide(true_positive, true_positive + false_negative, zero_division)
    specificity = _divide(true_negative, true_negative + false_positive, zero_division)
    negative_predictive_value = _divide(
        true_negative, true_negative + false_negative, zero_division
    )
    f1 = _divide(2.0 * precision * recall, precision + recall, zero_division)
    false_positive_rate = _divide(false_positive, false_positive + true_negative, zero_division)
    false_negative_rate = _divide(false_negative, false_negative + true_positive, zero_division)
    prevalence = _divide(support, total, zero_division)
    one_vs_rest_accuracy = _divide(true_positive + true_negative, total, zero_division)

    per_class = []
    auc_values = []
    average_precision_values = []
    for class_index, class_name in enumerate(class_names):
        binary_targets = (true_labels == class_index).astype(np.int64)
        roc_auc = _binary_roc_auc(binary_targets, probabilities[:, class_index])
        average_precision = _binary_average_precision(binary_targets, probabilities[:, class_index])
        auc_values.append(roc_auc)
        average_precision_values.append(average_precision)
        per_class.append(
            {
                "class_index": class_index,
                "class_name": class_name,
                "support": int(support[class_index]),
                "predicted_count": int(predicted_count[class_index]),
                "true_positive": int(true_positive[class_index]),
                "true_negative": int(true_negative[class_index]),
                "false_positive": int(false_positive[class_index]),
                "false_negative": int(false_negative[class_index]),
                "precision": float(precision[class_index]),
                "recall_sensitivity": float(recall[class_index]),
                "specificity": float(specificity[class_index]),
                "negative_predictive_value": float(negative_predictive_value[class_index]),
                "f1": float(f1[class_index]),
                "false_positive_rate": float(false_positive_rate[class_index]),
                "false_negative_rate": float(false_negative_rate[class_index]),
                "prevalence": float(prevalence[class_index]),
                "one_vs_rest_accuracy": float(one_vs_rest_accuracy[class_index]),
                "roc_auc_ovr": roc_auc,
                "average_precision_ovr": average_precision,
            }
        )

    accuracy = float(true_positive.sum() / total)
    expected_agreement = float(np.dot(support, predicted_count) / (total * total))
    cohen_kappa = (
        (accuracy - expected_agreement) / (1.0 - expected_agreement)
        if expected_agreement != 1.0
        else float(zero_division)
    )
    mcc_numerator = true_positive.sum() * total - np.dot(support, predicted_count)
    mcc_denominator = np.sqrt(
        (total * total - np.dot(predicted_count, predicted_count))
        * (total * total - np.dot(support, support))
    )
    multiclass_mcc = (
        float(mcc_numerator / mcc_denominator) if mcc_denominator > 0 else float(zero_division)
    )
    clipped = np.clip(probabilities, 1.0e-15, 1.0)
    negative_log_likelihood = float(-np.log(clipped[np.arange(sample_count), true_labels]).mean())
    one_hot = np.eye(class_count, dtype=np.float64)[true_labels]
    brier_score = float(np.square(probabilities - one_hot).sum(axis=1).mean())
    confidence = probabilities.max(axis=1)
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    calibration = calibration_table(
        true_labels,
        predicted_labels,
        probabilities,
        calibration_bin_count,
    )
    expected_calibration_error = float(
        sum(
            (row["sample_count"] / sample_count) * (row["absolute_calibration_gap"] or 0.0)
            for row in calibration
        )
    )
    global_metrics = {
        "sample_count": int(sample_count),
        "class_count": int(class_count),
        "accuracy": accuracy,
        "balanced_accuracy": float(recall.mean()),
        "micro_precision": accuracy,
        "micro_recall": accuracy,
        "micro_f1": accuracy,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "macro_specificity": float(specificity.mean()),
        "weighted_precision": _weighted_average(precision, support),
        "weighted_recall": _weighted_average(recall, support),
        "weighted_f1": _weighted_average(f1, support),
        "weighted_specificity": _weighted_average(specificity, support),
        "cohen_kappa": float(cohen_kappa),
        "multiclass_matthews_correlation_coefficient": multiclass_mcc,
        "negative_log_likelihood": negative_log_likelihood,
        "multiclass_brier_score": brier_score,
        "mean_predicted_confidence": float(confidence.mean()),
        "mean_predictive_entropy_nats": float(entropy.mean()),
        "expected_calibration_error": expected_calibration_error,
    }
    ranking = np.argsort(-probabilities, axis=1)
    for requested_k in sorted(set(int(value) for value in top_k_values)):
        if requested_k <= class_count:
            hits = np.any(ranking[:, :requested_k] == true_labels[:, None], axis=1)
            global_metrics["top_{}_accuracy".format(requested_k)] = float(hits.mean())

    valid_auc = [value for value in auc_values if value is not None]
    valid_ap = [value for value in average_precision_values if value is not None]
    global_metrics["macro_roc_auc_ovr"] = float(np.mean(valid_auc)) if valid_auc else None
    global_metrics["macro_average_precision_ovr"] = float(np.mean(valid_ap)) if valid_ap else None
    auc_weight = np.asarray(
        [support[index] for index, value in enumerate(auc_values) if value is not None]
    )
    ap_weight = np.asarray(
        [
            support[index]
            for index, value in enumerate(average_precision_values)
            if value is not None
        ]
    )
    global_metrics["weighted_roc_auc_ovr"] = (
        _weighted_average(np.asarray(valid_auc), auc_weight) if valid_auc else None
    )
    global_metrics["weighted_average_precision_ovr"] = (
        _weighted_average(np.asarray(valid_ap), ap_weight) if valid_ap else None
    )

    return {
        "global": global_metrics,
        "per_class": per_class,
        "confusion_counts": matrix,
        "confusion_true_normalized": _divide(matrix, matrix.sum(axis=1, keepdims=True), 0),
        "confusion_predicted_normalized": _divide(matrix, matrix.sum(axis=0, keepdims=True), 0),
        "calibration": calibration,
    }
