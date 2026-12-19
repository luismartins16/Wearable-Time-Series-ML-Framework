"""Effect sizes used by paired and unpaired subject-level tests."""

import numpy as np
from scipy.stats import rankdata


def matched_pairs_rank_biserial(differences) -> float:
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values) & ~np.isclose(values, 0.0)]
    if values.size == 0:
        return 0.0
    ranks = rankdata(np.abs(values), method="average")
    positive = float(ranks[values > 0].sum())
    negative = float(ranks[values < 0].sum())
    total = positive + negative
    return (positive - negative) / total if total else 0.0


def cliffs_delta(first, second) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.size == 0 or second.size == 0:
        return float("nan")
    differences = first[:, None] - second[None, :]
    return float((np.sum(differences > 0) - np.sum(differences < 0)) / differences.size)


def cohens_dz(differences) -> float:
    values = np.asarray(differences, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    standard_deviation = float(values.std(ddof=1))
    return float(values.mean() / standard_deviation) if standard_deviation else 0.0


def kendalls_w(friedman_statistic: float, subject_count: int, group_count: int) -> float:
    denominator = subject_count * (group_count - 1)
    return float(friedman_statistic / denominator) if denominator > 0 else float("nan")


def epsilon_squared(kruskal_statistic: float, sample_count: int, group_count: int) -> float:
    denominator = sample_count - group_count
    if denominator <= 0:
        return float("nan")
    return float(max(0.0, (kruskal_statistic - group_count + 1) / denominator))
