"""Multiple-comparison corrections with deterministic ordering."""

import numpy as np


def benjamini_hochberg(p_values):
    values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(values[finite], kind="mergesort")]
    ranked = values[order]
    count = ranked.size
    corrected = ranked * count / np.arange(1, count + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    adjusted[order] = np.clip(corrected, 0.0, 1.0)
    return adjusted


def holm(p_values):
    values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(values[finite], kind="mergesort")]
    ranked = values[order]
    count = ranked.size
    corrected = np.maximum.accumulate((count - np.arange(count)) * ranked)
    adjusted[order] = np.clip(corrected, 0.0, 1.0)
    return adjusted
