"""Numerical tests for correction and effect-size helpers."""

import numpy as np
import pytest

from wearable_ml.statistics.corrections import benjamini_hochberg, holm
from wearable_ml.statistics.effect_sizes import cliffs_delta, matched_pairs_rank_biserial


def test_multiple_testing_corrections_are_monotone_in_rank_order():
    p_values = np.asarray([0.01, 0.04, 0.03])
    bh = benjamini_hochberg(p_values)
    corrected_holm = holm(p_values)
    assert bh.tolist() == pytest.approx([0.03, 0.04, 0.04])
    assert corrected_holm.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_effect_sizes_preserve_direction():
    assert cliffs_delta([3, 4, 5], [0, 1, 2]) == pytest.approx(1.0)
    assert matched_pairs_rank_biserial([1, 2, 3]) == pytest.approx(1.0)
    assert matched_pairs_rank_biserial([-1, -2, -3]) == pytest.approx(-1.0)
