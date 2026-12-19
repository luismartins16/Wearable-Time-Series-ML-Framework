"""Window-label policies kept independent from window slicing."""

from typing import Any, Dict, Tuple

import numpy as np


class WindowGenerationError(ValueError):
    pass


def python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def label_distribution(labels: np.ndarray) -> Dict[str, int]:
    values, counts = np.unique(np.asarray(labels).reshape(-1), return_counts=True)
    return {str(python_scalar(value)): int(count) for value, count in zip(values, counts)}


def assign_window_label(labels: np.ndarray, policy: str) -> Tuple[Any, float, bool]:
    """Return label, purity and boundary flag.

    NumPy's sorted unique values make majority ties resolve to the smallest
    value, which matches ``torch.mode`` used by the historical training code.
    """

    array = np.asarray(labels).reshape(-1)
    if not array.size:
        raise WindowGenerationError("Cannot label an empty window")
    values, counts = np.unique(array, return_counts=True)
    boundary = len(values) > 1
    majority_index = int(np.argmax(counts))
    purity = float(counts[majority_index] / array.size)
    if policy == "majority":
        label = values[majority_index]
    elif policy == "center":
        label = array[array.size // 2]
        purity = float(np.mean(array == label))
    elif policy == "strict_pure":
        if boundary:
            raise WindowGenerationError("strict_pure policy rejects boundary windows")
        label = values[0]
        purity = 1.0
    else:
        raise WindowGenerationError("Unsupported label policy: {}".format(policy))
    return python_scalar(label), purity, boundary
