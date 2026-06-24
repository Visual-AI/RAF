from __future__ import annotations

from typing import Any

import numpy as np


def to_numpy(value: Any, dtype: Any | None = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def flatten_points(value: Any) -> np.ndarray:
    array = to_numpy(value, dtype=np.float32)
    if array.ndim == 3:
        array = array[0]
    return np.ascontiguousarray(array.reshape(-1, 3), dtype=np.float32)


def flatten_array(value: Any, dtype: Any | None = None) -> np.ndarray:
    return to_numpy(value, dtype=dtype).reshape(-1)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))
