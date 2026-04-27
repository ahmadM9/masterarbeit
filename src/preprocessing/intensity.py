"""Intensity normalization for CT and MR volumes."""

import numpy as np


def ct_window(volume: np.ndarray, center: float, width: float) -> np.ndarray:
    """Apply CT windowing and normalize to [0, 1].

    Clips HU values to [center - width/2, center + width/2], then scales to [0, 1].

    Args:
        volume: Raw CT volume in Hounsfield Units
        center: Window center (e.g., -600 for lung, 50 for abdomen)
        width: Window width (e.g., 1500 for lung, 400 for abdomen)

    Returns:
        Volume normalized to [0, 1], float32
    """
    lower = center - width / 2
    upper = center + width / 2
    clipped = np.clip(volume, lower, upper)
    normalized = (clipped - lower) / width
    return normalized.astype(np.float32)


def percentile_clip(volume: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Apply percentile clipping on nonzero voxels and normalize to [0, 1].

    Used for MR images where intensity units are arbitrary.
    Percentiles computed on nonzero voxels only (background excluded).

    Args:
        volume: Raw MR volume
        lower: Lower percentile (e.g., 0.5)
        upper: Upper percentile (e.g., 99.5)

    Returns:
        Volume normalized to [0, 1], float32. Background (zero) voxels remain zero.
    """
    nonzero_mask = volume > 0
    if nonzero_mask.sum() == 0:
        return np.zeros_like(volume, dtype=np.float32)

    nonzero_values = volume[nonzero_mask]
    p_lower = np.percentile(nonzero_values, lower)
    p_upper = np.percentile(nonzero_values, upper)

    clipped = np.clip(volume, p_lower, p_upper)
    value_range = p_upper - p_lower
    if value_range < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)

    normalized = (clipped - p_lower) / value_range
    # Preserve background zeros
    normalized[~nonzero_mask] = 0.0
    return normalized.astype(np.float32)


def normalize_volume(volume: np.ndarray, config: dict) -> np.ndarray:
    """Normalize a volume based on config.

    Args:
        volume: Raw volume
        config: Intensity config dict with 'method' and method-specific params
                e.g., {'method': 'ct_window', 'center': -600, 'width': 1500}

    Returns:
        Normalized volume [0, 1], float32
    """
    method = config["method"]
    if method == "ct_window":
        return ct_window(volume, config["center"], config["width"])
    elif method == "percentile":
        return percentile_clip(volume, config["lower"], config["upper"])
    else:
        raise ValueError(f"Unknown intensity normalization method: {method}")
