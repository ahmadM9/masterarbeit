"""Single-axis slice-by-slice encoding strategy.

Encodes a 3D volume by processing 2D slices along a chosen axis,
with optional gap (skip slices and interpolate in feature space).

Based on DINO-Reg's encode_3D_gap_view() in distill_utils.py:338-403.
"""

import logging
from typing import Optional, Tuple

import numpy as np
from tqdm import tqdm

from src.feature_extraction.encoders.base import BaseEncoder

logger = logging.getLogger("extract")


def extract_single_axis(
    volume: np.ndarray,
    encoder: BaseEncoder,
    axis: str = "z",
    gap: int = 1,
    skip_uniform: bool = True,
    extract_cls: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Encode a 3D volume slice-by-slice along a single axis.

    Args:
        volume: (H, W, D) float32 [0, 1] — preprocessed volume
        encoder: Loaded encoder instance
        axis: Slice axis ('z', 'y', 'x')
        gap: Encode every Nth slice, interpolate the rest. 1 = encode all.
        skip_uniform: Skip slices with uniform intensity (zero features)
        extract_cls: Whether to extract CLS tokens alongside patch features

    Returns:
        features: (feat_H, feat_W, D_axis, C) raw features at encoder resolution
        cls_tokens: (D_axis, C_cls) CLS tokens or None if extract_cls=False
    """
    # Determine slice axis
    axis_map = {"z": 2, "y": 1, "x": 0}
    ax_idx = axis_map[axis]
    n_slices = volume.shape[ax_idx]

    feat_h, feat_w = encoder.feature_resolution
    output_dim = encoder.output_dim

    # Pre-allocate feature array
    features = np.zeros((feat_h, feat_w, n_slices, output_dim), dtype=np.float32)
    cls_tokens = None
    if extract_cls and encoder.has_cls:
        cls_tokens = np.zeros((n_slices, output_dim), dtype=np.float32)

    # Determine which slices to encode
    # Always include first and last, with gap spacing in between
    if gap <= 1:
        encoding_indices = list(range(n_slices))
    else:
        encoding_indices = list(range(0, n_slices - 1, gap))
        if encoding_indices[-1] != n_slices - 1:
            encoding_indices.append(n_slices - 1)

    n_skipped = 0
    encoded_features = {}  # slice_idx -> features for interpolation

    # Encode selected slices
    show_progress = not logger.isEnabledFor(logging.DEBUG)
    pbar = tqdm(encoding_indices, desc="  Encoding slices", unit="slice",
                leave=False, disable=not show_progress)

    for slice_idx in pbar:
        # Extract 2D slice along the chosen axis
        slicing = [slice(None)] * 3
        slicing[ax_idx] = slice_idx
        slice_2d = volume[tuple(slicing)]  # (H, W) for z-axis, etc.

        # Check for uniform slice
        if skip_uniform and encoder.is_uniform_slice(slice_2d):
            logger.debug(f"  Slice {slice_idx}: SKIPPED (uniform, std={slice_2d.std():.4f})")
            n_skipped += 1
            encoded_features[slice_idx] = np.zeros((feat_h, feat_w, output_dim), dtype=np.float32)
            features[:, :, slice_idx, :] = 0
            continue

        # Encode
        if extract_cls and encoder.has_cls:
            feat, cls = encoder.encode_slice_with_cls(slice_2d)
            if cls is not None:
                cls_tokens[slice_idx] = cls
        else:
            feat = encoder.encode_slice(slice_2d)

        features[:, :, slice_idx, :] = feat
        encoded_features[slice_idx] = feat

        logger.debug(
            f"  Slice {slice_idx}: shape={feat.shape}, "
            f"norm={np.linalg.norm(feat):.1f}, "
            f"range=[{feat.min():.2f}, {feat.max():.2f}]"
        )

    # Interpolate skipped slices (gap > 1)
    if gap > 1:
        n_interpolated = _interpolate_gaps(features, encoding_indices, n_slices, cls_tokens)
        logger.debug(f"  Interpolated {n_interpolated} gap slices")

    logger.info(
        f"  Encoded {len(encoding_indices)} slices "
        f"({n_skipped} skipped, {n_slices - len(encoding_indices)} interpolated) "
        f"→ ({feat_h}, {feat_w}, {n_slices}, {output_dim})"
    )

    return features, cls_tokens


def _interpolate_gaps(
    features: np.ndarray,
    encoding_indices: list,
    n_slices: int,
    cls_tokens: Optional[np.ndarray] = None,
) -> int:
    """Fill in features for gap slices via linear interpolation.

    Modifies features (and cls_tokens) in-place.
    Based on DINO-Reg distill_utils.py:386-397.

    Returns:
        Number of slices interpolated
    """
    n_interpolated = 0

    for i in range(len(encoding_indices) - 1):
        start_idx = encoding_indices[i]
        end_idx = encoding_indices[i + 1]
        gap_size = end_idx - start_idx

        if gap_size <= 1:
            continue

        feat_start = features[:, :, start_idx, :]
        feat_end = features[:, :, end_idx, :]

        for j in range(1, gap_size):
            # Linear blend: weight increases from start to end
            alpha = j / gap_size
            features[:, :, start_idx + j, :] = (1 - alpha) * feat_start + alpha * feat_end
            n_interpolated += 1

            # Interpolate CLS tokens too
            if cls_tokens is not None:
                cls_start = cls_tokens[start_idx]
                cls_end = cls_tokens[end_idx]
                cls_tokens[start_idx + j] = (1 - alpha) * cls_start + alpha * cls_end

    return n_interpolated
