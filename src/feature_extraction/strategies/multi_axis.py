"""Multi-axis encoding strategy.

Encodes a 3D volume along multiple axes (z, y, x), then combines features.
Each voxel gets information from up to three orthogonal views, providing
3D context that single-axis encoding lacks.

Novel approach — not from any published repo.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.feature_extraction.encoders.base import BaseEncoder
from src.feature_extraction.strategies.single_axis import extract_single_axis

logger = logging.getLogger("extract")


def extract_multi_axis(
    volume: np.ndarray,
    encoder: BaseEncoder,
    axes: list = None,
    gap: int = 1,
    skip_uniform: bool = True,
    extract_cls: bool = False,
    combination: str = "average",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Encode a 3D volume along multiple axes and combine features.

    Args:
        volume: (H, W, D) float32 [0, 1]
        encoder: Loaded encoder instance
        axes: List of axes to encode along (e.g., ['z', 'y', 'x'])
        gap: Encode every Nth slice per axis
        skip_uniform: Skip uniform-intensity slices
        extract_cls: Whether to extract CLS tokens
        combination: How to combine multi-axis features:
            'average' — element-wise mean (same output dim as single-axis)
            'concatenate' — stack along channel dim (output dim × n_axes)

    Returns:
        features: (feat_H, feat_W, D, C) or (feat_H, feat_W, D, C*n_axes) combined features
        cls_tokens: (D, C) CLS tokens or None (from z-axis only if extracted)
    """
    if axes is None:
        axes = ["z", "y", "x"]

    logger.info(f"  Multi-axis encoding: axes={axes}, combination={combination}")

    # Encode each axis
    axis_features = {}
    cls_tokens = None

    for axis in axes:
        logger.info(f"  Encoding axis={axis}...")
        feat, cls = extract_single_axis(
            volume, encoder,
            axis=axis, gap=gap,
            skip_uniform=skip_uniform,
            extract_cls=(extract_cls and axis == axes[0]),  # CLS only from first axis
        )
        axis_features[axis] = feat  # (feat_H, feat_W, D_axis, C)
        if cls is not None:
            cls_tokens = cls

    # All features need to be on the same spatial grid
    # The z-axis features have shape (feat_H, feat_W, D, C)
    # The y-axis features have shape (feat_H, D_feat, W, C) — different spatial arrangement
    # The x-axis features have shape (D_feat, feat_W, H, C)
    # We need to resample all to a common grid

    # Use z-axis shape as the reference grid
    ref_shape = axis_features[axes[0]].shape  # (feat_H, feat_W, D, C)
    target_spatial = ref_shape[:3]  # (feat_H, feat_W, D)
    C = ref_shape[3]

    resampled = []
    for axis in axes:
        feat = axis_features[axis]

        if axis == "z":
            # Already in correct orientation: (feat_H, feat_W, D, C)
            resampled.append(feat)
        elif axis == "y":
            # Features are indexed as: for each y-slice, we get (feat_across_H, feat_across_D, C)
            # Raw shape from single_axis with axis='y': (feat_H_of_slice, feat_W_of_slice, W, C)
            # where the slice is taken from axis 1 (y), so each 2D slice is (H, D) shaped
            # feat_H_of_slice maps to H-axis, feat_W_of_slice maps to D-axis, W is the slice count
            # We need to permute to (H_feat, W, D_feat, C) then resample to target
            feat_permuted = np.transpose(feat, (0, 2, 1, 3))  # (H_feat, W, D_feat, C)
            feat_resampled = _resample_features(feat_permuted, target_spatial, C)
            resampled.append(feat_resampled)
        elif axis == "x":
            # Each 2D slice is (W, D) shaped, so features are (feat_W, feat_D, H, C)
            # Permute to (H, feat_W, feat_D, C) then resample
            feat_permuted = np.transpose(feat, (2, 0, 1, 3))  # (H, W_feat, D_feat, C)
            feat_resampled = _resample_features(feat_permuted, target_spatial, C)
            resampled.append(feat_resampled)

    # Combine
    if combination == "average":
        combined = np.mean(resampled, axis=0)
        logger.info(f"  Combined (average): {combined.shape}")
    elif combination == "concatenate":
        combined = np.concatenate(resampled, axis=-1)
        logger.info(f"  Combined (concatenate): {combined.shape}")
    else:
        raise ValueError(f"Unknown combination method: {combination}")

    return combined, cls_tokens


def _resample_features(features: np.ndarray, target_shape: tuple,
                       n_channels: int) -> np.ndarray:
    """Resample a feature volume to target spatial shape via trilinear interpolation.

    Args:
        features: (H, W, D, C) features at potentially different spatial resolution
        target_shape: (H_target, W_target, D_target) desired spatial shape
        n_channels: Number of feature channels

    Returns:
        (H_target, W_target, D_target, C) resampled features
    """
    current_shape = features.shape[:3]
    if current_shape == target_shape:
        return features

    # Use torch for trilinear interpolation
    # (H, W, D, C) -> (1, C, H, W, D) for F.interpolate
    tensor = torch.from_numpy(features).permute(3, 0, 1, 2).unsqueeze(0).float()
    resampled = F.interpolate(tensor, size=target_shape, mode="trilinear", align_corners=False)
    return resampled.squeeze(0).permute(1, 2, 3, 0).numpy()
