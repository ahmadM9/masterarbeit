"""Bilinear (trilinear) upsampling for feature volumes.

Resizes feature maps from encoder resolution to full image resolution.
Applied AFTER PCA (pipeline_order: pca_first) for efficiency.
"""

import numpy as np
import torch
import torch.nn.functional as F


def upsample_bilinear(features: np.ndarray, target_shape: tuple,
                      *, image: np.ndarray = None) -> np.ndarray:
    """Upsample feature volume to target spatial resolution via trilinear interpolation.

    Args:
        features: (H, W, D, C) feature volume at encoder resolution
        target_shape: (H_target, W_target, D_target) full image resolution
        image: Accepted for API consistency with guided/anyup but unused — bilinear
               has no image guidance. Must be passed as kwarg.

    Returns:
        (H_target, W_target, D_target, C) upsampled features
    """
    H, W, D, C = features.shape

    # If already at target resolution, skip
    if (H, W, D) == target_shape:
        return features

    # Convert to torch: (1, C, H, W, D) for F.interpolate
    tensor = torch.from_numpy(features).permute(3, 0, 1, 2).unsqueeze(0).float()

    # Trilinear interpolation
    upsampled = F.interpolate(
        tensor,
        size=target_shape,
        mode="trilinear",
        align_corners=False,
    )

    # Back to numpy: (H_target, W_target, D_target, C)
    result = upsampled.squeeze(0).permute(1, 2, 3, 0).numpy()

    return result
