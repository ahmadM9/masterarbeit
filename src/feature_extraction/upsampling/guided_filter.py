"""Guided filter upsampling for feature volumes.

Implements He et al., "Guided Image Filtering" (ECCV 2010).
The guided filter fits a local linear model q = a*I + b at each voxel,
where I is the original image used as guidance. This preserves edge
structure from the original image while upsampling features.

Two modes:
    - Pure: guided filter on ALL voxels
    - Hybrid: bilinear interior + guided filter at boundaries only
      (boundaries detected via Sobel edge mask)
"""

import numpy as np
from scipy.ndimage import uniform_filter, sobel
from tqdm import tqdm


def guided_filter_3d(guide: np.ndarray, source: np.ndarray,
                     radius: int, epsilon: float) -> np.ndarray:
    """Apply guided filter to a single-channel source using a guide image.

    Local linear model: q_i = a_k * I_i + b_k for pixel i in window w_k

    Args:
        guide: (H, W, D) guidance image (original CT/MR intensity)
        source: (H, W, D) input to be filtered (one feature channel)
        radius: Window radius for local statistics
        epsilon: Regularization parameter

    Returns:
        (H, W, D) filtered output
    """
    size = 2 * radius + 1

    mean_I = uniform_filter(guide, size=size)
    mean_p = uniform_filter(source, size=size)
    mean_Ip = uniform_filter(guide * source, size=size)
    mean_II = uniform_filter(guide * guide, size=size)

    cov_Ip = mean_Ip - mean_I * mean_p
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + epsilon)
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, size=size)
    mean_b = uniform_filter(b, size=size)

    return mean_a * guide + mean_b


def upsample_guided_filter(features: np.ndarray, target_shape: tuple,
                           *, image: np.ndarray,
                           radius: int, epsilon: float) -> np.ndarray:
    """Upsample features using guided filter on all voxels.

    First bilinear-upsamples features to target resolution,
    then applies guided filter using the original image as guide.

    Args:
        features: (H, W, D, C) low-res features
        target_shape: (H_t, W_t, D_t) target resolution
        image: (H_t, W_t, D_t) original image as guidance (REQUIRED)
        radius: Guided filter window radius
        epsilon: Regularization

    Returns:
        (H_t, W_t, D_t, C) guided-filtered features
    """
    from .bilinear import upsample_bilinear

    # First bilinear upsample to target resolution
    upsampled = upsample_bilinear(features, target_shape)
    C = upsampled.shape[-1]

    # Apply guided filter per channel
    result = np.empty_like(upsampled)
    for c in tqdm(range(C), desc="  Guided filter", unit="ch", leave=False):
        result[..., c] = guided_filter_3d(image, upsampled[..., c],
                                          radius=radius, epsilon=epsilon)

    return result


def upsample_blended_guided(features: np.ndarray, target_shape: tuple,
                            *, image: np.ndarray,
                            radius: int, epsilon: float,
                            alpha: float) -> np.ndarray:
    """Blend bilinear and guided filter upsampling.

    output = alpha * bilinear + (1-alpha) * guided_filter

    alpha=0: pure guided filter. alpha=1: pure bilinear.
    Intermediate values preserve bilinear's feature detail while
    adding some edge awareness from the guided filter.

    Args:
        features: (H, W, D, C) low-res features
        target_shape: (H_t, W_t, D_t) target resolution
        image: (H_t, W_t, D_t) original image as guidance (REQUIRED)
        radius: Guided filter window radius
        epsilon: Regularization
        alpha: Blending weight (0=guided, 1=bilinear)

    Returns:
        (H_t, W_t, D_t, C) blended features
    """
    from .bilinear import upsample_bilinear

    bilinear_up = upsample_bilinear(features, target_shape)
    guided_up = upsample_guided_filter(features, target_shape, image=image,
                                       radius=radius, epsilon=epsilon)

    result = alpha * bilinear_up + (1 - alpha) * guided_up
    return result.astype(np.float32)


def upsample_hybrid_guided(features: np.ndarray, target_shape: tuple,
                           *, image: np.ndarray,
                           radius: int, epsilon: float,
                           edge_threshold: float,
                           edge_sharpness: float) -> np.ndarray:
    """Hybrid upsampling: bilinear interior + guided filter at boundaries.

    Detects boundaries via Sobel edge magnitude on the original image.
    Smoothly blends between bilinear (interior) and guided filter (edges).

    Args:
        features: (H, W, D, C) low-res features
        target_shape: (H_t, W_t, D_t) target resolution
        image: (H_t, W_t, D_t) original image (REQUIRED)
        radius: Guided filter window radius
        epsilon: Regularization
        edge_threshold: Sobel magnitude threshold for edge detection
        edge_sharpness: Sigmoid sharpness for blending (higher = sharper transition)

    Returns:
        (H_t, W_t, D_t, C) hybrid-upsampled features
    """
    from .bilinear import upsample_bilinear

    # Bilinear baseline
    bilinear_up = upsample_bilinear(features, target_shape)

    # Guided filter version
    guided_up = upsample_guided_filter(features, target_shape, image=image,
                                       radius=radius, epsilon=epsilon)

    # Compute Sobel edge mask on the guidance image
    edge_mag = np.sqrt(
        sobel(image, axis=0) ** 2
        + sobel(image, axis=1) ** 2
        + sobel(image, axis=2) ** 2
    )

    # Sigmoid blending weight: high at edges, low in interior
    edge_weight = 1.0 / (1.0 + np.exp(-edge_sharpness * (edge_mag - edge_threshold)))
    edge_weight = edge_weight[..., np.newaxis]  # (H, W, D, 1) for broadcasting

    # Blend: interior = bilinear, edges = guided
    result = (1 - edge_weight) * bilinear_up + edge_weight * guided_up

    return result.astype(np.float32)
