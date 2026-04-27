"""Apply displacement fields to volumes, landmarks, and labels.

Displacement convention:
    displacement: (3, H, W, D) in voxel units
    displacement[0] = shift along axis 0 (H), displacement[1] = axis 1 (W), displacement[2] = axis 2 (D)
    Identity = all zeros. Positive values shift toward higher indices.

    This is the pull convention: warped[x] = source[x + displacement[x]]

Labels use order=0 (nearest neighbor) to prevent fractional labels (Bug #2 in scientific-coding.md).
Landmarks use order=1 (bilinear) for sub-voxel accuracy.

Based on DINO-Reg utils/img_operations.py:108-114 (warp_arr) and convex_adam_MIND.py:264-269 (landmark warping).
"""

import numpy as np
from scipy.ndimage import map_coordinates


def warp_volume(volume: np.ndarray, displacement: np.ndarray,
                order: int = 1) -> np.ndarray:
    """Warp a 3D volume using a displacement field.

    Args:
        volume: (H, W, D) volume to warp
        displacement: (3, H, W, D) displacement field in voxel units
        order: Interpolation order (1=bilinear for images, 0=nearest for labels)

    Returns:
        (H, W, D) warped volume
    """
    H, W, D = volume.shape
    grid = np.mgrid[0:H, 0:W, 0:D].astype(np.float64)
    warped = map_coordinates(volume, grid + displacement, order=order, mode="nearest")
    return warped


def warp_labels(labels: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """Warp segmentation labels using nearest-neighbor interpolation.

    Uses order=0 to preserve integer label values (no fractional labels).

    Args:
        labels: (H, W, D) integer label map
        displacement: (3, H, W, D) displacement field

    Returns:
        (H, W, D) warped label map
    """
    return warp_volume(labels, displacement, order=0)


def warp_landmarks(landmarks: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """Warp moving landmarks to fixed space using a pull-convention displacement field.

    The displacement field uses pull convention: warped[x] = source[x + disp[x]],
    meaning disp[x] at each fixed-space location points to the corresponding
    moving-space location. For landmarks (which are points, not dense grids),
    the displacement must be negated: moving_landmark_in_fixed = moving_landmark - disp(moving_landmark).

    Args:
        landmarks: (N, 3) moving landmark coordinates in voxel space
        displacement: (3, H, W, D) displacement field (pull convention)

    Returns:
        (N, 3) warped landmark coordinates in fixed space
    """
    shifts = np.zeros_like(landmarks)
    for dim in range(3):
        shifts[:, dim] = map_coordinates(
            displacement[dim], landmarks.T, order=1, mode="nearest"
        )

    return landmarks - shifts
