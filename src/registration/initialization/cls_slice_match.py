"""CLS-based rigid z-translation initialization.

Implements DINO-Reg's slice-matching rigid registration (Section 2.3):
    1. PCA on concatenated CLS tokens from fixed + moving
    2. Pairwise L2 distance matrix
    3. Top-N closest pairs → mean slice index difference
    4. Convert to displacement field (constant z-shift)

Only works with encoders that produce CLS tokens (DINOv2, DINOv3).
"""

import numpy as np
from sklearn.decomposition import PCA


def cls_slice_match(
    cls_fixed: np.ndarray,
    cls_moving: np.ndarray,
    n_matches: int = 10,
    volume_shape: tuple = None,
    n_pca_components: int = 24,
    random_state: int = 42,
) -> np.ndarray:
    """Compute rigid z-translation from CLS token slice matching.

    Args:
        cls_fixed: (D, C) CLS tokens for fixed volume, one per slice
        cls_moving: (D, C) CLS tokens for moving volume, one per slice
        n_matches: Number of top matching pairs to average
        volume_shape: (H, W, D) — needed to build displacement field
        n_pca_components: PCA components for CLS alignment
        random_state: Random seed for PCA

    Returns:
        (3, H, W, D) displacement field with constant z-shift
    """
    D_fixed = cls_fixed.shape[0]
    D_moving = cls_moving.shape[0]

    # Joint PCA on CLS tokens to align feature spaces
    joint = np.concatenate([cls_fixed, cls_moving], axis=0)
    n_comp = min(n_pca_components, joint.shape[1], joint.shape[0])
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=random_state)
    joint_pca = pca.fit_transform(joint)

    cls_fixed_pca = joint_pca[:D_fixed]
    cls_moving_pca = joint_pca[D_fixed:]

    # Pairwise L2 distance matrix: (D_fixed, D_moving)
    # dist[i, j] = ||cls_fixed[i] - cls_moving[j]||^2
    diff = cls_fixed_pca[:, np.newaxis, :] - cls_moving_pca[np.newaxis, :, :]
    dist_matrix = np.sqrt((diff ** 2).sum(axis=2))

    # Find top-N closest pairs
    flat_indices = np.argsort(dist_matrix.ravel())[:n_matches]
    fixed_indices = flat_indices // D_moving
    moving_indices = flat_indices % D_moving

    # Mean slice index difference (z-translation in slices)
    z_shift = float(np.mean(moving_indices.astype(float) - fixed_indices.astype(float)))

    # Build displacement field: constant z-shift, zero x/y
    if volume_shape is None:
        raise ValueError("volume_shape required to build displacement field")

    H, W, D = volume_shape
    displacement = np.zeros((3, H, W, D), dtype=np.float32)
    displacement[2, :, :, :] = z_shift  # z-axis shift (axis 2 = D dimension)

    return displacement
