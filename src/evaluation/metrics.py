"""Evaluation metrics for medical image registration.

Shared by preprocessing (initial metrics) and registration (post-registration metrics).
The same functions are called with different inputs:
  - Initial: raw fixed/moving landmarks or labels
  - Post-registration: fixed landmarks/labels vs warped moving landmarks/labels

References:
    TRE: DINO-Reg convex_adam_MIND.py:218
    Dice: DINO-Reg utils/img_operations.py:99 (with epsilon smoothing)
    HD95: ConvexAdam convexAdam_hyper_util.py:32 (distance transform, NOT cdist)
    Jacobian: np.gradient approach, no +3 bug from DINO-Reg
"""

import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_tre(kp_fixed: np.ndarray, kp_moving: np.ndarray,
                spacing: np.ndarray) -> np.ndarray:
    """Compute Target Registration Error between corresponding landmarks.

    Args:
        kp_fixed: (N, 3) landmark coordinates in voxel space
        kp_moving: (N, 3) landmark coordinates in voxel space
        spacing: (3,) voxel spacing in mm

    Returns:
        (N,) TRE per landmark in mm
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    return np.linalg.norm((kp_fixed - kp_moving) * spacing, axis=1)


def compute_dice(label_fixed: np.ndarray, label_moving: np.ndarray,
                 labels: list) -> dict:
    """Compute per-label Dice Similarity Coefficient.

    Returns NaN for organs absent in either image (zero voxels in fixed
    OR moving). This is the L2R convention — missing organs should not
    penalize registration accuracy.

    Args:
        label_fixed: Integer label map (H, W, D)
        label_moving: Integer label map (H, W, D)
        labels: List of label values to evaluate (e.g., [1, 2, 3, 4])

    Returns:
        Dict mapping label value to Dice score (NaN if organ absent)
    """
    scores = {}
    for label in labels:
        f = (label_fixed == label)
        m = (label_moving == label)
        f_sum = f.sum()
        m_sum = m.sum()
        if f_sum == 0 or m_sum == 0:
            scores[label] = float("nan")
        else:
            intersection = np.logical_and(f, m).sum()
            scores[label] = float((2.0 * intersection) / (f_sum + m_sum))
    return scores


def compute_hd95(label_fixed: np.ndarray, label_moving: np.ndarray,
                 spacing: np.ndarray, labels: list) -> dict:
    """Compute per-label 95th percentile Hausdorff Distance.

    Uses distance transforms for efficiency (O(n) instead of O(n^2) with cdist).
    HD95 = max(d95(fixed->moving), d95(moving->fixed))

    Based on ConvexAdam convexAdam_hyper_util.py:32 (correct algorithm),
    NOT DINO-Reg's cdist approach which computes wrong metric and has O(n^2) memory.

    Args:
        label_fixed: Integer label map (H, W, D)
        label_moving: Integer label map (H, W, D)
        spacing: (3,) voxel spacing in mm
        labels: List of label values to evaluate

    Returns:
        Dict mapping label value to HD95 in mm
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    scores = {}
    for label in labels:
        f = (label_fixed == label)
        m = (label_moving == label)

        if f.sum() == 0 or m.sum() == 0:
            scores[label] = float("inf")
            continue

        # Distance transform: distance from each voxel to nearest foreground voxel
        # sampling=spacing gives distances in mm
        dt_f = distance_transform_edt(~f, sampling=spacing)
        dt_m = distance_transform_edt(~m, sampling=spacing)

        # Surface voxels: foreground voxels at the boundary (distance == spacing.min() from background)
        # Simplified: use all foreground voxels (standard in L2R evaluation)
        d_m_to_f = dt_f[m]  # For each moving voxel, distance to nearest fixed voxel
        d_f_to_m = dt_m[f]  # For each fixed voxel, distance to nearest moving voxel

        hd95 = max(np.percentile(d_m_to_f, 95), np.percentile(d_f_to_m, 95))
        scores[label] = float(hd95)

    return scores


def compute_jacobian_determinant(disp: np.ndarray) -> np.ndarray:
    """Compute Jacobian determinant of a displacement field.

    Uses central differences via np.gradient on the deformation field (identity + displacement).
    Crops 1 voxel from boundaries (one-sided differences less reliable).

    No +3 bug from DINO-Reg. No hardcoded boundary mode from scipy.ndimage.correlate.

    Args:
        disp: (3, D, H, W) displacement field in voxel units

    Returns:
        (D-2, H-2, W-2) Jacobian determinant values.
        Identity transform -> det(J) = 1 everywhere.
    """
    D, H, W = disp.shape[1:]

    # Build deformation field: phi(x) = x + u(x)
    grid = np.mgrid[0:D, 0:H, 0:W].astype(np.float64)
    deformation = grid + disp.astype(np.float64)

    # Compute spatial gradients: J[axis][component, D, H, W]
    # J[0] = d(deformation) / d(x_0), etc.
    J = np.gradient(deformation, axis=(1, 2, 3))

    # 3x3 determinant via cofactor expansion along first row
    jacdet = (
        J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
        - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
        + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0])
    )

    # Crop 1 voxel from boundaries (one-sided differences used there)
    return jacdet[1:-1, 1:-1, 1:-1]


def compute_jacobian_metrics(disp: np.ndarray) -> dict:
    """Compute deformation quality metrics from displacement field.

    Args:
        disp: (3, D, H, W) displacement field in voxel units

    Returns:
        Dict with:
            pct_neg_jac: Percentage of voxels with det(J) <= 0 (folding)
            sd_log_j: Standard deviation of log(|det(J)|) (regularity)
    """
    jac_det = compute_jacobian_determinant(disp)

    # %negJac: fraction of folding voxels
    pct_neg = float((jac_det <= 0).mean() * 100)

    # sdLogJ: std of log(|det(J)|)
    # Use absolute value so folded regions still contribute via magnitude
    # Identity -> det=1 -> log(1)=0 -> sdLogJ=0
    log_jac = np.log(np.maximum(np.abs(jac_det), 1e-9))
    sd_log_j = float(log_jac.std())

    return {
        "pct_neg_jac": pct_neg,
        "sd_log_j": sd_log_j,
    }
