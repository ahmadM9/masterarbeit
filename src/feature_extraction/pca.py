"""Joint PCA for registration feature reduction.

Fits PCA on concatenated foreground voxels from fixed + moving images,
then projects both into the shared PCA space. This aligns features
into a common coordinate system (critical for cross-modal registration).

Uses sklearn with randomized SVD and fixed seed for reproducibility.
DINO-Reg used torch.pca_lowrank (non-reproducible without global seed).

Reference: DINO-Reg Section 2.2 — "We perform PCA on all feature tokens to
(1) reduce feature dimension (2) align the moving and reference image feature
into the same feature space."
"""

import logging
from typing import Tuple

import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

logger = logging.getLogger("extract")


def _sample_from_memmap(flat: np.ndarray, indices: np.ndarray,
                        chunk: int = 100_000, desc: str = "  Sampling") -> np.ndarray:
    """Gather rows from `flat` at `indices`. Sorts indices so reads hit the
    underlying (possibly memmapped) array sequentially — huge speedup on spinning
    disks, small win on SSD. Output row order does not match input index order;
    safe because the caller uses the result only for a PCA fit, which is
    permutation-invariant.
    """
    sorted_indices = np.sort(indices)
    out = np.empty((len(sorted_indices), flat.shape[1]), dtype=flat.dtype)
    for s in tqdm(range(0, len(sorted_indices), chunk),
                  desc=desc, unit="chunk", leave=False):
        e = min(s + chunk, len(sorted_indices))
        out[s:e] = flat[sorted_indices[s:e]]
    return out


def apply_joint_pca(
    features_fixed: np.ndarray,
    features_moving: np.ndarray,
    mask_fixed: np.ndarray,
    mask_moving: np.ndarray,
    n_components: int,
    mask_threshold: float = 0.9,
    solver: str = "randomized",
    random_state: int = 42,
    max_fit_samples: int = 2_000_000,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Fit joint PCA on fixed+moving foreground and project both.

    Args:
        features_fixed: (H, W, D, C) raw features
        features_moving: (H, W, D, C) raw features
        mask_fixed: (H, W, D) binary mask at feature resolution
        mask_moving: (H, W, D) binary mask at feature resolution
        n_components: Number of PCA components
        mask_threshold: Threshold for foreground voxels
        solver: 'randomized' (fast, reproducible with seed) or 'full' (exact)
        random_state: Random seed for reproducibility
        max_fit_samples: Subsample if total foreground exceeds this

    Returns:
        pca_fixed: (H, W, D, n_components) projected features
        pca_moving: (H, W, D, n_components) projected features
        stats: Dict with PCA statistics (explained variance, n_samples, etc.)
    """
    spatial_shape = features_fixed.shape[:3]
    C = features_fixed.shape[3]

    # Resize masks to feature resolution if needed
    if mask_fixed.shape != spatial_shape:
        from skimage.transform import resize
        mask_fixed = (resize(mask_fixed.astype(np.float32), spatial_shape,
                             order=0, preserve_range=True) > mask_threshold).astype(bool)
        mask_moving = (resize(mask_moving.astype(np.float32), spatial_shape,
                              order=0, preserve_range=True) > mask_threshold).astype(bool)
    else:
        mask_fixed = mask_fixed > mask_threshold
        mask_moving = mask_moving > mask_threshold

    # Count foreground voxels (cheap — just mask sums)
    n_fixed = int(mask_fixed.sum())
    n_moving = int(mask_moving.sum())
    n_total = n_fixed + n_moving

    logger.debug(f"  PCA foreground: {n_fixed} fixed + {n_moving} moving = {n_total} voxels")

    # Extract foreground for PCA fitting, with subsampling to limit RAM usage.
    # For high-dim features (e.g., 1024-ch AnyUp), extracting all foreground
    # would require tens of GB. Subsample indices first, then extract only needed voxels.
    rng = np.random.RandomState(random_state)

    if n_total > max_fit_samples:
        # Subsample indices proportionally from each volume
        n_sample_fixed = int(max_fit_samples * n_fixed / n_total)
        n_sample_moving = max_fit_samples - n_sample_fixed

        fixed_fg_indices = np.where(mask_fixed.ravel())[0]
        moving_fg_indices = np.where(mask_moving.ravel())[0]

        fixed_sample = rng.choice(fixed_fg_indices, n_sample_fixed, replace=False)
        moving_sample = rng.choice(moving_fg_indices, n_sample_moving, replace=False)

        logger.info(f"  Sampling PCA fit data: {n_total} → {max_fit_samples} voxels "
                    f"(fixed {n_sample_fixed} + moving {n_sample_moving})")
        fg_fixed = _sample_from_memmap(features_fixed.reshape(-1, C), fixed_sample,
                                       desc="  Sampling fixed")
        fg_moving = _sample_from_memmap(features_moving.reshape(-1, C), moving_sample,
                                        desc="  Sampling moving")
    else:
        fg_fixed = features_fixed[mask_fixed]  # (N_fixed, C)
        fg_moving = features_moving[mask_moving]  # (N_moving, C)

    fit_data = np.concatenate([fg_fixed, fg_moving], axis=0)
    del fg_fixed, fg_moving

    # Fit PCA
    n_components = min(n_components, C, fit_data.shape[0])
    logger.info(f"  Fitting PCA (solver={solver}, {fit_data.shape[0]} samples × {C} dims → {n_components} components)...")
    pca = PCA(n_components=n_components, svd_solver=solver, random_state=random_state)
    pca.fit(fit_data)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    logger.info(
        f"  PCA: {n_components} components, "
        f"{cumulative[-1]*100:.1f}% variance explained "
        f"(top-3: {explained[:3]})"
    )

    # Project full volumes (not just foreground).
    # Use batched transform for memmap inputs to avoid loading entire volume into RAM.
    flat_fixed = features_fixed.reshape(-1, C)
    flat_moving = features_moving.reshape(-1, C)

    def _batched_transform(pca_model, data, batch_size=500_000):
        """Transform in batches to limit RAM usage for memmap/large arrays."""
        n = data.shape[0]
        n_out = pca_model.n_components_
        n_batches = (n + batch_size - 1) // batch_size
        result = np.empty((n, n_out), dtype=np.float32)
        for start in tqdm(range(0, n, batch_size), total=n_batches,
                          desc="  PCA transform", unit="batch", leave=False):
            end = min(start + batch_size, n)
            result[start:end] = pca_model.transform(data[start:end]).astype(np.float32)
        return result

    logger.info("  Projecting fixed volume through PCA...")
    pca_flat_fixed = _batched_transform(pca, flat_fixed)
    logger.info("  Projecting moving volume through PCA...")
    pca_flat_moving = _batched_transform(pca, flat_moving)

    # Zero out background
    bg_fixed = ~mask_fixed.ravel()
    bg_moving = ~mask_moving.ravel()
    pca_flat_fixed[bg_fixed] = 0
    pca_flat_moving[bg_moving] = 0

    # Reshape back to spatial
    pca_fixed = pca_flat_fixed.reshape(*spatial_shape, n_components)
    pca_moving = pca_flat_moving.reshape(*spatial_shape, n_components)

    stats = {
        "n_components": n_components,
        "n_fixed_samples": n_fixed,
        "n_moving_samples": n_moving,
        "n_total_samples": n_total,
        "original_dim": C,
        "solver": solver,
        "random_state": random_state,
        "explained_variance_ratio": explained.tolist(),
        "cumulative_variance": cumulative.tolist(),
        "total_variance_explained": float(cumulative[-1]),
    }

    return pca_fixed, pca_moving, stats
