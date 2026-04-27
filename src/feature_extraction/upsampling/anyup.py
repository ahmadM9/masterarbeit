"""AnyUp learned upsampling (Wimmer et al., 2026).

Uses cross-attention between image-derived queries and feature-derived keys/values
to produce high-resolution features guided by the original image structure.

IMPORTANT: AnyUp is designed to run BEFORE PCA (pipeline_order: upsample_first)
because it was trained on high-dimensional features (256-1024 dim), not PCA-reduced.
Running with pca_first is faster but operates on a distribution AnyUp was not trained on.

This module exposes two entry points:

* `upsample_anyup(features, target_shape, image, ...)` — materialises the full
  upsampled feature volume. For pre-PCA features the output is large
  (e.g. 192x160x192x1024 = 24 GB → memmap on disk; threshold 4 GB).

* `fused_anyup_upsample_pca(...)` — fused per-slice upsample + joint PCA
  projection. No memmap. Mathematically equivalent to running `upsample_anyup`
  then `apply_joint_pca`, because AnyUp has no post-attention non-linearity
  (just softmax-weighted values) and PCA projection is linear per voxel.
  The PCA fit samples are drawn from the upsampled distribution using the
  same indices-first scheme as `pca.apply_joint_pca` — so the fit-data
  distribution matches the non-fused path for the same RNG seed.

Source: anyup/anyup/model.py:85 (forward signature)
        anyup/anyup/layers/attention/chunked_attention.py:36-130 (memory chunking)
        anyup/hubconf.py (torch.hub loading)
"""

import os
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

# ImageNet normalization for the guidance image
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


_anyup_model = None  # Cached model instance


def _load_anyup(device: str = "cuda"):
    """Load AnyUp model (cached singleton)."""
    global _anyup_model
    if _anyup_model is not None:
        return _anyup_model

    anyup_repo = Path(__file__).parents[4] / "anyup"
    _anyup_model = torch.hub.load(str(anyup_repo), "anyup_multi_backbone",
                                  source="local", pretrained=True, device=device)
    _anyup_model.eval()
    return _anyup_model


def _anyup_forward_slice(model, features: np.ndarray, image: np.ndarray,
                         z: int, target_shape: tuple, q_chunk_size: int,
                         mean: torch.Tensor, std: torch.Tensor,
                         device: str) -> torch.Tensor:
    """Forward one axial slice through AnyUp, returning a GPU tensor.

    Shared by `upsample_anyup` (materialises full volume) and
    `fused_anyup_upsample_pca` (projects each slice inline).

    Args:
        model: AnyUp model (already on `device`, `.eval()` mode)
        features: (feat_H, feat_W, D, C) raw feature volume
        image: (H_t, W_t, D) guidance image [0, 1]
        z: slice index along depth
        target_shape: (H_t, W_t, D_t) target spatial resolution
        q_chunk_size: AnyUp memory-chunking parameter
        mean, std: ImageNet normalisation tensors on `device`, shape (1, 3, 1, 1)
        device: torch device string

    Returns:
        GPU tensor of shape (H_t, W_t, C), fp32. Caller is responsible for
        moving to CPU / freeing as needed.
    """
    H_t, W_t, _ = target_shape

    # Prepare guidance image: (1, 3, H_t, W_t) ImageNet-normalized
    img_slice = image[:, :, z]  # (H_t, W_t) [0, 1]
    img_rgb = np.stack([img_slice] * 3, axis=0)  # (3, H_t, W_t)
    img_tensor = torch.from_numpy(img_rgb).unsqueeze(0).float().to(device)
    img_tensor = (img_tensor - mean) / std  # ImageNet normalize

    # Prepare features: (1, C, feat_H, feat_W)
    feat_slice = features[:, :, z, :]  # (feat_H, feat_W, C)
    feat_tensor = torch.from_numpy(feat_slice).permute(2, 0, 1).unsqueeze(0).float().to(device)

    # AnyUp forward (model.py:85)
    upsampled = model(
        image=img_tensor,
        features=feat_tensor,
        output_size=(H_t, W_t),
        q_chunk_size=q_chunk_size,
    )  # (1, C, H_t, W_t)

    return upsampled.squeeze(0).permute(1, 2, 0)  # (H_t, W_t, C) on device


def upsample_anyup(features: np.ndarray, target_shape: tuple,
                   *, image: np.ndarray,
                   q_chunk_size: int,
                   device: str = "cuda",
                   tmp_dir: str = None) -> np.ndarray:
    """Upsample features using AnyUp learned upsampling.

    Processes slice-by-slice (AnyUp is a 2D model).
    Each slice: upsamples from (feat_H, feat_W, C) to (H_target, W_target, C)
    using the original image slice as guidance.

    Args:
        features: (feat_H, feat_W, D, C) low-res features
        target_shape: (H_t, W_t, D_t) target resolution
        image: (H_t, W_t, D_t) original image [0, 1] (REQUIRED)
        q_chunk_size: Memory chunking parameter (lower = less VRAM, slower)
        device: torch device

    Returns:
        (H_t, W_t, D_t, C) upsampled features
    """
    model = _load_anyup(device)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

    feat_H, feat_W, D, C = features.shape
    H_t, W_t, D_t = target_shape
    assert D == D_t, f"Depth mismatch: features {D} vs target {D_t}"

    # Decide RAM vs memmap based on output size. pca_first → small (~176 MB for 24-ch),
    # upsample_first → large (~24 GB for 1024-ch). Threshold: 4 GB.
    output_bytes = H_t * W_t * D * C * 4
    MEMMAP_THRESHOLD_BYTES = 4 * 1024**3

    if output_bytes < MEMMAP_THRESHOLD_BYTES:
        result = np.empty((H_t, W_t, D, C), dtype=np.float32)
        tmp_path = None
    else:
        # Write to a real-disk location (NOT /tmp, often RAM-backed tmpfs).
        if tmp_dir is None:
            tmp_dir = str(Path(__file__).parents[3] / "data")
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        tmp_file = tempfile.NamedTemporaryFile(suffix=".dat", delete=False, dir=tmp_dir)
        tmp_path = tmp_file.name
        tmp_file.close()
        result = np.memmap(tmp_path, dtype=np.float32, mode="w+",
                           shape=(H_t, W_t, D, C))
        # POSIX trick: unlink the directory entry immediately. The file persists
        # via the open mmap until `result` is garbage-collected, at which point
        # the kernel frees the inode automatically. Prevents tmp-file accumulation
        # if the process crashes or if the caller forgets to clean up.
        if os.name == "posix":
            os.unlink(tmp_path)

    with torch.no_grad():
        for z in tqdm(range(D), desc="  AnyUp upsampling", unit="slice", leave=False):
            upsampled = _anyup_forward_slice(model, features, image, z,
                                             target_shape, q_chunk_size,
                                             mean, std, device)
            result[:, :, z, :] = upsampled.cpu().numpy()

    # Flush memmap once at the end (no-op for in-RAM np.empty)
    if isinstance(result, np.memmap):
        result.flush()

    return result


# ==============================================================================
# FUSED UPSAMPLE + JOINT PCA (streaming, no memmap)
# ==============================================================================

def fused_anyup_upsample_pca(
    fixed_raw: np.ndarray,
    moving_raw: np.ndarray,
    target_shape: tuple,
    *,
    image_fixed: np.ndarray,
    image_moving: np.ndarray,
    mask_fixed: np.ndarray,
    mask_moving: np.ndarray,
    n_components: int,
    mask_threshold: float,
    solver: str,
    random_state: int,
    q_chunk_size: int,
    max_fit_samples: int = 2_000_000,
    device: str = "cuda",
    logger=None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Fused AnyUp upsample + joint PCA projection, streaming per slice.

    Avoids the ~40 GB raw-dim upsampled memmap that `upsample_anyup` + then
    `apply_joint_pca` would produce. The PCA fit is drawn from the upsampled
    distribution using the same indices-first sampling scheme as
    `pca.apply_joint_pca`, so the fit-data distribution matches the non-fused
    path for the same `random_state`.

    Phase 1: sample 2M target-resolution voxel indices from fixed+moving
    masks, group by slice, run AnyUp on those slices, gather sampled voxels,
    fit joint PCA.

    Phase 2: run AnyUp on every slice again, project through the PCA basis
    inline on GPU, write 24-dim output to RAM arrays.

    Args:
        fixed_raw, moving_raw: (feat_H, feat_W, D, C) raw feature volumes
        target_shape: (H_t, W_t, D_t)
        image_fixed, image_moving: (H_t, W_t, D_t) guidance images [0, 1]
        mask_fixed, mask_moving: (H_t, W_t, D_t) foreground masks at target resolution
        n_components: PCA output dim
        mask_threshold: binarise masks with (> mask_threshold)
        solver: sklearn PCA svd_solver ('randomized' or 'full')
        random_state: seed for sampling and PCA
        q_chunk_size: AnyUp memory-chunking parameter
        max_fit_samples: cap on joint PCA fit samples (default 2M — matches
            apply_joint_pca)
        device: torch device
        logger: optional logger for progress messages

    Returns:
        fixed_out, moving_out: (H_t, W_t, D_t, n_components) fp32 RAM arrays,
            background zeroed
        stats: dict matching apply_joint_pca's return
    """
    model = _load_anyup(device)
    mean_img = IMAGENET_MEAN.to(device)
    std_img = IMAGENET_STD.to(device)

    feat_H, feat_W, D, C = fixed_raw.shape
    H_t, W_t, D_t = target_shape
    assert D == D_t, f"Depth mismatch: features {D} vs target {D_t}"
    assert mask_fixed.shape == target_shape, \
        f"mask_fixed shape {mask_fixed.shape} != target {target_shape}"
    assert mask_moving.shape == target_shape, \
        f"mask_moving shape {mask_moving.shape} != target {target_shape}"

    # Binarise masks at target resolution — same semantics as pca.py:82-83.
    # Preprocessed NPZ masks are already in [0, 1]; threshold 0.9 selects
    # foreground.
    assert float(mask_fixed.max()) <= 1.0, "mask_fixed values exceed 1.0"
    assert float(mask_moving.max()) <= 1.0, "mask_moving values exceed 1.0"
    mask_fixed_bool = mask_fixed > mask_threshold
    mask_moving_bool = mask_moving > mask_threshold

    n_fixed = int(mask_fixed_bool.sum())
    n_moving = int(mask_moving_bool.sum())
    n_total = n_fixed + n_moving

    if logger is not None:
        logger.debug(f"  PCA foreground: {n_fixed} fixed + {n_moving} moving = {n_total} voxels")

    # ------------------------------------------------------------------
    # Phase 0 — plan the PCA-fit samples (indices into flat H_t*W_t*D_t)
    # ------------------------------------------------------------------
    rng = np.random.RandomState(random_state)

    if n_total > max_fit_samples:
        n_sample_fixed = int(max_fit_samples * n_fixed / n_total)
        n_sample_moving = max_fit_samples - n_sample_fixed

        fixed_fg_indices = np.where(mask_fixed_bool.ravel())[0]
        moving_fg_indices = np.where(mask_moving_bool.ravel())[0]
        fixed_sample_idx = rng.choice(fixed_fg_indices, n_sample_fixed, replace=False)
        moving_sample_idx = rng.choice(moving_fg_indices, n_sample_moving, replace=False)

        if logger is not None:
            logger.info(f"  Sampling PCA fit data: {n_total} → {max_fit_samples} voxels "
                        f"(fixed {n_sample_fixed} + moving {n_sample_moving})")
    else:
        fixed_sample_idx = np.where(mask_fixed_bool.ravel())[0]
        moving_sample_idx = np.where(mask_moving_bool.ravel())[0]

    def _group_indices_by_slice(flat_indices: np.ndarray):
        """Convert flat indices (into H_t*W_t*D_t) to {z: (y, x) arrays}."""
        z_coords, yx = np.divmod(flat_indices, H_t * W_t)
        y_coords, x_coords = np.divmod(yx, W_t)
        grouped = {}
        for z_val in np.unique(z_coords):
            sel = z_coords == z_val
            grouped[int(z_val)] = (y_coords[sel], x_coords[sel])
        return grouped

    fixed_groups = _group_indices_by_slice(fixed_sample_idx)
    moving_groups = _group_indices_by_slice(moving_sample_idx)

    # ------------------------------------------------------------------
    # Phase 1 — fit PCA on upsampled samples
    # ------------------------------------------------------------------
    if logger is not None:
        logger.info(f"  Phase 1: fitting PCA on upsampled samples "
                    f"(fixed: {len(fixed_groups)} slices, moving: {len(moving_groups)} slices)")

    fit_chunks = []
    with torch.no_grad():
        for vol_raw, vol_img, groups, name in [
            (fixed_raw, image_fixed, fixed_groups, "fixed"),
            (moving_raw, image_moving, moving_groups, "moving"),
        ]:
            for z in tqdm(sorted(groups.keys()),
                          desc=f"  Phase 1 fit {name}",
                          unit="slice", leave=False):
                y_coords, x_coords = groups[z]
                upsampled = _anyup_forward_slice(model, vol_raw, vol_img, z,
                                                 target_shape, q_chunk_size,
                                                 mean_img, std_img, device)
                # Gather sampled voxels: upsampled[y_coords, x_coords] → (n, C)
                sampled = upsampled[y_coords, x_coords].float().cpu().numpy()
                fit_chunks.append(sampled)
                del upsampled

    fit_data = np.concatenate(fit_chunks, axis=0)
    del fit_chunks

    # Same clamp as pca.py:122
    n_components = min(n_components, C, fit_data.shape[0])

    if logger is not None:
        logger.info(f"  Fitting PCA (solver={solver}, {fit_data.shape[0]} samples × {C} dims "
                    f"→ {n_components} components)...")
    pca = PCA(n_components=n_components, svd_solver=solver, random_state=random_state)
    pca.fit(fit_data)
    del fit_data

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    if logger is not None:
        logger.info(
            f"  PCA: {n_components} components, "
            f"{cumulative[-1]*100:.1f}% variance explained "
            f"(top-3: {explained[:3]})"
        )

    # Push PCA basis to GPU for Phase 2 streaming projection
    W_gpu = torch.from_numpy(pca.components_.T.astype(np.float32)).to(device)  # (C, n_components)
    mu_gpu = torch.from_numpy(pca.mean_.astype(np.float32)).to(device)          # (C,)

    # ------------------------------------------------------------------
    # Phase 2 — stream upsample + project per slice, both volumes
    # ------------------------------------------------------------------
    if logger is not None:
        logger.info("  Phase 2: streaming upsample + project...")

    fixed_out = np.empty((H_t, W_t, D_t, n_components), dtype=np.float32)
    moving_out = np.empty((H_t, W_t, D_t, n_components), dtype=np.float32)

    with torch.no_grad():
        for z in tqdm(range(D_t), desc="  Phase 2 project", unit="slice", leave=False):
            up_f = _anyup_forward_slice(model, fixed_raw, image_fixed, z,
                                        target_shape, q_chunk_size,
                                        mean_img, std_img, device)
            fixed_out[:, :, z, :] = ((up_f - mu_gpu) @ W_gpu).cpu().numpy()
            del up_f

            up_m = _anyup_forward_slice(model, moving_raw, image_moving, z,
                                        target_shape, q_chunk_size,
                                        mean_img, std_img, device)
            moving_out[:, :, z, :] = ((up_m - mu_gpu) @ W_gpu).cpu().numpy()
            del up_m

    # Zero background — same pattern as pca.py:158-161
    fixed_out[~mask_fixed_bool] = 0
    moving_out[~mask_moving_bool] = 0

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

    return fixed_out, moving_out, stats
