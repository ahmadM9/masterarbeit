"""Feature-quality diagnostics for ConvexAdam registration.

Two families of diagnostics:

**Paper-criteria (SSD-era)** — Siebert et al. (IEEE TMI 2025) implicit criteria
for features passed to the convex stage. The convex stage is hardcoded to SSD +
3x3x3 box filter (`src/registration/optimizers/convex_adam.py:67-72`); these
diagnostics predict behaviour there, regardless of the Adam-stage metric choice.

    C1. Locally discriminative -> discriminability_ratio
    C2. Spatially coherent     -> spatial_gradient_magnitude
    C3. Magnitude-consistent   -> magnitude_stats

**LCC-era** — diagnostics aligned with the Adam-stage similarity options in
`src/registration/similarity.py`. They measure the "identity-pose" similarity
(what the Adam loss sees before any displacement is applied).

    identity_ssd              -> mirrors ssd_loss
    identity_cosine_similarity -> cross-image feature alignment
    identity_lcc_windowed     -> bit-matched to lcc_loss (windowed, squared CC)

All functions accept (H, W, D, C) float32 features with background zeroed.
They return plain Python dicts (JSON-serialisable) and do no I/O.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import sobel


# ============================================================================
# Shared helper
# ============================================================================

def foreground_mask(features: np.ndarray) -> np.ndarray:
    """Boolean mask of foreground voxels (any channel nonzero)."""
    return np.any(features != 0, axis=-1)


# ============================================================================
# Paper-criteria (SSD-era)
# ============================================================================

def discriminability_ratio(
    fixed: np.ndarray,
    moving: np.ndarray,
    n_sample: int = 50000,
    seed: int = 42,
) -> dict:
    """C1: inter-voxel variance / intra-pair variance.

    High ratio -> spatially discriminative and fixed/moving agree at matched
    voxels, so the DSV argmin can distinguish correct from incorrect displacements.
    Low ratio  -> features look similar everywhere or fixed/moving disagree at
    matched locations.
    """
    mask = foreground_mask(fixed) & foreground_mask(moving)
    n_fg = int(mask.sum())

    if n_fg == 0:
        return {"foreground_voxels": 0}

    fg_f = fixed[mask]
    fg_m = moving[mask]

    if n_fg > n_sample:
        rng = np.random.RandomState(seed)
        idx = rng.choice(n_fg, n_sample, replace=False)
        fg_f = fg_f[idx]
        fg_m = fg_m[idx]
        n_used = n_sample
    else:
        n_used = n_fg

    mean_features = (fg_f + fg_m) / 2
    inter_voxel_var = float(mean_features.var(axis=0).mean())

    diff = fg_f - fg_m
    intra_pair_var = float((diff ** 2).mean() / 2)

    ratio = inter_voxel_var / (intra_pair_var + 1e-10)

    per_channel_inter = mean_features.var(axis=0)
    per_channel_intra = (diff ** 2).mean(axis=0) / 2
    per_channel_ratio = per_channel_inter / (per_channel_intra + 1e-10)

    return {
        "foreground_voxels": n_fg,
        "n_sampled": n_used,
        "inter_voxel_variance": inter_voxel_var,
        "intra_pair_variance": intra_pair_var,
        "discriminability_ratio": float(ratio),
        "per_channel_ratio": [float(v) for v in per_channel_ratio],
    }


def spatial_gradient_magnitude(
    features: np.ndarray,
    n_channels: int = 3,
) -> dict:
    """C2: mean Sobel gradient magnitude over first n PCA channels.

    Lower gradient -> smoother features -> diffusive regulariser aligned with
    the data term. Higher gradient -> noisier features, regulariser and data
    term conflict.

    First n channels are used because they carry most of the PCA variance;
    averaging all channels is dominated by near-zero trailing ones.
    """
    mask = foreground_mask(features)
    n_fg = int(mask.sum())

    if n_fg == 0:
        return {"foreground_voxels": 0}

    n_use = min(n_channels, features.shape[-1])
    grad_mags = []
    for c in range(n_use):
        ch = features[..., c]
        gx = sobel(ch, axis=0)
        gy = sobel(ch, axis=1)
        gz = sobel(ch, axis=2)
        grad = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
        grad_mags.append(float(grad[mask].mean()))

    return {
        "foreground_voxels": n_fg,
        "n_channels_used": n_use,
        "mean_gradient": float(np.mean(grad_mags)),
        "per_channel_gradient": grad_mags,
    }


def magnitude_stats(features: np.ndarray) -> dict:
    """C3: per-voxel L2-norm CoV + per-channel std spread.

    Low L2-norm CoV -> magnitudes uniform across space -> SSD not dominated by
    a small number of regions.
    Low per-channel-std ratio -> channels contribute roughly equally -> SSD not
    dominated by a few outlier channels.
    """
    mask = foreground_mask(features)
    n_fg = int(mask.sum())

    if n_fg == 0:
        return {"foreground_voxels": 0}

    fg = features[mask]
    l2_norms = np.linalg.norm(fg, axis=-1)
    ch_stds = fg.std(axis=0)

    l2_mean = float(l2_norms.mean())
    l2_std = float(l2_norms.std())
    l2_cov = l2_std / (l2_mean + 1e-10)

    ch_std_min = float(ch_stds.min())
    ch_std_max = float(ch_stds.max())
    ch_std_ratio = ch_std_max / (ch_std_min + 1e-10)

    return {
        "foreground_voxels": n_fg,
        "l2_norm_mean": l2_mean,
        "l2_norm_std": l2_std,
        "l2_norm_cov": float(l2_cov),
        "per_channel_std_mean": float(ch_stds.mean()),
        "per_channel_std_min": ch_std_min,
        "per_channel_std_max": ch_std_max,
        "per_channel_std_ratio": float(ch_std_ratio),
        "per_channel_std": [float(v) for v in ch_stds],
    }


# ============================================================================
# LCC-era (Adam-stage aligned)
# ============================================================================

def identity_ssd(
    fixed: np.ndarray,
    moving: np.ndarray,
    scaling: str = "none",
) -> dict:
    """Identity-pose SSD — mirrors similarity.ssd_loss at zero displacement.

    Per-voxel squared difference averaged over channels (matches `.mean(1)` in
    ssd_loss), optionally scaled. Measured only over the joint foreground.

    Note: low identity SSD by itself is ambiguous — flat/uninformative features
    also produce low SSD. Interpret alongside discriminability_ratio.

    Source: mirrors src/registration/similarity.py:13-37 (ssd_loss).
    """
    mask = foreground_mask(fixed) & foreground_mask(moving)
    n_fg = int(mask.sum())

    if n_fg == 0:
        return {"foreground_voxels": 0}

    fg_f = fixed[mask]
    fg_m = moving[mask]
    sampled_cost = ((fg_f - fg_m) ** 2).mean(axis=-1)

    if scaling == "none":
        pass
    elif scaling == "n_ch":
        sampled_cost = sampled_cost * fixed.shape[-1]
    else:
        sampled_cost = sampled_cost * int(scaling)

    per_channel_ssd = ((fg_f - fg_m) ** 2).mean(axis=0)

    return {
        "foreground_voxels": n_fg,
        "scaling": scaling,
        "identity_ssd": float(sampled_cost.mean()),
        "per_channel_ssd": [float(v) for v in per_channel_ssd],
    }


def identity_cosine_similarity(
    fixed: np.ndarray,
    moving: np.ndarray,
) -> dict:
    """Identity-pose cosine similarity between fixed and moving feature vectors.

    Per-voxel cosine between the fixed and moving feature vectors, averaged
    over joint foreground. 1.0 = perfectly aligned; 0.0 = orthogonal.

    Primarily a difficulty-of-pair signal (how far from aligned at identity),
    not a direct feature-quality property. High cosine also helps LCC-era Adam
    converge faster since the optimisation starts nearer the correlation peak.
    """
    mask = foreground_mask(fixed) & foreground_mask(moving)
    n_fg = int(mask.sum())

    if n_fg == 0:
        return {"foreground_voxels": 0}

    fg_f = fixed[mask]
    fg_m = moving[mask]
    dot = (fg_f * fg_m).sum(axis=-1)
    norm_f = np.linalg.norm(fg_f, axis=-1)
    norm_m = np.linalg.norm(fg_m, axis=-1)
    cos = dot / (norm_f * norm_m + 1e-8)

    return {
        "foreground_voxels": n_fg,
        "cosine_mean": float(cos.mean()),
        "cosine_std": float(cos.std()),
        "cosine_median": float(np.median(cos)),
        "fraction_positive": float((cos > 0).mean()),
        "fraction_above_0.5": float((cos > 0.5).mean()),
    }


def identity_lcc_windowed(
    fixed: np.ndarray,
    moving: np.ndarray,
    window_size: int = 9,
    device: str | None = None,
) -> dict:
    """Identity-pose windowed squared LCC — bit-matched to similarity.lcc_loss.

    Per-channel squared normalised cross-correlation using cubic avg-pool
    windows, then averaged across channels and over the full volume. This is
    the "ceiling" score the Adam-LCC loss sees at zero displacement — higher
    means easier starting point for LCC-based refinement.

    Uses the same formula as the Adam-stage loss (cross^2 / (var_f * var_m),
    no sqrt, 1e-5 guard), so numbers here are directly comparable to what
    Adam sees during optimisation.

    Input: (H, W, D, C) numpy. Internally converts to (1, C, H, W, D) torch
    to reuse the avg_pool3d primitives. Computed over the full volume (not
    foreground-masked) to match the Adam loss which sees the padded volume;
    background (feat=0) regions contribute 0/eps = 0 to the average.

    Source: bit-matched to src/registration/similarity.py:40-83 (lcc_loss).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # (H, W, D, C) -> (1, C, H, W, D)
    fixed_t = torch.from_numpy(np.ascontiguousarray(fixed)).float().permute(3, 0, 1, 2).unsqueeze(0).to(device)
    moving_t = torch.from_numpy(np.ascontiguousarray(moving)).float().permute(3, 0, 1, 2).unsqueeze(0).to(device)

    padding = window_size // 2
    n_ch = fixed_t.shape[1]
    per_channel_cc = []

    with torch.no_grad():
        for c in range(n_ch):
            f = fixed_t[:, c:c + 1]
            m = moving_t[:, c:c + 1]

            f2 = f * f
            m2 = m * m
            fm = f * m

            f_sum = F.avg_pool3d(f, window_size, stride=1, padding=padding)
            m_sum = F.avg_pool3d(m, window_size, stride=1, padding=padding)
            f2_sum = F.avg_pool3d(f2, window_size, stride=1, padding=padding)
            m2_sum = F.avg_pool3d(m2, window_size, stride=1, padding=padding)
            fm_sum = F.avg_pool3d(fm, window_size, stride=1, padding=padding)

            cross = fm_sum - f_sum * m_sum
            f_var = f2_sum - f_sum * f_sum
            m_var = m2_sum - m_sum * m_sum

            cc = cross * cross / (f_var * m_var + 1e-5)
            per_channel_cc.append(float(cc.mean().item()))

    return {
        "window_size": window_size,
        "n_channels": n_ch,
        "identity_lcc2_mean": float(np.mean(per_channel_cc)),
        "per_channel_lcc2": per_channel_cc,
    }
