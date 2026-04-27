"""ConvexAdam two-stage registration optimizer.

Stage 1: Coupled convex discrete optimization (global, avoids local minima)
Stage 2: Adam-based continuous refinement (local, sub-voxel precision)

Convex stage: Ported from DINO-Reg/convex_adam_utils.py (shared by both MIND and DINOv2 paths).
    - correlate(): SSD cost volume construction
    - coupled_convex(): coupled convex optimization with 6 increasing coupling coefficients
    - inverse_consistency(): forward-backward averaging

Adam stage: Unified from two sources:
    - ConvexAdam repo (convex_adam_MIND.py): hardcoded kernel=3 × 3 rounds, lr=1, SSD * 12
    - DINO-Reg repo (convexAdam_3D.py:convex_adam_3d_param): configurable kernel/rounds/lr, multiple metrics
    Our implementation makes ALL parameters configurable to match either behavior.

Adaptations:
    - Per-stage features: convex and Adam stages can use different feature volumes
    - SSD scaling: always * n_ch (dynamic, not hardcoded * 12)
    - All Adam parameters configurable via YAML (iter_smooth_kernel, iter_smooth_rounds, lr, metric, etc.)

References:
    Siebert et al., IEEE TMI 2025, vol. 44, no. 2
    Song et al., MICCAI 2024 (DINO-Reg)
"""

import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.registration.similarity import get_similarity

logger = logging.getLogger("register")


# ==============================================================================
# CONVEX STAGE — ported from DINO-Reg/convex_adam_utils.py
# Identical code used by both MIND baseline and DINOv2 in DINO-Reg.
# ==============================================================================

def correlate(feat_fix, feat_mov, disp_hw, grid_sp, shape, n_ch):
    """Compute SSD cost volume between fixed and moving features.

    Source: DINO-Reg/convex_adam_utils.py:68-89
    """
    H, W, D = int(shape[0]), int(shape[1]), int(shape[2])

    with torch.no_grad():
        mind_unfold = F.unfold(
            F.pad(feat_mov, (disp_hw,) * 6).squeeze(0),
            disp_hw * 2 + 1
        )
        mind_unfold = mind_unfold.view(
            n_ch, -1, (disp_hw * 2 + 1) ** 2, W // grid_sp, D // grid_sp
        )

    ssd = torch.zeros(
        (disp_hw * 2 + 1) ** 3, H // grid_sp, W // grid_sp, D // grid_sp,
        dtype=feat_fix.dtype, device=feat_fix.device
    )
    with torch.no_grad():
        for i in range(disp_hw * 2 + 1):
            mind_sum = (
                feat_fix.permute(1, 2, 0, 3, 4) - mind_unfold[:, i:i + H // grid_sp]
            ).pow(2).sum(0, keepdim=True)
            ssd[i::(disp_hw * 2 + 1)] = F.avg_pool3d(
                F.avg_pool3d(mind_sum.transpose(2, 1), 3, stride=1, padding=1),
                3, stride=1, padding=1
            ).squeeze(1)

        ssd = ssd.view(
            disp_hw * 2 + 1, disp_hw * 2 + 1, disp_hw * 2 + 1,
            H // grid_sp, W // grid_sp, D // grid_sp
        ).transpose(1, 0).reshape(
            (disp_hw * 2 + 1) ** 3, H // grid_sp, W // grid_sp, D // grid_sp
        )
        ssd_argmin = torch.argmin(ssd, 0)

    return ssd, ssd_argmin


def coupled_convex(ssd, ssd_argmin, disp_mesh_t, grid_sp, shape):
    """Solve coupled convex optimization for global regularization.

    Source: DINO-Reg/convex_adam_utils.py:107-125
    """
    H, W, D = int(shape[0]), int(shape[1]), int(shape[2])

    disp_soft = F.avg_pool3d(
        disp_mesh_t.view(3, -1)[:, ssd_argmin.view(-1)].reshape(
            1, 3, H // grid_sp, W // grid_sp, D // grid_sp
        ), 3, padding=1, stride=1
    )

    coeffs = torch.tensor([0.003, 0.01, 0.03, 0.1, 0.3, 1])
    for j in range(6):
        ssd_coupled_argmin = torch.zeros_like(ssd_argmin)
        with torch.no_grad():
            for i in range(H // grid_sp):
                coupled = ssd[:, i, :, :] + coeffs[j] * (
                    disp_mesh_t - disp_soft[:, :, i].view(3, 1, -1)
                ).pow(2).sum(0).view(-1, W // grid_sp, D // grid_sp)
                ssd_coupled_argmin[i] = torch.argmin(coupled, 0)

        disp_soft = F.avg_pool3d(
            disp_mesh_t.view(3, -1)[:, ssd_coupled_argmin.view(-1)].reshape(
                1, 3, H // grid_sp, W // grid_sp, D // grid_sp
            ), 3, padding=1, stride=1
        )

    return disp_soft


def inverse_consistency(disp_field1s, disp_field2s, iter=15):
    """Enforce inverse consistency of forward and backward transforms.

    Source: DINO-Reg/convex_adam_utils.py:128-145
    """
    B, C, H, W, D = disp_field1s.size()
    with torch.no_grad():
        disp_field1i = disp_field1s.clone()
        disp_field2i = disp_field2s.clone()

        identity = F.affine_grid(
            torch.eye(3, 4).unsqueeze(0), (1, 1, H, W, D), align_corners=True
        ).permute(0, 4, 1, 2, 3).to(disp_field1s.device).to(disp_field1s.dtype)

        for i in range(iter):
            disp_field1s = disp_field1i.clone()
            disp_field2s = disp_field2i.clone()

            disp_field1i = 0.5 * (
                disp_field1s - F.grid_sample(
                    disp_field2s,
                    (identity + disp_field1s).permute(0, 2, 3, 4, 1),
                    align_corners=True
                )
            )
            disp_field2i = 0.5 * (
                disp_field2s - F.grid_sample(
                    disp_field1s,
                    (identity + disp_field2s).permute(0, 2, 3, 4, 1),
                    align_corners=True
                )
            )

    return disp_field1i, disp_field2i


# ==============================================================================
# ADAM STAGE — unified from ConvexAdam repo + DINO-Reg repo
#
# ConvexAdam MIND (convex_adam_MIND.py:172-188):
#   - Per-iter smooth: hardcoded kernel=3, 3 rounds (line 175)
#   - SSD: .pow(2).mean(1) * 12 (line 185)
#   - lr: hardcoded 1 (line 167)
#
# DINO-Reg DINOv2 (convexAdam_3D.py:514-568):
#   - Per-iter smooth: configurable kernel/rounds (lines 522-527)
#   - SSD: .pow(2).mean(1) with NO scaling (line 542)
#   - lr: configurable (line 508)
#
# Our implementation: all configurable, SSD always * n_ch.
# ==============================================================================

def adam_refinement(
    features_fix: torch.Tensor,
    features_mov: torch.Tensor,
    disp_init: torch.Tensor,
    config: dict,
    device: torch.device,
) -> torch.Tensor:
    """Adam-based displacement refinement.

    Args:
        features_fix: (1, C, H, W, D) fixed features
        features_mov: (1, C, H, W, D) moving features
        disp_init: (1, 3, H, W, D) initial displacement
        config: Adam config dict with required keys:
            grid_sp, num_iterations, learning_rate, lambda_weight,
            iter_smooth_kernel, iter_smooth_rounds,
            post_smooth_kernel, post_smooth_rounds,
            metric, lcc_window (optional, for LCC)
        device: torch device

    Returns:
        (1, 3, H, W, D) refined displacement
    """
    H, W, D = features_fix.shape[2:]

    # Validate required keys — no silent defaults
    required = ["grid_sp", "num_iterations", "learning_rate", "lambda_weight",
                "iter_smooth_kernel", "iter_smooth_rounds",
                "post_smooth_kernel", "post_smooth_rounds", "metric", "ssd_scaling"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f"Missing required adam config keys: {missing}")

    grid_sp_adam = config["grid_sp"]
    num_iterations = config["num_iterations"]
    lr = config["learning_rate"]
    lambda_weight = config["lambda_weight"]
    iter_smooth_kernel = config["iter_smooth_kernel"]
    iter_smooth_rounds = config["iter_smooth_rounds"]
    post_smooth_kernel = config["post_smooth_kernel"]
    post_smooth_rounds = config["post_smooth_rounds"]
    metric_name = config["metric"]
    ssd_scaling = config["ssd_scaling"]
    lcc_window = config.get("lcc_window", 9)  # Only needed if metric=lcc

    if iter_smooth_kernel % 2 == 0:
        raise ValueError(f"iter_smooth_kernel must be odd, got {iter_smooth_kernel}")

    similarity_fn = get_similarity(metric_name, window_size=lcc_window, ssd_scaling=ssd_scaling)
    iter_smooth_padding = (iter_smooth_kernel - 1) // 2

    # Pool features to Adam grid resolution
    with torch.no_grad():
        patch_features_fix = F.avg_pool3d(features_fix, grid_sp_adam, stride=grid_sp_adam)
        patch_features_mov = F.avg_pool3d(features_mov, grid_sp_adam, stride=grid_sp_adam)

    # Create optimizable displacement grid
    disp_lr = F.interpolate(
        disp_init,
        size=(H // grid_sp_adam, W // grid_sp_adam, D // grid_sp_adam),
        mode="trilinear", align_corners=False
    )

    net = nn.Sequential(
        nn.Conv3d(3, 1, (H // grid_sp_adam, W // grid_sp_adam, D // grid_sp_adam), bias=False)
    )
    net[0].weight.data[:] = disp_lr.float().cpu().data / grid_sp_adam
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    grid0 = F.affine_grid(
        torch.eye(3, 4).unsqueeze(0).to(device),
        (1, 1, H // grid_sp_adam, W // grid_sp_adam, D // grid_sp_adam),
        align_corners=False
    )

    # Adam optimization loop
    for iteration in range(num_iterations):
        optimizer.zero_grad()

        # Per-iteration B-spline smoothing
        # ConvexAdam: kernel=3, 3 rounds (convex_adam_MIND.py:175)
        # DINO-Reg: kernel=7, 5 rounds (convexAdam_3D.py:522-527)
        disp_sample = net[0].weight
        for _ in range(iter_smooth_rounds):
            disp_sample = F.avg_pool3d(
                disp_sample, iter_smooth_kernel, stride=1, padding=iter_smooth_padding
            )
        disp_sample = disp_sample.permute(0, 2, 3, 4, 1)

        # Diffusion regularization
        reg_loss = lambda_weight * (
            ((disp_sample[0, :, 1:, :] - disp_sample[0, :, :-1, :]) ** 2).mean()
            + ((disp_sample[0, 1:, :, :] - disp_sample[0, :-1, :, :]) ** 2).mean()
            + ((disp_sample[0, :, :, 1:] - disp_sample[0, :, :, :-1]) ** 2).mean()
        )

        # Warp moving features
        scale = torch.tensor([
            (H // grid_sp_adam - 1) / 2,
            (W // grid_sp_adam - 1) / 2,
            (D // grid_sp_adam - 1) / 2
        ]).to(device).unsqueeze(0)

        grid_disp = grid0.view(-1, 3).to(device).float() + (
            (disp_sample.view(-1, 3)) / scale
        ).flip(1).float()

        patch_mov_sampled = F.grid_sample(
            patch_features_mov.float(),
            grid_disp.view(
                1, H // grid_sp_adam, W // grid_sp_adam, D // grid_sp_adam, 3
            ).to(device),
            align_corners=False, mode="bilinear"
        )

        # Similarity loss
        loss = similarity_fn(patch_features_fix.float(), patch_mov_sampled)

        (loss + reg_loss).backward()
        optimizer.step()

        if iteration % 20 == 0 or iteration == num_iterations - 1:
            logger.debug(
                f"    Adam iter {iteration:3d}/{num_iterations}: "
                f"loss={loss.item():.4f}, reg={reg_loss.item():.4f}"
            )

    # Upsample to full resolution
    fitted_grid = disp_sample.detach().permute(0, 4, 1, 2, 3)
    disp_hr = F.interpolate(
        fitted_grid * grid_sp_adam,
        size=(H, W, D), mode="trilinear", align_corners=False
    )

    # Post-smoothing (applied ONCE after Adam converges)
    # ConvexAdam paper: iters_smooth ∈ {0,1,2,3} with kernel=3 or 5
    # DINO-Reg: end_smooth_kernel=1 (effectively none)
    if post_smooth_rounds > 0 and post_smooth_kernel > 1:
        post_padding = post_smooth_kernel // 2
        for _ in range(post_smooth_rounds):
            disp_hr = F.avg_pool3d(
                disp_hr, post_smooth_kernel, stride=1, padding=post_padding
            )

    return disp_hr


# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

def run_convex_adam(
    features_fixed_convex: np.ndarray,
    features_moving_convex: np.ndarray,
    features_fixed_adam: np.ndarray,
    features_moving_adam: np.ndarray,
    config: dict,
    device: str = "cuda",
) -> np.ndarray:
    """Run full ConvexAdam: convex relaxation + Adam refinement.

    Convex stage uses features_*_convex, Adam stage uses features_*_adam.
    Both can be the same features (normal case) or different (multi-scale, cross-encoder).

    Args:
        features_fixed_convex: (H, W, D, C) features for convex stage
        features_moving_convex: (H, W, D, C) features for convex stage
        features_fixed_adam: (H, W, D, C) features for Adam stage
        features_moving_adam: (H, W, D, C) features for Adam stage
        config: Registration config with 'convex' and 'adam' sections
        device: torch device string

    Returns:
        (3, H, W, D) displacement field in voxel units
    """
    device = torch.device(device)

    # Validate config
    if "convex" not in config:
        raise ValueError("Missing 'convex' section in registration config")
    if "adam" not in config:
        raise ValueError("Missing 'adam' section in registration config")

    convex_cfg = config["convex"]
    adam_cfg = config["adam"]

    for key in ["grid_sp", "disp_hw", "inverse_consistency"]:
        if key not in convex_cfg:
            raise ValueError(f"Missing required convex config key: {key}")

    H, W, D = features_fixed_convex.shape[:3]
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # Convert to tensors: (H, W, D, C) → (1, C, H, W, D)
    feat_fix_convex = torch.from_numpy(features_fixed_convex).permute(3, 0, 1, 2).unsqueeze(0).to(device).to(dtype)
    feat_mov_convex = torch.from_numpy(features_moving_convex).permute(3, 0, 1, 2).unsqueeze(0).to(device).to(dtype)
    feat_fix_adam = torch.from_numpy(features_fixed_adam).permute(3, 0, 1, 2).unsqueeze(0).to(device).to(dtype)
    feat_mov_adam = torch.from_numpy(features_moving_adam).permute(3, 0, 1, 2).unsqueeze(0).to(device).to(dtype)

    # Convex stage params — hardcoded grid_sp=6, disp_hw=4 in DINO-Reg (line 458-459)
    # but configurable in ConvexAdam paper Table I
    grid_sp = convex_cfg["grid_sp"]
    disp_hw = convex_cfg["disp_hw"]
    use_ic = convex_cfg["inverse_consistency"]

    # === Stage 1: Convex relaxation ===
    t_convex = time.time()

    with torch.no_grad():
        features_fix_smooth = F.avg_pool3d(feat_fix_convex, grid_sp, stride=grid_sp)
        features_mov_smooth = F.avg_pool3d(feat_mov_convex, grid_sp, stride=grid_sp)
        n_ch_convex = features_fix_smooth.shape[1]

    ssd, ssd_argmin = correlate(
        features_fix_smooth, features_mov_smooth, disp_hw, grid_sp, (H, W, D), n_ch_convex
    )

    disp_mesh_t = F.affine_grid(
        disp_hw * torch.eye(3, 4).to(device).to(dtype).unsqueeze(0),
        (1, 1, disp_hw * 2 + 1, disp_hw * 2 + 1, disp_hw * 2 + 1),
        align_corners=True
    ).permute(0, 4, 1, 2, 3).reshape(3, -1, 1)

    disp_soft = coupled_convex(ssd, ssd_argmin, disp_mesh_t, grid_sp, (H, W, D))

    if use_ic:
        scale = torch.tensor(
            [H // grid_sp - 1, W // grid_sp - 1, D // grid_sp - 1]
        ).view(1, 3, 1, 1, 1).to(device).to(dtype) / 2

        ssd_, ssd_argmin_ = correlate(
            features_mov_smooth, features_fix_smooth, disp_hw, grid_sp, (H, W, D), n_ch_convex
        )
        disp_soft_ = coupled_convex(ssd_, ssd_argmin_, disp_mesh_t, grid_sp, (H, W, D))
        disp_ice, _ = inverse_consistency(
            (disp_soft / scale).flip(1), (disp_soft_ / scale).flip(1), iter=15
        )
        disp_hr = F.interpolate(
            disp_ice.flip(1) * scale * grid_sp,
            size=(H, W, D), mode="trilinear", align_corners=False
        )
    else:
        disp_hr = F.interpolate(
            disp_soft * grid_sp,
            size=(H, W, D), mode="trilinear", align_corners=False
        )

    t_convex = time.time() - t_convex
    logger.info(f"  Convex stage: {_fmt(t_convex)}")

    # === Stage 2: Adam refinement ===
    t_adam = time.time()

    disp_hr = adam_refinement(feat_fix_adam, feat_mov_adam, disp_hr, adam_cfg, device)

    t_adam = time.time() - t_adam
    logger.info(f"  Adam stage: {_fmt(t_adam)} ({adam_cfg['num_iterations']} iterations)")

    displacement = disp_hr.squeeze(0).cpu().float().numpy()
    return displacement


def _fmt(seconds):
    s = int(seconds)
    m, s = divmod(s, 60)
    return f"{m:02d}:{s:02d}"
