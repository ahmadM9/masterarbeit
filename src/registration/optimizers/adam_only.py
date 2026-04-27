"""Adam-only optimizer (no convex stage).

Used for:
    - DINO-Reg reproduction (adam_only + CLS init or identity start)
    - Ablation: testing whether the convex stage matters
    - Any setup where features + initialization come from elsewhere
"""

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.registration.optimizers.convex_adam import adam_refinement

logger = logging.getLogger("register")


def run_adam_only(
    features_fixed_convex: np.ndarray,
    features_moving_convex: np.ndarray,
    features_fixed_adam: np.ndarray,
    features_moving_adam: np.ndarray,
    config: dict,
    device: str = "cuda",
    init_disp: np.ndarray = None,
) -> np.ndarray:
    """Run Adam refinement only (no convex stage).

    Same signature as run_convex_adam for compatibility.
    convex features are ignored — only adam features are used.

    Args:
        features_fixed_convex: Ignored (present for interface compatibility)
        features_moving_convex: Ignored
        features_fixed_adam: (H, W, D, C) features for Adam stage
        features_moving_adam: (H, W, D, C) features for Adam stage
        config: Registration config dict with 'adam' section
        device: torch device string
        init_disp: (3, H, W, D) initial displacement or None for identity

    Returns:
        (3, H, W, D) displacement field in voxel units
    """
    device = torch.device(device)
    if "adam" not in config:
        raise ValueError("Missing 'adam' section in registration config")
    adam_cfg = config["adam"]

    H, W, D = features_fixed_adam.shape[:3]
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # Convert features to tensors
    feat_fix = torch.from_numpy(features_fixed_adam).permute(3, 0, 1, 2).unsqueeze(0).to(device).to(dtype)
    feat_mov = torch.from_numpy(features_moving_adam).permute(3, 0, 1, 2).unsqueeze(0).to(device).to(dtype)

    # Initial displacement
    if init_disp is not None:
        disp_init = torch.from_numpy(init_disp).unsqueeze(0).to(device).to(dtype)
    else:
        # Identity — zero displacement
        disp_init = torch.zeros(1, 3, H, W, D, device=device, dtype=dtype)

    logger.info(f"  Adam-only mode (init={'provided' if init_disp is not None else 'identity'})")

    # Run Adam refinement
    t_adam = time.time()
    disp_hr = adam_refinement(feat_fix, feat_mov, disp_init, adam_cfg, device)
    t_adam = time.time() - t_adam

    s = int(t_adam)
    m, s = divmod(s, 60)
    logger.info(f"  Adam stage: {m:02d}:{s:02d} ({adam_cfg['num_iterations']} iterations)")

    displacement = disp_hr.squeeze(0).cpu().float().numpy()
    return displacement
