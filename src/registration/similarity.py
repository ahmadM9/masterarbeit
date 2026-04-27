"""Similarity metrics for registration optimization.

SSD scaling is configurable:
    - 'none': .mean(1) only — matches DINO-Reg. Lambda values from their paper work directly.
    - 'n_ch': .mean(1) * n_channels — lambda meaning is approximately PCA-independent.
    - integer (e.g., 12): .mean(1) * value — matches ConvexAdam MIND baseline exactly.
"""

import torch
import torch.nn.functional as F


def ssd_loss(fixed: torch.Tensor, moving: torch.Tensor,
             scaling: str = "none") -> torch.Tensor:
    """Sum of Squared Differences with configurable scaling.

    Args:
        fixed: (1, C, H, W, D) fixed features
        moving: (1, C, H, W, D) moving features (warped)
        scaling: 'none' | 'n_ch' | integer value
            - 'none': plain channel mean (DINO-Reg convention)
            - 'n_ch': multiply by channel count (sum semantics)
            - integer: multiply by fixed value (e.g., 12 for MIND)

    Returns:
        Scalar loss
    """
    sampled_cost = (moving - fixed).pow(2).mean(1)  # (1, H, W, D)

    if scaling == "none":
        pass
    elif scaling == "n_ch":
        sampled_cost = sampled_cost * fixed.shape[1]
    else:
        sampled_cost = sampled_cost * int(scaling)

    return sampled_cost.mean()


def lcc_loss(fixed: torch.Tensor, moving: torch.Tensor,
             window_size: int = 9) -> torch.Tensor:
    """Local Cross Correlation loss (squared correlation coefficient).

    Uses cross²/(var_f * var_g) formulation from DINO-Reg/utils/losses.py:12-73
    to avoid sqrt and its gradient instability near zero variance.

    Args:
        fixed: (1, C, H, W, D) fixed features
        moving: (1, C, H, W, D) moving features (warped)
        window_size: Cubic window size for local statistics

    Returns:
        Scalar loss (negative squared correlation, for minimization)
    """
    padding = window_size // 2
    total_loss = torch.tensor(0.0, device=fixed.device)
    n_ch = fixed.shape[1]

    for c in range(n_ch):
        f = fixed[:, c:c + 1]
        m = moving[:, c:c + 1]

        # Local sums via conv3d with ones filter (matches DINO-Reg NCC)
        f2 = f * f
        m2 = m * m
        fm = f * m

        f_sum = F.avg_pool3d(f, window_size, stride=1, padding=padding)
        m_sum = F.avg_pool3d(m, window_size, stride=1, padding=padding)
        f2_sum = F.avg_pool3d(f2, window_size, stride=1, padding=padding)
        m2_sum = F.avg_pool3d(m2, window_size, stride=1, padding=padding)
        fm_sum = F.avg_pool3d(fm, window_size, stride=1, padding=padding)

        # Cross-correlation and variances (using avg_pool = sum/win_size)
        cross = fm_sum - f_sum * m_sum
        f_var = f2_sum - f_sum * f_sum
        m_var = m2_sum - m_sum * m_sum

        # Squared correlation coefficient — no sqrt, stable gradients
        cc = cross * cross / (f_var * m_var + 1e-5)
        total_loss = total_loss - cc.mean()

    return total_loss / n_ch


def get_similarity(metric: str, window_size: int = 9, ssd_scaling: str = "none"):
    """Get similarity loss function by name.

    Args:
        metric: 'ssd' or 'lcc'
        window_size: Window size for LCC
        ssd_scaling: SSD scaling mode ('none', 'n_ch', or integer)

    Returns:
        Callable: (fixed, moving) -> scalar loss
    """
    if metric == "ssd":
        return lambda f, m: ssd_loss(f, m, scaling=ssd_scaling)
    elif metric == "lcc":
        return lambda f, m: lcc_loss(f, m, window_size=window_size)
    else:
        raise ValueError(f"Unknown similarity metric: {metric}. Available: ssd, lcc")
