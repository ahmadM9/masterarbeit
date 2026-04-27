"""MIND-SSC handcrafted descriptor for baseline registration.

Computes Modality Independent Neighbourhood Descriptor with Self-Similarity Context
directly from the image. No neural encoder, no PCA, no upsampling needed.
Produces 12-channel features at full image resolution.

Source: convexAdam/src/convexAdam/convex_adam_utils.py:24-68 (MINDSSC function)
Reference: Heinrich et al., MICCAI 2013
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseEncoder


def pdist_squared(x):
    """Pairwise squared distances.

    Source: convexAdam/src/convexAdam/convex_adam_utils.py:15-21
    Input x: (1, D, N) where D=coordinate dims, N=points
    Output: (1, N, N) pairwise squared distance matrix
    """
    xx = (x ** 2).sum(dim=1).unsqueeze(2)  # (1, N, 1)
    yy = xx.permute(0, 2, 1)               # (1, 1, N)
    dist = xx + yy - 2.0 * torch.bmm(x.permute(0, 2, 1), x)  # (1, N, N)
    dist[dist != dist] = 0  # Handle NaN
    dist = torch.clamp(dist, 0.0, float("inf"))
    return dist


def compute_mind_ssc(img: torch.Tensor, radius: int = 1, dilation: int = 2,
                     device: str = "cuda") -> torch.Tensor:
    """Compute MIND-SSC descriptor for a 3D volume.

    Adapted from convexAdam/src/convexAdam/convex_adam_utils.py:24-68.

    Args:
        img: (1, 1, D, H, W) tensor
        radius: MIND patch radius
        dilation: MIND dilation
        device: torch device

    Returns:
        (1, 12, D, H, W) MIND-SSC descriptor
    """
    kernel_size = radius * 2 + 1

    # 6-neighbourhood self-similarity pattern
    six_neighbourhood = torch.Tensor([[0, 1, 1],
                                      [1, 1, 0],
                                      [1, 0, 1],
                                      [1, 1, 2],
                                      [2, 1, 1],
                                      [1, 2, 1]]).long()

    dist = pdist_squared(six_neighbourhood.t().unsqueeze(0)).squeeze(0)
    x, y = torch.meshgrid(torch.arange(6), torch.arange(6), indexing="ij")
    mask = ((x > y).view(-1) & (dist == 2).view(-1))

    idx_shift1 = six_neighbourhood.unsqueeze(1).repeat(1, 6, 1).view(-1, 3)[mask, :]
    idx_shift2 = six_neighbourhood.unsqueeze(0).repeat(6, 1, 1).view(-1, 3)[mask, :]
    mshift1 = torch.zeros(12, 1, 3, 3, 3).to(device)
    mshift1.view(-1)[torch.arange(12) * 27 + idx_shift1[:, 0] * 9 + idx_shift1[:, 1] * 3 + idx_shift1[:, 2]] = 1
    mshift2 = torch.zeros(12, 1, 3, 3, 3).to(device)
    mshift2.view(-1)[torch.arange(12) * 27 + idx_shift2[:, 0] * 9 + idx_shift2[:, 1] * 3 + idx_shift2[:, 2]] = 1

    rpad1 = nn.ReplicationPad3d(dilation)
    rpad2 = nn.ReplicationPad3d(radius)

    # Compute patch-SSD
    ssd = F.avg_pool3d(
        rpad2((F.conv3d(rpad1(img), mshift1, dilation=dilation)
               - F.conv3d(rpad1(img), mshift2, dilation=dilation)) ** 2),
        kernel_size, stride=1
    )

    # MIND equation: normalize and exponentiate
    mind = ssd - torch.min(ssd, 1, keepdim=True)[0]
    mind_var = torch.mean(mind, 1, keepdim=True)
    mind_var = torch.clamp(mind_var, mind_var.mean().item() * 0.001, mind_var.mean().item() * 1000)
    mind /= mind_var
    mind = torch.exp(-mind)

    # Permute to match C++ ordering
    mind = mind[:, torch.Tensor([6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3]).long(), :, :, :]

    return mind


class MINDEncoder(BaseEncoder):
    """MIND-SSC handcrafted descriptor baseline.

    Unlike neural encoders, MIND operates on the full 3D volume directly.
    No slice-by-slice encoding, no PCA, no upsampling.

    encode_slice() is not used — instead, extract_volume() processes the full 3D volume.
    """

    def __init__(self, config: dict, device: str = "cuda"):
        # Override base class defaults for handcrafted encoder
        config.setdefault("architecture", {})
        config["architecture"].setdefault("output_dim", 12)
        config["architecture"].setdefault("feature_resolution", [0, 0])  # Full resolution
        config["architecture"].setdefault("patch_size", 1)
        super().__init__(config, device)
        self.radius = config.get("mind", {}).get("radius", 1)
        self.dilation = config.get("mind", {}).get("dilation", 2)

    def load_model(self):
        """No model to load — MIND is computed directly."""
        pass

    def encode_slice(self, slice_2d: np.ndarray) -> np.ndarray:
        """Not used for MIND — use extract_volume() instead."""
        raise NotImplementedError("MIND operates on full 3D volumes, not individual slices")

    @torch.no_grad()
    def extract_volume(self, volume: np.ndarray) -> np.ndarray:
        """Compute MIND-SSC for a full 3D volume.

        Args:
            volume: (H, W, D) float32 [0, 1]

        Returns:
            (H, W, D, 12) MIND-SSC features at full resolution
        """
        # To tensor: (1, 1, H, W, D)
        tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).float().to(self.device)

        mind = compute_mind_ssc(tensor, radius=self.radius, dilation=self.dilation,
                                device=str(self.device))  # (1, 12, H, W, D)

        # To numpy: (H, W, D, 12)
        features = mind.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()

        return features
