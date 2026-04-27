"""MedSAM2 image encoder with FPN multi-scale feature extraction.

Uses Hiera-Tiny backbone + FPN neck. Produces 256-dim features at multiple scales
(via image_encoder directly, NOT forward_image which projects levels 0/1 down
for the mask decoder's skip connections):
    backbone_fpn[0]: 128×128, 256-dim (highest resolution, after scalp=1)
    backbone_fpn[1]: 64×64, 256-dim
    backbone_fpn[2]: 32×32, 256-dim  (lowest resolution)

FPN level is configurable per stage — enables multi-scale registration
(e.g., FPN=2 for convex coarse search, FPN=0 for Adam fine refinement).

Normalization is configurable via YAML (config input.normalization):
    - 'imagenet': per-channel ImageNet mean/std (MedSAM2 training convention)
    - 'uniform': symmetric (x - 0.5) / 0.2 (same as DINO-Reg convention)
    - 'none': no normalization — raw [0, 1] repeated to 3 channels

Source: MedSAM2/sam2/build_sam.py:63-93 (build_sam2)
        MedSAM2/sam2/modeling/sam2_base.py:467-479 (forward_image)
        MedSAM2/sam2/modeling/backbones/image_encoder.py:31-44 (ImageEncoder with scalp)
        MedSAM2/medsam2_infer_3D_CT.py:245-253 (preprocessing)
"""

import sys
from pathlib import Path

import numpy as np
import torch
from skimage.transform import resize

from .base import BaseEncoder

# ImageNet normalization (MedSAM2 training convention, inherited from SAM 2)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class MedSAM2Encoder(BaseEncoder):
    """MedSAM2 encoder with Hiera-Tiny backbone and FPN.

    Input: 2D grayscale slice [0, 1]
    Output: (feat_H, feat_W, 256) features at configured FPN level

    Preprocessing: resize to 512×512, repeat to RGB,
    apply configured normalization.
    """

    def __init__(self, config: dict, device: str = "cuda"):
        super().__init__(config, device)
        self.fpn_level = config["architecture"]["fpn_level"]
        self.input_size = tuple(config["input"]["size"])
        self.norm_mode = config["input"]["normalization"]

    def load_model(self):
        """Load MedSAM2 via build_sam2.

        Source: MedSAM2/sam2/build_sam.py:63-93
        """
        medsam2_repo = Path(__file__).parents[4] / "MedSAM2"
        if str(medsam2_repo) not in sys.path:
            sys.path.insert(0, str(medsam2_repo))

        from sam2.build_sam import build_sam2

        config_file = self.config["sam2_config"]
        checkpoint = self.config["checkpoint"]

        # Hydra's compose() inside build_sam2 flips the root logger to INFO,
        # so subsequent logging.info() calls from sam2 / hydra leak to our
        # console. Silence the root logger for the duration of model load.
        import logging
        root = logging.getLogger()
        prev_level = root.level
        root.setLevel(logging.WARNING)
        try:
            self.model = build_sam2(
                config_file=config_file,
                ckpt_path=checkpoint,
                device=str(self.device),
            )
        finally:
            root.setLevel(prev_level)
        self.model.eval()

    @torch.no_grad()
    def encode_slice(self, slice_2d: np.ndarray) -> np.ndarray:
        """Encode a 2D grayscale slice at the configured FPN level.

        Args:
            slice_2d: (H, W) float32 [0, 1]

        Returns:
            (feat_H, feat_W, 256) float32 features
        """
        h, w = self.input_size

        # Resize to target size
        img_resized = resize(slice_2d, (h, w), order=3,
                             preserve_range=True, anti_aliasing=True).astype(np.float32)

        # Repeat to 3 channels
        img_rgb = np.stack([img_resized] * 3, axis=-1)  # (H, W, 3)

        # Apply normalization based on config
        if self.norm_mode == "imagenet":
            # MedSAM2 training convention (medsam2_infer_3D_CT.py:246-253)
            img_rgb = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        elif self.norm_mode == "uniform":
            # Symmetric normalization (DINO-Reg convention)
            img_rgb = (img_rgb - 0.5) / 0.2
        elif self.norm_mode != "none":
            raise ValueError(
                f"Unknown normalization '{self.norm_mode}' for MedSAM2. "
                f"Available: 'none', 'imagenet', 'uniform'"
            )

        # To tensor: (1, 3, H, W)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

        # Forward through image encoder directly (image_encoder.py:31-44)
        # NOT forward_image() which projects FPN levels 0/1 for mask decoder
        backbone_out = self.model.image_encoder(tensor)

        # Select FPN level (scalp=1 removes highest-res level, leaving 3 levels)
        # backbone_fpn[0] = 128×128, [1] = 64×64, [2] = 32×32 (all 256-dim)
        fpn_features = backbone_out["backbone_fpn"][self.fpn_level]  # (1, 256, H_fpn, W_fpn)

        # To numpy: (feat_H, feat_W, 256)
        features = fpn_features.squeeze(0).permute(1, 2, 0).cpu().float().numpy()

        return features
