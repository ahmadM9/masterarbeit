"""MedSAM image encoder for feature extraction.

Identical architecture to SAM ViT-B but with different weights (fine-tuned
on 1.5M medical image-mask pairs). Key difference: MedSAM bypasses SAM's
preprocess() and feeds [0, 1] normalized images directly to image_encoder.

Source: MedSAM/MedSAM_Inference.py:110-136
        MedSAM/train_one_gpu.py:207-248 (MedSAM class wraps SAM components)
"""

import sys
from pathlib import Path

import numpy as np
import torch
from skimage.transform import resize

from .base import BaseEncoder


class MedSAMEncoder(BaseEncoder):
    """MedSAM encoder (SAM ViT-B fine-tuned on medical data).

    Input: 2D grayscale slice [0, 1]
    Output: (64, 64, 256) features

    Preprocessing: repeat to 3-channel RGB, resize to 1024x1024.
    NO normalization — MedSAM was trained with [0, 1] input bypassing SAM.preprocess().
    """

    def load_model(self):
        """Load MedSAM from checkpoint.

        Uses SAM's sam_model_registry to build the architecture,
        then loads MedSAM weights. (MedSAM_Inference.py:110)
        """
        sam_repo = Path(__file__).parents[4] / "segment-anything"
        if str(sam_repo) not in sys.path:
            sys.path.insert(0, str(sam_repo))

        from segment_anything import sam_model_registry

        checkpoint = self.config["checkpoint"]
        self.model = sam_model_registry["vit_b"](checkpoint=checkpoint)
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def encode_slice(self, slice_2d: np.ndarray) -> np.ndarray:
        """Encode a 2D grayscale slice.

        Args:
            slice_2d: (H, W) float32 [0, 1]

        Returns:
            (64, 64, 256) float32 features
        """
        # Resize to 1024x1024
        img_resized = resize(slice_2d, (1024, 1024), order=3,
                             preserve_range=True, anti_aliasing=True).astype(np.float32)

        # Min-max normalize per slice (MedSAM convention, MedSAM_Inference.py:124-126)
        img_min, img_max = img_resized.min(), img_resized.max()
        if img_max - img_min > 1e-8:
            img_resized = (img_resized - img_min) / (img_max - img_min)

        # Repeat to 3 channels: (3, 1024, 1024)
        img_rgb = np.stack([img_resized, img_resized, img_resized], axis=0)

        # To tensor — values in [0, 1], NO pixel_mean/pixel_std normalization
        tensor = torch.from_numpy(img_rgb).unsqueeze(0).float().to(self.device)

        # Call image_encoder directly (bypass Sam.preprocess)
        features = self.model.image_encoder(tensor)  # (1, 256, 64, 64)

        return features.squeeze(0).permute(1, 2, 0).cpu().numpy()
