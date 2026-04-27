"""SAM ViT-B image encoder for feature extraction.

Extracts 256-dim features at 64x64 spatial resolution from 1024x1024 input.

Architecture (from segment-anything/segment_anything/modeling/image_encoder.py):
    Input (1, 3, 1024, 1024)
    → PatchEmbed: Conv2d(3, 768, kernel=16, stride=16) → (1, 64, 64, 768)
    → 12 Transformer blocks with windowed attention → (1, 64, 64, 768)
    → Neck: Conv2d(768, 256, k=1) + LN + Conv2d(256, 256, k=3) + LN → (1, 256, 64, 64)

SAM expects input in [0, 255] range. Normalization (pixel_mean/pixel_std) happens
inside Sam.preprocess(), but since we call image_encoder directly, we handle it ourselves.

Source: segment-anything/segment_anything/build_sam.py:37-107
        segment-anything/segment_anything/modeling/image_encoder.py:106-116
        segment-anything/segment_anything/modeling/sam.py:164-174 (preprocess)
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import resize

from .base import BaseEncoder


class SAMEncoder(BaseEncoder):
    """SAM ViT-B encoder.

    Input: 2D grayscale slice [0, 1]
    Output: (64, 64, 256) features

    Preprocessing: scale to [0, 255], repeat to 3-channel RGB, resize to 1024x1024,
    normalize with SAM's pixel_mean/pixel_std, pad if needed.
    """

    # SAM's internal normalization constants (from build_sam.py:99-100)
    PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    PIXEL_STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

    def load_model(self):
        """Load SAM ViT-B from checkpoint.

        Uses segment-anything's build_sam_vit_b (build_sam.py:37-44).
        """
        # Add segment-anything to path so we can import it
        sam_repo = Path(__file__).parents[4] / "segment-anything"
        if str(sam_repo) not in sys.path:
            sys.path.insert(0, str(sam_repo))

        from segment_anything import build_sam_vit_b

        checkpoint = self.config["checkpoint"]
        self.model = build_sam_vit_b(checkpoint=checkpoint)
        self.model.eval()
        self.model.to(self.device)

        # Move normalization constants to device
        self.PIXEL_MEAN = self.PIXEL_MEAN.to(self.device)
        self.PIXEL_STD = self.PIXEL_STD.to(self.device)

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
                             preserve_range=True, anti_aliasing=True)

        # Scale to [0, 255] and repeat to 3 channels
        img_255 = (img_resized * 255.0).astype(np.float32)
        img_rgb = np.stack([img_255, img_255, img_255], axis=0)  # (3, 1024, 1024)

        # To tensor
        tensor = torch.from_numpy(img_rgb).unsqueeze(0).to(self.device)  # (1, 3, 1024, 1024)

        # Apply SAM's normalization (same as Sam.preprocess, sam.py:164-174)
        tensor = (tensor - self.PIXEL_MEAN) / self.PIXEL_STD

        # No padding needed — already 1024x1024

        # Forward through image encoder (image_encoder.py:106-116)
        # Returns (1, 256, 64, 64)
        features = self.model.image_encoder(tensor)

        # Rearrange to (64, 64, 256) — spatial-last to spatial-first
        features = features.squeeze(0).permute(1, 2, 0).cpu().numpy()

        return features
