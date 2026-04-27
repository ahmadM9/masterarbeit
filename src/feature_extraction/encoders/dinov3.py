"""DINOv3 ViT-L/16 encoder for feature extraction.

Extracts 1024-dim patch token features. Input size must be divisible by 16.
Uses RoPE (Rotary Position Embeddings) — supports flexible resolution natively
without PE interpolation (unlike DINOv2's absolute PE).
Has CLS token and 4 storage tokens (both excluded from patch output).

Key differences from DINOv2:
    - Patch size: 16 (vs 14)
    - Positional encoding: RoPE (vs learned absolute PE)
    - No PE interpolation needed — RoPE computes positions dynamically
    - Storage tokens instead of register tokens (same concept, different name)
    - Training data: LVD-1689M (vs LVD-142M for DINOv2)

Normalization configurable via YAML: 'none', 'uniform', 'imagenet'

Source: dinov3/dinov3/hub/backbones.py:318-371 (dinov3_vitl16 config)
        dinov3/dinov3/models/vision_transformer.py:263-267 (forward_features)
        dinov3/dinov3/models/vision_transformer.py:190-220 (prepare_tokens)
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from skimage.transform import resize

from .base import BaseEncoder

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DINOv3Encoder(BaseEncoder):
    """DINOv3 ViT-L/16 with RoPE and storage tokens.

    Input: 2D grayscale slice [0, 1]
    Output: (H/16, W/16, 1024) features

    Preprocessing: repeat to 3-channel RGB, resize to configured input size
    (must be divisible by 16), optionally apply normalization.
    """

    def load_model(self):
        """Load DINOv3 model.

        Builds model via hub (pretrained=False) to get correct architecture,
        then loads state dict from local checkpoint.
        Source: dinov3/dinov3/hub/backbones.py:318-371
        """
        dinov3_repo = Path(__file__).parents[4] / "dinov3"
        if str(dinov3_repo) not in sys.path:
            sys.path.insert(0, str(dinov3_repo))

        checkpoint = self.config.get("checkpoint")

        if checkpoint:
            # Build model without pretrained weights, then load our converted checkpoint
            self.model = torch.hub.load(
                str(dinov3_repo), "dinov3_vitl16",
                source="local", pretrained=False,
            )
            state_dict = torch.load(checkpoint, map_location="cpu")
            self.model.load_state_dict(state_dict, strict=True)
        else:
            # Load via hub with default weights (downloads from Meta)
            self.model = torch.hub.load(
                str(dinov3_repo), "dinov3_vitl16",
                source="local", pretrained=True,
            )

        self.model.eval()
        self.model.to(self.device)

    def _preprocess_slice(self, slice_2d: np.ndarray) -> torch.Tensor:
        """Resize, repeat to RGB, normalize, convert to tensor.

        Args:
            slice_2d: (H, W) float32 [0, 1]

        Returns:
            (1, 3, H, W) float32 tensor on self.device
        """
        target_h, target_w = self.config["input"]["size"]

        img_resized = resize(slice_2d, (target_h, target_w), order=3,
                             preserve_range=True, anti_aliasing=True).astype(np.float32)

        img_rgb = np.stack([img_resized] * 3, axis=-1)  # (H, W, 3)

        norm_mode = self.config["input"].get("normalization", "none")
        if norm_mode == "imagenet":
            img_rgb = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        elif norm_mode == "uniform":
            img_rgb = (img_rgb - 0.5) / 0.2
        elif norm_mode != "none":
            raise ValueError(
                f"Unknown normalization '{norm_mode}' for DINOv3. "
                f"Available: 'none', 'imagenet', 'uniform'"
            )

        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        return tensor

    @torch.no_grad()
    def encode_slice(self, slice_2d: np.ndarray) -> np.ndarray:
        """Encode a 2D grayscale slice.

        Args:
            slice_2d: (H, W) float32 [0, 1]

        Returns:
            (feat_H, feat_W, 1024) float32 features
        """
        target_h, target_w = self.config["input"]["size"]
        tensor = self._preprocess_slice(slice_2d)

        output = self.model.forward_features(tensor)

        patch_tokens = output["x_norm_patchtokens"]  # (1, N_patches, 1024)

        feat_h = target_h // self.patch_size
        feat_w = target_w // self.patch_size
        features = patch_tokens.squeeze(0).reshape(feat_h, feat_w, -1).cpu().numpy()

        return features

    def encode_slice_with_cls(self, slice_2d: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Encode slice and return CLS token."""
        target_h, target_w = self.config["input"]["size"]
        tensor = self._preprocess_slice(slice_2d)

        with torch.no_grad():
            output = self.model.forward_features(tensor)

        patch_tokens = output["x_norm_patchtokens"]
        cls_token = output["x_norm_clstoken"]

        feat_h = target_h // self.patch_size
        feat_w = target_w // self.patch_size
        features = patch_tokens.squeeze(0).reshape(feat_h, feat_w, -1).cpu().numpy()
        cls = cls_token.squeeze(0).cpu().numpy()

        return features, cls
