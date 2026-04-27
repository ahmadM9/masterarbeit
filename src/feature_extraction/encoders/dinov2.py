"""DINOv2 ViT-L/14 encoder for feature extraction.

Extracts 1024-dim patch token features. Input size must be divisible by 14.
Uses absolute positional embeddings (interpolated for non-default sizes).
Has CLS token and 4 register tokens (both excluded from patch output).

Normalization is configurable via YAML:
    - 'none': raw [0, 1] repeated to 3 channels (DINO-Reg published config)
    - 'imagenet': per-channel ImageNet mean/std (official DINOv2 recommendation)

Source: dinov2/dinov2/hub/backbones.py (model loading)
        dinov2/dinov2/models/vision_transformer.py:257-273 (forward_features)
        dinov2/dinov2/models/vision_transformer.py:216-235 (prepare_tokens)
        DINO-Reg/utils/distill_utils.py:44-59 (extract_dinov2_feature)
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from skimage.transform import resize

from .base import BaseEncoder

# ImageNet normalization (official DINOv2 convention)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DINOv2Encoder(BaseEncoder):
    """DINOv2 ViT-L/14 with registers.

    Input: 2D grayscale slice [0, 1]
    Output: (H/14, W/14, 1024) features where H,W is the configured input size

    Preprocessing: repeat to 3-channel RGB, resize to configured input size
    (must be divisible by 14), optionally apply normalization.

    Normalization options (config input.normalization):
        - 'none': no normalization — channels remain identical (DINO-Reg convention)
        - 'imagenet': per-channel ImageNet mean/std (official DINOv2 convention,
          introduces channel asymmetry on grayscale inputs)
    """

    def load_model(self):
        """Load DINOv2 model.

        Source: dinov2/dinov2/hub/backbones.py
        """
        dinov2_repo = Path(__file__).parents[4] / "dinov2"
        if str(dinov2_repo) not in sys.path:
            sys.path.insert(0, str(dinov2_repo))

        checkpoint = self.config.get("checkpoint")
        backbone = self.config["architecture"].get("backbone", "vitl14_reg")

        if checkpoint:
            # Load from local checkpoint
            from dinov2.models import vision_transformer as vits
            self.model = vits.vit_large(
                patch_size=14,
                img_size=518,
                init_values=1.0,
                num_register_tokens=4,
                interpolate_antialias=True,
                interpolate_offset=0.0,
                block_chunks=0,
            )
            state_dict = torch.load(checkpoint, map_location="cpu")
            self.model.load_state_dict(state_dict, strict=True)
        else:
            # Load via torch hub
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg")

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

        # Resize to target size (must be divisible by 14)
        img_resized = resize(slice_2d, (target_h, target_w), order=3,
                             preserve_range=True, anti_aliasing=True).astype(np.float32)

        # Repeat to 3 channels
        img_rgb = np.stack([img_resized] * 3, axis=-1)  # (H, W, 3)

        # Apply normalization based on config
        norm_mode = self.config["input"].get("normalization", "none")
        if norm_mode == "imagenet":
            img_rgb = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        elif norm_mode == "uniform":
            # DINO-Reg distill_utils.py:20 — symmetric, same for all channels
            img_rgb = (img_rgb - 0.5) / 0.2
        elif norm_mode != "none":
            raise ValueError(
                f"Unknown normalization '{norm_mode}' for DINOv2. "
                f"Available: 'none', 'imagenet', 'uniform'"
            )

        # To tensor: (1, 3, H, W)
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

        # Forward features — returns dict with separated tokens
        # vision_transformer.py:257-273
        output = self.model.forward_features(tensor)

        # Extract patch tokens only (excludes CLS + 4 register tokens automatically)
        patch_tokens = output["x_norm_patchtokens"]  # (1, N_patches, 1024)

        # Reshape to spatial: (feat_H, feat_W, 1024)
        feat_h = target_h // self.patch_size
        feat_w = target_w // self.patch_size
        features = patch_tokens.squeeze(0).reshape(feat_h, feat_w, -1).cpu().numpy()

        return features

    def encode_slice_with_cls(self, slice_2d: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Encode slice and also return CLS token.

        Args:
            slice_2d: (H, W) float32 [0, 1]

        Returns:
            features: (feat_H, feat_W, 1024)
            cls_token: (1024,)
        """
        target_h, target_w = self.config["input"]["size"]
        tensor = self._preprocess_slice(slice_2d)

        with torch.no_grad():
            output = self.model.forward_features(tensor)

        patch_tokens = output["x_norm_patchtokens"]
        cls_token = output["x_norm_clstoken"]  # (1, 1024) or (1024,)

        feat_h = target_h // self.patch_size
        feat_w = target_w // self.patch_size
        features = patch_tokens.squeeze(0).reshape(feat_h, feat_w, -1).cpu().numpy()
        cls = cls_token.squeeze(0).cpu().numpy()

        return features, cls
