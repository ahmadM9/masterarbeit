"""Abstract base class for all feature encoders."""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np
import torch


class BaseEncoder(ABC):
    """Abstract interface for 2D feature encoders.

    All encoders implement encode_slice() which takes a single 2D grayscale
    slice [0, 1] and returns a 2D feature map. The encoder handles all
    internal preprocessing (resize, RGB conversion, normalization).

    Attributes:
        name: Encoder identifier (e.g., 'sam', 'dinov2')
        output_dim: Number of feature channels (e.g., 256 for SAM, 1024 for DINOv2)
        feature_resolution: (H, W) spatial resolution of output features
        patch_size: ViT patch size (e.g., 16 for SAM, 14 for DINOv2)
        has_cls: Whether the encoder produces a CLS token
        device: torch device
    """

    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = torch.device(device)
        self.name = config["name"]
        self.output_dim = config["architecture"]["output_dim"]
        self.feature_resolution = tuple(config["architecture"]["feature_resolution"])
        self.patch_size = config["architecture"]["patch_size"]
        self.has_cls = config["encoding"].get("extract_cls", False)
        self.model = None

    @abstractmethod
    def load_model(self):
        """Load the encoder model from checkpoint. Called once."""
        pass

    @abstractmethod
    def encode_slice(self, slice_2d: np.ndarray) -> np.ndarray:
        """Encode a single 2D grayscale slice into a feature map.

        Args:
            slice_2d: (H, W) numpy array, float32, values in [0, 1]

        Returns:
            features: (feat_H, feat_W, C) numpy array, float32
        """
        pass

    def encode_slice_with_cls(self, slice_2d: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Encode a slice and optionally return the CLS token.

        Default: returns (features, None). Override in encoders that have CLS tokens.

        Args:
            slice_2d: (H, W) numpy array, float32, values in [0, 1]

        Returns:
            features: (feat_H, feat_W, C) numpy array
            cls_token: (C,) numpy array or None
        """
        return self.encode_slice(slice_2d), None

    def is_uniform_slice(self, slice_2d: np.ndarray, threshold: float = 0.001) -> bool:
        """Check if a slice has uniform intensity (background-only).

        Args:
            slice_2d: (H, W) array
            threshold: Std threshold below which slice is considered uniform

        Returns:
            True if slice is uniform (should be skipped)
        """
        return slice_2d.std() < threshold

    def __repr__(self):
        return (f"{self.__class__.__name__}(name={self.name}, "
                f"output_dim={self.output_dim}, "
                f"feature_resolution={self.feature_resolution})")
