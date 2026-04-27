"""Upsampling method registry."""

from functools import partial
from .bilinear import upsample_bilinear


def get_upsampler(method: str, **kwargs):
    """Get upsampling function by name.

    Args:
        method: 'bilinear', 'guided_filter', 'hybrid_guided', 'anyup'
        **kwargs: Extra parameters passed to the upsampler (e.g., q_chunk_size for anyup)

    Returns:
        Callable with signature: upsample(features, target_shape, image=None)
    """
    registry = {
        "bilinear": upsample_bilinear,
    }

    # Lazy imports for optional methods
    if method in ("guided_filter", "hybrid_guided", "blended_guided"):
        from .guided_filter import upsample_guided_filter, upsample_hybrid_guided, upsample_blended_guided
        registry["guided_filter"] = upsample_guided_filter
        registry["hybrid_guided"] = upsample_hybrid_guided
        registry["blended_guided"] = upsample_blended_guided
    elif method == "anyup":
        from .anyup import upsample_anyup
        registry["anyup"] = upsample_anyup

    if method not in registry:
        raise ValueError(f"Unknown upsampling method: {method}. Available: {list(registry.keys())}")

    fn = registry[method]
    if kwargs:
        fn = partial(fn, **kwargs)
    return fn
