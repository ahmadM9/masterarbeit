"""Encoding strategy registry."""

from .single_axis import extract_single_axis


def get_strategy(name: str):
    """Get encoding strategy function by name.

    Args:
        name: 'single_axis' or 'multi_axis'

    Returns:
        Callable encoding function
    """
    if name == "single_axis":
        return extract_single_axis
    elif name == "multi_axis":
        from .multi_axis import extract_multi_axis
        return extract_multi_axis
    else:
        raise ValueError(f"Unknown encoding strategy: {name}. Available: single_axis, multi_axis")
