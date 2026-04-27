"""Optimizer registry."""


def get_optimizer(name: str):
    """Get optimizer function by name.

    Args:
        name: 'convex_adam' or 'adam_only'

    Returns:
        Callable optimizer function
    """
    if name == "convex_adam":
        from .convex_adam import run_convex_adam
        return run_convex_adam
    elif name == "adam_only":
        from .adam_only import run_adam_only
        return run_adam_only
    else:
        raise ValueError(f"Unknown optimizer: {name}. Available: convex_adam, adam_only")
