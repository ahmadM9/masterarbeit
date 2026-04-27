"""Logging and config snapshot utilities."""

import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path


def setup_logging(output_dir: Path, name: str) -> logging.Logger:
    """Set up console (INFO) + file (DEBUG) logging.

    Args:
        output_dir: Directory to write the log file
        name: Logger name and log filename (e.g., 'preprocess')

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    # Third-party imports (e.g. sam2/hydra) may call logging.basicConfig(level=DEBUG),
    # which installs a handler on the root logger. Our DEBUG records would then leak
    # to the terminal via root. Disable propagation so our records go only to our
    # explicit console (INFO) + file (DEBUG) handlers below.
    logger.propagate = False

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    # Console: INFO, concise
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    # File: DEBUG, full timestamps
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logfile = logging.FileHandler(output_dir / f"{name}.log", mode="w")
    logfile.setLevel(logging.DEBUG)
    logfile.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-5s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(logfile)

    return logger


def get_environment_info() -> dict:
    """Collect environment info for reproducibility."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
    }
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        pass
    try:
        import nibabel
        info["nibabel"] = nibabel.__version__
    except ImportError:
        pass
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        pass
    return info


def save_resolved_config(config: dict, output_dir: Path, command: str = "",
                         overrides: dict = None):
    """Save the actual config used (after all overrides) as JSON.

    Args:
        config: The resolved config dict
        output_dir: Where to write run_config.json
        command: The command string that was run
        overrides: Any command-line overrides applied
    """
    resolved = {
        "resolved_at": datetime.now().isoformat(),
        "command": command,
        "overrides": overrides or {},
        "config": config,
        "environment": get_environment_info(),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "run_config.json", "w") as f:
        json.dump(resolved, f, indent=2, default=str)
