"""
utils/config.py
Loads and validates project config from YAML.
"""

from pathlib import Path
from typing import Any
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """
    Load YAML config file and return as nested dict.

    Args:
        config_path: Relative or absolute path to config.yaml

    Returns:
        dict: Parsed configuration

    Raises:
        FileNotFoundError: If config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg


def get(cfg: dict, *keys: str, default: Any = None) -> Any:
    """
    Safe nested key accessor.

    Example:
        get(cfg, "preprocessing", "sample_rate", default=16000)
    """
    val = cfg
    for k in keys:
        if not isinstance(val, dict) or k not in val:
            return default
        val = val[k]
    return val


__all__ = ["load_config", "get"]
