"""YAML configuration loader for GEM-3D presets (`gem_light.yaml`, `gem_base.yaml`)."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))

PRESET_CONFIG_PATHS: Dict[str, str] = {
    "base": os.path.join(CONFIG_DIR, "gem_base.yaml"),
    "light": os.path.join(CONFIG_DIR, "gem_light.yaml"),
}


def load_config(
    config_path: Optional[str] = None,
    preset: Optional[str] = None,
) -> Dict[str, Any]:
    """Load a GEM YAML config from an explicit path or preset name ('light' / 'base').

    If both `config_path` and `preset` are provided, `config_path` takes precedence
    and `preset` overrides `cfg['model']['preset']` if set.
    """
    path = config_path
    if not path:
        key = preset or "base"
        if key not in PRESET_CONFIG_PATHS:
            raise ValueError(
                f"Unknown config preset '{key}'. Choose from {sorted(PRESET_CONFIG_PATHS)} "
                f"or pass --config <path.yaml>."
            )
        path = PRESET_CONFIG_PATHS[key]

    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load GEM config files. Install with `pip install pyyaml`."
        ) from exc

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = os.path.abspath(path)
    return cfg
