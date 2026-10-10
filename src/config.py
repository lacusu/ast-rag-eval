"""Configuration loading. Merges base.yaml with a pipeline overlay."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _deep_merge(base: dict, overlay: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(pipeline: str | None = None) -> dict[str, Any]:
    """Load base config, optionally overlaid with a pipeline config.

    `pipeline` is "pipeline_a" / "pipeline_b" or a path to a YAML file.
    """
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    if pipeline is None:
        return base

    path = Path(pipeline)
    if not path.exists():
        path = CONFIG_DIR / f"{pipeline}.yaml"
    overlay = yaml.safe_load(path.read_text())
    return _deep_merge(base, overlay)
