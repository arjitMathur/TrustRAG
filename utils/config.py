from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

# Force HuggingFace models to be saved locally inside the project folder
# instead of the default C:\Users\...\.cache\huggingface
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(PROJECT_ROOT / ".hf_cache")


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged
