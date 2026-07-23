"""Config loading: experiment parameters live in config/*.yaml, not in code."""
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config file (defaults to config/default.yaml)."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        return yaml.safe_load(f)


def resolve_checkpoint(config: dict[str, Any], name: str | None = None) -> str:
    """Map a model short name (e.g. "base", "large", "finetuned") to a Hugging Face
    checkpoint id or a local checkpoint directory (relative paths resolve against
    the repo root)."""
    model_cfg = config["model"]
    name = name or model_cfg["name"]
    checkpoints = model_cfg["checkpoints"]
    if name not in checkpoints:
        raise ValueError(f"Unknown model name {name!r}; expected one of {sorted(checkpoints)}")
    checkpoint = checkpoints[name]
    local = Path(checkpoint) if Path(checkpoint).is_absolute() else REPO_ROOT / checkpoint
    if local.is_dir():
        return str(local)
    return checkpoint
