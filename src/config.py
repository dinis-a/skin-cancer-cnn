"""Dead-simple YAML config loader. Nothing fancy, just dot-notation access."""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional


class Config:
    """Wraps a yaml file so I don't have to do dict['key']['nested'] everywhere.

    Usage:
        cfg = Config("config/config.yaml")
        lr = cfg.get("training.learning_rate", 0.001)
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        # default to config/config.yaml relative to project root
        if config_path is None:
            project_root = Path(__file__).parent.parent
            config_path = str(project_root / "config" / "config.yaml")

        self.config_path = config_path
        self.data: Dict[str, Any] = {}

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            self.data = yaml.safe_load(f) or {}

    def get(self, key_path: str, default: Any = None) -> Any:
        """Get a nested key with dot notation, e.g. 'training.batch_size'."""
        keys = key_path.split(".")
        value = self.data
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        return value

    def set(self, key_path: str, value: Any) -> None:
        """Set a nested key. Creates intermediate dicts as needed."""
        keys = key_path.split(".")
        d = self.data
        for key in keys[:-1]:
            if key not in d:
                d[key] = {}
            d = d[key]
        d[keys[-1]] = value

    def __repr__(self) -> str:
        return f"Config(path={self.config_path!r})"


# quick convenience
def load_config(path: Optional[str] = None) -> Config:
    return Config(path)
