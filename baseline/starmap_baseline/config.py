"""Configuration shared by the command-line tools."""

from __future__ import annotations

import tomllib
from pathlib import Path

DEFAULT_CONFIG = Path("configs/default.toml")


def load_config(path: Path) -> dict:
    with DEFAULT_CONFIG.open("rb") as stream:
        config = tomllib.load(stream)
    if path.resolve() == DEFAULT_CONFIG.resolve():
        return config
    with path.open("rb") as stream:
        overrides = tomllib.load(stream)
    for name, section in overrides.items():
        unexpected = set(section) - config[name].keys()
        if unexpected:
            raise ValueError(f"Unknown {name} settings: {sorted(unexpected)}")
        config[name].update(section)
    return config
