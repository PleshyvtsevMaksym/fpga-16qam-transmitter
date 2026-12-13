"""Shared instrument settings from instruments.toml."""

import tomllib
from pathlib import Path

SETTINGS_FILE = Path(__file__).resolve().parent / "instruments.toml"


# Read the settings file: sections "scope" and "generator"
def load_settings(path: Path = SETTINGS_FILE) -> dict:
    with open(path, "rb") as file:
        return tomllib.load(file)
