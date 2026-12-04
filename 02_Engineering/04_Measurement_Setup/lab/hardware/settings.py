"""Read the shared instrument settings."""

import tomllib
from pathlib import Path

SETTINGS_FILE = Path(__file__).resolve().parent / "instruments.toml"


def load_settings(path: Path = SETTINGS_FILE) -> dict:
    """
    Load the instrument settings file.

    Parameters
    ----------
    path : Path
        TOML file, default lab/hardware/instruments.toml.

    Returns
    -------
    dict
        Sections "scope" and "generator".
    """
    with open(path, "rb") as file:
        return tomllib.load(file)
