"""Shared fixtures. The example config is the one the Pi config is copied from."""

from pathlib import Path

import pytest

from ledroom.config import Config, load_config

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(ROOT / "config" / "room.example.toml")
