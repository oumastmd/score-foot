"""Fixtures communes des tests."""

import os

import pytest

from scorefoot.config import charger_config


@pytest.fixture(scope="session")
def cfg():
    """Configuration des tests : configs/defaut.toml, ou le fichier indiqué par SCOREFOOT_CONFIG."""
    return charger_config(os.environ.get("SCOREFOOT_CONFIG"))
