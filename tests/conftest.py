"""Shared fixtures. Local models and clips are found through environment variables."""

import os
from pathlib import Path

import pytest


@pytest.fixture
def models_dir() -> Path:
    """Directory with downloaded model weights, from `KINLAB_MODELS_DIR`."""
    value = os.environ.get("KINLAB_MODELS_DIR")
    if not value or not Path(value).is_dir():
        pytest.skip("KINLAB_MODELS_DIR is not set to a directory of model weights")
    return Path(value)


@pytest.fixture
def manifests_dir() -> Path:
    """The repository's committed model manifests."""
    return Path(__file__).resolve().parents[1] / "models"
