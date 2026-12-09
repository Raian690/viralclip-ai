import pytest

from app import config


@pytest.fixture(autouse=True)
def _small_output(monkeypatch):
    """The real default is 1440p; the tests use 1080p so the suite stays fast (one test checks 1440p)."""
    monkeypatch.setattr(config, "OUTPUT_WIDTH", 1080)
