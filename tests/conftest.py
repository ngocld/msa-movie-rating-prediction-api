"""
Shared pytest fixtures.

``TestClient`` only runs the app's lifespan (which loads the model) when it is
used as a context manager, so every API test uses the ``client`` fixture below.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.config import MODEL_PATH
from app.main import app


@pytest.fixture(scope="session")
def client():
    """Test client with the real trained model loaded."""
    if not Path(MODEL_PATH).is_file():
        pytest.fail(
            f"Model file not found at {MODEL_PATH}. "
            "Run `python scripts/train_model.py` first."
        )
    with TestClient(app) as test_client:
        assert main_module.model is not None and main_module.model.is_loaded()
        yield test_client


@pytest.fixture
def no_model(client, monkeypatch):
    """Simulate an API whose model failed to load (model = None)."""
    monkeypatch.setattr(main_module, "model", None)
    yield client


@pytest.fixture
def broken_model(client, monkeypatch):
    """Simulate a loaded model whose prediction raises an unexpected error."""
    from app.model import PredictionError

    class _Broken:
        def is_loaded(self):
            return True

        def predict_with_details(self, user_id, movie_id):
            raise PredictionError("boom")

    monkeypatch.setattr(main_module, "model", _Broken())
    yield client


@pytest.fixture(scope="session")
def model():
    """The real MovieRatingModel instance."""
    from app.model import MovieRatingModel

    return MovieRatingModel()
