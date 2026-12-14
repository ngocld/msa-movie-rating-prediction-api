"""
ML Model wrapper for movie rating prediction.

Responsibilities:
- Load the trained Surprise SVD model from disk (with clear errors)
- Predict a single rating, always clipped to the valid range [1.0, 5.0]
- Predict ratings for a batch of (user_id, movie_id) pairs
- Report whether the user / movie was seen during training (cold start)
"""

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import MAX_RATING, MIN_RATING, MODEL_METRICS_PATH, MODEL_PATH

logger = logging.getLogger(__name__)


# =============================================================================
# Exceptions
# =============================================================================
class ModelError(Exception):
    """Base class for model related errors."""


class ModelLoadError(ModelError):
    """The model file exists but could not be loaded (corrupt / wrong type)."""


class ModelNotLoadedError(ModelError):
    """A prediction was requested but no model is loaded."""


class PredictionError(ModelError):
    """The underlying model failed to produce a prediction."""


# =============================================================================
# Result object
# =============================================================================
@dataclass(frozen=True)
class PredictionResult:
    """Prediction plus information about how it was produced."""

    rating: float
    is_known_user: bool
    is_known_movie: bool

    @property
    def is_fallback(self) -> bool:
        """True when user or movie is unknown (cold start -> bias-only estimate)."""
        return not (self.is_known_user and self.is_known_movie)


class MovieRatingModel:
    """
    Wrapper class for the movie rating prediction model.

    This class handles:
    - Loading the trained model from disk
    - Making single predictions
    - Making batch predictions
    """

    def __init__(self, model_path: str = MODEL_PATH, metrics_path: Optional[str] = None):
        """
        Initialize the model wrapper and load the model.

        Args:
            model_path: Path to the saved model file (.pkl)
            metrics_path: Path to the metrics JSON written by the training script.
                Defaults to ``metrics.json`` next to the model file.

        Raises:
            FileNotFoundError: The model file does not exist.
            ModelLoadError: The file is not a valid trained model.
        """
        self.model_path = str(model_path)
        if metrics_path is not None:
            self.metrics_path = str(metrics_path)
        elif str(model_path) == MODEL_PATH:
            self.metrics_path = MODEL_METRICS_PATH
        else:
            self.metrics_path = str(Path(model_path).with_name("metrics.json"))
        self.model = None
        self.metrics: Dict[str, Any] = {}
        self._load_model()
        self._load_metrics()

    # -------------------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------------------
    def _load_model(self) -> None:
        """Load the trained model from disk."""
        path = Path(self.model_path)
        try:
            with open(path, "rb") as f:
                model = pickle.load(f)
        except FileNotFoundError:
            logger.error("Model file not found: %s", path)
            raise
        except (pickle.UnpicklingError, EOFError, AttributeError,
                ImportError, IndexError, TypeError, ValueError) as e:
            logger.error("Model file is corrupt or incompatible: %s (%s)", path, e)
            raise ModelLoadError(f"Could not load model from {path}: {e}") from e

        # Sanity check: must be a trained Surprise algorithm
        if not callable(getattr(model, "predict", None)) or getattr(model, "trainset", None) is None:
            logger.error("Object in %s is not a trained Surprise model", path)
            raise ModelLoadError(f"{path} does not contain a trained Surprise model")

        self.model = model
        logger.info(
            "Model loaded successfully from %s (%d users, %d movies)",
            path, model.trainset.n_users, model.trainset.n_items,
        )

    def _load_metrics(self) -> None:
        """Load training metrics if available (optional, never fails)."""
        try:
            with open(self.metrics_path, encoding="utf-8") as f:
                self.metrics = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("Model metrics not available (%s): %s", self.metrics_path, e)
            self.metrics = {}

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    # -------------------------------------------------------------------------
    # Introspection
    # -------------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if not self.is_loaded():
            raise ModelNotLoadedError("Model is not loaded")

    def knows_user(self, user_id: str) -> bool:
        """Return True if the user was present in the training data."""
        self._ensure_loaded()
        return _knows(self.model.trainset.to_inner_uid, user_id)

    def knows_movie(self, movie_id: str) -> bool:
        """Return True if the movie was present in the training data."""
        self._ensure_loaded()
        return _knows(self.model.trainset.to_inner_iid, movie_id)

    @property
    def n_users(self) -> int:
        self._ensure_loaded()
        return self.model.trainset.n_users

    @property
    def n_movies(self) -> int:
        self._ensure_loaded()
        return self.model.trainset.n_items

    # -------------------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------------------
    def predict_with_details(self, user_id: str, movie_id: str) -> PredictionResult:
        """
        Predict a rating and report whether user / movie are known.

        Unknown users or movies do not raise: SVD falls back to the global mean
        plus the known biases (standard cold-start behaviour).

        Raises:
            ModelNotLoadedError: No model is loaded.
            PredictionError: The model failed to predict.
        """
        self._ensure_loaded()
        uid, iid = str(user_id), str(movie_id)
        try:
            prediction = self.model.predict(uid, iid)
            rating = float(prediction.est)
        except Exception as e:  # noqa: BLE001 - re-raised as domain error
            logger.exception("Prediction failed for user=%s movie=%s", uid, iid)
            raise PredictionError(f"Prediction failed: {e}") from e

        return PredictionResult(
            rating=clip_rating(rating),
            is_known_user=self.knows_user(uid),
            is_known_movie=self.knows_movie(iid),
        )

    def predict(self, user_id: str, movie_id: str) -> float:
        """
        Predict rating for a single user-movie pair.

        Args:
            user_id: User ID (string)
            movie_id: Movie ID (string)

        Returns:
            Predicted rating (float between 1.0 and 5.0, rounded to 2 decimals)
        """
        return self.predict_with_details(user_id, movie_id).rating

    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """
        Predict ratings for multiple user-movie pairs.

        Args:
            pairs: List of (user_id, movie_id) tuples

        Returns:
            List of predicted ratings (same order as input)
        """
        return [self.predict(user_id, movie_id) for user_id, movie_id in pairs]


# =============================================================================
# Helpers
# =============================================================================
def clip_rating(rating: float) -> float:
    """Clip a raw estimate to [MIN_RATING, MAX_RATING] and round to 2 decimals."""
    if rating != rating:  # NaN guard
        raise PredictionError("Model returned NaN")
    return round(min(MAX_RATING, max(MIN_RATING, rating)), 2)


def _knows(to_inner, raw_id: str) -> bool:
    try:
        to_inner(raw_id)
        return True
    except ValueError:
        return False


# =============================================================================
# Singleton instance (optional pattern)
# =============================================================================
_model_instance: Optional[MovieRatingModel] = None


def get_model() -> MovieRatingModel:
    """Get or create the model singleton instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = MovieRatingModel()
    return _model_instance
