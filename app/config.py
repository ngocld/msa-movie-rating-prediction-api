"""
Configuration settings for the Movie Rating API.

All values can be overridden with environment variables (see docker-compose.yml).
"""

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model settings
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "svd_model.pkl"))
MODEL_METRICS_PATH = os.getenv(
    "MODEL_METRICS_PATH", str(Path(MODEL_PATH).with_name("metrics.json"))
)
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
MODEL_TYPE = "SVD (Collaborative Filtering)"

# Valid rating range of the MovieLens dataset
MIN_RATING = 1.0
MAX_RATING = 5.0

# Input validation
ID_MAX_LENGTH = 20
ID_PATTERN = r"^[A-Za-z0-9_-]+$"
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", 100))

# API settings
API_TITLE = "Movie Rating Prediction API"
API_DESCRIPTION = (
    "Predicts the rating (1.0 - 5.0) a user would give to a movie, using an SVD "
    "collaborative filtering model trained on the MovieLens 100K dataset."
)
API_VERSION = "1.0.0"

# Server settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
