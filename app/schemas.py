"""
Pydantic schemas for request/response validation.

Validation rules for IDs (user_id, movie_id):
- required, string (integers are accepted and converted, e.g. 196 -> "196")
- leading/trailing whitespace is stripped
- 1-20 characters, only letters, digits, "_" and "-"
Invalid input is rejected by FastAPI with HTTP 422.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import ID_MAX_LENGTH, ID_PATTERN, MAX_BATCH_SIZE, MAX_RATING, MIN_RATING


# =============================================================================
# Shared ID validation
# =============================================================================
class _IdsModel(BaseModel):
    """Base model with user_id / movie_id fields and shared validation."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    user_id: str = Field(
        ...,
        min_length=1,
        max_length=ID_MAX_LENGTH,
        pattern=ID_PATTERN,
        description="User ID from MovieLens 100K (1 - 943).",
        examples=["196"],
    )
    movie_id: str = Field(
        ...,
        min_length=1,
        max_length=ID_MAX_LENGTH,
        pattern=ID_PATTERN,
        description="Movie ID from MovieLens 100K (1 - 1682).",
        examples=["242"],
    )

    @field_validator("user_id", "movie_id", mode="before")
    @classmethod
    def _int_to_str(cls, value: Any) -> Any:
        """Accept integer IDs (196) but reject bool / float / null / lists."""
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        return value


# =============================================================================
# Single prediction
# =============================================================================
class PredictionRequest(_IdsModel):
    """Request schema for prediction endpoint."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"user_id": "196", "movie_id": "242"}]}
    )


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""

    user_id: str = Field(..., description="User ID from the request.", examples=["196"])
    movie_id: str = Field(..., description="Movie ID from the request.", examples=["242"])
    predicted_rating: float = Field(
        ...,
        ge=MIN_RATING,
        le=MAX_RATING,
        description="Predicted rating, always between 1.0 and 5.0 (2 decimals).",
        examples=[3.98],
    )
    model_version: str = Field(..., description="Version of the model used.", examples=["1.0.0"])
    is_known_user: bool = Field(
        True, description="False if the user was not in the training data (cold start)."
    )
    is_known_movie: bool = Field(
        True, description="False if the movie was not in the training data (cold start)."
    )

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "examples": [
                {
                    "user_id": "196",
                    "movie_id": "242",
                    "predicted_rating": 3.98,
                    "model_version": "1.0.0",
                    "is_known_user": True,
                    "is_known_movie": True,
                }
            ]
        },
    )


# =============================================================================
# Health
# =============================================================================
class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    status: str = Field(..., description='"healthy" or "unhealthy".', examples=["healthy"])
    model_loaded: bool = Field(..., description="Whether the ML model is loaded.", examples=[True])

    model_config = ConfigDict(protected_namespaces=())


# =============================================================================
# Model info
# =============================================================================
class ModelInfoResponse(BaseModel):
    """Response schema for the model info endpoint."""

    model_version: str = Field(..., examples=["1.0.0"])
    model_type: str = Field(..., examples=["SVD (Collaborative Filtering)"])
    is_loaded: bool = Field(..., examples=[True])
    n_users: Optional[int] = Field(None, description="Users seen in training.", examples=[943])
    n_movies: Optional[int] = Field(None, description="Movies seen in training.", examples=[1682])
    rating_range: List[float] = Field(default=[MIN_RATING, MAX_RATING], examples=[[1.0, 5.0]])
    metrics: Dict[str, float] = Field(
        default_factory=dict,
        description="Evaluation metrics from training (RMSE / MAE).",
        examples=[{"cv_5fold_rmse": 0.9366, "cv_5fold_mae": 0.7383}],
    )
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    trained_at: Optional[str] = Field(None, examples=["2026-12-14T08:00:00+00:00"])

    model_config = ConfigDict(protected_namespaces=())


# =============================================================================
# Batch prediction
# =============================================================================
class PredictionItem(_IdsModel):
    """Single prediction item for batch requests."""


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction endpoint."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "predictions": [
                        {"user_id": "196", "movie_id": "242"},
                        {"user_id": "186", "movie_id": "302"},
                    ]
                }
            ]
        },
    )

    predictions: List[PredictionItem] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"1 to {MAX_BATCH_SIZE} user-movie pairs.",
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction endpoint."""

    predictions: List[PredictionResponse]
    total_count: int = Field(..., ge=0, examples=[2])


# =============================================================================
# Errors
# =============================================================================
class ErrorResponse(BaseModel):
    """Uniform error body returned by every non-2xx response."""

    error: str = Field(..., description="Machine readable error code.", examples=["validation_error"])
    detail: Any = Field(..., description="Human readable message or list of field errors.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"error": "model_not_loaded", "detail": "Model is not loaded"}]
        }
    )
