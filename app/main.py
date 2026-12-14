"""
FastAPI application for Movie Rating Prediction.

Endpoints:
    GET  /               API information
    GET  /health         Health check (used by Docker HEALTHCHECK)
    GET  /model/info     Model version, size and evaluation metrics
    POST /predict        Predict one rating
    POST /predict/batch  Predict up to MAX_BATCH_SIZE ratings in one call

Error responses always use the body ``{"error": <code>, "detail": <message>}``:
    422 validation_error   invalid / missing input
    404 not_found          unknown route
    405 method_not_allowed wrong HTTP method
    503 model_not_loaded   model file missing or failed to load
    500 internal_error     unexpected server error
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    LOG_LEVEL,
    MODEL_TYPE,
    MODEL_VERSION,
)
from app.model import ModelError, ModelNotLoadedError, MovieRatingModel, PredictionError
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

# Setup logging
logging.basicConfig(
    level=LOG_LEVEL, format="%(asctime)s %(levelname)s [%(name)s] %(message)s"
)
logger = logging.getLogger(__name__)

# =============================================================================
# Load model at startup (loaded ONCE and kept in memory -> low latency)
# =============================================================================
model: MovieRatingModel = None


def load_model() -> None:
    """Load the model into the module-level ``model`` variable."""
    global model
    try:
        model = MovieRatingModel()
        logger.info("Model loaded successfully at startup")
    except (FileNotFoundError, ModelError) as e:
        model = None
        logger.error("Failed to load model: %s", e)
        # Model stays None -> /health reports unhealthy, /predict returns 503


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Application lifespan: load the model before serving requests."""
    load_model()
    yield


# =============================================================================
# Initialize FastAPI app
# =============================================================================
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Prediction", "description": "Movie rating predictions."},
        {"name": "Health", "description": "Liveness / readiness for monitoring."},
        {"name": "Info", "description": "API and model metadata."},
    ],
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Expose server-side latency in the ``X-Process-Time-Ms`` header."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


# =============================================================================
# Error handling -> uniform {"error", "detail"} body
# =============================================================================
_STATUS_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    422: "validation_error",
    500: "internal_error",
    503: "model_not_loaded",
}

COMMON_ERRORS: Dict[int, Dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Invalid input (missing / wrong type / bad format)."},
    500: {"model": ErrorResponse, "description": "Unexpected error while predicting."},
    503: {"model": ErrorResponse, "description": "Model is not loaded."},
}


def _error(status_code: int, detail: Any) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": _STATUS_CODES.get(status_code, "error"), "detail": jsonable_encoder(detail)},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    """422: request body / params failed validation."""
    errors = [
        {"loc": list(err.get("loc", [])), "msg": err.get("msg"), "type": err.get("type")}
        for err in exc.errors()
    ]
    return _error(status.HTTP_422_UNPROCESSABLE_ENTITY, errors)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_: Request, exc: StarletteHTTPException):
    """HTTP errors raised by the app or routing (404, 405, 503, ...)."""
    return _error(exc.status_code, exc.detail)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception):
    """500: never leak stack traces to clients."""
    logger.exception("Unhandled error: %s", exc)
    return _error(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error")


def _require_model() -> MovieRatingModel:
    if model is None or not model.is_loaded():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model is not loaded")
    return model


def _predict_one(m: MovieRatingModel, user_id: str, movie_id: str) -> PredictionResponse:
    try:
        result = m.predict_with_details(user_id, movie_id)
    except ModelNotLoadedError:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    except PredictionError as e:
        logger.error("Prediction error: %s", e)
        raise HTTPException(status_code=500, detail="Prediction failed")
    return PredictionResponse(
        user_id=user_id,
        movie_id=movie_id,
        predicted_rating=result.rating,
        model_version=MODEL_VERSION,
        is_known_user=result.is_known_user,
        is_known_movie=result.is_known_movie,
    )


# =============================================================================
# Health Check Endpoint (PROVIDED - DO NOT MODIFY)
# =============================================================================
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.

    Returns the health status of the API and whether the model is loaded.
    """
    return HealthResponse(
        status="healthy" if model and model.is_loaded() else "unhealthy",
        model_loaded=model is not None and model.is_loaded()
    )


# =============================================================================
# Prediction endpoints
# =============================================================================
# Declared with ``def`` (not ``async def``): prediction is CPU-bound, so FastAPI
# runs it in a thread pool and the event loop stays responsive.
@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict the rating a user would give to a movie",
    responses=COMMON_ERRORS,
)
def predict(request: PredictionRequest):
    """
    Predict movie rating for a user.

    - **user_id**: MovieLens user ID, e.g. `"196"` (1-20 chars: letters, digits, `_`, `-`)
    - **movie_id**: MovieLens movie ID, e.g. `"242"`

    Returns a rating between **1.0 and 5.0**. Unknown users / movies (cold
    start) still get a prediction based on the global mean and known biases;
    they are flagged with `is_known_user` / `is_known_movie = false`.
    """
    return _predict_one(_require_model(), request.user_id, request.movie_id)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Predict ratings for many user-movie pairs",
    responses=COMMON_ERRORS,
)
def predict_batch(request: BatchPredictionRequest):
    """
    Predict movie ratings for multiple user-movie pairs in one request.

    - **predictions**: list of 1 - 100 `{user_id, movie_id}` items
      (limit configurable with the `MAX_BATCH_SIZE` env variable)

    Results are returned in the same order as the input.
    """
    m = _require_model()
    results = [_predict_one(m, item.user_id, item.movie_id) for item in request.predictions]
    return BatchPredictionResponse(predictions=results, total_count=len(results))


# =============================================================================
# Info endpoints
# =============================================================================
@app.get("/", tags=["Info"], summary="API information")
async def root():
    """Root endpoint with API information and useful links."""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": API_DESCRIPTION,
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info",
    }


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["Info"],
    summary="Model version and evaluation metrics",
)
async def model_info():
    """
    Get information about the loaded model: version, type, number of users /
    movies it was trained on, hyper-parameters and evaluation metrics
    (5-fold cross-validation and hold-out RMSE / MAE).
    """
    loaded = model is not None and model.is_loaded()
    info: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_type": MODEL_TYPE,
        "is_loaded": loaded,
    }
    if loaded:
        meta = model.metrics or {}
        info.update(
            n_users=model.n_users,
            n_movies=model.n_movies,
            metrics=meta.get("metrics", {}),
            hyperparameters=meta.get("hyperparameters", {}),
            trained_at=meta.get("trained_at"),
        )
    return ModelInfoResponse(**info)


# =============================================================================
# Run with uvicorn (for development)
# =============================================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
