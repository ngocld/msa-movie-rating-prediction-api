# =============================================================================
# Dockerfile for Movie Rating Prediction API
# DDM501 - Lab 1: First ML Product
#
# Build:  docker build -t movie-rating-api .
# Run:    docker run -p 8000:8000 movie-rating-api
# =============================================================================

# -----------------------------------------------------------------------------
# Base image (same Python version used to train the model)
# -----------------------------------------------------------------------------
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_PATH=/app/models/svd_model.pkl \
    PORT=8000

# -----------------------------------------------------------------------------
# 1. Working directory
# -----------------------------------------------------------------------------
WORKDIR /app

# -----------------------------------------------------------------------------
# 2. Dependencies first (layer is cached until requirements.txt changes)
#    scikit-surprise 1.1.5 ships manylinux wheels -> no compiler needed
# -----------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# 3. Application code + trained model (see .dockerignore for exclusions)
#    Run as a non-root user for security
# -----------------------------------------------------------------------------
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser models/ ./models/
COPY --chown=appuser:appuser scripts/healthcheck.py ./scripts/healthcheck.py
USER appuser

# -----------------------------------------------------------------------------
# 4. Expose port
# -----------------------------------------------------------------------------
EXPOSE 8000

# -----------------------------------------------------------------------------
# 5. Health check
#    every 30s, timeout 10s, start after 5s, unhealthy after 3 failures.
#    Healthy only if /health returns {"status": "healthy"} (model loaded).
#    Python script instead of curl: python:3.10-slim does not include curl.
# -----------------------------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD ["python", "scripts/healthcheck.py"]

# -----------------------------------------------------------------------------
# 6. Startup command
# -----------------------------------------------------------------------------
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
