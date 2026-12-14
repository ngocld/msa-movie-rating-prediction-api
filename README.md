# Movie Rating Prediction API

**DDM501 – Lab 1: First ML Product**

A production-style ML service that predicts the rating (1.0 – 5.0) a user would give
to a movie. An SVD collaborative-filtering model trained on **MovieLens 100K** is
wrapped in a **FastAPI** REST API, containerized with **Docker**, covered by a
**pytest** suite and documented with **Swagger / OpenAPI**.

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

---

## Table of Contents

1. [Features](#1-features)
2. [Prerequisites](#2-prerequisites)
3. [Installation](#3-installation)
4. [Train the Model](#4-train-the-model)
5. [Run the API](#5-run-the-api)
6. [API Usage Examples](#6-api-usage-examples)
7. [Run with Docker](#7-run-with-docker)
8. [Running Tests](#8-running-tests)
9. [Project Structure](#9-project-structure)
10. [Model Performance](#10-model-performance)
11. [Configuration](#11-configuration)
12. [Troubleshooting](#12-troubleshooting)
13. [Team](#13-team)

---

## 1. Features

| Feature | Details |
|---|---|
| **ML model** | Matrix Factorization (SVD, `scikit-surprise`), 100 latent factors, evaluated with 5-fold CV + hold-out split |
| **Valid predictions** | Output is always clipped to **[1.0, 5.0]** and rounded to 2 decimals |
| **Cold start** | Unknown users / movies still get a prediction (global mean + known biases) and are flagged with `is_known_user` / `is_known_movie` |
| **REST API** | `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /model/info`, `GET /` |
| **Input validation** | Required fields, type checks, length 1–20, allowed characters `A-Z a-z 0-9 _ -`, unknown fields rejected, batch size 1–100 |
| **Error handling** | Uniform JSON error body `{"error": ..., "detail": ...}` with 404 / 405 / 422 / 500 / 503, no stack traces leaked |
| **Low latency** | Model loaded **once** at startup and kept in memory; server time exposed in the `X-Process-Time-Ms` header |
| **Docker** | `python:3.10-slim`, non-root user, layer caching, `.dockerignore`, **HEALTHCHECK** (Dockerfile + compose) |
| **Tests** | 97 pytest tests (happy path + edge cases + error paths), **99 % coverage** |
| **Docs** | Swagger UI at `/docs`, ReDoc at `/redoc`, every endpoint has a description, examples and documented error responses |
| **CI** | GitHub Actions: tests + coverage gate, Docker build, health check, smoke test |

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API information and links |
| `GET` | `/health` | Health check: `{"status": "healthy", "model_loaded": true}` |
| `GET` | `/model/info` | Model version, type, #users / #movies, hyper-parameters, RMSE / MAE |
| `POST` | `/predict` | Predict one rating |
| `POST` | `/predict/batch` | Predict up to 100 ratings in one request |
| `GET` | `/docs` | Swagger UI (interactive documentation) |
| `GET` | `/redoc` | ReDoc documentation |

### Error responses

All errors share the same body: `{"error": "<code>", "detail": <message or list of field errors>}`

| HTTP | `error` | When |
|---|---|---|
| 404 | `not_found` | Unknown route |
| 405 | `method_not_allowed` | Wrong HTTP method (e.g. `GET /predict`) |
| 422 | `validation_error` | Missing field, wrong type, empty / too long ID, special characters, extra field, malformed JSON, empty or >100 batch |
| 500 | `internal_error` | Unexpected error while predicting (details are logged, not returned) |
| 503 | `model_not_loaded` | Model file missing / corrupt; the API keeps running and `/health` reports `unhealthy` |

---

## 2. Prerequisites

- **Python 3.10** (same version as the Docker image; the model is a pickle file)
- **Docker** & **Docker Compose v2** (Docker Desktop on Windows / macOS)
- **Git**

---

## 3. Installation

```bash
git clone <your-repo-url>
cd ddm501-lab1-starter

# Create virtual environment with Python 3.10
python3.10 -m venv venv            # Windows: py -3.10 -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\activate

# Install dependencies (runtime + testing)
pip install -r requirements-dev.txt
```

- `requirements.txt` holds runtime dependencies only (installed in the Docker image).
- `requirements-dev.txt` adds `pytest`, `pytest-cov`, `httpx`.

---

## 4. Train the Model

> The trained model (`models/svd_model.pkl`, 4.7 MB) and its metrics
> (`models/metrics.json`) are **already committed**, so this step is optional.

```bash
# Downloads MovieLens 100K automatically (no interactive prompt)
python scripts/train_model.py

# ...or use a local copy of the dataset (zip, extracted folder or u.data)
python scripts/train_model.py --data data/ml-100k.zip
```

The script:
1. loads MovieLens 100K (100,000 ratings, 943 users, 1,682 movies),
2. runs 5-fold cross-validation (RMSE / MAE),
3. evaluates on an 80/20 hold-out split,
4. trains on the full dataset (`random_state=42`, reproducible),
5. saves `models/svd_model.pkl` and `models/metrics.json`.

---

## 5. Run the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **Swagger UI: <http://localhost:8000/docs>**

---

## 6. API Usage Examples

### Health check

```bash
curl http://localhost:8000/health
```
```json
{"status": "healthy", "model_loaded": true}
```

### Predict a rating

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "196", "movie_id": "242"}'
```
```json
{
  "user_id": "196",
  "movie_id": "242",
  "predicted_rating": 3.58,
  "model_version": "1.0.0",
  "is_known_user": true,
  "is_known_movie": true
}
```

### Cold start (unknown user)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "99999", "movie_id": "242"}'
```
```json
{"user_id": "99999", "movie_id": "242", "predicted_rating": 4.09, "model_version": "1.0.0",
 "is_known_user": false, "is_known_movie": true}
```

### Batch prediction

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"predictions": [{"user_id": "196", "movie_id": "242"}, {"user_id": "186", "movie_id": "302"}]}'
```
```json
{
  "predictions": [
    {"user_id": "196", "movie_id": "242", "predicted_rating": 3.58, "model_version": "1.0.0", "is_known_user": true, "is_known_movie": true},
    {"user_id": "186", "movie_id": "302", "predicted_rating": 3.84, "model_version": "1.0.0", "is_known_user": true, "is_known_movie": true}
  ],
  "total_count": 2
}
```

### Model information

```bash
curl http://localhost:8000/model/info
```
```json
{
  "model_version": "1.0.0",
  "model_type": "SVD (Collaborative Filtering)",
  "is_loaded": true,
  "n_users": 943,
  "n_movies": 1682,
  "rating_range": [1.0, 5.0],
  "metrics": {"cv_5fold_rmse": 0.935, "cv_5fold_mae": 0.7372, "holdout_rmse": 0.9352, "holdout_mae": 0.7375},
  "hyperparameters": {"n_factors": 100, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
  "trained_at": "2026-12-14T12:18:34+00:00"
}
```

### Validation error

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "<script>"}'
```
```json
{
  "error": "validation_error",
  "detail": [
    {"loc": ["body", "user_id"], "msg": "String should match pattern '^[A-Za-z0-9_-]+$'", "type": "string_pattern_mismatch"},
    {"loc": ["body", "movie_id"], "msg": "Field required", "type": "missing"}
  ]
}
```

### Windows PowerShell

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" `
  -Body '{"user_id": "196", "movie_id": "242"}'
```

### Python client

```python
import httpx

r = httpx.post("http://localhost:8000/predict", json={"user_id": "196", "movie_id": "242"})
r.raise_for_status()
print(r.json()["predicted_rating"])
```

---

## 7. Run with Docker

```bash
# Build and start in the background
docker compose up -d --build

# STATUS must show "(healthy)" (first check runs ~30s after start)
docker compose ps

# Logs / stop
docker compose logs -f api
docker compose down
```

Without compose:

```bash
docker build -t movie-rating-api .
docker run -d -p 8000:8000 --name movie-rating-api movie-rating-api
docker inspect --format "{{.State.Health.Status}}" movie-rating-api
```

**Health check** (Dockerfile `HEALTHCHECK` and compose `healthcheck`): every 30 s, timeout 10 s,
start period 5 s, 3 retries. It runs `scripts/healthcheck.py`, which is healthy only when
`GET /health` returns `{"status": "healthy"}` – i.e. the API is up **and** the model is loaded.
(Python is used instead of `curl` because `python:3.10-slim` does not ship `curl`.)

**docker-compose.yml**: service `api`, port `8000:8000`, volume `./models:/app/models:ro`
(swap in a retrained model without rebuilding), `MODEL_PATH=/app/models/svd_model.pkl`,
`restart: unless-stopped`.

---

## 8. Running Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage report (terminal + HTML in htmlcov/)
pytest tests/ -v --cov=app --cov-report=term-missing --cov-report=html
```

Current result: **97 passed, 99 % coverage**.

| Test group | File | What is covered |
|---|---|---|
| Health / root / info | `test_api.py` | 200 status, response format, healthy vs. unhealthy, metrics |
| Predict – happy path | `test_api.py` | valid input, response format, range 1–5, 2 decimals, determinism, integer IDs, whitespace stripping, latency header |
| Predict – edge cases | `test_api.py` | missing fields, empty body, no body, unknown user / movie / both, special characters & injection strings, empty / blank / too-long IDs, wrong types, extra fields, malformed JSON, wrong method, unknown route |
| Error paths | `test_api.py` | model not loaded → 503, prediction failure / unexpected exception → 500 without leaking details |
| Batch | `test_api.py` | multiple items, order preserved, equals single prediction, empty list, max size, >100 items, invalid item, model not loaded |
| API docs | `test_api.py` | Swagger UI served, every endpoint documented, examples and error responses in OpenAPI |
| Model wrapper | `test_model.py` | load success, missing / corrupt / empty / wrong-type file, missing metrics, startup without model, singleton, predict / batch, known vs. unknown, clipping of out-of-range estimates, NaN |

Fixtures live in `tests/conftest.py`. The `client` fixture uses `TestClient` as a context manager
so that the app's lifespan (model loading) really runs.

---

## 9. Project Structure

```
ddm501-lab1-starter/
├── .github/workflows/ci.yml  # CI: tests + Docker build + health check
├── app/
│   ├── __init__.py
│   ├── config.py             # Settings (env-overridable)
│   ├── main.py               # FastAPI app: endpoints, error handlers, lifespan
│   ├── model.py              # Model loading, prediction, clipping, errors
│   └── schemas.py            # Pydantic request/response models + validation
├── models/
│   ├── svd_model.pkl         # Trained SVD model (committed deliverable)
│   └── metrics.json          # Evaluation metrics + training metadata
├── scripts/
│   ├── train_model.py        # Train, evaluate and save the model
│   └── healthcheck.py        # Container health check (no curl needed)
├── tests/
│   ├── conftest.py           # Shared fixtures
│   ├── test_api.py           # API tests
│   └── test_model.py         # Model wrapper tests
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── pytest.ini
├── requirements.txt          # Runtime dependencies
├── requirements-dev.txt      # + test dependencies
└── README.md
```

---

## 10. Model Performance

| Metric | Value |
|---|---|
| 5-fold CV RMSE | **0.9350** (± 0.0036) |
| 5-fold CV MAE | **0.7372** (± 0.0026) |
| Hold-out (80/20) RMSE | 0.9352 |
| Hold-out (80/20) MAE | 0.7375 |
| Global mean rating | 3.53 |

Hyper-parameters: `n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42`.
These numbers match the published Surprise benchmark for SVD on ML-100K (RMSE ≈ 0.934).

**Latency** (Docker container, measured with 300 sequential requests to `POST /predict`):

| Measure | Value |
|---|---|
| Server time (`X-Process-Time-Ms` header), p50 | **0.89 ms** (max 1.25 ms) |
| Client round-trip, p50 / p95 / p99 | 8.4 ms / 10.4 ms / 14.9 ms |
| Raw model call (`model.predict`) | ~0.005 ms |

Low latency comes from loading the model **once** at startup (lifespan) and keeping it in
memory; prediction endpoints are sync functions run in FastAPI's thread pool so the event
loop is never blocked.

---

## 11. Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/svd_model.pkl` | Path to the model file |
| `MODEL_METRICS_PATH` | `metrics.json` next to the model | Metrics file shown by `/model/info` |
| `MODEL_VERSION` | `1.0.0` | Version reported in responses |
| `MAX_BATCH_SIZE` | `100` | Max items per `/predict/batch` request |
| `LOG_LEVEL` | `INFO` | Logging level |
| `ML100K_PATH` | – | Local dataset for `train_model.py` (same as `--data`) |

---

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| `Microsoft Visual C++ 14.0 or greater is required` when installing `scikit-surprise` | Use the pinned `scikit-surprise==1.1.5`, which ships prebuilt wheels, and Python 3.10 |
| `CERTIFICATE_VERIFY_FAILED` when downloading the dataset | Download `https://files.grouplens.org/datasets/movielens/ml-100k.zip` with a browser and run `python scripts/train_model.py --data ml-100k.zip` |
| `/health` returns `"unhealthy"` / `/predict` returns 503 | `models/svd_model.pkl` is missing – run `python scripts/train_model.py` |
| Container stays `(health: starting)` | Normal for the first ~30 s (health check interval) |
| Slow requests to `localhost` on Windows | Use `127.0.0.1` (Windows tries IPv6 `::1` first) |
| Port 8000 already in use | Change the host port in `docker-compose.yml`, e.g. `"8080:8000"` |

---

## 13. Team

| Member | Student ID | Responsibilities |
|---|---|---|
| _Name 1_ | _ID_ | ML model & training script |
| _Name 2_ | _ID_ | REST API & validation |
| _Name 3_ | _ID_ | Docker & CI |
| _Name 4_ | _ID_ | Tests & documentation |
