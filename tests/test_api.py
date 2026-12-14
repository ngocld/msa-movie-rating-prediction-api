"""
Unit tests for Movie Rating Prediction API.

Run tests with:
    pytest tests/ -v
    pytest tests/ -v --cov=app --cov-report=html

Fixtures (``client``, ``no_model``, ``broken_model``) live in conftest.py.
"""

import pytest

VALID = {"user_id": "196", "movie_id": "242"}


def assert_error(response, status_code: int, error_code: str):
    """Every error response must use the uniform {"error", "detail"} body."""
    assert response.status_code == status_code
    body = response.json()
    assert body["error"] == error_code
    assert "detail" in body


# =============================================================================
# Health Check Tests
# =============================================================================
class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check_returns_200(self, client):
        """Test that health endpoint returns 200 status code."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_check_response_format(self, client):
        """Test that health response has correct format."""
        data = client.get("/health").json()

        assert "status" in data
        assert "model_loaded" in data
        assert isinstance(data["status"], str)
        assert isinstance(data["model_loaded"], bool)

    def test_health_is_healthy_when_model_loaded(self, client):
        data = client.get("/health").json()
        assert data == {"status": "healthy", "model_loaded": True}

    def test_health_is_unhealthy_without_model(self, no_model):
        data = no_model.get("/health").json()
        assert data == {"status": "unhealthy", "model_loaded": False}


# =============================================================================
# Root Endpoint Tests
# =============================================================================
class TestRootEndpoint:
    """Tests for the / endpoint."""

    def test_root_returns_200(self, client):
        """Test that root endpoint returns 200 status code."""
        assert client.get("/").status_code == 200

    def test_root_contains_api_info(self, client):
        """Test that root response contains API information."""
        data = client.get("/").json()

        assert "name" in data
        assert "version" in data
        assert "docs" in data


# =============================================================================
# Prediction Endpoint Tests (happy path + validation)
# =============================================================================
class TestPredictEndpoint:
    """Tests for the /predict endpoint."""

    def test_predict_valid_input(self, client):
        """Test prediction with valid input."""
        response = client.post("/predict", json=VALID)
        assert response.status_code == 200
        data = response.json()
        assert "predicted_rating" in data
        assert 1.0 <= data["predicted_rating"] <= 5.0

    def test_predict_response_format(self, client):
        """Test that prediction response has correct format."""
        data = client.post("/predict", json=VALID).json()

        assert data["user_id"] == "196"
        assert data["movie_id"] == "242"
        assert isinstance(data["predicted_rating"], float)
        assert data["model_version"] == "1.0.0"
        assert data["is_known_user"] is True
        assert data["is_known_movie"] is True

    def test_predict_rating_has_two_decimals(self, client):
        rating = client.post("/predict", json=VALID).json()["predicted_rating"]
        assert round(rating, 2) == rating

    def test_predict_is_deterministic(self, client):
        first = client.post("/predict", json=VALID).json()
        second = client.post("/predict", json=VALID).json()
        assert first == second

    @pytest.mark.parametrize(
        "user_id, movie_id",
        [("1", "1"), ("943", "1682"), ("13", "100"), ("405", "56"), ("655", "286")],
    )
    def test_predict_range_for_many_pairs(self, client, user_id, movie_id):
        response = client.post("/predict", json={"user_id": user_id, "movie_id": movie_id})
        assert response.status_code == 200
        assert 1.0 <= response.json()["predicted_rating"] <= 5.0

    def test_predict_accepts_integer_ids(self, client):
        """Numeric IDs are converted to strings."""
        response = client.post("/predict", json={"user_id": 196, "movie_id": 242})
        assert response.status_code == 200
        assert response.json()["user_id"] == "196"
        assert response.json() == client.post("/predict", json=VALID).json()

    def test_predict_strips_whitespace(self, client):
        response = client.post("/predict", json={"user_id": "  196 ", "movie_id": "242 "})
        assert response.status_code == 200
        assert response.json()["user_id"] == "196"

    def test_predict_returns_latency_header(self, client):
        response = client.post("/predict", json=VALID)
        assert float(response.headers["X-Process-Time-Ms"]) >= 0

    def test_predict_missing_user_id(self, client):
        """Test prediction with missing user_id."""
        response = client.post("/predict", json={"movie_id": "242"})
        assert_error(response, 422, "validation_error")
        assert response.json()["detail"][0]["loc"] == ["body", "user_id"]

    def test_predict_missing_movie_id(self, client):
        """Test prediction with missing movie_id."""
        response = client.post("/predict", json={"user_id": "196"})
        assert_error(response, 422, "validation_error")
        assert response.json()["detail"][0]["loc"] == ["body", "movie_id"]

    def test_predict_empty_body(self, client):
        """Test prediction with empty request body."""
        response = client.post("/predict", json={})
        assert_error(response, 422, "validation_error")
        assert len(response.json()["detail"]) == 2


# =============================================================================
# Edge Case Tests
# =============================================================================
class TestEdgeCases:
    """Edge case tests."""

    def test_predict_unknown_user(self, client):
        """Unknown user -> still a valid prediction (cold start), flagged."""
        response = client.post("/predict", json={"user_id": "99999", "movie_id": "242"})
        assert response.status_code == 200
        data = response.json()
        assert 1.0 <= data["predicted_rating"] <= 5.0
        assert data["is_known_user"] is False
        assert data["is_known_movie"] is True

    def test_predict_unknown_movie(self, client):
        """Unknown movie -> still a valid prediction (cold start), flagged."""
        response = client.post("/predict", json={"user_id": "196", "movie_id": "99999"})
        assert response.status_code == 200
        data = response.json()
        assert 1.0 <= data["predicted_rating"] <= 5.0
        assert data["is_known_user"] is True
        assert data["is_known_movie"] is False

    def test_predict_unknown_user_and_movie_returns_global_mean(self, client, model):
        response = client.post("/predict", json={"user_id": "u_new", "movie_id": "m_new"})
        assert response.status_code == 200
        data = response.json()
        assert data["is_known_user"] is False and data["is_known_movie"] is False
        assert data["predicted_rating"] == round(model.model.trainset.global_mean, 2)

    @pytest.mark.parametrize(
        "bad_id",
        ["<script>", "196; DROP TABLE", "../../etc", "19 6", "196!", "🎬", "' OR 1=1 --"],
    )
    def test_predict_special_characters_in_id(self, client, bad_id):
        """Test prediction with special characters in IDs."""
        response = client.post("/predict", json={"user_id": bad_id, "movie_id": "242"})
        assert_error(response, 422, "validation_error")

    @pytest.mark.parametrize("bad_id", ["", "   "])
    def test_predict_empty_or_blank_id(self, client, bad_id):
        response = client.post("/predict", json={"user_id": "196", "movie_id": bad_id})
        assert_error(response, 422, "validation_error")

    def test_predict_id_too_long(self, client):
        response = client.post("/predict", json={"user_id": "1" * 21, "movie_id": "242"})
        assert_error(response, 422, "validation_error")

    def test_predict_id_max_length_ok(self, client):
        response = client.post("/predict", json={"user_id": "1" * 20, "movie_id": "242"})
        assert response.status_code == 200

    @pytest.mark.parametrize("bad_value", [None, True, 1.5, [], {}, ["196"]])
    def test_predict_wrong_types(self, client, bad_value):
        response = client.post("/predict", json={"user_id": bad_value, "movie_id": "242"})
        assert_error(response, 422, "validation_error")

    def test_predict_extra_field_rejected(self, client):
        response = client.post("/predict", json={**VALID, "rating": 5})
        assert_error(response, 422, "validation_error")

    def test_predict_malformed_json(self, client):
        response = client.post(
            "/predict", content=b'{"user_id": "196",', headers={"Content-Type": "application/json"}
        )
        assert_error(response, 422, "validation_error")

    def test_predict_no_body(self, client):
        assert_error(client.post("/predict"), 422, "validation_error")

    def test_predict_body_is_list(self, client):
        assert_error(client.post("/predict", json=[VALID]), 422, "validation_error")

    def test_predict_wrong_method(self, client):
        assert_error(client.get("/predict"), 405, "method_not_allowed")

    def test_unknown_route(self, client):
        assert_error(client.get("/does-not-exist"), 404, "not_found")

    def test_predict_model_not_loaded(self, no_model):
        """Model missing -> 503 instead of a crash."""
        assert_error(no_model.post("/predict", json=VALID), 503, "model_not_loaded")

    def test_predict_internal_error(self, broken_model):
        """Prediction failure -> 500 without leaking internals."""
        response = broken_model.post("/predict", json=VALID)
        assert_error(response, 500, "internal_error")
        assert "boom" not in response.text

    def test_predict_unexpected_exception(self, client, monkeypatch):
        """Any unhandled exception -> uniform 500 body, no stack trace."""
        from fastapi.testclient import TestClient

        import app.main as main_module

        class _Crash:
            def is_loaded(self):
                return True

            def predict_with_details(self, *_):
                raise RuntimeError("secret internal detail")

        monkeypatch.setattr(main_module, "model", _Crash())
        response = TestClient(main_module.app, raise_server_exceptions=False).post(
            "/predict", json=VALID
        )
        assert_error(response, 500, "internal_error")
        assert "secret" not in response.text

    def test_predict_model_unloaded_during_request(self, client, monkeypatch):
        import app.main as main_module
        from app.model import ModelNotLoadedError

        class _Unloaded:
            def is_loaded(self):
                return True

            def predict_with_details(self, *_):
                raise ModelNotLoadedError("gone")

        monkeypatch.setattr(main_module, "model", _Unloaded())
        assert_error(client.post("/predict", json=VALID), 503, "model_not_loaded")


# =============================================================================
# Model Info Endpoint Tests
# =============================================================================
class TestModelInfoEndpoint:
    """Tests for the /model/info endpoint."""

    def test_model_info_returns_200(self, client):
        """Test that model info endpoint returns 200."""
        assert client.get("/model/info").status_code == 200

    def test_model_info_contains_version(self, client):
        """Test that model info contains version."""
        data = client.get("/model/info").json()
        assert data["model_version"] == "1.0.0"
        assert data["model_type"].startswith("SVD")
        assert data["is_loaded"] is True

    def test_model_info_contains_metrics(self, client):
        data = client.get("/model/info").json()
        assert data["n_users"] == 943
        assert data["n_movies"] == 1682
        assert data["rating_range"] == [1.0, 5.0]
        for key in ("cv_5fold_rmse", "cv_5fold_mae", "holdout_rmse", "holdout_mae"):
            assert 0 < data["metrics"][key] < 1.5
        assert data["hyperparameters"]["n_factors"] == 100

    def test_model_info_without_model(self, no_model):
        data = no_model.get("/model/info").json()
        assert data["is_loaded"] is False
        assert data["metrics"] == {}


# =============================================================================
# Batch Prediction Tests
# =============================================================================
class TestBatchPredictEndpoint:
    """Tests for the /predict/batch endpoint."""

    def test_batch_predict_multiple_items(self, client):
        """Test batch prediction with multiple items."""
        items = [
            {"user_id": "196", "movie_id": "242"},
            {"user_id": "186", "movie_id": "302"},
            {"user_id": "99999", "movie_id": "1"},
        ]
        response = client.post("/predict/batch", json={"predictions": items})
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 3
        assert [(p["user_id"], p["movie_id"]) for p in data["predictions"]] == [
            (i["user_id"], i["movie_id"]) for i in items
        ]
        assert all(1.0 <= p["predicted_rating"] <= 5.0 for p in data["predictions"])

    def test_batch_matches_single_predictions(self, client):
        single = client.post("/predict", json=VALID).json()
        batch = client.post("/predict/batch", json={"predictions": [VALID]}).json()
        assert batch["predictions"][0] == single

    def test_batch_predict_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post("/predict/batch", json={"predictions": []})
        assert_error(response, 422, "validation_error")

    def test_batch_predict_max_size(self, client):
        items = [{"user_id": str(u), "movie_id": "1"} for u in range(1, 101)]
        response = client.post("/predict/batch", json={"predictions": items})
        assert response.status_code == 200
        assert response.json()["total_count"] == 100

    def test_batch_predict_too_many_items(self, client):
        items = [{"user_id": "1", "movie_id": "1"}] * 101
        response = client.post("/predict/batch", json={"predictions": items})
        assert_error(response, 422, "validation_error")

    def test_batch_predict_invalid_item(self, client):
        items = [VALID, {"user_id": "<bad>", "movie_id": "1"}]
        response = client.post("/predict/batch", json={"predictions": items})
        assert_error(response, 422, "validation_error")
        assert response.json()["detail"][0]["loc"][:3] == ["body", "predictions", 1]

    def test_batch_predict_missing_key(self, client):
        assert_error(client.post("/predict/batch", json={}), 422, "validation_error")

    def test_batch_predict_model_not_loaded(self, no_model):
        response = no_model.post("/predict/batch", json={"predictions": [VALID]})
        assert_error(response, 503, "model_not_loaded")


# =============================================================================
# API documentation (Swagger / OpenAPI)
# =============================================================================
class TestApiDocs:
    """The rubric requires complete Swagger docs."""

    def test_swagger_ui_available(self, client):
        response = client.get("/docs")
        assert response.status_code == 200
        assert "swagger" in response.text.lower()

    def test_openapi_documents_all_endpoints(self, client):
        spec = client.get("/openapi.json").json()
        for path in ("/", "/health", "/model/info", "/predict", "/predict/batch"):
            assert path in spec["paths"]
        for path, methods in spec["paths"].items():
            for method, operation in methods.items():
                assert operation.get("description"), f"{method.upper()} {path} has no docstring"

    def test_openapi_has_examples_and_error_responses(self, client):
        spec = client.get("/openapi.json").json()
        schemas = spec["components"]["schemas"]
        assert schemas["PredictionRequest"]["examples"][0] == VALID
        responses = spec["paths"]["/predict"]["post"]["responses"]
        assert {"200", "422", "500", "503"} <= set(responses)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
