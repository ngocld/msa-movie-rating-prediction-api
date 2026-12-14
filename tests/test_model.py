"""
Unit tests for the model wrapper (app/model.py) and model loading at startup.
"""

import pickle

import pytest

import app.main as main_module
import app.model as model_module
from app.model import (
    ModelLoadError,
    ModelNotLoadedError,
    MovieRatingModel,
    PredictionError,
    PredictionResult,
    clip_rating,
)


# =============================================================================
# Loading
# =============================================================================
class TestModelLoading:
    def test_model_loads_successfully(self, model):
        assert model.is_loaded()
        assert model.n_users == 943
        assert model.n_movies == 1682

    def test_metrics_loaded(self, model):
        assert model.metrics["dataset"] == "MovieLens 100K"
        assert "cv_5fold_rmse" in model.metrics["metrics"]

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MovieRatingModel(str(tmp_path / "nope.pkl"))

    def test_corrupt_file_raises_model_load_error(self, tmp_path):
        bad = tmp_path / "corrupt.pkl"
        bad.write_bytes(b"this is not a pickle")
        with pytest.raises(ModelLoadError):
            MovieRatingModel(str(bad))

    def test_empty_file_raises_model_load_error(self, tmp_path):
        empty = tmp_path / "empty.pkl"
        empty.write_bytes(b"")
        with pytest.raises(ModelLoadError):
            MovieRatingModel(str(empty))

    def test_wrong_object_raises_model_load_error(self, tmp_path):
        wrong = tmp_path / "wrong.pkl"
        wrong.write_bytes(pickle.dumps({"not": "a model"}))
        with pytest.raises(ModelLoadError):
            MovieRatingModel(str(wrong))

    def test_missing_metrics_is_not_fatal(self, tmp_path):
        from app.config import MODEL_PATH

        copy = tmp_path / "svd_model.pkl"
        copy.write_bytes(open(MODEL_PATH, "rb").read())
        m = MovieRatingModel(str(copy))  # no metrics.json next to it
        assert m.is_loaded()
        assert m.metrics == {}

    def test_explicit_metrics_path(self, tmp_path):
        from app.config import MODEL_METRICS_PATH, MODEL_PATH

        m = MovieRatingModel(MODEL_PATH, metrics_path=MODEL_METRICS_PATH)
        assert m.metrics

    def test_startup_handles_missing_model(self, monkeypatch, tmp_path):
        """API must start (model=None) instead of crashing when the file is missing."""
        original = main_module.model

        def _missing(*_args, **_kwargs):
            return MovieRatingModel(str(tmp_path / "missing.pkl"))

        monkeypatch.setattr(main_module, "MovieRatingModel", _missing)
        try:
            main_module.load_model()
            assert main_module.model is None
        finally:
            main_module.model = original

    def test_get_model_singleton(self, monkeypatch):
        monkeypatch.setattr(model_module, "_model_instance", None)
        first = model_module.get_model()
        assert first is model_module.get_model()


# =============================================================================
# Prediction
# =============================================================================
class TestModelPrediction:
    def test_predict_returns_float_in_range(self, model):
        rating = model.predict("196", "242")
        assert isinstance(rating, float)
        assert 1.0 <= rating <= 5.0

    def test_predict_all_users_for_a_movie_in_range(self, model):
        ratings = [model.predict(str(u), "50") for u in range(1, 944)]
        assert all(1.0 <= r <= 5.0 for r in ratings)

    def test_predict_accepts_int_ids(self, model):
        assert model.predict(196, 242) == model.predict("196", "242")

    def test_predict_batch(self, model):
        pairs = [("196", "242"), ("186", "302"), ("22", "377")]
        assert model.predict_batch(pairs) == [model.predict(u, m) for u, m in pairs]

    def test_predict_batch_empty(self, model):
        assert model.predict_batch([]) == []

    def test_predict_with_details_known(self, model):
        result = model.predict_with_details("196", "242")
        assert isinstance(result, PredictionResult)
        assert result.is_known_user and result.is_known_movie
        assert result.is_fallback is False

    def test_predict_with_details_unknown(self, model):
        result = model.predict_with_details("unknown", "242")
        assert result.is_known_user is False
        assert result.is_fallback is True
        assert 1.0 <= result.rating <= 5.0

    def test_knows_user_and_movie(self, model):
        assert model.knows_user("1") and not model.knows_user("0")
        assert model.knows_movie("1682") and not model.knows_movie("1683")

    def test_predict_without_model_raises(self, model, monkeypatch):
        monkeypatch.setattr(model, "model", None)
        with pytest.raises(ModelNotLoadedError):
            model.predict("196", "242")

    def test_underlying_failure_raises_prediction_error(self, model, monkeypatch):
        def _fail(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(model.model, "predict", _fail)
        with pytest.raises(PredictionError):
            model.predict("196", "242")

    @pytest.mark.parametrize("raw", [7.3, 5.0001, 1e9])
    def test_estimate_above_range_is_clipped(self, model, monkeypatch, raw):
        """Even if the model returns an out-of-range estimate, API output stays in [1, 5]."""
        real_predict = model.model.predict

        def _fake(uid, iid, *args, **kwargs):
            return real_predict(uid, iid, *args, **kwargs)._replace(est=raw)

        monkeypatch.setattr(model.model, "predict", _fake)
        assert model.predict("196", "242") == 5.0


# =============================================================================
# Clipping helper
# =============================================================================
class TestClipRating:
    @pytest.mark.parametrize(
        "raw, expected",
        [(-3, 1.0), (0.2, 1.0), (1.0, 1.0), (3.14159, 3.14), (4.999, 5.0), (5.0, 5.0), (9.9, 5.0)],
    )
    def test_clip(self, raw, expected):
        assert clip_rating(raw) == expected

    def test_nan_raises(self):
        with pytest.raises(PredictionError):
            clip_rating(float("nan"))
