"""
Script to train and save the movie rating prediction model.

This script:
1. Downloads the MovieLens 100K dataset (non-interactive)
2. Evaluates an SVD model with 5-fold cross-validation
3. Evaluates it on an 80/20 hold-out split
4. Trains on the full dataset and saves the model to disk
5. Saves evaluation metrics to models/metrics.json (served by GET /model/info)

Usage:
    python scripts/train_model.py                     # auto-download dataset
    python scripts/train_model.py --data ml-100k.zip  # use a local copy
    (--data also accepts the extracted folder or the u.data file;
     the ML100K_PATH environment variable works the same way)
"""

import argparse
import json
import os
import pickle
import platform
import random
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import surprise
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import cross_validate, train_test_split

# Optional: on corporate networks with TLS inspection, use the OS certificate
# store so the dataset download is still verified (pip install truststore).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

# Reproducibility
RANDOM_STATE = 42

# SVD hyper-parameters
HYPERPARAMS = {
    "n_factors": 100,   # Number of latent factors
    "n_epochs": 20,     # Number of training epochs
    "lr_all": 0.005,    # Learning rate
    "reg_all": 0.02,    # Regularization term
}

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "svd_model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_model() -> SVD:
    """Create a new SVD model with fixed hyper-parameters and seed."""
    return SVD(random_state=RANDOM_STATE, **HYPERPARAMS)


def resolve_u_data(path: Path) -> Path:
    """Return the path of ``u.data`` from a zip file, a folder or the file itself."""
    if path.is_file() and path.suffix.lower() == ".zip":
        DATA_DIR.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(DATA_DIR)
        path = DATA_DIR
    if path.is_dir():
        for candidate in (path / "u.data", path / "ml-100k" / "u.data"):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"u.data not found in {path}")
    if path.is_file():
        return path
    raise FileNotFoundError(f"Dataset not found: {path}")


def load_data(data_path: Optional[str]) -> Dataset:
    """Load MovieLens 100K from a local copy, or download it automatically."""
    if data_path:
        u_data = resolve_u_data(Path(data_path))
        print(f"      Using local file: {u_data}")
        # Reader('ml-100k') = same format/IDs as Dataset.load_builtin('ml-100k')
        return Dataset.load_from_file(str(u_data), reader=Reader("ml-100k"))
    # prompt=False -> download without asking y/n (required for Docker / CI)
    return Dataset.load_builtin("ml-100k", prompt=False)


def main() -> None:
    """Main function to train and save the model."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data",
        default=os.getenv("ML100K_PATH"),
        help="Local ml-100k.zip, extracted folder or u.data (default: download)",
    )
    args = parser.parse_args()

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    print("=" * 60)
    print("Movie Rating Prediction Model Training")
    print("=" * 60)

    MODELS_DIR.mkdir(exist_ok=True)

    # ==========================================================================
    # Step 1: Load data
    # ==========================================================================
    print("\n[1/5] Loading MovieLens 100K dataset...")
    data = load_data(args.data)
    full_trainset = data.build_full_trainset()
    print("      Dataset loaded successfully!")
    print(f"      - Ratings: {full_trainset.n_ratings:,}")
    print(f"      - Users:   {full_trainset.n_users:,}")
    print(f"      - Movies:  {full_trainset.n_items:,}")

    # ==========================================================================
    # Step 2: Cross-validation
    # ==========================================================================
    print("\n[2/5] Performing 5-fold cross-validation...")
    cv_results = cross_validate(
        build_model(), data, measures=["RMSE", "MAE"], cv=5, verbose=True
    )
    cv_rmse = float(np.mean(cv_results["test_rmse"]))
    cv_mae = float(np.mean(cv_results["test_mae"]))
    print(f"\n      Mean RMSE: {cv_rmse:.4f}")
    print(f"      Mean MAE:  {cv_mae:.4f}")

    # ==========================================================================
    # Step 3: Hold-out evaluation (80/20)
    # ==========================================================================
    print("\n[3/5] Hold-out evaluation (80% train / 20% test)...")
    trainset, testset = train_test_split(data, test_size=0.2, random_state=RANDOM_STATE)
    holdout_model = build_model()
    holdout_model.fit(trainset)
    predictions = holdout_model.test(testset)
    holdout_rmse = float(accuracy.rmse(predictions, verbose=False))
    holdout_mae = float(accuracy.mae(predictions, verbose=False))
    print(f"      Test RMSE: {holdout_rmse:.4f}")
    print(f"      Test MAE:  {holdout_mae:.4f}")

    # ==========================================================================
    # Step 4: Train on full dataset
    # ==========================================================================
    print("\n[4/5] Training on full dataset...")
    model = build_model()
    model.fit(full_trainset)
    print("      Training completed!")

    # ==========================================================================
    # Step 5: Save model + metrics
    # ==========================================================================
    print(f"\n[5/5] Saving model to {MODEL_PATH} ...")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    metrics = {
        "algorithm": "SVD (Matrix Factorization, Collaborative Filtering)",
        "dataset": "MovieLens 100K",
        "n_ratings": full_trainset.n_ratings,
        "n_users": full_trainset.n_users,
        "n_movies": full_trainset.n_items,
        "rating_scale": list(full_trainset.rating_scale),
        "global_mean": round(float(full_trainset.global_mean), 4),
        "hyperparameters": HYPERPARAMS,
        "random_state": RANDOM_STATE,
        "metrics": {
            "cv_5fold_rmse": round(cv_rmse, 4),
            "cv_5fold_mae": round(cv_mae, 4),
            "holdout_rmse": round(holdout_rmse, 4),
            "holdout_mae": round(holdout_mae, 4),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "surprise_version": surprise.__version__,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    size_mb = MODEL_PATH.stat().st_size / 1024 / 1024
    print(f"      Model saved ({size_mb:.1f} MB)")
    print(f"      Metrics saved to {METRICS_PATH}")

    # ==========================================================================
    # Sanity check
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Testing the model...")
    print("=" * 60)
    test_user, test_movie = "196", "242"
    prediction = model.predict(test_user, test_movie)
    print("\nSample prediction:")
    print(f"  User ID:           {test_user}")
    print(f"  Movie ID:          {test_movie}")
    print(f"  Predicted Rating:  {prediction.est:.2f}")
    assert 1.0 <= prediction.est <= 5.0, "Prediction out of range!"

    print("\n" + "=" * 60)
    print("Training complete! You can now run the API.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Start the API: uvicorn app.main:app --reload")
    print("  2. Open docs:     http://localhost:8000/docs")
    print("  3. Test predict:  POST /predict with user_id and movie_id")


if __name__ == "__main__":
    main()
