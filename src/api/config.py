import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

FEATURES_PATH = Path(
    os.getenv("FEATURES_PATH", BASE_DIR / "data" / "processed" / "features.parquet")
)
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", BASE_DIR / "models" / "regressor.joblib")
)
IMPORTANCE_PATH = Path(
    os.getenv("IMPORTANCE_PATH", BASE_DIR / "models" / "importance.json")
)
CLASSIFIER_MODEL_PATH = Path(
    os.getenv("CLASSIFIER_MODEL_PATH", BASE_DIR / "models" / "classifier.joblib")
)
IMPORTANCE_CLASSIFIER_PATH = Path(
    os.getenv(
        "IMPORTANCE_CLASSIFIER_PATH",
        BASE_DIR / "models" / "importance_classifier.json",
    )
)

API_MODEL_PATH = Path(
    os.getenv("API_MODEL_PATH", BASE_DIR / "models" / "api_regressor.joblib")
)

MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")