import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.api import config, service
from src.api.main import app


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    n_rows = 80
    regions = ["us", "gb", "de", "fr"]
    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "region": [regions[i % len(regions)] for i in range(n_rows)],
        "rank": rng.integers(1, 200, size=n_rows).astype(float),
        "show_media_type": ["audio"] * n_rows,
        "year": [2025] * n_rows,
        "month": [5] * n_rows,
        "dow": [i % 7 for i in range(n_rows)],
        "is_weekend": [int((i % 7) >= 5) for i in range(n_rows)],
        "episode_age_days": rng.integers(1, 100, size=n_rows),
        "show_n_records": rng.integers(5, 50, size=n_rows),
        "show_median_duration": rng.integers(
            600_000, 3_600_000, size=n_rows
        ).astype(float),
        "duration_dev_show": rng.normal(0, 1000, size=n_rows),
        "region_median_duration": rng.integers(
            900_000, 2_400_000, size=n_rows
        ).astype(float),
        "duration_ms": rng.integers(300_000, 5_000_000, size=n_rows),
        "show_total_episodes": rng.integers(10, 500, size=n_rows),
        "explicit": [int(i % 3 == 0) for i in range(n_rows)],
        "desc_len_chars": rng.integers(10, 300, size=n_rows),
        "name_len_chars": rng.integers(5, 80, size=n_rows),
        "show_name_len_chars": rng.integers(5, 80, size=n_rows),
        "n_urls": [0] * n_rows,
        "n_handles": [0] * n_rows,
        "n_promo": [0] * n_rows,
        "has_entity": [0] * n_rows,
        "languages_freq": [0.5] * n_rows,
        "publisher_freq": [0.05] * n_rows,
    })

    features_file = tmp_path / "features.parquet"
    df.to_parquet(features_file, index=False)

    api_num_cols = [
        "year",
        "month",
        "dow",
        "is_weekend",
        "duration_ms",
        "show_total_episodes",
        "explicit",
        "desc_len_chars",
        "n_urls",
        "n_handles",
        "n_promo",
        "has_entity",
    ]
    api_cat_cols = ["region"]

    X_small = df[api_num_cols + api_cat_cols]
    y_small = df["rank"].to_numpy()

    preprocessor = ColumnTransformer([
        ("num", "passthrough", api_num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), api_cat_cols),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DummyRegressor(strategy="median")),
    ])

    model.fit(X_small, y_small)

    model_file = tmp_path / "model.joblib"
    joblib.dump(model, model_file)

    importance_rows = [
        {"feature": "show_n_records", "importance": 11.8},
        {"feature": "episode_age_days", "importance": 5.1},
        {"feature": "languages_freq", "importance": 1.6},
        {"feature": "show_total_episodes", "importance": 1.2},
        {"feature": "region_median_duration", "importance": 0.9},
        {"feature": "duration_ms", "importance": 0.4},
    ]

    importance_file = tmp_path / "importance.json"
    importance_file.write_text(
        json.dumps(importance_rows, ensure_ascii=False),
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "FEATURES_PATH", features_file)
    monkeypatch.setattr(config, "API_MODEL_PATH", model_file)
    monkeypatch.setattr(config, "IMPORTANCE_PATH", importance_file)

    service._STATE["model_loaded"] = False
    service._STATE["model"] = None

    return {
        "tmp_path": tmp_path,
        "features_path": features_file,
        "model_path": model_file,
        "importance_path": importance_file,
        "rows": n_rows,
    }


@pytest.fixture
def client(api_env):
    with TestClient(app) as test_client:
        yield test_client