import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.api import config
from src.features import entity_counts

_STATE: dict[str, Any] = {
    "features_df": None,
    "model": None,
    "importance": [],
    "features_loaded": False,
    "model_loaded": False,
    "importance_loaded": False,
    "model_version": config.MODEL_VERSION,
}


def load(
    features_path: Path | str | None = None,
    model_path: Path | str | None = None,
    importance_path: Path | str | None = None,
) -> None:
  """Читает витрину, файл модели и файл важности признаков.

  Не падает, если файл модели отсутствует.
  """
  f_path = (
      Path(features_path) if features_path is not None else config.FEATURES_PATH
  )
  m_path = Path(model_path) if model_path is not None else config.API_MODEL_PATH
  i_path = (
      Path(importance_path)
      if importance_path is not None
      else config.IMPORTANCE_PATH
  )

  if f_path.exists():
    _STATE["features_df"] = pd.read_parquet(f_path)
    _STATE["features_loaded"] = True
  else:
    _STATE["features_df"] = None
    _STATE["features_loaded"] = False

  if m_path.exists():
    _STATE["model"] = joblib.load(m_path)
    _STATE["model_loaded"] = True
  else:
    _STATE["model"] = None
    _STATE["model_loaded"] = False

  if i_path.exists():
    with i_path.open("r", encoding="utf-8") as fh:
      data = json.load(fh)
    _STATE["importance"] = data if isinstance(data, list) else []
    _STATE["importance_loaded"] = True
  else:
    _STATE["importance"] = []
    _STATE["importance_loaded"] = False


def model_ready() -> bool:
  return bool(_STATE["model_loaded"] and _STATE["model"] is not None)


def health() -> dict[str, Any]:
  df = _STATE["features_df"]
  rows_count = int(len(df)) if df is not None else 0

  all_loaded = (
      _STATE["features_loaded"]
      and _STATE["model_loaded"]
      and _STATE["importance_loaded"]
  )

  return {
      "status": "ok" if all_loaded else "degraded",
      "model_loaded": bool(_STATE["model_loaded"]),
      "features_rows": rows_count,
      "model_version": _STATE["model_version"],
  }

def _find_group_column(df: pd.DataFrame) -> str | None:
  for col in ("region", "group"):
    if col in df.columns:
      return col
  return None


def _find_target_column(df: pd.DataFrame) -> str | None:
  for col in ("rank", "target", "y"):
    if col in df.columns:
      return col
  return None


def group_stats(name: str) -> dict[str, Any] | None:
  """Считает статистику по группе; возвращает None, если группа не найдена."""
  df: pd.DataFrame | None = _STATE["features_df"]
  if df is None or df.empty:
    return None

  group_col = _find_group_column(df)
  if group_col is None:
    return None

  mask = df[group_col].astype(str) == str(name)
  part = df.loc[mask]
  if part.empty:
    return None

  target_col = _find_target_column(part)
  median_val: float | None = None
  mean_val: float | None = None

  if target_col is not None:
    s = pd.to_numeric(part[target_col], errors="coerce").dropna()
    if not s.empty:
      med = float(s.median())
      mn = float(s.mean())
      median_val = None if math.isnan(med) else round(med, 4)
      mean_val = None if math.isnan(mn) else round(mn, 4)
    missing_share = float(
        pd.to_numeric(part[target_col], errors="coerce").isna().mean()
    )
  else:
    missing_share = float(part.isna().mean().mean())

  return {
      "group": str(name),
      "count": int(len(part)),
      "median": median_val,
      "mean": mean_val,
      "missing_share": round(missing_share, 4),
  }


def top_features(limit: int = 10) -> dict[str, Any]:
  """Возвращает до limit записей важности признаков."""
  raw_items: list[dict[str, Any]] = _STATE["importance"] or []
  trimmed = raw_items[:limit]
  items = [
      {
          "feature": str(row.get("feature", "")),
          "importance": float(row.get("importance", 0.0)),
      }
      for row in trimmed
  ]
  return {
      "items": items,
      "limit": limit,
  }


def _median_from_df(df: pd.DataFrame | None, col: str) -> float | None:
  if df is None or df.empty or col not in df.columns:
    return None
  s = pd.to_numeric(df[col], errors="coerce").dropna()
  if s.empty:
    return None
  val = float(s.median())
  return None if math.isnan(val) else val


def _mode_str_from_df(
    df: pd.DataFrame | None, col: str, fallback: str
) -> str:
  if df is None or df.empty or col not in df.columns:
    return fallback
  s = df[col].dropna().astype(str)
  if s.empty:
    return fallback
  mode_vals = s.mode()
  return str(mode_vals.iloc[0]) if not mode_vals.empty else fallback



def _build_row_from_input(item: dict[str, Any]) -> pd.DataFrame:
    """Формирует признаки для облегчённой модели API."""

    dt = pd.to_datetime(item["date"])
    desc = str(item.get("description", ""))

    n_urls, n_handles, n_promo = entity_counts(desc)
    has_entity = int((n_urls + n_handles + n_promo) > 0)

    row = {
        "region": str(item["region"]),
        "year": int(dt.year),
        "month": int(dt.month),
        "dow": int(dt.dayofweek),
        "is_weekend": int(dt.dayofweek >= 5),
        "duration_ms": float(item["duration_ms"]),
        "show_total_episodes": float(item["show_total_episodes"]),
        "explicit": int(bool(item["explicit"])),
        "desc_len_chars": len(desc),
        "n_urls": int(n_urls),
        "n_handles": int(n_handles),
        "n_promo": int(n_promo),
        "has_entity": int(has_entity),
    }

    return pd.DataFrame([row])

def predict(item: dict[str, Any]) -> dict[str, Any]:
  """Выполняет предсказание загруженной моделью."""
  model = _STATE["model"]
  X_input = _build_row_from_input(item)
  pred = model.predict(X_input)
  value = float(np.asarray(pred).reshape(-1)[0])
  return {
      "prediction": round(value, 4),
      "model_version": str(_STATE["model_version"]),
  }