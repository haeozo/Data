import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
  HistGradientBoostingClassifier,
  HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import KEY_COLS, TARGET

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.parquet"
MODELS = ROOT / "models"

SEED = 42
SAMPLE_N = 50_000
GROUP_COL = "show_uri"           
CAT_COLS = ["show_media_type", "region"]
CLF_TARGET = "is_top_half"       


def load_sample(n=SAMPLE_N, seed=SEED):
  feat = pd.read_parquet(FEATURES)
  df = feat.sample(n=min(n, len(feat)), random_state=seed).reset_index(drop=True)
  median_rank = feat[TARGET].median()
  df[CLF_TARGET] = (df[TARGET] <= median_rank).astype(int)
  return df


def feature_columns(df):
  skip = set(KEY_COLS + [TARGET, CLF_TARGET])
  cats = [c for c in CAT_COLS if c in df.columns]
  nums = [c for c in df.columns
          if c not in skip and c not in cats
          and pd.api.types.is_numeric_dtype(df[c])]
  return nums, cats


def split(df, test_size=0.2, seed=SEED):
  """Разбиение 80/20 по подкастам."""
  gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
  tr, te = next(gss.split(df, groups=df[GROUP_COL]))
  return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def preprocessor(nums, cats):
  return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),("sc", StandardScaler())]), nums),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),])


def make_models(nums, cats):
  def pipe(est):
    return Pipeline([("prep", preprocessor(nums, cats)), ("model", est)])
  reg = {
      "Baseline": pipe(DummyRegressor(strategy="median")),
      "Линейная": pipe(Ridge(alpha=1.0)),
      "Деревья": pipe(HistGradientBoostingRegressor(random_state=SEED)),
  }
  clf = {
      "Baseline": pipe(DummyClassifier(strategy="most_frequent")),
      "Линейная": pipe(LogisticRegression(max_iter=1000)),
      "Деревья": pipe(HistGradientBoostingClassifier(random_state=SEED)),
  }
  return reg, clf


def cv_score(model, X, y, groups, scoring):
  """Пять блоков кросс-валидации по подкастам."""
  scores = cross_val_score(model, X, y, groups=groups, scoring=scoring,
                           cv=GroupKFold(n_splits=5))
  if scoring.startswith("neg_"):
    scores = -scores
  return float(scores.mean()), float(scores.std())


def evaluate(df_train, df_test, nums, cats):
  """кросс-валидация и тест для обеих задач."""
  feats = nums + cats
  reg, clf = make_models(nums, cats)
  rows, fitted = [], {"regression": {}, "classification": {}}
  for name, model in reg.items():
    m, s = cv_score(model, df_train[feats], df_train[TARGET],
                    df_train[GROUP_COL], "neg_mean_absolute_error")
    model.fit(df_train[feats], df_train[TARGET])
    test = mean_absolute_error(df_test[TARGET], model.predict(df_test[feats]))
    rows.append({"task": "Регрессия", "model": name, "metric": "MAE",
                 "cv_mean": m, "cv_std": s, "test": float(test)})
    fitted["regression"][name] = model
  for name, model in clf.items():
    m, s = cv_score(model, df_train[feats], df_train[CLF_TARGET],
                    df_train[GROUP_COL], "f1_macro")
    model.fit(df_train[feats], df_train[CLF_TARGET])
    test = f1_score(df_test[CLF_TARGET], model.predict(df_test[feats]),
                    average="macro")
    rows.append({"task": "Классификация", "model": name,
                 "metric": "F1 macro", "cv_mean": m, "cv_std": s,
                 "test": float(test)})
    fitted["classification"][name] = model
  return pd.DataFrame(rows), fitted


def best_model_name(table, task):
  """Лучшая  модель по кросс-валидации."""
  sub = table[(table["task"] == task) & (table["model"] != "Baseline")]
  ascending = task == "Регрессия"   
  return sub.sort_values("cv_mean", ascending=ascending).iloc[0]["model"]


def tree_depth_curve(df_train, df_test, nums, cats,depths=(1, 2, 4, 8, 16, None)):
  """MAE дерева решений на обучающей и тестовой части."""
  feats = nums + cats
  rows = []
  for d in depths:
    model = Pipeline([("prep", preprocessor(nums, cats)),
                      ("tree", DecisionTreeRegressor(max_depth=d,
                                                     random_state=SEED))])
    model.fit(df_train[feats], df_train[TARGET])
    rows.append({
        "depth": "без ограничения" if d is None else d,
        "train_mae": float(mean_absolute_error(
            df_train[TARGET], model.predict(df_train[feats]))),
        "test_mae": float(mean_absolute_error(
            df_test[TARGET], model.predict(df_test[feats]))),
    })
  return pd.DataFrame(rows)


def top_importance(model, X_test, y_test, scoring, n=10, seed=SEED):
  res = permutation_importance(model, X_test, y_test, n_repeats=5,
                               random_state=seed, scoring=scoring)
  order = np.argsort(res.importances_mean)[::-1][:n]
  return [{"feature": X_test.columns[i],
           "importance": float(res.importances_mean[i])} for i in order]


def main():
  MODELS.mkdir(exist_ok=True)
  df = load_sample()
  nums, cats = feature_columns(df)
  train, test = split(df)
  api_model = train_api_model(train, test)
  table, fitted = evaluate(train, test, nums, cats)
  print(table.round(4).to_string(index=False))
  feats = nums + cats

  best_reg = best_model_name(table, "Регрессия")
  best_clf = best_model_name(table, "Классификация")
  reg_model = fitted["regression"][best_reg]
  clf_model = fitted["classification"][best_clf]

  imp_reg = top_importance(reg_model, test[feats], test[TARGET],
                           "neg_mean_absolute_error")
  imp_clf = top_importance(clf_model, test[feats], test[CLF_TARGET],
                           "f1_macro")

  joblib.dump(reg_model, MODELS / "regressor.joblib")
  joblib.dump(clf_model, MODELS / "classifier.joblib")
  for name, rows in [("importance.json", imp_reg),
                     ("importance_classifier.json", imp_clf)]:
    (MODELS / name).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
  print("Лучшие модели:", best_reg, "/", best_clf)
  print("Размер выборки:", len(df), "| train:", len(train), "| test:", len(test))


API_NUMS = [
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

API_CATS = ["region"]


def train_api_model(train, test):
    """Обучает облегчённую модель для API по доступным полям запроса."""
    feats = API_NUMS + API_CATS

    model = Pipeline([
        ("prep", preprocessor(API_NUMS, API_CATS)),
        ("model", HistGradientBoostingRegressor(random_state=SEED)),
    ])

    model.fit(train[feats], train[TARGET])

    train_mae = mean_absolute_error(
        train[TARGET], model.predict(train[feats])
    )
    test_mae = mean_absolute_error(
        test[TARGET], model.predict(test[feats])
    )

    joblib.dump(model, MODELS / "api_regressor.joblib")

    print("Облегчённая модель API")
    print("Train MAE:", round(train_mae, 4))
    print("Test MAE:", round(test_mae, 4))

    return model

if __name__ == "__main__":
    main()