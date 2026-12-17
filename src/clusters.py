import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import KEY_COLS, TARGET


def numeric_columns(feat):
  """Числовые признаки витрины без ключа и цели."""
  skip = set(KEY_COLS + [TARGET])
  return [c for c in feat.columns
          if c not in skip and pd.api.types.is_numeric_dtype(feat[c])]


def prepare(feat, n=20_000, seed=42):
  """Случайная выборка, медианное заполнение пропусков, стандартизация."""
  sample = feat.sample(n=min(n, len(feat)), random_state=seed).reset_index(
      drop=True)
  cols = numeric_columns(sample)
  data = sample[cols].astype("float64")
  data = data.fillna(data.median())
  X = StandardScaler().fit_transform(data)
  return sample, data, X, cols


def scan_kmeans(X, ks=range(2, 11), seed=42, sil_sample=10_000):
  rows = []
  for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels, sample_size=min(sil_sample, len(X)),
                             random_state=seed)
    rows.append({"k": k, "inertia": float(model.inertia_),
                 "silhouette": float(score)})
  return pd.DataFrame(rows)


def scan_dbscan(X, eps_grid=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
                min_samples=10, seed=42, sil_sample=10_000):
  """Для каждого eps: число кластеров, доля шума, силуэт без шума."""
  rows = []
  for eps in eps_grid:
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    noise = float((~mask).mean())
    sil = np.nan
    if n_clusters >= 2 and mask.sum() > n_clusters:
      sil = float(silhouette_score(
          X[mask], labels[mask],
          sample_size=min(sil_sample, int(mask.sum())), random_state=seed))
    rows.append({"eps": eps, "clusters": n_clusters, "noise_share": noise,
                 "silhouette_no_noise": sil})
  return pd.DataFrame(rows)


def pick_eps(table, max_noise=0.2):
  """Наименьший eps с долей шума не больше max_noise."""
  ok = table[table["noise_share"] <= max_noise]
  return None if ok.empty else float(ok.sort_values("eps").iloc[0]["eps"])


def pca_2d(X, seed=42):
  pca = PCA(n_components=2, random_state=seed)
  coords = pca.fit_transform(X)
  return coords, float(pca.explained_variance_ratio_.sum())


def passport(sample, data, X, labels, centers, cols, top=5, n_near=2):
  """Паспорт кластеров"""
  rows = []
  for k in sorted(set(labels)):
    idx = np.where(labels == k)[0]
    dev = pd.Series(X[idx].mean(axis=0), index=cols)  # общее среднее = 0
    order = dev.abs().sort_values(ascending=False).index[:top]
    feats = [f"{c}: {'выше' if dev[c] > 0 else 'ниже'} среднего "
             f"({dev[c]:+.2f} sd)" for c in order]
    dist = np.linalg.norm(X[idx] - centers[k], axis=1)
    near = idx[np.argsort(dist)[:n_near]]
    rows.append({
        "cluster": int(k),
        "size_pct": round(100 * len(idx) / len(labels), 1),
        "distinctive": "; ".join(feats),
        "median_target": float(sample.loc[idx, TARGET].median()),
        "nearest_rows": near.tolist(),
    })
  return pd.DataFrame(rows)