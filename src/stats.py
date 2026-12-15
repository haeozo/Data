from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest


def distribution_summary(df: pd.DataFrame,col: str,n_boot: int = 2000,seed: int = 42,sample_n: int | None = None,) -> dict:
  """Считает среднее, медиану, асимметрию до/после log1p и бутстрап медианы."""
  s = pd.to_numeric(df[col], errors="coerce").dropna()
  if sample_n is not None and len(s) > sample_n:
    s = s.sample(n=sample_n, random_state=seed)
  s_log = np.log1p(np.clip(s, a_min=0, a_max=None))
  ci_low, ci_high = bootstrap_median(s, n_boot=n_boot, seed=seed)
  return {
      "column": col,
      "n": int(len(s)),
      "mean": float(s.mean()),
      "median": float(s.median()),
      "skew_raw": float(s.skew()),
      "skew_log1p": float(s_log.skew()),
      "ci_95_low": ci_low,
      "ci_95_high": ci_high,
      "n_boot": int(n_boot),
  }


def bootstrap_median(values: pd.Series | np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
  """Возвращает 95% бутстрап-интервал (2.5 и 97.5 перцентили) для медианы."""
  rng = np.random.default_rng(seed)
  arr = np.asarray(values, dtype="float64")
  arr = arr[~np.isnan(arr)]
  n = len(arr)
  medians = np.empty(n_boot, dtype="float64")
  for i in range(n_boot):
    sample = rng.choice(arr, size=n, replace=True)
    medians[i] = np.median(sample)
  low, high = np.percentile(medians, [2.5, 97.5])
  return float(low), float(high)


def bootstrap_median_diff(a, b, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
  """95% бутстрап-интервал для median(a) - median(b)."""
  rng = np.random.default_rng(seed)
  a = np.asarray(a, dtype="float64")
  b = np.asarray(b, dtype="float64")
  diffs = np.empty(n_boot, dtype="float64")
  for i in range(n_boot):
    diffs[i] = (np.median(rng.choice(a, size=len(a)))
                - np.median(rng.choice(b, size=len(b))))
  low, high = np.percentile(diffs, [2.5, 97.5])
  return float(low), float(high)

def run_mannwhitney(group_a, group_b) -> dict:
  a = pd.to_numeric(pd.Series(group_a), errors="coerce").dropna().to_numpy()
  b = pd.to_numeric(pd.Series(group_b), errors="coerce").dropna().to_numpy()
  stat, pvalue = mannwhitneyu(a, b, alternative="two-sided")
  diff_median = float(np.median(a) - np.median(b))
  return {
      "n_a": int(len(a)),
      "n_b": int(len(b)),
      "median_a": float(np.median(a)),
      "median_b": float(np.median(b)),
      "median_diff_a_minus_b": diff_median,
      "statistic": float(stat),
      "pvalue": float(pvalue),
  }


def prop_diff_ci(success_1: int, n_1: int, success_2: int, n_2: int, z: float = 1.96) -> tuple[float, float]:
  """95% доверительный интервал (Вальд) для p1 - p2 в процентных пунктах."""
  p1, p2 = success_1 / n_1, success_2 / n_2
  se = np.sqrt(p1 * (1 - p1) / n_1 + p2 * (1 - p2) / n_2)
  diff = p1 - p2
  return float((diff - z * se) * 100), float((diff + z * se) * 100)


def run_kruskal_with_holm(df: pd.DataFrame, group_col: str, value_col: str, alpha: float = 0.05) -> dict:
  sub = df[[group_col, value_col]].dropna().copy()
  sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
  sub = sub.dropna(subset=[value_col])

  grouped = {str(k): g[value_col].to_numpy() for k, g in sub.groupby(group_col, observed=False)}
  kw_stat, kw_pvalue = kruskal(*grouped.values())

  pair_rows = []
  raw_pvals = []
  for g1, g2 in combinations(grouped.keys(), 2):
    _, p_val = mannwhitneyu(grouped[g1], grouped[g2], alternative="two-sided")
    raw_pvals.append(float(p_val))
    pair_rows.append({
        "group_1": g1,
        "group_2": g2,
        "median_1": float(np.median(grouped[g1])),
        "median_2": float(np.median(grouped[g2])),
        "median_diff": float(np.median(grouped[g1]) - np.median(grouped[g2])),
        "pvalue_raw": float(p_val),
    })

  if raw_pvals:
    reject, p_adj, _, _ = multipletests(raw_pvals, alpha=alpha, method="holm")
    for row, rej, padj in zip(pair_rows, reject, p_adj):
      row["pvalue_holm"] = float(padj)
      row["reject_holm"] = bool(rej)
    n_significant_pairs = int(np.sum(reject))
  else:
    n_significant_pairs = 0

  medians_by_group = {k: float(np.median(v)) for k, v in grouped.items()}
  return {
      "kruskal_stat": float(kw_stat),
      "kruskal_pvalue": float(kw_pvalue),
      "medians_by_group": medians_by_group,
      "n_pairs": int(len(pair_rows)),
      "n_significant_after_holm": n_significant_pairs,
      "pairs": pair_rows,
  }


def run_two_prop_ztest(success_1: int, n_1: int, success_2: int, n_2: int) -> dict:
  count = np.array([success_1, success_2], dtype="int64")
  nobs = np.array([n_1, n_2], dtype="int64")
  z_stat, pvalue = proportions_ztest(count, nobs)
  prop_1 = success_1 / n_1 if n_1 else np.nan
  prop_2 = success_2 / n_2 if n_2 else np.nan
  diff_pp = (prop_1 - prop_2) * 100.0
  return {
      "prop_1": float(prop_1),
      "prop_2": float(prop_2),
      "diff_percentage_points": float(diff_pp),
      "z_stat": float(z_stat),
      "pvalue": float(pvalue),
  }


def correlation_matrices(df: pd.DataFrame, cols: list[str]):
  """Матрицы Пирсона и Спирмена и их разность (Спирмен - Пирсон)."""
  data = df[cols].apply(pd.to_numeric, errors="coerce")
  pearson = data.corr(method="pearson")
  spearman = data.corr(method="spearman")
  return pearson, spearman, spearman - pearson


def max_discrepancy_pair(pearson: pd.DataFrame, spearman: pd.DataFrame) -> dict:
  """Пара столбцов с наибольшим |Спирмен - Пирсон| (диагональ не считается)."""
  cols = list(pearson.columns)
  best = None
  for i, a in enumerate(cols):
    for b in cols[i + 1:]:
      gap = abs(spearman.loc[a, b] - pearson.loc[a, b])
      if best is None or gap > best["gap"]:
        best = {"col_1": a, "col_2": b,
                "pearson": float(pearson.loc[a, b]),
                "spearman": float(spearman.loc[a, b]),
                "gap": float(gap)}
  return best


def simpson_check(df: pd.DataFrame, flag_col: str, target_col: str,
                  group_col: str, min_n: int = 30, top_n: int = 15) -> dict:
  """Разность медиан цели (flag=True минус flag=False) во всём наборе
  и внутри каждой группы. Берутся top_n крупнейших групп, где в обеих
  подгруппах не меньше min_n записей."""
  sub = df[[flag_col, target_col, group_col]].dropna().copy()
  sub[flag_col] = sub[flag_col].astype(bool)
  sub[target_col] = pd.to_numeric(sub[target_col], errors="coerce")
  sub = sub.dropna(subset=[target_col])

  overall = sub.groupby(flag_col)[target_col].median()
  overall_diff = float(overall[True] - overall[False])

  counts = sub.groupby([group_col, flag_col]).size().unstack(fill_value=0)
  counts = counts.reindex(columns=[False, True], fill_value=0)
  ok = counts[(counts[True] >= min_n) & (counts[False] >= min_n)]
  ok = ok.assign(total=ok[True] + ok[False]).nlargest(top_n, "total")

  medians = (sub[sub[group_col].isin(ok.index)]
             .groupby([group_col, flag_col])[target_col].median().unstack())
  inside = (medians[True] - medians[False]).sort_values()
  sign = np.sign(overall_diff)

  return {
      "overall_diff": overall_diff,
      "inside": inside,
      "sizes": ok["total"].reindex(inside.index),
      "n_groups": int(len(inside)),
      "n_same_sign": int((np.sign(inside) == sign).sum()),
      "n_opposite_sign": int((np.sign(inside) == -sign).sum()),
  }


