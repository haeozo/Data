import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def build_series(df, date_col="date", freq="D"):
  """Число записей по периодам; пустые периоды остаются с нулём."""
  dates = pd.to_datetime(df[date_col])
  s = df.assign(_d=dates).set_index("_d").resample(freq).size()
  return s.astype("float64").rename("records")


def smooth_series(s, window, alpha=0.3):
  return pd.DataFrame({
      "series": s,
      "rolling_mean": s.rolling(window, center=True).mean(),
      "ewm": s.ewm(alpha=alpha).mean(),
  })


def gap_runs(s):
  """Непрерывные участки пустых периодов: начало, конец, длина."""
  empty = s == 0
  run_id = (empty != empty.shift()).cumsum()
  rows = [(part.index[0], part.index[-1], len(part))
          for _, part in s[empty].groupby(run_id[empty])]
  return pd.DataFrame(rows, columns=["start", "end", "periods"])


def decompose(s, season, model="additive"):
  """None, если ряд короче двух периодов сезонности."""
  if len(s) < 2 * season:
    return None
  return seasonal_decompose(s, model=model, period=season)


def residual_outliers(resid, k=3.0):
  """Остаток дальше k робастных отклонений (1,4826 * MAD) от медианы остатка."""
  r = resid.dropna()
  spread = 1.4826 * (r - r.median()).abs().median()
  return r[(r - r.median()).abs() > k * spread], float(spread)


def breakpoint_candidates(s, w, top=3):
  """Для каждого периода: среднее за w после минус среднее за w до.
  Берём top кандидатов, разнесённых не меньше чем на w периодов."""
  vals = s.to_numpy(dtype="float64")
  rows = [(i, s.index[i], vals[i:i + w].mean() - vals[i - w:i].mean())
          for i in range(w, len(vals) - w + 1)]
  table = pd.DataFrame(rows, columns=["pos", "period", "diff"])
  table["abs_diff"] = table["diff"].abs()
  chosen = []
  for _, row in table.sort_values("abs_diff", ascending=False).iterrows():
    if all(abs(row["pos"] - c["pos"]) >= w for c in chosen):
      chosen.append(row)
    if len(chosen) == top:
      break
  return pd.DataFrame(chosen)[["period", "diff"]].reset_index(drop=True)


def autocorr_table(s, max_lag):
  """Автокорреляция ряда без тренда: по разности соседних периодов."""
  base = s.diff().dropna()
  return pd.DataFrame(
      [(lag, float(base.autocorr(lag))) for lag in range(1, max_lag + 1)],
      columns=["lag", "autocorr"])



def group_series(df, group_col, groups, date_col="date", freq="D"):
  """Число записей по группам на общем календаре, пустые периоды = 0."""
  data = df[[date_col, group_col]].copy()
  data[date_col] = pd.to_datetime(data[date_col])
  full = data.set_index(date_col).resample(freq).size().index
  out = {}
  for g in groups:
    sub = data[data[group_col] == g].set_index(date_col)
    out[str(g)] = sub.resample(freq).size().reindex(full, fill_value=0)
  return pd.DataFrame(out)


def to_index(s, base_n=4):
    """Значение / среднее первых base_n ненулевых периодов * 100."""
    nonzero = s[s > 0]

    if len(nonzero) < base_n:
        return pd.Series(float("nan"), index=s.index)
    base = nonzero.iloc[:base_n].mean()

    return s / base * 100

  
def naive_forecasts(series, h, season, k=4):
  """Хвост отрезается до любого расчёта; правила видят только train."""
  train, tail = series.iloc[:-h], series.iloc[-h:]
  last = np.repeat(train.iloc[-1], h)
  seasonal = train.iloc[-season:].to_numpy()[:h]
  mean_k = np.repeat(train.iloc[-k:].mean(), h)
  return train, tail, {"last": last, "seasonal": seasonal, "mean_k": mean_k}


def mae(fact, pred):
  return float(np.mean(np.abs(np.asarray(fact) - np.asarray(pred))))


def mape(fact, pred):
  """None, если в хвосте есть нули: деление на ноль."""
  fact = np.asarray(fact, dtype="float64")
  if (fact == 0).any():
    return None
  return float(np.mean(np.abs((fact - np.asarray(pred)) / fact)) * 100)     