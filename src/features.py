import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean.parquet"
OUT = ROOT / "data" / "processed" / "features.parquet"
DROPPED = ROOT / "data" / "processed" / "dropped_features.json"
FEATURES_MD = ROOT / "FEATURES.md"

KEY_COLS = ["date", "region", "episode_uri", "show_uri"]
TARGET = "rank"

#  текст: очистка, токены, сущности 
TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
HANDLE = re.compile(r"(?<!\w)@\w{2,}")
PROMO = re.compile(
    r"(promo code|use code|coupon|\b\d{1,3}\s?% off\b|discount|промокод|скидк)",
    re.I)

_EXTRA_STOP = {
    "und", "der", "die", "das", "ist", "mit", "für", "von", "auf", "ein",
    "eine", "den", "dem", "des", "nicht", "sich", "auch", "wie", "bei",
    "los", "las", "del", "una", "por", "con", "para", "que", "como", "más",
    "les", "des", "une", "est", "pour", "dans", "qui", "sur", "pas", "nous",
    "uma", "não", "com", "mais", "são", "você", "podcast", "episode",
    "episodes", "show", "listen", "new", "week", "also", "will", "get",
}
STOP = set(ENGLISH_STOP_WORDS) | _EXTRA_STOP


def tfidf_by_groups(texts, groups, top_n=5, group_names=None, contrast=False,
                    max_docs_per_group=10000, max_features=20000,
                    random_state=42):
    """Характерные слова групп: слова с наибольшим средним TF-IDF в группе."""
    texts = np.asarray(texts, dtype=object)
    groups = np.asarray(groups, dtype=object)

    valid = np.array([isinstance(t, str) and t.strip() != "" and
                      isinstance(g, str) and g.strip() != ""
                      for t, g in zip(texts, groups)])
    texts, groups = texts[valid], groups[valid]
    if len(texts) == 0:
        raise ValueError("Нет записей с текстом и группой.")

    if group_names is None:
        group_names = pd.Series(groups).value_counts().index[:3].tolist()

    rng = np.random.default_rng(random_state)
    selected = []
    for g in group_names:
        idx = np.flatnonzero(groups == g)
        if len(idx) > max_docs_per_group:
            idx = rng.choice(idx, size=max_docs_per_group, replace=False)
        selected.extend(idx.tolist())
    if not selected:
        raise ValueError("Заданные группы не найдены.")

    selected = np.asarray(selected)
    sample_texts, sample_groups = texts[selected], groups[selected]

    vectorizer = TfidfVectorizer(
        tokenizer=tokens, token_pattern=None, lowercase=False,
        max_features=max_features, min_df=2, dtype=np.float32)
    matrix = vectorizer.fit_transform(sample_texts)
    words = vectorizer.get_feature_names_out()

    result = {}
    for g in group_names:
        mask = sample_groups == g
        if not mask.any():
            continue
        scores = np.asarray(matrix[mask].mean(axis=0)).ravel()
        if contrast and (~mask).any():
            scores = scores - np.asarray(matrix[~mask].mean(axis=0)).ravel()
        top = np.argsort(scores)[::-1][:top_n]
        result[g] = [(words[i], round(float(scores[i]), 4)) for i in top]
    return result

def clean_text(text):
  """Нижний регистр, ё -> е, без ссылок."""
  return URL.sub(" ", str(text)).lower().replace("ё", "е")


def tokens(text):
  words = TOKEN.findall(clean_text(text))
  return [w for w in words if w not in STOP and len(w) > 2]


def entity_counts(text):
  """Число ссылок, упоминаний @имя и промо-фраз в сыром тексте."""
  t = str(text)
  return len(URL.findall(t)), len(HANDLE.findall(t)), len(PROMO.findall(t))


def word_stats(texts):
  """Частотный словарь слов и биграмм."""
  freq, pairs = Counter(), Counter()
  for text in texts:
    words = tokens(text)
    freq.update(words)
    pairs.update(zip(words, words[1:]))
  return freq, pairs


REGISTRY = {
    "show_media_type": ("категория", "тип подкаста, остаётся категорией"),
    "region": ("категория", "регион чарта, остаётся категорией"),
    "languages_freq": ("категория", "доля записей с этим значением languages"),
    "publisher_freq": ("категория", "доля записей издателя show_publisher"),
    "year": ("дата", "год date"),
    "month": ("дата", "месяц date"),
    "dow": ("дата", "день недели date (0 = понедельник)"),
    "is_weekend": ("дата", "флаг субботы и воскресенья"),
    "days_since_start": ("дата", "дней от первой даты наблюдений"),
    "episode_age_days": ("дата", "date минус release_date, дней"),
    "show_n_records": ("агрегат по группе", "число записей подкаста show_uri"),
    "show_median_duration": ("агрегат по группе",
                             "медиана duration_ms внутри подкаста"),
    "duration_dev_show": ("агрегат по группе",
                          "duration_ms минус медиана подкаста"),
    "region_median_duration": ("агрегат по группе",
                               "медиана duration_ms внутри региона"),
    "duration_dev_region": ("агрегат по группе",
                            "duration_ms минус медиана региона"),
    "desc_len_chars": ("текст", "символов в description"),
    "desc_n_words": ("текст", "слов в description"),
    "name_len_chars": ("текст", "символов в episode_name"),
    "show_name_len_chars": ("текст", "символов в show_name"),
    "n_urls": ("текст", "ссылок в description"),
    "n_handles": ("текст", "упоминаний @имя в description"),
    "n_promo": ("текст", "промо-фраз в description"),
    "has_entity": ("текст", "найдена хотя бы одна сущность"),
    "duration_ms": ("исходный числовой", "длительность эпизода, мс"),
    "show_total_episodes": ("исходный числовой",
                            "число выпущенных эпизодов подкаста"),
    "explicit": ("исходный числовой", "флаг 18+ (0/1)"),
}


def _text_features(df):
  """Текстовые признаки считаются по уникальным эпизодам, затем
  присоединяются к записям: повторы эпизода не пересчитываются."""
  ep = df.drop_duplicates("episode_uri")[
      ["episode_uri", "episode_name", "description", "show_name"]]
  desc = ep["description"].fillna("").astype(str)
  name = ep["episode_name"].fillna("").astype(str)
  sname = ep["show_name"].fillna("").astype(str)
  counts = np.array([entity_counts(t) for t in desc], dtype="int32")
  feats = pd.DataFrame({
      "episode_uri": ep["episode_uri"].to_numpy(),
      "desc_len_chars": desc.str.len().to_numpy().astype("int32"),
      "desc_n_words": desc.str.split().str.len().fillna(0).to_numpy()
      .astype("int32"),
      "name_len_chars": name.str.len().to_numpy().astype("int32"),
      "show_name_len_chars": sname.str.len().to_numpy().astype("int32"),
      "n_urls": counts[:, 0],
      "n_handles": counts[:, 1],
      "n_promo": counts[:, 2],
  })
  feats["has_entity"] = (counts.sum(axis=1) > 0).astype("int8")
  return feats


def build_features(df):
  """Все признаки из четырёх источников + ключ и цель. Цель в признаки
  не попадает: агрегатов по rank нет."""
  df = df.reset_index(drop=True).copy()
  df["date"] = pd.to_datetime(df["date"])
  df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
  dur = pd.to_numeric(df["duration_ms"], errors="coerce")

  out = df[KEY_COLS].copy()
  out[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")


  out["show_media_type"] = df["show_media_type"].astype("category")
  out["region"] = df["region"].astype("category")
  for col, name in [("languages", "languages_freq"),
                    ("show_publisher", "publisher_freq")]:
    s = df[col].astype(str)
    out[name] = s.map(s.value_counts(normalize=True)).astype("float32")


  out["year"] = df["date"].dt.year.astype("int16")
  out["month"] = df["date"].dt.month.astype("int8")
  out["dow"] = df["date"].dt.dayofweek.astype("int8")
  out["is_weekend"] = (out["dow"] >= 5).astype("int8")
  out["days_since_start"] = (df["date"] - df["date"].min()).dt.days.astype(
      "int32")
  out["episode_age_days"] = (df["date"] - df["release_date"]).dt.days.astype(
      "float32")

  out["show_n_records"] = df.groupby("show_uri")["show_uri"].transform(
      "size").astype("int32")
  out["show_median_duration"] = dur.groupby(df["show_uri"]).transform(
      "median").astype("float32")
  out["duration_dev_show"] = (dur - out["show_median_duration"]).astype(
      "float32")
  out["region_median_duration"] = dur.groupby(df["region"]).transform(
      "median").astype("float32")
  out["duration_dev_region"] = (dur - out["region_median_duration"]).astype(
      "float32")

  out["duration_ms"] = dur.astype("float32")
  out["show_total_episodes"] = pd.to_numeric(
      df["show_total_episodes"], errors="coerce").astype("float32")
  out["explicit"] = df["explicit"].fillna(False).astype("int8")

  out = out.merge(_text_features(df), on="episode_uri", how="left")
  return out


def select_features(feat_df, protected):
  """Отбор: почти постоянные (> 95 % одно значение) и из пары с |r| > 0,9
  остаётся первый столбец."""
  dropped = {}
  keep = []
  for c in [c for c in feat_df.columns if c not in protected]:
    top = feat_df[c].value_counts(normalize=True, dropna=False).iloc[0]
    if top > 0.95:
      dropped[c] = f"почти постоянный: {top:.1%} одно значение"
    else:
      keep.append(c)
  num = [c for c in keep if pd.api.types.is_numeric_dtype(feat_df[c])]
  num.sort(key=lambda c: REGISTRY.get(c, ("",))[0] != "исходный числовой")
  corr = feat_df[num].corr().abs()
  gone = set()
  for i, a in enumerate(num):
    if a in gone:
      continue
    for b in num[i + 1:]:
      if b not in gone and corr.loc[a, b] > 0.9:
        gone.add(b)
        dropped[b] = f"|r| = {corr.loc[a, b]:.2f} с {a}"
  return [c for c in keep if c not in gone], dropped


def write_features_md(feat_df, kept, dropped, path=FEATURES_MD):
  lines = ["# FEATURES", "",
           "Витрина `data/processed/features.parquet`. Ключ: "
           f"{', '.join(KEY_COLS)}. Цель: `{TARGET}`.", "",
           "| Колонка | Тип | Источник | Как получена | Модель |",
           "|---|---|---|---|---|"]
  for c in kept:
    src, how = REGISTRY.get(c, ("?", "?"))
    lines.append(f"| {c} | {feat_df[c].dtype} | {src} | {how} | да |")
  lines += ["", "## Отброшено при отборе", ""]
  if dropped:
    lines += [f"- `{c}`: {why}" for c, why in dropped.items()]
  else:
    lines.append("- ничего не отброшено")
  lines += ["", "## Не подаются в модель", "",
            "- `chart_rank_move`: движение в чарте считается по самому rank "
            "(утечка), в витрину не включён.",
            "- ключ и цель: " + ", ".join(KEY_COLS + [TARGET]) + "."]
  Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
  df = pd.read_parquet(CLEAN)
  feat = build_features(df)
  protected = KEY_COLS + [TARGET]
  kept, dropped = select_features(feat, protected)
  feat = feat[protected + kept]
  feat.to_parquet(OUT, index=False)
  DROPPED.write_text(json.dumps(dropped, ensure_ascii=False, indent=2),
                     encoding="utf-8")
  write_features_md(feat, kept, dropped)
  print(f"Витрина: {len(feat)} строк, признаков после отбора: {len(kept)}")
  print("Отброшено:", dropped)
  if len(kept) < 20:
    print("ВНИМАНИЕ: после отбора меньше 20 колонок, методичка требует не "
          "меньше двадцати. Добавьте признаки до отбора.")
if __name__ == "__main__": 
   main()