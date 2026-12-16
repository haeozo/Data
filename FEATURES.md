# FEATURES

Витрина `data/processed/features.parquet`. Ключ: date, region, episode_uri, show_uri. Цель: `rank`.

| Колонка | Тип | Источник | Как получена | Модель |
|---|---|---|---|---|
| show_media_type | category | категория | тип подкаста, остаётся категорией | да |
| languages_freq | float32 | категория | доля записей с этим значением languages | да |
| publisher_freq | float32 | категория | доля записей издателя show_publisher | да |
| year | int16 | дата | год date | да |
| month | int8 | дата | месяц date | да |
| dow | int8 | дата | день недели date (0 = понедельник) | да |
| is_weekend | int8 | дата | флаг субботы и воскресенья | да |
| episode_age_days | float32 | дата | date минус release_date, дней | да |
| show_n_records | int32 | агрегат по группе | число записей подкаста show_uri | да |
| show_median_duration | float32 | агрегат по группе | медиана duration_ms внутри подкаста | да |
| duration_dev_show | float32 | агрегат по группе | duration_ms минус медиана подкаста | да |
| region_median_duration | float32 | агрегат по группе | медиана duration_ms внутри региона | да |
| duration_ms | float32 | исходный числовой | длительность эпизода, мс | да |
| show_total_episodes | float32 | исходный числовой | число выпущенных эпизодов подкаста | да |
| explicit | int8 | исходный числовой | флаг 18+ (0/1) | да |
| desc_len_chars | int32 | текст | символов в description | да |
| name_len_chars | int32 | текст | символов в episode_name | да |
| show_name_len_chars | int32 | текст | символов в show_name | да |
| n_urls | int32 | текст | ссылок в description | да |
| n_handles | int32 | текст | упоминаний @имя в description | да |
| n_promo | int32 | текст | промо-фраз в description | да |
| has_entity | int8 | текст | найдена хотя бы одна сущность | да |

## Отброшено при отборе

- `duration_dev_region`: |r| = 0.98 с duration_ms
- `days_since_start`: |r| = 0.93 с year
- `desc_n_words`: |r| = 0.94 с desc_len_chars

## Не подаются в модель

- `chart_rank_move`: движение в чарте считается по самому rank (утечка), в витрину не включён.
- ключ и цель: date, region, episode_uri, show_uri, rank.
