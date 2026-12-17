import argparse
import json
import sys

from src.api.client import ApiClient, ApiClientError


def _parse_predict_arg(raw_value: str | None) -> dict:
  default_payload = {
      "region": "us",
      "date": "2025-05-12",
      "duration_ms": 1800000,
      "show_total_episodes": 120,
      "explicit": False,
      "description": "Интервью с гостем выпуска",
  }
  if not raw_value:
    return default_payload
  parsed = json.loads(raw_value)
  if not isinstance(parsed, dict):
    raise ValueError("Параметр --predict должен быть JSON-объектом")
  return parsed


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Smoke-проверка API через ApiClient")
  parser.add_argument(
      "--base-url",
      default="http://127.0.0.1:8000",
      help="Базовый URL запущенного сервиса",
  )
  parser.add_argument(
      "--group",
      default="us",
      help="Имя группы для проверки /groups/{name}/stats",
  )
  parser.add_argument(
      "--predict",
      default=None,
      help="JSON-строка с телом запроса для /predict (опционально)",
  )
  args = parser.parse_args(argv)

  try:
    payload = _parse_predict_arg(args.predict)
  except (json.JSONDecodeError, ValueError) as exc:
    print(f"Ошибка разбора --predict: {exc}", file=sys.stderr)
    return 1

  client = ApiClient(base_url=args.base_url)

  try:
    h = client.health()
    print(
        f"[health] status={h.get('status')} | model_loaded={h.get('model_loaded')} | "
        f"rows={h.get('features_rows')} | version={h.get('model_version')}"
    )

    stats = client.group_stats(args.group)
    print(
        f"[group:{args.group}] count={stats.get('count')} | median={stats.get('median')} | "
        f"mean={stats.get('mean')} | missing_share={stats.get('missing_share')}"
    )

    top = client.top_features(limit=5)
    top_names = [
        f"{item.get('feature')} ({round(float(item.get('importance', 0.0)), 3)})"
        for item in top.get("items", [])
    ]
    print(f"[top:5] {', '.join(top_names)}")

    pred = client.predict(payload)
    print(
        f"[predict] prediction={pred.get('prediction')} | "
        f"model_version={pred.get('model_version')}"
    )
  except ApiClientError as exc:
    print(f"Ошибка клиента API: {exc}", file=sys.stderr)
    return 1

  return 0


if __name__ == "__main__":
  raise SystemExit(main())