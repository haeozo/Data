from typing import Any

import httpx


class ApiError(RuntimeError):
  """Ошибка при обращении к API сервиса."""


class ApiClient:

  def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 10.0):
    self.base_url = base_url.rstrip("/")
    self.timeout = timeout

  def _request(
      self,
      method: str,
      path: str,
      params: dict[str, Any] | None = None,
      json_body: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    url = f"{self.base_url}{path}"
    try:
      with httpx.Client(timeout=self.timeout, trust_env=False) as client:
        response = client.request(
            method=method,
            url=url,
            params=params,
            json=json_body,
        )
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException as exc:
      raise ApiError(f"Таймаут при запросе {method} {url}") from exc
    except httpx.HTTPStatusError as exc:
      detail = exc.response.text
      raise ApiError(
          f"Ошибка HTTP {exc.response.status_code} при запросе {method} {url}: {detail}"
      ) from exc
    except httpx.RequestError as exc:
      raise ApiError(
        f"Не удалось подключиться к сервису по адресу {self.base_url}.\n"
        f"Проверьте, запущен ли API-сервис.\n"
        f"Команду запуска можно посмотреть в README.md "
        f"(раздел запуска API).\n"
        f"Подробности: {exc}"
    ) from exc

  def health(self) -> dict[str, Any]:
    return self._request("GET", "/health")

  def group_stats(self, name: str) -> dict[str, Any]:
    return self._request("GET", f"/groups/{name}/stats")

  def top_features(self, limit: int = 10) -> dict[str, Any]:
    return self._request("GET", "/features/top", params={"limit": limit})

  def predict(self, record: dict[str, Any]) -> dict[str, Any]:
    return self._request("POST", "/predict", json_body=record)