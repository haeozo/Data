from fastapi.testclient import TestClient

from src.api.main import app


VALID_PAYLOAD = {
    "region": "us",
    "date": "2025-05-12",
    "duration_ms": 1800000,
    "show_total_episodes": 120,
    "explicit": False,
    "description": "Интервью с гостем выпуска",
}


def test_health(client, api_env):
  response = client.get("/health")
  assert response.status_code == 200
  data = response.json()
  assert data["model_loaded"] is True
  assert data["features_rows"] == api_env["rows"]


def test_group_stats(client):
  response = client.get("/groups/us/stats")
  assert response.status_code == 200
  data = response.json()
  assert data["group"] == "us"
  assert data["count"] == 20
  assert "median" in data and "mean" in data and "missing_share" in data


def test_group_unknown(client):
  response = client.get("/groups/unknown_group_xyz/stats")
  assert response.status_code == 404


def test_top_limit(client):
  limit = 4
  response = client.get(f"/features/top?limit={limit}")
  assert response.status_code == 200
  data = response.json()
  assert len(data["items"]) == limit


def test_predict_ok(client):
  response = client.post("/predict", json=VALID_PAYLOAD)
  assert response.status_code == 200
  data = response.json()
  assert isinstance(data["prediction"], (int, float))


def test_predict_invalid(client):
  bad_payload = {**VALID_PAYLOAD, "duration_ms": -10}
  response = client.post("/predict", json=bad_payload)
  assert response.status_code == 422


def test_predict_no_model(api_env):
  api_env["model_path"].unlink()
  with TestClient(app) as client_without_model:
    response = client_without_model.post("/predict", json=VALID_PAYLOAD)
  assert response.status_code == 503