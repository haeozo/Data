from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
import time
from src.api import service
from src.api.schemas import (
    FeaturesTopOut,
    GroupStatsOut,
    HealthOut,
    PredictIn,
    PredictOut,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
  service.load()
  yield


app = FastAPI(title="Сервис анализа подкастов", lifespan=lifespan)


@app.get("/health", response_model=HealthOut)
def health():
  time.sleep(5)
  return service.health()


@app.get("/groups/{name}/stats", response_model=GroupStatsOut)
def get_group_stats(name: str):
  stats = service.group_stats(name)
  if stats is None:
    raise HTTPException(status_code=404, detail=f"Группа '{name}' не найдена")
  return stats


@app.get("/features/top", response_model=FeaturesTopOut)
def get_top_features(limit: int = Query(default=10, ge=1, le=100)):
  return service.top_features(limit=limit)


@app.post("/predict", response_model=PredictOut)
def post_predict(item: PredictIn):
  if not service.model_ready():
    raise HTTPException(
        status_code=503,
        detail="Модель не загружена, см. README, раздел «Данные»",
    )
  return service.predict(item.model_dump())