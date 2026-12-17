from datetime import date as DateType

from pydantic import BaseModel, ConfigDict, Field


class PredictIn(BaseModel):
  model_config = ConfigDict(extra="forbid")

  region: str = Field(
      min_length=1, max_length=100, description="Регион чарта"
  )
  date: DateType = Field(description="Дата записи в чарте")
  duration_ms: int = Field(
      gt=0, le=86_400_000, description="Длительность эпизода, мс"
  )
  show_total_episodes: int = Field(
      ge=1, le=100_000, description="Всего эпизодов у шоу"
  )
  explicit: bool = Field(description="Флаг explicit у эпизода")
  description: str = Field(
      min_length=1, max_length=5000, description="Описание эпизода"
  )


class PredictOut(BaseModel):
  prediction: float
  model_version: str


class HealthOut(BaseModel):
  status: str
  model_loaded: bool
  features_rows: int
  model_version: str


class GroupStatsOut(BaseModel):
  group: str
  count: int
  median: float | None
  mean: float | None
  missing_share: float


class FeatureImportanceItem(BaseModel):
  feature: str
  importance: float


class FeaturesTopOut(BaseModel):
  items: list[FeatureImportanceItem]
  limit: int