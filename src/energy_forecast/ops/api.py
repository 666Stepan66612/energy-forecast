"""REST API для прогноза по стране, показателей и состояния системы."""

from contextlib import asynccontextmanager
from math import isfinite
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from energy_forecast.ops import service, storage


class ForecastInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iso_code: str = Field(min_length=3, max_length=12)
    country: str = Field(min_length=1, max_length=120)
    year: int = Field(ge=1901, le=2100)
    population: float = Field(ge=0)
    gdp: float = Field(ge=0)
    energy_per_capita: float = Field(ge=0)
    fossil_share_energy: float = Field(ge=0, le=100)
    renewables_share_energy: float = Field(ge=0, le=100)
    electricity_generation: float = Field(ge=0)
    target_lag1: float = Field(ge=0, le=60_000)

    @field_validator(
        "population", "gdp", "energy_per_capita", "fossil_share_energy",
        "renewables_share_energy", "electricity_generation", "target_lag1",
    )
    @classmethod
    def finite_values(cls, value: float) -> float:
        if not isfinite(value):
            raise ValueError("Значение должно быть конечным числом")
        return value


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.initialize()
    yield


app = FastAPI(
    title="Прогноз энергопотребления",
    description="Пакетные показатели и прогноз первичного энергопотребления стран.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    try:
        _, _, pointer = service.active_model()
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"status": "ok", "model_version": pointer["version"]}


@app.get("/metrics")
def get_metrics() -> dict:
    return storage.current_metrics()


@app.get("/metrics/history")
def get_metrics_history() -> list[dict]:
    return storage.metrics_history()


@app.post("/predict")
def predict(item: ForecastInput) -> dict:
    try:
        model, metadata, pointer = service.active_model()
        features = pd.DataFrame([{name: getattr(item, name) for name in metadata["features"]}])
        value = float(np.maximum(model.predict(features)[0], 0))
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "iso_code": item.iso_code,
        "country": item.country,
        "year": item.year,
        "prediction_twh": round(value, 3),
        "model_version": pointer["version"],
    }


@app.get("/runs")
def get_runs() -> list[dict]:
    return storage.run_history()


@app.get("/predictions/review")
def get_predictions_for_review(limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[dict]:
    return storage.recent_predictions(limit)
