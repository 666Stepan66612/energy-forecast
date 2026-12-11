"""Пакетная обработка новых порций и контроль действующей модели."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from energy_forecast import ROOT, load_params
from energy_forecast.ops import storage

ML_ROOT = ROOT.parent
PR3_ROOT = ML_ROOT / "пр3"
PR4_RESULTS = ML_ROOT / "пр4" / "results" / "validation.json"
MODEL_DIR = ROOT / "models"
CURRENT_PATH = MODEL_DIR / "current.json"
TARGET = "primary_energy_consumption"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_pr3():
    source = PR3_ROOT / "src" / "model.py"
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("ops_pr3_model", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить модель ПР3: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def initialize() -> None:
    storage.initialize()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not CURRENT_PATH.exists():
        CURRENT_PATH.write_text(
            json.dumps(
                {
                    "version": "v1",
                    "artifact": "../../пр3/models/energy_model_v1.joblib",
                    "metadata": "../../пр3/models/energy_model_v1.json",
                    "previous": None,
                    "registered_at": _now(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def active_model():
    initialize()
    pointer = json.loads(CURRENT_PATH.read_text(encoding="utf-8"))
    artifact = (MODEL_DIR / pointer["artifact"]).resolve()
    metadata = (MODEL_DIR / pointer["metadata"]).resolve()
    if not artifact.is_file() or not metadata.is_file():
        raise FileNotFoundError(f"Файлы действующей модели {pointer['version']} не найдены")
    pointer_json = json.dumps(pointer, sort_keys=True)
    model, model_metadata = _cached_model(str(artifact), str(metadata), pointer_json)
    return model, model_metadata, pointer


@lru_cache(maxsize=4)
def _cached_model(artifact: str, metadata_path: str, pointer_json: str):
    del pointer_json
    return (
        joblib.load(artifact),
        json.loads(Path(metadata_path).read_text(encoding="utf-8")),
    )


def _manifest() -> tuple[dict, list[str]]:
    config = load_params()
    manifest_path = ROOT / config["split"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    columns = pd.read_csv(ROOT / manifest["source"]["file"], nrows=0).columns.tolist()
    return manifest, columns


def _batch_descriptor(path: Path, manifest: dict, frame: pd.DataFrame) -> tuple[str, tuple[int, int]]:
    batch = path.stem
    descriptor = next(
        (item for item in manifest["files"] if Path(item["file"]).stem == batch),
        None,
    )
    if descriptor is not None:
        years = tuple(descriptor["years"])
    else:
        years = (int(frame["year"].min()), int(frame["year"].max()))
    return batch, years


def _feature_data():
    return _load_pr3().EnergyDataset().load().reset_index(drop=True)


def _alerts_for(metrics: dict[str, float], previous_total: float | None) -> list[dict]:
    alerts = []

    def add(code: str, message: str, severity: str = "warning") -> None:
        alerts.append({"code": code, "severity": severity, "message": message})

    for metric, threshold, label in (
        ("psi_gdp", 0.25, "ВВП"),
        ("psi_target_lag1", 0.25, "потребления за прошлый год"),
    ):
        value = metrics.get(metric)
        if value is not None and value > threshold:
            add(f"{metric}_high", f"PSI признака «{label}» выше 0,25: {value:.3f}.")
    rmse = metrics.get("model_rmse")
    if rmse is not None and rmse > 1_000:
        add("model_rmse_high", f"RMSE выше установленного порога 1 000 ТВт·ч: {rmse:.2f}.")
    missing = metrics.get("target_missing_share")
    if missing is not None and missing > 0.10:
        add("target_missing_high", f"Доля строк без целевого значения выше 10 %: {missing:.1%}.")
    total = metrics.get("energy_total_twh")
    if previous_total and total is not None:
        change = total / previous_total - 1
        if abs(change) > 0.10:
            add("energy_total_change", f"Суммарное потребление изменилось на {change:+.1%} к прошлой порции.")
    if not alerts:
        add("all_clear", "Критических сигналов мониторинга нет.", "info")
    return alerts


def process_batch(input_path: str | Path, database_path: str | Path | None = None) -> dict:
    started = time.perf_counter()
    started_at = _now()
    initialize()
    path = Path(input_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Файл порции не найден: {path}")

    manifest, expected_columns = _manifest()
    raw = pd.read_csv(path)
    batch, years = _batch_descriptor(path, manifest, raw)
    from energy_forecast.validation import run_quality_checks

    checks = run_quality_checks(raw, set(expected_columns), years)
    if pd.to_numeric(raw["year"], errors="coerce").max() > datetime.now(UTC).year:
        checks[2]["violations"] += 1
        checks[2]["passed"] = False
    blocking = checks[:3]
    failed = [check for check in blocking if not check["passed"]]
    if failed:
        duration = (time.perf_counter() - started) * 1000
        message = "; ".join(
            f"{item['check']}: {item['violations']} нарушений" for item in failed
        )
        storage.save_rejected_run(
            batch,
            {
                "started_at": started_at,
                "finished_at": _now(),
                "rows": len(raw),
                "duration_ms": duration,
                "message": message,
            },
            database_path or storage.DATABASE_PATH,
        )
        return {
            "batch": batch,
            "status": "rejected",
            "rows": len(raw),
            "message": message,
            "quality_checks": checks,
            "duration_ms": duration,
        }
    if raw.empty:
        message = "Порция не содержит строк"
        duration = (time.perf_counter() - started) * 1000
        storage.save_rejected_run(
            batch,
            {
                "started_at": started_at,
                "finished_at": _now(),
                "rows": 0,
                "duration_ms": duration,
                "message": message,
            },
            database_path or storage.DATABASE_PATH,
        )
        return {
            "batch": batch,
            "status": "rejected",
            "rows": 0,
            "message": message,
            "quality_checks": checks,
            "duration_ms": duration,
        }

    model, metadata, pointer = active_model()
    model_data = _feature_data()
    national_rows = raw.loc[
        raw["iso_code"].notna()
        & raw[TARGET].notna()
        & ~raw["iso_code"].astype("string").str.startswith("OWID", na=False),
        ["iso_code", "year"],
    ].copy()
    national_rows["iso_code"] = national_rows["iso_code"].astype(str)
    national_rows["year"] = national_rows["year"].astype(int)
    keys = set(zip(national_rows["iso_code"], national_rows["year"]))
    mask = [
        (str(code), int(year)) in keys
        for code, year in zip(model_data["iso_code"], model_data["year"])
    ]
    batch_data = model_data.loc[mask].copy().reset_index(drop=True)
    features = metadata["features"]
    prediction = np.maximum(model.predict(batch_data[features]), 0)
    batch_data["prediction"] = prediction
    batch_data["absolute_error"] = (
        batch_data[TARGET].to_numpy(dtype=float) - prediction
    ).__abs__()

    from energy_forecast.validation import (
        assess_acceptance,
        population_stability_index,
        regression_metrics,
    )

    model_score = None
    if years[0] > int(metadata["train_until"]) and len(batch_data):
        model_score = regression_metrics(batch_data[TARGET], prediction)

    train_reference = model_data[model_data["year"] <= int(metadata["train_until"])]
    psi_gdp = population_stability_index(train_reference["gdp"], batch_data["gdp"])
    psi_lag = population_stability_index(
        train_reference["target_lag1"], batch_data["target_lag1"]
    )
    metrics: dict[str, float] = {
        "rows": float(len(raw)),
        "country_count": float(raw.loc[raw["iso_code"].notna(), "iso_code"].nunique()),
        "energy_total_twh": float(
            pd.to_numeric(
                raw.loc[raw["iso_code"].notna(), TARGET], errors="coerce"
            ).sum()
        ),
        "target_missing_share": float(
            raw.loc[raw["iso_code"].notna(), TARGET].isna().mean()
        ),
        "predicted_rows": float(len(batch_data)),
        "independent_evaluation": float(years[0] > int(metadata["train_until"])),
        "quality_warning_count": float(sum(not check["passed"] for check in checks[3:])),
    }
    if np.isfinite(psi_gdp):
        metrics["psi_gdp"] = float(psi_gdp)
    if np.isfinite(psi_lag):
        metrics["psi_target_lag1"] = float(psi_lag)
    if model_score is not None:
        metrics.update({
            "model_mae": model_score["MAE"],
            "model_rmse": model_score["RMSE"],
            "model_mape_pct": model_score["MAPE_pct"],
            "model_r2": model_score["R2"],
            "acceptance_pass_count": float(sum(assess_acceptance(model_score).values())),
        })

    previous = storage.current_metrics(database_path or storage.DATABASE_PATH)
    previous_total = previous["metrics"].get("energy_total_twh")
    alerts = _alerts_for(metrics, previous_total)
    now = _now()
    version = pointer["version"]
    raw_records = []
    for record in raw.to_dict(orient="records"):
        normalized = {
            key: None if pd.isna(value) else (
                value.item() if isinstance(value, np.generic) else value
            )
            for key, value in record.items()
        }
        raw_records.append(normalized)
    prediction_records = [
        {
            "country": str(row.country),
            "iso_code": str(row.iso_code),
            "year": int(row.year),
            "actual": float(getattr(row, TARGET)),
            "prediction": float(row.prediction),
            "model_version": version,
        }
        for row in batch_data.itertuples(index=False)
    ]
    duration = (time.perf_counter() - started) * 1000
    storage.save_batch(
        batch,
        raw_records,
        prediction_records,
        metrics,
        alerts,
        {
            "started_at": started_at,
            "finished_at": now,
            "status": "ok",
            "rows": len(raw),
            "model_version": version,
            "duration_ms": duration,
            "message": "",
        },
        database_path or storage.DATABASE_PATH,
    )
    return {
        "batch": batch,
        "status": "ok",
        "rows": len(raw),
        "predicted_rows": len(prediction_records),
        "model_version": version,
        "metrics": metrics,
        "quality_checks": checks,
        "alerts": alerts,
        "duration_ms": duration,
    }


def process_manifest_batches() -> list[dict]:
    initialize()
    manifest, _ = _manifest()
    results = []
    for descriptor in manifest["files"][1:]:
        results.append(process_batch(ROOT / descriptor["file"]))
    return results


def retrain() -> dict:
    """Обучить претендента на прошлых данных и сравнить на одной отложенной порции."""
    initialize()
    current_model, current_meta, pointer = active_model()
    p3 = _load_pr3()
    data = p3.EnergyDataset().load().reset_index(drop=True)
    holdout_start = 2021
    train = data[data["year"] < holdout_start]
    holdout = data[data["year"] >= holdout_start]
    if train.empty or holdout.empty:
        raise ValueError("Для переобучения нужны обучающие данные и отложенная порция с фактом")

    algorithm = current_meta.get("best_model", "Случайный лес")
    candidates = p3.ModelExperiment(features=current_meta["features"], seed=42).make_models()
    if algorithm not in candidates:
        raise ValueError(f"Неизвестный алгоритм текущей модели: {algorithm}")
    candidate = candidates[algorithm]
    candidate.fit(train[current_meta["features"]], train[TARGET])
    current_prediction = np.maximum(current_model.predict(holdout[current_meta["features"]]), 0)
    candidate_prediction = np.maximum(candidate.predict(holdout[current_meta["features"]]), 0)
    from energy_forecast.validation import ACCEPTANCE, regression_metrics

    current_score = regression_metrics(holdout[TARGET], current_prediction)
    candidate_score = regression_metrics(holdout[TARGET], candidate_prediction)
    accepted = (
        candidate_score["RMSE"] < current_score["RMSE"]
        and candidate_score["RMSE"] <= ACCEPTANCE["max_rmse"]
        and candidate_score["MAE"] <= ACCEPTANCE["max_mae"]
        and candidate_score["MAPE_pct"] <= ACCEPTANCE["max_mape_pct"]
        and candidate_score["R2"] >= ACCEPTANCE["min_r2"]
    )
    existing_versions = [
        int(item.stem.removeprefix("energy_model_v"))
        for item in MODEL_DIR.glob("energy_model_v*.joblib")
        if item.stem.removeprefix("energy_model_v").isdigit()
    ]
    version_number = max(existing_versions + [1]) + 1
    version = f"v{version_number}"
    artifact = MODEL_DIR / f"energy_model_{version}.joblib"
    metadata_path = MODEL_DIR / f"energy_model_{version}.json"
    joblib.dump(candidate, artifact)
    metadata = {
        "version": version,
        "previous": pointer["version"],
        "algorithm": algorithm,
        "best_model": algorithm,
        "target": TARGET,
        "features": current_meta["features"],
        "train_until": int(train["year"].max()),
        "test_from": holdout_start,
        "train_rows": len(train),
        "test_rows": len(holdout),
        "metrics": candidate_score,
        "current_metrics_same_holdout": current_score,
        "accepted": accepted,
        "seed": 42,
        "data_source": "practice/data/energy.db",
        "data_source_sha256": _sha256(ML_ROOT / "practice" / "data" / "energy.db"),
        "created_at": _now(),
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if accepted:
        CURRENT_PATH.write_text(
            json.dumps(
                {
                    "version": version,
                    "artifact": artifact.name,
                    "metadata": metadata_path.name,
                    "previous": pointer["version"],
                    "registered_at": _now(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    result = {
        "status": "replaced" if accepted else "retained",
        "version": version,
        "previous_version": pointer["version"],
        "current_metrics": current_score,
        "candidate_metrics": candidate_score,
        "metadata": metadata,
        "rollback_version": pointer["version"] if accepted else None,
    }
    results_dir = ML_ROOT / "пр5" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "retraining.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result


def rollback(version: str) -> dict:
    """Переключить указатель на сохранённую версию без повторного обучения."""
    initialize()
    candidates = [
        (PR3_ROOT / "models" / "energy_model_v1.joblib",
         PR3_ROOT / "models" / "energy_model_v1.json"),
        (MODEL_DIR / f"energy_model_{version}.joblib",
         MODEL_DIR / f"energy_model_{version}.json"),
    ]
    pair = next(
        ((artifact, metadata) for artifact, metadata in candidates
         if artifact.is_file() and metadata.is_file()
         and json.loads(metadata.read_text(encoding="utf-8")).get("version") == version),
        None,
    )
    if pair is None:
        raise FileNotFoundError(f"Версия модели не найдена: {version}")
    artifact, metadata_path = pair
    current = json.loads(CURRENT_PATH.read_text(encoding="utf-8"))
    CURRENT_PATH.write_text(
        json.dumps(
            {
                "version": version,
                "artifact": Path(os.path.relpath(artifact, MODEL_DIR)).as_posix(),
                "metadata": Path(os.path.relpath(metadata_path, MODEL_DIR)).as_posix(),
                "previous": current["version"],
                "registered_at": _now(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"status": "rolled_back", "version": version, "previous_version": current["version"]}
