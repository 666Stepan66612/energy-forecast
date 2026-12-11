import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from energy_forecast.ops import api, service, storage


class FixedModel:
    def predict(self, frame):
        return np.full(len(frame), 15.0)


def test_save_batch_is_idempotent(tmp_path):
    database = tmp_path / "monitoring.sqlite3"
    storage.initialize(database)
    run = {
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:00:01+00:00",
        "status": "ok",
        "rows": 1,
        "model_version": "v1",
        "duration_ms": 1,
        "message": "",
    }
    raw = [{"country": "Example", "year": 2021}]
    predictions = [{
        "country": "Example", "iso_code": "EXM", "year": 2021,
        "actual": 10.0, "prediction": 9.0, "model_version": "v1",
    }]
    for _ in range(2):
        storage.save_batch(
            "batch_test", raw, predictions, {"model_rmse": 1.0},
            [{"code": "all_clear", "severity": "info", "message": "ok"}],
            run, database,
        )
    with storage.connect(database) as con:
        assert con.execute("SELECT COUNT(*) FROM raw_data").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM metrics_history").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2


def test_initialize_migrates_run_history_without_losing_existing_run(tmp_path):
    database = tmp_path / "monitoring.sqlite3"
    with storage.connect(database) as con:
        con.execute(
            "CREATE TABLE runs (batch TEXT PRIMARY KEY, started_at TEXT NOT NULL, "
            "finished_at TEXT NOT NULL, status TEXT NOT NULL, rows INTEGER NOT NULL, "
            "model_version TEXT, duration_ms REAL NOT NULL, message TEXT NOT NULL)"
        )
        con.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("batch_old", "start", "finish", "ok", 4, "v1", 2.5, ""),
        )

    storage.initialize(database)

    history = storage.run_history(database)
    assert len(history) == 1
    assert history[0]["batch"] == "batch_old"
    assert history[0]["status"] == "ok"


def test_batch_processing_logs_rejection_without_saving_rows(tmp_path, monkeypatch):
    database = tmp_path / "monitoring.sqlite3"
    storage.initialize(database)
    header = pd.read_csv(
        service.ROOT / "data" / "raw" / "owid-energy-data.csv", nrows=0
    ).columns
    bad = pd.DataFrame([{column: 1 for column in header}])
    bad["country"] = "Example"
    bad["iso_code"] = "EXM"
    bad["year"] = 2021
    bad["primary_energy_consumption"] = 10.0
    bad = pd.concat([bad, bad], ignore_index=True)
    path = tmp_path / "batch_bad.csv"
    bad.to_csv(path, index=False)
    monkeypatch.setattr(service, "initialize", lambda: None)
    result = service.process_batch(path, database)
    assert result["status"] == "rejected"
    assert result["quality_checks"][1]["violations"] > 0
    assert storage.run_history(database)[0]["status"] == "rejected"
    with storage.connect(database) as con:
        assert con.execute("SELECT COUNT(*) FROM raw_data").fetchone()[0] == 0


def test_batch_processing_records_metrics_and_model_version(tmp_path, monkeypatch):
    database = tmp_path / "monitoring.sqlite3"
    storage.initialize(database)
    header = pd.read_csv(
        service.ROOT / "data" / "raw" / "owid-energy-data.csv", nrows=0
    ).columns
    rows = []
    for year, target in ((2006, 10.0), (2007, 20.0)):
        row = {column: 1 for column in header}
        row.update({
            "country": "Example",
            "iso_code": "EXM",
            "year": year,
            "primary_energy_consumption": target,
        })
        rows.append(row)
    path = tmp_path / "batch_test.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    features = [
        "year", "population", "gdp", "energy_per_capita", "fossil_share_energy",
        "renewables_share_energy", "electricity_generation", "target_lag1",
    ]
    feature_rows = pd.DataFrame([
        {
            "iso_code": "OLD", "country": "Older example", "year": 2005,
            "primary_energy_consumption": 8.0, "target_lag1": 7.0,
            "gdp": 0.8, "year_feature": 2005,
        },
        {
            "iso_code": "EXM", "country": "Example", "year": 2006,
            "primary_energy_consumption": 10.0, "target_lag1": 9.0,
            "gdp": 1.0, "year_feature": 2006,
        },
        {
            "iso_code": "EXM", "country": "Example", "year": 2007,
            "primary_energy_consumption": 20.0, "target_lag1": 10.0,
            "gdp": 2.0, "year_feature": 2007,
        },
    ])
    for column in features:
        if column not in feature_rows:
            feature_rows[column] = 1.0
    monkeypatch.setattr(service, "initialize", lambda: None)
    monkeypatch.setattr(service, "_feature_data", lambda: feature_rows)
    monkeypatch.setattr(
        service, "active_model",
        lambda: (FixedModel(), {"features": features, "train_until": 2005}, {"version": "v7"}),
    )
    result = service.process_batch(path, database)
    assert result["status"] == "ok"
    assert result["model_version"] == "v7"
    assert result["metrics"]["model_rmse"] > 0
    saved = storage.current_metrics(database)
    assert saved["metrics"]["independent_evaluation"] == 1
    assert storage.recent_predictions(5, database, "batch_test")[0]["model_version"] == "v7"


def test_api_health_prediction_and_input_validation(monkeypatch):
    monkeypatch.setattr(api.service, "initialize", lambda: None)
    monkeypatch.setattr(
        api.service, "active_model",
        lambda: (
            FixedModel(),
            {"features": ["year", "target_lag1"]},
            {"version": "v4"},
        ),
    )
    monkeypatch.setattr(api.storage, "current_metrics", lambda: {"batch": "batch_04"})
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": "v4"}
        response = client.post("/predict", json={
            "iso_code": "USA",
            "country": "United States",
            "year": 2026,
            "population": 1,
            "gdp": 1,
            "energy_per_capita": 1,
            "fossil_share_energy": 50,
            "renewables_share_energy": 20,
            "electricity_generation": 1,
            "target_lag1": 10,
        })
        assert response.status_code == 200
        assert response.json()["model_version"] == "v4"
        assert response.json()["prediction_twh"] == 15
        assert client.get("/metrics").json()["batch"] == "batch_04"
        invalid = client.post("/predict", json={
            "iso_code": "USA", "country": "United States", "year": 2026,
            "population": -1, "gdp": 1, "energy_per_capita": 1,
            "fossil_share_energy": 50, "renewables_share_energy": 20,
            "electricity_generation": 1, "target_lag1": 10,
        })
        assert invalid.status_code == 422


def test_rollback_switches_model_pointer(tmp_path, monkeypatch):
    models = tmp_path / "energy-forecast" / "models"
    models.mkdir(parents=True)
    pr3_models = tmp_path / "пр3" / "models"
    pr3_models.mkdir(parents=True)
    for version, directory in (("v1", pr3_models), ("v2", models)):
        (directory / f"energy_model_{version}.joblib").write_bytes(b"model")
        (directory / f"energy_model_{version}.json").write_text(
            f'{{"version":"{version}"}}', encoding="utf-8"
        )
    current = models / "current.json"
    current.write_text(
        '{"version":"v2","artifact":"energy_model_v2.joblib",'
        '"metadata":"energy_model_v2.json"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(service, "MODEL_DIR", models)
    monkeypatch.setattr(service, "PR3_ROOT", tmp_path / "пр3")
    monkeypatch.setattr(service, "CURRENT_PATH", current)
    monkeypatch.setattr(service, "initialize", lambda: None)

    assert service.rollback("v1")["version"] == "v1"
    pointer = json.loads(current.read_text(encoding="utf-8"))
    assert pointer["version"] == "v1"
    assert (models / pointer["artifact"]).resolve() == (
        pr3_models / "energy_model_v1.joblib"
    ).resolve()
    assert service.rollback("v2")["version"] == "v2"
    assert json.loads(current.read_text(encoding="utf-8"))["version"] == "v2"
