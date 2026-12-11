import numpy as np
from fastapi.testclient import TestClient

from energy_forecast import ROOT, modeling
from energy_forecast.ops import api, service


def test_bundled_database_and_models_are_usable():
    assert (ROOT / "data" / "energy.db").is_file()
    assert (ROOT / "data" / "raw" / "owid-energy-data.csv").is_file()
    assert (ROOT / "models" / "energy_model_v1.joblib").is_file()
    assert (ROOT / "models" / "energy_model_v2.joblib").is_file()

    data = modeling.EnergyDataset().load()
    train, test = modeling.TimeSplitter().split(data)
    assert train["year"].max() == 2015
    assert test["year"].min() > 2015

    model, metadata, pointer = service.active_model()
    sample = test[metadata["features"]].iloc[[0]]
    prediction = model.predict(sample)
    assert pointer["version"] == metadata["version"] == "v2"
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()

    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": "v2"}
        row = test.dropna(subset=metadata["features"]).iloc[0]
        response = client.post(
            "/predict",
            json={
                "iso_code": row["iso_code"],
                "country": row["country"],
                "year": int(row["year"]),
                **{name: float(row[name]) for name in metadata["features"] if name != "year"},
            },
        )
        assert response.status_code == 200
        assert response.json()["model_version"] == "v2"
        assert response.json()["prediction_twh"] >= 0
