import numpy as np
import pandas as pd

from energy_forecast.validation import (
    assess_acceptance,
    check_country_year_key,
    check_required_columns,
    check_share_ranges,
    check_target_domain,
    check_year_range,
    population_stability_index,
    run_quality_checks,
)


def valid_batch():
    return pd.DataFrame({
        "country": ["A", "B"],
        "iso_code": ["AAA", "BBB"],
        "year": [2021, 2022],
        "primary_energy_consumption": [10.0, 20.0],
        "fossil_share_energy": [60.0, 70.0],
        "gdp": [100.0, 200.0],
    })


def test_quality_checks_detect_corrupt_values_and_schema():
    batch = valid_batch()
    batch.loc[0, "year"] = 1800
    batch.loc[0, "primary_energy_consumption"] = -1
    batch.loc[0, "fossil_share_energy"] = 150
    batch = pd.concat([batch, batch.iloc[[1]]], ignore_index=True).drop(columns="gdp")

    checks = run_quality_checks(
        batch,
        {"country", "iso_code", "year", "primary_energy_consumption", "fossil_share_energy", "gdp"},
        (2021, 2025),
    )
    assert len(checks) == 5
    assert all(not check["passed"] for check in checks)


def test_psi_is_zero_for_identical_distribution_and_positive_after_shift():
    reference = np.arange(100, dtype=float)
    assert population_stability_index(reference, reference) == 0
    assert population_stability_index(reference, reference + 100) > 0


def test_metrics_helpers_cover_required_fields():
    batch = valid_batch()
    assert check_required_columns(batch, set(batch.columns)) == 0
    assert check_country_year_key(batch) == 0
    assert check_year_range(batch, 2021, 2025) == 0
    assert check_target_domain(batch) == 0
    assert check_share_ranges(batch) == 0


def test_acceptance_uses_predefined_error_thresholds_only():
    score = {"RMSE": 748.2, "MAE": 68.5, "MAPE_pct": 8.18, "R2": 0.957}
    assert assess_acceptance(score) == {
        "rmse_pass": True,
        "mae_pass": True,
        "mape_pass": True,
        "r2_pass": True,
    }

    score["RMSE"] = 1_001
    assert assess_acceptance(score)["rmse_pass"] is False
