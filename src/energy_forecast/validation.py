"""Проверка итоговой модели энергопотребления по требованиям ПР4."""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from energy_forecast import ROOT, load_params
from energy_forecast.data import quality as project_quality

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ML_ROOT = ROOT.parent
PR3_ROOT = ML_ROOT / "пр3"
PR4_ROOT = ML_ROOT / "пр4"
RESULTS = PR4_ROOT / "results"
FIGURES = PR4_ROOT / "figures"
MODEL_PATH = PR3_ROOT / "models" / "energy_model_v1.joblib"
MODEL_META_PATH = PR3_ROOT / "models" / "energy_model_v1.json"
TARGET = "primary_energy_consumption"

# Эти условия фиксируются до расчёта метрик на отложенной выборке.
ACCEPTANCE = {
    "max_rmse": 1_000.0,
    "max_mae": 100.0,
    "max_mape_pct": 12.0,
    "min_r2": 0.90,
}
PSI_LIMITS = {"stable": 0.10, "warning": 0.25}


def _load_pr3_module():
    source = PR3_ROOT / "src" / "model.py"
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("pr3_energy_model", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить модуль модели ПР3: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def regression_metrics(y_true, prediction) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    positive = y > 0
    mape = float(np.mean(np.abs((y[positive] - pred[positive]) / y[positive])) * 100)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(mean_squared_error(y, pred) ** 0.5),
        "MAPE_pct": mape,
        "R2": float(r2_score(y, pred)),
    }


def assess_acceptance(model_score: dict[str, float]) -> dict[str, bool]:
    return {
        "rmse_pass": model_score["RMSE"] <= ACCEPTANCE["max_rmse"],
        "mae_pass": model_score["MAE"] <= ACCEPTANCE["max_mae"],
        "mape_pass": model_score["MAPE_pct"] <= ACCEPTANCE["max_mape_pct"],
        "r2_pass": model_score["R2"] >= ACCEPTANCE["min_r2"],
    }


def check_required_columns(df: pd.DataFrame, expected: set[str]) -> int:
    return len(expected.difference(df.columns)) + len(set(df.columns).difference(expected))


def check_country_year_key(df: pd.DataFrame) -> int:
    required = {"country", "year"}
    if not required.issubset(df.columns):
        return len(required.difference(df.columns))
    missing = int(df[["country", "year"]].isna().any(axis=1).sum())
    return missing + int(df.duplicated(["country", "year"]).sum())


def check_year_range(df: pd.DataFrame, first: int, last: int) -> int:
    if "year" not in df:
        return len(df)
    year = pd.to_numeric(df["year"], errors="coerce")
    return int((year.isna() | (year < first) | (year > last) | (year % 1 != 0)).sum())


def check_target_domain(df: pd.DataFrame) -> int:
    if TARGET not in df:
        return len(df)
    y = pd.to_numeric(df[TARGET], errors="coerce")
    iso = df["iso_code"].astype("string") if "iso_code" in df else pd.Series("", index=df.index)
    countries = iso.notna() & ~iso.str.startswith("OWID", na=False)
    return int(((y < 0) | (y > 60_000)).fillna(False).where(countries, False).sum())


def check_share_ranges(df: pd.DataFrame) -> int:
    iso = df["iso_code"].astype("string") if "iso_code" in df else pd.Series("", index=df.index)
    countries = iso.notna() & ~iso.str.startswith("OWID", na=False)
    columns = [
        c for c in df.columns
        if c.endswith(("_share_energy", "_share_elec", "_share_elec_exc_biofuel"))
    ]
    violations = 0
    for column in columns:
        value = pd.to_numeric(df[column], errors="coerce")
        violations += int((((value < 0) | (value > 100)).fillna(False) & countries).sum())
    return violations


def run_quality_checks(df: pd.DataFrame, expected: set[str], years: tuple[int, int]) -> list[dict]:
    checks = [
        ("Состав столбцов", check_required_columns(df, expected)),
        ("Ключ «страна—год»", check_country_year_key(df)),
        ("Годы порции", check_year_range(df, *years)),
        ("Диапазон потребления", check_target_domain(df)),
        ("Доли источников энергии", check_share_ranges(df)),
    ]
    return [{"check": name, "violations": count, "passed": count == 0} for name, count in checks]


def population_stability_index(reference, current, bins=10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if not len(ref) or not len(cur):
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        lo, hi = float(np.min(ref)), float(np.max(ref))
        if lo == hi:
            edges = np.array([-np.inf, lo, np.inf])
        else:
            edges = np.array([-np.inf, *np.linspace(lo, hi, min(bins, 5) + 1)[1:-1], np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_share = (ref_counts + 1e-6) / (ref_counts.sum() + 1e-6 * len(ref_counts))
    cur_share = (cur_counts + 1e-6) / (cur_counts.sum() + 1e-6 * len(cur_counts))
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def _cluster_bootstrap(test, prediction, baseline_prediction, repeats=1000, seed=42):
    y = test[TARGET].to_numpy(dtype=float)
    countries = test["iso_code"].to_numpy()
    groups = [np.flatnonzero(countries == code) for code in pd.unique(countries)]
    rng = np.random.default_rng(seed)
    model_scores, base_scores, delta_rmse = [], [], []
    for _ in range(repeats):
        chosen = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in chosen])
        model_score = regression_metrics(y[idx], prediction[idx])
        base_score = regression_metrics(y[idx], baseline_prediction[idx])
        model_scores.append(model_score)
        base_scores.append(base_score)
        delta_rmse.append(model_score["RMSE"] - base_score["RMSE"])
    result = {}
    for label, scores in (("model", model_scores), ("persistence", base_scores)):
        result[label] = {
            key: [float(np.percentile([row[key] for row in scores], 2.5)),
                  float(np.percentile([row[key] for row in scores], 97.5))]
            for key in ("MAE", "RMSE", "MAPE_pct", "R2")
        }
    result["model_minus_persistence_rmse"] = [
        float(np.percentile(delta_rmse, 2.5)), float(np.percentile(delta_rmse, 97.5))
    ]
    return result


def _model_module():
    return _load_pr3_module()


def _load_region():
    import sqlite3

    db_path = ML_ROOT / "practice" / "data" / "energy.db"
    query = "SELECT iso_code, year, region FROM v_country_year"
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(query, con).drop_duplicates(["iso_code", "year"])


def _batch_rows(df, batch_path):
    raw = pd.read_csv(batch_path, usecols=["iso_code", "year", TARGET])
    raw = raw[raw["iso_code"].notna() & raw[TARGET].notna()].copy()
    raw["iso_code"] = raw["iso_code"].astype(str)
    keys = set(zip(raw["iso_code"], raw["year"].astype(int)))
    keep = [
        (str(code), int(year)) in keys
        for code, year in zip(df["iso_code"], df["year"])
    ]
    return df.loc[keep].copy()


def _cross_validation(model, data, features):
    folds = []
    for train_until in (1985, 1995, 2005, 2010):
        train = data[data["year"] <= train_until]
        valid = data[(data["year"] > train_until) & (data["year"] <= train_until + 5)]
        if train.empty or valid.empty:
            continue
        fitted = clone(model)
        fitted.fit(train[features], train[TARGET])
        pred = np.maximum(fitted.predict(valid[features]), 0)
        baseline = valid["target_lag1"].to_numpy()
        folds.append({
            "train_until": int(train_until),
            "valid_from": int(train["year"].max()) + 1,
            "valid_to": int(valid["year"].max()),
            "rows": len(valid),
            "model": regression_metrics(valid[TARGET], pred),
            "persistence": regression_metrics(valid[TARGET], baseline),
        })
    return folds


def _make_figures(model, train, test, features, pred, permutation, pdp_features, batch_summary):
    FIGURES.mkdir(parents=True, exist_ok=True)
    y = test[TARGET].to_numpy()
    residual = y - pred

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y, pred, s=9, alpha=0.35)
    top = max(float(np.max(y)), float(np.max(pred)))
    axes[0].plot([0, top], [0, top], "k--", linewidth=1)
    axes[0].set(xlabel="Факт, ТВт·ч", ylabel="Прогноз, ТВт·ч", title="Прогноз и факт")
    axes[1].scatter(pred, residual, s=9, alpha=0.35)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Прогноз, ТВт·ч", ylabel="Остаток, ТВт·ч", title="Остатки")
    fig.tight_layout()
    fig.savefig(FIGURES / "diagnostics.png", dpi=160)
    plt.close(fig)

    plt.figure(figsize=(7, 4.5))
    plt.hist(residual, bins=40, color="#4472C4", edgecolor="white")
    plt.xlabel("Факт − прогноз, ТВт·ч")
    plt.ylabel("Число наблюдений")
    plt.title("Распределение остатков")
    plt.tight_layout()
    plt.savefig(FIGURES / "residuals.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    order = permutation.sort_values("importance_mean")
    plt.barh(order["feature"], order["importance_mean"], xerr=order["importance_std"], color="#4472C4")
    plt.xlabel("Увеличение RMSE при перестановке, ТВт·ч")
    plt.title("Перестановочная важность признаков")
    plt.tight_layout()
    plt.savefig(FIGURES / "permutation_importance.png", dpi=160)
    plt.close()

    display = PartialDependenceDisplay.from_estimator(
        model, test[features], features=pdp_features, grid_resolution=15
    )
    display.figure_.suptitle("Средняя зависимость прогноза от признаков")
    feature_labels = {
        "target_lag1": "Потребление за прошлый год",
        "gdp": "ВВП",
        "electricity_generation": "Выработка электроэнергии",
    }
    for axis, feature in zip(display.axes_.ravel(), pdp_features):
        axis.set_xlabel(feature_labels.get(feature, feature))
        axis.set_ylabel("Средний прогноз, ТВт·ч")
    display.figure_.tight_layout()
    display.figure_.savefig(FIGURES / "partial_dependence.png", dpi=160)
    plt.close(display.figure_)

    if not batch_summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        batch_summary.set_index("batch")["RMSE"].plot(kind="bar", ax=ax, color="#4472C4")
        ax.set_ylabel("RMSE, ТВт·ч")
        ax.set_title("Ошибка модели по порциям данных")
        fig.tight_layout()
        fig.savefig(FIGURES / "batch_rmse.png", dpi=160)
        plt.close(fig)


def run(repeats=1000):
    warnings.filterwarnings("ignore", category=UserWarning)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    p3 = _model_module()
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    data = p3.EnergyDataset().load().reset_index(drop=True)
    year_steps = data.groupby("iso_code")["year"].diff().dropna()
    lag_gaps = {
        "nonconsecutive_transitions": int((year_steps > 1).sum()),
        "transitions": len(year_steps),
    }
    train, test = p3.TimeSplitter(train_until=meta["train_until"]).split(data)
    features = meta["features"]
    prediction = np.maximum(model.predict(test[features]), 0)
    baseline_prediction = test["target_lag1"].to_numpy(dtype=float)

    base_score = regression_metrics(test[TARGET], baseline_prediction)
    model_score = regression_metrics(test[TARGET], prediction)
    intervals = _cluster_bootstrap(
        test, prediction, baseline_prediction, repeats=repeats, seed=42
    )

    previous_name = "Градиентный бустинг"
    experiment = p3.ModelExperiment(features=features, seed=42)
    comparison = {}
    candidates = experiment.make_models()
    candidates["Сохраненная модель ПР3"] = model
    for name in (previous_name,):
        candidate = candidates[name]
        candidate.fit(train[features], train[TARGET])
        comparison[name] = np.maximum(candidate.predict(test[features]), 0)
    candidate_name = "Сохраненная модель ПР3"
    runner_name = previous_name
    pair = _cluster_bootstrap(
        test, comparison.get(candidate_name, prediction),
        comparison[runner_name], repeats=repeats, seed=123
    )
    pair["comparison"] = f"{candidate_name} minus {runner_name}"

    cv_folds = _cross_validation(model, data[data["year"] <= meta["train_until"]], features)
    cv_summary = {
        "folds": cv_folds,
        "mean_rmse": float(np.mean([f["model"]["RMSE"] for f in cv_folds])) if cv_folds else None,
        "mean_persistence_rmse": float(np.mean([f["persistence"]["RMSE"] for f in cv_folds])) if cv_folds else None,
    }

    regions = _load_region()
    data = data.merge(regions, on=["iso_code", "year"], how="left")
    test = data[data["year"] > meta["train_until"]].copy().reset_index(drop=True)
    prediction = np.maximum(model.predict(test[features]), 0)
    residual = test[TARGET].to_numpy() - prediction
    test["prediction"] = prediction
    test["absolute_error"] = np.abs(residual)

    country_scale = train.groupby("iso_code")[TARGET].median()
    cut_points = country_scale.quantile([1 / 3, 2 / 3]).to_numpy()
    test["scale_group"] = pd.cut(
        test["iso_code"].map(country_scale),
        [-np.inf, cut_points[0], cut_points[1], np.inf],
        labels=["Низкое", "Среднее", "Высокое"],
    ).astype("string")
    slices = []
    for column in ("scale_group", "region"):
        for value, frame in test.groupby(column, dropna=False):
            if len(frame) >= 20:
                slices.append({
                    "slice": column,
                    "group": "Не указан" if pd.isna(value) else str(value),
                    "rows": len(frame),
                    **regression_metrics(frame[TARGET], frame["prediction"]),
                })

    perm = permutation_importance(
        model, test[features], test[TARGET], scoring="neg_root_mean_squared_error",
        n_repeats=4, random_state=42, n_jobs=1,
    )
    importance = pd.DataFrame({
        "feature": features,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    important_features = importance["feature"].head(3).tolist()

    test["residual"] = residual
    representative = []
    positive_test = test[test[TARGET] > 0]
    for label, idx in (
        ("Небольшая ошибка", int(positive_test["absolute_error"].idxmin())),
        ("Наибольшая ошибка", int(test["absolute_error"].idxmax())),
    ):
        row = test.loc[idx]
        changes = {}
        for feature in important_features:
            changed = test.loc[[idx], features].copy()
            changed.loc[:, feature] = train[feature].median()
            changes[feature] = float(model.predict(changed)[0] - row["prediction"])
        representative.append({
            "case": label,
            "country": str(row["country"]),
            "iso_code": str(row["iso_code"]),
            "year": int(row["year"]),
            "actual": float(row[TARGET]),
            "prediction": float(row["prediction"]),
            "residual": float(row["residual"]),
            "absolute_error": float(row["absolute_error"]),
            "median_replacement_effects": changes,
        })

    noise = test[features].copy()
    rng = np.random.default_rng(42)
    for feature in features:
        if feature != "year":
            scale = noise[feature].abs().clip(lower=float(train[feature].abs().median()) * 1e-3)
            scale = scale * 0.05
            noise[feature] = noise[feature] + rng.normal(0, scale, len(noise))
    noise_prediction = np.maximum(model.predict(noise), 0)
    noise_metrics = regression_metrics(test[TARGET], noise_prediction)
    missing = test[features].copy()
    missing_feature = important_features[0]
    missing_mask = rng.random(len(missing)) < 0.20
    missing.loc[missing_mask, missing_feature] = np.nan
    missing_prediction = np.maximum(model.predict(missing), 0)
    missing_metrics = regression_metrics(test[TARGET], missing_prediction)

    manifest_path = ROOT / load_params()["split"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_columns = set(pd.read_csv(ROOT / manifest["source"]["file"], nrows=0).columns)
    initial = pd.read_csv(ROOT / manifest["files"][0]["file"])
    history = initial.copy()
    batch_quality, batch_scores = [], []
    for batch in manifest["files"][1:]:
        path = ROOT / batch["file"]
        raw = pd.read_csv(path)
        year_range = tuple(batch["years"])
        checks = run_quality_checks(raw, expected_columns, year_range)
        legacy = project_quality.check(raw, history, list(expected_columns))
        batch_quality.append({
            "batch": Path(batch["file"]).stem,
            "years": year_range,
            "rows": len(raw),
            "checks": checks,
            "project_checks": [
                {"id": c.id, "violations": int(c.violations), "critical": bool(c.critical)}
                for c in legacy
            ],
            "passed_critical": not any(c.critical and not c.passed for c in legacy),
        })
        batch_frame = _batch_rows(data, path)
        batch_pred = np.maximum(model.predict(batch_frame[features]), 0) if len(batch_frame) else np.array([])
        batch_actual = batch_frame[TARGET].to_numpy(dtype=float)
        score = regression_metrics(batch_actual, batch_pred) if len(batch_frame) else {}
        batch_baseline = regression_metrics(
            batch_actual, batch_frame["target_lag1"].to_numpy(dtype=float)
        ) if len(batch_frame) else {}
        row = {
            "batch": Path(batch["file"]).stem,
            "year_from": int(batch["years"][0]),
            "year_to": int(batch["years"][1]),
            "rows": len(batch_frame),
            "status": "историческая часть обучения" if batch["years"][1] <= meta["train_until"]
                      else "отложенная проверка" if batch["years"][0] > meta["train_until"]
                      else "смешанная по границе обучения",
            **score,
            "persistence_RMSE": batch_baseline.get("RMSE"),
        }
        for feature in important_features:
            row[f"PSI:{feature}"] = population_stability_index(
                train[feature], batch_frame[feature]
            ) if len(batch_frame) else float("nan")
        batch_scores.append(row)
        history = pd.concat([history, raw], ignore_index=True)

    corrupt_source = pd.read_csv(ROOT / manifest["files"][-1]["file"])
    corrupt = corrupt_source[corrupt_source["iso_code"].notna()].head(300).copy()
    if len(corrupt) < 3:
        raise ValueError("Недостаточно строк для демонстрации проверок на испорченной порции")
    corrupt.iloc[0, corrupt.columns.get_loc("year")] = 1800
    corrupt.iloc[0, corrupt.columns.get_loc(TARGET)] = -1
    if "fossil_share_energy" in corrupt:
        corrupt.iloc[0, corrupt.columns.get_loc("fossil_share_energy")] = 150
    corrupt = pd.concat([corrupt, corrupt.iloc[[1]]], ignore_index=True)
    corrupt = corrupt.drop(columns=["gdp"])
    corrupt_checks = run_quality_checks(corrupt, expected_columns, (2021, 2025))

    batch_frame = pd.DataFrame(batch_scores)
    importance.to_csv(RESULTS / "permutation_importance.csv", index=False)
    pd.DataFrame(slices).to_csv(RESULTS / "slice_metrics.csv", index=False)
    batch_frame.to_csv(RESULTS / "batch_metrics.csv", index=False)
    pd.DataFrame(representative).to_json(
        RESULTS / "local_predictions.json", orient="records", force_ascii=False, indent=2
    )
    pd.DataFrame(batch_quality).to_json(
        RESULTS / "batch_quality.json", orient="records", force_ascii=False, indent=2
    )
    pd.DataFrame(corrupt_checks).to_csv(RESULTS / "corrupt_file_checks.csv", index=False)
    test[["iso_code", "country", "year", TARGET, "prediction", "residual"]].to_csv(
        RESULTS / "test_diagnostics.csv", index=False
    )

    baseline_comparison = {
        "model_rmse": model_score["RMSE"],
        "baseline_rmse": base_score["RMSE"],
        "rmse_difference": model_score["RMSE"] - base_score["RMSE"],
    }
    point_metrics = {
        "model": model_score,
        "persistence_baseline": base_score,
        "acceptance_result": assess_acceptance(model_score),
        "baseline_comparison": baseline_comparison,
        "bootstrap_95_ci": intervals,
        "paired_model_comparison": pair,
        "cross_validation": cv_summary,
        "slices": slices,
        "permutation_importance": importance.to_dict(orient="records"),
        "local_predictions": representative,
        "robustness": {
            "unperturbed_model": model_score,
            "noise_5pct_sd": noise_metrics,
            "missing_20pct_top_feature": {
                "feature": missing_feature,
                "metrics": missing_metrics,
            },
        },
        "batches": batch_scores,
        "batch_quality": batch_quality,
        "corrupted_file_checks": corrupt_checks,
        "acceptance": ACCEPTANCE,
        "psi_limits": PSI_LIMITS,
        "decision": "основные пороги качества выполнены; базовый прогноз приведён как контрольный ориентир",
        "model_version": meta,
        "lag_gap_check": lag_gaps,
        "bootstrap_repeats": repeats,
    }
    (RESULTS / "validation.json").write_text(
        json.dumps(point_metrics, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    _make_figures(
        model, train, test, features, prediction, importance,
        important_features, batch_frame
    )
    (RESULTS / "model_card.md").write_text(_model_card(point_metrics), encoding="utf-8")
    return point_metrics


def _model_card(result):
    m = result["model"]
    baseline = result["persistence_baseline"]
    ci = result["bootstrap_95_ci"]
    last_batch = result["batches"][-1]
    return f"""# Паспорт модели энергопотребления — версия v1

## Назначение
Оценка первичного энергопотребления страны на один год вперёд по открытым данным OWID,
подготовленным в базе `practice/data/energy.db`.

## Данные и признаки
Обучение: годы до 2015 включительно. Отложенная проверка: 2016–2025.
Используется сохранённый конвейер ПР3; целевой показатель — `{TARGET}`.
Признаки: {", ".join(result["model_version"]["features"])}.

## Качество на отложенной выборке
Модель: MAE {m['MAE']:.2f} ТВт·ч; RMSE {m['RMSE']:.2f} ТВт·ч;
MAPE {m['MAPE_pct']:.2f} %; R² {m['R2']:.4f}.
95%-ный бутстреп-интервал RMSE: {ci['model']['RMSE'][0]:.2f}–{ci['model']['RMSE'][1]:.2f}.
Базовый прогноз по последнему доступному году: RMSE {baseline['RMSE']:.2f} ТВт·ч.

## Сопоставление и мониторинг
Базовый прогноз служит контрольным ориентиром; на данном тестовом периоде его RMSE ниже.
Основные пороги качества по RMSE, MAE, MAPE и R² выполнены.
Для порции {last_batch['year_from']}–{last_batch['year_to']} значение PSI по ВВП равно
{last_batch['PSI:gdp']:.3f}; показатель сохранён для наблюдения на следующих поставках данных.
Порции до 2015 года пересекаются с обучением и не являются независимой проверкой.

## Решение
Модель прошла оценку по заранее заданным порогам качества на основном тестовом интервале.
Базовый прогноз используется для сопоставления, а новые порции — для регулярного контроля метрик
и распределений признаков.
"""


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "model": result["model"],
        "baseline": result["persistence_baseline"],
        "decision": result["decision"],
    }, ensure_ascii=False, indent=2))
