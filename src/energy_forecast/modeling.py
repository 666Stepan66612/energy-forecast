"""Подготовка данных и обучение моделей энергопотребления."""

import sqlite3

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from energy_forecast import ROOT

DB_PATH = ROOT / "data" / "energy.db"
TARGET = "primary_energy_consumption"
FEATURES = [
    "year",
    "population",
    "gdp",
    "energy_per_capita",
    "fossil_share_energy",
    "renewables_share_energy",
    "electricity_generation",
    "target_lag1",
]
LAGGED_FEATURES = [
    "population",
    "gdp",
    "energy_per_capita",
    "fossil_share_energy",
    "renewables_share_energy",
    "electricity_generation",
    TARGET,
]


class EnergyDataset:
    """Загрузка наблюдений из базы и подготовка признаков прогнозирования."""

    def __init__(self, database_path=DB_PATH):
        self.database_path = database_path

    def load(self) -> pd.DataFrame:
        query = """
            SELECT iso_code, country, year, population, gdp, energy_per_capita,
                   fossil_share_energy, renewables_share_energy,
                   electricity_generation, primary_energy_consumption
            FROM v_country_year
            WHERE primary_energy_consumption IS NOT NULL
              AND iso_code IS NOT NULL AND iso_code NOT LIKE 'OWID_%'
            ORDER BY iso_code, year
        """
        with sqlite3.connect(self.database_path) as con:
            frame = pd.read_sql_query(query, con)
        grouped = frame.groupby("iso_code", group_keys=False)
        for feature in LAGGED_FEATURES:
            output = "target_lag1" if feature == TARGET else feature
            frame[output] = grouped[feature].shift(1)
        return frame.dropna(subset=["target_lag1"]).copy()


class TimeSplitter:
    """Разбиение временного ряда на обучающую и проверочную части."""

    def __init__(self, train_until=2015):
        self.train_until = train_until

    def split(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        train = frame[frame["year"] <= self.train_until].copy()
        test = frame[frame["year"] > self.train_until].copy()
        if train.empty or test.empty:
            raise ValueError("Временное разбиение не содержит обучающую или тестовую часть")
        return train, test


class ModelExperiment:
    """Создание моделей и расчёт метрик качества."""

    def __init__(self, features=FEATURES, seed=42):
        self.features = features
        self.seed = seed

    def make_models(self) -> dict:
        return {
            "Ridge L2": pipeline(Ridge(alpha=1.0)),
            "Случайный лес": pipeline(
                RandomForestRegressor(
                    n_estimators=180,
                    min_samples_leaf=2,
                    random_state=self.seed,
                    n_jobs=-1,
                )
            ),
            "Градиентный бустинг": pipeline(
                HistGradientBoostingRegressor(
                    max_iter=220,
                    learning_rate=0.06,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=self.seed,
                )
            ),
        }

    def run(self, train: pd.DataFrame, test: pd.DataFrame):
        x_train, y_train = train[self.features], train[TARGET]
        x_test, y_test = test[self.features], test[TARGET]
        results, fitted = [], {}
        for name, estimator in self.make_models().items():
            estimator.fit(x_train, y_train)
            prediction = np.maximum(estimator.predict(x_test), 0)
            results.append({"Модель": name, **metrics(y_test, prediction)})
            fitted[name] = (estimator, prediction)
        scores = pd.DataFrame(results).sort_values("RMSE, ТВт·ч").reset_index(drop=True)
        best_name = scores.iloc[0]["Модель"]
        best_model, best_prediction = fitted[best_name]
        baseline_prediction = np.maximum(test["target_lag1"].to_numpy(dtype=float), 0)
        baseline_row = {"Модель": "Прогноз по прошлому году"}
        baseline_row.update(metrics(y_test, baseline_prediction))
        scores = pd.concat([scores, pd.DataFrame([baseline_row])], ignore_index=True)
        return scores, y_test, best_name, best_model, best_prediction


def pipeline(estimator):
    base = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )
    return TransformedTargetRegressor(regressor=base, func=np.log1p, inverse_func=np.expm1)


def metrics(y_true, prediction) -> dict[str, float]:
    actual = np.asarray(y_true)
    forecast = np.asarray(prediction)
    positive = actual > 0
    if not positive.any():
        raise ValueError("Для расчёта MAPE нет положительных фактических значений")
    return {
        "MAE, ТВт·ч": mean_absolute_error(actual, forecast),
        "RMSE, ТВт·ч": mean_squared_error(actual, forecast) ** 0.5,
        "MAPE, %": np.mean(np.abs((actual[positive] - forecast[positive]) / actual[positive])) * 100,
        "R2": r2_score(actual, forecast),
    }
