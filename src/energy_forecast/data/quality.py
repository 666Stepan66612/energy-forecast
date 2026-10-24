"""Проверка требований к качеству данных D-01…D-09 для исходной части и новых порций.

Запуск:  uv run python -m energy_forecast.data.quality data/incoming/batch_01.csv
Каждая проверка возвращает число нарушений и действие; критические нарушения отклоняют порцию.
"""

import sys
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from energy_forecast import ROOT, load_params

TARGET = "primary_energy_consumption"
TARGET_MAX = 60_000  # ТВт·ч: в 1,2 раза выше максимума по странам (Китай, 2024 г. — около 49 000)
GROWTH_LIMIT = np.log(1.5)  # |ln(y_t / y_{t-1})| > ln 1,5 - рост более чем на 50 % или падение более чем на 33 %
IDENTITY_TOL = 0.01
COMPLETENESS = 0.9


@dataclass
class Check:
    id: str
    columns: str
    rule: str
    action: str
    critical: bool
    violations: int = 0
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.violations == 0


def _countries(df):
    iso = df["iso_code"].astype("string")
    return df[iso.notna() & ~iso.str.startswith("OWID")]


def check(df: pd.DataFrame, history: pd.DataFrame | None = None, expected_columns=None) -> list[Check]:
    """Проверить порцию df; history - уже принятые данные (нужны для темпа роста и полноты)."""
    out = []
    expected = list(expected_columns) if expected_columns is not None else list(df.columns)

    c = Check("D-01", "country, year", "ключ «страна — год» не пуст и уникален", "порция не обрабатывается", True)
    c.violations = int(df[["country", "year"]].isna().any(axis=1).sum() + df.duplicated(["country", "year"]).sum())
    out.append(c)

    c = Check("D-02", "все столбцы", "состав и порядок 130 столбцов совпадают с эталоном, признаки кроме country и "
              "iso_code числовые", "порция не обрабатывается", True)
    missing = set(expected) - set(df.columns)
    extra = set(df.columns) - set(expected)
    non_num = [col for col in df.columns if col not in ("country", "iso_code")
               and not pd.api.types.is_numeric_dtype(df[col])]
    c.violations = len(missing) + len(extra) + len(non_num)
    out.append(c)

    c = Check("D-03", "year", "год целый, не больше текущего; годы порции не раньше последнего принятого года "
              "минус 5 (допустимая ревизия)", "порция не обрабатывается", True)
    yr = df["year"]
    bad = (yr % 1 != 0) | (yr > date.today().year)
    if history is not None and len(history):
        bad |= yr < history["year"].max() - 5
    c.violations = int(bad.sum())
    out.append(c)

    cc = _countries(df)
    c = Check("D-04", TARGET, f"значение от 0 до {TARGET_MAX:,} ТВт·ч; 0 у страны — пропуск".replace(",", " "),
              "0 → пропуск, вне диапазона — запись исключается, предупреждение", False)
    y = cc[TARGET]
    c.violations = int(((y < 0) | (y > TARGET_MAX) | (y == 0)).sum())
    c.note = f"нулей: {int((y == 0).sum())}"
    out.append(c)

    twh = [col for col in df.columns if col.endswith(("_consumption", "_electricity", "_production"))]
    c = Check("D-05", "*_consumption, *_electricity, *_production", "объёмы неотрицательны",
              "значение → пропуск, предупреждение", False)
    c.violations = int(sum((cc[col] < 0).sum() for col in twh))
    out.append(c)

    shares = [col for col in df.columns if col.endswith(("_share_energy", "_share_elec", "_share_elec_exc_biofuel"))]
    c = Check("D-06", "*_share_energy, *_share_elec", "доли в диапазоне [0; 100] %",
              "значение → пропуск, предупреждение", False)
    c.violations = int(sum(((cc[col] < 0) | (cc[col] > 100)).sum() for col in shares))
    out.append(c)

    c = Check("D-07", "energy_per_capita, population, " + TARGET, "удельное потребление × население совпадает с "
              "целевой с точностью 1 %", "запись помечается, предупреждение", False)
    x = cc.dropna(subset=["energy_per_capita", "population", TARGET])
    x = x[x[TARGET] > 0]
    rel = (x["energy_per_capita"] * x["population"] / 1e9 - x[TARGET]).abs() / x[TARGET]
    c.violations = int((rel > IDENTITY_TOL).sum())
    out.append(c)

    both = pd.concat([_countries(history), cc]) if history is not None else cc
    both = both.drop_duplicates(["country", "year"], keep="last").sort_values(["country", "year"])
    prev = both.groupby("country")[TARGET].shift(1)
    step = both["year"] - both.groupby("country")["year"].shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.log(both[TARGET] / prev)
    jump = (step == 1) & np.isfinite(g) & (g.abs() > GROWTH_LIMIT) & both["year"].isin(df["year"].unique())
    c = Check("D-08", TARGET, "годовой темп роста от −33 % до +50 %", "запись помечается как выброс, остаётся, "
              "предупреждение", False)
    c.violations = int(jump.sum())
    out.append(c)

    c = Check("D-09", TARGET, "в каждом году порции целевая известна не менее чем у 90 % стран предыдущего "
              "полного года", "год помечается неполным и не используется для обучения", False)
    counts = both[both[TARGET].notna()].groupby("year").size()
    # каждый год сравнивается с предыдущим полным годом; годы до начала рядов целевой не проверяются
    incomplete, ref = [], None
    for yv in range(int(counts.index.min()), int(df["year"].max()) + 1):
        n = int(counts.get(yv, 0))
        if yv in set(df["year"]) and ref is not None and n < COMPLETENESS * ref:
            incomplete.append(yv)
        elif n:
            ref = n
    c.violations = len(incomplete)
    c.note = ", ".join(map(str, incomplete))
    out.append(c)
    return out


def report(checks: list[Check]) -> pd.DataFrame:
    return pd.DataFrame([{"id": c.id, "violations": c.violations, "critical": c.critical, "note": c.note}
                         for c in checks])


if __name__ == "__main__":
    p = load_params()
    hist = pd.read_csv(ROOT / p["split"]["initial_path"])
    batch = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else hist
    res = check(batch, None if batch is hist else hist, hist.columns)
    print(report(res).to_string(index=False))
    sys.exit(1 if any(c.critical and not c.passed for c in res) else 0)
