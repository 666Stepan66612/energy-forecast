"""Предметный разведочный анализ исходной части данных (data/initial/initial.csv).

Функции возвращают таблицы и числа, на которые опираются выводы EDA, и строят графики.
Используются ноутбуком notebooks/01_eda.ipynb и генератором отчёта.
"""

import re
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

if "ipykernel" not in sys.modules:  # в ноутбуке графики показываются встроенно
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from energy_forecast import ROOT, load_params

TARGET = "primary_energy_consumption"
SHOCK_YEARS = [1974, 1975, 1980, 1981, 1982]  # нефтяные кризисы
CALM_FROM, CALM_TO = 1966, 2005
G7 = ["United States", "Japan", "Germany", "France", "United Kingdom", "Italy", "Canada"]

# ---------------------------------------------------------------- загрузка


def load(path=None) -> pd.DataFrame:
    p = load_params()
    return pd.read_csv(path or ROOT / p["split"]["initial_path"])


def countries(df: pd.DataFrame) -> pd.DataFrame:
    """Только страны: у регионов и агрегатов OWID код ISO пустой или начинается с «OWID_»."""
    iso = df["iso_code"].astype("string")
    return df[iso.notna() & ~iso.str.startswith("OWID")].copy()


def with_growth(c: pd.DataFrame) -> pd.DataFrame:
    """Ряды целевой переменной по странам и её годовой логарифмический темп роста g."""
    t = c[c[TARGET].notna()].sort_values(["country", "year"]).copy()
    prev = t.groupby("country")[TARGET].shift(1)
    consecutive = t["year"] - t.groupby("country")["year"].shift(1) == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.log(t[TARGET] / prev)
    t["g"] = g.where(consecutive & np.isfinite(g))
    t["g_lag1"] = t.groupby("country")["g"].shift(1)
    t["log_size_lag1"] = np.log(prev.where(prev > 0))
    return t


# ---------------------------------------------------------------- структура

# (группа, правило по имени столбца, единицы, смысл) - правила проверяются по порядку
GROUPS = [
    ("Идентификаторы", r"^(country|year|iso_code)$", "—", "страна (регион), год, код ISO 3166-1"),
    ("Население и ВВП", r"^(population|gdp)$", "чел.; межд. $ 2011", "демография и экономика"),
    ("Изменение потребления и производства", r"_change_(pct|twh)$", "%; ТВт·ч", "прирост к прошлому году"),
    ("Потребление по источникам", r"_consumption$", "ТВт·ч", "первичная энергия по видам топлива"),
    ("Доли в первичной энергии", r"_share_energy$", "%", "структура энергобаланса"),
    ("Потребление на душу", r"(_energy_per_capita|^energy_per_capita|_cons_per_capita)$", "кВт·ч/чел.",
     "удельное потребление"),
    ("Производство топлива", r"_(production|prod_per_capita)$", "ТВт·ч; кВт·ч/чел.", "добыча угля, нефти, газа"),
    ("Производство и спрос на электроэнергию", (r"(_electricity|^electricity_generation|^electricity_demand"
     r"|^net_elec_imports)$"), "ТВт·ч", "генерация по источникам, спрос, сальдо"),
    ("Электроэнергия на душу", (r"(_elec_per_capita|_per_capita_exc_biofuel|^per_capita_electricity"
     r"|^electricity_demand_per_capita)$"), "кВт·ч/чел.", "удельная генерация и спрос"),
    ("Доли в электроэнергии", r"(_share_elec|_share_elec_exc_biofuel|_share_demand|^electricity_share_energy)$",
     "%", "структура генерации"),
    ("Прочие показатели", r".*", "разные", "углеродоёмкость, выбросы, энергоёмкость ВВП"),
]


def column_group(col: str) -> str:
    for name, rule, *_ in GROUPS:
        if re.search(rule, col):
            return name
    return GROUPS[-1][0]


def column_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    c = countries(df)
    c = c[c["year"] >= 1965]
    return pd.DataFrame({
        "column": df.columns,
        "group": [column_group(col) for col in df.columns],
        "dtype": [str(t) for t in df.dtypes],
        "fill_share": [c[col].notna().mean() for col in df.columns],
    })


def structure(df: pd.DataFrame) -> pd.DataFrame:
    """Сводка по группам признаков: число столбцов, тип, единицы, средняя заполненность у стран с 1965 г."""
    d = column_dictionary(df)
    meta = {name: (unit, meaning) for name, _, unit, meaning in GROUPS}
    rows = []
    for name, _, _, _ in GROUPS:
        part = d[d.group == name]
        if part.empty:
            continue
        numeric = [pd.api.types.is_numeric_dtype(df[col]) for col in part.column]
        types = "числовой" if all(numeric) else ("строковый" if not any(numeric) else "строковый, целый")
        rows.append({"group": name, "n": len(part), "type": types, "unit": meta[name][0],
                     "meaning": meta[name][1], "fill": part.fill_share.mean(),
                     "example": ", ".join(part.column.head(2))})
    return pd.DataFrame(rows)


def overview(df: pd.DataFrame) -> dict:
    c = countries(df)
    t = with_growth(c)
    return {
        "rows": len(df), "cols": df.shape[1], "year_min": int(df.year.min()), "year_max": int(df.year.max()),
        "country_rows": len(c), "n_countries": c.country.nunique(), "agg_rows": len(df) - len(c),
        "n_aggregates": df.country.nunique() - c.country.nunique(),
        "target_rows": len(t), "target_countries": t.country.nunique(),
        "start_1965": int((t.groupby("country").year.min() == 1965).sum()),
        "start_1980": int((t.groupby("country").year.min() == 1980).sum()),
        "numeric": int(df.select_dtypes("number").shape[1]),
    }


# ---------------------------------------------------------------- целевая переменная


def target_stats(df: pd.DataFrame) -> dict:
    t = with_growth(countries(df))
    y, g = t[TARGET], t["g"].dropna()
    pos = y[y > 0]
    return {
        "n": len(y), "mean": y.mean(), "median": y.median(), "std": y.std(), "min": y.min(), "max": y.max(),
        "q25": y.quantile(0.25), "q75": y.quantile(0.75), "skew": stats.skew(y),
        "log_skew": stats.skew(np.log10(pos)), "zeros": int((y == 0).sum()),
        "zero_countries": sorted(t.loc[y == 0, "country"].unique()),
        "g_n": len(g), "g_mean": g.mean(), "g_median": g.median(), "g_std": g.std(), "g_skew": stats.skew(g),
        "g_kurt": stats.kurtosis(g), "g_q05": g.quantile(0.05), "g_q95": g.quantile(0.95),
        "g_neg_share": (g < 0).mean(),
        "top": t[t.year == t.year.max()].nlargest(3, TARGET)[["country", TARGET]].values.tolist(),
    }


# ---------------------------------------------------------------- качество данных


def quality(df: pd.DataFrame) -> dict:
    c = countries(df)
    t = with_growth(c)
    share_cols = [col for col in df.columns if col.endswith(("_share_energy", "_share_elec"))]
    twh_cols = [col for col in df.columns if col.endswith(("_consumption", "_electricity", "_production"))
                and col != "net_elec_imports"]
    share_bad = int(sum(((c[col] < 0) | (c[col] > 100)).sum() for col in share_cols))
    twh_neg = int(sum((c[col] < 0).sum() for col in twh_cols))
    x = t.dropna(subset=["energy_per_capita", "population"])
    x = x[x[TARGET] > 0]
    pc_rel = (x.energy_per_capita * x.population / 1e9 - x[TARGET]).abs() / x[TARGET]
    y = t.dropna(subset=["fossil_fuel_consumption", "low_carbon_consumption"])
    y = y[y[TARGET] > 0]
    sum_rel = ((y.fossil_fuel_consumption + y.low_carbon_consumption) - y[TARGET]).abs() / y[TARGET]
    big = t[t["g"].abs() > np.log(1.5)]
    imports = c["net_elec_imports_share_demand"]
    return {
        "dup_key": int(df.duplicated(["country", "year"]).sum()),
        "dup_full": int(df.duplicated().sum()),
        "missing_total": float(df.isna().mean().mean()),
        "missing_target_since_1980": float(c.loc[c.year >= 1980, TARGET].isna().mean()),
        "share_cols": len(share_cols), "share_bad": share_bad,
        "imports_share_out": int(((imports < 0) | (imports > 100)).sum()),
        "twh_cols": len(twh_cols), "twh_neg": twh_neg,
        "target_zeros": int((t[TARGET] == 0).sum()),
        "pc_identity_median": float(pc_rel.median()), "pc_identity_bad": float((pc_rel > 0.01).mean()),
        "sum_identity_n": len(y), "sum_identity_median": float(sum_rel.median()),
        "sum_identity_bad": float((sum_rel > 0.01).mean()),
        "outliers": len(big), "outlier_countries": big.country.nunique(),
        "outlier_examples": big.reindex(big["g"].abs().sort_values(ascending=False).index)
        [["country", "year", "g"]].head(6).values.tolist(),
        "agg_rows": len(df) - len(c),
    }


def missing_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Доля пропусков по группам признаков и десятилетиям (только страны)."""
    c = countries(df)
    c = c[c.year >= 1960]
    d = column_dictionary(df)
    decade = (c.year // 10 * 10).astype(int)
    out = {}
    for name, _, _, _ in GROUPS[1:-1]:
        cols = d.loc[d.group == name, "column"]
        out[name] = c[cols].isna().mean(axis=1).groupby(decade).mean()
    return pd.DataFrame(out).T


# ---------------------------------------------------------------- связи признаков

KEY_FEATURES = {
    "log_target": "ln потребления",
    "log_population": "ln населения",
    "log_gdp": "ln ВВП",
    "log_gdp_pc": "ln ВВП на душу",
    "log_energy_pc": "ln энергии на душу",
    "fossil_share_energy": "доля ископаемого",
    "renewables_share_energy": "доля ВИЭ",
    "oil_share_energy": "доля нефти",
    "g": "темп роста g",
    "g_lag1": "темп роста g (t−1)",
}


def key_frame(df: pd.DataFrame) -> pd.DataFrame:
    t = with_growth(countries(df))
    t = t[(t[TARGET] > 0) & (t.year >= 1980)].copy()
    t["log_target"] = np.log(t[TARGET])
    t["log_population"] = np.log(t["population"])
    t["log_gdp"] = np.log(t["gdp"])
    t["log_gdp_pc"] = np.log(t["gdp"] / t["population"])
    t["log_energy_pc"] = np.log(t["energy_per_capita"].where(t["energy_per_capita"] > 0))
    return t


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    t = key_frame(df)
    return t[list(KEY_FEATURES)].corr(method="spearman").rename(index=KEY_FEATURES, columns=KEY_FEATURES)


def target_links(df: pd.DataFrame) -> pd.DataFrame:
    """Связь признаков с уровнем и с темпом роста целевой переменной (ранговая корреляция)."""
    t = key_frame(df)
    rows = []
    for col, name in KEY_FEATURES.items():
        if col in ("log_target", "g"):
            continue
        a = t[[col, "log_target"]].dropna()
        b = t[[col, "g"]].dropna()
        rows.append({"feature": name, "rho_level": stats.spearmanr(a[col], a["log_target"])[0],
                     "rho_growth": stats.spearmanr(b[col], b["g"])[0], "n": len(a)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- утечки


def leakage(df: pd.DataFrame) -> list[dict]:
    """Признаки, которые раскрывают целевую переменную или не известны в момент прогноза."""
    q = quality(df)
    d = column_dictionary(df)
    n_cons = int((d.group == "Потребление по источникам").sum()) - 1
    n_share = int((d.group == "Доли в первичной энергии").sum())
    n_change = int((d.group == "Изменение потребления и производства").sum())
    n_pc = int((d.group == "Потребление на душу").sum())
    return [
        {"features": "energy_per_capita", "reason": "точно равен целевой, делённой на население "
         f"(медианное расхождение {q['pc_identity_median'] * 100:.4f} %)", "decision": "только с лагом ≥ 1 год"},
        {"features": "energy_cons_change_pct, energy_cons_change_twh", "reason": "прирост целевой к прошлому "
         "году — прямая разность целевой", "decision": "исключить, вместо них — лаговые темпы роста"},
        {"features": f"*_consumption ({n_cons}), в т. ч. fossil_fuel_consumption, low_carbon_consumption",
         "reason": "слагаемые целевой: сумма ископаемых и низкоуглеродных источников совпадает с ней "
         f"(медиана расхождения {q['sum_identity_median'] * 100:.2f} %)", "decision": "только с лагом ≥ 1 год"},
        {"features": f"*_share_energy ({n_share}), *_energy_per_capita ({n_pc - 1})",
         "reason": "вычисляются из потребления того же года", "decision": "только с лагом ≥ 1 год"},
        {"features": f"прочие *_change_* ({n_change - 2})", "reason": "известны только по итогам года",
         "decision": "только с лагом ≥ 1 год"},
        {"features": "gdp", "reason": "в наборе запаздывает на 2–3 года и отсутствует за год прогноза",
         "decision": "лаг + прогноз ВВП МВФ"},
        {"features": "population", "reason": "есть прогноз ООН на будущие годы — утечки нет",
         "decision": "использовать прогноз ООН на год t + h"},
    ]


# ---------------------------------------------------------------- гипотезы


def hypotheses(df: pd.DataFrame) -> list[dict]:
    t = with_growth(countries(df))
    out = []

    # H1: энергопотребление на душу растёт с ВВП на душу (поперечный срез последнего года)
    z = t[(t.year == t.year.max()) & (t[TARGET] > 0)].dropna(subset=["gdp", "population"])
    lx, ly = np.log(z.gdp / z.population), np.log(z[TARGET] * 1e9 / z.population)
    lr = stats.linregress(lx, ly)
    rho, p = stats.spearmanr(lx, ly)
    out.append({"id": "H1", "year": int(t.year.max()), "n": len(z), "rho": rho, "p": p, "slope": lr.slope,
                "slope_se": lr.stderr, "r2": lr.rvalue ** 2, "confirmed": bool(rho > 0 and p < 0.05)})

    # H2: малые страны имеют более волатильный темп роста (дисперсия по квартилям размера)
    v = t.dropna(subset=["g", "log_size_lag1"])
    v = v[v.year >= 1980]
    qn = pd.qcut(v.log_size_lag1, 4, labels=False)
    stds = v.g.groupby(qn).std()
    lev = stats.levene(v.g[qn == 0], v.g[qn == 3])
    rho2, p2 = stats.spearmanr(v.log_size_lag1, v.g.abs())
    out.append({"id": "H2", "n": len(v), "std_q": stds.tolist(), "ratio": stds.iloc[0] / stds.iloc[-1],
                "levene_W": lev.statistic, "p": lev.pvalue, "rho": rho2, "rho_p": p2,
                "confirmed": bool(lev.pvalue < 0.05 and stds.iloc[0] > stds.iloc[-1])})

    # H3: темп роста инерционен - прошлогодний темп положительно связан с текущим
    w = t.dropna(subset=["g", "g_lag1"])
    w = w[w.year >= 1982]
    rho_all, p_all = stats.spearmanr(w.g, w.g_lag1)
    r_all = np.corrcoef(w.g, w.g_lag1)[0, 1]
    big = w[w.country.isin(G7)]
    rho_big, p_big = stats.spearmanr(big.g, big.g_lag1)
    q4 = w[w.log_size_lag1 >= w.log_size_lag1.quantile(0.75)]
    rho_q4, p_q4 = stats.spearmanr(q4.g, q4.g_lag1)
    out.append({"id": "H3", "n": len(w), "rho": rho_all, "p": p_all, "pearson": r_all,
                "rho_big": rho_big, "p_big": p_big, "n_big": len(big), "rho_q4": rho_q4, "p_q4": p_q4,
                "n_q4": len(q4), "confirmed": "частично"})

    # H4: кризисы синхронны - в годы нефтяных кризисов доля стран со снижением потребления выше
    s = t.dropna(subset=["g"])
    s = s[(s.year >= CALM_FROM) & (s.year <= CALM_TO)]
    dec = s.g < 0
    shock = s.year.isin(SHOCK_YEARS)
    table = [[int(dec[shock].sum()), int((~dec[shock]).sum())], [int(dec[~shock].sum()), int((~dec[~shock]).sum())]]
    chi2, p4, *_ = stats.chi2_contingency(table)
    by_year = dec.groupby(s.year).mean()
    out.append({"id": "H4", "share_shock": dec[shock].mean(), "share_other": dec[~shock].mean(),
                "chi2": chi2, "p": p4, "by_year": by_year, "max_year": int(by_year.idxmax()),
                "max_share": by_year.max(), "confirmed": bool(p4 < 0.05 and dec[shock].mean() > dec[~shock].mean())})
    return out


# ---------------------------------------------------------------- графики

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e3e7ec"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"

plt.rcParams.update({
    "font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 220,
})
_comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def _save(fig, path):
    if path:
        fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
    return fig


def plot_split(raw: pd.DataFrame, manifest: dict, path=None):
    """Число строк по годам и границы исходной части и порций."""
    per_year = raw.groupby("year").size()
    with_t = raw[raw[TARGET].notna()].groupby("year").size().reindex(per_year.index, fill_value=0)
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    colors = [MUTED, BLUE, ORANGE, AQUA, YELLOW]
    for f, color in zip(manifest["files"], colors):
        a, b = f["years"]
        yrs = per_year.loc[a:b]
        label = "исходная часть" if f["file"].endswith("initial.csv") else f["file"].split("/")[-1]
        ax.bar(yrs.index, yrs.values, width=0.86, color=color, alpha=0.35 if color == MUTED else 0.9, label=label)
    ax.plot(with_t.index, with_t.values, color=INK, lw=1.4, label="строк с целевой переменной")
    ax.set_xlim(1899, per_year.index.max() + 1)
    ax.set_xlabel("Год")
    ax.set_ylabel("Число строк")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=10)
    return _save(fig, path)


def plot_target(df: pd.DataFrame, path=None):
    t = with_growth(countries(df))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    y = t.loc[t[TARGET] > 0, TARGET]
    a1.hist(np.log10(y), bins=40, color=BLUE, edgecolor="white", linewidth=0.6)
    a1.set_xlabel("lg потребления, ТВт·ч")
    a1.set_ylabel("Число наблюдений")
    a1.set_title("Уровень (логарифмическая шкала)", fontsize=11, color=INK)
    a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{10 ** v:g}".replace(".", ",")))
    g = t["g"].dropna().clip(-0.6, 0.6)
    a2.hist(g, bins=48, color=ORANGE, edgecolor="white", linewidth=0.6)
    a2.axvline(0, color=INK, lw=1)
    a2.set_xlabel("Темп роста g (обрезан до ±0,6)")
    a2.set_title("Годовой логарифмический темп роста", fontsize=11, color=INK)
    a2.xaxis.set_major_formatter(_comma)
    fig.tight_layout()
    return _save(fig, path)


def plot_missing(df: pd.DataFrame, path=None):
    m = missing_by_group(df)
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(m.shape[1]), [f"{d}-е" for d in m.columns])
    ax.set_yticks(range(m.shape[0]), m.index)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            val = m.values[i, j]
            ax.text(j, i, f"{val * 100:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if val > 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, format=PercentFormatter(1.0))
    cb.outline.set_visible(False)
    ax.set_xlabel("Десятилетие")
    return _save(fig, path)


def plot_corr(df: pd.DataFrame, path=None):
    m = correlations(df)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(m)), m.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(m)), m.index)
    ax.grid(False)
    for i in range(len(m)):
        for j in range(len(m)):
            val = m.values[i, j]
            ax.text(j, i, f"{val:.2f}".replace(".", ","), ha="center", va="center", fontsize=8.5,
                    color="white" if abs(val) > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    return _save(fig, path)


def plot_h1(df: pd.DataFrame, path=None):
    t = with_growth(countries(df))
    z = t[(t.year == t.year.max()) & (t[TARGET] > 0)].dropna(subset=["gdp", "population"])
    x, y = z.gdp / z.population, z[TARGET] * 1e9 / z.population
    lr = stats.linregress(np.log10(x), np.log10(y))
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.scatter(x, y, s=22, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.5, label="страна")
    xs = np.logspace(np.log10(x.min()), np.log10(x.max()), 50)
    ax.plot(xs, 10 ** (lr.intercept + lr.slope * np.log10(xs)), color=ORANGE, lw=2,
            label=f"регрессия в логарифмах, наклон {lr.slope:.2f}".replace(".", ","))
    for name in ("United States", "China", "India", "Russia", "Germany"):
        r = z[z.country == name]
        if len(r):
            ax.annotate({"United States": "США", "China": "Китай", "India": "Индия", "Russia": "Россия",
                         "Germany": "Германия"}[name], (float(x[r.index[0]]), float(y[r.index[0]])),
                        xytext=(5, -10), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("ВВП на душу населения, межд. $")
    ax.set_ylabel("Энергия на душу, кВт·ч")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    return _save(fig, path)


def plot_h2_h3(df: pd.DataFrame, path=None):
    h = {x["id"]: x for x in hypotheses(df)}
    t = with_growth(countries(df))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    labels = ["Q1\n(малые)", "Q2", "Q3", "Q4\n(крупные)"]
    a1.bar(labels, h["H2"]["std_q"], color=BLUE, width=0.6)
    for i, s in enumerate(h["H2"]["std_q"]):
        a1.text(i, s + 0.004, f"{s:.3f}".replace(".", ","), ha="center", fontsize=9.5, color=INK)
    a1.set_ylabel("Ст. отклонение темпа роста")
    a1.set_title("H2: волатильность по квартилям размера", fontsize=10.5, color=INK)
    a1.yaxis.set_major_formatter(_comma)
    w = t.dropna(subset=["g", "g_lag1"])
    w = w[w.year >= 1982]
    big = w[w.country.isin(G7)]
    a2.scatter(big.g_lag1, big.g, s=16, color=ORANGE, alpha=0.8, edgecolor="white", linewidth=0.4)
    lr = stats.linregress(big.g_lag1, big.g)
    xs = np.linspace(big.g_lag1.min(), big.g_lag1.max(), 10)
    a2.plot(xs, lr.intercept + lr.slope * xs, color=INK, lw=1.5)
    a2.set_xlabel("Темп роста в году t − 1")
    a2.set_ylabel("Темп роста в году t")
    a2.set_title("H3: инерционность роста, страны G7", fontsize=10.5, color=INK)
    a2.xaxis.set_major_formatter(_comma)
    a2.yaxis.set_major_formatter(_comma)
    fig.tight_layout()
    return _save(fig, path)


def plot_h4(df: pd.DataFrame, path=None):
    h = {x["id"]: x for x in hypotheses(df)}["H4"]
    s = h["by_year"]
    fig, ax = plt.subplots(figsize=(8.4, 3.5))
    colors = [ORANGE if y in SHOCK_YEARS else BLUE for y in s.index]
    ax.bar(s.index, s.values, color=colors, width=0.8)
    ax.axhline(h["share_other"], color=INK, lw=1, ls="--")
    ax.text(s.index.min() - 0.3, h["share_other"] + 0.012, "среднее в остальные годы", fontsize=9.5, color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Год")
    ax.set_ylabel("Доля стран со снижением")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="годы нефтяных кризисов"),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, label="остальные годы")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=10)
    return _save(fig, path)
