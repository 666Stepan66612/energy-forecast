"""Панель мониторинга и сохранение состояния после обработки порции."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
import pandas as pd
import streamlit as st

from energy_forecast import ROOT
from energy_forecast.ops import service, storage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SNAPSHOT_DIR = ROOT / "reports" / "pr5" / "figures"


def render_snapshot(batch: str, output: str | Path | None = None) -> Path:
    metrics = storage.metrics_for_batch(batch)
    if not metrics:
        raise ValueError(f"Нет показателей для порции {batch}")
    alerts = storage.alerts_for_batch(batch)
    history = pd.DataFrame(storage.metrics_history())
    if history.empty:
        raise ValueError("Нет истории показателей: сначала обработайте порцию данных")
    pivot = history.pivot(index="batch", columns="metric", values="value").sort_index()

    fig = plt.figure(figsize=(12, 7.5), facecolor="#f5f7fb")
    grid = fig.add_gridspec(3, 4, height_ratios=[0.6, 2.2, 1.4], hspace=0.85, wspace=0.25)
    batch_labels = {
        "batch_01": "Порция 1, 2006–2010",
        "batch_02": "Порция 2, 2011–2015",
        "batch_03": "Порция 3, 2016–2020",
        "batch_04": "Порция 4, 2021–2025",
    }
    fig.suptitle(
        f"Мониторинг энергопотребления — {batch_labels.get(batch, batch)}",
        fontsize=17,
        fontweight="bold",
    )
    cards = [
        ("Стран с данными", f"{metrics.get('country_count', 0):,.0f}".replace(",", " ")),
        ("Суммарное потребление", f"{metrics.get('energy_total_twh', 0):,.0f} ТВт·ч".replace(",", " ")),
        ("Строк с прогнозом", f"{metrics.get('predicted_rows', 0):,.0f}".replace(",", " ")),
        (
            "RMSE, ТВт·ч",
            f"{metrics['model_rmse']:,.1f}".replace(",", " ")
            if "model_rmse" in metrics else "ожидаются факты",
        ),
    ]
    for column, (title, value) in enumerate(cards):
        ax = fig.add_subplot(grid[0, column])
        ax.set_facecolor("white")
        ax.text(0.05, 0.70, title, fontsize=9, color="#536179", transform=ax.transAxes)
        ax.text(0.05, 0.18, value, fontsize=13, fontweight="bold", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#dce2ed")

    ax = fig.add_subplot(grid[1, :3])
    handles = []
    if "energy_total_twh" in pivot:
        total_line, = ax.plot(
            pivot.index, pivot["energy_total_twh"], marker="o",
            color="#2878b5", label="Суммарное потребление",
        )
        handles.append(total_line)
    ax.set_title("История показателей по порциям")
    ax.set_ylabel("Суммарное потребление, ТВт·ч")
    short_batch_labels = {
        "batch_01": "1 (06–10)",
        "batch_02": "2 (11–15)",
        "batch_03": "3 (16–20)",
        "batch_04": "4 (21–25)",
    }
    ax.set_xticks(range(len(pivot.index)), [short_batch_labels.get(name, name) for name in pivot.index])
    ax.tick_params(axis="x", rotation=0)
    ax.grid(alpha=0.25)
    if "model_rmse" in pivot:
        rmse_ax = ax.twinx()
        rmse_line, = rmse_ax.plot(
            pivot.index, pivot["model_rmse"], marker="s",
            color="#e17823", label="RMSE модели",
        )
        rmse_line.set_label("RMSE, ТВт·ч")
        handles.append(rmse_line)
    if handles:
        ax.legend(handles, [line.get_label() for line in handles], loc="upper left")

    alert_ax = fig.add_subplot(grid[1, 3])
    alert_ax.axis("off")
    alert_ax.set_title("Предупреждения", loc="left")
    alert_text = "\n\n".join(
        textwrap.fill(f"• {item['message']}", width=29, subsequent_indent="  ")
        for item in alerts
    )
    alert_ax.text(
        0.02, 0.94, alert_text or "Предупреждений нет",
        va="top", wrap=True, clip_on=True, fontsize=7.5,
        color="#8c3d13" if alerts else "#23734d",
    )

    table_ax = fig.add_subplot(grid[2, :])
    table_ax.axis("off")
    latest = storage.recent_predictions(5, batch=batch)
    table_data = [
        [
            row["country"], str(row["year"]),
            f"{row['actual']:,.1f}" if row["actual"] is not None else "—",
            f"{row['prediction']:,.1f}",
            row["model_version"],
        ]
        for row in latest
    ]
    table_ax.set_title("Наблюдения, требующие проверки", loc="left")
    table_ax.table(
        cellText=table_data,
        colLabels=["Страна", "Год", "Факт", "Прогноз", "Версия"],
        loc="center",
        cellLoc="left",
    )
    target = Path(output) if output else SNAPSHOT_DIR / f"{batch}_dashboard.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def main() -> None:
    service.initialize()
    st.set_page_config(page_title="Мониторинг энергопрогноза", layout="wide")
    st.title("Мониторинг прогноза энергопотребления")
    current = storage.current_metrics()
    if current["batch"] is None:
        st.info("Пока нет обработанных порций. Запустите сценарий обновления из README.")
        return
    values = current["metrics"]
    st.caption(f"Последняя обработанная порция: {current['batch'].replace('batch_', '')}")
    columns = st.columns(4)
    columns[0].metric("Стран с данными", f"{values.get('country_count', 0):,.0f}")
    columns[1].metric("Суммарное потребление", f"{values.get('energy_total_twh', 0):,.0f} ТВт·ч")
    columns[2].metric("Доля пропусков", f"{values.get('target_missing_share', 0):.1%}")
    columns[3].metric(
        "RMSE модели",
        f"{values['model_rmse']:,.1f} ТВт·ч" if "model_rmse" in values else "ожидаются факты",
    )
    for alert in current["alerts"]:
        if alert["severity"] == "warning":
            st.warning(alert["message"])
        else:
            st.info(alert["message"])

    history = pd.DataFrame(storage.metrics_history())
    if not history.empty:
        selected = history[history["metric"].isin(
            ["energy_total_twh", "model_rmse", "psi_gdp", "target_missing_share"]
        )]
        st.subheader("Динамика показателей")
        total_history = selected[selected["metric"] == "energy_total_twh"].pivot(
            index="batch", columns="metric", values="value"
        )
        st.line_chart(total_history)
        rmse_history = selected[selected["metric"] == "model_rmse"].pivot(
            index="batch", columns="metric", values="value"
        )
        if not rmse_history.empty:
            st.line_chart(rmse_history)

    st.subheader("Проверка прогнозов")
    st.dataframe(pd.DataFrame(storage.recent_predictions(20)), use_container_width=True)
    st.subheader("Журнал обработки порций")
    st.dataframe(pd.DataFrame(storage.run_history()), use_container_width=True)


if __name__ == "__main__":
    main()
