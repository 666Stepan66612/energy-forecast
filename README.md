# energy-forecast

Семестровый проект «Разработка системы прогнозирования энергопотребления стран методами машинного обучения».

**Задача:** прогноз годового первичного энергопотребления страны (`primary_energy_consumption`, ТВт·ч)
на 1–3 года вперёд с интервалом P10–P90.

**Данные:** [Our World in Data — Energy dataset](https://github.com/owid/energy-data) (CC BY 4.0),
`data/raw/owid-energy-data.csv`: 23 377 строк × 130 признаков, 1900–2025 годы. Файл не изменяется,
хранится в DVC, описание всех файлов данных — `data/manifest.json`.

## Разбиение на исходную часть и порции

| Файл | Годы | Смысл |
|---|---|---|
| `data/initial/initial.csv` | 1900–2005 | исходная часть для EDA и первого обучения |
| `data/incoming/batch_01.csv` … `batch_04.csv` | по 5 лет, 2006–2025 | имитация годовых релизов источника |

## Воспроизведение

```bash
uv sync                    # окружение строго по uv.lock (Python 3.12)
uv run dvc pull            # данные нужной версии из хранилища DVC
uv run dvc repro           # разбиение данных (этап split)
uv run pytest              # тесты
uv run python -m energy_forecast.data.quality data/incoming/batch_01.csv   # проверка качества порции
```

## Структура

```
configs/params.yaml          параметры конвейера
data/raw/                    исходный набор (DVC)
data/initial/, data/incoming/  исходная часть и порции (выход этапа split, DVC)
docs/diagrams/               диаграммы C4 и UML (PlantUML)
notebooks/01_eda.ipynb       разведочный анализ
src/energy_forecast/data/    разбиение и проверка качества данных
src/energy_forecast/eda.py   расчёты и графики EDA
tests/                       тесты
```
