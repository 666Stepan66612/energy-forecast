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

## Проверка модели по ПР4

```bash
uv run python -m energy_forecast.validation
```

Проверка использует сохранённую модель ПР3 и формирует расчёты и графики в соседнем каталоге
`пр4/results` и `пр4/figures`. Для запуска нужны каталоги `пр3` и `пр4` рядом с `energy-forecast`,
а также исходная база `practice/data/energy.db` в корне общего проекта. Порции 2006–2015 годов
пересекаются с обучением модели и поэтому не считаются независимой проверкой.

Для запуска из новой копии репозитория отдельно предоставьте `practice/data/energy.db` и файлы модели
ПР3 в `пр3/models`. Настроенное сейчас хранилище DVC — локальная папка рядом с рабочим проектом;
на GitHub она не публикуется. Поэтому перед `dvc pull` в новой копии настройте доступное хранилище DVC
или восстановите исходный набор и повторно выполните разбиение.

## Пакетная обработка и наблюдение (ПР5)

Перед запуском установите зависимости проекта (`uv sync`) и восстановите данные (`uv run dvc pull`).
Одна порция проверяется до записи; при нарушении обязательных правил она отклоняется. Повторный запуск
заменяет данные и показатели этой порции, не дублируя их, а отдельная запись о каждом запуске остаётся
в журнале SQLite.

```bash
# обработать один файл или все четыре входящие порции
uv run python -m energy_forecast.ops.process_batch --input data/incoming/batch_04.csv
uv run python -m energy_forecast.ops.process_all

# локальный интерфейс JSON API и панель
uv run uvicorn energy_forecast.ops.api:app --host 127.0.0.1 --port 8000
uv run streamlit run src/energy_forecast/ops/dashboard.py --server.address 127.0.0.1

# обучить новую версию, сравнить её с действующей и при необходимости вернуть прежнюю
uv run python -m energy_forecast.ops.retrain
uv run python -m energy_forecast.ops.retrain --rollback v1
```

Справка API доступна по адресу `http://127.0.0.1:8000/docs`. Основные маршруты: `/health`,
`/predict`, `/metrics`, `/metrics/history`, `/runs` и `/predictions/review`. API проверяет входные
значения и возвращает ошибку 422 при нарушении схемы.

История порций, прогнозов, метрик, замечаний и запусков хранится в `data/monitoring.sqlite3`.
Указатель активной модели находится в `models/current.json`; артефакты и их описание — в `models/`.
Версия v1 ссылается на модель ПР3, а новые версии сохраняются в проекте. Сводка последнего сравнения
переобучения записывается в `../пр5/results/retraining.json`; снимки панели — в `../пр5/figures/`.
Команда отката меняет только указатель и не удаляет файлы версий.
Для ПР5 также необходима база `practice/data/energy.db`; при первом запуске версия v1 загружается из
`пр3/models/energy_model_v1.joblib` и соответствующего JSON-файла.

## Структура

```
configs/params.yaml          параметры конвейера
data/raw/                    исходный набор (DVC)
data/initial/, data/incoming/  исходная часть и порции (выход этапа split, DVC)
docs/diagrams/               диаграммы C4 и UML (PlantUML)
notebooks/01_eda.ipynb       разведочный анализ
src/energy_forecast/data/    разбиение и проверка качества данных
src/energy_forecast/ops/     пакетная обработка, API, панель и реестр модели
src/energy_forecast/eda.py   расчёты и графики EDA
tests/                       тесты
```
