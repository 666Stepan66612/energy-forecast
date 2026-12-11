# energy-forecast

Семестровый проект «Разработка системы прогнозирования энергопотребления стран методами машинного обучения».

**Задача:** прогнозировать годовое первичное энергопотребление страны (`primary_energy_consumption`, ТВт·ч)
на 1–3 года вперёд и оценивать диапазон P10–P90.

## Состав проекта

- `src/energy_forecast/data/` — разбиение набора и проверки качества порций.
- `src/energy_forecast/modeling.py` — загрузка данных из SQLite и обучение моделей.
- `src/energy_forecast/eda.py` и `notebooks/01_eda.ipynb` — анализ данных.
- `src/energy_forecast/validation.py` — оценка модели и контроль качества по ПР4.
- `src/energy_forecast/ops/` — пакетная обработка, SQLite-журнал, API, панель и управление версиями по ПР5.
- `configs/params.yaml` — параметры источника и разбиения.
- `docs/diagrams/` — исходники и изображения диаграмм.
- `tests/` — автоматические проверки.

## Требования

- Windows 10/11, macOS или Linux;
- Git;
- Python 3.12;
- [uv](https://docs.astral.sh/uv/).

В Windows `uv` можно установить командой `winget install --id=astral-sh.uv -e`. После установки откройте
новое окно PowerShell.

## Установка и проверка

```powershell
git clone https://github.com/666Stepan66612/energy-forecast.git
cd energy-forecast
uv python install 3.12
uv sync --locked
uv run dvc repro
uv run pytest
uv run ruff check src tests
```

Для проверки одной порции:

```powershell
uv run python -m energy_forecast.data.quality data/incoming/batch_01.csv
```

`uv.lock` фиксирует версии библиотек. Для `dvc repro` не нужно настраивать удалённое DVC-хранилище:
исходный CSV уже включён в Git, а этап `split` создаёт исходную часть, четыре порции и `data/manifest.json`.
Те же файлы можно создать напрямую командой `uv run python -m energy_forecast.data.split`.

## Данные и модели

В проект включены исходный CSV OWID, база `data/energy.db` и версии моделей v1 и v2. Первая версия нужна
для оценки по ПР4 и отката; активная версия указана в `models/current.json`. Поэтому для запуска из новой
копии не нужны соседние папки с практиками и локальное хранилище DVC.

Основной источник — [Our World in Data: Energy dataset](https://github.com/owid/energy-data), лицензия
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). База также содержит справочную информацию
Всемирного банка о странах, регионах и группах дохода ([справочник стран и групп кредитования](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519)).
Исходный набор содержит 23 377 строк и 130 столбцов за 1900–2025 годы. Его контрольная сумма и параметры
разбиения записаны в `data/manifest.json`.

Разбиение по умолчанию:

| Файл | Годы | Назначение |
|---|---:|---|
| `data/initial/initial.csv` | 1900–2005 | исходная часть |
| `data/incoming/batch_01.csv` | 2006–2010 | первая порция |
| `data/incoming/batch_02.csv` | 2011–2015 | вторая порция |
| `data/incoming/batch_03.csv` | 2016–2020 | третья порция |
| `data/incoming/batch_04.csv` | 2021–2025 | четвёртая порция |

При обновлении исходного CSV результаты эксперимента могут измениться. Для повторения зафиксированного
запуска используйте файлы данных и модели из одной версии репозитория.

## Проверка модели по ПР4

```powershell
uv run python -m energy_forecast.validation
```

Расчёты и графики сохраняются в `reports/pr4/results` и `reports/pr4/figures`. Для оценки используется
модель v1, а в проверочных срезах из входящих данных отдельно учитывается пересечение с обучающим периодом.

## Обработка порций и переобучение по ПР5

Одна порция проходит проверки до записи. Повторная обработка заменяет рабочие записи этой порции,
не дублируя их; история запусков сохраняется. Обработать одну порцию или все четыре:

```powershell
uv run python -m energy_forecast.ops.process_batch --input data/incoming/batch_04.csv
uv run python -m energy_forecast.ops.process_all
```

Создать новую версию, сравнить её с активной и при необходимости выполнить откат:

```powershell
uv run python -m energy_forecast.ops.retrain
uv run python -m energy_forecast.ops.retrain --rollback v1
```

Журнал обработки создаётся локально в `data/monitoring.sqlite3`. Результаты ПР5 сохраняются в
`reports/pr5/results`, изображения панели — в `reports/pr5/figures`. Эти выходные файлы исключены из Git;
версии моделей, уже поставляемые с проектом, остаются в `models/`.

## API и панель

Запустите команды в отдельных окнах PowerShell:

```powershell
uv run uvicorn energy_forecast.ops.api:app --host 127.0.0.1 --port 8000
```

```powershell
uv run streamlit run src/energy_forecast/ops/dashboard.py --server.address 127.0.0.1
```

Документация API: <http://127.0.0.1:8000/docs>. Основные маршруты: `/health`, `/predict`, `/metrics`,
`/metrics/history`, `/runs` и `/predictions/review`. Некорректный запрос прогноза отклоняется с HTTP 422.

## Структура

```text
configs/params.yaml             параметры конвейера
data/raw/                       исходный набор OWID
data/energy.db                  база наблюдений и справочников
data/initial/, data/incoming/   разбиение исходных данных
models/                         модели v1 и v2, метаданные и активный указатель
docs/diagrams/                  диаграммы C4 и UML
notebooks/01_eda.ipynb          разведочный анализ
src/energy_forecast/            код приложения
tests/                          тесты
```
