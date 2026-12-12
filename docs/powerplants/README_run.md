# Реестр электростанций ЕС-27: запуск конвейера

Проект: `PyPSA_EU`, каталог обработки — `Data/powerplants/` (рядом с сетевой частью
`Data/grid/`, которая не изменяется).

## Окружение

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Windows-хост, оболочка git-bash: пути вида `D:/Programming/PyPSA_EU`,
запуск модулей с `PYTHONPATH=src`.

## Полный прогон

```bash
cd /d/Programming/PyPSA_EU
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli all
```

Или по стадиям (каждая идемпотентна и может запускаться отдельно):

```bash
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli download    # скачать/докачать источники
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli inventory   # манифест + sha256
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli normalize   # адаптеры -> source_records.parquet
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli match       # кандидаты + решения (dedup)
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli resolve      # сборка станций, атрибуты
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli supplement   # нац. источники + покрытие
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli validate     # проверки (критические блокируют публикацию)
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli export       # итоговые CSV + data dictionary
PYTHONPATH=src .venv/Scripts/python.exe -m powerplants.cli report       # quality_report.md
```

Опции: `--force` (перекачать файлы), `--only <source_id ...>` (только указанные источники),
`--countries <ISO2 ...>` (для стадии supplement).

## Результаты

| Файл | Содержание |
|---|---|
| `Data/powerplants/processed/powerplants_eu.csv` | основной реестр: подтверждённо действующие станции ЕС-27 |
| `Data/powerplants/processed/powerplants_eu_complete.csv` | строгая подвыборка (координаты, статус, полная мощность) |
| `Data/powerplants/processed/powerplants_unverified.csv` | статус не подтверждён |
| `Data/powerplants/processed/powerplants_excluded.csv` | стройка, план, закрытые, отменённые |
| `Data/powerplants/processed/powerplants_storage.csv` | чистые накопители |
| `Data/powerplants/processed/powerplants_non_eu.csv` | вне ЕС-27 |
| `Data/powerplants/processed/powerplant_units.csv` | блоки с привязкой `plant_id` |
| `Data/powerplants/reports/sources_manifest.csv` | источники, версии, лицензии, sha256 |
| `Data/powerplants/reports/attribute_provenance.csv` | происхождение каждого ключевого атрибута |
| `Data/powerplants/reports/entity_matches.csv`, `dedup_review.csv` | история сопоставлений и неоднозначные пары |
| `Data/powerplants/reports/attribute_conflicts.csv` | противоречащие значения и основания выбора |
| `Data/powerplants/reports/coverage_by_country_technology.csv` | покрытие и пробелы |
| `Data/powerplants/reports/validation_report.md` | автоматические проверки |
| `docs/powerplants/quality_report.md` | итоговый аудит и ограничения |
| `docs/powerplants/data_dictionary.md` | словарь столбцов |

## Тесты

```bash
PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests -q
```

## Зафиксированные параметры

Все пороги и правила — `config/powerplants.yaml`: дата среза, состав ЕС-27,
территориальная политика, приоритеты источников по атрибутам, радиусы и пороги
дедупликации, порог блочных записей распределённой генерации (0,1 МВт).
