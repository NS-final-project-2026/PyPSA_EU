"""Стадия 8: экспорт итоговых файлов и аналитических подвыборок."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EU27, load_config, pdir
from .utils import get_logger, write_csv, write_json

log = get_logger("export")

MAIN_COLUMNS = [
    ("plant_id", "Устойчивый идентификатор станции"),
    ("name", "Каноническое название"),
    ("country", "ISO alpha-2"),
    ("region", "Административный регион"),
    ("latitude", "Широта, WGS84"),
    ("longitude", "Долгота, WGS84"),
    ("location_accuracy", "exact/approximate/area_only/unknown"),
    ("location_method", "Метод определения координат"),
    ("capacity_mw", "Подтверждённая мощность действующей части, МВт"),
    ("capacity_basis", "Базис мощности"),
    ("capacity_completeness", "complete/partial/unknown"),
    ("capacity_lower_bound_mw", "Нижняя оценка по блокам, МВт"),
    ("capacity_reference_date", "Дата актуальности мощности"),
    ("fuel_type", "Класс топлива"),
    ("technology", "Технология"),
    ("is_storage", "Признак накопления"),
    ("status", "Статус эксплуатации"),
    ("status_reference_date", "Дата сведений о статусе"),
    ("status_confidence", "Класс достоверности статуса"),
    ("commissioning_year", "Год ввода"),
    ("unit_count", "Число идентифицированных блоков"),
    ("generation_mwh", "Фактическая выработка, МВт·ч"),
    ("generation_year", "Год выработки"),
    ("generation_basis", "gross/net/unknown"),
    ("generation_gwh", "Производное: МВт·ч/1000"),
    ("source", "Идентификаторы источников"),
    ("source_count", "Число независимых семейств источников"),
    ("verification_date", "Дата проверки записи"),
    ("quality_flags", "Коды ограничений"),
]


def _prepare(plants: pd.DataFrame, snapshot: str) -> pd.DataFrame:
    df = plants.copy()
    df["generation_gwh"] = df["generation_mwh"] / 1000.0
    df["verification_date"] = snapshot
    df["plant_id"] = df["plant_id"].astype(str)
    for col in ("name", "country", "region", "location_accuracy", "location_method",
                "capacity_basis", "capacity_completeness", "fuel_type", "technology",
                "status", "status_reference_date", "status_confidence",
                "generation_basis", "source", "quality_flags"):
        df[col] = df[col].fillna("").astype(str).replace({"nan": "", "None": ""})
    df["capacity_reference_date"] = df["capacity_reference_date"].fillna("").astype(str)
    for col in ("latitude", "longitude", "capacity_mw", "capacity_lower_bound_mw",
                "generation_mwh", "generation_gwh"):
        df[col] = pd.to_numeric(df[col], errors="coerce").round(6)
    df["commissioning_year"] = pd.to_numeric(df["commissioning_year"], errors="coerce").astype("Int64")
    df["generation_year"] = pd.to_numeric(df["generation_year"], errors="coerce").astype("Int64")
    df["unit_count"] = pd.to_numeric(df["unit_count"], errors="coerce").astype("Int64")
    df["source_count"] = pd.to_numeric(df["source_count"], errors="coerce").astype("Int64")
    df["is_storage"] = df["is_storage"].astype(bool)
    out = pd.DataFrame({c: df[c] for c, _ in MAIN_COLUMNS})
    return out.sort_values(["country", "plant_id"]).reset_index(drop=True)


def run_export(**_) -> dict:
    cfg = load_config()
    inter = pdir("intermediate", cfg)
    proc = pdir("processed", cfg)
    rep = pdir("reports", cfg)
    snapshot = cfg["study"]["snapshot_date"]

    plants = pd.read_parquet(inter / "plants_all.parquet")
    main = _prepare(plants, snapshot)
    log.info("Всего станций: %d", len(main))

    eu = main[main["country"].isin(EU27)]
    non_eu = main[~main["country"].isin(EU27)]
    storage_only = eu[plants.set_index("plant_id").reindex(eu["plant_id"])["is_storage_only"].to_numpy()]
    eu_gen = eu[~eu["plant_id"].isin(storage_only["plant_id"])]

    operating = eu_gen[eu_gen["status"].isin(["operating", "partially_operating"])]
    unverified = eu_gen[eu_gen["status"].isin(
        ["unknown", "standby", "temporarily_out_of_service"])]
    excluded = eu_gen[eu_gen["status"].isin(
        ["construction", "planned", "retired", "cancelled"])]

    write_csv(operating, proc / "powerplants_eu.csv")
    write_csv(unverified, proc / "powerplants_unverified.csv")
    write_csv(excluded, proc / "powerplants_excluded.csv")
    write_csv(storage_only, proc / "powerplants_storage.csv")
    write_csv(non_eu, proc / "powerplants_non_eu.csv")

    # строгая аналитическая подвыборка
    complete = operating[
        operating["latitude"].notna()
        & operating["longitude"].notna()
        & operating["location_accuracy"].isin(["exact", "approximate"])
        & (operating["capacity_completeness"] == "complete")
        & (operating["capacity_mw"] > 0)
        & operating["capacity_basis"].isin(["net_ac", "gross_ac", "electric_unspecified", "dc_peak"])
    ]
    write_csv(complete, proc / "powerplants_eu_complete.csv")

    # блоки
    units = None
    units_path = inter / "source_units.parquet"
    if units_path.exists():
        units = pd.read_parquet(units_path)
        mapping = pd.read_parquet(inter / "plant_source_mapping.parquet")
        if "parent_key" not in mapping.columns:
            rec_key = pd.read_parquet(inter / "source_records.parquet")[
                ["source_record_id", "parent_key"]]
            mapping = mapping.merge(rec_key, on="source_record_id", how="left")
        key_map = (mapping[mapping["parent_key"].fillna("") != ""]
                   .drop_duplicates("parent_key")[["parent_key", "plant_id"]])
        units = units.merge(key_map, on="parent_key", how="left")
        units["unit_id"] = units["unit_id"].astype(str)
        cols = ["plant_id", "unit_id", "name_clean", "capacity_mw", "status", "fuel_type",
                "technology", "lat", "lon", "start_year", "end_year", "region", "operator",
                "is_storage", "source_id"]
        units_out = units[[c for c in cols if c in units.columns]].rename(
            columns={"name_clean": "name", "start_year": "commissioning_year",
                     "end_year": "retirement_year", "operator": "owner"})
        write_csv(units_out.sort_values(["plant_id", "unit_id"]), proc / "powerplant_units.csv")
    else:
        write_csv(pd.DataFrame(columns=["plant_id", "unit_id", "name", "capacity_mw"]),
                  proc / "powerplant_units.csv")

    # выработка (пустая структура, если фактических данных нет)
    gen = operating[operating["generation_mwh"].notna()][
        ["plant_id", "generation_mwh", "generation_year", "generation_basis", "source"]]
    write_csv(gen, proc / "powerplant_generation.csv")

    # технологии внутри смешанных объектов
    tech_cap = (operating[operating["fuel_type"] == "mixed"][
        ["plant_id", "fuel_type", "technology", "capacity_mw"]])
    write_csv(tech_cap, proc / "plant_technology_capacity.csv")

    # data dictionary
    dd = ["# Словарь данных основной выгрузки", "",
          f"Файл: `powerplants_eu.csv` (дата среза {snapshot}). Кодировка UTF-8, "
          "разделитель — запятая, десятичная точка, пропуски — пустые поля.", "",
          "| Столбец | Содержание |", "|---|---|"]
    dd += [f"| `{c}` | {d} |" for c, d in MAIN_COLUMNS]
    dd += ["", "## Дополнительные файлы", "",
           "| Файл | Содержание |", "|---|---|",
           "| `powerplants_eu_complete.csv` | подвыборка с валидными координатами, "
           "подтверждённым статусом и полной мощностью |",
           "| `powerplants_unverified.csv` | статус не подтверждён (unknown/standby/временно остановлена) |",
           "| `powerplants_excluded.csv` | строящиеся, планируемые, закрытые, отменённые |",
           "| `powerplants_storage.csv` | чистые накопители (не генерация) |",
           "| `powerplants_non_eu.csv` | объекты вне ЕС-27 |",
           "| `powerplant_units.csv` | генерирующие блоки с привязкой к станции |",
           "| `powerplant_generation.csv` | фактическая выработка по станциям и периодам |",
           "| `plant_technology_capacity.csv` | мощность по технологиям внутри смешанных объектов |"]
    (proc.parent.parent.parent / "docs" / "powerplants").mkdir(parents=True, exist_ok=True)
    (pdir("docs", cfg) / "data_dictionary.md").write_text("\n".join(dd), encoding="utf-8")

    stats = {
        "main_rows": int(len(main)),
        "eu_operating_rows": int(len(operating)),
        "eu_complete_rows": int(len(complete)),
        "unverified_rows": int(len(unverified)),
        "excluded_rows": int(len(excluded)),
        "storage_rows": int(len(storage_only)),
        "non_eu_rows": int(len(non_eu)),
        "units_rows": int(len(units)) if units is not None else 0,
        "generation_rows": int(len(gen)),
        "capacity_sum_mw": round(float(operating["capacity_mw"].sum()), 1),
        "by_country": operating.groupby("country").size().to_dict(),
        "capacity_by_country": operating.groupby("country")["capacity_mw"].sum().round(1).to_dict(),
        "by_fuel": operating.groupby("fuel_type").size().to_dict(),
        "capacity_by_fuel": operating.groupby("fuel_type")["capacity_mw"].sum().round(1).to_dict(),
        "with_exact_coords": int((operating["location_accuracy"] == "exact").sum()),
        "with_approximate_coords": int((operating["location_accuracy"] == "approximate").sum()),
        "with_full_capacity": int((operating["capacity_completeness"] == "complete").sum()),
        "with_generation": int(operating["generation_mwh"].notna().sum()),
    }
    write_json(stats, rep / "export_stats.json")
    log.info("Экспорт: %d действующих станций ЕС, %.0f МВт", stats["eu_operating_rows"],
             stats["capacity_sum_mw"])
    return stats
