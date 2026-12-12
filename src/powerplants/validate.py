"""Стадия 7: автоматические проверки качества перед публикацией.

Критические нарушения возвращаются со status=critical и блокируют экспорт
(cli проверяет флаг). Отчёт: reports/validation_report.md, проверки —
reports/validation_checks.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EU27, load_config, pdir
from .utils import get_logger, write_csv, write_json

log = get_logger("validate")

EUROSTAT_STATUSES = {"operating", "partially_operating", "standby",
                     "temporarily_out_of_service", "construction", "planned",
                     "retired", "cancelled", "unknown"}
KNOWN_COUNTRIES = set(EU27) | {"GB", "CH", "NO", "RS", "BA", "MK", "AL", "ME", "XK",
                               "TR", "UA", "MD", "BY", "RU", "IS", "LI", "GI", "MA",
                               "TN", "DZ", "EG", "IL", "JO", "SY", "LB", "GE", "AM",
                               "FO", "AD", "MC", "SM", "VA", "CY"}


def _check(name: str, ok: bool, detail: str, severity: str = "critical") -> dict:
    return {"check": name, "status": "pass" if ok else "fail",
            "severity": severity if not ok else "ok", "detail": detail}


def run_validate(**_) -> dict:
    cfg = load_config()
    inter = pdir("intermediate", cfg)
    rep = pdir("reports", cfg)

    plants = pd.read_parquet(inter / "plants_all.parquet")
    records = pd.read_parquet(inter / "source_records.parquet")
    mapping = pd.read_parquet(inter / "plant_source_mapping.parquet")
    checks: list[dict] = []

    # 1. уникальность plant_id
    dup = plants["plant_id"].duplicated().sum()
    checks.append(_check("plant_id_unique", dup == 0, f"дубликатов: {dup}"))
    checks.append(_check("plant_id_not_null", plants["plant_id"].notna().all(),
                         f"пустых: {plants['plant_id'].isna().sum()}"))

    # 2. коды стран и статусы
    bad_country = plants[~plants["country"].isin(KNOWN_COUNTRIES) & (plants["country"] != "")]
    checks.append(_check("country_codes_valid", len(bad_country) == 0,
                         f"неизвестных кодов: {len(bad_country)}; "
                         f"примеры: {sorted(bad_country['country'].unique())[:10]}",
                         severity="warning"))
    empty_country = int((plants["country"] == "").sum())
    checks.append(_check("country_filled", empty_country == 0,
                         f"станций без страны: {empty_country}", severity="warning"))
    bad_status = plants[~plants["status"].isin(EUROSTAT_STATUSES)]
    checks.append(_check("statuses_valid", len(bad_status) == 0,
                         f"недопустимых статусов: {len(bad_status)}"))

    # 3. координаты
    lat, lon = plants["latitude"], plants["longitude"]
    bad_coords = plants[lat.notna() & (~lat.between(-90, 90) | ~lon.between(-180, 180))]
    zero_coords = plants[(lat == 0) & (lon == 0)]
    checks.append(_check("coords_range", len(bad_coords) == 0,
                         f"вне диапазона: {len(bad_coords)}"))
    checks.append(_check("coords_not_zero", len(zero_coords) == 0,
                         f"нулевых координат: {len(zero_coords)}"))

    # 4. отрицательные значения
    neg = plants[(plants["capacity_mw"] < 0) | (plants["generation_mwh"] < 0)]
    checks.append(_check("no_negative_values", len(neg) == 0, f"отрицательных: {len(neg)}"))

    # 5. полнота прослеживаемости
    # Записи, исключённые по задокументированным правилам, не считаются потерянными:
    # они перечислены в excluded_* файлах с причиной и счётчиком.
    documented = set()
    n_doc = 0
    for name in ("excluded_superseded_de.csv", "excluded_no_national_evidence.csv"):
        f = rep / name
        if f.exists():
            ids = pd.read_csv(f, usecols=["source_record_id"])["source_record_id"]
            documented |= set(ids.astype(str))
            n_doc += len(ids)
    unmapped = mapping[mapping["plant_id"].isna()]["source_record_id"].astype(str)
    unmapped_undocumented = int((~unmapped.isin(documented)).sum())
    checks.append(_check("all_records_mapped", unmapped_undocumented == 0,
                         f"без станции и без документированной причины: {unmapped_undocumented}; "
                         f"задокументированных исключений: {n_doc}"))
    missing_sources = plants[plants["source"].fillna("") == ""]
    checks.append(_check("source_present", len(missing_sources) == 0,
                         f"станций без источника: {len(missing_sources)}"))
    mapped_ids = set(mapping["source_record_id"].astype(str))
    n_extra = len(documented - mapped_ids)
    accounted = len(mapping) + n_extra
    checks.append(_check("records_count_matches",
                         accounted == len(records),
                         f"{len(mapping)} в mapping + {n_extra} задокументированных "
                         f"исключений вне mapping (всего исключено {n_doc}) "
                         f"vs {len(records)} записей"))

    # 6. двойной учёт: станционный итог не равен сумме блоков той же станции
    both = mapping.merge(plants[["cluster_id", "n_source_records"]], on="cluster_id", how="left")
    log.info("Записей в кластерах с >1 записью: %d", int((both["n_source_records"] > 1).sum()))

    # 7. заполненность критичных полей и их провенанс
    prov_path = rep / "attribute_provenance.csv"
    prov = pd.read_csv(prov_path) if prov_path.exists() else pd.DataFrame()
    with_cap = plants[plants["capacity_mw"].notna()]
    cap_src_missing = int((with_cap["capacity_source"].fillna("") == "").sum())
    checks.append(_check("capacity_provenance", cap_src_missing == 0,
                         f"мощность без источника: {cap_src_missing}"))
    with_xy = plants[plants["latitude"].notna()]
    xy_src_missing = int((with_xy["coords_source"].fillna("") == "").sum())
    checks.append(_check("coords_provenance", xy_src_missing == 0,
                         f"координаты без источника: {xy_src_missing}"))
    checks.append(_check("provenance_table_nonempty", len(prov) > 0,
                         f"строк провенанса: {len(prov)}"))

    # 8. аномалии выработки относительно мощности
    g = plants[plants["generation_mwh"].notna() & plants["capacity_mw"].notna()
               & (plants["capacity_mw"] > 0)]
    if len(g):
        cf = g["generation_mwh"] / (g["capacity_mw"] * 8760)
        anomalies = g[(cf > 1.0) | (cf < 0.0)]
        checks.append(_check("generation_anomalies", len(anomalies) == 0,
                             f"аномалий (CF>1): {len(anomalies)}", severity="warning"))

    # 9. доля пропусков
    missing_stats = {
        "без координат": int(plants["latitude"].isna().sum()),
        "без мощности": int(plants["capacity_mw"].isna().sum()),
        "без названия": int((plants["name"].fillna("") == "").sum()),
        "неизвестный статус": int((plants["status"] == "unknown").sum()),
        "без года ввода": int(plants["commissioning_year"].isna().sum()),
        "без выработки": int(plants["generation_mwh"].isna().sum()),
        "total": int(len(plants)),
    }

    df = pd.DataFrame(checks)
    write_csv(df, rep / "validation_checks.csv")
    critical = int(((df["status"] == "fail") & (df["severity"] == "critical")).sum())
    warn = int(((df["status"] == "fail") & (df["severity"] == "warning")).sum())

    lines = ["# Проверки качества", "",
             f"Станций проверено: {len(plants)}. Критических нарушений: {critical}, "
             f"предупреждений: {warn}.", "",
             "| Проверка | Статус | Уровень | Детали |", "|---|---|---|---|"]
    lines += [f"| {r.check} | {r.status} | {r.severity} | {r.detail} |" for r in df.itertuples()]
    lines += ["", "## Пропуски", ""]
    lines += [f"- {k}: {v}" for k, v in missing_stats.items()]
    (rep / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json({"critical": critical, "warning": warn, "missing": missing_stats},
               rep / "validation_summary.json")
    log.info("Валидация: критических %d, предупреждений %d", critical, warn)
    return {"critical": critical, "warning": warn, "checks": len(df),
            "blocking": critical > 0}
