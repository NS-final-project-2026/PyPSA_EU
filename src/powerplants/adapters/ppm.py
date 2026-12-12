"""Адаптер powerplantmatching (сопоставленный реестр, matched CSV).

Схема: id, Name, Fueltype, Technology, Set, Country, Capacity, Efficiency,
DateIn, DateRetrofit, DateOut, lat, lon, Duration, Volume_Mm3, DamHeight_m,
StorageCapacity_MWh, EIC, projectID
projectID — словарь исходных идентификаторов {'MASTR': {...}, 'GEM': {...}, ...}
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger
from .base import finalize, norm_fuel, norm_technology

log = get_logger("adapter.ppm")

SCHEMA_MAP = [
    ("source_record_id", "id", "внутренний ID PPM"),
    ("name_original", "Name", "как есть"),
    ("country_src", "Country", "название страны -> ISO2"),
    ("capacity_mw_src", "Capacity", "МВт; базис в PPM не указан -> electric_unspecified"),
    ("fuel_src", "Fueltype", "нормализуется в fuel_type"),
    ("technology", "Technology", "нормализуется"),
    ("lat", "lat", "WGS84"),
    ("lon", "lon", "WGS84"),
    ("commissioning_year", "DateIn", "год ввода"),
    ("retirement_year", "DateOut", "год вывода"),
    ("is_storage", "Set", "Set == 'Store'"),
    ("cross_ids", "projectID", "словарь исходных ID -> cross_ids"),
    ("ref_url", "EIC", "EIC используется как ссылка на реестр ENTSO-E"),
]


def _parse_cross_ids(value) -> str:
    if not isinstance(value, str) or not value.strip().startswith("{"):
        return ""
    try:
        d = ast.literal_eval(value)
    except Exception:  # noqa: BLE001
        return ""
    out = []
    for family, ids in d.items():
        if isinstance(ids, (set, list, tuple)):
            out.extend(f"{family}:{i}" for i in ids)
        elif ids:
            out.append(f"{family}:{ids}")
    return ";".join(sorted(out))


def adapt(path: str | Path, cfg: dict | None = None) -> object:
    cfg = cfg or load_config()
    src = SOURCES_BY_ID["ppm_matched_v0_9_1"]
    df = pd.read_csv(
        path,
        dtype={"id": str, "EIC": str, "Fueltype": str, "Technology": str,
               "Country": str, "Name": str},
        low_memory=False,
    )
    log.info("PPM: %d строк, %d колонок", len(df), df.shape[1])

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df["Name"].astype(str).str.strip()
    out["country_src"] = df["Country"]
    out["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    out["capacity_mw_src"] = pd.to_numeric(df["Capacity"], errors="coerce")
    out["capacity_value_original"] = df["Capacity"].astype(str)
    out["capacity_unit_original"] = "MW (PPM, базис не указан)"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = ""
    out["fuel_src"] = df["Fueltype"].astype(str)
    out["fuel_type"] = df["Fueltype"].map(norm_fuel)
    out["technology"] = [
        norm_technology(t, f) for t, f in zip(df["Technology"].astype(str), out["fuel_type"])
    ]

    set_col = df["Set"].astype(str).fillna("")
    out["is_storage"] = set_col.str.contains("Store", case=False, na=False) | (
        out["technology"] == "pumped_storage"
    )
    out["is_hybrid"] = out["fuel_type"] == "mixed"

    date_in = pd.to_numeric(df["DateIn"], errors="coerce")
    date_out = pd.to_numeric(df["DateOut"], errors="coerce")
    out["commissioning_year"] = date_in.round().astype("Int64")
    out["retirement_year"] = date_out.round().astype("Int64")

    snapshot_year = int(str(cfg["study"]["snapshot_date"])[:4])
    out["status_src"] = "powerplantmatching: matched operating set"
    out["status"] = "operating"
    # PPM содержит действующие установки; наличие DateOut трактуем как сомнение
    retired = date_out.notna() & (date_out < snapshot_year)
    out.loc[retired, "status"] = "unknown"
    out["status_date"] = str(cfg["study"]["snapshot_date"])
    out["status_confidence"] = "medium"
    out["status_evidence"] = "PPM matched dataset (не независимое подтверждение статуса)"
    out["quality_flags"] = ""
    out.loc[retired, "quality_flags"] = "ppm_dateout_before_snapshot"

    out["cross_ids"] = df["projectID"].map(_parse_cross_ids)
    out["ref_url"] = df["EIC"].astype(str).where(df["EIC"].astype(str).str.len() > 3, "")
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "source_point", "missing")
    out["location_method"] = "точка источника (PPM)"
    out["owner"] = ""
    out["notes"] = ""
    out["entity_level"] = "unit"
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""

    # EIC как ссылка уже записан; в notes фиксируем наличие EIC
    has_eic = out["ref_url"].str.len() > 0
    out.loc[has_eic, "notes"] = "EIC=" + out.loc[has_eic, "ref_url"]

    out["_ppm_id"] = df["id"].astype(str).str.strip()
    res = finalize(
        out, src, entity_level="unit",
        own_id_col="_ppm_id", schema_map=[dict(zip(("attribute", "source_column", "rule"), row)) for row in SCHEMA_MAP],
        profile_extra={"ppm_rows_total": len(df)},
    )
    return res
