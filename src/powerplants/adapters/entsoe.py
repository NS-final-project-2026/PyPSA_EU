"""Адаптер снимка ENTSO-E Transparency (installed capacity per production unit).

Файл — выгрузка из ENTSO-E Transparency Platform; схема зависит от выгрузки,
поэтому колонки ищутся по кандидатам. ENTSO-E даёт блочную гранулярность
(production unit) и официальный статус «installed capacity», но страновые
названия даны в виде EIC-зон, поэтому страна уточняется по колонке Area/EIC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger
from .base import finalize, find_column, norm_fuel, norm_status, norm_technology

log = get_logger("adapter.entsoe")

AREA_TO_COUNTRY = {
    "10YAT-APG------L": "AT", "10YBE----------2": "BE", "10YBG-----": "BG",
    "10YHR-HEP------M": "HR", "10YCY-1001A0003J": "CY", "10YCZ-CEPS-----N": "CZ",
    "10YDK-1--------W": "DK", "10YDK-2--------M": "DK", "10YEE---------": "EE",
    "10YFI-1--------U": "FI", "10YFR-RTE------C": "FR", "10YDE-VE-------2": "DE",
    "10YDE-RWENET---I": "DE", "10YDE-EON------1": "DE", "10YDE-ENBW-----N": "DE",
    "10YDE-AMPRION--C": "DE", "10YDE-TRANSNET-D": "DE", "10YGR-HTSO-----Y": "GR",
    "10YHU-MAVIR----U": "HU", "10YIE-1001A00010": "IE", "10YIT-GRTN-----B": "IT",
    "10YLV-1001A00074": "LV", "10YLT-1001A0008Q": "LT", "10YLU-CEGEDEL-NQ": "LU",
    "10YMT-------": "MT", "10YNL----------L": "NL", "10YPL-AREA-----S": "PL",
    "10YPT-REN------W": "PT", "10YRO-TEL------P": "RO", "10YSK-SEPS-----K": "SK",
    "10YSI-ELES-----O": "SI", "10YES-REE------0": "ES", "10YSE-1--------K": "SE",
    "10YGB----------A": "GB", "10YCH-SWISSGRIDZ": "CH",
    "10YNO-1--------2": "NO", "10YNO-2--------T": "NO", "10YNO-3--------J": "NO",
    "10YNO-4--------9": "NO", "10YNO-5--------7": "NO",
    "10YCS-SERBIATSOV": "RS", "10YBA-JPCC-----D": "BA",
    "10YCA-BULGARIA-R": "BG", "10Y1001C--000182": "MD", "10Y1001C--00096J": "UA",
    # немецкие/итальянские зоны регулирования не мапятся однозначно в страну:
    # Германия покрывается MaStR, поэтому такие записи остаются без страны
}

COLS = {
    "name": ["production unit name", "unit name", "plant name", "name of production unit", "name"],
    "plant": ["plant name", "power plant", "production plant name", "plant"],
    "country": ["map code", "country", "country code", "area code", "eic"],
    "capacity": ["installed capacity", "capacity", "installed capacity (mw)", "nominal power"],
    "fuel": ["production type", "fuel", "psr type", "type"],
    "status": ["status", "operational status"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon", "lng"],
    "start": ["start", "commissioning", "year"],
    "id": ["production unit id", "unit id", "eic", "code"],
}


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    src = SOURCES_BY_ID["entsoe_transparency_2026_08_16"]
    df = pd.read_csv(path, low_memory=False, dtype=str)
    log.info("ENTSO-E: %d строк; колонки: %s", len(df), list(df.columns)[:25])
    col = {k: find_column(df.columns, v) for k, v in COLS.items()}

    out = pd.DataFrame(index=df.index)
    plant = df[col["plant"]].astype(str) if col["plant"] else pd.Series("", index=df.index)
    unit = df[col["name"]].astype(str) if col["name"] else pd.Series("", index=df.index)
    out["name_original"] = [
        p if not u or u in p or u.lower() == "nan" else f"{p} — {u}" for p, u in zip(plant, unit)
    ]
    country_raw = df[col["country"]].astype(str) if col["country"] else pd.Series("", index=df.index)
    out["country_src"] = country_raw.map(
        lambda v: AREA_TO_COUNTRY.get(v.strip(), v.strip() if len(v.strip()) == 2 else "")
    )
    out["capacity_mw_src"] = pd.to_numeric(df[col["capacity"]], errors="coerce") if col["capacity"] else np.nan
    out["capacity_value_original"] = df[col["capacity"]].astype(str) if col["capacity"] else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = "ENTSO-E installed capacity"
    out["fuel_src"] = df[col["fuel"]].astype(str) if col["fuel"] else ""
    out["fuel_type"] = out["fuel_src"].map(norm_fuel)
    out["technology"] = [norm_technology(None, f) for f in out["fuel_type"]]
    out["is_storage"] = out["fuel_type"].isin(["other"]) & out["fuel_src"].str.contains(
        "storage|pumped", case=False, na=False)
    out["is_hybrid"] = False
    out["lat"] = pd.to_numeric(df[col["lat"]], errors="coerce") if col["lat"] else np.nan
    out["lon"] = pd.to_numeric(df[col["lon"]], errors="coerce") if col["lon"] else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (ENTSO-E)"
    out["status_src"] = df[col["status"]].astype(str) if col["status"] else "installed"
    out["status"] = (
        df[col["status"]].map(norm_status).where(
            df[col["status"]].map(norm_status) != "unknown", "operating")
        if col["status"] else "operating"
    )
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "high"
    out["status_evidence"] = "ENTSO-E Transparency Platform (installed capacity per unit)"
    out["commissioning_year"] = (
        pd.to_numeric(df[col["start"]], errors="coerce").astype("Int64")
        if col["start"] else pd.NA
    )
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = ""
    out["region"] = ""
    out["cross_ids"] = "ENTSOE:" + df[col["id"]].astype(str) if col["id"] else ""
    out["ref_url"] = ""
    out["notes"] = ""
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"
    return finalize(out, src, entity_level="unit", own_id_col=col["id"])
