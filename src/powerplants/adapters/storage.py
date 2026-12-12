"""Адаптеры: Beyond Fossil Fuels (угольная генерация Европы) и EESI (накопители)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger
from .base import finalize, find_column, norm_fuel, norm_technology

log = get_logger("adapter.extra")


# --------------------------------------------------------------------------- #
# Beyond Fossil Fuels — Europe Coal Plants Database
# --------------------------------------------------------------------------- #
def _read_sheet_with_header(path: Path, prefer: list[str]) -> tuple[pd.DataFrame, str]:
    """Читает лист, находя строку заголовка (BFF: шапка на 2-й строке)."""
    xl = pd.ExcelFile(path)
    sheet = next((s for s in prefer if s in xl.sheet_names), None)
    if sheet is None:
        sheet = next((s for s in xl.sheet_names if s.lower() not in ("readme", "country")),
                     xl.sheet_names[-1])
    raw = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=8)
    header_row = 0
    for i in range(min(6, len(raw))):
        vals = [str(v).lower() for v in raw.iloc[i].tolist() if pd.notna(v)]
        if sum(("name" in v) or ("capacity" in v) or ("status" in v) for v in vals) >= 2:
            header_row = i
            break
    df = pd.read_excel(xl, sheet_name=sheet, header=header_row)
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    return df.dropna(how="all"), sheet


def adapt_beyondcoal(path: str | Path, cfg: dict) -> object:
    src = SOURCES_BY_ID["beyond_coal_europe_2026_07_31"]
    df, sheet = _read_sheet_with_header(Path(path), ["Unit", "Plant"])
    log.info("BeyondCoal: лист %s, %d строк, колонки %s", sheet, len(df), list(df.columns)[:20])

    c_plant = find_column(df.columns, ["plant name", "plant"])
    c_unit = find_column(df.columns, ["unit name", "unit"])
    c_country = find_column(df.columns, ["country"])
    c_cap = find_column(df.columns, ["capacity", "capacity (mw)", "net capacity"])
    c_status = find_column(df.columns, ["status"])
    c_lat = find_column(df.columns, ["latitude", "lat"])
    c_lon = find_column(df.columns, ["longitude", "lon", "lng"])
    c_fuel = find_column(df.columns, ["fuel type", "fuel"])
    c_start = find_column(df.columns, ["start year", "start", "commissioning"])
    c_owner = find_column(df.columns, ["owner", "company"])

    out = pd.DataFrame(index=df.index)
    plant = (df[c_plant].fillna("").astype(str) if c_plant
             else pd.Series("", index=df.index))
    unit = (df[c_unit].fillna("").astype(str) if c_unit
            else pd.Series("", index=df.index))
    out["name_original"] = [
        p if not u or u.lower() == "nan" or u in p else f"{p} — {u}" for p, u in zip(plant, unit)
    ]
    out["country_src"] = df[c_country] if c_country else ""
    out["capacity_mw_src"] = pd.to_numeric(df[c_cap], errors="coerce") if c_cap else np.nan
    out["capacity_value_original"] = df[c_cap].astype(str) if c_cap else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = ""
    out["fuel_src"] = df[c_fuel].astype(str) if c_fuel else "coal"
    fuel = out["fuel_src"].map(norm_fuel)
    out["fuel_type"] = fuel.where(fuel.isin(["coal", "lignite", "gas", "oil", "biomass"]), "coal")
    out["technology"] = [norm_technology(None, f) for f in out["fuel_type"]]
    out["is_storage"] = False
    out["is_hybrid"] = False
    out["lat"] = pd.to_numeric(df[c_lat], errors="coerce") if c_lat else np.nan
    out["lon"] = pd.to_numeric(df[c_lon], errors="coerce") if c_lon else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (Beyond Fossil Fuels)"
    out["status_src"] = df[c_status].astype(str) if c_status else ""
    from .base import norm_status

    out["status"] = out["status_src"].map(norm_status)
    out["status_date"] = "2026-07-31"
    out["status_confidence"] = "high"
    out["status_evidence"] = "Beyond Fossil Fuels Europe Coal Plants Database (2026-07-31)"
    out["commissioning_year"] = (
        pd.to_numeric(df[c_start].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
        .astype("Int64") if c_start else pd.NA
    )
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = df[c_owner].astype(str) if c_owner else ""
    out["region"] = ""
    out["cross_ids"] = ""
    out["ref_url"] = ""
    out["notes"] = ""
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"
    return finalize(out, src, entity_level="unit", own_id_col=None)


# --------------------------------------------------------------------------- #
# EESI — European Energy Storage Inventory (накопители)
# --------------------------------------------------------------------------- #
def adapt_storage(path: str | Path, cfg: dict) -> object:
    src = SOURCES_BY_ID["jrc_eesi_storage_2026_08_16"]
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict):
        for key in ("projects", "data", "features", "results", "items"):
            if key in payload and isinstance(payload[key], list):
                payload = payload[key]
                break
    df = pd.json_normalize(payload)
    log.info("EESI: %d записей, колонки %s", len(df), list(df.columns)[:25])

    c_name = find_column(df.columns, ["name", "project name", "projectname", "title"])
    c_country = find_column(df.columns, ["country", "countrycode", "country_code"])
    c_cap = find_column(df.columns, ["power", "capacity", "power_mw", "capacity_mw", "powercap"])
    c_tech = find_column(df.columns, ["technology", "type", "storage type", "subtype"])
    c_lat = find_column(df.columns, ["latitude", "lat", "y"])
    c_lon = find_column(df.columns, ["longitude", "lon", "lng", "x"])
    c_status = find_column(df.columns, ["status", "operational status"])
    c_year = find_column(df.columns, ["year", "commissioning", "start"])

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[c_name].astype(str) if c_name else ""
    out["country_src"] = df[c_country] if c_country else ""
    out["capacity_mw_src"] = pd.to_numeric(df[c_cap], errors="coerce") if c_cap else np.nan
    out["capacity_value_original"] = df[c_cap].astype(str) if c_cap else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = "EESI: мощность накопителя (не генерация)"
    out["fuel_src"] = "storage"
    out["fuel_type"] = "other"
    out["technology"] = "battery" if c_tech and df[c_tech].astype(str).str.contains(
        "batter", case=False, na=False).any() else "unspecified"
    out["is_storage"] = True
    out["is_hybrid"] = False
    out["lat"] = pd.to_numeric(df[c_lat], errors="coerce") if c_lat else np.nan
    out["lon"] = pd.to_numeric(df[c_lon], errors="coerce") if c_lon else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (EESI)"
    out["status_src"] = df[c_status].astype(str) if c_status else "operational"
    out["status"] = "operating"
    out["status_date"] = "2026-08-16"
    out["status_confidence"] = "medium"
    out["status_evidence"] = "JRC European Energy Storage Inventory"
    out["commissioning_year"] = (
        pd.to_numeric(df[c_year], errors="coerce").astype("Int64") if c_year else pd.NA
    )
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = ""
    out["region"] = ""
    out["cross_ids"] = ""
    out["ref_url"] = ""
    out["notes"] = ""
    out["quality_flags"] = "storage_only"
    return finalize(out, src, entity_level="plant", own_id_col=None)


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    return adapt_storage(path, cfg)


def adapt_coal(path: str | Path, cfg: dict | None = None):
    return adapt_beyondcoal(path, {**(cfg or load_config())})
