"""Адаптеры Open Power System Data: conventional и renewable (VRE).

Схемы OPSD не идентичны между файлами и версиями, поэтому колонки
находятся по списку кандидатов. Единицы: capacity в MW (VRE — в MW),
энергия/даты приводятся к году.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger, norm_name
from .base import finalize, find_column, map_unique, norm_fuel, norm_status, norm_technology

log = get_logger("adapter.opsd")

CONV_COLUMNS = {
    "name": ["name", "plant name"],
    "country": ["country"],
    "capacity": ["capacity", "capacity_mw", "net_capacity"],
    "fuel": ["energy_source", "fuel", "energy source"],
    "technology": ["technology"],
    "status": ["status"],
    "commissioned": ["commissioned", "commissioning_year", "commissioned_date"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "longitude", "lng"],
    "city": ["city"],
    "company": ["company"],
    "comment": ["comment"],
    "chp": ["chp"],
    "source": ["source"],
}

VRE_COLUMNS = {
    "name": ["name"],
    "country": ["country"],
    "capacity": ["capacity", "capacity_mw"],
    "fuel_l2": ["energy_source_level_2"],
    "fuel_l3": ["energy_source_level_3"],
    "technology": ["technology"],
    "commissioned": ["commissioning_date", "commissioning_year"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "longitude"],
    "city": ["city"],
    "address": ["address"],
    "tso": ["tso"],
    "plant_id": ["power_plant_id", "plant_id", "dip_id"],
    "source": ["data_source", "source"],
    "comment": ["comment"],
    "federal_state": ["federal_state"],
    "postcode": ["postcode"],
}


def _year_from(series: pd.Series) -> pd.Series:
    """Год из даты/строки вида 2005, 2005-06-01, 01.06.2005."""
    s = series.astype(str).str.strip()
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    # ISO-date или год
    iso = s.str.extract(r"^(\d{4})")[0]
    out = pd.to_numeric(iso, errors="coerce")
    # dd.mm.yyyy
    de = s.str.extract(r"^\d{1,2}\.\d{1,2}\.(\d{4})$")[0]
    out = out.fillna(pd.to_numeric(de, errors="coerce"))
    out = out.where((out >= 1850) & (out <= 2100))
    return out.astype("Int64")


def _opsd_status(value) -> str:
    s = norm_name(value)
    if not s:
        return "operating"     # OPSD conventional: по умолчанию действующие
    if "shut" in s or "decommission" in s or "retired" in s or "stillgelegt" in s:
        return "retired"
    if "reserve" in s or "standby" in s or "stillgelegt (reserve)" in s:
        return "standby"
    if "construction" in s or "planning" in s or "planned" in s:
        return "planned"
    if "operat" in s or "in betrieb" in s:
        return "operating"
    return "unknown"


def adapt_conventional(path: str | Path, cfg: dict, source_id: str) -> object:
    src = SOURCES_BY_ID[source_id]
    df = pd.read_csv(path, low_memory=False)
    log.info("%s: %d строк", Path(path).name, len(df))
    col = {k: find_column(df.columns, v) for k, v in CONV_COLUMNS.items()}

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[col["name"]].astype(str).str.strip() if col["name"] else ""
    out["country_src"] = df[col["country"]] if col["country"] else ""
    cap = pd.to_numeric(df[col["capacity"]], errors="coerce") if col["capacity"] else np.nan
    out["capacity_mw_src"] = cap
    out["capacity_value_original"] = df[col["capacity"]].astype(str) if col["capacity"] else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = "OPSD conventional; базис (net/gross) не указан в файле"
    out["fuel_src"] = df[col["fuel"]].astype(str) if col["fuel"] else ""
    out["fuel_type"] = map_unique(out["fuel_src"], norm_fuel)
    tech_src = df[col["technology"]].astype(str) if col["technology"] else pd.Series("", index=df.index)
    out["technology"] = [norm_technology(t, f) for t, f in zip(tech_src, out["fuel_type"])]
    out["is_storage"] = out["technology"] == "pumped_storage"
    out["is_hybrid"] = out["fuel_type"] == "mixed"

    out["lat"] = pd.to_numeric(df[col["lat"]], errors="coerce") if col["lat"] else np.nan
    out["lon"] = pd.to_numeric(df[col["lon"]], errors="coerce") if col["lon"] else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (OPSD)"

    out["status_src"] = df[col["status"]].astype(str) if col["status"] else "operating"
    out["status"] = df[col["status"]].map(_opsd_status) if col["status"] else "operating"
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "medium"
    out["status_evidence"] = f"{src['dataset_name']} ({src['version']})"
    out["commissioning_year"] = _year_from(df[col["commissioned"]]) if col["commissioned"] else pd.NA
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = df[col["company"]].astype(str) if col["company"] else ""
    out["region"] = ""
    out["cross_ids"] = ""
    out["ref_url"] = ""
    out["notes"] = ""
    if col["chp"] is not None:
        out["notes"] = "chp=" + df[col["chp"]].astype(str).str.lower()
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"

    # OPSD-идентификатор установки, если есть (для дедупликации внутри семьи)
    own = find_column(df.columns, ["bna_code", "eic_code_unit", "gppd_idnr", "id"])
    return finalize(out, src, entity_level="unit", own_id_col=own)


def adapt_vre(path: str | Path, cfg: dict, source_id: str) -> object:
    src = SOURCES_BY_ID[source_id]
    df = pd.read_csv(path, low_memory=False)
    n_all = len(df)
    min_mw = float(cfg["study"].get("unit_min_capacity_mw", 0.0))
    if min_mw > 0 and "electrical_capacity" in df.columns:
        cap_all = pd.to_numeric(df["electrical_capacity"], errors="coerce")
        df = df[(cap_all >= min_mw) | cap_all.isna()]
        log.info("%s: порог %.3f МВт отсекает %d из %d блочных записей",
                 Path(path).name, min_mw, n_all - len(df), n_all)
    log.info("%s: %d строк", Path(path).name, len(df))
    col = {k: find_column(df.columns, v) for k, v in VRE_COLUMNS.items()}

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[col["name"]].astype(str).str.strip() if col["name"] else ""
    out["country_src"] = df[col["country"]] if col["country"] else ""
    cap = pd.to_numeric(df[col["capacity"]], errors="coerce") if col["capacity"] else np.nan
    out["capacity_mw_src"] = cap
    out["capacity_value_original"] = df[col["capacity"]].astype(str) if col["capacity"] else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = ""

    fuel_src = (
        df[col["fuel_l2"]].astype(str) if col["fuel_l2"]
        else (df[col["fuel_l3"]].astype(str) if col["fuel_l3"] else pd.Series("", index=df.index))
    )
    tech_src = df[col["technology"]].astype(str) if col["technology"] else pd.Series("", index=df.index)
    # уникальных комбинаций в OPSD VRE несколько десятков — маппим только их
    fuel_tech = (fuel_src.fillna("") + "\u241f" + tech_src.fillna("")).astype(str)
    combos = pd.unique(fuel_tech)
    combo_map = {}
    for c in combos:
        f_raw, t_raw = c.split("\u241f", 1)
        f = norm_fuel(f_raw)
        t = norm_technology(t_raw, f)
        key = (f_raw + " " + t_raw).lower()
        if "solar" in key or "photovolta" in key:
            f = "solar"
        elif "wind" in key:
            f = "wind"
        elif "biogas" in key:
            f = "biogas"
        elif "biomasse" in key or "biomass" in key:
            f = "biomass"
        elif "wasser" in key or "hydro" in key:
            f = "hydro"
        combo_map[c] = (f, t)
    pairs = fuel_tech.map(combo_map)
    fuel = pairs.map(lambda v: v[0])
    tech = pairs.map(lambda v: v[1])
    out["fuel_src"] = fuel_src
    out["fuel_type"] = fuel
    out["technology"] = tech
    out["is_storage"] = False
    out["is_hybrid"] = False

    out["lat"] = pd.to_numeric(df[col["lat"]], errors="coerce") if col["lat"] else np.nan
    out["lon"] = pd.to_numeric(df[col["lon"]], errors="coerce") if col["lon"] else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (OPSD VRE)"
    out["status_src"] = "operating (OPSD VRE: реестр действующих установок)"
    out["status"] = "operating"
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "medium"
    out["status_evidence"] = f"{src['dataset_name']} ({src['version']})"
    out["commissioning_year"] = _year_from(df[col["commissioned"]]) if col["commissioned"] else pd.NA
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = ""
    out["region"] = df[col["federal_state"]].astype(str) if col["federal_state"] else ""
    out["cross_ids"] = ""
    out["ref_url"] = ""
    out["notes"] = ""
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"

    own = col["plant_id"]
    return finalize(out, src, entity_level="unit", own_id_col=own)


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    sid = cfg.get("_source_id", "")
    name = Path(path).name.lower()
    if "renewable" in name or sid.startswith("opsd_vre"):
        return adapt_vre(path, cfg, sid or "opsd_vre_eu")
    return adapt_conventional(path, cfg, sid or "opsd_conventional_eu")
