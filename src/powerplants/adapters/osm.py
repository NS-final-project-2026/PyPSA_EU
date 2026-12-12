"""Адаптер OpenStreetMap `power=plant` (снимок open-energy-transition/osm-powerplants).

Файл: osm_global.csv.gz — агрегированные по plant-объектам строки.
Мощность: plant:output:electricity (может быть строкой с единицами).
Лицензия ODbL: сохраняем OSM id как ссылку на объект.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger, norm_name
from .base import finalize, find_column, norm_fuel, norm_technology

log = get_logger("adapter.osm")

POWER_UNITS = {
    "w": 1e-6, "kw": 1e-3, "kwe": 1e-3, "mw": 1.0, "mwe": 1.0,
    "gw": 1e3, "gwe": 1e3,
}


def parse_power(value) -> float:
    """'120 MW' / '120' / '1.2 GW' -> МВт."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    m = re.match(r"^\s*([0-9.]+)\s*([a-zA-Z]*)\s*$", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    unit = (m.group(2) or "mw").lower()
    return num * POWER_UNITS.get(unit, np.nan)


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    src = SOURCES_BY_ID["osm_powerplants_global"]
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        df = pd.read_csv(fh, low_memory=False)
    log.info("OSM: %d строк; колонки: %s", len(df), list(df.columns)[:30])

    c_name = find_column(df.columns, ["name"])
    c_cap = find_column(df.columns, ["plant:output:electricity", "output", "capacity"])
    c_src = find_column(df.columns, ["plant:source", "source", "generator:source"])
    c_tech = find_column(df.columns, ["plant:method", "technology", "generator:method"])
    c_lat = find_column(df.columns, ["lat", "latitude"])
    c_lon = find_column(df.columns, ["lon", "longitude"])
    c_id = find_column(df.columns, ["id", "osm_id", "osm_id_plant"])
    c_country = find_column(df.columns, ["country", "iso3166_1", "addr:country"])
    c_operator = find_column(df.columns, ["operator", "plant:operator"])

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[c_name].astype(str).str.strip() if c_name else ""
    out["country_src"] = df[c_country] if c_country else ""
    cap = df[c_cap].map(parse_power) if c_cap else pd.Series(np.nan, index=df.index)
    out["capacity_mw_src"] = cap
    out["capacity_value_original"] = df[c_cap].astype(str) if c_cap else ""
    out["capacity_unit_original"] = "как в OSM (output:electricity)"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = ""
    fuel_src = df[c_src].astype(str) if c_src else pd.Series("", index=df.index)
    out["fuel_src"] = fuel_src
    out["fuel_type"] = fuel_src.map(norm_fuel)
    tech_src = df[c_tech].astype(str) if c_tech else pd.Series("", index=df.index)
    out["technology"] = [norm_technology(t, f) for t, f in zip(tech_src, out["fuel_type"])]
    out["is_storage"] = (
        fuel_src.map(norm_name).str.contains("battery|storage|energy") |
        tech_src.map(norm_name).str.contains("battery|storage")
    )
    out["is_hybrid"] = out["fuel_type"] == "mixed"
    out["lat"] = pd.to_numeric(df[c_lat], errors="coerce") if c_lat else np.nan
    out["lon"] = pd.to_numeric(df[c_lon], errors="coerce") if c_lon else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "центроид OSM-объекта power=plant"
    out["status_src"] = "OSM power=plant (отсутствие disused не доказывает эксплуатацию)"
    out["status"] = "unknown"
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "low"
    out["status_evidence"] = "OpenStreetMap (наличие объекта; статус не подтверждён)"
    out["commissioning_year"] = pd.NA
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = df[c_operator].astype(str) if c_operator else ""
    out["region"] = ""
    out["cross_ids"] = (
        "OSM:" + df[c_id].astype(str) if c_id else ""
    )
    out["ref_url"] = (
        "https://www.openstreetmap.org/" + df[c_id].astype(str) if c_id else ""
    )
    out["notes"] = ""
    out["quality_flags"] = "status_unverified;osm_no_status"
    return finalize(out, src, entity_level="plant", own_id_col=c_id)
