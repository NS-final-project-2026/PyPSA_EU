"""Адаптеры JRC: Hydro-power plants database и JRC-PPDB-OPEN."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger
from .base import finalize, find_column, norm_fuel, norm_technology

log = get_logger("adapter.jrc")

COLS = {
    "name": ["name", "plant name", "station name"],
    "country": ["country", "country_code", "country code"],
    "capacity": ["capacity", "installed capacity", "capacity_mw", "installed capacity (mw)"],
    "fuel": ["type", "fuel", "energy source", "primary fuel"],
    "technology": ["technology", "type of plant", "plant type"],
    "status": ["status", "operational status"],
    "commissioned": ["year", "commissioned", "start year", "commissioning year", "year of commissioning"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "longitude", "lng"],
    "river": ["river", "watercourse"],
    "country_area": ["country_area", "area"],
    "id": ["id", "plant_id", "eic"],
}


def _read_ppdb(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        csvs = [n for n in names if n.lower().endswith(".csv")]
        log.info("PPDB архив: %s", names[:6])
        if not csvs:
            raise RuntimeError("в архиве JRC-PPDB нет CSV")
        target = max(csvs, key=lambda n: zf.getinfo(n).file_size)
        with zf.open(target) as fh:
            return pd.read_csv(fh, low_memory=False)


def adapt_hydro(path: str | Path, cfg: dict) -> object:
    src = SOURCES_BY_ID["jrc_hydro"]
    df = pd.read_csv(path, low_memory=False)
    log.info("JRC hydro: %d строк; колонки: %s", len(df), list(df.columns)[:20])
    col = {k: find_column(df.columns, v) for k, v in COLS.items()}

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[col["name"]].astype(str).str.strip() if col["name"] else ""
    out["country_src"] = df[col["country"]] if col["country"] else ""
    out["capacity_mw_src"] = pd.to_numeric(df[col["capacity"]], errors="coerce") if col["capacity"] else np.nan
    out["capacity_value_original"] = df[col["capacity"]].astype(str) if col["capacity"] else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = "JRC Hydro; базис не указан"
    out["fuel_src"] = df[col["fuel"]].astype(str) if col["fuel"] else "hydro"
    out["fuel_type"] = "hydro"
    tech_src = df[col["technology"]].astype(str) if col["technology"] else pd.Series("", index=df.index)
    out["technology"] = [norm_technology(t, "hydro") for t in tech_src]
    out["is_storage"] = out["technology"] == "pumped_storage"
    out["is_hybrid"] = False
    out["lat"] = pd.to_numeric(df[col["lat"]], errors="coerce") if col["lat"] else np.nan
    out["lon"] = pd.to_numeric(df[col["lon"]], errors="coerce") if col["lon"] else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (JRC Hydro)"
    out["status_src"] = df[col["status"]].astype(str) if col["status"] else "operating"
    out["status"] = "operating" if col["status"] is None else df[col["status"]].map(
        lambda v: "operating" if str(v).strip().lower() in ("operating", "operation", "in operation", "nan", "")
        else "unknown")
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "medium"
    out["status_evidence"] = "JRC Hydro-power plants database"
    out["commissioning_year"] = (
        pd.to_numeric(df[col["commissioned"]], errors="coerce").astype("Int64")
        if col["commissioned"] else pd.NA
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
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"
    return finalize(out, src, entity_level="plant", own_id_col=col["id"])


def adapt_ppdb(path: str | Path, cfg: dict) -> object:
    src = SOURCES_BY_ID["jrc_ppdb_open"]
    df = _read_ppdb(Path(path))
    log.info("JRC PPDB: %d строк; колонки: %s", len(df), list(df.columns)[:25])
    col = {k: find_column(df.columns, v) for k, v in COLS.items()}

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[col["name"]].astype(str).str.strip() if col["name"] else ""
    out["country_src"] = df[col["country"]] if col["country"] else ""
    out["capacity_mw_src"] = pd.to_numeric(df[col["capacity"]], errors="coerce") if col["capacity"] else np.nan
    out["capacity_value_original"] = df[col["capacity"]].astype(str) if col["capacity"] else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = "JRC-PPDB-OPEN v1.0"
    out["fuel_src"] = df[col["fuel"]].astype(str) if col["fuel"] else ""
    out["fuel_type"] = out["fuel_src"].map(norm_fuel)
    tech_src = df[col["technology"]].astype(str) if col["technology"] else pd.Series("", index=df.index)
    out["technology"] = [norm_technology(t, f) for t, f in zip(tech_src, out["fuel_type"])]
    out["is_storage"] = out["technology"] == "pumped_storage"
    out["is_hybrid"] = False
    out["lat"] = pd.to_numeric(df[col["lat"]], errors="coerce") if col["lat"] else np.nan
    out["lon"] = pd.to_numeric(df[col["lon"]], errors="coerce") if col["lon"] else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "точка источника (JRC-PPDB)"
    out["status_src"] = df[col["status"]].astype(str) if col["status"] else "operating"
    out["status"] = "operating"
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "low"
    out["status_evidence"] = "JRC-PPDB-OPEN v1.0 (2019)"
    out["commissioning_year"] = (
        pd.to_numeric(df[col["commissioned"]], errors="coerce").astype("Int64")
        if col["commissioned"] else pd.NA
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
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"
    return finalize(out, src, entity_level="unit", own_id_col=col["id"])


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    sid = cfg.get("_source_id", "")
    if sid == "jrc_ppdb_open" or str(path).lower().endswith(".zip"):
        return adapt_ppdb(path, cfg)
    return adapt_hydro(path, cfg)
