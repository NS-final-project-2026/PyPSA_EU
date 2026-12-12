"""Адаптер TransitionZero Solar Asset Mapper (TZ-SAM).

Источник даёт геометрию солнечных объектов, площадь и страну, но НЕ даёт
установленной мощности: capacity_mw остаётся пустой (флаг no_capacity),
чтобы не подменять мощность оценкой. Координаты — центроид полигона.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger
from .base import finalize, find_column

log = get_logger("adapter.tzsam")


def _load_polygons(gpkg: Path) -> pd.DataFrame:
    """Читает gpkg (geopandas) или CSV-атрибуты, приводя к единому виду."""
    try:
        import geopandas as gpd

        gdf = gpd.read_file(gpkg, layer=None)
        log.info("TZ-SAM: %d полигонов, CRS=%s", len(gdf), gdf.crs)
        if gdf.crs is not None and str(gdf.crs).upper() not in ("EPSG:4326", "WGS 84"):
            gdf = gdf.to_crs(4326)
        cent = gdf.geometry.centroid
        out = pd.DataFrame(gdf.drop(columns="geometry"))
        out["lat"] = cent.y.values
        out["lon"] = cent.x.values
        out["area_km2_geom"] = gdf.geometry.area.values / 1e6
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("не удалось прочитать gpkg (%s), пробуем CSV", exc)
        csv = gpkg.with_suffix(".csv")
        if not csv.exists():
            raise
        return pd.read_csv(csv, low_memory=False)


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    src = SOURCES_BY_ID["tz_sam_2024q1_polygons"]
    path = Path(path)
    df = _load_polygons(path)
    log.info("TZ-SAM колонки: %s", list(df.columns)[:25])

    c_name = find_column(df.columns, ["name", "plant_name", "facility_name"])
    c_country = find_column(df.columns, ["country", "iso3", "country_code"])
    c_lat = find_column(df.columns, ["lat", "centroid_lat", "latitude"])
    c_lon = find_column(df.columns, ["lon", "centroid_lon", "longitude"])
    c_id = find_column(df.columns, ["id", "polygon_id", "sam_id", "unique_id"])
    c_area = find_column(df.columns, ["area_km2", "area", "area_sq_km"])
    c_cap = find_column(df.columns, ["capacity_mw", "capacity"])

    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[c_name].astype(str).str.strip() if c_name else ""
    out["country_src"] = df[c_country] if c_country else ""
    if c_cap:
        out["capacity_mw_src"] = pd.to_numeric(df[c_cap], errors="coerce")
        out["capacity_value_original"] = df[c_cap].astype(str)
        out["capacity_unit_original"] = "MW"
        out["capacity_basis_src"] = "estimated_satellite"
        out["capacity_note"] = ("TZ-SAM: оценка мощности по спутниковой геометрии, "
                                "не подтверждённая установленная мощность")
    else:
        out["capacity_mw_src"] = np.nan
        out["capacity_value_original"] = ""
        out["capacity_unit_original"] = ""
        out["capacity_basis_src"] = "unknown"
        out["capacity_note"] = "TZ-SAM: мощность не публикуется"
    out["fuel_src"] = "solar"
    out["fuel_type"] = "solar"
    out["technology"] = "PV"
    out["is_storage"] = False
    out["is_hybrid"] = False
    out["lat"] = pd.to_numeric(df[c_lat], errors="coerce") if c_lat else np.nan
    out["lon"] = pd.to_numeric(df[c_lon], errors="coerce") if c_lon else np.nan
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "центроид полигона (спутниковая детекция)"
    out["status_src"] = "satellite detection 2024Q1"
    out["status"] = "unknown"
    out["status_date"] = "2024-03-31"
    out["status_confidence"] = "low"
    out["status_evidence"] = "TZ Solar Asset Mapper: наличие объекта на снимке, не статус эксплуатации"
    out["commissioning_year"] = pd.NA
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = ""
    out["region"] = ""
    out["cross_ids"] = "TZ:" + df[c_id].astype(str) if c_id else ""
    out["ref_url"] = ""
    out["notes"] = (
        "area_km2=" + df[c_area].astype(str) if c_area else ""
    )
    out["quality_flags"] = "status_unverified"
    if not c_cap:
        out["quality_flags"] = "no_capacity;status_unverified"
    else:
        out["quality_flags"] = "capacity_estimated;status_unverified"
    return finalize(out, src, entity_level="plant", own_id_col=c_id)
