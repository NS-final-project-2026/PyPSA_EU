"""Присвоение страны по координатам (Natural Earth admin-0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("geo")

# Natural Earth: колонки кода страны различаются версиями
ISO_COLUMNS = ["ISO_A2", "ISO_A2_EH", "WB_A2", "POSTAL", "ADM0_A3"]


def _iso_lookup(world) -> dict[int, str]:
    col = next((c for c in ISO_COLUMNS if c in world.columns), None)
    if col is None:
        raise RuntimeError(f"в границах нет колонки ISO: {list(world.columns)[:20]}")
    return {i: str(v).upper() for i, v in world[col].items() if isinstance(v, str)}


def assign_countries(lat, lon, geojson_path: str | Path) -> np.ndarray:
    """ISO2 для каждой точки; '' если точка вне суши/территорий NE.

    Для морских объектов вне полигона суши остаётся пустое значение —
    принадлежность морской зоны задаётся вручную по источнику (см. methodology).
    """
    import geopandas as gpd
    from shapely.geometry import Point

    lat = pd.to_numeric(pd.Series(lat), errors="coerce")
    lon = pd.to_numeric(pd.Series(lon), errors="coerce")
    out = np.array([""] * len(lat), dtype=object)
    mask = lat.notna() & lon.notna()
    if not mask.any():
        return out

    world = gpd.read_file(geojson_path)
    if world.crs is not None and str(world.crs).upper() not in ("EPSG:4326", "WGS 84"):
        world = world.to_crs(4326)
    iso = _iso_lookup(world)

    pts = gpd.GeoDataFrame(
        {"idx": np.arange(len(lat))[mask.to_numpy()]},
        geometry=[Point(xy) for xy in zip(lon[mask], lat[mask])],
        crs=4326,
    )
    joined = gpd.sjoin(pts, world[["geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    for idx, right in zip(joined["idx"], joined["index_right"]):
        if pd.notna(right):
            code = iso.get(int(right), "")
            if code in ("-99", "NA", ""):
                code = ""
            out[int(idx)] = code
    found = int(sum(1 for v in out if v))
    log.info("Присвоение страны по границам: %d из %d точек", found, int(mask.sum()))
    return out
