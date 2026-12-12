"""Растеризация официальных границ стран GISCO на сетку JRC (1 км, EPSG:3035)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

from . import config
from .utils import dump_json

MASK_PATH = config.INTERIM_DIR / "country_mask_3035.tif"
LEGEND_PATH = config.INTERIM_DIR / "country_mask_legend.json"


def find_shapefile() -> Path:
    cands = sorted(config.GISCO_DIR.rglob("CNTR_RG_01M_2020_3035.shp"))
    if not cands:
        cands = sorted(config.GISCO_DIR.rglob("CNTR_RG_01M_2020_4326.shp"))
    if not cands:
        cands = sorted(config.GISCO_DIR.rglob("CNTR_RG_*.shp"))
    if not cands:
        raise FileNotFoundError(
            "Не найден CNTR_RG shp в Data/consumers/raw/gisco — сначала запустите download")
    return cands[0]


def _normalise_codes(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    col = "CNTR_CODE" if "CNTR_CODE" in gdf.columns else "CNTR_ID"
    gdf = gdf.copy()
    gdf["iso2"] = gdf[col].astype(str).str.upper().map(
        lambda c: config.CODE_NORMALIZATION.get(c, c))
    gdf = gdf[gdf["iso2"].notna() & (gdf["iso2"] != "")]
    return gdf


def _window_envelope(transform, height: int, width: int, margin: float = 0.3):
    """Географический конверт данных внутри сетки (WGS84).

    Проекция LAEA глобальна, поэтому при растеризации в EPSG:3035 в bbox сетки
    попадают и заморские территории (Французская Гвиана, Реюньон, …): их
    координаты после проекции оказываются внутри окна. Поэтому границы
    обрезаются прямоугольником в градусах, построенным по фактическому охвату
    растров JRC (ячейки с ненулевым спросом), а не по углам окна.
    """
    import pyproj
    from shapely.geometry import MultiPoint, box

    with rasterio.open(config.jrc_path("tot")) as ds:
        small = ds.read(1, out_shape=(max(1, height // 10), max(1, width // 10)))
    rows, cols = np.where(small > 0)
    if not len(rows):
        raise RuntimeError("растр tot пуст — нечего обрезать")
    fh, fw = height / small.shape[0], width / small.shape[1]
    r0, r1 = rows.min() * fh, (rows.max() + 1) * fh
    c0, c1 = cols.min() * fw, (cols.max() + 1) * fw
    minx, maxx = transform.c + transform.a * c0, transform.c + transform.a * c1
    maxy, miny = transform.f + transform.e * r0, transform.f + transform.e * r1

    n = 60
    pts = []
    for i in range(n + 1):
        t = i / n
        pts += [(minx + (maxx - minx) * t, miny), (minx + (maxx - minx) * t, maxy),
                (minx, miny + (maxy - miny) * t), (maxx, miny + (maxy - miny) * t)]
    tr = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform([p[0] for p in pts], [p[1] for p in pts])
    lon, lat = np.asarray(lon), np.asarray(lat)
    return box(lon.min() - margin, lat.min() - margin,
               lon.max() + margin, lat.max() + margin)


def _clip_to_window(gdf: gpd.GeoDataFrame, transform, height: int, width: int,
                    log=print) -> gpd.GeoDataFrame:
    """Убирает части полигонов вне географического окна сетки."""
    env = _window_envelope(transform, height, width)
    ll = gdf.to_crs(4326)
    keep = ll.geometry.intersects(env)
    dropped = sorted(set(ll.loc[~keep, "iso2"]))
    clipped = ll.loc[keep].copy()
    clipped["geometry"] = clipped.geometry.intersection(env)
    clipped = clipped[~clipped.geometry.is_empty]
    clipped = clipped.to_crs(3035)
    clipped["geometry"] = clipped.geometry.make_valid()
    if dropped:
        log(f"  вне окна сетки исключены территории: {','.join(map(str, dropped))}")
    return clipped


def build_country_mask(force: bool = False, log=print) -> dict:
    config.ensure_dirs()
    if MASK_PATH.exists() and not force and LEGEND_PATH.exists():
        from .utils import load_json
        return {"mask": str(MASK_PATH), "legend": load_json(LEGEND_PATH), "cached": True}

    shp = find_shapefile()
    log(f"  границы: {shp.name}")
    gdf = _normalise_codes(gpd.read_file(shp))
    if gdf.crs is None:
        gdf = gdf.set_crs(3035)
    if gdf.crs.to_epsg() != 3035:
        gdf = gdf.to_crs(3035)
    # в GISCO встречаются самопересекающиеся полигоны: чиним перед растеризацией
    gdf["geometry"] = gdf.geometry.make_valid()

    with rasterio.open(config.jrc_path("tot")) as ds:
        transform, height, width = ds.transform, ds.height, ds.width
        crs = ds.crs

    gdf = _clip_to_window(gdf, transform, height, width, log=log)
    log(f"  территорий после обрезки по окну сетки: {len(gdf)}")

    codes = sorted(gdf["iso2"].unique())
    code_to_idx = {c: i + 1 for i, c in enumerate(codes)}   # 0 = вне полигонов
    shapes = ((geom, code_to_idx[code]) for geom, code in
              zip(gdf.geometry, gdf["iso2"]) if geom is not None and not geom.is_empty)
    arr = rasterize(shapes, out_shape=(height, width), transform=transform,
                    fill=0, all_touched=False, dtype="uint16")

    profile = {"driver": "GTiff", "dtype": "uint16", "count": 1, "height": height,
               "width": width, "crs": crs, "transform": transform, "nodata": 0,
               "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512}
    MASK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(MASK_PATH, "w", **profile) as dst:
        dst.write(arr, 1)
        dst.set_band_description(1, "GISCO CNTR_RG 01M 2020 country index")
    legend = {"codes": codes, "code_to_index": code_to_idx,
              "source": shp.name, "crs": str(crs), "shapefile_crs_in": gdf.crs.to_string(),
              "all_touched": False, "fill": 0,
              "names": {c: n for c, n in zip(gdf["iso2"], gdf.get("NAME_ENGL", gdf["iso2"]))}}
    dump_json(LEGEND_PATH, legend)

    counts = {c: int((arr == code_to_idx[c]).sum()) for c in codes}
    log(f"  замаскировано стран: {len(codes)}; ячеек в ЕС-27: "
        f"{sum(v for k, v in counts.items() if k in config.EU27_SET):,}")
    return {"mask": str(MASK_PATH), "legend": legend, "cached": False,
            "cell_counts": counts,
            "eu27_cells": int(sum(v for k, v in counts.items() if k in config.EU27_SET)),
            "extra_cells": int(sum(v for k, v in counts.items() if k not in config.EU27_SET))}


def load_legend() -> dict:
    from .utils import load_json
    return load_json(LEGEND_PATH)


def open_mask():
    return rasterio.open(MASK_PATH)


def mask_summary(log=print) -> dict:
    """Проверка маски: площади стран, перекрытия полигонов, ячейки без страны."""
    shp = find_shapefile()
    gdf = _normalise_codes(gpd.read_file(shp)).to_crs(3035)
    gdf["geometry"] = gdf.geometry.make_valid()
    with rasterio.open(config.jrc_path("tot")) as ds:
        transform, height, width = ds.transform, ds.height, ds.width
    gdf = _clip_to_window(gdf, transform, height, width, log=log)
    gdf["area_km2"] = gdf.geometry.area / 1e6
    legend = load_legend()
    counts = {}
    with rasterio.open(MASK_PATH) as ds:
        arr = ds.read(1)
    for code, idx in legend["code_to_index"].items():
        counts[code] = int((arr == idx).sum())
    rows = []
    for code, grp in gdf.groupby("iso2"):
        rows.append({"country": code, "cells_1km2": counts.get(code, 0),
                     "polygon_area_km2": float(grp["area_km2"].sum()),
                     "n_parts": int(len(grp))})
    # перекрытия полигонов (возможная неоднозначность принадлежности)
    sindex = gdf.sindex
    overlaps = []
    for i, geom in enumerate(gdf.geometry):
        for j in sindex.query(geom, predicate="intersects"):
            if j <= i:
                continue
            inter = geom.intersection(gdf.geometry.iloc[j])
            if not inter.is_empty and inter.area > 1e6:  # > 1 км²
                overlaps.append({"a": gdf["iso2"].iloc[i], "b": gdf["iso2"].iloc[j],
                                 "area_km2": float(inter.area / 1e6)})
    res = {"shapefile": shp.name, "crs": str(gdf.crs), "countries": rows,
           "overlaps": overlaps, "cells_outside_any_country": int((arr == 0).sum())}
    import pandas as pd
    pd.DataFrame(rows).sort_values("cells_1km2", ascending=False).to_csv(
        config.REPORTS_DIR / "country_mask_summary.csv", index=False)
    eu = [r for r in rows if r["country"] in config.EU27_SET]
    extra = [r for r in rows if r["country"] not in config.EU27_SET and r["cells_1km2"] > 0]
    log(f"    стран в сетке: {len(rows)}, из них ЕС-27: {len(eu)} "
        f"({sum(r['cells_1km2'] for r in eu):,} ячеек), вне ЕС: {len(extra)}")
    log(f"    ячеек без страны (вне полигонов): {res['cells_outside_any_country']:,}")
    if overlaps:
        log(f"  ! перекрытия полигонов: {len(overlaps)} пар")
    return res
