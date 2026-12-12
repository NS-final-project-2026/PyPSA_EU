"""Сборка пространственного датасета потребителей: ячейка 1 км = одна строка CSV."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.windows import Window

from . import config, countries as countries_mod
from .utils import dump_json, load_json

COLUMNS = [
    "cell_id", "row", "col", "country", "latitude", "longitude", "x_m", "y_m",
    "year", "spatial_reference_year",
    "industrial_mwh", "other_mwh", "transport_mwh", "transformation_mwh",
    "non_energy_mwh", "atlas_total_mwh", "final_demand_mwh",
    "industrial_mw", "other_mw", "transport_mw", "final_demand_mw", "atlas_total_mw",
    "data_status", "estimate_method",
]
FLOAT_FMT = "%.12g"



UNASSIGNED_COLUMNS = [
    "cell_id", "row", "col", "country", "reason", "latitude", "longitude",
    "atlas_total_mwh", "industrial_mwh", "other_mwh", "transport_mwh",
    "transformation_mwh", "non_energy_mwh", "final_demand_mwh",
]


def unassigned_frame(rr: np.ndarray, cc: np.ndarray, row_offset: int,
                     codes_by_cell: np.ndarray, idx_to_code: dict, layers: dict,
                     transform, transformer) -> pd.DataFrame:
    """Строки для ячеек с положительным спросом вне ЕС-27/вне полигонов.

    ``rr``/``cc`` — индексы внутри текущего окна (для чтения слоёв),
    ``row_offset`` — смещение окна по строкам (для глобальных номеров ячеек).
    Сохраняются исходные значения всех пяти слоёв (в МВт·ч, как в основном CSV)
    и причина исключения из основного набора.
    """
    mwh = {L: layers[L][rr, cc].astype("float64") * config.TOE_TO_MWH
           for L in ("ind", "oth", "tra", "tri", "neu", "tot")}
    x = transform.c + (cc + 0.5) * transform.a
    y = transform.f + (rr + 0.5) * transform.e
    lon, lat = transformer.transform(x, y)
    return pd.DataFrame({
        "cell_id": "jrc2019:" + (rr + row_offset).astype(str) + ":" + cc.astype(str),
        "row": (rr + row_offset).astype("int32"),
        "col": cc.astype("int32"),
        "country": [idx_to_code.get(int(v), "") for v in codes_by_cell],
        "reason": np.where(codes_by_cell == 0, "no_country_polygon", "non_eu_territory"),
        "latitude": np.round(lat, 7),
        "longitude": np.round(lon, 7),
        "atlas_total_mwh": mwh["tot"],
        "industrial_mwh": mwh["ind"],
        "other_mwh": mwh["oth"],
        "transport_mwh": mwh["tra"],
        "transformation_mwh": mwh["tri"],
        "non_energy_mwh": mwh["neu"],
        "final_demand_mwh": mwh["ind"] + mwh["oth"] + mwh["tra"],
    })[UNASSIGNED_COLUMNS]


def csv_name(year: int = config.BASE_YEAR) -> Path:
    return config.PROCESSED_DIR / f"consumers_eu_{year}.csv"


def _windows(height: int, width: int, nrows: int):
    for r0 in range(0, height, nrows):
        yield r0, Window(0, r0, width, min(nrows, height - r0))


def _status(final_mwh: np.ndarray, tri_mwh: np.ndarray,
            any_positive: np.ndarray) -> np.ndarray:
    st = np.full(final_mwh.shape, "complete", dtype=object)
    st[(final_mwh == 0) & (tri_mwh > 0)] = "transformation_only"
    st[(final_mwh == 0) & (tri_mwh == 0) & ~any_positive] = "zero_demand"
    st[(final_mwh == 0) & (tri_mwh == 0) & any_positive] = "non_energy_only"
    return st


def build(year: int = config.BASE_YEAR, block_rows: int = 512,
          write_positive_subset: bool = True, log=print) -> dict:
    """Строит consumers_eu_<year>.csv (+ parquet, + подвыборка положительного спроса)."""
    if year != config.BASE_YEAR:
        raise ValueError("Базовая сборка выполняется только для "
                         f"{config.BASE_YEAR}; актуализация — см. rescale.py")
    config.ensure_dirs()
    t0 = time.time()
    mask_info = countries_mod.build_country_mask(log=log)
    legend = mask_info["legend"]
    codes: list[str] = legend["codes"]
    code_to_idx: dict[str, int] = legend["code_to_index"]
    idx_to_code = {v: k for k, v in code_to_idx.items()}
    eu_codes = [c for c in codes if c in config.EU27_SET]
    eu_idx = np.array([code_to_idx[c] for c in eu_codes], dtype="uint16")

    src = {layer: rasterio.open(config.jrc_path(layer)) for layer in config.JRC_LAYERS}
    tot_ds = src["tot"]
    transform, height, width = tot_ds.transform, tot_ds.height, tot_ds.width
    mask_ds = countries_mod.open_mask()

    grid_crs = tot_ds.crs.to_string() if tot_ds.crs else None
    transformer = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    hours = config.hours_in_year(year)

    out_csv = csv_name(year)
    tmp_csv = out_csv.with_suffix(".csv.part")
    pos_csv = config.PROCESSED_DIR / f"consumers_eu_{year}_positive.csv"
    tmp_pos = pos_csv.with_suffix(".csv.part")
    pq_path = config.PROCESSED_DIR / f"consumers_eu_{year}.parquet"
    unassigned_path = config.PROCESSED_DIR / "unassigned_cells.csv"
    tmp_unass = unassigned_path.with_suffix(".csv.part")

    # накопители
    n_codes = len(codes) + 1
    sums = {layer: np.zeros(n_codes, dtype="float64") for layer in config.JRC_LAYERS}
    cells = np.zeros(n_codes, dtype="int64")
    cells_positive = np.zeros(n_codes, dtype="int64")
    n_written = 0
    n_positive_written = 0
    n_unassigned = 0
    status_counter: dict[str, int] = {}
    first = True
    pq_writer = None

    f_csv = open(tmp_csv, "w", encoding="utf-8", newline="")
    f_pos = open(tmp_pos, "w", encoding="utf-8", newline="") if write_positive_subset else None
    f_un = open(tmp_unass, "w", encoding="utf-8", newline="")

    try:
        for r0, win in _windows(height, width, block_rows):
            c_block = mask_ds.read(1, window=win)
            layers = {L: src[L].read(1, window=win) for L in config.JRC_LAYERS}

            # --- учёт энергии по всем странам (float64) --------------------
            for L, a in layers.items():
                sums[L] += np.bincount(c_block.ravel(), weights=a.astype("float64").ravel(),
                                       minlength=n_codes)[:n_codes]
            cells += np.bincount(c_block.ravel(), minlength=n_codes)[:n_codes]
            any_pos = np.zeros(c_block.shape, bool)
            for L in ("ind", "oth", "tra", "tri", "neu", "tot"):
                any_pos |= layers[L] > 0
            pos_idx = np.flatnonzero(any_pos.ravel())
            if pos_idx.size:
                cells_positive += np.bincount(c_block.ravel()[pos_idx], minlength=n_codes)[:n_codes]

            # --- строки вне ЕС-27 и без страны -----------------------------
            outside_eu = ~np.isin(c_block, eu_idx)
            if outside_eu.any() and pos_idx.size:
                sel = pos_idx[outside_eu.ravel()[pos_idx]]
                if sel.size:
                    rr, cc = np.divmod(sel, c_block.shape[1])
                    df_un = unassigned_frame(rr, cc, r0, c_block[rr, cc], idx_to_code,
                                             {L: layers[L] for L in config.JRC_LAYERS},
                                             transform, transformer)
                    df_un.to_csv(f_un, header=first or n_unassigned == 0, index=False,
                                 float_format=FLOAT_FMT)
                    n_unassigned += len(df_un)

            # --- строки ЕС-27 ---------------------------------------------
            eu_mask = np.isin(c_block, eu_idx)
            if not eu_mask.any():
                first = False
                continue
            rr, cc = np.nonzero(eu_mask)
            row_g = rr + r0
            country_codes = c_block[rr, cc]

            ind = layers["ind"][rr, cc].astype("float64") * config.TOE_TO_MWH
            oth = layers["oth"][rr, cc].astype("float64") * config.TOE_TO_MWH
            tra = layers["tra"][rr, cc].astype("float64") * config.TOE_TO_MWH
            tri = layers["tri"][rr, cc].astype("float64") * config.TOE_TO_MWH
            neu = layers["neu"][rr, cc].astype("float64") * config.TOE_TO_MWH
            tot = layers["tot"][rr, cc].astype("float64") * config.TOE_TO_MWH
            final = ind + oth + tra

            x = transform.c + (cc + 0.5) * transform.a
            y = transform.f + (row_g + 0.5) * transform.e
            lon, lat = transformer.transform(x, y)

            is_pos = any_pos[rr, cc]
            df = pd.DataFrame({
                "cell_id": "jrc2019:" + row_g.astype(str) + ":" + cc.astype(str),
                "row": row_g.astype("int32"),
                "col": cc.astype("int32"),
                "country": [idx_to_code[int(v)] for v in country_codes],
                "latitude": np.round(lat, 7),
                "longitude": np.round(lon, 7),
                "x_m": np.round(x, 1),
                "y_m": np.round(y, 1),
                "year": np.int16(year),
                "spatial_reference_year": np.int16(config.BASE_YEAR),
                "industrial_mwh": ind,
                "other_mwh": oth,
                "transport_mwh": tra,
                "transformation_mwh": tri,
                "non_energy_mwh": neu,
                "atlas_total_mwh": tot,
                "final_demand_mwh": final,
                "industrial_mw": ind / hours,
                "other_mw": oth / hours,
                "transport_mw": tra / hours,
                "final_demand_mw": final / hours,
                "atlas_total_mw": tot / hours,
                "data_status": _status(final, tri, is_pos),
                "estimate_method": "jrc_2019",
            })[COLUMNS]

            df.to_csv(f_csv, header=first, index=False, float_format=FLOAT_FMT)
            if f_pos is not None:
                mask_pos = df["final_demand_mwh"].to_numpy() > 0
                if mask_pos.any():
                    df.loc[mask_pos].to_csv(f_pos, header=first, index=False,
                                            float_format=FLOAT_FMT)
                    n_positive_written += int(mask_pos.sum())
            for s, k in zip(*np.unique(df["data_status"].to_numpy(), return_counts=True)):
                status_counter[str(s)] = status_counter.get(str(s), 0) + int(k)

            if pq_writer is None:
                import pyarrow as pa
                import pyarrow.parquet as pq
                pq_writer = pq.ParquetWriter(pq_path, pa.Table.from_pandas(df).schema,
                                             compression="snappy")
            pq_writer.write_table(pa.Table.from_pandas(df, preserve_index=False))

            n_written += len(df)
            first = False
            if (r0 // block_rows) % 4 == 0:
                log(f"    строк: {n_written:,}  строк={r0}/{height}  "
                    f"{time.time()-t0:.0f}s")
    finally:
        f_csv.close()
        if f_pos is not None:
            f_pos.close()
        f_un.close()
        if pq_writer is not None:
            pq_writer.close()
        for ds in src.values():
            ds.close()
        mask_ds.close()

    tmp_csv.replace(out_csv)
    tmp_unass.replace(unassigned_path)
    if f_pos is not None:
        tmp_pos.replace(pos_csv)

    # --- агрегаты по странам и секторам ---------------------------------
    sector_rows = []
    coverage_rows = []
    sector_map = {"industrial": "ind", "other": "oth", "transport": "tra",
                  "transformation": "tri", "non_energy": "neu", "total": "tot"}
    for code in codes:
        i = code_to_idx[code]
        is_eu = code in config.EU27_SET
        final_toe = sums["ind"][i] + sums["oth"][i] + sums["tra"][i]
        for sector, layer in sector_map.items():
            toe = sums[layer][i]
            sector_rows.append({
                "country": code, "year": year, "method": "jrc_2019", "sector": sector,
                "cells": int(cells[i]), "cells_with_positive_demand": int(cells_positive[i]),
                "energy_toe": toe, "energy_mwh": toe * config.TOE_TO_MWH,
                "power_mw": toe * config.TOE_TO_MWH / hours,
                "dataset_membership": "eu27" if is_eu else "extra_territory",
            })
        sector_rows.append({
            "country": code, "year": year, "method": "jrc_2019", "sector": "final",
            "cells": int(cells[i]), "cells_with_positive_demand": int(cells_positive[i]),
            "energy_toe": final_toe, "energy_mwh": final_toe * config.TOE_TO_MWH,
            "power_mw": final_toe * config.TOE_TO_MWH / hours,
            "dataset_membership": "eu27" if is_eu else "extra_territory",
        })
        coverage_rows.append({
            "territory": code, "membership": "EU27" if is_eu else "extra_territory",
            "cells": int(cells[i]),
            "cells_with_positive_demand": int(cells_positive[i]),
            "final_demand_mwh": final_toe * config.TOE_TO_MWH,
            "final_demand_mw_avg": final_toe * config.TOE_TO_MWH / hours,
            "in_main_dataset": is_eu,
            "status": ("covered" if is_eu and cells[i] > 0 else
                       "covered_extra_territory" if cells[i] > 0 else "absent_without_cells"),
        })

    # вне всех полигонов
    i0 = 0
    for sector, layer in sector_map.items():
        toe = sums[layer][i0]
        sector_rows.append({"country": "", "year": year, "method": "jrc_2019",
                            "sector": sector, "cells": int(cells[i0]),
                            "cells_with_positive_demand": int(cells_positive[i0]),
                            "energy_toe": toe, "energy_mwh": toe * config.TOE_TO_MWH,
                            "power_mw": toe * config.TOE_TO_MWH / hours,
                            "dataset_membership": "outside_country_polygons"})
    sector_rows.append({
        "country": "", "year": year, "method": "jrc_2019", "sector": "final",
        "cells": int(cells[i0]), "cells_with_positive_demand": int(cells_positive[i0]),
        "energy_toe": sums["ind"][i0] + sums["oth"][i0] + sums["tra"][i0],
        "energy_mwh": (sums["ind"][i0] + sums["oth"][i0] + sums["tra"][i0]) * config.TOE_TO_MWH,
        "power_mw": (sums["ind"][i0] + sums["oth"][i0] + sums["tra"][i0])
                    * config.TOE_TO_MWH / hours,
        "dataset_membership": "outside_country_polygons"})

    pd.DataFrame(sector_rows).to_csv(
        config.PROCESSED_DIR / "consumption_by_country_sector.csv", index=False)
    pd.DataFrame(coverage_rows).sort_values(["membership", "territory"]).to_csv(
        config.PROCESSED_DIR / "coverage_report.csv", index=False)

    raster_meta_path = config.PROCESSED_DIR / "raster_metadata.json"
    raw_sums = {}
    if raster_meta_path.exists():
        layers_meta = load_json(raster_meta_path).get("layers", {})
        raw_sums = {L: float(m["stats"]["sum_all"]) for L, m in layers_meta.items()}
    meta = {
        "year": year, "spatial_reference_year": config.BASE_YEAR,
        "rows_written": n_written, "rows_positive_subset": n_positive_written,
        "unassigned_rows": n_unassigned,
        "data_status_counts": status_counter,
        "cells_per_country": {c: int(cells[code_to_idx[c]]) for c in codes},
        "energy_toe_per_layer": {L: float(sums[L].sum()) for L in config.JRC_LAYERS},
        "energy_toe_eu27": {L: float(sum(sums[L][code_to_idx[c]] for c in eu_codes))
                            for L in config.JRC_LAYERS},
        "energy_toe_extra": {L: float(sum(sums[L][code_to_idx[c]] for c in codes
                                          if c not in config.EU27_SET))
                             for L in config.JRC_LAYERS},
        "energy_toe_outside_polygons": {L: float(sums[L][0]) for L in config.JRC_LAYERS},
        "raster_sums_toe": raw_sums,
        "toe_to_mwh": config.TOE_TO_MWH, "hours_in_year": hours,
        "block_rows": block_rows, "duration_s": round(time.time() - t0, 1),
        "grid": {"height": height, "width": width,
                 "transform": [float(v) for v in transform[:6]],
                 "crs": grid_crs},
    }
    dump_json(config.PROCESSED_DIR / "build_metadata.json", meta)
    log(f"  готово: {n_written:,} строк за {time.time()-t0:.0f} c")
    return meta




def rebuild_unassigned(block_rows: int = 512, log=print) -> dict:
    """Пересобирает unassigned_cells.csv, не перезаписывая основной датасет.

    Файл можно восстановить из сохранённых растров и маски стран: он содержит
    все ячейки с положительным спросом вне ЕС-27 (или вне полигонов).
    """
    config.ensure_dirs()
    legend = countries_mod.load_legend()
    codes, code_to_idx = legend["codes"], legend["code_to_index"]
    idx_to_code = {v: k for k, v in code_to_idx.items()}
    eu_idx = np.array([code_to_idx[c] for c in codes if c in config.EU27_SET],
                      dtype="uint16")
    src = {L: rasterio.open(config.jrc_path(L)) for L in config.JRC_LAYERS}
    mask_ds = countries_mod.open_mask()
    transform, height, width = src["tot"].transform, src["tot"].height, src["tot"].width
    transformer = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    out = config.PROCESSED_DIR / "unassigned_cells.csv"
    tmp = out.with_suffix(".csv.part")
    n = 0
    sums = {k: 0.0 for k in UNASSIGNED_COLUMNS[7:]}
    first = True
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            for r0, win in _windows(height, width, block_rows):
                c_block = mask_ds.read(1, window=win)
                outside = ~np.isin(c_block, eu_idx)
                if not outside.any():
                    continue
                layers = {L: src[L].read(1, window=win) for L in config.JRC_LAYERS}
                any_pos = np.zeros(c_block.shape, bool)
                for L in config.JRC_LAYERS:
                    any_pos |= layers[L] > 0
                sel = np.flatnonzero((any_pos & outside).ravel())
                if not sel.size:
                    continue
                rr, cc = np.divmod(sel, c_block.shape[1])
                df = unassigned_frame(rr, cc, r0, c_block[rr, cc], idx_to_code,
                                      layers, transform, transformer)
                df.to_csv(fh, header=first, index=False, float_format=FLOAT_FMT)
                first = False
                n += len(df)
                for k in sums:
                    sums[k] += float(df[k].sum())
    finally:
        for ds in src.values():
            ds.close()
        mask_ds.close()
    tmp.replace(out)
    log(f"  unassigned_cells.csv: {n:,} строк, atlas_total "
        f"{sums['atlas_total_mwh']/1e6:.3f} ТВт·ч")
    return {"rows": n, "sums_mwh": sums, "path": str(out)}


def run_build(**kw) -> dict:
    return build(**kw)
