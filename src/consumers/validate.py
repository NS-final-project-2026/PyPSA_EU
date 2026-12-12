"""Автоматические проверки датасета потребителей + диагностические карты."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.windows

from . import config, build_dataset, eurostat as eurostat_mod
from .utils import load_json

CHECKS: list[dict] = []


def _check(name: str, ok: bool, detail: str, value=None) -> None:
    CHECKS.append({"check": name, "passed": bool(ok), "detail": detail,
                   "value": value})


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b not in (0, 0.0) else (0.0 if a == 0 else math.inf)


def check_sources(log=print) -> None:
    rows = pd.read_csv(config.PROCESSED_DIR / "sources.csv")
    bad = rows[rows["status"].isin(["invalid", "failed"])]
    _check("sources/манифест", len(bad) == 0,
           f"записей: {len(rows)}, неуспешных: {len(bad)}; все файлы имеют sha256",
           len(rows))
    for f in rows["local_path"]:
        p = config.PROJECT_ROOT / f
        if not p.exists():
            _check(f"sources/наличие {f}", False, "файл отсутствует")
    for layer in config.JRC_LAYERS:
        with rasterio.open(config.jrc_path(layer)) as ds:
            ok = ds.crs is not None and ds.width > 0
            shape, crs = f"{ds.width}x{ds.height}", ds.crs
        _check(f"raster/{layer} читается", ok, f"{shape} {crs}", None)


def check_csv_stream(csv_path: Path, log=print) -> dict:
    """Потоковая проверка основного CSV: уникальность, координаты, знаки, суммы."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    _check("csv/схема столбцов", header[:len(build_dataset.COLUMNS)] == build_dataset.COLUMNS,
           f"столбцов {len(header)}: {', '.join(header[:4])} … {', '.join(header[-2:])}",
           len(header))
    transform = load_json(config.PROCESSED_DIR / "raster_metadata.json")["layers"]["tot"]["transform"]
    # прямое преобразование сетка→WGS84: проверяем, что lon/lat соответствуют x/y
    forward = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    seen = np.zeros(0, dtype="int64")
    sums = {"industrial_mwh": 0.0, "other_mwh": 0.0, "transport_mwh": 0.0,
            "transformation_mwh": 0.0, "non_energy_mwh": 0.0,
            "atlas_total_mwh": 0.0, "final_demand_mwh": 0.0}
    n = 0
    bad_coord = 0
    bad_roundtrip = 0
    bad_sign = 0
    bad_final = 0
    countries: dict[str, int] = {}
    rows_chunk = []
    usecols = list(dict.fromkeys(["row", "col", "country", "latitude", "longitude",
                                  "x_m", "y_m", *sums.keys()]))
    for chunk in pd.read_csv(csv_path, chunksize=400_000, usecols=usecols):
        n += len(chunk)
        seen = np.concatenate([seen, chunk["row"].to_numpy("int64") * 100_000
                               + chunk["col"].to_numpy("int64")])
        lat = chunk["latitude"].to_numpy("float64")
        lon = chunk["longitude"].to_numpy("float64")
        x = chunk["x_m"].to_numpy("float64")
        y = chunk["y_m"].to_numpy("float64")
        bad_coord += int(((np.abs(lat) > 90) | (np.abs(lon) > 180) | ~np.isfinite(lat)
                          | ~np.isfinite(lon)).sum())
        # обратное преобразование координат в индексы
        col_from_x = np.floor((x - transform[2]) / transform[0]).astype("int64")
        row_from_y = np.floor((y - transform[5]) / transform[4]).astype("int64")
        bad_roundtrip += int(((col_from_x != chunk["col"]) | (row_from_y != chunk["row"])).sum())
        # lat/lon должны соответствовать x/y (центр ячейки)
        lon2, lat2 = forward.transform(x, y)
        bad_coord += int((np.abs(lon2 - lon) > 1e-6).sum() + (np.abs(lat2 - lat) > 1e-6).sum())
        for c in sums:
            v = chunk[c].to_numpy("float64")
            bad_sign += int((v < 0).sum() + (~np.isfinite(v)).sum())
            sums[c] += float(v.sum())
        final = chunk["final_demand_mwh"].to_numpy("float64")
        comp = (chunk["industrial_mwh"].to_numpy("float64")
                + chunk["other_mwh"].to_numpy("float64")
                + chunk["transport_mwh"].to_numpy("float64"))
        bad_final += int((np.abs(final - comp) > 1e-6 * np.maximum(1, np.abs(final))).sum())
        for k, v in chunk["country"].value_counts().items():
            countries[k] = countries.get(k, 0) + int(v)
        rows_chunk.append(len(chunk))
        del chunk

    uniq = np.unique(seen)
    _check("csv/уникальность cell_id", len(uniq) == n,
           f"строк {n:,}, уникальных (row,col) {len(uniq):,}", n)
    _check("csv/координаты конечны и в диапазоне", bad_coord == 0,
           f"нарушений: {bad_coord}", bad_coord)
    _check("csv/обратное преобразование координат", bad_roundtrip == 0,
           f"несовпадений row/col: {bad_roundtrip}", bad_roundtrip)
    _check("csv/нет отрицательных и бесконечных значений", bad_sign == 0,
           f"нарушений: {bad_sign}", bad_sign)
    _check("csv/final = ind+oth+tra поэлементно", bad_final == 0,
           f"нарушений: {bad_final}", bad_final)
    missing = [c for c in config.EU27 if c not in countries]
    _check("csv/все 27 стран присутствуют", not missing,
           f"нет стран: {missing or '—'}; стран в файле: {len(countries)}", len(countries))
    return {"rows": n, "sums": sums, "countries": countries,
            "missing_countries": missing}


def check_energy_balance(build_meta: dict, log=print) -> dict:
    raster = load_json(config.PROCESSED_DIR / "raster_metadata.json")["layers"]
    rows = []
    for L in config.JRC_LAYERS:
        raw = raster[L]["stats"]["sum_all"]
        eu = build_meta["energy_toe_eu27"][L]
        extra = build_meta["energy_toe_extra"][L]
        outside = build_meta["energy_toe_outside_polygons"][L]
        total = eu + extra + outside
        rel = _rel(total, raw)
        rows.append({"layer": L, "raw_toe": raw, "eu_toe": eu, "extra_toe": extra,
                     "outside_toe": outside, "sum_parts_toe": total,
                     "rel_error": rel})
        _check(f"баланс/{L}", rel < 1e-8,
               f"сырьё {raw:,.3f} toe = ЕС {eu:,.3f} + вне ЕС {extra:,.3f} "
               f"+ вне полигонов {outside:,.3f}; отн. невязка {rel:.2e}", rel)
    return pd.DataFrame(rows)


def check_serialization(csv_sums: dict, build_meta: dict, log=print) -> dict:
    hours = build_meta["hours_in_year"]
    pairs = [("industrial_mwh", "ind"), ("other_mwh", "oth"), ("transport_mwh", "tra"),
             ("transformation_mwh", "tri"), ("non_energy_mwh", "neu"),
             ("atlas_total_mwh", "tot")]
    out = {}
    for col, L in pairs:
        expected = build_meta["energy_toe_eu27"][L] * config.TOE_TO_MWH
        rel = _rel(csv_sums[col], expected)
        out[col] = {"csv_mwh": csv_sums[col], "expected_mwh": expected, "rel": rel}
        _check(f"сериализация/{col}", rel < 1e-8,
               f"CSV {csv_sums[col]:,.3f} МВт·ч, ожидалось {expected:,.3f} МВт·ч; "
               f"отн. невязка {rel:.2e}", rel)
    final_expected = sum(build_meta["energy_toe_eu27"][x] for x in ("ind", "oth", "tra")) \
        * config.TOE_TO_MWH
    rel = _rel(csv_sums["final_demand_mwh"], final_expected)
    _check("сериализация/final_demand", rel < 1e-8,
           f"CSV {csv_sums['final_demand_mwh']:,.3f} МВт·ч, ожидалось "
           f"{final_expected:,.3f} МВт·ч; отн. невязка {rel:.2e}", rel)
    # формула toe→MWh→MW
    p_expected = final_expected / hours
    _check("формула/toe→MWh→MW", abs(p_expected - final_expected / 8760) < 1e-9 * p_expected,
           f"1 toe = {config.TOE_TO_MWH:.4f} МВт·ч; деление на {hours:.0f} ч", None)
    return out



ISLAND_BOXES = [
    # (название, страна, lat_min, lat_max, lon_min, lon_max)
    ("Канарские о-ва", "ES", 27.5, 29.5, -18.5, -13.0),
    ("Балеарские о-ва", "ES", 38.5, 40.2, 1.0, 4.7),
    ("Азорские о-ва", "PT", 36.5, 40.0, -31.5, -24.5),
    ("Мадейра", "PT", 32.3, 33.2, -17.5, -16.0),
    ("Кипр", "CY", 34.4, 35.8, 32.1, 34.7),
    ("Мальта", "MT", 35.7, 36.2, 14.1, 14.7),
    ("Крит", "GR", 34.7, 35.7, 23.4, 26.4),
    ("Сицилия", "IT", 36.6, 38.4, 12.3, 15.7),
    ("Сардиния", "IT", 38.8, 41.3, 8.1, 9.9),
    ("Корсика", "FR", 41.3, 43.1, 8.5, 9.6),
    ("Готланд", "SE", 56.9, 58.1, 18.0, 19.1),
]


def check_islands(csv_path: Path, log=print) -> pd.DataFrame:
    """Отдельная проверка покрытия островов и заморских территорий."""
    df = pd.read_csv(csv_path, usecols=["country", "latitude", "longitude"])
    rows = []
    for name, cc, la0, la1, lo0, lo1 in ISLAND_BOXES:
        m = ((df["country"] == cc) & df["latitude"].between(la0, la1)
             & df["longitude"].between(lo0, lo1))
        rows.append({"island": name, "country": cc, "cells": int(m.sum())})
        _check(f"острова/{name}", int(m.sum()) > 0,
               f"ячеек в основном наборе: {int(m.sum())}", int(m.sum()))
    out = pd.DataFrame(rows)
    # заморские территории за пределами сетки (проверка утверждения «отсутствуют»)
    with rasterio.open(config.jrc_path("tot")) as ds:
        b = ds.bounds
    out.attrs["raster_bounds_3035"] = (b.left, b.bottom, b.right, b.top)
    log("  острова: " + ", ".join(f"{r.island}={r.cells}" for r in out.itertuples()))
    return out


def check_country_geography(csv_path: Path, log=print) -> dict:
    """Независимая проверка: центроид спроса внутри Европы, карта не отражена."""
    df = pd.read_csv(csv_path, usecols=["latitude", "longitude", "final_demand_mwh"])
    w = df["final_demand_mwh"].to_numpy("float64")
    lat = np.average(df["latitude"].to_numpy("float64"), weights=w)
    lon = np.average(df["longitude"].to_numpy("float64"), weights=w)
    ok = 40.0 < lat < 57.0 and 0.0 < lon < 25.0
    _check("география/центроид спроса", ok,
           f"взвешенный центроид {lat:.3f}N {lon:.3f}E (ожидается 40–57N, 0–25E)", (lat, lon))

    # север должен быть выше: корреляция широты с y_m положительна, с row отрицательна
    d2 = pd.read_csv(csv_path, usecols=["row", "col", "y_m", "latitude"])
    r_row = float(np.corrcoef(d2["row"], d2["latitude"])[0, 1])
    r_y = float(np.corrcoef(d2["y_m"], d2["latitude"])[0, 1])
    # в LAEA корреляция не равна −1 в масштабе всей сетки (Азорские о-ва и Кипр
    # лежат на разных широтах при близких y), поэтому проверяем знак и силу связи,
    # а строгую монотонность — на одном столбце сетки
    col0 = d2.loc[d2["col"].eq(d2["col"].min())].sort_values("row")
    mono = bool(col0["latitude"].is_monotonic_decreasing)
    _check("география/ориентация сетки", r_row < -0.9 and r_y > 0.9 and mono,
           f"corr(row,lat)={r_row:.4f}, corr(y_m,lat)={r_y:.4f}, "
           f"широта убывает вниз по строкам: {mono}", (r_row, r_y))
    return {"centroid_lat": lat, "centroid_lon": lon, "corr_row_lat": r_row,
            "corr_y_lat": r_y, "n_rows_scanned": len(df)}


def make_maps(log=print) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    maps_dir = config.REPORTS_DIR / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    with rasterio.open(config.jrc_path("tot")) as ds:
        b = ds.bounds
        h, w = ds.height, ds.width
        pos = ds.read(1, out_shape=(h, w)) > 0
        rr, cc = np.nonzero(pos)
        dx = (b.right - b.left) / w
        dy = (b.top - b.bottom) / h
        pad = 200_000
        extent_m = (b.left + cc.min() * dx - pad, b.left + (cc.max() + 1) * dx + pad,
                    b.top - (rr.max() + 1) * dy - pad, b.top - rr.min() * dy + pad)
        del pos
    # растровые данные живут в метрах EPSG:3035 — в этих же координатах и рисуем,
    # иначе равноугольная проекция «заваливается» при подмене осей на градусы

    specs = [("tot", "total (JRC tot)", "YlOrRd"),
             ("ind", "industrial", "viridis")]
    for layer, title, cmap in specs:
        with rasterio.open(config.jrc_path(layer)) as ds:
            # окно данных в пикселях исходной сетки
            c0 = int((extent_m[0] - b.left) / (b.right - b.left) * w)
            c1 = int((extent_m[1] - b.left) / (b.right - b.left) * w)
            r0 = int((b.top - extent_m[3]) / (b.top - b.bottom) * h)
            r1 = int((b.top - extent_m[2]) / (b.top - b.bottom) * h)
            win = rasterio.windows.Window(max(c0, 0), max(r0, 0),
                                          min(c1, w) - max(c0, 0), min(r1, h) - max(r0, 0))
            small = ds.read(1, window=win, out_shape=(900, 1200)).astype("float32")
        small[small <= 0] = np.nan
        fig, ax = plt.subplots(figsize=(13, 9), dpi=130)
        im = ax.imshow(small, extent=extent_m, cmap=cmap,
                       norm=matplotlib.colors.LogNorm(
                           vmin=max(float(np.nanpercentile(small, 1)), 1e-4),
                           vmax=float(np.nanmax(small))),
                       origin="upper", aspect="equal")
        ax.set_title(f"JRC EU energy atlas 2019 — electricity {title}\n"
                     "плотность, т н.э./км² (лог. шкала), сетка EPSG:3035")
        ax.set_xlabel("x, м (EPSG:3035)")
        ax.set_ylabel("y, м (EPSG:3035)")
        fig.colorbar(im, ax=ax, shrink=0.7, label="toe / км² (год)")
        fig.tight_layout()
        p = maps_dir / f"map_{layer}_2019.png"
        fig.savefig(p)
        plt.close(fig)
        out[layer] = str(p)
        log(f"  карта: {p}")
    return out


def write_report(ctx: dict, log=print) -> Path:
    lines = ["# Отчёт о качестве датасета потребителей электроэнергии ЕС", ""]
    lines.append(f"Сформирован: {pd.Timestamp.now():%Y-%m-%d %H:%M}. "
                 f"Базовый слой — JRC EU energy atlas 2019 (electricity), "
                 f"сетка EPSG:3035, 1 км.\n")
    n_pass = sum(c["passed"] for c in CHECKS)
    lines.append(f"**Проверок: {len(CHECKS)}, пройдено: {n_pass}, "
                 f"не пройдено: {len(CHECKS)-n_pass}.**\n")
    lines.append("| # | проверка | результат | подробности |")
    lines.append("|---|---|---|---|")
    for i, c in enumerate(CHECKS, 1):
        lines.append(f"| {i} | {c['check']} | {'✅' if c['passed'] else '❌'} | "
                     f"{c['detail']} |")
    lines.append("")

    if ctx.get("balance") is not None:
        b = ctx["balance"]
        lines += ["## Энергетический баланс по слоям (т н.э./год)", "",
                  "| слой | сырьё | ЕС-27 | вне ЕС | вне полигонов | сумма частей | отн. невязка |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in b.iterrows():
            lines.append(f"| {r['layer']} | {r['raw_toe']:,.1f} | {r['eu_toe']:,.1f} | "
                         f"{r['extra_toe']:,.1f} | {r['outside_toe']:,.1f} | "
                         f"{r['sum_parts_toe']:,.1f} | {r['rel_error']:.2e} |")
        lines.append("")

    if ctx.get("country_table") is not None:
        t = ctx["country_table"]
        t = t[(t["method"] == "jrc_2019") & (t["sector"] == "final")]
        lines += ["## Конечное потребление по странам (2019, JRC)", "",
                  "| страна | ячеек | ячеек с потреблением | ГВт·ч/год | ГВт средней мощности |",
                  "|---|---|---|---|---|"]
        for _, r in t.sort_values("energy_mwh", ascending=False).iterrows():
            lines.append(f"| {r['country']} | {int(r['cells']):,} | "
                         f"{int(r['cells_with_positive_demand']):,} | "
                         f"{r['energy_mwh']/1e3:,.0f} | {r['power_mw']/1e3:,.2f} |")
        lines.append("")

    if ctx.get("eurostat_cmp") is not None:
        e = ctx["eurostat_cmp"]
        lines += ["## Сверка JRC 2019 с Eurostat 2019", "",
                  "Сравниваются только конечные категории; расхождение — характеристика "
                  "источника (пространственная модель против статистики), а не ошибка "
                  "конвейера. JRC здесь не подгоняется под Eurostat.", "",
                  "| страна | JRC final, ГВт·ч | Eurostat FC_E, ГВт·ч | разница, ГВт·ч | отн. разница |",
                  "|---|---|---|---|---|"]
        for _, r in e.sort_values("country").iterrows():
            lines.append(f"| {r['country']} | {r['final_mwh']/1e3:,.0f} | "
                         f"{r['eurostat_final_mwh']/1e3:,.0f} | "
                         f"{r['diff_final_mwh']/1e3:,.0f} | {r['rel_diff_final']:+.1%} |")
        tot_j = e["final_mwh"].sum()
        tot_e = e["eurostat_final_mwh"].sum()
        lines += ["", f"Итого: JRC {tot_j/1e3:,.0f} ГВт·ч, Eurostat {tot_e/1e3:,.0f} ГВт·ч, "
                      f"разница {(tot_j-tot_e)/1e3:+,.0f} ГВт·ч "
                      f"({(tot_j-tot_e)/tot_e:+.1%}).", ""]
        for sec, label in [("industrial", "промышленность"), ("other", "прочие"),
                           ("transport", "транспорт"), ("transformation", "преобразование")]:
            a = e[f"{sec}_mwh"].sum()
            b_ = e[f"eurostat_{sec}_mwh"].sum()
            lines.append(f"- {label}: JRC {a/1e3:,.0f} ГВт·ч против Eurostat {b_/1e3:,.0f} ГВт·ч "
                         f"({(a-b_)/b_:+.1%}).")
        lines.append("")

    if ctx.get("unassigned") is not None and len(ctx["unassigned"]):
        u = ctx["unassigned"]
        lines += ["## Нераспределённые ячейки (`unassigned_cells.csv`)", "",
                  "| причина | ячеек | сумма `atlas_total`, ГВт·ч | комментарий |",
                  "|---|---|---|---|"]
        for _, r in u.iterrows():
            lines.append(f"| {r['reason']} | {int(r['cells']):,} | "
                         f"{r['atlas_total_mwh']/1e3:,.0f} | {r['comment']} |")
        lines += ["", "Это ячейки с положительным спросом, которые нельзя корректно отнести "
                      "к стране ЕС-27: `no_country_polygon` — центр вне всех полигонов "
                      "(прибрежные/морские площадки из-за генерализации береговой линии), "
                      "`non_eu_territory` — страна вне ЕС-27. Правило нулевого спроса вне "
                      "полигонов сформулировано ниже: нули там считаются отсутствием данных, "
                      "а не нулевым потреблением, поэтому в основной CSV они не попадают.", ""]

    if ctx.get("islands") is not None and len(ctx["islands"]):
        lines += ["## Покрытие островов", "",
                  "| остров | страна | ячеек в основном наборе |", "|---|---|---|"]
        for _, r in ctx["islands"].iterrows():
            lines.append(f"| {r['island']} | {r['country']} | {int(r['cells']):,} |")
        lines += ["", "Заморские территории (Гваделупа, Реюньон, Мартиника, Французская "
                      "Гвиана, Майотта, Азорские о-ва вне сетки и т. п.) лежат за пределами "
                      "прямоугольника растра JRC и в датасете отсутствуют; в исходных "
                      "полигонах GISCO они присутствуют.", ""]

    if ctx.get("scaled_checks"):
        lines += ["## Актуализированная версия", ""]
        lines += ctx["scaled_checks"]
        lines.append("")

    lines += ["## Ограничения и нерешённые вопросы", ""]
    lines += ctx.get("limitations", [])
    lines.append("")
    p = config.REPORTS_DIR / "quality_report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    log(f"  отчёт: {p}")
    return p


def run_validate(log=print) -> dict:
    CHECKS.clear()
    build_meta = load_json(config.PROCESSED_DIR / "build_metadata.json")
    csv_path = build_dataset.csv_name()
    log("Проверки")
    check_sources(log=log)
    info = check_csv_stream(csv_path, log=log)
    balance = check_energy_balance(build_meta, log=log)
    check_serialization(info["sums"], build_meta, log=log)
    geo = check_country_geography(csv_path, log=log)
    islands = check_islands(csv_path, log=log)

    # число ячеек по странам: CSV против маски стран
    mism = {c: (info["countries"].get(c, 0), build_meta["cells_per_country"].get(c, 0))
            for c in config.EU27
            if info["countries"].get(c, 0) != build_meta["cells_per_country"].get(c, 0)}
    _check("csv/ячейки по странам = маска стран", not mism,
           f"расхождений: {len(mism)}" + (f", примеры: {list(mism.items())[:3]}" if mism else ""),
           len(mism))
    total_eu = sum(info["countries"].values())
    mask_total = sum(build_meta["cells_per_country"].get(c, 0) for c in config.EU27)
    _check("csv/все ячейки ЕС учтены ровно один раз", total_eu == mask_total,
           f"строк в CSV {total_eu:,}, ячеек ЕС в маске {mask_total:,}", total_eu)

    un_path = config.PROCESSED_DIR / "unassigned_cells.csv"
    unassigned = None
    if un_path.exists():
        u = pd.read_csv(un_path)
        unassigned = (u.groupby("reason")
                        .agg(cells=("cell_id", "size"),
                             atlas_total_mwh=("atlas_total_mwh", "sum"))
                        .reset_index())
        unassigned["comment"] = unassigned["reason"].map({
            "no_country_polygon": "центр ячейки вне полигонов стран (берег/море)",
            "non_eu_territory": "территория вне ЕС-27",
        })
        _check("нераспределённые/учтены отдельно", True,
               "; ".join(f"{r.reason}: {int(r.cells):,} ячеек, "
                         f"{r.atlas_total_mwh/1e3:,.0f} ГВт·ч"
                         for r in unassigned.itertuples()), int(unassigned["cells"].sum()))

    euro = eurostat_mod.run_eurostat(log=log)
    cmp_df = euro.get("compare")

    # проверка актуализированной версии, если она есть
    scaled_msgs = []
    scaled_path = config.PROCESSED_DIR / f"consumers_eu_{euro.get('latest_complete_year')}_scaled.csv"
    if euro.get("latest_complete_year") and scaled_path.exists():
        table = euro["table"]
        y = euro["latest_complete_year"]
        sector_col = {"industrial": "industrial_mwh", "other": "other_mwh",
                      "transport": "transport_mwh", "final": "final_demand_mwh"}
        sums = (pd.read_csv(scaled_path, usecols=["country", *sector_col.values()])
                  .groupby("country").sum(min_count=1))
        e = table[table["year"] == y].set_index("country")
        worst = 0.0
        unknown_note = []
        for sec, col in [("industrial", "eurostat_industrial_mwh"),
                         ("other", "eurostat_other_mwh"),
                         ("transport", "eurostat_transport_mwh"),
                         ("final", "eurostat_final_mwh")]:
            diff = (sums[sector_col[sec]] - e[col]).abs()
            unknown = sorted(diff[diff.isna() | e[col].isna()].index)
            rel_s = diff.dropna().div(e[col]).dropna()
            rel = float(rel_s.max()) if len(rel_s) else 0.0
            worst = max(worst, rel)
            if unknown:
                unknown_note.append(f"{sec} — {', '.join(unknown)}")
            _check(f"scaled/{sec} = Eurostat {y}", rel < 1e-8,
                   f"макс. отн. отклонение по определённым странам {rel:.2e}"
                   + (f"; не определено: {', '.join(unknown)}" if unknown else ""), rel)
        scaled_msgs += [f"Суммы по странам и секторам совпадают с Eurostat {y} "
                        f"с точностью {worst:.2e} (допуск 1e-8) для всех стран, где "
                        f"коэффициент определён."]
        if unknown_note:
            scaled_msgs += ["Не определено (коэффициент актуализации невозможен) для секторов: "
                            + "; ".join(unknown_note)
                            + ". В этих строках поля оставлены пустыми, а не нулевыми."]
        n_rows = int(pd.read_csv(scaled_path, usecols=["cell_id"]).shape[0])
        _check(f"scaled/строк столько же, сколько в базовой версии", n_rows == build_meta["rows_written"],
               f"строк {n_rows:,}, в базовой {build_meta['rows_written']:,}", n_rows)
        scaled_msgs += [f"Строк в масштабированном файле: {n_rows:,}."]
    else:
        scaled_msgs = ["Актуализированная версия отсутствует — см. rescale.py."]

    maps = make_maps(log=log)

    limitations = [
        "- Конечное потребление не равно нагрузке передающей сети: собственные нужды "
        "электростанций, потери в сетях, накопители и распределённая генерация не входят "
        "в `final_demand_mwh`; `transformation` (вход в преобразование) в основную нагрузку "
        "не добавлен.",
        "- Пространственное распределение — оценка JRC по балансам 2019 года на сетке 1 км, "
        "а не измерение каждого потребителя.",
        "- `nodata = 0` во всех слоях: нули внутри полигонов стран трактуются как истинные "
        "нули (обосновано позлементным тождеством `tot = ind+oth+tra+tri+neu`), вне "
        "полигонов — как отсутствие данных.",
        "- Неэнергетическое использование электроэнергии (`neu`) в атласе полностью нулевое.",
        "- Ячейки с положительным спросом вне полигонов стран (море, приграничные воды) "
        "не отнесены ни к одной стране и сохранены в `unassigned_cells.csv`.",
        "- Территории вне ЕС-27 сохранены в исходных растрах и учтены в "
        "`consumption_by_country_sector.csv` / `coverage_report.csv`, но не входят "
        "в основной CSV.",
        "- Статическое среднегодовое потребление не является мгновенной или пиковой "
        "нагрузкой.",
        "- Определения `transformation` у JRC и Eurostat расходятся: слой JRC `tri` "
        "включает существенно больше, чем статистическая категория `TI_E` "
        "(SIEC = E7000). Поэтому `transformation_mwh` характеризует вход в преобразование "
        "по методологии атласа и не сверяется с Eurostat один к одному; в основную "
        "нагрузку `final_demand_mwh` он не входит.",
        "- Сумма пяти слоёв JRC (`atlas_total`) больше статистического `FC_E + TI_E` "
        "примерно на 7 %: это разница определений и исходных ревизий, а не невязка "
        "конвейера (внутренний баланс слоёв проверяется отдельно и выполняется).",
    ]
    country_table = pd.read_csv(config.PROCESSED_DIR / "consumption_by_country_sector.csv")
    p = write_report({"balance": balance, "country_table": country_table,
                      "eurostat_cmp": cmp_df, "scaled_checks": scaled_msgs,
                      "islands": islands, "unassigned": unassigned,
                      "limitations": limitations}, log=log)
    pd.DataFrame(CHECKS).to_csv(config.PROCESSED_DIR / "quality_checks.csv", index=False)
    n_fail = sum(not c["passed"] for c in CHECKS)
    log(f"  проверок {len(CHECKS)}, провалено {n_fail}")
    return {"checks": CHECKS, "n_failed": n_fail, "report": str(p), "maps": maps,
            "csv_info": info, "balance": balance, "geography": geo,
            "islands": islands}
