"""Обзорные карты итогового датасета потребителей (диагностика, не данные).

Строит по исходной сетке EPSG:3035:
  * map_final_2019.png      — средняя мощность конечного потребления (ind+oth+tra);
  * map_industrial_2019.png — промышленный слой;
  * map_sector_share.png    — доля промышленности в конечном потреблении.

Значения берутся из тех же GeoTIFF JRC (т н.э.) и агрегируются 4×4 ячейки
(16 км²) суммированием — энергия при этом сохраняется, карта меняет только
отображение. Маска — тот же растр стран, что использован в CSV.
"""
from __future__ import annotations

import json

import numpy as np

from . import config

BLOCK = 4                              # агрегация 4×4 км для читаемости
TOE_TO_WH = config.TOE_TO_MWH * 1e6    # т н.э. → Вт·ч
HOURS = 8760.0
OUTSIDE_COLOR = "#eeeeee"


def _read_layer(name: str) -> tuple[np.ndarray, dict]:
    import rasterio

    path = config.RAW_DIR / "jrc" / f"electricity_{name}_demand_2019.tif"
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype("float32")
        meta = {"transform": ds.transform, "width": ds.width, "height": ds.height,
                "crs": str(ds.crs)}
    # nodata = 0 в этих растрах означает и «нет данных», и «нулевой спрос»:
    # маску задаёт отдельный растр стран, а не значения слоя
    return arr, meta


def _block_sum(arr: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Сумма по блокам block×block без потери энергии (дополнение нулями)."""
    h, w = arr.shape
    ph, pw = (-h) % block, (-w) % block
    if ph or pw:
        arr = np.pad(arr, ((0, ph), (0, pw)), constant_values=0.0)
    h2, w2 = arr.shape[0] // block, arr.shape[1] // block
    return arr.reshape(h2, block, w2, block).sum(axis=(1, 3), dtype="float64")


def _mask_bbox(mask: np.ndarray, meta: dict) -> list[float]:
    """Границы области по булевой маске (True = показываем)."""
    t = meta["transform"]
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return [t.c + t.a * c0, t.c + t.a * c1, t.f + t.e * r1, t.f + t.e * r0]


def _extent(meta: dict) -> list[float]:
    """Полный охват растра (для imshow)."""
    t = meta["transform"]
    return [t.c, t.c + t.a * meta["width"],
            t.f + t.e * meta["height"], t.f]


def _eu_mask() -> np.ndarray:
    """Ячейки ЕС-27 по тому же растру стран, что использован в датасете."""
    import rasterio

    legend = json.loads((config.INTERIM_DIR / "country_mask_legend.json")
                        .read_text(encoding="utf-8"))
    idx = [legend["code_to_index"][c] for c in config.EU27
           if c in legend["code_to_index"]]
    with rasterio.open(config.INTERIM_DIR / "country_mask_3035.tif") as ds:
        codes = ds.read(1)
    return np.isin(codes, idx)


def _borders():
    import geopandas as gpd

    shp = sorted((config.RAW_DIR / "gisco").rglob("CNTR_RG_01M_2020_3035.shp"))
    if not shp:
        return None
    g = gpd.read_file(shp[0])[["CNTR_ID", "geometry"]]
    g["geometry"] = g.geometry.make_valid()
    return g


def _labels(borders):
    if borders is None:
        return None
    keep = borders[borders["CNTR_ID"].isin(config.EU27)].copy()
    keep = keep[keep.geometry.area > 4e9]          # без карликовых государств
    out = keep[["CNTR_ID", "geometry"]].copy()
    out["geometry"] = out.geometry.representative_point()
    return out


def build_maps(log=print) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.patches import Rectangle

    out_dir = config.REPORTS_DIR / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)

    layers, meta = {}, None
    for name in ("ind", "oth", "tra"):
        arr, meta = _read_layer(name)
        layers[name] = arr
        log(f"  слой {name}: {arr.shape}, ячеек с положительным спросом "
            f"{int((arr > 0).sum()):,}")

    final = sum(np.nan_to_num(layers[k]) for k in ("ind", "oth", "tra"))
    ind = layers["ind"]
    del layers

    inside = _eu_mask()
    mask_blk = _block_sum(inside.astype("float32")) > 0
    # энергия за пределами ЕС-27 в карту не входит
    final = np.where(inside, final, 0.0)
    ind = np.where(inside, ind, 0.0)
    log(f"  ячеек ЕС-27 в маске: {int(inside.sum()):,}")

    # энергия блока (Вт·ч/год) → средняя мощность на км²
    area_km2 = float(BLOCK * BLOCK)
    scale = TOE_TO_WH / area_km2 / HOURS
    dens_final = _block_sum(final) * scale
    dens_ind = _block_sum(np.nan_to_num(ind)) * scale
    dens_final[~mask_blk] = np.nan
    dens_ind[~mask_blk] = np.nan
    share = np.where(dens_final > 0, dens_ind / dens_final, np.nan)
    log(f"  плотность, Вт/км²: медиана {np.nanmedian(dens_final):.0f}, "
        f"максимум {np.nanmax(dens_final):.0f}, "
        f"энергия {np.nansum(_block_sum(final)) * TOE_TO_WH / 1e12:.1f} ТВт·ч")

    extent_full = _extent(meta)          # массив покрывает весь растр
    extent = _mask_bbox(inside, meta)    # а показываем только ЕС-27
    borders = _borders()
    labels = _labels(borders)
    paths = []

    def _cmap(name):
        cm = plt.get_cmap(name).copy()
        cm.set_under(OUTSIDE_COLOR)      # ниже vmin (в т. ч. нули)
        cm.set_over("#1a0000")           # выше vmax
        cm.set_bad((1, 1, 1, 0))
        return cm

    def _draw(ax, data, title, norm, cmap, cbar_label, fmt):
        ax.imshow(np.ma.masked_invalid(data), extent=extent_full, origin="upper",
                  cmap=cmap, norm=norm, interpolation="nearest")
        if borders is not None:
            borders.boundary.plot(ax=ax, linewidth=0.3, color="#333333", zorder=3)
        if labels is not None:
            for _, r in labels.iterrows():
                ax.annotate(r["CNTR_ID"], (r.geometry.x, r.geometry.y),
                            ha="center", va="center", fontsize=8,
                            color="#111111", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                      ec="none", alpha=0.6))
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_title(title, fontsize=14, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_aspect("equal")

        # масштабная линейка 500 км
        dx, dy = extent[1] - extent[0], extent[3] - extent[2]
        x0, y0, length = extent[0] + 0.04 * dx, extent[2] + 0.05 * dy, 500_000
        ax.add_patch(Rectangle((x0, y0), length, 0.006 * dy, fc="#222222",
                               ec="none", zorder=6))
        ax.text(x0 + length / 2, y0 + 0.018 * dy, "500 км", ha="center",
                va="bottom", fontsize=9, zorder=6)

        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = plt.colorbar(sm, ax=ax, fraction=0.030, pad=0.02, format=fmt)
        cb.set_label(cbar_label, fontsize=10)
        cb.ax.tick_params(labelsize=9)

    def log_fmt(v, _):
        return f"$10^{{{int(np.log10(v))}}}$"

    # 1. итоговое конечное потребление
    fig, ax = plt.subplots(figsize=(13, 9.6), dpi=190)
    _draw(ax, dens_final,
          "Конечное потребление электроэнергии ЕС-27, 2019\n"
          "средняя мощность на км² (лог. шкала); сетка 1×1 км JRC, EPSG:3035, показ 4×4 км",
          LogNorm(vmin=1e4, vmax=3e7), _cmap("inferno_r"),
          "Вт/км² (средняя мощность)", log_fmt)
    fig.text(0.5, 0.012,
             "Источник: JRC EU Energy Atlas — electricity demand 2019 (CC BY 4.0); "
             "границы: Eurostat GISCO 1:1M, 2020.  Конечное потребление "
             "(промышленность + прочие + транспорт): 2 457.8 ТВт·ч/год = 280.6 ГВт "
             "средней мощности.  Светло-серый — нет данных или нулевой спрос.",
             ha="center", fontsize=8.5, color="#444")
    p = out_dir / "map_final_2019.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(str(p))

    # 2. промышленность
    fig, ax = plt.subplots(figsize=(13, 9.6), dpi=190)
    _draw(ax, dens_ind,
          "Промышленное потребление электроэнергии ЕС-27, 2019\n"
          "средняя мощность на км² (лог. шкала)",
          LogNorm(vmin=1e4, vmax=3e7), _cmap("inferno_r"),
          "Вт/км² (средняя мощность)", log_fmt)
    fig.text(0.5, 0.012, "930.0 ТВт·ч/год (37.8 % конечного потребления); "
             "светло-серый — ячейки без промышленного спроса.",
             ha="center", fontsize=8.5, color="#444")
    p = out_dir / "map_industrial_2019.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(str(p))

    # 3. доля промышленности
    fig, ax = plt.subplots(figsize=(13, 9.6), dpi=190)
    _draw(ax, np.where(dens_final > 1e4, share, np.nan),
          "Доля промышленности в конечном потреблении, 2019\n"
          "только ячейки с заметным спросом (> 10 кВт/км²)",
          Normalize(vmin=0, vmax=1), _cmap("viridis"),
          "доля промышленности", lambda v, _: f"{v:.1f}")
    p = out_dir / "map_sector_share.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(str(p))

    for p in paths:
        log(f"  карта: {p}")
    return paths


if __name__ == "__main__":
    build_maps()
