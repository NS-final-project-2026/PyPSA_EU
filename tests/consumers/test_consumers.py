"""Тесты конвейера потребителей на синтетических данных (никогда не попадают в реестр)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pyproj
import pytest
import rasterio
from affine import Affine
from rasterio.features import rasterize
from shapely.geometry import box

from consumers import config
from consumers.build_dataset import _status, COLUMNS
from consumers.eurostat import scaling_factors


TRANSFORM = Affine(1000.0, 0.0, 4_000_000.0, 0.0, -1000.0, 3_000_000.0)
SHAPE = (10, 12)


def center_xy(transform: Affine, row: int, col: int) -> tuple[float, float]:
    return rasterio.transform.xy(transform, row, col, offset="center")


def test_center_coordinates_and_roundtrip():
    x, y = center_xy(TRANSFORM, 3, 5)
    assert x == pytest.approx(TRANSFORM.c + 5.5 * TRANSFORM.a)
    assert y == pytest.approx(TRANSFORM.f + 3.5 * TRANSFORM.e)
    col = int(np.floor((x - TRANSFORM.c) / TRANSFORM.a))
    row = int(np.floor((y - TRANSFORM.f) / TRANSFORM.e))
    assert (row, col) == (3, 5)
    # углы и центры не путаются: центр смещён на полпикселя
    x0, y0 = rasterio.transform.xy(TRANSFORM, 3, 5, offset="ul")
    assert x - x0 == pytest.approx(500.0) and y0 - y == pytest.approx(500.0)


def test_wgs84_conversion_is_sane():
    tr = pyproj.Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    # Берлин в LAEA
    t2 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = t2.transform(13.405, 52.52)
    lon, lat = tr.transform(x, y)
    assert lon == pytest.approx(13.405, abs=1e-6)
    assert lat == pytest.approx(52.52, abs=1e-6)


def test_toe_mwh_mw_conversion():
    toe = np.array([0.0, 1e-4, 1.0, 1234.5])
    mwh = toe * config.TOE_TO_MWH
    assert config.TOE_TO_MWH == pytest.approx(11.63, abs=1e-9)
    assert mwh[2] == pytest.approx(11.63)
    hours = config.hours_in_year(2019)
    assert hours == 8760 and config.hours_in_year(2024) == 8784
    assert (mwh / hours)[3] == pytest.approx(1234.5 * 11.63 / 8760)


def test_nodata_versus_zero():
    """NoData — отсутствие сведений; 0 в валидной ячейке — нулевое потребление."""
    a = np.array([[0.0, 5.0], [np.nan, 2.0]])
    nodata = 0.0
    declared_missing = a == nodata
    true_missing = np.isnan(a)
    assert declared_missing[0, 0] and not declared_missing[0, 1]
    assert true_missing[1, 0]
    # сумма считается только по валидным значениям, NaN не превращается в 0 молча
    assert np.nansum(a) == 7.0
    assert np.isfinite(a[~true_missing]).all()


def test_sector_sum_and_status():
    ind = np.array([1.0, 0.0, 0.0, 2.0])
    oth = np.array([0.5, 0.0, 0.0, 1.0])
    tra = np.array([0.2, 0.0, 0.0, 0.5])
    tri = np.array([0.3, 0.0, 1.0, 0.0])
    final = ind + oth + tra
    any_pos = (ind + oth + tra + tri) > 0
    st = _status(final, tri, any_pos)
    assert final[0] == pytest.approx(1.7)
    assert st[0] == "complete"
    assert st[1] == "zero_demand"
    assert st[2] == "transformation_only"
    # final не включает tri и neu
    assert final[2] == 0.0


def test_country_rasterization():
    """Принадлежность по центру ячейки; потребление не делится между странами."""
    # строки 1..8, столбцы 1..8: рамка остаётся вне полигонов
    a = box(4_001_000, 2_991_000, 4_005_000, 2_999_000)     # западная половина
    b = box(4_005_000, 2_991_000, 4_009_000, 2_999_000)     # восточная половина
    arr = rasterize([(a, 1), (b, 2)], out_shape=SHAPE, transform=TRANSFORM,
                    fill=0, all_touched=False, dtype="uint16")
    assert set(np.unique(arr)) == {0, 1, 2}
    # внешняя рамка вне полигонов
    assert (arr[0, :] == 0).all() and (arr[-1, :] == 0).all()
    assert (arr[:, 0] == 0).all() and (arr[:, 9:] == 0).all()
    # полигоны занимают ровно строки 1..7 и столбцы 1..8
    assert ((arr[1:9, 1:9] == 1) | (arr[1:9, 1:9] == 2)).all()
    assert (arr[9:, :] == 0).all()
    # граница проходит ровно между столбцами 4 и 5
    assert (arr[5, 3] == 1) and (arr[5, 6] == 2)
    counts = np.bincount(arr.ravel(), minlength=3)
    assert counts[1] > 0 and counts[2] > 0


def test_energy_conservation_under_scaling():
    jrc = pd.DataFrame({"country": ["DE"] * 3, "year": 2019, "method": "jrc_2019",
                        "sector": ["industrial", "other", "transport"],
                        "energy_mwh": [100.0, 300.0, 50.0]})
    eu = pd.DataFrame({"country": ["DE"], "year": 2024,
                       "eurostat_industrial_mwh": [150.0],
                       "eurostat_other_mwh": [450.0],
                       "eurostat_transport_mwh": [75.0],
                       "eurostat_final_mwh": [675.0],
                       "eurostat_transformation_mwh": [0.0],
                       "eurostat_total_mwh": [675.0]})
    fac = scaling_factors(eu, jrc, 2024)
    alpha = fac.set_index(["country", "sector"])["alpha"]
    cell = np.array([25.0, 75.0, 0.0])   # ind, oth, tra для одной ячейки
    scaled = cell * np.array([alpha[("DE", "industrial")],
                              alpha[("DE", "other")],
                              alpha[("DE", "transport")]])
    # страна целиком: сумма ячеек масштабируется в коэффициент раз, значит
    # национальная сумма равна Eurostat, а сумма по ячейкам сохраняется
    assert alpha[("DE", "industrial")] == pytest.approx(1.5)
    assert alpha[("DE", "other")] == pytest.approx(1.5)
    assert scaled.sum() == pytest.approx(150.0)
    assert scaled.sum() / cell.sum() == pytest.approx(1.5)


def test_scaling_zero_denominator():
    jrc = pd.DataFrame({"country": ["FR"] * 3, "year": 2019, "method": "jrc_2019",
                        "sector": ["industrial", "other", "transport"],
                        "energy_mwh": [0.0, 10.0, 10.0]})
    eu = pd.DataFrame({"country": ["FR"], "year": 2024,
                       "eurostat_industrial_mwh": [5.0],
                       "eurostat_other_mwh": [0.0],
                       "eurostat_transport_mwh": [np.nan],
                       "eurostat_final_mwh": [5.0],
                       "eurostat_transformation_mwh": [0.0],
                       "eurostat_total_mwh": [5.0]})
    fac = scaling_factors(eu, jrc, 2024).set_index("sector")
    assert fac.loc["industrial", "status"] == "jrc_zero_eurostat_nonzero"
    assert np.isnan(fac.loc["industrial", "alpha"])
    assert fac.loc["other", "status"] == "eurostat_zero"
    assert fac.loc["other", "alpha"] == 0.0
    assert fac.loc["transport", "status"] == "no_eurostat"


def test_csv_serialization_preserves_sums():
    df = pd.DataFrame({
        "cell_id": ["jrc2019:0:0", "jrc2019:0:1", "jrc2019:1:0"],
        "industrial_mwh": [1.2345678901234e-05, 0.0, 7.5e5],
        "final_demand_mw": [1.409780e-09, 0.0, 85.616438],
        "latitude": [52.1234567, 52.1234567, 52.1145833],
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.12g")
    buf.seek(0)
    back = pd.read_csv(buf)
    assert back["latitude"].iloc[0] == pytest.approx(52.1234567, abs=1e-9)
    for col in ("industrial_mwh", "final_demand_mw"):
        assert back[col].sum() == pytest.approx(df[col].sum(), rel=1e-8)
    assert COLUMNS[:4] == ["cell_id", "row", "col", "country"]
