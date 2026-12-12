"""Process the JRC consumer CSV; plotting belongs in the notebook.

Energy is summed before calculating power density or sector shares. A map pixel
has a nominal area of resolution_km**2, including pixels near the coastline.
Only numpy, pandas and the Python standard library are required.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd


SECTORS = (
    "industrial", "other", "transport", "transformation", "non_energy",
    "final_demand", "atlas_total",
)
FINAL_SECTORS = ("industrial", "other", "transport")
ENERGY_COLUMNS = [f"{sector}_mwh" for sector in SECTORS]
REQUIRED_COLUMNS = ["country", "year", "x_m", "y_m", *ENERGY_COLUMNS]
CACHE_VERSION = 1
GISCO_ROOT = "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson"
BOUNDARIES_URL = f"{GISCO_ROOT}/CNTR_RG_20M_2020_3035.geojson"
LABELS_URL = f"{GISCO_ROOT}/CNTR_LB_2020_3035.geojson"


@dataclass
class ConsumptionData:
    """Annual energy per map pixel and per country, always in MWh.

    cells has integer grid_x/grid_y, source_cells and the seven energy columns.
    country_energy has a country index, source_cells and the energy columns.
    source_cells counts original 1 km cells, including zero-demand cells.
    """

    cells: pd.DataFrame
    country_energy: pd.DataFrame
    year: int
    resolution_km: int
    source_rows: int
    from_cache: bool = False

    @property
    def hours_in_year(self) -> int:
        return 8784 if calendar.isleap(self.year) else 8760


@dataclass
class RasterData:
    """A north-up raster in EPSG:3035; missing pixels are NaN.

    extent is (left, right, bottom, top), in metres, for imshow(origin='upper').
    """

    values: np.ndarray
    extent: tuple[float, float, float, float]


def _check_sector(sector: str) -> str:
    if sector not in SECTORS:
        raise ValueError(f"Unknown sector {sector!r}. Choose from {SECTORS}.")
    return f"{sector}_mwh"


def _validate_chunk(chunk: pd.DataFrame) -> None:
    if chunk[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Missing coordinates, country, year or energy values in the CSV.")
    numbers = chunk[["x_m", "y_m", *ENERGY_COLUMNS]].to_numpy()
    if not np.isfinite(numbers).all():
        raise ValueError("Coordinates and energy must be finite numbers.")
    if (chunk[ENERGY_COLUMNS].to_numpy() < 0).any():
        raise ValueError("Energy values must be non-negative.")
    final = chunk[[f"{s}_mwh" for s in FINAL_SECTORS]].sum(axis=1)
    if not np.allclose(final, chunk["final_demand_mwh"], rtol=1e-6, atol=1e-8):
        raise ValueError("final_demand_mwh must equal industrial + other + transport.")


def _save_cache(path: Path, data: ConsumptionData) -> None:
    arrays = {f"cell_{c}": data.cells[c].to_numpy() for c in data.cells}
    arrays.update({f"country_{c}": data.country_energy[c].to_numpy()
                   for c in data.country_energy})
    arrays["country_codes"] = data.country_energy.index.to_numpy(dtype="U2")
    arrays["metadata"] = np.array(json.dumps({
        "year": data.year, "resolution_km": data.resolution_km,
        "source_rows": data.source_rows,
    }))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write atomically: an interrupted run must not leave a valid-looking cache.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_cache(path: Path) -> ConsumptionData:
    with np.load(path, allow_pickle=False) as saved:
        cells = pd.DataFrame({k[5:]: saved[k] for k in saved.files
                              if k.startswith("cell_")})
        countries = pd.DataFrame({k[8:]: saved[k] for k in saved.files
                                  if k.startswith("country_") and k != "country_codes"},
                                 index=saved["country_codes"])
        countries.index.name = "country"
        metadata = json.loads(str(saved["metadata"]))
    return ConsumptionData(cells, countries, **metadata, from_cache=True)


def prepare_consumers(
    csv_path: str | Path,
    *,
    resolution_km: int = 4,
    chunksize: int = 200_000,
    countries: list[str] | tuple[str, ...] | str | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> ConsumptionData:
    """Read only needed columns, in chunks, and prepare reusable plot data.

    resolution_km=1 retains the original spatial resolution. Larger integer
    resolutions sum energy into square pixels aligned to EPSG:3035 multiples
    of resolution_km*1000 metres. No sampling of the CSV is performed.

    Country totals always use all selected source cells, before spatial
    aggregation or any display threshold. cache_dir=None disables disk caching.
    The cache key includes input path, size, mtime, resolution and country filter.
    """
    if isinstance(resolution_km, bool) or not isinstance(resolution_km, int) or resolution_km < 1:
        raise ValueError("resolution_km must be a positive integer.")
    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize < 1:
        raise ValueError("chunksize must be a positive integer.")
    path = Path(csv_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Consumer CSV not found: {path}")
    with path.open("rb") as f:
        if f.read(100).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(
                "The CSV is a Git LFS pointer. Run from the repository root: "
                'git lfs pull --include="Data/consumers/consumers_eu_2019.csv" origin'
            )
    if isinstance(countries, str):
        countries = [countries]
    selected = None if countries is None else sorted({c.upper() for c in countries})
    if selected == []:
        raise ValueError("The country filter is empty.")

    cache_path = None
    if cache_dir is not None:
        stat = path.stat()
        key = json.dumps([CACHE_VERSION, str(path), stat.st_size, stat.st_mtime_ns,
                          resolution_km, selected], sort_keys=True)
        digest = hashlib.sha256(key.encode()).hexdigest()[:20]
        cache_path = Path(cache_dir) / f"consumers_{digest}.npz"
        if cache_path.is_file() and not force:
            return _load_cache(cache_path)

    grid_parts, country_parts = [], []
    source_rows = 0
    years = set()
    step_m = resolution_km * 1000
    dtypes = {"country": str, "year": "int16", "x_m": "float64", "y_m": "float64"}
    dtypes.update({column: "float64" for column in ENERGY_COLUMNS})
    with pd.read_csv(path, usecols=REQUIRED_COLUMNS, dtype=dtypes,
                     chunksize=chunksize) as reader:
        for chunk in reader:
            if selected is not None:
                chunk = chunk.loc[chunk["country"].isin(selected)].copy()
            if chunk.empty:
                continue
            _validate_chunk(chunk)
            years.update(int(y) for y in chunk["year"].unique())
            if len(years) > 1:
                raise ValueError("Process one year at a time; the CSV contains multiple years.")
            source_rows += len(chunk)
            # A new frame avoids ambiguous mutation of chunks under Copy-on-Write.
            chunk = chunk.assign(
                grid_x=np.floor(chunk["x_m"] / step_m).astype("int32"),
                grid_y=np.floor(chunk["y_m"] / step_m).astype("int32"),
            )

            grouped = chunk.groupby(["grid_x", "grid_y"], sort=False)
            pixels = grouped[ENERGY_COLUMNS].sum()
            pixels["source_cells"] = grouped.size()
            grid_parts.append(pixels)

            grouped = chunk.groupby("country", sort=False)
            national = grouped[ENERGY_COLUMNS].sum()
            national["source_cells"] = grouped.size()
            country_parts.append(national)

    if source_rows == 0:
        raise ValueError("No rows match the requested countries, or the CSV is empty.")
    cells = pd.concat(grid_parts).groupby(level=[0, 1], sort=True).sum().reset_index()
    country_energy = pd.concat(country_parts).groupby(level=0, sort=True).sum()
    if selected is not None and set(selected) - set(country_energy.index):
        missing = sorted(set(selected) - set(country_energy.index))
        raise ValueError(f"Countries not found in the CSV: {missing}")
    data = ConsumptionData(cells, country_energy, years.pop(), resolution_km, source_rows)
    if cache_path is not None:
        _save_cache(cache_path, data)
    return data


def _raster(data: ConsumptionData, values: np.ndarray) -> RasterData:
    x = data.cells["grid_x"].to_numpy()
    y = data.cells["grid_y"].to_numpy()
    xmin, xmax, ymin, ymax = int(x.min()), int(x.max()), int(y.min()), int(y.max())
    raster = np.full((ymax - ymin + 1, xmax - xmin + 1), np.nan)
    raster[ymax - y, x - xmin] = values
    step = data.resolution_km * 1000
    return RasterData(raster, (xmin * step, (xmax + 1) * step,
                               ymin * step, (ymax + 1) * step))


def power_density(data: ConsumptionData, sector: str, *, unit: str = "MW") -> RasterData:
    """Average power / nominal pixel area, in MW/km² or W/km².

    Zero-demand pixels remain zero; pixels absent from the source remain NaN.
    At 4 km resolution the area is 16 km², even at a partially covered coast.
    """
    column = _check_sector(sector)
    if unit not in ("MW", "W"):
        raise ValueError("Power unit must be 'MW' or 'W'.")
    density = data.cells[column].to_numpy() / data.hours_in_year / data.resolution_km**2
    return _raster(data, density * (1e6 if unit == "W" else 1.0))


def sector_share(
    data: ConsumptionData, sector: str = "industrial", *,
    min_final_density_mw: float = 0.01,
) -> RasterData:
    """Sector energy / final-demand energy, after spatial aggregation.

    Keep pixels whose final-demand power density is strictly above the threshold
    in MW/km² (0.01 MW/km² = 10 kW/km²). Other pixels become NaN.
    Shares are defined only for the three final-demand sectors.
    """
    if sector not in FINAL_SECTORS:
        raise ValueError(f"A final-demand share requires one of {FINAL_SECTORS}.")
    if not np.isfinite(min_final_density_mw) or min_final_density_mw < 0:
        raise ValueError("The density threshold must be finite and non-negative.")
    final = data.cells["final_demand_mwh"].to_numpy()
    density = final / data.hours_in_year / data.resolution_km**2
    valid = (final > 0) & (density > min_final_density_mw)
    shares = np.full(len(final), np.nan)
    np.divide(data.cells[f"{sector}_mwh"].to_numpy(), final, out=shares, where=valid)
    return _raster(data, shares)


def country_totals(data: ConsumptionData, *, unit: str = "TWh") -> pd.DataFrame:
    """Annual energy for every sector; countries sorted by final demand."""
    factors = {"MWh": 1.0, "GWh": 1e3, "TWh": 1e6}
    if unit not in factors:
        raise ValueError("Energy unit must be 'MWh', 'GWh' or 'TWh'.")
    result = data.country_energy[ENERGY_COLUMNS].rename(
        columns={f"{s}_mwh": s for s in SECTORS}) / factors[unit]
    return result.sort_values("final_demand", ascending=False)


def country_shares(data: ConsumptionData) -> pd.DataFrame:
    """Final-demand sector shares, using all selected source cells."""
    energy = country_totals(data, unit="MWh")
    return energy[list(FINAL_SECTORS)].div(energy["final_demand"].replace(0, np.nan), axis=0)


def sector_totals(data: ConsumptionData, *, unit: str = "TWh") -> pd.Series:
    """Totals for the three final-demand sectors, without double-counting totals."""
    return country_totals(data, unit=unit)[list(FINAL_SECTORS)].sum()


def sector_summary(data: ConsumptionData) -> pd.DataFrame:
    """Annual energy (TWh) and fraction of final demand for each final sector."""
    energy = sector_totals(data)
    final = float(country_totals(data)["final_demand"].sum())
    return pd.DataFrame({"energy_twh": energy,
                         "share": energy / final if final > 0 else np.nan})


def density_histogram(
    data: ConsumptionData, sector: str, *, bins: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Counts and logarithmic edges for positive map-pixel densities in MW/km².

    Counts refer to pixels of the chosen resolution, not individual consumers.
    """
    column = _check_sector(sector)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    density = data.cells[column].to_numpy() / data.hours_in_year / data.resolution_km**2
    positive = density[density > 0]
    if len(positive) == 0:
        raise ValueError(f"No positive demand for {sector}.")
    low, high = float(positive.min()), float(positive.max())
    if low == high:
        low, high = low / 2, high * 2
    edges = np.geomspace(low, high, bins + 1)
    return np.histogram(positive, bins=edges)


def _download_geojson(url: str, path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    with urlopen(url, timeout=60) as response:
        content = response.read()
    document = json.loads(content)
    if document.get("type") != "FeatureCollection":
        raise ValueError(f"Expected a GeoJSON FeatureCollection from {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return document


def load_country_boundaries(cache_dir: str | Path) -> tuple[list[np.ndarray], dict]:
    """Download/cache GISCO 2020 boundaries and label points in EPSG:3035.

    Returns line segments for matplotlib LineCollection and country -> (x, y).
    First use needs Internet access; later runs use local GeoJSON files.
    Source: Eurostat/GISCO. See GISCO's download provisions for reuse conditions.
    """
    folder = Path(cache_dir)
    borders = _download_geojson(BOUNDARIES_URL, folder / "countries_2020_20m_3035.geojson")
    labels = _download_geojson(LABELS_URL, folder / "country_labels_2020_3035.geojson")
    segments = []
    for feature in borders["features"]:
        geometry = feature.get("geometry")
        if geometry is None:
            continue
        polygons = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                    else [geometry["coordinates"]])
        for polygon in polygons:
            for ring in polygon:
                segments.append(np.asarray(ring, dtype=float))
    points = {}
    for feature in labels["features"]:
        code = feature["properties"]["CNTR_ID"]
        geometry = feature.get("geometry")
        if geometry and geometry["type"] == "Point":
            points["GR" if code == "EL" else code] = tuple(geometry["coordinates"])
    return segments, points
