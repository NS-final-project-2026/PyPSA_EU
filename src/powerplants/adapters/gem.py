"""Адаптер трекеров Global Energy Monitor (GEM) и GeoNuclearData.

Все трекеры GEM имеют похожую, но не идентичную схему; колонки находятся
по списку кандидатов (регистронезависимо), а не по фиксированной позиции.
Тип топлива задаётся трекером (файлом) и уточняется колонкой Fuel, если она есть.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger, norm_name
from .base import finalize, find_column, norm_fuel, norm_status, norm_technology

log = get_logger("adapter.gem")

# Фильтрация листов: только основные данные
EXCLUDE_SHEETS = re.compile(
    r"about|below threshold|distributed|sub-threshold|subthreshold|definitions|readme|notes|"
    r"column key|key|legend|cover|contents|source",
    re.IGNORECASE,
)
MAIN_SHEET_ORDER = ["data", "units", "plant", "projects"]

TRACKER_FUEL = {
    "GCPT": "coal",
    "GWPT": "wind",
    "GSPT": "solar",
    "GBPT": "biomass",
    "GNPT": "nuclear",
    "GHPT": "hydro",
    "GGTPT": "geothermal",
    "GOGPT": None,      # gas/oil по колонке Fuel
    "GHR": "hydro",
}

COLUMN_CANDIDATES = {
    "name_plant": ["plant name", "project name", "plant", "name"],
    "name_unit": ["unit name", "phase name"],
    "country": ["country/area", "country/area 1", "country", "country iso 3"],
    "capacity": ["capacity (mw)", "unit capacity (mw)", "capacity mw", "capacity"],
    "status": ["status"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon"],
    "loc_acc": ["location accuracy"],
    "start": ["start year", "start date", "commissioning year"],
    "retire": ["retired year", "retirement year", "retirement date"],
    "fuel": ["fuel", "fuel type", "coal type", "primary fuel"],
    "tech": ["combustion technology", "technology", "turbine/engine technology",
             "reactor type", "technology type", "installation type", "type"],
    "owner": ["owner", "owner(s)", "operator", "operator(s)"],
    "id_unit": ["gem unit id", "gem unit/phase id", "gem phase id"],
    "id_location": ["gem location id"],
    "url": ["wiki url"],
    "region": ["state/province", "subnational unit (province, state)", "region"],
    "date_researched": ["date last researched", "date last researched"],
}


def pick_sheet(xl: pd.ExcelFile) -> str:
    """Основной лист данных: сначала по имени, затем самый большой по размеру."""
    names = xl.sheet_names
    for want in MAIN_SHEET_ORDER:
        for n in names:
            if n.strip().lower() == want:
                return n
    candidates = [n for n in names if not EXCLUDE_SHEETS.search(n)]
    if not candidates:
        return names[0]
    # выбираем лист по содержанию шапки (без тяжёлой загрузки книги)
    best, best_score = candidates[-1], -1
    for n in candidates:
        try:
            head = pd.read_excel(xl, sheet_name=n, header=None, nrows=12)
        except Exception:  # noqa: BLE001
            continue
        text = " ".join(str(v).lower() for v in head.to_numpy().ravel() if pd.notna(v))
        score = sum(k in text for k in ("capacity", "status", "latitude", "country"))
        if score > best_score:
            best, best_score = n, score
    return best


LOC_ACC_MAP = [
    (r"^exact$|^exact location$", "exact"),
    (r"^(approx|approximate)", "approximate"),
    (r"^(country|subnational|region|province|state)", "area_only"),
]


def map_location_accuracy(value) -> str:
    s = norm_name(value)
    if not s:
        return "unknown"
    for pat, cls in LOC_ACC_MAP:
        if re.search(pat, s):
            return cls
    return "approximate" if "km" in s else "unknown"


def _tracker_key(path: Path) -> str:
    m = re.search(r"(GCPT|GWPT|GSPT|GBPT|GNPT|GHPT|GGTPT|GOGPT|GHR)", path.name)
    return m.group(1) if m else ""


def _read_tracker(path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = pick_sheet(xl)
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    log.info("%s: лист '%s', %d строк", path.name, sheet, len(df))
    return df


def adapt_gem(path: str | Path, cfg: dict, source_id: str) -> object:
    path = Path(path)
    src = SOURCES_BY_ID[source_id]
    tracker = _tracker_key(path)
    df = _read_tracker(path)
    cols = df.columns

    col = {k: find_column(cols, v) for k, v in COLUMN_CANDIDATES.items()}
    tracker_fuel = TRACKER_FUEL.get(tracker)

    name_plant = df[col["name_plant"]] if col["name_plant"] else pd.Series("", index=df.index)
    name_unit = df[col["name_unit"]] if col["name_unit"] else pd.Series("", index=df.index)
    name_unit = name_unit.astype(str).replace({"nan": "", "<NA>": ""})
    # «Единица» GEM: если имя блока не совпадает с именем станции — добавляем номер
    name_combined = [
        p if not u or norm_name(str(u)) in norm_name(str(p)) else f"{p} — {u}"
        for p, u in zip(name_plant.astype(str), name_unit)
    ]

    out = pd.DataFrame(index=df.index)
    out["name_original"] = [str(x).strip() for x in name_combined]
    out["country_src"] = df[col["country"]] if col["country"] else ""

    cap_col = col["capacity"]
    cap = pd.to_numeric(df[cap_col], errors="coerce") if cap_col else np.nan
    if tracker == "GNPT" and "Reference Net Capacity (MW)" in df.columns:
        cap = pd.to_numeric(df["Reference Net Capacity (MW)"], errors="coerce").fillna(cap)
    out["capacity_mw_src"] = cap
    out["capacity_value_original"] = df[cap_col].astype(str) if cap_col else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = ""

    fuel_col = col["fuel"]
    if tracker_fuel:
        fuel = pd.Series(tracker_fuel, index=df.index)
        if fuel_col and tracker == "GBPT":      # биогазовые/биомассовые блоки
            mapped = df[fuel_col].map(norm_fuel)
            fuel = np.where(mapped.isin(["biogas", "biomass", "waste"]), mapped, fuel)
            fuel = pd.Series(fuel, index=df.index)
        if tracker == "GHPT":
            tech_col = col["tech"]
            tech_vals = df[tech_col].astype(str) if tech_col else pd.Series("", index=df.index)
            fuel = np.where(tech_vals.str.contains("Pumped", case=False, na=False), "hydro", fuel)
            fuel = pd.Series(fuel, index=df.index)
    elif fuel_col:
        fuel = df[fuel_col].map(norm_fuel)
        fuel = fuel.where(fuel.isin(["gas", "oil"]), "gas")
    else:
        fuel = pd.Series("unknown", index=df.index)
    out["fuel_src"] = df[fuel_col].astype(str) if fuel_col else tracker_fuel or ""
    out["fuel_type"] = fuel

    tech_col = col["tech"]
    out["technology"] = [
        norm_technology(df[tech_col].iat[i] if tech_col else None, f)
        for i, f in enumerate(out["fuel_type"])
    ]
    # UCG: уточнения
    out.loc[out["technology"].isin(["unspecified"]), "technology"] = "unspecified"
    pumped = (
        (df[tech_col].astype(str).str.contains("Pumped", case=False, na=False) if tech_col
         else pd.Series(False, index=df.index))
        | (df.get("Associated Storage", pd.Series("", index=df.index))
           .astype(str).str.contains("Pumped", case=False, na=False))
    )
    out["is_storage"] = pumped | (out["technology"] == "pumped_storage")
    out["is_hybrid"] = False

    out["lat"] = pd.to_numeric(df[col["lat"]], errors="coerce") if col["lat"] else np.nan
    out["lon"] = pd.to_numeric(df[col["lon"]], errors="coerce") if col["lon"] else np.nan
    out["location_accuracy_src"] = (
        df[col["loc_acc"]].map(map_location_accuracy) if col["loc_acc"] else "unknown"
    )
    out["location_method"] = "точка источника (GEM)"

    out["status_src"] = df[col["status"]].astype(str) if col["status"] else ""
    out["status"] = out["status_src"].map(norm_status)
    out["status_date"] = (
        df[col["date_researched"]].astype(str) if col["date_researched"]
        else str(src["reference_date"])
    )
    out["status_confidence"] = "high"
    out["status_evidence"] = f"GEM {src['dataset_name']} ({src['version']})"

    out["commissioning_year"] = (
        pd.to_numeric(df[col["start"]], errors="coerce").astype("Int64")
        if col["start"] else pd.NA
    )
    out["retirement_year"] = (
        pd.to_numeric(df[col["retire"]], errors="coerce").astype("Int64")
        if col["retire"] else pd.NA
    )
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = df[col["owner"]].astype(str) if col["owner"] else ""
    out["region"] = df[col["region"]].astype(str) if col["region"] else ""

    ids = []
    for i in range(len(df)):
        parts = []
        for key in ("id_unit", "id_location"):
            if col[key]:
                v = str(df[col[key]].iat[i]).strip()
                if v and v.lower() not in ("nan", "none", "<na>"):
                    parts.append(f"GEM:{v}")
        ids.append(";".join(parts))
    out["cross_ids"] = ids
    out["ref_url"] = df[col["url"]].astype(str) if col["url"] else ""
    out["notes"] = ""
    out["quality_flags"] = ""
    out.loc[out["lat"].isna(), "quality_flags"] = "no_coordinates"

    res = finalize(out, src, entity_level="unit",
                   own_id_col=col["id_unit"] or col["id_location"],
                   schema_map=[{"attribute": k, "source_column": str(v), "rule": "поиск колонки по кандидатам"}
                               for k, v in col.items() if v],
                   profile_extra={"tracker": tracker})
    return res


def adapt_gnd(path: str | Path, cfg: dict) -> object:
    """GeoNuclearData: reactors CSV (Name, Country, Latitude, Longitude, Capacity, Status...)."""
    src = SOURCES_BY_ID["geo_nuclear_data"]
    df = pd.read_csv(path)
    cols = df.columns
    col = {k: find_column(cols, v) for k, v in COLUMN_CANDIDATES.items()}
    name = find_column(cols, ["name"])
    out = pd.DataFrame(index=df.index)
    out["name_original"] = df[name].astype(str) if name else ""
    out["country_src"] = df["country"] if "country" in cols else ""
    cap_col = find_column(cols, ["capacity"])
    out["capacity_mw_src"] = pd.to_numeric(df[cap_col], errors="coerce") if cap_col else np.nan
    out["capacity_value_original"] = df[cap_col].astype(str) if cap_col else ""
    out["capacity_unit_original"] = "MW"
    out["capacity_basis_src"] = "electric_unspecified"
    out["capacity_note"] = ""
    out["fuel_src"] = "nuclear"
    out["fuel_type"] = "nuclear"
    out["technology"] = df["type"].map(lambda v: norm_technology(v, "nuclear")) if "type" in cols else "unspecified"
    out["is_storage"] = False
    out["is_hybrid"] = False
    lat_c = find_column(cols, ["latitude", "lat"])
    lon_c = find_column(cols, ["longitude", "lon", "lng"])
    out["lat"] = pd.to_numeric(df[lat_c], errors="coerce") if lat_c else np.nan
    out["lon"] = pd.to_numeric(df[lon_c], errors="coerce") if lon_c else np.nan
    out["location_accuracy_src"] = "exact"
    out["location_method"] = "точка источника (GeoNuclearData)"
    st = find_column(cols, ["status"])
    out["status_src"] = df[st].astype(str) if st else ""
    out["status"] = out["status_src"].map(norm_status)
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "low"
    out["status_evidence"] = "GeoNuclearData (community dataset)"
    y = find_column(cols, ["commissioning", "start", "first criticality"])
    out["commissioning_year"] = pd.to_numeric(df[y], errors="coerce").astype("Int64") if y else pd.NA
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
    return finalize(out, src, entity_level="unit", own_id_col=None)


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    name = Path(path).name.lower()
    if "nuclear_power_plants" in name or "geo_nuclear" in name:
        return adapt_gnd(path, cfg)
    # source_id определяется вызывающим кодом (normalize ставит его после)
    sid = cfg.get("_source_id") if isinstance(cfg, dict) else None
    if isinstance(sid, str) and ":" in sid:
        sid = sid.split(":", 1)[0]
    if sid is None:
        # определяем по имени файла
        m = re.search(r"gem_([a-z]+)", name)
        key = m.group(1).upper() if m else ""
        mapping = {
            "GCPT": "gem_gcpt_2026_07", "GWPT": "gem_gwpt_2026_02",
            "GSPT": "gem_gspt_2026_02", "GBPT": "gem_gbpt_v3",
            "GNPT": "gem_gnpt_2025_09", "GHPT": "gem_ghpt_2026_03",
            "GGTPT": "gem_ggtpt_2026_03", "GOGPT": "gem_gogpt_2026_01",
        }
        sid = mapping.get(key, "modelblocks_gem_archive_2026_06")
        if "modelblocks" in str(path).lower():
            sid = "modelblocks_gem_archive_2026_06"
    return adapt_gem(path, cfg, sid)
