"""Общие компоненты адаптеров: контракт результата, справочники, утилиты."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..utils import norm_name

# Итоговые колонки нормализованных исходных записей
RECORD_COLUMNS = [
    "source_record_id", "source_id", "source_family", "source_version",
    "entity_level", "parent_record_id", "parent_key",
    "name_original", "name_norm", "country_src", "country", "region",
    "lat", "lon", "location_accuracy_src", "location_method",
    "capacity_mw_src", "capacity_value_original", "capacity_unit_original",
    "capacity_basis_src", "capacity_note",
    "fuel_src", "fuel_type", "technology", "is_storage", "is_hybrid",
    "status_src", "status", "status_date", "status_evidence", "status_confidence",
    "commissioning_year", "retirement_year",
    "generation_mwh", "generation_year", "generation_basis",
    "owner", "ref_url", "notes", "quality_flags", "cross_ids",
]

EU_ISO = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR",
    "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK",
    "SI", "ES", "SE",
}
NEIGHBOURS = {"GB", "CH", "NO", "RS", "BA", "MK", "AL", "ME", "XK", "TR", "UA",
              "MD", "BY", "RU", "IS", "LI", "GI", "FO", "AD", "MC", "SM", "VA"}


@dataclass
class Result:
    """Результат адаптера одного файла."""

    source_id: str
    frame: pd.DataFrame
    profile: dict[str, Any] = field(default_factory=dict)
    schema_map: list[dict[str, str]] = field(default_factory=list)
    exceptions: pd.DataFrame | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Поиск колонок по кандидатам (схемы источников не совпадают)
# --------------------------------------------------------------------------- #
def _norm_col(c) -> str:
    return re.sub(r"\s+", " ", str(c).strip().lower())


def find_column(columns, keys: list[str]) -> str | None:
    """Находит колонку: точное совпадение -> начало -> вхождение."""
    norm = {_norm_col(c): c for c in columns}
    for key in keys:
        if key in norm:
            return norm[key]
    for key in keys:
        for nc, orig in norm.items():
            if nc.startswith(key):
                return orig
    for key in keys:
        for nc, orig in norm.items():
            if key in nc:
                return orig
    return None


# --------------------------------------------------------------------------- #
# Страны
# --------------------------------------------------------------------------- #
COUNTRY_ALIASES = {
    "germany": "DE", "deutschland": "DE", "france": "FR", "italy": "IT",
    "italia": "IT", "spain": "ES", "españa": "ES", "espana": "ES",
    "portugal": "PT", "netherlands": "NL", "nederland": "NL",
    "belgium": "BE", "belgique": "BE", "belgie": "BE", "luxembourg": "LU",
    "austria": "AT", "osterreich": "AT", "österreich": "AT",
    "denmark": "DK", "danmark": "DK", "sweden": "SE", "sverige": "SE",
    "finland": "FI", "suomi": "FI", "poland": "PL", "polska": "PL",
    "czechia": "CZ", "czech republic": "CZ", "czech rep.": "CZ",
    "slovakia": "SK", "slovensko": "SK", "hungary": "HU", "magyarorszag": "HU",
    "slovenia": "SI", "slovenija": "SI", "croatia": "HR", "hrvatska": "HR",
    "romania": "RO", "românia": "RO", "bulgaria": "BG", "greece": "GR",
    "hellas": "GR", "estonia": "EE", "latvia": "LV", "lithuania": "LT",
    "ireland": "IE", "eire": "IE", "malta": "MT", "cyprus": "CY",
    "united kingdom": "GB", "uk": "GB", "great britain": "GB",
    "switzerland": "CH", "schweiz": "CH", "suisse": "CH", "norway": "NO",
    "serbia": "RS", "bosnia and herzegovina": "BA", "bosnia": "BA",
    "north macedonia": "MK", "macedonia": "MK", "albania": "AL",
    "montenegro": "ME", "kosovo": "XK", "turkey": "TR", "türkiye": "TR",
    "ukraine": "UA", "moldova": "MD", "iceland": "IS", "liechtenstein": "LI",
    "gibraltar": "GI", "morocco": "MA", "tunisia": "TN", "algeria": "DZ",
}

NON_EU_CODES_EXTRA = {"XK", "GB", "CH", "NO", "RS", "BA", "MK", "AL", "ME",
                      "TR", "UA", "MD", "BY", "RU", "IS", "LI", "GI", "MA",
                      "TN", "DZ", "EG", "IL", "JO", "SY", "LB", "GE", "AM"}


def norm_country(value) -> str:
    """ISO2 из произвольного значения; '' если не распознано."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    s = str(value).strip()
    if not s:
        return ""
    up = s.upper()
    if len(up) == 2 and up.isalpha() and up not in {"EU", "NA", "XX"}:
        return {"UK": "GB", "EL": "GR"}.get(up, up)
    key = norm_name(s)
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]
    # «Germany (DE)» и подобное
    m = re.search(r"\(([A-Z]{2})\)", s)
    if m:
        return m.group(1)
    return ""


# --------------------------------------------------------------------------- #
# Топливо и технологии
# --------------------------------------------------------------------------- #
FUEL_RULES: list[tuple[str, str]] = [
    (r"nuclear|uranium|атом|kernkraft|kernenergie|nuklear", "nuclear"),
    (r"lignite|brown coal|braunkohle|лигнит|бур", "lignite"),
    (r"hard coal|coal|steinkohle|anthracite|bituminous|уголь", "coal"),
    (r"natural gas|lng|gas\b|erdgas|газ", "gas"),
    (r"\boil\b|diesel|heavy fuel|hfo|residual fuel|petroleum|нефт|мазут|öl", "oil"),
    (r"pumped storage|pump storage|psp|psh|pumpspeicher|гаэс|гидроаккум", "hydro"),
    (r"hydro|water|wasserkraft|гидро|гэс", "hydro"),
    (r"offshore wind|wind offshore|windpark auf see", "wind"),
    (r"wind|ветро|ветер", "wind"),
    (r"solar|photovoltai|\bpv\b|солнеч|фотоэлект", "solar"),
    (r"biogas|biomethane|биогаз", "biogas"),
    (r"biomass|bioenergy|wood|biowaste|биомасс|дров", "biomass"),
    (r"waste|municipal solid waste|msw|refuse|мусор|отход", "waste"),
    (r"geothermal|геотерм", "geothermal"),
    (r"tidal|wave|marine|осмотич|прилив", "marine"),
    (r"battery|batteries|storage|li-ion|накопит|аккумул|speicher", "other"),
    (r"mixed|multi|hybrid|смешан", "mixed"),
]

TECH_RULES: list[tuple[str, str]] = [
    (r"pumped storage|pumpspeicher|psp|psh", "pumped_storage"),
    (r"run[- ]of[- ]river|laufwasser|руслов", "run_of_river"),
    (r"reservoir|speichersee|talsperre|водохранилищ", "reservoir"),
    (r"ccgt|combined cycle|gu[d]?|комбинированн", "CCGT"),
    (r"ocgt|open cycle|gt\b|газовая турбина", "OCGT"),
    (r"\bice\b|internal combustion|reciprocat|двигател", "ICE"),
    (r"steam turbine|dampfturbine|паровая", "steam_turbine"),
    (r"supercritical|\busc\b|ultra-supercritical", "USC"),
    (r"\bigcc\b", "IGCC"),
    (r"\bcfb\b|fluidized", "CFB"),
    (r"offshore|auf see|оффшор|морск", "offshore"),
    (r"onshore|on shore|на суше", "onshore"),
    (r"\bcsp\b|concentrat|solar thermal|солнечно-концентр", "CSP"),
    (r"\bpv\b|photovoltai|фотоэлект", "PV"),
    (r"binary|бинарен", "binary"),
    (r"flash|геотермальн", "flash"),
    (r"tidal|прилив", "tidal"),
    (r"wave|волнов", "wave"),
    (r"incineration|verbrennung|сжиган", "incineration"),
]


def map_unique(series: pd.Series, func) -> pd.Series:
    """Применяет функцию только к уникальным значениям (быстро на миллионах строк)."""
    uniq = pd.unique(series.astype(str))
    mapping = {v: func(v) for v in uniq}
    return series.astype(str).map(mapping)


def norm_fuel(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    s = norm_name(value)
    if not s:
        return "unknown"
    for pattern, fuel in FUEL_RULES:
        if re.search(pattern, s):
            return fuel
    return "other"


def norm_technology(value, fuel: str | None = None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return technology_default(fuel)
    s = norm_name(value)
    if not s:
        return technology_default(fuel)
    for pattern, tech in TECH_RULES:
        if re.search(pattern, s):
            return tech
    return technology_default(fuel)


def technology_default(fuel: str | None) -> str:
    return {
        "wind": "unspecified", "solar": "unspecified", "hydro": "unspecified",
        "gas": "unspecified", "coal": "unspecified", "lignite": "unspecified",
        "oil": "unspecified", "nuclear": "unspecified", "biomass": "unspecified",
        "biogas": "unspecified", "waste": "unspecified",
        "geothermal": "unspecified", "marine": "unspecified",
    }.get(fuel or "", "unspecified")


# --------------------------------------------------------------------------- #
# Статусы
# --------------------------------------------------------------------------- #
STATUS_RULES: list[tuple[str, str]] = [
    (r"partially operat|partly operat|teils in betrieb|partially operation|operating \(partially\)", "partially_operating"),
    (r"^operating$|^operational$|^in operation$|^in betrieb$|^operation$|^betrieb$|^active$|^operating \(commercial\)$|^operational \(in operation\)$", "operating"),
    (r"^pre-construction$|^pre construction$", "planned"),
    (r"under construction|im bau|строит|^construction$|^construc", "construction"),
    (r"^planned$|^announced$|^proposed$|^shelved$|^shelved.*|geplant|in planung|план|^permitted$", "planned"),
    (r"^cancelled|^canceled|^cancelled\.|^abandoned$", "cancelled"),
    (r"^retired$|^closed$|^decommission|stillgelegt|выведен|^shutdown$|^shut down$|^permanently shut down$", "retired"),
    (r"^mothballed$|^standby$|^reserve|reservevorhaltung|kaltreserve|^idle$", "standby"),
    (r"temporarily|vorübergehend|outage|out of service|временно|^deactivated$|^retrofitting$", "temporarily_out_of_service"),
    (r"^no longer coal$|^converted$|^repowered$", "operating"),
]


def norm_status(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    s = norm_name(value)
    if not s:
        return "unknown"
    for pattern, status in STATUS_RULES:
        if re.search(pattern, s):
            return status
    return "unknown"


# --------------------------------------------------------------------------- #
# Служебное
# --------------------------------------------------------------------------- #
def make_ids(df: pd.DataFrame, source_id: str, own_id_col: str | None) -> pd.Series:
    """Устойчивый source_record_id.

    Если в источнике есть собственный идентификатор — используем его,
    иначе sha1 от ключевых полей (имя/координаты/мощность/страна).
    """
    import hashlib

    if own_id_col and own_id_col in df.columns:
        own = df[own_id_col].astype(str).str.strip()
        ok = own.notna() & (own != "") & (own.str.lower() != "nan")
        base = own.where(ok)
    else:
        base = pd.Series([None] * len(df), index=df.index)

    key_cols = [c for c in ("name_original", "lat", "lon", "capacity_mw_src", "country") if c in df.columns]
    if key_cols:
        parts = [df[c].astype("string").fillna("") for c in key_cols]
        fallback = parts[0]
        for p in parts[1:]:
            fallback = fallback + "|" + p
    else:
        fallback = pd.Series([""] * len(df), index=df.index)
    hashed = fallback.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:16])
    ids = base.where(base.notna(), hashed)
    return (source_id + ":" + ids.astype(str)).str.slice(0, 120)


def finalize(df: pd.DataFrame, source: dict, entity_level: str,
             exceptions: pd.DataFrame | None = None,
             profile_extra: dict | None = None,
             own_id_col: str | None = None,
             schema_map: list[dict] | None = None) -> Result:
    df = df.copy()
    n_raw = len(df)
    df["source_id"] = source["source_id"]
    df["source_family"] = source["source_family"]
    df["source_version"] = source["version"]
    df["entity_level"] = entity_level

    for col in ("name_original", "country_src", "region", "location_accuracy_src",
                "location_method", "capacity_note", "fuel_src", "status_src",
                "status_date", "status_evidence", "owner", "ref_url", "notes",
                "capacity_value_original", "capacity_unit_original",
                "capacity_basis_src", "generation_basis", "name_norm",
                "parent_record_id", "cross_ids", "status_confidence", "parent_key"):
        if col not in df.columns:
            df[col] = ""

    if "name_norm" in df.columns and not df["name_norm"].astype(str).str.len().gt(0).any():
        df["name_norm"] = map_unique(df["name_original"], norm_name)
    else:
        df["name_norm"] = df["name_norm"].fillna("")
        empty = df["name_norm"].astype(str).str.len() == 0
        df.loc[empty, "name_norm"] = map_unique(df.loc[empty, "name_original"], norm_name)

    if "country" not in df.columns:
        df["country"] = map_unique(df["country_src"], norm_country)
    df["country"] = df["country"].fillna("").replace("nan", "")

    for col in ("lat", "lon", "capacity_mw_src", "generation_mwh"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    for col in ("commissioning_year", "retirement_year", "generation_year"):
        if col not in df.columns:
            df[col] = pd.NA
    df["is_storage"] = df.get("is_storage", False).fillna(False).astype(bool)
    df["is_hybrid"] = df.get("is_hybrid", False).fillna(False).astype(bool)

    df["lat"] = df["lat"].where(df["lat"].between(-90, 90))
    df["lon"] = df["lon"].where(df["lon"].between(-180, 180))
    zero = (df["lat"] == 0) & (df["lon"] == 0)
    df.loc[zero, ["lat", "lon"]] = np.nan
    df["capacity_mw_src"] = df["capacity_mw_src"].where(df["capacity_mw_src"] >= 0)

    df["source_record_id"] = make_ids(df, source["source_id"], own_id_col)
    dup = df["source_record_id"].duplicated()
    if dup.any():
        # сохраняем уникальность, добавляя суффикс
        df.loc[dup, "source_record_id"] = (
            df.loc[dup, "source_record_id"] + "#" + df.loc[dup].groupby("source_record_id").cumcount().astype(str)
        )

    df = df[RECORD_COLUMNS]

    profile = {
        "source_id": source["source_id"],
        "rows_raw": n_raw,
        "rows_normalized": len(df),
        "rows_with_coords": int((df["lat"].notna() & df["lon"].notna()).sum()),
        "rows_with_capacity": int(df["capacity_mw_src"].notna().sum()),
        "rows_with_name": int((df["name_original"].astype(str).str.len() > 0).sum()),
        "countries": ";".join(sorted({c for c in df["country"] if c})),
        "n_countries": int(df["country"].replace("", np.nan).nunique()),
        "statuses": ";".join(sorted(df["status"].unique())),
        "fuel_types": ";".join(sorted(df["fuel_type"].unique())) if "fuel_type" in df else "",
        "capacity_min_mw": float(df["capacity_mw_src"].min()) if df["capacity_mw_src"].notna().any() else None,
        "capacity_median_mw": float(df["capacity_mw_src"].median()) if df["capacity_mw_src"].notna().any() else None,
        "capacity_max_mw": float(df["capacity_mw_src"].max()) if df["capacity_mw_src"].notna().any() else None,
        "lat_min": float(df["lat"].min()) if df["lat"].notna().any() else None,
        "lat_max": float(df["lat"].max()) if df["lat"].notna().any() else None,
        "lon_min": float(df["lon"].min()) if df["lon"].notna().any() else None,
        "lon_max": float(df["lon"].max()) if df["lon"].notna().any() else None,
        "exceptions": 0 if exceptions is None else len(exceptions),
        **(profile_extra or {}),
    }
    return Result(
        source_id=source["source_id"],
        frame=df,
        profile=profile,
        schema_map=schema_map or [],
        exceptions=exceptions,
    )
