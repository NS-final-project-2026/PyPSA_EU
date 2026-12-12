"""Адаптер Marktstammdatenregister (MaStR, ФРГ) — национальный реестр.

Архив содержит CSV по видам генерации (biomass, combustion, nuclear, hydro,
wind, solar, storage). Обработка потоковая (чанками) по двум причинам:
  1) миллионы установок (включая крышные СЭС);
  2) жёсткая память при чтении 2 ГБ архива.

Единица наблюдения в MaStR — генерирующая установка (Einheit). В реестр
попадают установки с Nettonennleistung >= national_registry.mastr_min_capacity_mw
(по умолчанию 0.1 МВт); более мелкие агрегируются в отчёт о пробеле покрытия,
а не превращаются в фиктивные станции.

Агрегация в станции выполняется по (топливо, технология, ячейка 0.01°,
нормализованное имя объекта без номера блока) — правило зафиксировано в
docs/powerplants/methodology.md.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..sources import SOURCES_BY_ID
from ..utils import get_logger, norm_name
from .base import finalize, norm_fuel, norm_technology

log = get_logger("adapter.mastr")

FILES = {
    "wind": "bnetza_mastr_wind_raw.csv",
    "solar": "bnetza_mastr_solar_raw.csv",
    "biomass": "bnetza_mastr_biomass_raw.csv",
    "hydro": "bnetza_mastr_hydro_raw.csv",
    "combustion": "bnetza_mastr_combustion_raw.csv",
    "nuclear": "bnetza_mastr_nuclear_raw.csv",
    "storage": "bnetza_mastr_storage_raw.csv",
}

# Экспорт MaStR различается по файлам: набор колонок берётся как объединение
CAPACITY_COLS = ["Nettonennleistung", "InstallierteLeistung", "Erzeugungsleistung",
                 "Bruttoleistung"]
USECOLS = [
    "EinheitMastrNummer", "LokationMastrNummer", "Kraftwerksnummer",
    "Name", "NameKraftwerk", "NameStromerzeugungseinheit", "NameKraftwerksblock",
    "NameWindpark", "Land", "Bundesland", "Landkreis", "Gemeinde", "Ort",
    "Postleitzahl", "Energietraeger", "Technologie", "ArtDerWasserkraftanlage",
    "Biomasseart", "Inbetriebnahmedatum", "DatumEndgueltigeStilllegung",
    "DatumBeginnVoruebergehendeStilllegung", "GeplantesInbetriebnahmedatum",
    "EinheitBetriebsstatus", "Laengengrad", "Breitengrad",
    "NutzbareSpeicherkapazitaet", "Anlagenbetreiber",
] + CAPACITY_COLS

DTYPES = {c: "string" for c in USECOLS if c not in
          ("Nettonennleistung", "Bruttoleistung", "Laengengrad", "Breitengrad",
           "NutzbareSpeicherkapazitaet")}

STATUS_MAP = {
    "in betrieb": "operating",
    "in planung": "planned",
    "endgültig stillgelegt": "retired",
    "endgueltig stillgelegt": "retired",
    "vorübergehend stillgelegt": "temporarily_out_of_service",
    "voruebergehend stillgelegt": "temporarily_out_of_service",
}

_GERMAN_COUNTRY = {"deutschland": "DE", "österreich": "AT", "oesterreich": "AT",
                   "schweiz": "CH", "luxemburg": "LU"}

_BLOCK_SUFFIX = re.compile(
    r"\b(block|bl\.?|bw|gt|dt|unit|maschine|kraftwerksblock|anlage)\s*[a-z0-9ivx/.,-]*\s*$",
    re.IGNORECASE,
)


def _clean_name(raw: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s or s.lower() in ("nan", "none", "<na>"):
        return ""
    return s


def _plant_key(name: str, country: str, fuel: str, tech: str, lat, lon) -> str:
    stem = _BLOCK_SUFFIX.sub("", name).strip() or name
    cell_lat = round(lat * 100) / 100 if pd.notna(lat) else "x"
    cell_lon = round(lon * 100) / 100 if pd.notna(lon) else "y"
    return f"{country}|{fuel}|{tech}|{stem}|{cell_lat}|{cell_lon}"


def _capacity_column(columns) -> str | None:
    for c in CAPACITY_COLS:
        if c in columns:
            return c
    return None


def _read_file(zf: zipfile.ZipFile, member: str, min_kw: float) -> pd.DataFrame:
    with zf.open(member) as fh:
        head = pd.read_csv(fh, nrows=0)
        cols = [c for c in head.columns if c in USECOLS]
        cap_col = _capacity_column(head.columns)
    if cap_col is None:
        return pd.DataFrame()
    with zf.open(member) as fh:
        chunks = []
        for chunk in pd.read_csv(fh, usecols=cols, dtype={c: "string" for c in cols},
                                 chunksize=400_000, low_memory=False, sep=","):
            num = pd.to_numeric(chunk[cap_col], errors="coerce")
            chunk = chunk.assign(_kw=num, _cap_col=cap_col)
            chunk = chunk[chunk["_kw"] >= min_kw]
            if len(chunk):
                chunks.append(chunk)
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def adapt(path: str | Path, cfg: dict | None = None):
    cfg = cfg or load_config()
    src = SOURCES_BY_ID["de_mastr_2026_08_16"]
    min_mw = float(cfg["national_registry"]["mastr_min_capacity_mw"])
    min_kw = min_mw * 1000.0

    plants: list[pd.DataFrame] = []
    units_all: list[pd.DataFrame] = []
    stats = {}

    with zipfile.ZipFile(path) as zf:
        names = {n.split("/")[-1]: n for n in zf.namelist()}
        log.info("MaStR: %d файлов в архиве", len(names))
        for fuel_scope, fname in FILES.items():
            member = names.get(fname)
            if member is None:
                alt = [n for n in names.values() if fname.replace("bnetza_mastr_", "") in n]
                member = alt[0] if alt else None
            if member is None:
                log.warning("MaStR: нет файла %s", fname)
                continue
            df = _read_file(zf, member, min_kw)
            log.info("MaStR %s: %d установок >= %.2f МВт", fname, len(df), min_mw)
            if df.empty:
                stats[fname] = 0
                continue

            name_base = (
                df.get("NameWindpark").fillna("") if "NameWindpark" in df else pd.Series("", index=df.index)
            ).astype(str)
            if "NameKraftwerksblock" in df:
                name_base = name_base.where(name_base.str.len() > 0,
                                            df["NameKraftwerksblock"].fillna("").astype(str))
            if "NameKraftwerk" in df:
                name_base = name_base.where(name_base.str.len() > 0,
                                            df["NameKraftwerk"].fillna("").astype(str))
            if "NameStromerzeugungseinheit" in df:
                name_base = name_base.where(name_base.str.len() > 0,
                                            df["NameStromerzeugungseinheit"].fillna("").astype(str))
            if "Name" in df:
                name_base = name_base.where(name_base.str.len() > 0,
                                            df["Name"].fillna("").astype(str))

            energ = df.get("Energietraeger", pd.Series("", index=df.index)).astype(str)
            tech_raw = df.get("Technologie", pd.Series("", index=df.index)).astype(str)
            hydro_art = df.get("ArtDerWasserkraftanlage", pd.Series("", index=df.index)).astype(str)
            biomass_art = df.get("Biomasseart", pd.Series("", index=df.index)).astype(str)

            fuel = energ.map(norm_fuel)
            # уточнения по виду установки
            fuel = fuel.where(
                ~((fuel == "hydro") & hydro_art.str.contains("Speicher", case=False, na=False)),
                "hydro",
            )
            fuel = np.where(
                energ.map(lambda s: "biogas" in norm_name(s)),
                "biogas", fuel)
            fuel = pd.Series(fuel, index=df.index)
            fuel = np.where(
                (fuel == "biomass") & biomass_art.map(lambda s: "biogas" in norm_name(s)),
                "biogas", fuel)
            fuel = pd.Series(fuel, index=df.index)

            tech = [
                norm_technology(t if t else h, f)
                for t, h, f in zip(tech_raw, hydro_art, fuel)
            ]
            tech = pd.Series(tech, index=df.index)
            # MaStR «Technologie» для ГЭС: Laufwasser/Speicher
            tech = np.where(
                (fuel == "hydro") & hydro_art.str.contains("Speicher", case=False, na=False),
                "reservoir", tech)
            tech = np.where(
                (fuel == "hydro") & (tech == "unspecified") &
                hydro_art.str.contains("Lauf", case=False, na=False),
                "run_of_river", tech)
            tech = pd.Series(tech, index=df.index)

            country = df.get("Land", pd.Series("", index=df.index)).astype(str).map(
                lambda v: _GERMAN_COUNTRY.get(norm_name(v), "DE"))
            lat = (pd.to_numeric(df.get("Breitengrad"), errors="coerce")
                   if "Breitengrad" in df else pd.Series(np.nan, index=df.index))
            lon = (pd.to_numeric(df.get("Laengengrad"), errors="coerce")
                   if "Laengengrad" in df else pd.Series(np.nan, index=df.index))
            status_raw = df.get("EinheitBetriebsstatus", pd.Series("", index=df.index)).astype(str)
            status = status_raw.map(lambda v: STATUS_MAP.get(norm_name(v), "unknown"))
            cap = df["_kw"] / 1000.0

            u = pd.DataFrame({
                "unit_id": df["EinheitMastrNummer"].astype(str),
                "lokation_id": df.get("LokationMastrNummer", pd.Series("", index=df.index)).astype(str),
                "name_base": name_base,
                "country": country.to_numpy(),
                "fuel_type": fuel.to_numpy(),
                "technology": tech.to_numpy(),
                "capacity_mw": cap.to_numpy(),
                "lat": lat.to_numpy(),
                "lon": lon.to_numpy(),
                "status": status.to_numpy(),
                "status_raw": status_raw.to_numpy(),
                "start_year": pd.to_datetime(
                    df.get("Inbetriebnahmedatum"), errors="coerce", format="mixed"
                ).dt.year.astype("Int64").to_numpy(),
                "end_year": pd.to_datetime(
                    df.get("DatumEndgueltigeStilllegung"), errors="coerce", format="mixed"
                ).dt.year.astype("Int64").to_numpy(),
                "region": df.get("Bundesland", pd.Series("", index=df.index)).astype(str).to_numpy(),
                "operator": df.get("Anlagenbetreiber", pd.Series("", index=df.index)).astype(str).to_numpy(),
                "scope": [fuel_scope] * len(df),
            })
            u["name_clean"] = u["name_base"].map(_clean_name)
            u["is_storage"] = ((u["fuel_type"] == "other")
                               | (u["scope"] == "storage")
                               | (u["technology"] == "pumped_storage"))

            # ключ станции и агрегация
            u["plant_key"] = [
                _plant_key(n, c, f, t, la, lo)
                for n, c, f, t, la, lo in zip(u["name_clean"], u["country"], u["fuel_type"],
                                              u["technology"], u["lat"], u["lon"])
            ]
            units_all.append(u)

            # мощность станции = только ДЕЙСТВУЮЩИЕ не-накопительные установки
            u["cap_oper"] = u["capacity_mw"].where(u["status"] == "operating", 0.0)
            u["cap_gen"] = u["cap_oper"].where(~u["is_storage"], 0.0)
            g = u.groupby("plant_key", dropna=False).agg(
                name=("name_clean", "first"),
                country=("country", "first"),
                fuel_type=("fuel_type", "first"),
                technology=("technology", "first"),
                lat=("lat", "mean"),
                lon=("lon", "mean"),
                capacity_mw=("cap_gen", "sum"),
                n_units=("unit_id", "count"),
                statuses=("status", lambda s: "|".join(sorted(set(s)))),
                start_year=("start_year", "min"),
                region=("region", "first"),
                is_storage=("is_storage", "max"),
                operator=("operator", "first"),
                scope=("scope", "first"),
            ).reset_index()
            plants.append(g)
            stats[fname] = len(u)

    if not plants:
        raise RuntimeError("MaStR: не удалось прочитать ни одной установки")

    g = pd.concat(plants, ignore_index=True)
    units = pd.concat(units_all, ignore_index=True)
    log.info("MaStR: %d установок, %d агрегированных объектов", len(units), len(g))

    out = pd.DataFrame(index=g.index)
    out["name_original"] = g["name"]
    out["country_src"] = g["country"]
    out["capacity_mw_src"] = g["capacity_mw"]
    out["capacity_value_original"] = g["capacity_mw"].round(3).astype(str)
    out["capacity_unit_original"] = "MW (сумма Nettonennleistung, kW/1000)"
    out["capacity_basis_src"] = "net_ac"
    out["capacity_note"] = ("сумма мощности действующих не-накопительных установок MaStR; "
                            "выведенные и строящиеся блоки в мощность не входят")
    out["fuel_src"] = g["fuel_type"]
    out["fuel_type"] = g["fuel_type"]
    out["technology"] = g["technology"]
    out["is_storage"] = g["is_storage"].astype(bool)
    out["is_hybrid"] = False
    out["lat"] = g["lat"]
    out["lon"] = g["lon"]
    out["location_accuracy_src"] = np.where(out["lat"].notna(), "exact", "unknown")
    out["location_method"] = "средняя координата установок объекта (MaStR)"
    # статус агрегата: все действующие -> operating; смесь -> partially_operating
    def agg_status(s: str) -> str:
        parts = set(s.split("|"))
        op = "operating" in parts
        other = parts - {"operating"}
        if op and not other:
            return "operating"
        if op and other:
            return "partially_operating"
        return "retired" if parts == {"retired"} else "unknown"

    out["status"] = g["statuses"].map(agg_status)
    out["status_src"] = g["statuses"]
    out["status_date"] = str(src["reference_date"])
    out["status_confidence"] = "high"
    out["status_evidence"] = "Marktstammdatenregister (официальный реестр ФРГ)"
    out["commissioning_year"] = g["start_year"]
    out["retirement_year"] = pd.NA
    out["generation_mwh"] = np.nan
    out["generation_year"] = pd.NA
    out["generation_basis"] = ""
    out["owner"] = g["operator"]
    out["region"] = g["region"]
    out["cross_ids"] = ""
    out["ref_url"] = ""
    out["notes"] = "units=" + g["n_units"].astype(str)
    out["parent_key"] = g["plant_key"]
    flags = []
    for lat_ok, n_units in zip(out["lat"].notna(), g["n_units"]):
        parts = []
        if not lat_ok:
            parts.append("no_coordinates")
        if n_units > 1:
            parts.append("aggregated_units")
        flags.append(";".join(parts))
    out["quality_flags"] = flags

    res = finalize(out, src, entity_level="plant", own_id_col=None,
                   profile_extra={"mastr_files": stats,
                                  "mastr_units_total": int(len(units))})
    units["parent_key"] = units["plant_key"]
    res.extra["units"] = units
    return res
