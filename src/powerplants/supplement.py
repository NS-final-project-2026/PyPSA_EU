"""Стадия 6: национальные источники и оценка покрытия.

1) Таблица проверки национальных реестров по всем 27 странам ЕС
   (что использовано, что недоступно, что осталось пробелом).
2) Оценка покрытия по мощности и числу объектов против независимых
   агрегатов (IRENA, OPSD national capacity) — только при совместимых
   определениях; иначе коэффициент не рассчитывается.
3) Пробелы по странам и технологиям: reports/coverage_by_country_technology.csv

Никакие агрегаты не превращаются в станции.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import EU27, load_config, pdir
from .utils import get_logger, write_csv

log = get_logger("supplement")

# Национальные источники: что проверено на этом этапе.
# status: used | partial | not_available | not_processed
NATIONAL_SOURCES = [
    # country, name, url, status, note
    ("AT", "E-Control Anlagenregister / APG", "https://www.e-control.at/", "not_processed",
     "покрыто ENTSO-E/GEM/OPSD; малые установки не обработаны"),
    ("BE", "Elia production units / VREG", "https://www.elia.be/en/grid-data", "not_processed", ""),
    ("BG", "ESO / КЕВР реестр", "https://www.eso.bg/", "not_processed", ""),
    ("HR", "HOPS / HERA реестр", "https://www.hops.hr/", "not_processed", ""),
    ("CY", "TSOC / CERA", "https://www.tsoc.com.cy/", "not_processed", ""),
    ("CZ", "ERÚ / ČEPS", "https://www.eru.cz/", "not_processed", ""),
    ("DK", "Energinet / Energistyrelsen", "https://www.energinet.dk/", "not_processed",
     ""),
    ("EE", "Elering", "https://elering.ee/", "not_processed", ""),
    ("FI", "Fingrid / Energiavirasto", "https://www.fingrid.fi/", "not_processed", ""),
    ("FR", "RTE ODRÉ / registre des installations", "https://opendata.reseaux-energies.fr/",
     "not_processed", "покрыто ENTSO-E/OPSD VRE"),
    ("DE", "Marktstammdatenregister (Bundesnetzagentur)",
     "https://www.marktstammdatenregister.de/", "used",
     "полный экспорт MaStR 2026-08-16; порог 0.1 МВт, ниже — агрегированный пробел"),
    ("GR", "ADMIE / RAE", "https://www.admie.gr/", "not_processed", ""),
    ("HU", "MAVIR / MEKH", "https://www.mavir.hu/", "not_processed", ""),
    ("IE", "EirGrid / CRU", "https://www.eirgridgroup.com/", "not_processed", ""),
    ("IT", "Terna / GSE (GAUDÌ, impianti)", "https://www.terna.it/", "not_processed",
     "покрыто ENTSO-E/GEM/JRC/OPSD"),
    ("LV", "AST / SPRK", "https://www.ast.lv/", "not_processed", ""),
    ("LT", "Litgrid / VERT", "https://www.litgrid.eu/", "not_processed", ""),
    ("LU", "Creos / ILR", "https://www.creos-net.lu/", "not_processed", ""),
    ("MT", "Enemalta / REWS", "https://www.enemalta.com.mt/", "not_processed", ""),
    ("NL", "TenneT / RVO (Energieopwek)", "https://www.rvo.nl/onderwerpen/duurzame-energie",
     "not_processed", ""),
    ("PL", "PSE / URE реестр", "https://www.pse.pl/", "not_processed",
     "покрыто ENTSO-E/OPSD VRE"),
    ("PT", "REN / ERSE", "https://www.ren.pt/", "not_processed", ""),
    ("RO", "Transelectrica / ANRE", "https://www.transelectrica.ro/", "not_processed", ""),
    ("SK", "SEPS / ÚRSO", "https://www.sepsas.sk/", "not_processed", ""),
    ("SI", "ELES / AGEN", "https://www.eles.si/", "not_processed", ""),
    ("ES", "REE / CNMC registro de instalaciones", "https://www.ree.es/", "not_processed",
     "покрыто ENTSO-E/GEM"),
    ("SE", "Svenska kraftnät / Energimyndigheten", "https://www.svk.se/", "not_processed",
     "покрыто ENTSO-E/OPSD VRE"),
]

FUEL_TO_IRENA = {
    "solar": ["Solar", "Solar photovoltaic", "Solar energy"],
    "wind": ["Wind", "Onshore wind", "Offshore wind", "Wind energy"],
    "hydro": ["Hydro", "Hydropower", "Renewable hydropower"],
    "biomass": ["Bioenergy", "Solid biofuels", "Biomass"],
    "biogas": ["Biogas", "Bioenergy"],
    "geothermal": ["Geothermal", "Geothermal energy"],
    "marine": ["Marine", "Ocean"],
    "waste": ["Renewable waste", "Municipal waste"],
}


def _load_irena(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    cols = {c.lower().strip(): c for c in df.columns}
    def find(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None
    c_country = find("country", "country/area", "economy")
    c_tech = find("technology", "subtechnology", "indicator")
    c_year = find("year")
    c_val = find("electricity capacity statistics", "capacity", "installed capacity",
                 "value", "capacity (mw)", "eleccap")
    c_grid = find("grid connection")
    if not all([c_country, c_year, c_val]):
        log.warning("IRENA: не удалось распознать схему: %s", list(df.columns)[:20])
        return pd.DataFrame()
    out = pd.DataFrame({
        "country_name": df[c_country],
        "technology": df[c_tech] if c_tech else "",
        "grid": df[c_grid].astype(str) if c_grid else "",
        "year": pd.to_numeric(df[c_year], errors="coerce"),
        "capacity_mw": pd.to_numeric(df[c_val], errors="coerce"),
    })
    # «Total» по способу присоединения избегает двойного счёта on-grid/off-grid
    if c_grid:
        total = out[out["grid"].str.lower().str.startswith("total")]
        if len(total):
            out = total
    return out


COUNTRY_NAME_TO_ISO = {
    "Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Cyprus": "CY",
    "Czechia": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI", "France": "FR",
    "Germany": "DE", "Greece": "GR", "Hungary": "HU", "Ireland": "IE", "Italy": "IT",
    "Latvia": "LV", "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT",
    "Netherlands": "NL", "Poland": "PL", "Portugal": "PT", "Romania": "RO",
    "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE",
}


def run_supplement(countries: list[str] | None = None, **_) -> dict:
    cfg = load_config()
    inter = pdir("intermediate", cfg)
    proc = pdir("processed", cfg)
    rep = pdir("reports", cfg)
    raw = pdir("raw", cfg)

    plants = pd.read_parquet(inter / "plants_all.parquet")
    op = plants[plants["status"].isin(["operating", "partially_operating"])
                & plants["country"].isin(EU27)]

    # 1) таблица национальных источников
    nat = pd.DataFrame(NATIONAL_SOURCES, columns=["country", "source_name", "url",
                                                  "status", "notes"])
    if countries:
        nat = nat[nat["country"].isin(countries)]
    write_csv(nat, rep / "national_sources_status.csv")

    # 2) покрытие против IRENA (по технологиям ВИЭ)
    cover_rows = []
    irena_path = raw / "national_registries" / "irena_capacities_2000-2025.csv"
    irena = _load_irena(irena_path) if irena_path.exists() else pd.DataFrame()
    if len(irena):
        irena["country"] = irena["country_name"].astype(str).str.strip().map(COUNTRY_NAME_TO_ISO)
        irena = irena[irena["country"].notna()]
        latest_year = int(irena["year"].max())
        irena = irena[irena["year"] == latest_year]
        for country in EU27:
            ref_c = irena[irena["country"] == country]
            reg_c = op[op["country"] == country]
            for fuel, aliases in FUEL_TO_IRENA.items():
                tech_l = ref_c["technology"].astype(str).str.lower()
                mask_ref = tech_l.apply(
                    lambda t: any(a.lower() in t for a in aliases))
                ref = ref_c[mask_ref]["capacity_mw"].sum()
                reg = reg_c[reg_c["fuel_type"] == fuel]["capacity_mw"].sum()
                if ref > 0 or reg > 0:
                    cover_rows.append({
                        "country": country, "fuel_type": fuel,
                        "reference_source": "IRENA",
                        "reference_year": latest_year,
                        "reference_capacity_mw": round(float(ref), 1),
                        "registry_capacity_mw": round(float(reg), 1),
                        "coverage_by_capacity": round(float(reg) / float(ref), 3) if ref else np.nan,
                        "n_plants_registry": int((reg_c["fuel_type"] == fuel).sum()),
                        "definitions_comparable": "частично: IRENA — установленная мощность ВИЭ, "
                                                 "реестр — только идентифицированные станции",
                    })
    if not cover_rows:
        # без независимого агрегата считаем только собственные итоги
        for (country, fuel), g in op.groupby(["country", "fuel_type"]):
            cover_rows.append({
                "country": country, "fuel_type": fuel, "reference_source": "",
                "reference_year": "", "reference_capacity_mw": np.nan,
                "registry_capacity_mw": round(float(g["capacity_mw"].sum()), 1),
                "coverage_by_capacity": np.nan, "n_plants_registry": int(len(g)),
                "definitions_comparable": "нет независимого агрегата — покрытие не рассчитывается",
            })
    cover = pd.DataFrame(cover_rows).sort_values(["country", "fuel_type"])
    write_csv(cover, rep / "coverage_by_country_technology.csv")

    gaps = cover[
        (cover["coverage_by_capacity"].notna() & (cover["coverage_by_capacity"] < 0.5))
        | (cover["coverage_by_capacity"].isna())
    ]
    log.info("Покрытие: строк %d, пробелов (<50%% или нет данных): %d", len(cover), len(gaps))
    return {
        "national_sources_rows": int(len(nat)),
        "used_sources": int((nat["status"] == "used").sum()),
        "coverage_rows": int(len(cover)),
        "gaps": int(len(gaps)),
        "countries_covered": int(op["country"].nunique()),
    }
