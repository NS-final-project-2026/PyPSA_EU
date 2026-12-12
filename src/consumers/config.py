"""Константы и пути конвейера потребителей электроэнергии ЕС (JRC EU Energy Atlas 2019)."""

from __future__ import annotations

from pathlib import Path

# --- пути -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "Data" / "consumers"
RAW_DIR = DATA_DIR / "raw"
JRC_DIR = RAW_DIR / "jrc"
GISCO_DIR = RAW_DIR / "gisco"
EUROSTAT_DIR = RAW_DIR / "eurostat"
INTERIM_DIR = DATA_DIR / "intermediate"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"

# --- источник JRC -----------------------------------------------------------
JRC_BASE_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EIGL-Data/RASTER/"
JRC_DATASET_URL = "https://data.jrc.ec.europa.eu/dataset/76a6b550-253c-44a4-9a4c-d22079e7bf62"
JRC_DOI = "10.2905/JRC.XDKBE3R"
JRC_METHODOLOGY_URL = "https://publications.jrc.ec.europa.eu/repository/handle/JRC136080"
JRC_LICENSE = "CC BY 4.0 (© European Union)"
JRC_LICENSE_URL = JRC_BASE_URL + "copyright.txt"

#: (префикс файла, смысл слоя)
JRC_LAYERS: dict[str, str] = {
    "ind": "промышленность (final energy consumption, industry)",
    "oth": "домохозяйства, коммерческие и государственные услуги, сельское и рыбное хозяйство",
    "tra": "транспорт",
    "tri": "входное потребление при преобразовании энергии (transformation input)",
    "neu": "неэнергетическое использование",
    "tot": "совокупный спрос по методологии JRC",
}
BASE_YEAR = 2019
BASE_TAG = "jrc2019"

# --- GISCO ------------------------------------------------------------------
GISCO_URL = ("https://gisco-services.ec.europa.eu/distribution/v2/countries/download/"
             "ref-countries-2020-01m.shp.zip")
GISCO_CATALOGUE = "https://gisco-services.ec.europa.eu/distribution/v2/countries/countries-2020-files.html"
GISCO_LICENSE = "CC BY 4.0 (© EuroGeographics / European Commission)"

# --- Eurostat ---------------------------------------------------------------
EUROSTAT_DATASET = "nrg_bal_c"
EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_bal_c"
EUROSTAT_TABLE_URL = "https://ec.europa.eu/eurostat/databrowser/view/nrg_bal_c/default/table?lang=en"
EUROSTAT_SIEC = "E7000"   # Electricity (проверено по метаданным SIEC)
EUROSTAT_UNIT = "GWH"

#: Коды баланса Eurostat (nrg_bal) и их официальные названия, взяты из метаданных
#: ответа API (dimension/nrg_bal/category/label), не подобраны по названию.
EUROSTAT_BALANCES: dict[str, str] = {
    "FC_E": "Final consumption - energy use",
    "FC_IND_E": "Final consumption - industry sector - energy use",
    "FC_TRA_E": "Final consumption - transport sector - energy use",
    "FC_OTH_E": "Final consumption - other sectors - energy use",
    "FC_OTH_HH_E": "Final consumption - other sectors - households - energy use",
    "FC_OTH_CP_E": "Final consumption - other sectors - commercial and public services - energy use",
    "FC_OTH_AF_E": "Final consumption - other sectors - agriculture and forestry - energy use",
    "FC_OTH_FISH_E": "Final consumption - other sectors - fishing - energy use",
    "FC_OTH_NSP_E": "Final consumption - other sectors - not elsewhere specified - energy use",
    "FC_NE": "Final consumption - non-energy use",
    "TI_E": "Transformation input - energy use",
    "AFC": "Available for final consumption",
}

#: Соответствие секторов JRC ↔ Eurostat.
#: «oth» JRC по методологии = домохозяйства + услуги + сельское хозяйство + рыболовство.
EUROSTAT_SECTOR_MAP: dict[str, list[str]] = {
    "ind": ["FC_IND_E"],
    "oth": ["FC_OTH_HH_E", "FC_OTH_CP_E", "FC_OTH_AF_E", "FC_OTH_FISH_E"],
    "tra": ["FC_TRA_E"],
    "tri": ["TI_E"],
    "tot": ["FC_E"],
}

# --- страны -----------------------------------------------------------------
#: ЕС-27 в кодах ISO alpha-2. Греция в GISCO — EL, в ISO — GR; здесь используется GR.
EU27: list[str] = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE",
                   "GR", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT",
                   "RO", "SK", "SI", "ES", "SE"]
EU27_SET = set(EU27)

#: Нормализация кодов источников → ISO alpha-2 из EU27.
CODE_NORMALIZATION = {"EL": "GR", "UK": "GB", "XK": "XK"}

# --- единицы ----------------------------------------------------------------
TOE_TO_GJ = 41.868
GJ_TO_MWH = 1.0 / 3.6
TOE_TO_MWH = TOE_TO_GJ * GJ_TO_MWH      # 11.63 МВт·ч/т н.э.

# --- имена файлов -----------------------------------------------------------
def jrc_path(layer: str) -> Path:
    return JRC_DIR / f"electricity_{layer}_demand_{BASE_YEAR}.tif"


def hours_in_year(year: int) -> float:
    leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    return 8784.0 if leap else 8760.0


def ensure_dirs() -> None:
    for d in (RAW_DIR, JRC_DIR, GISCO_DIR, EUROSTAT_DIR, INTERIM_DIR,
              PROCESSED_DIR, REPORTS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
