"""Адаптеры источников и общий контракт нормализации."""

from __future__ import annotations

from . import (
    beyondcoal,
    entsoe,
    gem,
    jrc,
    mastr,
    opsd,
    osm,
    ppm,
    tzsam,
    storage,
)

# source_id -> модуль адаптера (у модуля есть функция adapt(path, cfg) -> Result)
ADAPTERS = {
    "ppm_matched_v0_9_1": ppm,
    "gem_gcpt_2026_07": gem,
    "gem_gwpt_2026_02": gem,
    "gem_gspt_2026_02": gem,
    "gem_gbpt_v3": gem,
    "gem_gnpt_2025_09": gem,
    "gem_ghpt_2026_03": gem,
    "gem_ggtpt_2026_03": gem,
    "gem_gogpt_2026_01": gem,
    "modelblocks_gem_archive_2026_06": None,  # архивные копии GEM: см. normalize (пропуск)
    "opsd_conventional_eu": opsd,
    "opsd_conventional_de": opsd,
    "opsd_vre_eu": opsd,
    "jrc_hydro": jrc,
    "jrc_ppdb_open": jrc,
    "tz_sam_2024q1_polygons": tzsam,
    "osm_powerplants_global": osm,
    "de_mastr_2026_08_16": mastr,
    "entsoe_transparency_2026_08_16": entsoe,
    "beyond_coal_europe_2026_07_31": beyondcoal,
    "jrc_eesi_storage_2026_08_16": storage,
    "geo_nuclear_data": gem,  # простой CSV -> gem-модуль обрабатывает GND отдельной функцией
    "opsd_national_capacity": None,   # только контроль покрытия
    "irena_capacity_2000_2025": None,  # только контроль покрытия
}
