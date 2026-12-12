"""Стадия 4: сборка станций из кластеров и согласование атрибутов.

Правила (см. docs/powerplants/methodology.md):
 * имя, страна, топливо, технология — по приоритету семейств источников;
 * координаты — по точности (exact > approximate > area_only), затем по
   приоритету; при нескольких точных — ближайшая к медиане кластера;
 * мощность — станционный итог приоритетного источника; сумма блоков только
   при полной декомпозиции одной семьи и одном базисе; иначе нижняя граница;
 * статус — датированные свидетельства, приоритет + достоверность; смесь
   действующих и выведенных -> partially_operating;
 * конфликты значений -> attribute_conflicts.csv, выбранные значения и их
   источники -> attribute_provenance.csv.

Кластеров больше миллиона, поэтому вместо цикла по кластерам используются
сортировка + drop_duplicates и merge (векторизованные операции).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import load_config, pdir
from .utils import get_logger, write_csv

log = get_logger("resolve")

FAMILY_ORDER = ["national", "gem", "entsoe", "jrc", "opsd", "ppm", "osm", "tz",
                "irena_reference", "opsd_reference", "others"]
FAM_RANK = {f: i for i, f in enumerate(FAMILY_ORDER)}
ACC_RANK = {"exact": 0, "approximate": 1, "area_only": 2, "unknown": 3, "": 4}
CONF_RANK = {"high": 0, "medium": 1, "low": 2, "": 3}

STATUS_OPERATING = {"operating", "partially_operating"}


def _first_per_cluster(df: pd.DataFrame, cols: list[str], order_cols: list[str],
                       ascending: list[bool]) -> pd.DataFrame:
    """Первая по рангу запись на кластер (значения указанных колонок)."""
    return (df.sort_values(["cluster_id"] + order_cols, ascending=[True] + ascending,
                           kind="mergesort", na_position="last")
            .drop_duplicates("cluster_id")
            .set_index("cluster_id")[cols])


def run_resolve(**_) -> dict:
    cfg = load_config()
    inter = pdir("intermediate", cfg)
    rep = pdir("reports", cfg)

    rec = pd.read_parquet(inter / "source_records.parquet")
    cl = pd.read_parquet(inter / "clusters.parquet")
    df = rec.merge(cl, on="source_record_id", how="left")
    if df["cluster_id"].isna().any():
        raise RuntimeError("не все записи попали в кластеры")
    df["cluster_id"] = df["cluster_id"].astype("int64")
    log.info("Записей: %d, кластеров: %d", len(df), df["cluster_id"].nunique())

    # --- правило приоритета национального реестра ------------------------
    # Блочные записи OPSD VRE по Германии повторяют установки MaStR (немецкий
    # реестр новее и гранулярнее), но без имён не сопоставляются автоматически.
    # Чтобы не удваивать мощность, они не образуют станций и фиксируются как
    # superseded_by_national_registry.
    superseded = (df["source_id"].eq("opsd_vre_eu") & df["country"].eq("DE"))
    n_sup = int(superseded.sum())
    if n_sup:
        sup = df[superseded].copy()
        sup["decision"] = "excluded:superseded_by_national_registry"
        write_csv(sup[["source_record_id", "source_id", "name_original", "country",
                       "capacity_mw_src", "fuel_type", "decision"]],
                  rep / "excluded_superseded_de.csv")
        df = df[~superseded].reset_index(drop=True)
        log.info("Исключено как дубли MaStR: %d блочных записей OPSD VRE (DE)", n_sup)

    df["fam_rank"] = df["source_family"].map(FAM_RANK).fillna(len(FAMILY_ORDER)).astype(int)
    df["acc_rank"] = df["location_accuracy_src"].fillna("unknown").map(
        lambda v: ACC_RANK.get(str(v), 3)).astype(int)
    df["conf_rank"] = df["status_confidence"].fillna("").map(
        lambda v: CONF_RANK.get(str(v), 3)).astype(int)
    df["name_len"] = df["name_original"].fillna("").astype(str).str.len()
    df["has_name"] = df["name_len"] > 0
    df["is_plant_level"] = df["entity_level"].eq("plant")
    df["cap_ok"] = df["capacity_mw_src"].fillna(-1) > 0

    # ------------------------------------------------------------------ имя
    names = _first_per_cluster(
        df[df["has_name"]],
        ["name_original", "source_record_id", "source_family"],
        ["fam_rank", "name_len"], [True, False],
    ).rename(columns={"name_original": "name", "source_record_id": "name_source",
                      "source_family": "name_family"})

    log.info("checkpoint: имена")

    # ------------------------------------------------------------ координаты
    exact = df[df["acc_rank"] <= 1].copy()
    if len(exact):
        centroid = exact.groupby("cluster_id")[["lat", "lon"]].median().rename(
            columns={"lat": "lat_c", "lon": "lon_c"})
        exact = exact.join(centroid, on="cluster_id")
        exact["d2"] = ((exact["lat"] - exact["lat_c"]) ** 2
                       + (exact["lon"] - exact["lon_c"]) ** 2)
        coord_exact = _first_per_cluster(
            exact, ["lat", "lon", "location_accuracy_src", "location_method", "source_record_id"],
            ["acc_rank", "fam_rank", "d2"], [True, True, True])
    else:
        coord_exact = pd.DataFrame(columns=["lat", "lon", "location_accuracy_src",
                                            "location_method", "source_record_id"])
    coord_coarse = _first_per_cluster(
        df[df["acc_rank"] > 1],
        ["lat", "lon", "location_accuracy_src", "location_method", "source_record_id"],
        ["acc_rank", "fam_rank"], [True, True])
    coords = pd.concat([coord_exact, coord_coarse])
    coords = coords[~coords.index.duplicated(keep="first")].rename(
        columns={"source_record_id": "coords_source"})

    log.info("checkpoint: координаты")

    # ---------------------------------------------------------------- статус
    st = df.copy()
    st["status_year"] = pd.to_numeric(
        st["status_date"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    st_best = _first_per_cluster(
        st, ["status", "status_date", "status_confidence", "status_evidence", "source_record_id"],
        ["fam_rank", "conf_rank", "status_year"], [True, True, False],
    ).rename(columns={"status": "status_best", "source_record_id": "status_source"})

    grp = df.groupby("cluster_id")
    has_operating = (df["status"] == "operating").groupby(df["cluster_id"]).any().rename(
        "has_operating")
    has_retired = df["status"].isin(["retired", "cancelled"]).groupby(
        df["cluster_id"]).any().rename("has_retired")

    log.info("checkpoint: статусы")

    # --------------------------------------------------------------- мощность
    plant_level = df[df["is_plant_level"] & df["cap_ok"]]
    plant_cap = _first_per_cluster(
        plant_level,
        ["capacity_mw_src", "capacity_basis_src", "status_date", "source_record_id"],
        ["fam_rank", "conf_rank"], [True, True],
    ).rename(columns={"capacity_mw_src": "plant_capacity", "capacity_basis_src": "plant_basis",
                      "source_record_id": "plant_cap_source", "status_date": "plant_cap_date"})

    unit_level = df[~df["is_plant_level"] & df["cap_ok"]]
    ug = unit_level.groupby("cluster_id")
    unit_sum = pd.DataFrame({
        "unit_capacity": ug["capacity_mw_src"].sum(),
        "unit_count": ug["source_record_id"].count(),
        "unit_families": ug["source_family"].nunique(),
        "unit_basis_n": unit_level["capacity_basis_src"].groupby(unit_level["cluster_id"]).nunique(),
        "unit_source": ug["source_record_id"].first(),
    })
    unit_sum["unit_basis"] = ug["capacity_basis_src"].first().fillna("")
    unit_sum["unit_complete"] = (unit_sum["unit_families"] == 1) & (unit_sum["unit_basis_n"] <= 1)

    log.info("checkpoint: мощность")

    # ------------------------------------------------- прочие атрибуты, флаги
    def pick(col: str) -> pd.Series:
        sub = df[df[col].fillna("").astype(str).str.len() > 0]
        return _first_per_cluster(sub, [col], ["fam_rank"], [True])[col]

    fuel = pick("fuel_type")
    tech = pick("technology")
    country = pick("country")
    region = pick("region")

    gen = _first_per_cluster(
        df[df["generation_mwh"].notna()],
        ["generation_mwh", "generation_year", "generation_basis"],
        ["generation_year"], [False])

    year_min = grp["commissioning_year"].min().rename("commissioning_year")
    sizes = grp.size()
    multi = sizes[sizes > 1].index
    first_row = df.drop_duplicates("cluster_id").set_index("cluster_id")
    flags_txt = first_row["quality_flags"].fillna("").rename("quality_flags").copy()
    sources = first_row["source_id"].astype(str).rename("source").copy()
    if len(multi):
        sub = df[df["cluster_id"].isin(multi)]
        g2 = sub.groupby("cluster_id")
        flags_multi = g2["quality_flags"].agg(
            lambda s: ";".join(sorted({x for v in s.fillna("") for x in str(v).split(";") if x})))
        src_multi = g2["source_id"].agg(lambda s: ";".join(sorted(set(s))))
        flags_txt.loc[flags_multi.index] = flags_multi
        sources.loc[src_multi.index] = src_multi
    n_families = grp["source_family"].nunique().rename("source_count")
    n_records = grp.size().rename("n_source_records")
    is_storage = df["is_storage"].groupby(df["cluster_id"]).any().rename("is_storage")
    gen_cap = df.assign(flag=(df["capacity_mw_src"].fillna(0) > 0) & ~df["is_storage"])
    has_gen_capacity = gen_cap.groupby("cluster_id")["flag"].any().rename("has_gen_capacity")

    log.info("checkpoint: атрибуты")

    # -------------------------------------------------------------- сборка
    base = pd.DataFrame(index=pd.Index(sorted(df["cluster_id"].unique()), name="cluster_id"))
    for part in (names, coords, st_best, plant_cap, unit_sum, fuel, tech, country, region,
                 gen, year_min, flags_txt, sources, n_families, n_records, is_storage,
                 has_gen_capacity, has_operating, has_retired):
        base = base.join(part)

    op = base["has_operating"].fillna(False).astype(bool)
    ret = base["has_retired"].fillna(False).astype(bool)
    best = base["status_best"].fillna("unknown").astype(str)
    status = best.copy()
    status = status.mask(op & ret, "partially_operating")
    status = status.mask((best == "unknown") & op, "operating")
    base["status"] = status.fillna("unknown")
    base["status_conflict_note"] = np.where(
        op & ret, "смесь действующих и выведенных свидетельств", "")

    base["capacity_mw"] = np.nan
    base["capacity_lower_bound_mw"] = np.nan
    base["capacity_basis"] = "unknown"
    base["capacity_completeness"] = "unknown"
    base["capacity_source"] = ""
    base["capacity_reference_date"] = ""

    has_plant = base["plant_capacity"].fillna(-1) > 0
    base.loc[has_plant, "capacity_mw"] = base.loc[has_plant, "plant_capacity"]
    base.loc[has_plant, "capacity_basis"] = base.loc[has_plant, "plant_basis"].fillna(
        "electric_unspecified")
    base.loc[has_plant, "capacity_completeness"] = "complete"
    base.loc[has_plant, "capacity_source"] = base.loc[has_plant, "plant_cap_source"]
    base.loc[has_plant, "capacity_reference_date"] = base.loc[
        has_plant, "plant_cap_date"].astype(str)

    no_plant = ~has_plant
    units_only = no_plant & base["unit_capacity"].notna()
    complete_units = units_only & base["unit_complete"].fillna(False)
    partial_units = units_only & ~base["unit_complete"].fillna(False)

    base.loc[complete_units, "capacity_mw"] = base.loc[complete_units, "unit_capacity"]
    base.loc[complete_units, "capacity_basis"] = (
        base.loc[complete_units, "unit_basis"].str.split("|").str[0].fillna(
            "electric_unspecified"))
    base.loc[complete_units, "capacity_completeness"] = "complete"
    base.loc[complete_units, "capacity_source"] = base.loc[complete_units, "unit_source"]

    base.loc[partial_units, "capacity_lower_bound_mw"] = base.loc[partial_units, "unit_capacity"]
    base.loc[partial_units, "capacity_completeness"] = "partial"
    base.loc[partial_units, "quality_flags"] = (
        base.loc[partial_units, "quality_flags"].fillna("").astype(str) + ";capacity_partial"
    ).str.strip(";")

    conflict_mask = base["status_conflict_note"].astype(str).str.len() > 0
    base.loc[conflict_mask, "quality_flags"] = (
        base.loc[conflict_mask, "quality_flags"].fillna("").astype(str) + ";status_conflict"
    ).str.strip(";")

    base["is_storage_only"] = (base["is_storage"].fillna(False)
                               & ~base["has_gen_capacity"].fillna(False))

    # --- страны с национальным реестром: только записи, подтверждённые им -----
    # Если национальный реестр покрывает страну (DE = MaStR), кластеры без его
    # свидетельства не образуют станций: иначе международные реестры дают
    # дубли (PPM/OSM/TZ повторяют те же объекты с другой гранулярностью).
    nat_countries = {"DE"}
    has_national = (df["source_family"] == "national").groupby(df["cluster_id"]).any()
    base["has_national"] = has_national.reindex(base.index).fillna(False).astype(bool)
    drop_mask = base["country"].isin(nat_countries) & ~base["has_national"]
    n_dropped = int(drop_mask.sum())
    if n_dropped:
        dropped_ids = base.index[drop_mask]
        recs = df[df["cluster_id"].isin(dropped_ids)]
        out = recs[["source_record_id", "source_id", "source_family", "name_original",
                    "country", "capacity_mw_src", "fuel_type", "status"]].copy()
        out["decision"] = "excluded:no_national_registry_evidence"
        write_csv(out, rep / "excluded_no_national_evidence.csv")
        log.info("Не создано станций без национального свидетельства: %d кластеров "
                 "(%d записей)", n_dropped, len(out))
        base = base[~drop_mask].copy()

    log.info("checkpoint: сборка")

    # ------------------------------------------------ конфликты и провенанс
    conflicts: list[dict] = []
    both = base[has_plant & base["unit_capacity"].notna()
                & (base["unit_count"].fillna(0) >= 2)]
    if len(both):
        diff = ((both["plant_capacity"] - both["unit_capacity"]).abs()
                / both["plant_capacity"].clip(lower=1e-9))
        for cid, r in both[diff > 0.15].iterrows():
            conflicts.append({
                "cluster_id": int(cid), "field": "capacity_mw",
                "value_chosen": float(r["plant_capacity"]),
                "value_alt": float(r["unit_capacity"]),
                "basis_chosen": r["plant_basis"], "basis_alt": r["unit_basis"],
                "source_chosen": r["plant_cap_source"],
                "reason": "станционный итог приоритетного источника; сумма блоков отличается >15%",
            })

    st_sig = df[df["status"].isin(["operating", "retired", "cancelled", "construction",
                                   "planned", "standby"])]
    sig_counts = st_sig.groupby("cluster_id")["status"].nunique()
    multi = sig_counts[sig_counts > 1]
    for cid in list(multi.index[:5000]):
        if cid not in base.index:
            continue
        g = st_sig[st_sig["cluster_id"] == cid]
        conflicts.append({
            "cluster_id": int(cid), "field": "status",
            "value_chosen": base.at[cid, "status"],
            "value_alt": "|".join(sorted(g["status"].unique())),
            "basis_chosen": "", "basis_alt": "",
            "source_chosen": base.at[cid, "status_source"],
            "reason": "разные статусы свидетельств кластера",
        })
    truncated = max(0, len(multi) - 5000)
    write_csv(pd.DataFrame(conflicts), rep / "attribute_conflicts.csv")

    prov_parts = []
    for field, src_col in (("name", "name_source"), ("latitude", "coords_source"),
                           ("longitude", "coords_source"), ("capacity_mw", "capacity_source"),
                           ("status", "status_source")):
        sub = base[[src_col]].dropna()
        sub = sub[sub[src_col].astype(str).str.len() > 0]
        prov_parts.append(pd.DataFrame({
            "cluster_id": sub.index, "field": field,
            "source_record_id": sub[src_col].to_numpy(),
        }))
    prov = pd.concat(prov_parts, ignore_index=True)
    prov = prov.merge(
        df[["source_record_id", "source_id", "source_family"]].drop_duplicates("source_record_id"),
        on="source_record_id", how="left")
    prov["method"] = "приоритет семейства источника / точности координат"
    write_csv(prov, rep / "attribute_provenance.csv")

    # ------------------------------------------------------------- plant_id
    first_id = (df.sort_values(["cluster_id", "fam_rank", "source_record_id"], kind="mergesort")
                .drop_duplicates("cluster_id").set_index("cluster_id")["source_record_id"])
    base["plant_id"] = [
        "PP-" + hashlib.sha1(str(first_id.get(cid, cid)).encode()).hexdigest()[:12].upper()
        for cid in base.index
    ]

    plants = base.reset_index()
    plants["country"] = plants["country"].fillna("")
    plants["location_accuracy"] = plants.get("location_accuracy_src", pd.Series(
        "unknown", index=plants.index)).fillna("unknown")
    plants = plants.rename(columns={"lat": "latitude", "lon": "longitude",
                                    "status_date": "status_reference_date"})
    plants["unit_count"] = plants["unit_count"].fillna(1).astype("Int64")
    plants["generation_mwh"] = pd.to_numeric(plants["generation_mwh"], errors="coerce")
    plants = plants.sort_values(["country", "plant_id"]).reset_index(drop=True)
    plants.to_parquet(inter / "plants_all.parquet", index=False)

    mapping = df[["source_record_id", "source_id", "source_family", "cluster_id",
                  "entity_level", "status", "capacity_mw_src", "parent_key"]].merge(
        plants[["cluster_id", "plant_id"]], on="cluster_id", how="left")
    mapping["decision"] = np.where(mapping["plant_id"].isna(), "unassigned", "assigned")
    mapping.to_parquet(inter / "plant_source_mapping.parquet", index=False)
    write_csv(mapping.drop(columns=["cluster_id", "parent_key"]).sort_values(
        ["plant_id", "source_id"]), rep / "plant_source_mapping.csv")

    op_mask = plants["status"].isin(STATUS_OPERATING)
    return {
        "plants": int(len(plants)),
        "operating": int(op_mask.sum()),
        "with_coords": int(plants["latitude"].notna().sum()),
        "with_capacity": int(plants["capacity_mw"].notna().sum()),
        "conflicts": int(len(conflicts)),
        "status_conflicts_truncated": int(truncated),
        "provenance_rows": int(len(prov)),
    }
