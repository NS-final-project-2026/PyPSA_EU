"""Стадия 3: устранение дубликатов (entity resolution).

Схема:
 1) точные совпадения по перекрёстным идентификаторам (cross_ids);
 2) пространственное блокирование + отбор кандидатов по радиусу (гаверсинус);
 3) оценка пары по набору признаков (ID, имя, расстояние, технология, мощность);
 4) решения match / review / non_match;
 5) кластеризация с проверкой диаметра (защита от транзитивного замыкания).

Артефакты:
  intermediate/entity_pairs.parquet   все рассмотренные пары
  intermediate/clusters.parquet       source_record_id -> cluster_id
  reports/entity_matches.csv          решения и доказательства
  reports/dedup_review.csv            неоднозначные пары
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .config import load_config, pdir
from .utils import get_logger, norm_code_list, strip_generic, write_csv

log = get_logger("match")

EARTH_KM = 6371.0088
EU_BBOX = (33.0, -32.0, 73.0, 46.0)  # включает морские зоны и ближних соседей


# --------------------------------------------------------------------------- #
# Вспомогательные структуры
# --------------------------------------------------------------------------- #
class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, a: int) -> int:
        p = self.parent
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def haversine_km_vec(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


TECH_GROUPS = {
    "coal": "fossil_solid", "lignite": "fossil_solid",
    "gas": "fossil_gas", "oil": "fossil_gas",
    "hydro": "water", "marine": "water",
    "wind": "vre_wind", "solar": "vre_solar",
    "biomass": "bio", "biogas": "bio", "waste": "bio",
    "nuclear": "nuclear", "geothermal": "geo",
}


def tech_agreement(a: str, b: str) -> float:
    if not a or not b or a == "unknown" or b == "unknown":
        return np.nan
    if a == b:
        return 1.0
    if TECH_GROUPS.get(a) and TECH_GROUPS.get(a) == TECH_GROUPS.get(b):
        return 0.5
    return 0.0


def name_similarity(a: str, b: str) -> float:
    if not a or not b:
        return np.nan
    sa, sb = strip_generic(a), strip_generic(b)
    if not sa or not sb:
        return np.nan
    if sa == sb:
        return 1.0
    return max(
        fuzz.token_set_ratio(sa, sb),
        fuzz.partial_ratio(sa, sb) * 0.95,
    ) / 100.0


def tokenize_ids(value: str) -> set[str]:
    """'GEM:G100;OPSD:BNA1' -> {'GEM:G100', 'OPSD:BNA1'} (в верхнем регистре)."""
    if not value:
        return set()
    return {t.strip().upper() for t in str(value).split(";") if t.strip()}


# --------------------------------------------------------------------------- #
# Кандидаты
# --------------------------------------------------------------------------- #
def record_radius(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Радиус отбора кандидатов, км — по технологии и гранулярности.

    Для блочных записей ВИЭ (турбина/крышная СЭС из OPSD VRE, MaStR и т.п.)
    радиус сужен: их имеет смысл связывать только с объектом, а не с соседями.
    """
    radii = cfg["matching"]["radius_km"]
    default_radius = float(radii.get("default", 2.0))
    unit_vre_radius = float(cfg["matching"].get("vre_unit_radius_km", 2.0))
    out = np.empty(len(df), dtype=float)
    fuel = df["fuel_type"].to_numpy()
    level = df["entity_level"].to_numpy()
    for i, (f, lvl) in enumerate(zip(fuel, level)):
        r = float(radii.get(f, default_radius))
        if lvl == "unit" and f in ("wind", "solar"):
            r = min(r, unit_vre_radius)
        out[i] = r
    return out


def is_anchor(df: pd.DataFrame) -> np.ndarray:
    """«Опорные» записи: станции и сводные записи, к которым стоит привязывать блоки.

    Блочные записи ВИЭ (турбины, крышные СЭС из OPSD VRE / MaStR) между собой
    не сопоставляются: это компоненты парков, а не отдельные станции. Такое
    ограничение убирает квадратичный перебор в плотных областях.
    """
    level = df["entity_level"].to_numpy()
    fuel = df["fuel_type"].to_numpy()
    return ~((level == "unit") & np.isin(fuel, ["wind", "solar"]))


def build_candidates(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Пары-кандидаты по географии: блокирование сеткой + гаверсинус.

    Пары генерируются только там, где хотя бы одна запись — «опорная»
    (см. is_anchor), поэтому сложность остаётся линейной по числу записей.
    """
    rad = record_radius(df, cfg)
    cap_per_record = int(cfg["matching"].get("candidate_cap", 60))

    lat = df["lat"].to_numpy(dtype=float)
    lon = df["lon"].to_numpy(dtype=float)
    ok = (~np.isnan(lat)) & (~np.isnan(lon))
    ok &= (lat >= EU_BBOX[0]) & (lat <= EU_BBOX[2])
    ok &= (lon >= EU_BBOX[1]) & (lon <= EU_BBOX[3])
    pos = np.flatnonzero(ok)
    log.info("Кандидаты: %d записей с координатами в окне ЕС", len(pos))
    if len(pos) == 0:
        return pd.DataFrame(columns=["lat1", "lon1", "lat2", "lon2", "distance_km",
                                     "idx1", "idx2", "capacity_ratio", "both_units_vre"])

    anchor = is_anchor(df)[pos]
    lat, lon, rad = lat[pos], lon[pos], rad[pos]
    idx = df.index.to_numpy()[pos]

    grid = max(0.1, float(np.max(rad)) / 111.0)
    ix = np.floor(lon / grid).astype(np.int64)
    iy = np.floor(lat / grid).astype(np.int64)
    key = ix * 1_000_003 + iy
    order = np.argsort(key, kind="mergesort")
    keys_sorted = key[order]
    uniq, first = np.unique(keys_sorted, return_index=True)
    cell_members = {}
    for p_i, k in enumerate(uniq):
        lo = first[p_i]
        hi = first[p_i + 1] if p_i + 1 < len(uniq) else len(keys_sorted)
        cell_members[int(k)] = order[lo:hi]

    pi, pj, pd_ = [], [], []

    def add_pairs(aa, bb):
        if len(aa) == 0:
            return
        d = haversine_km_vec(lat[aa], lon[aa], lat[bb], lon[bb])
        sel = d <= np.maximum(rad[aa], rad[bb])
        if sel.any():
            pi.append(aa[sel]); pj.append(bb[sel]); pd_.append(d[sel])

    offsets = [(0, 1), (1, 0), (1, -1)]
    for k, members in cell_members.items():
        m = len(members)
        anc = members[anchor[members]]
        non = members[~anchor[members]]
        if len(anc):
            if len(non):
                aa = np.repeat(anc, len(non))
                bb = np.tile(non, len(anc))
                add_pairs(aa, bb)
            if len(anc) > 1:
                iu = np.triu_indices(len(anc), 1)
                add_pairs(anc[iu[0]], anc[iu[1]])
        for dx, dy in offsets:
            other = cell_members.get(k + dx * 1_000_003 + dy)
            if other is None:
                continue
            other_anc = other[anchor[other]]
            # не-anchor × anchor соседней ячейки и anchor × все соседней
            if len(other_anc):
                aa = np.repeat(members, len(other_anc))
                bb = np.tile(other_anc, len(members))
                add_pairs(aa, bb)
            if len(anc) and len(other):
                aa = np.repeat(anc, len(other))
                bb = np.tile(other, len(anc))
                add_pairs(aa, bb)

    if pi:
        a_all = np.concatenate(pi)
        b_all = np.concatenate(pj)
        d_all = np.concatenate(pd_)
    else:
        a_all = np.array([], dtype=np.int64)
        b_all = np.array([], dtype=np.int64)
        d_all = np.array([], dtype=float)

    pairs = pd.DataFrame({"a": a_all, "b": b_all, "distance_km": d_all})
    if pairs.empty:
        return pd.DataFrame(columns=["lat1", "lon1", "lat2", "lon2", "distance_km",
                                     "idx1", "idx2", "capacity_ratio", "both_units_vre"])
    log.info("Пар до фильтрации: %d", len(pairs))

    pi, pj, pd_ = [], [], []
    offsets = [(0, 1), (1, 0), (1, -1)]
    for k, members in cell_members.items():
        # --- пары внутри ячейки (векторизовано, без питоновского цикла по парам)
        m = len(members)
        if m > 1:
            iu = np.triu_indices(m, 1)
            a_idx, b_idx = members[iu[0]], members[iu[1]]
            d = haversine_km_vec(lat[a_idx], lon[a_idx], lat[b_idx], lon[b_idx])
            sel = d <= np.maximum(rad[a_idx], rad[b_idx])
            if sel.any():
                pi.append(a_idx[sel]); pj.append(b_idx[sel]); pd_.append(d[sel])
        # --- пары с соседними ячейками (только «вперёд», без дублей)
        for dx, dy in offsets:
            other = cell_members.get(k + dx * 1_000_003 + dy)
            if other is None:
                continue
            n = len(other)
            aa = np.repeat(members, n)
            bb = np.tile(other, m)
            d = haversine_km_vec(lat[aa], lon[aa], lat[bb], lon[bb])
            sel = d <= np.maximum(rad[aa], rad[bb])
            if sel.any():
                pi.append(aa[sel]); pj.append(bb[sel]); pd_.append(d[sel])

    if pi:
        a_all = np.concatenate(pi)
        b_all = np.concatenate(pj)
        d_all = np.concatenate(pd_)
    else:
        a_all = np.array([], dtype=np.int64)
        b_all = np.array([], dtype=np.int64)
        d_all = np.array([], dtype=float)

    pairs = pd.DataFrame({"a": a_all, "b": b_all, "distance_km": d_all})
    if pairs.empty:
        return pd.DataFrame(columns=["lat1", "lon1", "lat2", "lon2", "distance_km",
                                     "idx1", "idx2", "capacity_ratio", "both_units_vre"])
    lo = np.minimum(pairs["a"], pairs["b"])
    hi = np.maximum(pairs["a"], pairs["b"])
    pairs["a"], pairs["b"] = lo, hi
    pairs = pairs[~pairs.duplicated(subset=["a", "b"])]
    log.info("Пар до фильтрации: %d", len(pairs))

    # --- префильтры (не меняют решения, только сокращают перебор) --------
    fuel = df["fuel_type"].to_numpy()
    level = df["entity_level"].to_numpy()
    fam = df["source_family"].to_numpy()
    cap = df["capacity_mw_src"].to_numpy()

    a = pairs["a"].to_numpy(); b = pairs["b"].to_numpy()
    cap_a, cap_b = cap[a], cap[b]
    known = ~np.isnan(cap_a) & ~np.isnan(cap_b) & (np.maximum(cap_a, cap_b) > 0)
    ratio = np.full(len(pairs), np.nan)
    ratio[known] = np.minimum(cap_a[known], cap_b[known]) / np.maximum(cap_a[known], cap_b[known])
    both_units_vre = (
        (level[a] == "unit") & (level[b] == "unit")
        & np.isin(fuel[a], ["wind", "solar"]) & np.isin(fuel[b], ["wind", "solar"])
    )
    keep = (~known) | (ratio >= 0.15)
    keep &= ~((both_units_vre) & (fam[a] == fam[b]))   # блоки одной семьи не склеиваем
    keep &= ~(both_units_vre & (ratio < 0.5))          # разные ВИЭ-блоки рядом
    pairs = pairs[keep].assign(capacity_ratio=ratio[keep],
                               both_units_vre=both_units_vre[keep])
    log.info("Пар после префильтра: %d", len(pairs))

    if cap_per_record and len(pairs):
        pairs = (pairs.sort_values(["a", "distance_km"], kind="mergesort")
                 .groupby("a", sort=False).head(cap_per_record))
        pairs = (pairs.sort_values(["b", "distance_km"], kind="mergesort")
                 .groupby("b", sort=False).head(cap_per_record))
        log.info("Пар после ограничения по ближайшим: %d", len(pairs))

    pairs["idx1"] = idx[pairs["a"].to_numpy()]
    pairs["idx2"] = idx[pairs["b"].to_numpy()]
    pairs["lat1"] = lat[pairs["a"].to_numpy()]
    pairs["lon1"] = lon[pairs["a"].to_numpy()]
    pairs["lat2"] = lat[pairs["b"].to_numpy()]
    pairs["lon2"] = lon[pairs["b"].to_numpy()]
    return pairs[["lat1", "lon1", "lat2", "lon2", "distance_km", "idx1", "idx2",
                  "capacity_ratio", "both_units_vre"]]


# --------------------------------------------------------------------------- #
# Основная процедура
# --------------------------------------------------------------------------- #
def run_match(**_) -> dict:
    cfg = load_config()
    inter = pdir("intermediate", cfg)
    rep = pdir("reports", cfg)

    df = pd.read_parquet(inter / "source_records.parquet")
    df = df.reset_index(drop=True)
    w = cfg["matching"]["weights"]
    th = cfg["matching"]["thresholds"]
    radii = cfg["matching"]["radius_km"]

    # --- 1. ID-совпадения (сильные) -------------------------------------- #
    id_index: dict[str, list[int]] = defaultdict(list)
    for pos, ids in enumerate(df["cross_ids"].fillna("")):
        for tok in tokenize_ids(ids):
            id_index[tok].append(pos)
    id_pairs = []
    for tok, members in id_index.items():
        if len(members) > 1:
            for a, b in itertools.combinations(sorted(members), 2):
                if df.at[a, "source_id"] == df.at[b, "source_id"]:
                    continue
                id_pairs.append((a, b, tok))
    id_pairs = list({(a, b): tok for a, b, tok in id_pairs}.items())
    log.info("Пар по перекрёстным ID: %d", len(id_pairs))

    # --- 2. Географические кандидаты ------------------------------------- #
    cand = build_candidates(df, cfg)
    id_pairs_df = pd.DataFrame(
        [{"idx1": a, "idx2": b, "distance_km": np.nan, "id_hits": tok}
         for (a, b), tok in id_pairs],
        columns=["idx1", "idx2", "distance_km", "id_hits"],
    )
    if len(id_pairs_df):
        # геометрия для ID-пар, если есть координаты
        l1 = df.loc[id_pairs_df["idx1"], ["lat", "lon"]].to_numpy()
        l2 = df.loc[id_pairs_df["idx2"], ["lat", "lon"]].to_numpy()
        ok = ~np.isnan(l1).any(1) & ~np.isnan(l2).any(1)
        id_pairs_df["distance_km"] = np.where(
            ok, haversine_km_vec(l1[:, 0], l1[:, 1], l2[:, 0], l2[:, 1]), np.nan)
        cand = pd.concat([cand, id_pairs_df.drop(columns=["id_hits"])], ignore_index=True)
    cand = cand.drop_duplicates(subset=["idx1", "idx2"])
    log.info("Всего пар-кандидатов: %d", len(cand))

    # --- 3. Оценка пар --------------------------------------------------- #
    ids_map = {a: tok for (a, b), tok in id_pairs} | {(b, a): tok for (a, b), tok in id_pairs}

    # предвычисленные массивы — цикл по парам без обращения к DataFrame
    arr_name = df["name_norm"].fillna("").astype(str).to_numpy()
    arr_name_raw = df["name_original"].fillna("").astype(str).to_numpy()
    arr_fuel = df["fuel_type"].fillna("unknown").astype(str).to_numpy()
    arr_cap = df["capacity_mw_src"].to_numpy(dtype=float)
    arr_country = df["country"].fillna("").astype(str).to_numpy()
    arr_sid = df["source_record_id"].astype(str).to_numpy()
    arr_src = df["source_id"].astype(str).to_numpy()
    arr_fam = df["source_family"].astype(str).to_numpy()
    arr_radius = record_radius(df, cfg)

    rows = []
    for r in cand.itertuples():
        a, b = int(r.idx1), int(r.idx2)
        id_hit = ids_map.get((a, b), "")
        d = r.distance_km
        nsim = name_similarity(arr_name[a], arr_name[b])
        tagree = tech_agreement(arr_fuel[a], arr_fuel[b])
        cap_a, cap_b = arr_cap[a], arr_cap[b]
        cap_score = np.nan
        if cap_a == cap_a and cap_b == cap_b and max(cap_a, cap_b) > 0:
            cap_score = min(cap_a, cap_b) / max(cap_a, cap_b)
        same_country = bool(arr_country[a]) and arr_country[a] == arr_country[b]
        radius = max(arr_radius[a], arr_radius[b])
        dist_score = float(np.exp(-d / max(radius / 2.0, 0.5))) if d == d else np.nan

        comp = {
            "id_exact": 1.0 if id_hit else np.nan,
            "name_sim": nsim,
            "distance": dist_score,
            "tech_agree": tagree,
            "capacity_ratio": cap_score,
        }
        wsum = sum(w[k] for k, v in comp.items() if v == v)
        score = (sum(w[k] * v for k, v in comp.items() if v == v) / wsum) if wsum else 0.0

        reasons = []
        decision = "non_match"
        has_name = bool(arr_name[a]) and bool(arr_name[b])
        if id_hit and ((nsim == nsim and nsim >= 0.55) or (d == d and d <= 1.0)
                       or (d != d and nsim == nsim and nsim >= 0.7)):
            decision = "match"
            reasons.append(f"cross-id {id_hit}")
        elif id_hit and d != d and not has_name:
            decision = "review"
            reasons.append(f"cross-id {id_hit} без геометрии/имени")
        elif score >= th["match"] and (nsim == nsim and nsim >= 0.80) and same_country:
            decision = "match"
            reasons.append("высокая оценка + имя + страна")
        elif score >= th["review"]:
            decision = "review"
            reasons.append("неоднозначная пара")
        else:
            continue

        if not same_country and decision == "match":
            decision = "review"
            reasons.append("разные страны (граница?)")

        rows.append({
            "idx1": a, "idx2": b,
            "record_id_1": arr_sid[a], "record_id_2": arr_sid[b],
            "source_id_1": arr_src[a], "source_id_2": arr_src[b],
            "family_1": arr_fam[a], "family_2": arr_fam[b],
            "name_1": arr_name_raw[a], "name_2": arr_name_raw[b],
            "country_1": arr_country[a], "country_2": arr_country[b],
            "fuel_1": arr_fuel[a], "fuel_2": arr_fuel[b],
            "cap_1": cap_a if cap_a == cap_a else np.nan,
            "cap_2": cap_b if cap_b == cap_b else np.nan,
            "distance_km": round(float(d), 3) if d == d else np.nan,
            "name_sim": round(float(nsim), 3) if nsim == nsim else np.nan,
            "tech_agree": tagree,
            "cap_ratio": round(float(cap_score), 3) if cap_score == cap_score else np.nan,
            "id_hit": id_hit,
            "score": round(float(score), 4),
            "decision": decision,
            "reason": "; ".join(reasons),
        })

    pairs = pd.DataFrame(rows)
    # --- 4. Кластеризация ------------------------------------------------ #
    uf = UnionFind(len(df))
    matches = pairs[pairs.decision == "match"].sort_values("score", ascending=False)
    diameter_limit = cfg["matching"]["max_cluster_diameter_km"]
    name_key_count: dict[int, int] = {}
    for r in matches.itertuples():
        uf.union(int(r.idx1), int(r.idx2))
        name_key_count[int(r.idx1)] = name_key_count.get(int(r.idx1), 0) + 1
        name_key_count[int(r.idx2)] = name_key_count.get(int(r.idx2), 0) + 1

    roots = np.array([uf.find(i) for i in range(len(df))])
    clusters = pd.Series(roots, index=df.index).astype("int64")

    # проверка диаметра кластера: разбиваем слишком широкие
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    fuel = df["fuel_type"].to_numpy()
    cluster_ids = pd.Series(-1, index=df.index, dtype="int64")
    next_id = 0

    def limit_for(f: str) -> float:
        if isinstance(diameter_limit, dict):
            return float(diameter_limit.get(f, diameter_limit.get("default", 5.0)))
        return float(diameter_limit)

    lim_arr = np.array([limit_for(f) for f in fuel])
    for _, members in clusters.groupby(clusters).groups.items():
        members = np.array(sorted(members))
        remaining = list(members)
        while remaining:
            # затравочная запись: с координатами и максимальным числом связей
            seed = max(
                remaining,
                key=lambda m: (
                    int(not pd.isna(lat[m])),
                    name_key_count.get(m, 0),
                    -int(m),
                ),
            )
            grp = [seed]
            for m in remaining:
                if m == seed:
                    continue
                if pd.isna(lat[seed]) or pd.isna(lat[m]):
                    if df.at[seed, "name_norm"] and df.at[seed, "name_norm"] == df.at[m, "name_norm"]:
                        grp.append(m)
                    continue
                d = float(haversine_km_vec(lat[seed], lon[seed], lat[m], lon[m]))
                if d <= float(max(lim_arr[seed], lim_arr[m])):
                    grp.append(m)
            for m in grp:
                cluster_ids[m] = next_id
            grp_set = set(grp)
            remaining = [m for m in remaining if m not in grp_set]
            next_id += 1

    clusters_out = pd.DataFrame({
        "source_record_id": df["source_record_id"],
        "cluster_id": cluster_ids.to_numpy(),
    })
    clusters_out.to_parquet(inter / "clusters.parquet", index=False)

    # --- 5. Артефакты ---------------------------------------------------- #
    cols = ["record_id_1", "record_id_2", "source_id_1", "source_id_2", "family_1",
            "family_2", "name_1", "name_2", "country_1", "country_2", "fuel_1",
            "fuel_2", "cap_1", "cap_2", "distance_km", "name_sim", "tech_agree",
            "cap_ratio", "id_hit", "score", "decision", "reason"]
    write_csv(pairs[cols] if len(pairs) else pd.DataFrame(columns=cols),
              rep / "entity_matches.csv")
    review = pairs[pairs.decision == "review"]
    write_csv(review[cols] if len(review) else pd.DataFrame(columns=cols),
              rep / "dedup_review.csv")

    multi = clusters_out.groupby("cluster_id").size()
    return {
        "pairs_evaluated": int(len(pairs)),
        "matches": int((pairs.decision == "match").sum()) if len(pairs) else 0,
        "review": int(len(review)),
        "clusters": int(multi.size),
        "clusters_multi_record": int((multi > 1).sum()),
        "records": int(len(df)),
        "records_merged": int(multi[multi > 1].sum()) if len(multi) else 0,
    }
