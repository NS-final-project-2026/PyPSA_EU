"""Merge geographic generation and load datasets with an existing graph.

Run from the repository root: python src/merge_datasets.py --help
Input CSVs are never modified. The consumer schema and units must be known.
Outputs: Data/merged (original model) and Data/normalized (balanced model).
"""
from pathlib import Path
import argparse
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pycountry
import networkx as nx
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
if ROOT.name == 'src':
    ROOT = ROOT.parent


def key(s):
    return ''.join(c for c in str(s).casefold() if c.isalnum())


def find_column(columns, requested, aliases, optional=False):
    if requested:
        if requested not in columns:
            raise ValueError(f'Column {requested!r} not found. Available: {list(columns)}')
        return requested
    for alias in aliases:
        matches = [c for c in columns if key(c) == key(alias)]
        if len(matches) == 1:
            return matches[0]
    if optional:
        return None
    raise ValueError(f'Cannot identify column {aliases[0]!r}. Available: {list(columns)}. Use CLI options.')


@lru_cache(maxsize=512)
def country_code(value):
    value = value.strip()
    aliases = {'UK': 'GB', 'EL': 'GR', 'XK': 'XK', 'KOSOVO': 'XK',
               'CZECH REPUBLIC': 'CZ', 'TURKEY': 'TR', 'GREAT BRITAIN': 'GB',
               'KOSOVO (UNSCR 1244)': 'XK'}
    if value.upper() in aliases:
        return aliases[value.upper()]
    try:
        return pycountry.countries.lookup(value).alpha_2
    except LookupError:
        return ''


def countries(series):
    return series.fillna('').astype(str).map(country_code).to_numpy()


def xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(lat)*np.cos(lon),
                            np.cos(lat)*np.sin(lon), np.sin(lat)))


def valid_coords(lat, lon):
    return np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat)<=90) & (np.abs(lon)<=180)


def num(s):
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=float)


def read_grid(path, **kwargs):
    return pd.read_csv(path, quotechar="'", dtype={'bus_id': str, 'bus0': str, 'bus1': str}, **kwargs)


class SpatialIndex:
    def __init__(self, nodes):
        self.trees = {}
        eligible = nodes.loc[~nodes['is_virtual']]
        for country, group in eligible.groupby('country_code'):
            if not country:
                continue
            # Stable order also makes identical coordinates reproducible.
            group = group.sort_values('bus_id')
            inds = group.index.to_numpy()
            self.trees[country] = (cKDTree(xyz(group.y.to_numpy(), group.x.to_numpy())), inds)

    def assign(self, lat, lon, codes):
        indices = np.full(len(lat), -1, dtype=int)
        distances = np.full(len(lat), np.nan)
        valid = valid_coords(lat, lon)
        for country in np.unique(codes[valid]):
            if country not in self.trees:
                continue
            mask = valid & (codes == country)
            tree, inds = self.trees[country]
            d, j = tree.query(xyz(lat[mask], lon[mask]))
            indices[mask] = inds[j]
            distances[mask] = 2*6371.0088*np.arcsin(np.clip(d/2, 0, 1))
        return indices, distances


class Boundaries:
    """Optional country lookup when the consumer CSV has no country column."""
    def __init__(self, path, column):
        import geopandas as gpd
        self.gpd = gpd
        data = gpd.read_file(path).to_crs('EPSG:4326')
        col = find_column(data.columns, column, ['ISO_A2','iso2','ISO_A3','ADM0_A3','country_code','country','ADMIN','NAME','name'])
        data['code'] = countries(data[col])
        self.data = data.loc[data.code.ne(''), ['code','geometry']].dissolve(by='code').reset_index()
        if self.data.empty:
            raise ValueError('No valid country codes in boundary file.')

    def lookup(self, lat, lon):
        valid = valid_coords(lat, lon)
        codes = np.full(len(lat), '', dtype=object)
        pts = self.gpd.GeoDataFrame(index=np.flatnonzero(valid), geometry=self.gpd.points_from_xy(lon[valid],lat[valid]), crs='EPSG:4326')
        joined = self.gpd.sjoin(pts, self.data, how='left', predicate='intersects')
        # Do not silently choose a country for ambiguous border points.
        one = joined.dropna(subset=['code']).groupby(level=0).code.agg(lambda s: s.iloc[0] if s.nunique()==1 else '')
        codes[one.index.to_numpy(dtype=int)] = one.to_numpy()
        return codes.astype(str)


class Aggregator:
    def __init__(self, n):
        self.total = np.zeros(n)
        self.count = np.zeros(n, dtype=np.int64)
        self.stats = dict(rows=0, mapped_rows=0, invalid_values=0, unmapped_rows=0,
                          valid_input_mw=0., mapped_mw=0., unmapped_mw=0.)

    def add(self, values, indices):
        valid = np.isfinite(values) & (values >= 0)
        mapped = valid & (indices >= 0)
        missing = valid & (indices < 0)
        self.total += np.bincount(indices[mapped], weights=values[mapped], minlength=len(self.total))
        self.count += np.bincount(indices[mapped], minlength=len(self.total))
        for k, v in [('rows',len(values)),('mapped_rows',mapped.sum()),('invalid_values',(~valid).sum()),('unmapped_rows',missing.sum()),('valid_input_mw',values[valid].sum()),('mapped_mw',values[mapped].sum()),('unmapped_mw',values[missing].sum())]:
            self.stats[k] += v.item() if hasattr(v,'item') else v

    def validate(self):
        s = self.stats
        if not np.isclose(self.total.sum(), s['mapped_mw'], rtol=1e-10, atol=1e-7):
            raise RuntimeError('Aggregation conservation check failed.')
        if not np.isclose(s['valid_input_mw'], s['mapped_mw']+s['unmapped_mw'], rtol=1e-10, atol=1e-7):
            raise RuntimeError('Input conservation check failed.')
        if s['rows'] != s['mapped_rows']+s['invalid_values']+s['unmapped_rows']:
            raise RuntimeError('Row accounting check failed.')


UNITS = {'MW': 1., 'kW': .001, 'W': .000001,
         'MWh/year': 1/8760, 'kWh/year': .001/8760, 'GWh/year': 1000/8760}


def infer_unit(column):
    # Only explicit unit labels are inferred; generic names need --consumer-unit.
    raw = key(column)
    for suffix, unit in [('mwhyear','MWh/year'), ('mwh2019','MWh/year'), ('kwhyear','kWh/year'), ('kwh2019','kWh/year'), ('gwhyear','GWh/year'), ('gwh2019','GWh/year'), ('mw','MW'), ('kw','kW')]:
        if raw.endswith(suffix):
            return unit
    raise ValueError(f'Units of {column!r} are not explicit. Specify --consumer-unit after checking the data documentation.')


def save_normalized_dataset(nodes, edges, graph, data, exclude_countries=()):
    """Export the country-filtered, globally balanced model from mapped data.

    Same coverage criterion as network_graph_visualization.ipynb: a country
    needs at least one valid mapped generation and consumption record.
    No spatial assignment is repeated, and the original graph is not modified.
    """
    # Match the notebook's treatment of country codes and missing coverage.
    codes = nodes.country_code.astype('string').str.strip().str.upper().fillna('')
    coverage = nodes.assign(country_code=codes).groupby('country_code').agg(
        n_powerplants=('n_powerplants', 'sum'),
        n_consumers=('n_consumers', 'sum'),
        generation_mw=('generation_mw', 'sum'),
        consumption_mw=('consumption_mw', 'sum'),
    )
    excluded = {c.strip().upper() for c in exclude_countries}
    coverage['included'] = ((coverage.n_powerplants > 0) &
                            (coverage.n_consumers > 0) &
                            (coverage.index != '') &
                            ~coverage.index.isin(excluded))
    selected = coverage.index[coverage.included].tolist()
    norm_nodes = nodes.loc[codes.isin(selected)].copy()
    G_total = float(norm_nodes.generation_mw.sum())
    L_total = float(norm_nodes.consumption_mw.sum())
    if not np.isfinite([G_total, L_total]).all() or G_total <= 0 or L_total <= 0:
        raise ValueError('No sufficient mapped generation and consumption in selected countries.')
    alpha = L_total / G_total
    if alpha > 1:
        print('WARNING: alpha > 1; normalized generation exceeds installed capacity.', flush=True)

    # Keep nominal values for reference. The standard fields in the NEW
    # dataset describe the normalized model, including GraphML's weight.
    norm_nodes['generation_nominal_mw'] = norm_nodes['generation_mw']
    norm_nodes['weight_nominal_mw'] = norm_nodes['weight_mw']
    norm_nodes['generation_mean_mw'] = alpha * norm_nodes['generation_nominal_mw']
    norm_nodes['weight_mean_mw'] = norm_nodes['generation_mean_mw'] - norm_nodes['consumption_mw']
    norm_nodes['generation_mw'] = norm_nodes['generation_mean_mw']
    norm_nodes['weight_mw'] = norm_nodes['weight_mean_mw']
    residual = float(norm_nodes.weight_mw.sum())
    tolerance = max(1e-7, 1e-10 * L_total)
    if abs(residual) > tolerance:
        raise RuntimeError('Normalized global balance check failed.')
    if (norm_nodes.loc[norm_nodes.is_virtual, ['generation_mw', 'consumption_mw', 'weight_mw']] != 0).any().any():
        raise RuntimeError('Virtual nodes must remain transit-only after normalization.')

    # Induced subgraph: keep all buses of selected countries and only edges
    # with both endpoints retained, including parallel and cross-border edges.
    ids = set(norm_nodes.bus_id)
    norm_edges = edges.loc[edges.bus0.isin(ids) & edges.bus1.isin(ids)].copy()
    norm_graph = graph.subgraph(ids).copy()
    for r in norm_nodes.itertuples(index=False):
        norm_graph.nodes[r.bus_id].update(
            weight=float(r.weight_mw),
            weight_mw=float(r.weight_mw),
            generation_mw=float(r.generation_mw),
            generation_nominal_mw=float(r.generation_nominal_mw),
            generation_mean_mw=float(r.generation_mean_mw),
            weight_nominal_mw=float(r.weight_nominal_mw),
            weight_mean_mw=float(r.weight_mean_mw),
            consumption_mw=float(r.consumption_mw),
            country_code=str(r.country_code),
        )
    norm_graph.graph.update(normalization_factor=float(alpha), model='globally_normalized')
    if (norm_graph.number_of_nodes() != len(norm_nodes) or
            norm_graph.number_of_edges() != len(norm_edges)):
        raise RuntimeError('Normalized subgraph topology check failed.')
    # Edge weights are inherited unchanged from the original graph.
    for r in norm_edges.itertuples(index=False):
        if norm_graph[r.bus0][r.bus1][r.edge_id]['weight'] != float(r.capacity_mw):
            raise RuntimeError('Edge capacity changed during normalization.')

    report = dict(
        normalization_factor=float(alpha),
        included_countries=selected,
        excluded_countries=coverage.index[~coverage.included].tolist(),
        manually_excluded_countries=sorted(excluded),
        coverage_rule='at least one valid mapped generation and consumption record per country',
        nodes=len(norm_nodes), edges=len(norm_edges),
        virtual_nodes=int(norm_nodes.is_virtual.sum()),
        generation_nominal_mw=G_total,
        generation_mean_mw=float(norm_nodes.generation_mean_mw.sum()),
        consumption_mw=L_total,
        balance_mw=residual,
        alpha_exceeds_one=bool(alpha > 1),
        graph_type='undirected multigraph',
        model_assumption='uniform relative generation; no losses or external exchanges',
    )
    out = data / 'normalized'
    out.mkdir(parents=True, exist_ok=True)
    norm_nodes.to_csv(out / 'nodes.csv', index=False)
    norm_edges.to_csv(out / 'edges.csv', index=False)
    nx.write_graphml(norm_graph, out / 'graph.graphml')
    coverage.to_csv(out / 'country_coverage.csv')
    (out / 'merge_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'Saved normalized dataset to {out}')


def main():

    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument('--root', type=Path, default=ROOT)

    p.add_argument('--consumer-lat', default='latitude')
    p.add_argument('--consumer-lon', default='longitude')
    p.add_argument('--consumer-country', default='country')
    p.add_argument('--consumer-value', default='final_demand_mw')
    p.add_argument('--consumer-unit', default='MW')
    p.add_argument('--consumer-sep', default=',')

    p.add_argument('--boundaries', type=Path)
    p.add_argument('--boundary-country')
    p.add_argument('--chunksize', type=int, default=200_000)
    p.add_argument('--power-factor', type=float, default=1.0)

    p.add_argument('--exclude-countries', nargs='*', default=[],
                   help='ISO alpha-2 country codes to exclude from normalized dataset only.')

    args = p.parse_args()
    if not (0 < args.power_factor <= 1) or args.chunksize <= 0:
        p.error('Power factor must be in (0,1] and chunksize positive.')
    data = args.root / 'Data'
    grid = data / 'grid'
    consumers = data / 'consumers' / 'consumers_eu_2019.csv'
    with consumers.open('rb') as f:
        if f.read(50).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError('Consumer CSV is a Git LFS pointer. Run git lfs pull locally.')
    header = pd.read_csv(consumers, sep=args.consumer_sep, nrows=0).columns
    clat = find_column(header, args.consumer_lat, ['lat','latitude','y'])
    clon = find_column(header, args.consumer_lon, ['lon','longitude','lng','x'])
    ccountry = find_column(header, args.consumer_country, ['country','country_code','iso2','iso_a2','iso3','iso_a3','cntr_code'], optional=True)
    cvalue = find_column(header, args.consumer_value, ['consumption_mwh_year','consumption_mwh_2019','consumption_kwh_year','consumption_kwh_2019','consumption_gwh_year','consumption_mw','load_mw','demand_mw','consumption','load','demand'])
    unit = args.consumer_unit or infer_unit(cvalue)
    boundary = None
    if not ccountry:
        boundary_path = args.boundaries or args.root / 'src/powerplant_map_code/europe_boundaries.geojson'
        boundary = Boundaries(boundary_path, args.boundary_country)

    nodes = read_grid(grid / 'buses.csv')
    if nodes.bus_id.isna().any() or nodes.bus_id.duplicated().any():
        raise ValueError('Missing or duplicated bus IDs.')
    nodes['is_virtual'] = nodes.bus_id.str.contains('virtual_', case=False, regex=False)
    nodes['country_code'] = countries(nodes.country)
    nodes['x'], nodes['y'] = num(nodes.x), num(nodes.y)
    if not valid_coords(nodes.y.to_numpy(), nodes.x.to_numpy()).all():
        raise ValueError('Invalid grid coordinates.')
    index = SpatialIndex(nodes)
    gen, load = Aggregator(len(nodes)), Aggregator(len(nodes))

    plants = pd.read_csv(data/'powerplants'/'powerplants.csv', usecols=['lat','lon','Country','Capacity'])
    indices, _ = index.assign(num(plants.lat), num(plants.lon), countries(plants.Country))
    gen.add(num(plants.Capacity), indices)
    print(f'Generation: {gen.stats["mapped_rows"]:,} mapped', flush=True)
    cols = list(dict.fromkeys([clat,clon,cvalue]+([ccountry] if ccountry else [])))
    for block, chunk in enumerate(pd.read_csv(consumers, sep=args.consumer_sep, usecols=cols, chunksize=args.chunksize),1):
        lat, lon = num(chunk[clat]), num(chunk[clon])
        codes = countries(chunk[ccountry]) if ccountry else boundary.lookup(lat,lon)
        indices, _ = index.assign(lat, lon, codes)
        load.add(num(chunk[cvalue])*UNITS[unit], indices)
        print(f'Consumption: {load.stats["rows"]:,} rows processed', flush=True)
    gen.validate(); load.validate()
    nodes['generation_mw'] = gen.total
    nodes['consumption_mw'] = load.total
    nodes['weight_mw'] = gen.total - load.total
    nodes['n_powerplants'] = gen.count
    nodes['n_consumers'] = load.count
    if (nodes.loc[nodes.is_virtual,['generation_mw','consumption_mw']] != 0).any().any():
        raise RuntimeError('Virtual nodes must remain transit-only.')

    edges = []
    for filename, id_col, cap_col in [('lines.csv','line_id','s_nom'),('links.csv','link_id','p_nom'),('transformers.csv','transformer_id','s_nom'),('converters.csv','converter_id','p_nom')]:
        e = read_grid(grid/filename, usecols=[id_col,'bus0','bus1',cap_col]).rename(columns={id_col:'source_id',cap_col:'nominal_capacity'})
        e['edge_type'] = filename.removesuffix('.csv')
        e['edge_id'] = e.edge_type+':'+e.source_id.astype(str)
        e['capacity_mw'] = num(e.nominal_capacity) * (args.power_factor if cap_col=='s_nom' else 1.)
        edges.append(e)
    edges = pd.concat(edges,ignore_index=True)
    if edges.edge_id.duplicated().any() or not np.isfinite(edges.capacity_mw).all() or (edges.capacity_mw < 0).any():
        raise ValueError('Invalid or duplicate edge capacities/IDs.')
    ids = set(nodes.bus_id)
    if not set(edges.bus0).union(edges.bus1).issubset(ids):
        raise ValueError('Edge refers to a nonexistent bus.')

    # Keep parallel branches individually. The graph is undirected by assumption.
    graph = nx.MultiGraph()
    for r in nodes.itertuples(index=False):
        graph.add_node(r.bus_id, weight=float(r.weight_mw), generation_mw=float(r.generation_mw), consumption_mw=float(r.consumption_mw), is_virtual=bool(r.is_virtual))
    for r in edges.itertuples(index=False):
        graph.add_edge(r.bus0,r.bus1,key=r.edge_id,weight=float(r.capacity_mw),edge_type=r.edge_type)
    if graph.number_of_nodes()!=len(nodes) or graph.number_of_edges()!=len(edges):
        raise RuntimeError('Topology preservation check failed.')
    out = data/'merged'; out.mkdir(parents=True,exist_ok=True)
    nodes.to_csv(out/'nodes.csv',index=False)
    edges.to_csv(out/'edges.csv',index=False)
    nx.write_graphml(graph,out/'graph.graphml')
    report = dict(generation=gen.stats, consumption=load.stats, nodes=len(nodes), edges=len(edges), virtual_nodes=int(nodes.is_virtual.sum()), consumer_column=cvalue, consumer_unit=unit, power_factor=args.power_factor, generation_temporal_filter=None, graph_type='undirected multigraph')
    (out/'merge_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print(f'Saved to {out}')
    save_normalized_dataset(nodes, edges, graph, data, args.exclude_countries)


if __name__ == '__main__':
    main()
