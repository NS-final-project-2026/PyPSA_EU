"""Карты электростанций из powerplants.csv. Python 3.10+.

pip install pandas numpy matplotlib pyproj
python src/powerplant_map_code/plot_powerplants.py
python src/powerplant_map_code/plot_powerplants.py --scope eu
"""
from pathlib import Path
import argparse
import re
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from map_settings import COMMON_COUNTRIES, MAP_EXTENT, COUNTRY_CODES

import numpy as np
import pandas as pd
import matplotlib
# Backend Matplotlib не меняется при импорте.
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, FuncFormatter
from pyproj import Transformer
from consumers import load_country_boundaries

EU = set('Austria Belgium Bulgaria Croatia Cyprus Czechia Denmark Estonia Finland France Germany Greece Hungary Ireland Italy Latvia Lithuania Luxembourg Malta Netherlands Poland Portugal Romania Slovakia Slovenia Spain Sweden'.split())
# Названия категорий из Fueltype; отдельный цвет используется на общей карте.
FUELS = {
    'Solar': ('Solar power', '#e5a000'),
    'Wind': ('Wind power', '#218cc0'),
    'Hydro': ('Hydropower', '#173f91'),
    'Natural Gas': ('Natural gas', '#df5836'),
    'Nuclear': ('Nuclear power', '#8f42b5'),
    'Hard Coal': ('Hard coal', '#222222'),
    'Lignite': ('Lignite', '#865533'),
    'Oil': ('Oil', '#b82d4e'),
    'Biogas': ('Biogas', '#389e54'),
    'Solid Biomass': ('Solid biomass', '#6a822a'),
    'Waste': ('Waste', '#b05e91'),
    'Geothermal': ('Geothermal power', '#e47815'),
    'Battery': ('Batteries', '#16a69b'),
    'Hydrogen Storage': ('Hydrogen storage', '#756be8'),
    'Heat Storage': ('Heat storage', '#c09871'),
    'Mechanical Storage': ('Mechanical storage', '#597485'),
    'Other': ('Other', '#909090'),
}


def load_plants(path, scope, year):
    """Одна строка CSV = одна точка. Не агрегируем и не додумываем мощность."""
    columns = ['Fueltype', 'Country', 'Capacity', 'lat', 'lon', 'DateIn', 'DateOut']
    df = pd.read_csv(path, usecols=columns)
    df["country_code"] = df["Country"].map(COUNTRY_CODES)
    df = df.loc[df["country_code"].isin(COMMON_COUNTRIES)].copy()
    if scope == 'eu':
        df = df[df['Country'].isin(EU)]
    for col in ['Capacity', 'lat', 'lon', 'DateIn', 'DateOut']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    if year is not None:
        # Если год отсутствует, запись сохраняем: статус неизвестен.
        df = df[(df.DateIn.isna() | (df.DateIn <= year)) &
                (df.DateOut.isna() | (df.DateOut > year))]
    valid = (df.lat.between(-90, 90) & df.lon.between(-180, 180))
    print(f'Записей без допустимых координат: {(~valid).sum():,}')
    df = df.loc[valid].copy()
    if df.empty:
        raise ValueError('После фильтрации не осталось записей.')
    df['Fueltype'] = df.Fueltype.fillna('Other')
    df['Capacity'] = df.Capacity.where(np.isfinite(df.Capacity) & (df.Capacity > 0))
    # WGS84 (градусы) -> ETRS89 / LAEA Europe (метры).
    transform = Transformer.from_crs('EPSG:4326', 'EPSG:3035', always_xy=True)
    df['x'], df['y'] = transform.transform(df.lon.to_numpy(), df.lat.to_numpy())
    valid = np.isfinite(df.x) & np.isfinite(df.y)
    if not valid.all():
        print(f'Не удалось спроецировать записей: {(~valid).sum():,}')
        df = df.loc[valid].copy()
    if df.empty:
        raise ValueError('Нет записей с проецируемыми координатами.')
    # Отрисовка от малых к крупным: большие объекты не скрываются под мелкими.
    return df.sort_values('Capacity', na_position='first'), transform


def get_extent(df):
    """Общий кадр для карт потребления и электростанций."""
    return MAP_EXTENT


def load_boundaries(path):
    """Загрузить те же границы и точки подписей GISCO, что и в consumers_analysis.

    path — папка кэша. Старый путь к GeoJSON поддерживается для совместимости
    с существующим интерфейсом PowerplantsMap; используется общий кэш проекта.
    """
    cache_dir = Path(path)
    if cache_dir.suffix:
        cache_dir = Path(__file__).resolve().parents[2] / 'Data' / 'boundaries'
    segments, labels = load_country_boundaries(cache_dir)
    return {'segments': segments, 'labels': labels}


def size_function(p, norm, max_size=36, min_size=0.22):
    """s в scatter — площадь маркера в типографских пунктах², не радиус."""
    z = np.clip(np.asarray(norm(np.asarray(p, dtype=float))), 0, 1)
    return min_size + (max_size - min_size) * z**3.0


def fmt(p):
    return f'{p:g}'


# Локальная светлая тема: не зависит от настроек IDE или ноутбука.
LIGHT_STYLE = {
    'figure.facecolor': 'white',
    'figure.edgecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#222222',
    'axes.titlecolor': '#222222',
    'text.color': '#222222',
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'legend.labelcolor': '#222222',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',
    'savefig.transparent': False,
    'savefig.bbox': None,
    'font.family': 'DejaVu Sans',
    'font.size': 10,
}


def set_legend_text_color(legend):
    """Явный цвет всех подписей, включая заголовок легенды."""
    legend.get_title().set_color('black')
    for text in legend.get_texts():
        text.set_color('black')
    return legend


def size_legend(ax, norm, unknown=False, y=0.26):
    # Легенда использует ту же функцию размера, что и сама карта.
    values = [10.0**k for k in range(-2, 5) if norm.vmin <= 10.0**k <= norm.vmax]
    if len(values) < 2:
        values = [norm.vmin, norm.vmax]
    handles = [Line2D([], [], linestyle='', marker='o', color='#4c4c4c',
                      markersize=np.sqrt(size_function([p], norm)[0]),
                      label=fmt(p)) for p in values]
    if unknown:
        handles.append(Line2D([], [], linestyle='', marker='x', color='#999999',
                              markersize=4, label='Unknown capacity'))
    legend = ax.legend(handles=handles, title='Installed capacity, MW', loc='upper left',
                       bbox_to_anchor=(0, y), frameon=False, fontsize=9,
                       title_fontsize=10, borderaxespad=0, labelspacing=0.65,
                       labelcolor='black')
    return set_legend_text_color(legend)


def make_canvas(world, extent, transform, title, subtitle):
    """Белый фон, контуры и подписи в том же стиле, что на картах потребления."""
    fig = plt.figure(figsize=(11.5, 11.5), facecolor='white')
    ax = fig.add_axes([0.025, 0.11, 0.68, 0.80])
    side = fig.add_axes([0.72, 0.11, 0.26, 0.80])
    side.set_axis_off()
    ax.add_collection(LineCollection(
        world['segments'], colors='#555555', linewidths=0.45, zorder=3,
    ))
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.set_title(f'{title}\n{subtitle}', fontsize=15, pad=15, color='black')

    for code in COMMON_COUNTRIES:
        if code not in world['labels']:
            continue
        x, y = world['labels'][code]
        if extent[0] <= x <= extent[1] and extent[2] <= y <= extent[3]:
            ax.text(
                x, y, code, ha='center', va='center', fontsize=8,
                color='black', zorder=4, clip_on=True,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.65, pad=0.5),
            )

    # Линейка и её положение совпадают с оформлением карт потребления.
    w, h = extent[1] - extent[0], extent[3] - extent[2]
    candidates = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) * 1000
    candidates = candidates[candidates <= 0.18 * w]
    length = float(candidates[-1]) if len(candidates) else w / 5
    x0, y0 = extent[0] + 0.035 * w, extent[2] + 0.045 * h
    ax.plot([x0, x0 + length], [y0, y0], color='black', lw=3, zorder=5)
    ax.text(x0 + length / 2, y0 + 0.018 * h, f'{length / 1000:g} km',
            ha='center', fontsize=9, color='black', zorder=5)
    return fig, ax, side


def plot_unknown(ax, data):
    missing = data[data.Capacity.isna()]
    if len(missing):
        ax.scatter(missing.x, missing.y, marker='x', s=9, c='#999999',
                   linewidths=0.55, alpha=0.8, zorder=2)


def footer(fig, df, scope, year):
    """Сводка, статус дат и источник границ; весь текст на рисунке — английский."""
    total = df.Capacity.sum(min_count=1)
    power_text = f'{total / 1000:,.2f} GW' if pd.notna(total) else 'unknown'
    info = (f'Records: {len(df):,}  ·  Known installed capacity: {power_text}'
            f'  ·  Missing capacity: {df.Capacity.isna().sum():,}')
    fig.text(0.5, 0.065, info, ha='center', fontsize=10, color='black')
    note = ('Selected countries; operating status not verified.' if year is None
            else f'DateIn/DateOut filter: {year}; unknown dates retained.')
    fig.text(0.5, 0.04, note, ha='center', fontsize=9, color='black')
    fig.text(0.5, 0.015,
             'Capacity: powerplants.csv · Boundaries: © EuroGeographics / Eurostat–GISCO 2020',
             ha='center', fontsize=8, color='black')


@matplotlib.rc_context(LIGHT_STYLE)
def plot_type(df, fuel, world, extent, transform, norm, output, dpi, scope, year, cmap):
    part = df[df.Fueltype == fuel]
    name = FUELS.get(fuel, (fuel, '#777777'))[0]
    region = f"{len(COMMON_COUNTRIES)} EU countries"
    fig, ax, side = make_canvas(world, extent, transform, f'{name} · {region}',
                                'Colour and size: installed capacity, MW')
    plot_unknown(ax, part)
    known = part[part.Capacity.notna()]
    ax.scatter(known.x, known.y, c=known.Capacity, s=size_function(known.Capacity, norm),
               cmap=cmap, norm=norm, alpha=0.78, linewidths=0, zorder=1)
    # Общая цветовая шкала для всех категорий.
    cax = fig.add_axes([0.76, 0.40, 0.022, 0.43])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('Installed capacity, MW (logarithmic scale)', fontsize=10, color='black')
    cb.locator = LogLocator(base=10, numticks=8)
    cb.formatter = FuncFormatter(lambda v, _: fmt(v))
    cb.update_ticks()
    cb.ax.tick_params(labelsize=9, colors='black')
    cb.ax.yaxis.get_offset_text().set_color('black')
    cb.outline.set_edgecolor('#333333')
    size_legend(side, norm, part.Capacity.isna().any(), y=0.29)
    footer(fig, part, scope, year)
    slug = re.sub(r'[^a-z0-9]+', '_', fuel.lower()).strip('_') or 'unknown'
    path = output / f'powerplants_{slug}.png'
    fig.savefig(path, dpi=dpi, facecolor='white', edgecolor='white', transparent=False, bbox_inches=None)
    plt.close(fig)
    return path


@matplotlib.rc_context(LIGHT_STYLE)
def plot_all(df, world, extent, transform, norm, output, dpi, scope, year, palette):
    region = f"{len(COMMON_COUNTRIES)} EU countries"
    fig, ax, side = make_canvas(world, extent, transform, f'All energy facilities · {region}',
                                'Colour: facility type · Size: installed capacity, MW')
    # Один scatter, а не цикл по типам, чтобы сохранить глобальный порядок по мощности.
    known = df[df.Capacity.notna()]
    ax.scatter(known.x, known.y, c=known.Fueltype.map(palette),
               s=size_function(known.Capacity, norm), alpha=0.70, linewidths=0, zorder=1)
    missing = df[df.Capacity.isna()]
    if len(missing):
        ax.scatter(missing.x, missing.y, c=missing.Fueltype.map(palette),
                   s=9, marker='x', linewidths=0.65, alpha=0.85, zorder=2)
    handles = [Line2D([], [], linestyle='', marker='o', color=palette[fuel], markersize=5,
                      label=f'{FUELS.get(fuel, (fuel,))[0]}') for fuel in palette]
    legend = side.legend(handles=handles, title='Facility type', loc='upper left', frameon=False,
                         bbox_to_anchor=(0, 1), borderaxespad=0, fontsize=9, title_fontsize=10,
                         labelspacing=0.55, handletextpad=0.5, labelcolor='black')
    set_legend_text_color(legend)
    side.add_artist(legend)
    size_legend(side, norm, df.Capacity.isna().any(), y=0.43 if len(handles) >= 15 else 0.55)
    footer(fig, df, scope, year)
    path = output / 'powerplants_all.png'
    fig.savefig(path, dpi=dpi, facecolor='white', edgecolor='white', transparent=False, bbox_inches=None)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument('csv', type=Path, nargs='?', default=project_root / 'Data' / 'powerplants' / 'powerplants.csv')
    parser.add_argument('--output', type=Path, default=project_root / 'maps' / 'powerplants')
    parser.add_argument('--boundaries', type=Path, default=project_root / 'Data' / 'boundaries',
                        help='Папка кэша границ и подписей GISCO')
    parser.add_argument('--scope', choices=['all', 'eu'], default='all')
    parser.add_argument('--year', type=int, default=None)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--cmap', default='viridis')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    df, transform = load_plants(args.csv, args.scope, args.year)
    known = df.Capacity.dropna()
    if known.empty:
        raise ValueError('Нет известных положительных мощностей для логарифмической шкалы.')
    # Границы — фактический минимум и максимум всей выбранной совокупности.
    vmin, vmax = known.min(), known.max()
    if vmin == vmax:
        vmin, vmax = vmin / 10, vmax * 10
    norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
    extent = get_extent(df)
    world = load_boundaries(args.boundaries)
    fuels = [f for f in FUELS if f in set(df.Fueltype)] + sorted(set(df.Fueltype) - set(FUELS))
    palette = {f: FUELS[f][1] if f in FUELS else matplotlib.colors.to_hex(plt.get_cmap('tab20')(i % 20))
               for i, f in enumerate(fuels)}
    plot_all(df, world, extent, transform, norm, args.output, args.dpi, args.scope, args.year, palette)
    for fuel in fuels:
        plot_type(df, fuel, world, extent, transform, norm, args.output, args.dpi, args.scope, args.year, args.cmap)
        print(f'Готово: {fuel}', flush=True)
    print(f'Сохранено {len(fuels)+1} PNG в {args.output.resolve()}')


if __name__ == '__main__':
    main()