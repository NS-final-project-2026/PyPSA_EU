"""Карты электростанций из powerplants.csv. Python 3.10+.

pip install pandas numpy matplotlib geopandas pyproj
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
import geopandas as gpd
import matplotlib
# Backend Matplotlib не меняется при импорте.
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, FuncFormatter
from pyproj import Transformer
from shapely.geometry import box

EU = set('Austria Belgium Bulgaria Croatia Cyprus Czechia Denmark Estonia Finland France Germany Greece Hungary Ireland Italy Latvia Lithuania Luxembourg Malta Netherlands Poland Portugal Romania Slovakia Slovenia Spain Sweden'.split())
# Названия категорий из Fueltype; отдельный цвет используется на общей карте.
FUELS = {
    'Solar': ('Солнечная энергетика', '#e5a000'),
    'Wind': ('Ветроэнергетика', '#218cc0'),
    'Hydro': ('Гидроэнергетика', '#173f91'),
    'Natural Gas': ('Природный газ', '#df5836'),
    'Nuclear': ('Атомная энергетика', '#8f42b5'),
    'Hard Coal': ('Каменный уголь', '#222222'),
    'Lignite': ('Бурый уголь', '#865533'),
    'Oil': ('Нефтепродукты', '#b82d4e'),
    'Biogas': ('Биогаз', '#389e54'),
    'Solid Biomass': ('Твёрдая биомасса', '#6a822a'),
    'Waste': ('Отходы', '#b05e91'),
    'Geothermal': ('Геотермальная энергетика', '#e47815'),
    'Battery': ('Аккумуляторы', '#16a69b'),
    'Hydrogen Storage': ('Хранение водорода', '#756be8'),
    'Heat Storage': ('Тепловые накопители', '#c09871'),
    'Mechanical Storage': ('Механические накопители', '#597485'),
    'Other': ('Прочее', '#909090'),
}
# Положения подписей стран (долгота, широта), не координаты станций.
LABELS = {'PT':(-8,39.6),'ES':(-3.7,40.2),'FR':(2.4,46.6),'IE':(-8,53.3),
          'GB':(-2.8,54.7),'BE':(4.5,50.7),'NL':(5.5,52.4),'LU':(6.1,49.7),
          'DE':(10.3,51.2),'DK':(9.5,56.2),'NO':(10,62.5),'SE':(16,63),
          'FI':(26,64.7),'EE':(25.5,58.7),'LV':(25,57),'LT':(24,55.3),
          'PL':(19.2,52.1),'CZ':(15.5,49.8),'SK':(19.3,48.7),'AT':(14,47.6),
          'CH':(8.3,46.8),'IT':(12,43.2),'SI':(14.8,46.1),'HR':(16.2,45.4),
          'HU':(19.4,47.2),'RO':(25,45.8),'BG':(25.2,42.7),'GR':(22.5,39.4),
          'CY':(33.1,35.1),'MT':(14.4,35.9),'UA':(31.3,49),'MD':(28.6,47.1),
          'RS':(20.8,44.1),'BA':(17.8,44.1),'AL':(20,41.1),'ME':(19.3,42.7),
          'MK':(21.7,41.6),'IS':(-19,65),'TR':(33,39),'BY':(28,53.5)}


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
    world = gpd.read_file(path).to_crs('EPSG:4326')
    # Обрезаем мировой слой до региона, чтобы не проектировать антиподы.
    world = gpd.clip(world, box(-70, 24, 55, 85))
    return world.to_crs('EPSG:3035')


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
    legend.get_title().set_color('#222222')
    for text in legend.get_texts():
        text.set_color('#222222')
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
                              markersize=4, label='Нет данных'))
    legend = ax.legend(handles=handles, title='Размер точки, МВт', loc='upper left',
                       bbox_to_anchor=(0, y), frameon=False, fontsize=9,
                       title_fontsize=10, borderaxespad=0, labelspacing=0.65,
                       labelcolor='#222222')
    return set_legend_text_color(legend)


def make_canvas(world, extent, transform, title, subtitle):
    fig = plt.figure(figsize=(11.5, 11), facecolor='white')
    ax = fig.add_axes([0.025, 0.075, 0.68, 0.83])
    side = fig.add_axes([0.72, 0.075, 0.26, 0.83]); side.axis('off')
    world.plot(ax=ax, facecolor='#fafafa', edgecolor='#777777', linewidth=0.42, zorder=1)
    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_aspect('equal')
    ax.set_axis_off()
    for code, (lon, lat) in LABELS.items():
        if code not in COMMON_COUNTRIES:
            continue
        x, y = transform.transform(lon, lat)
        if extent[0] < x < extent[1] and extent[2] < y < extent[3]:
            ax.text(x, y, code, ha='center', va='center', fontsize=7.5,
                    color='#414141', zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.3, foreground='white', alpha=0.9)])
    # Масштабная линейка в метрах проекции (локальный масштаб приближённый).
    w, h = extent[1]-extent[0], extent[3]-extent[2]
    x0, y0 = extent[0]+0.045*w, extent[2]+0.05*h
    ax.plot([x0, x0+500_000], [y0, y0], color='#333333', lw=2.4, zorder=6)
    ax.text(x0+250_000, y0+0.018*h, '≈ 500 км', ha='center', fontsize=9, color='#222222', zorder=6)
    fig.text(0.365, 0.965, title, ha='center', va='top', fontsize=19, weight='semibold', color='#222222')
    fig.text(0.365, 0.925, subtitle, ha='center', va='top', fontsize=11, color='#505050')
    return fig, ax, side


def plot_unknown(ax, data):
    missing = data[data.Capacity.isna()]
    if len(missing):
        ax.scatter(missing.x, missing.y, marker='x', s=9, c='#999999',
                   linewidths=0.55, alpha=0.8, zorder=2)


def footer(fig, df, scope, year):
    total = df.Capacity.sum(min_count=1)
    power_text = f'{total/1000:,.2f} ГВт' if pd.notna(total) else 'нет данных'
    info = (f'Записей: {len(df):,}  |  Сумма известных мощностей: {power_text}'
            f'  |  Без мощности: {df.Capacity.isna().sum():,}')
    fig.text(0.035, 0.048, info, fontsize=10, color='#383838')
    note = 'Выбранные страны; статус не проверялся.' if year is None else f'Фильтр по DateIn / DateOut на {year} год; неизвестные даты сохранены.'
    fig.text(0.035, 0.025, note + '  |  Проекция EPSG:3035; границы: Natural Earth (по умолчанию).', fontsize=8.5, color='#666666')


@matplotlib.rc_context(LIGHT_STYLE)
def plot_type(df, fuel, world, extent, transform, norm, output, dpi, scope, year, cmap):
    part = df[df.Fueltype == fuel]
    name = FUELS.get(fuel, (fuel, '#777777'))[0]
    region = f"{len(COMMON_COUNTRIES)} стран ЕС"
    fig, ax, side = make_canvas(world, extent, transform, f'{name} — {region}',
                                'Цвет и размер точки: мощность, МВт')
    plot_unknown(ax, part)
    known = part[part.Capacity.notna()]
    ax.scatter(known.x, known.y, c=known.Capacity, s=size_function(known.Capacity, norm),
               cmap=cmap, norm=norm, alpha=0.78, linewidths=0, zorder=3)
    # Общая цветовая шкала для всех категорий.
    cax = fig.add_axes([0.76, 0.40, 0.022, 0.43])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('Мощность, МВт (лог. шкала)', fontsize=10, color='#222222')
    cb.locator = LogLocator(base=10, numticks=8)
    cb.formatter = FuncFormatter(lambda v, _: fmt(v))
    cb.update_ticks()
    cb.ax.tick_params(labelsize=9, colors='#222222')
    cb.ax.yaxis.get_offset_text().set_color('#222222')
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
    region = f"{len(COMMON_COUNTRIES)} стран ЕС"
    fig, ax, side = make_canvas(world, extent, transform, f'Все энергетические объекты — {region}',
                                'Цвет: тип объекта  ·  Размер: мощность, МВт')
    # Один scatter, а не цикл по типам, чтобы сохранить глобальный порядок по мощности.
    known = df[df.Capacity.notna()]
    ax.scatter(known.x, known.y, c=known.Fueltype.map(palette),
               s=size_function(known.Capacity, norm), alpha=0.70, linewidths=0, zorder=3)
    missing = df[df.Capacity.isna()]
    if len(missing):
        ax.scatter(missing.x, missing.y, c=missing.Fueltype.map(palette),
                   s=9, marker='x', linewidths=0.65, alpha=0.85, zorder=4)
    handles = [Line2D([], [], linestyle='', marker='o', color=palette[fuel], markersize=5,
                      label=f'{FUELS.get(fuel, (fuel,))[0]}') for fuel in palette]
    legend = side.legend(handles=handles, title='Тип объекта', loc='upper left', frameon=False,
                         bbox_to_anchor=(0, 1), borderaxespad=0, fontsize=9, title_fontsize=10,
                         labelspacing=0.55, handletextpad=0.5, labelcolor='#222222')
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
    parser.add_argument('--boundaries', type=Path, default=Path(__file__).with_name('europe_boundaries.geojson'))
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