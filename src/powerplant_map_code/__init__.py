"""Публичный интерфейс построения карт из Jupyter Notebook."""
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from .plot_powerplants import FUELS, load_plants, load_boundaries, get_extent, plot_type, plot_all


class PowerplantsMap:
    """Единые данные, границы и шкала мощности для всех карт.

    CSV и географический слой читаются один раз. Методы возвращают путь к PNG.
    """
    def __init__(self, csv_path, output_dir='maps/powerplants', *,
                 boundaries=None, scope='all', year=None, dpi=300, cmap='viridis'):
        if scope not in {'all', 'eu'}:
            raise ValueError("scope должен быть 'all' или 'eu'")
        if dpi <= 0 or cmap not in matplotlib.colormaps:
            raise ValueError('Проверьте dpi и cmap.')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scope, self.year, self.dpi, self.cmap = scope, year, dpi, cmap
        boundary_path = Path(boundaries) if boundaries is not None else Path(__file__).with_name('europe_boundaries.geojson')
        self.df, self.transform = load_plants(Path(csv_path), scope, year)
        self.world = load_boundaries(boundary_path)
        self.extent = get_extent(self.df)
        known = self.df.Capacity.dropna()
        if known.empty:
            raise ValueError('Нет известных положительных мощностей.')
        vmin, vmax = known.min(), known.max()
        if vmin == vmax:
            vmin, vmax = vmin / 10, vmax * 10
        self.norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
        present = set(self.df.Fueltype)
        self.fuels = [f for f in FUELS if f in present] + sorted(present - set(FUELS))
        self.palette = {f: FUELS[f][1] if f in FUELS else matplotlib.colors.to_hex(plt.get_cmap('tab20')(i % 20)) for i, f in enumerate(self.fuels)}

    def summary(self):
        """Количество записей и сумма известных мощностей по типам."""
        return self.df.groupby('Fueltype').agg(
            records=('Capacity', 'size'),
            capacity_mw=('Capacity', lambda x: x.sum(min_count=1)),
            missing_capacity=('Capacity', lambda x: x.isna().sum()),
        ).sort_values('records', ascending=False)

    def plot_type(self, fuel):
        """Построить одну карту. Отсутствующие категории пропускаются."""
        if fuel not in self.fuels:
            print(f'Нет записей категории {fuel!r} после фильтрации.')
            return None
        with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10}):
            return plot_type(self.df, fuel, self.world, self.extent, self.transform,
                             self.norm, self.output_dir, self.dpi, self.scope, self.year, self.cmap)

    def plot_all(self):
        """Общая карта с категориальной цветовой шкалой."""
        with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10}):
            return plot_all(self.df, self.world, self.extent, self.transform,
                            self.norm, self.output_dir, self.dpi, self.scope, self.year, self.palette)
