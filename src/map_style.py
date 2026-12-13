"""Общее оформление карт: GISCO, белый фон, чёрный текст и единый кадр."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.legend import Legend

from .consumers import load_country_boundaries
from .map_settings import COMMON_COUNTRIES, MAP_EXTENT


def setup_plot_style():
    """Сбросить тему IDE и применить оформление старых карт проекта."""
    plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'axes.titlecolor': 'black', 'axes.edgecolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'legend.labelcolor': 'black', 'text.usetex': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.edgecolor': 'white',
        'savefig.transparent': False, 'figure.dpi': 110,
    })


def load_map_geography(root):
    """Использовать общий кэш GISCO и функцию из consumers.py."""
    return load_country_boundaries(root / 'Data' / 'boundaries')


def map_canvas(boundary_segments, label_points, title, subtitle='', figsize=(11.5, 11.5)):
    """Создать карту с общей подложкой и отдельной областью легенд."""
    fig = plt.figure(figsize=figsize, facecolor='white')
    ax = fig.add_axes([0.025, 0.11, 0.68, 0.80])
    side = fig.add_axes([0.72, 0.11, 0.26, 0.80])
    side.set_axis_off()
    ax.set_facecolor('white')
    ax.add_collection(LineCollection(
        boundary_segments, colors='#555555', linewidths=0.45, zorder=3,
    ))
    xmin, xmax, ymin, ymax = MAP_EXTENT
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.set_title(title + ('\n' + subtitle if subtitle else ''),
                 fontsize=15, color='black', pad=15)

    for code in COMMON_COUNTRIES:
        if code not in label_points:
            continue
        x, y = label_points[code]
        if xmin <= x <= xmax and ymin <= y <= ymax:
            ax.text(x, y, code, ha='center', va='center', fontsize=8,
                    color='black', zorder=4, clip_on=True,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.65, pad=0.5))

    # Линейка использует метры проекции; координатные оси не показываем.
    width, height = xmax - xmin, ymax - ymin
    candidates = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) * 1000
    candidates = candidates[candidates <= 0.18 * width]
    length = float(candidates[-1]) if len(candidates) else width / 5
    x0, y0 = xmin + 0.035 * width, ymin + 0.045 * height
    ax.plot([x0, x0 + length], [y0, y0], color='#222222', lw=3, zorder=5)
    ax.text(x0 + length / 2, y0 + 0.018 * height, f'{length / 1000:g} km',
            ha='center', fontsize=9, color='black', zorder=5)
    return fig, ax, side


def add_legend(side, handles, title, y, handlelength=2.8):
    """Создать компактную легенду без рамки, жирного шрифта и цветного текста."""
    # Legend добавляется один раз: повторная отрисовка визуально утолщает шрифт.
    legend = Legend(
        side, handles, [handle.get_label() for handle in handles],
        title=title, loc='upper left',
        bbox_to_anchor=(0, y), borderaxespad=0,
        frameon=False, labelcolor='black', fontsize=9, title_fontsize=10,
        labelspacing=0.9, handlelength=handlelength, handletextpad=0.8,
    )
    legend.get_title().set_color('black')
    for text in legend.get_texts():
        text.set_color('black')
    side.add_artist(legend)
    return legend


def source_note(fig, text):
    """Разместить источник в том же стиле, что под картами потребления."""
    fig.text(0.5, 0.015, text, ha='center', fontsize=8, color='black')
