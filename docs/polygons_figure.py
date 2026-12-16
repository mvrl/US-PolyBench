"""The README's figure: one polygon per size band, as the union of the ZCTAs it is built from.

    US_POLYBENCH_DATA=... python docs/polygons_figure.py docs/polygons.png
"""

import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely.geometry import Polygon

from us_polybench import data

BANK = "zcta-conus-s0"
ALBERS = "EPSG:5070"  # CONUS Albers equal area, metres
CONUS = ((-2.40e6, 2.28e6), (0.26e6, 3.20e6))
BANDS = {  # band: (label, (lat, lon) the example is chosen near, label offset in points)
    "lt_1k": ("< 1,000 km²", (40.0, -75.5), (22, 26)),
    "1k_10k": ("1,000–10,000 km²", (41.5, -93.0), (18, 30)),
    "10k_100k": ("10,000–100,000 km²", (33.5, -85.0), (34, -18)),
    "ge_100k": ("> 100,000 km²", (40.0, -99.0), (-80, 30)),
}
INK, MUTED, LAND, NEIGHBOUR = "#191919", "#666666", "#eceff3", "#d8dde4"
FILL, EDGE = "#257de0", "#0b3d78"


def examples(pool, atoms):
    """Per band, the polygon of middling area whose centre is nearest the band's place."""
    lat, lon = atoms.lat.to_numpy(), atoms.lon.to_numpy()
    chosen = {}
    for band, (_, (y, x), _) in BANDS.items():
        rows = pool[pool.size_band == band]
        low, high = rows.area_km2.quantile([0.4, 0.6])
        rows = rows[rows.area_km2.between(low, high)]
        centres = np.array([(lat[m].mean(), lon[m].mean()) for m in rows.member_indices])
        chosen[band] = rows.index[np.argmin(np.hypot(centres[:, 0] - y, centres[:, 1] - x))]
    return chosen


def silhouette(zctas):
    """The land the ZCTAs cover, gaps between them closed and holes filled."""
    land = shapely.union_all(zctas.simplify(2000).buffer(4000).to_numpy()).buffer(-4000)
    parts = getattr(land, "geoms", [land])
    return [Polygon(p.exterior) for p in parts if p.area > 2e8]


def main(out):
    plt.rcParams["font.family"] = "DejaVu Sans"
    pool = data.pool(BANK)
    zctas = gpd.GeoSeries(data.shapes("zcta"), crs=4326).to_crs(ALBERS)
    chosen = examples(pool, data.atoms("zcta"))

    fig = plt.figure(figsize=(12, 5), facecolor="white")
    grid = fig.add_gridspec(2, 4, width_ratios=[1.35, 1.35, 1, 1], wspace=0.16, hspace=0.32)
    overview = fig.add_subplot(grid[:, :2])
    gpd.GeoSeries(silhouette(zctas), crs=ALBERS).plot(ax=overview, color=LAND, linewidth=0)
    for i, (band, pid) in enumerate(chosen.items()):
        letter, (label, _, offset) = "ABCD"[i], BANDS[band]
        members = zctas.iloc[pool.member_indices[pid]]
        outline = shapely.union_all(members.buffer(5).to_numpy()).buffer(-5)
        gpd.GeoSeries([outline], crs=ALBERS).plot(
            ax=overview, color=FILL, edgecolor=EDGE, linewidth=0.5)
        mark(overview, letter, outline, offset)
        zoom(fig.add_subplot(grid[i // 2, 2 + i % 2]), zctas, members, outline,
             f"{letter}   {label}", f"{len(members)} ZIP codes · {pool.area_km2[pid]:,.0f} km²")
    overview.set_xlim(*CONUS[0])
    overview.set_ylim(*CONUS[1])
    overview.set_axis_off()
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="white")


def mark(ax, letter, outline, offset):
    """The example's letter, off to one side, with a thin leader to the polygon."""
    c = outline.representative_point()
    ax.annotate(letter, (c.x, c.y), xytext=offset, textcoords="offset points",
                ha="center", va="center", fontsize=11, fontweight="bold", color=INK,
                bbox=dict(boxstyle="circle,pad=0.3", fc="white", ec=EDGE, lw=1),
                arrowprops=dict(arrowstyle="-", color=EDGE, lw=0.8, shrinkA=0, shrinkB=2))


def zoom(ax, zctas, members, outline, title, subtitle):
    x0, y0, x1, y1 = outline.bounds
    half = 0.6 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - half, cy - half, cx + half, cy + half)
    zctas.cx[box[0]:box[2], box[1]:box[3]].plot(
        ax=ax, color=LAND, edgecolor=NEIGHBOUR, linewidth=0.25)
    members.plot(ax=ax, color=FILL, edgecolor="white", linewidth=0.25)
    gpd.GeoSeries([outline], crs=ALBERS).boundary.plot(ax=ax, color=EDGE, linewidth=1.0)
    scale_bar(ax, box)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.text(0, 1.13, title, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)


def scale_bar(ax, box):
    """A bar of a round length, about a quarter of the panel, in the lower right."""
    width = box[2] - box[0]
    km = min((1, 2, 5, 10, 20, 50, 100, 200, 500), key=lambda k: abs(k * 1e3 - width / 4))
    x1, y = box[2] - 0.05 * width, box[1] + 0.06 * width
    ax.plot([x1 - km * 1e3, x1], [y, y], color=INK, lw=2, solid_capstyle="butt", zorder=5)
    ax.text(x1 - km * 5e2, y + 0.025 * width, f"{km} km", ha="center", va="bottom",
            fontsize=8, color=INK, zorder=5,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))


if __name__ == "__main__":
    main(sys.argv[1])
