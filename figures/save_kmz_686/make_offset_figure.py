#!/usr/bin/env python3
"""Draw where save_kmz.py (insarlab/MintPy main at b9bc6214) puts the pixels of a UTM grid.

save_kmz.py converts the NE and SW corners of the grid to lat/lon and writes them as an
unrotated KML LatLonBox, over which Google Earth stretches the image. This script computes,
for each pixel, where it is shown minus where it is, from the geometry of the grid only.

The grid is the one of the RidgecrestSenDT71 example dataset (HyP3, UTM zone 11N), as
MintPy loads it: 1500 x 1125 pixels of 80 m. No data of the dataset is used.

Usage: make_offset_figure.py OUT.png
Run twice, the output is the same byte for byte (matplotlib 3.11.2, pyproj 3.8.0).
"""
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pyproj import Geod, Transformer

# grid of RidgecrestSenDT71 in MintPy: X/Y_FIRST, X/Y_STEP, WIDTH, LENGTH, EPSG
X0, Y0, STEP, WIDTH, LENGTH, EPSG = 389960., 4000040., 80., 1500, 1125, 32611
INK, INK2 = '#1f2933', '#52606d'

W, E, N, S = X0, X0 + STEP * WIDTH, Y0, Y0 - STEP * LENGTH
utm2ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
geod = Geod(ellps='WGS84')

# LatLonBox as save_kmz.py writes it: from the NE and SW corners
east, north = utm2ll.transform(E, N)
west, south = utm2ll.transform(W, S)


def offset(x, y):
    """Offset [m] to the east and north: where the overlay shows (x, y) - where it is."""
    lon_t, lat_t = utm2ll.transform(x, y)
    lon_s = west + (x - W) / (E - W) * (east - west)
    lat_s = south + (y - S) / (N - S) * (north - south)
    az, _, dist = geod.inv(lon_t, lat_t, lon_s, lat_s)
    return dist * np.sin(np.radians(az)), dist * np.cos(np.radians(az)), dist


xs, ys = np.meshgrid(np.linspace(W, E, 301), np.linspace(S, N, 226))
dist = offset(xs, ys)[2]
km_x, km_y = (xs - W) / 1e3, (ys - S) / 1e3

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.hashsalt': 'save_kmz'})
fig, ax = plt.subplots(figsize=(9.0, 6.6), dpi=150)
cmap = LinearSegmentedColormap.from_list('blue', ['#f3f7fc', '#c3d9f0', '#7fb0e0', '#3d82c4', '#17508f', '#0b2f5c'])
levels = np.arange(0, 1401, 100)
im = ax.contourf(km_x, km_y, dist, levels=levels, cmap=cmap)
cs = ax.contour(km_x, km_y, dist, levels=[250, 500, 750, 1000, 1250], colors=INK, linewidths=0.6)
# labels between the columns and rows of arrows
ax.clabel(cs, fmt='%d m', fontsize=8, colors=INK,
          manual=[(8, 21), (112, 58), (38, 58), (67, 6), (8, 57), (8, 73)])

# direction of the offset, on a coarse grid
qx, qy = np.meshgrid(np.linspace(W, E, 9)[1:-1], np.linspace(S, N, 7)[1:-1])
de, dn, _ = offset(qx, qy)
q = ax.quiver((qx - W) / 1e3, (qy - S) / 1e3, de, dn, color=INK, angles='xy', scale_units='xy',
              scale=110, width=0.0032, zorder=3)
ax.quiverkey(q, 0.905, 1.045, 1000, '1 km offset', labelpos='W', coordinates='axes',
             color=INK, labelcolor=INK, fontproperties={'size': 9})

# the four corners
box = dict(boxstyle='round,pad=0.3', fc='white', ec=INK2, lw=0.6)
for name, x, y, ha, va, dx, dy in [('upper left', W, N, 'left', 'top', 2.5, -2.5),
                                   ('upper right', E, N, 'right', 'top', -2.5, -2.5),
                                   ('lower left', W, S, 'left', 'bottom', 2.5, 2.5),
                                   ('lower right', E, S, 'right', 'bottom', -2.5, 2.5)]:
    d = offset(x, y)[2]
    ax.plot((x - W) / 1e3, (y - S) / 1e3, 'o', ms=6, mfc='white', mec=INK, mew=1.2, zorder=4, clip_on=False)
    ax.text((x - W) / 1e3 + dx, (y - S) / 1e3 + dy, f'{name}: {d:,.0f} m', ha=ha, va=va,
            color=INK, fontsize=9, bbox=box, zorder=5)

ax.set_aspect('equal')
ax.set_xlim(0, (E - W) / 1e3)
ax.set_ylim(0, (N - S) / 1e3)
ax.set_xlabel('UTM easting from the west edge [km]', color=INK2)
ax.set_ylabel('UTM northing from the south edge [km]', color=INK2)
ax.tick_params(colors=INK2, length=3)
for side in ax.spines.values():
    side.set_color(INK2)
    side.set_linewidth(0.6)

cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.86, ticks=np.arange(0, 1401, 200))
cbar.set_label('offset of the overlay [m]', color=INK2)
cbar.ax.tick_params(colors=INK2, length=3)
cbar.outline.set_edgecolor(INK2)
cbar.outline.set_linewidth(0.6)

fig.suptitle('save_kmz.py on a UTM grid: where the overlay shows a pixel, minus where the pixel is',
             x=0.06, y=0.975, ha='left', fontsize=12, color=INK)
fig.text(0.06, 0.925, 'Grid of the RidgecrestSenDT71 example (UTM zone 11N, 1500 x 1125 pixels of 80 m), '
         'whose NE and SW corners are\nconverted to lat/lon and written as an unrotated LatLonBox '
         '(MintPy main at b9bc6214).', ha='left', va='top', fontsize=9, color=INK2)
fig.text(0.06, 0.02, 'Computed with pyproj on WGS84 from the geometry of the grid; no data of the dataset is used. '
         f'Median {np.median(dist):,.0f} m, max {dist.max():,.0f} m.', ha='left', fontsize=8, color=INK2)
fig.subplots_adjust(left=0.085, right=0.99, top=0.80, bottom=0.12)
fig.savefig(sys.argv[1], metadata={'Software': None})
print(f'wrote {sys.argv[1]}: median {np.median(dist):.1f} m, max {dist.max():.1f} m')
