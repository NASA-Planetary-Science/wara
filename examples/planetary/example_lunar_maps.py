"""Minimum working example: every lunar dataset as one LunarMap.

Lunar Prospector, Kaguya, the crustal magnetic field, Diviner and LOLA come
in five different archive formats and three longitude conventions. The
readers in :mod:`wara.planetary` turn each into a :class:`LunarMap` (lon
-180..180, south-up rasters or equal-area pixel tables, with sigma,
footprint and citation), so comparing two of them is one call.

This example
  1. reads LP thorium (0.5 deg) and Kaguya thorium (1 deg),
  2. compares them on LP's 2-deg grid and draws the density scatter,
  3. maps the LP+Kaguya crustal field (Hood et al. 2021) next to thorium,
  4. with PyVista installed (``pip install wara[3d]``), renders thorium on
     LOLA relief to ``lunar_th_globe.png``.

Downloads are cached; heavy ones go to the data drive picked by
:func:`wara.planetary.data_root` (``WARA_LUNAR_DATA`` overrides it).

Run it with::

    python example_lunar_maps.py
"""
import matplotlib.pyplot as plt

from wara.planetary import (
    lola_map,
    plot_map,
    read_crustal_field,
    read_kaguya,
    read_special,
    scatter_compare,
)

th_lp = read_special("thoriumhd")            # LP, 0.5 deg pixels
th_kg = read_kaguya("nuclide_Th")            # Kaguya GRS, 1 deg raster
field = read_crustal_field("total")          # |B| at 30 km, 65S-65N

cmp = th_lp.compare(th_kg, template=read_special("thoriumhigh"))
print(f"Kaguya = {cmp['slope']:.3f} x LP {cmp['intercept']:+.3f} ppm, "
      f"r = {cmp['r']:.3f} over {cmp['n']} pixels")

fig = plt.figure(figsize=(13, 8))
plot_map(th_lp, ax=fig.add_subplot(2, 2, 1), cmap="inferno", title="LP Th")
plot_map(th_kg, ax=fig.add_subplot(2, 2, 2), cmap="inferno",
         title="Kaguya Th")
plot_map(field, ax=fig.add_subplot(2, 2, 3), cmap="magma",
         title="Crustal |B| at 30 km")
scatter_compare(cmp, ax=fig.add_subplot(2, 2, 4), xlabel="LP Th (ppm)",
                ylabel="Kaguya Th (ppm)")
fig.tight_layout()

try:
    from wara.planetary.render3d import render_globe
except ImportError:                          # PyVista is optional
    render_globe = None
if render_globe is not None:
    render_globe(th_lp, lola_map(4), exaggeration=12, cmap="inferno",
                 clim=(0, 10), view=(-20, 15), filename="lunar_th_globe.png",
                 scalar_title="Th (ppm)")
    print("wrote lunar_th_globe.png")
plt.show()
