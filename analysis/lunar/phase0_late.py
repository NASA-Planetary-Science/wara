"""Phase 0 figures for the datasets that arrive last: Diviner and the RDR.

    python analysis/lunar/phase0_late.py diviner
    python analysis/lunar/phase0_late.py rdr

Writes to docs/lunar-maps/figures/phase0/ (2D) and .../3d/.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary.datadir import data_root
from wara.planetary.lunarmap import LunarMap
from wara.planetary.mapplot import plot_map

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phase0"
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def fig_diviner():
    from wara.planetary.diviner import diurnal_maps, local_time_curve, tbol_cube
    maps = diurnal_maps()
    fig = plt.figure(figsize=(13, 7.5))
    for k, (key, cmap, lim) in enumerate((("mean", "inferno", (60, 260)),
                                          ("max", "inferno", (100, 400)),
                                          ("min", "cividis", (20, 110)),
                                          ("coverage", "viridis", (0, 1)))):
        plot_map(maps[key], ax=fig.add_subplot(2, 2, k + 1), cmap=cmap,
                 vmin=lim[0], vmax=lim[1], title=maps[key].name)
    fig.suptitle("Diviner bolometric temperature (GCP, 0.5 deg): diurnal "
                 "statistics after filling local-time gaps <= 3 h")
    fig.tight_layout()
    save(fig, "60_diviner_diurnal_maps")

    fig = plt.figure(figsize=(11, 5.5))
    for k, proj in enumerate(("north", "south")):
        ax = fig.add_subplot(1, 2, k + 1, projection="polar")
        plot_map(maps["max"], ax=ax, projection=proj, cmap="inferno",
                 vmin=40, vmax=300, title=f"Diurnal max, {proj} pole")
    save(fig, "61_diviner_polar_max")

    cube = tbol_cube()
    sites = {"Mare Tranquillitatis (8N, 31E)": (31.0, 8.0),
             "Highlands (10S, 160E)": (160.0, -10.0),
             "Reiner Gamma (7.5N, 59W)": (-59.0, 7.5),
             "Tycho ejecta (43S, 11W)": (-11.0, -43.0),
             "60N, 0E": (0.0, 60.0)}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, (lon, lat) in sites.items():
        h, t = local_time_curve(cube, lon, lat)
        ax.plot(h, t, ".-", ms=3, lw=0.8, label=name)
    ax.set(xlabel="Local time (h)", ylabel="Bolometric T (K)", xlim=(0, 24),
           xticks=range(0, 25, 3), title="Diviner diurnal curves (raw bins)")
    ax.legend(fontsize=8)
    save(fig, "62_diviner_local_time")

    try:
        from wara.planetary.lola import lola_map
        from wara.planetary.render3d import render_globe
    except ImportError:
        return
    dem = lola_map(16).to_raster(0.25)
    for name, view in (("nearside", (0, 10)), ("south_pole", (0, -70))):
        render_globe(maps["max"], dem, exaggeration=12, cmap="inferno",
                     clim=(40, 400), view=view,
                     filename=OUT / "3d" / f"diviner_max_{name}.png",
                     title=f"Diviner diurnal max temperature, {name.replace('_', ' ')}",
                     scalar_title="T max (K)")
    print("wrote diviner globes")


def fig_rdr():
    """Ground-track density and altitude of the whole LP-GRS mission."""
    from wara.planetary.lp import read_grs_day
    root = data_root("lp_grs_rdr", create=False)
    xmls = sorted(root.glob("*_grs.xml"))
    cache = root / f"ephemeris_{len(xmls)}days.npz"
    if cache.exists():
        with np.load(cache) as z:
            lat, lon, alt, doy = z["lat"], z["lon"], z["alt"], z["doy"]
    else:
        lat, lon, alt, doy = [], [], [], []
        for x in xmls:
            d = read_grs_day(x)
            lat.append(d.latitude)
            lon.append(d.longitude)
            alt.append(d.altitude_km)
            # time_doy already runs on through 1999 (1999-001 is 366)
            doy.append(d.time_doy - 1.0)
        lat, lon, alt, doy = map(np.concatenate, (lat, lon, alt, doy))
        np.savez_compressed(cache, lat=lat, lon=lon, alt=alt, doy=doy)
    print(f"{len(xmls)} days, {len(lat)} records")
    H, _, _ = np.histogram2d(lat, lon, bins=(180, 360),
                               range=((-90, 90), (-180, 180)))
    dens = LunarMap.from_raster(np.where(H > 0, H, np.nan), name="32-s records per 1 deg cell",
                                unit="records")
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    plot_map(dens, ax=axes[0], cmap="viridis",
             title=f"LP-GRS coverage, {len(xmls)} days ({len(lat):,} spectra)")
    sc = axes[1].scatter(doy[::50], alt[::50], c=lat[::50], s=1, cmap="coolwarm")
    axes[1].set(xlabel="Day since 1998-01-01", ylabel="Altitude (km)",
                title="Altitude: ~100 km mapping orbit, then the low-altitude phase")
    fig.colorbar(sc, ax=axes[1], label="Latitude (deg)")
    save(fig, "70_rdr_coverage_altitude")


if __name__ == "__main__":
    table = {"diviner": fig_diviner, "rdr": fig_rdr}
    for key in sys.argv[1:] or table:
        table[key]()
