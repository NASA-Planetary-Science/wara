"""Phase 0: the first M3 strip, across the Reiner Gamma swirl.

    python analysis/lunar/phase0_m3.py

Strip M3G20090113T183344 (global mode, OP1B, 100 km): 304 x 11713 pixels,
85 bands. Figures to docs/lunar-maps/figures/phase0/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary.datadir import data_root
from wara.planetary.lola import lola_map
from wara.planetary.lp_mag import read_crustal_field
from wara.planetary.m3 import grid_points, open_envi, strip_points, wavelengths
from wara.planetary.mapplot import plot_map

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phase0"
STEM = "M3G20090113T183344"
D = data_root("m3")
RFL = D / f"{STEM}_V01_RFL.IMG"
LOC = D / f"{STEM}_V03_LOC.IMG"
BOX = {"lat": (3.0, 12.0), "lon": (-59.4, -57.2)}
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def strip_rows():
    """Lines of the strip inside the latitude box (the strip runs N-S)."""
    loc, _ = open_envi(LOC)
    lat_mid = np.asarray(loc[:, 1, 152], float)
    rows = np.flatnonzero((lat_mid >= BOX["lat"][0]) & (lat_mid <= BOX["lat"][1]))
    return rows[0], rows[-1] + 1


def fig_quicklook():
    rfl, hdr = open_envi(RFL)
    loc, _ = open_envi(LOC)
    wl = wavelengths(hdr)
    r0, r1 = strip_rows()
    k750 = int(np.argmin(abs(wl - 750)))
    k950 = int(np.argmin(abs(wl - 950)))
    k1500 = int(np.argmin(abs(wl - 1489)))
    img = np.asarray(rfl[r0:r1, k750, :], float)
    ratio = np.asarray(rfl[r0:r1, k950, :], float) / img
    img[img < -998] = np.nan
    lat = np.asarray(loc[r0:r1, 1, 152], float)
    fig, axes = plt.subplots(1, 3, figsize=(11, 8), sharey=True)
    ext = [0, img.shape[1], lat[-1], lat[0]] if lat[0] > lat[-1] else \
        [0, img.shape[1], lat[0], lat[-1]]
    axes[0].imshow(img, aspect="auto", cmap="gray", extent=ext,
                   vmin=np.nanpercentile(img, 1), vmax=np.nanpercentile(img, 99.5),
                   origin="upper" if lat[0] > lat[-1] else "lower")
    axes[0].set_title("Reflectance 750 nm")
    axes[1].imshow(ratio, aspect="auto", cmap="RdYlBu_r", extent=ext,
                   vmin=np.nanpercentile(ratio, 1), vmax=np.nanpercentile(ratio, 99),
                   origin="upper" if lat[0] > lat[-1] else "lower")
    axes[1].set_title("950/750 nm (low = deeper 1 um Fe2+ band)")
    rgb = np.dstack([np.asarray(rfl[r0:r1, k, :], float)
                     for k in (k1500, k950, k750)])
    rgb = rgb / np.nanpercentile(rgb, 99.5, axis=(0, 1))
    axes[2].imshow(np.clip(rgb, 0, 1), aspect="auto", extent=ext,
                   origin="upper" if lat[0] > lat[-1] else "lower")
    axes[2].set_title("RGB = 1489 / 950 / 750 nm")
    for ax in axes:
        ax.set_xlabel("Cross-track pixel")
    axes[0].set_ylabel("Latitude (deg)")
    fig.suptitle(f"M3 {STEM}: across the Reiner Gamma swirl (strip, ~140 m pixels)")
    save(fig, "30_m3_reiner_strip")


def fig_spectra():
    rfl, hdr = open_envi(RFL)
    wl = wavelengths(hdr)
    r0, r1 = strip_rows()
    k750 = int(np.argmin(abs(wl - 750)))
    b = np.asarray(rfl[r0:r1, k750, :], float)
    good = b > 0
    hi, lo = np.percentile(b[good], [97, 30])
    cube = np.asarray(rfl[r0:r1, :, :], float)        # (lines, bands, samples)
    bright = cube.transpose(1, 0, 2)[:, (b >= hi) & good]
    dark = cube.transpose(1, 0, 2)[:, (b <= lo) & good]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    use = (wl > 500) & (wl < 2600)
    for spec, lab, c in ((bright, "brightest 3 % (swirl)", "C1"),
                         (dark, "darkest 30 % (surrounding mare)", "C0")):
        m = np.nanmedian(np.where(spec > 0, spec, np.nan), axis=1)
        a1.plot(wl[use], m[use], c, label=lab)
        cont = np.interp(wl, [750, 1500], [m[k750], m[np.argmin(abs(wl - 1500))]])
        a2.plot(wl[use], (m / cont)[use], c, label=lab)
    a1.set(xlabel="Wavelength (nm)", ylabel="Reflectance",
           title="M3 spectra: swirl vs. mare")
    a2.set(xlabel="Wavelength (nm)", ylabel="Continuum-removed (750-1500 nm)",
           title="The swirl's 1 um band is deeper: fresher, less weathered")
    a2.axhline(1, color="k", lw=0.5)
    a1.legend()
    save(fig, "31_m3_reiner_spectra")


def fig_gridded_vs_field():
    lon, lat, v = strip_points(RFL, LOC, nm=750, stride=1)
    sel = (lat > BOX["lat"][0]) & (lat < BOX["lat"][1])
    m3 = grid_points(lon[sel], lat[sel], v[sel], 1 / 64, "M3 reflectance 750 nm",
                     lat_box=BOX["lat"], lon_box=(-60.0, -57.0))
    m3.save(D / f"{STEM}_750nm_64ppd.npz")
    field = read_crustal_field("total")
    fig, ax = plt.subplots(figsize=(6, 9))
    plot_map(m3, ax=ax, cmap="gray", title="M3 750 nm (gridded 1/64 deg) with |B| at 30 km")
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((field.lat_centers, field.lon_centers),
                                     field.values, bounds_error=False)
    lo, la = np.meshgrid(np.linspace(-60, -57, 120), np.linspace(*BOX["lat"], 300))
    cs = ax.contour(lo, la, interp((la, lo)), levels=[2, 4, 6, 8, 10],
                    cmap="autumn", linewidths=1.2)
    ax.clabel(cs, fmt="%g nT", fontsize=9)
    ax.set_xlim(-60, -57)
    ax.set_ylim(*BOX["lat"])
    ax.set_xticks([-60, -59, -58, -57])
    ax.set_yticks(range(3, 13))
    ax.set_title("M3 750 nm (1/64 deg) with crustal |B| at 30 km\n"
                 "contours 2, 4, 6, 8 nT, innermost highest")
    save(fig, "32_m3_reiner_vs_field")


def fig_3d():
    import pyvista as pv
    from scipy.interpolate import RegularGridInterpolator

    from wara.planetary.lunarmap import LunarMap
    from wara.planetary.render3d import terrain_block

    m3 = LunarMap.load(D / f"{STEM}_750nm_64ppd.npz")
    # Crop to the columns the strip actually fills (>= 90 % of rows).
    filled = np.isfinite(m3.values).mean(axis=0) > 0.9
    cols = m3.lon_centers[filled]
    lon = (float(cols.min()), float(cols.max()))
    lat = BOX["lat"]
    relief = lola_map(64, lat=lat, lon=(-60.0, -57.0))
    block = terrain_block(m3, relief, exaggeration=10, lat=lat, lon=lon,
                          deg=1 / 64)
    # The field, bilinear between its nodes, contoured on the terrain itself
    # (a floating sheet suffers parallax against the swirl it should mark).
    field = read_crustal_field("total")
    interp = RegularGridInterpolator((field.lat_centers, field.lon_centers),
                                     field.values, bounds_error=False)
    lat0, lon0 = np.mean(lat), np.mean(lon)
    kpd = np.pi * 1737.4 / 180.0
    pts = block.points
    la = lat0 + pts[:, 1] / kpd
    lo = lon0 + pts[:, 0] / (kpd * np.cos(np.radians(lat0)))
    block.point_data["B"] = interp(np.column_stack([la, lo]))
    rings = block.contour(isosurfaces=[2.0, 4.0, 6.0, 8.0], scalars="B")
    rings.points[:, 2] += 1.5                    # just above the surface

    p = pv.Plotter(off_screen=True, window_size=(2400, 1600))
    p.set_background("black")
    p.add_mesh(block, scalars="value", cmap="gray",
               clim=tuple(np.nanpercentile(m3.values, (1, 99.5))),
               smooth_shading=True, show_scalar_bar=False)
    p.add_mesh(rings.tube(radius=0.7), scalars="B", cmap="plasma", clim=(0, 10),
               scalar_bar_args={"title": "Field magnitude at 30 km (nT)",
                                "color": "white", "title_font_size": 24,
                                "label_font_size": 20})
    p.add_text("Reiner Gamma: M3 750 nm on LOLA 64 ppd relief x10;\n"
               "crustal field at 30 km as contours on the surface (2, 4, 6, 8 nT)",
               font_size=13, color="white")
    p.camera_position = [(-210, -300, 170), (0, 0, 0), (0, 0, 1)]
    p.camera.zoom(1.6)
    p.screenshot(OUT / "3d" / "reiner_m3_field_3d.png")
    p.close()
    print("wrote reiner_m3_field_3d")


if __name__ == "__main__":
    import sys
    table = {"quicklook": fig_quicklook, "spectra": fig_spectra,
             "field": fig_gridded_vs_field, "3d": fig_3d}
    for key in sys.argv[1:] or table:
        table[key]()
