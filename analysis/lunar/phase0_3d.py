"""Phase 0, 3D: the datasets on the Moon's own relief (PyVista, off screen).

    python analysis/lunar/phase0_3d.py [name ...]

Writes PNG to docs/lunar-maps/figures/phase0/3d/.
"""
import sys
from pathlib import Path

from wara.planetary.kaguya import read_kaguya
from wara.planetary.lola import lola_map
from wara.planetary.lp_mag import read_crustal_field
from wara.planetary.lp_special import read_special
from wara.planetary.render3d import field_vectors, render_globe, terrain_block

OUT = (Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures"
       / "phase0" / "3d")
OUT.mkdir(parents=True, exist_ok=True)
DEM = None


def dem():
    global DEM
    if DEM is None:
        DEM = lola_map(16).to_raster(0.25)
    return DEM


def th_nearside():
    th = read_special("thoriumhd")
    render_globe(th, dem(), exaggeration=12, cmap="inferno", clim=(0, 10),
                 view=(-20, 15), filename=OUT / "th_nearside_relief.png",
                 title="LP thorium (0.5 deg) on LOLA relief x12",
                 scalar_title="Th (ppm)")
    print("th_nearside")


def feo_nearside():
    fe = read_special("ironhd")
    render_globe(fe, dem(), exaggeration=12, cmap="cividis", clim=(3, 21),
                 view=(10, 10), filename=OUT / "feo_nearside_relief.png",
                 title="LP FeO (0.5 deg) on LOLA relief x12",
                 scalar_title="FeO (wt%)")
    print("feo_nearside")


def th_spa():
    th = read_special("thoriumhd")
    render_globe(th, dem(), exaggeration=12, cmap="inferno", clim=(0, 5),
                 view=(-170, -45), filename=OUT / "th_spa_relief.png",
                 title="South Pole-Aitken: LP thorium on LOLA relief x12",
                 scalar_title="Th (ppm)")
    print("th_spa")


def kaguya_vs_lp():
    for name, m in (("lp", read_special("thoriumhigh")),
                    ("kaguya", read_kaguya("nuclide_Th"))):
        render_globe(m, dem(), exaggeration=12, cmap="inferno", clim=(0, 9),
                     view=(-20, 15), filename=OUT / f"th_{name}_globe.png",
                     title=f"Th, {'Lunar Prospector 2 deg' if name == 'lp' else 'Kaguya GRS 1 deg'}",
                     scalar_title="Th (ppm)")
    print("kaguya_vs_lp")


def field_farside():
    tot = read_crustal_field("total")
    comps = {c: read_crustal_field(c) for c in ("east", "north", "radial")}
    arrows = field_vectors(comps["east"], comps["north"], comps["radial"],
                           altitude_km=30, deg=2.5, scale=45, min_nT=2.0)

    def extra(p):
        p.add_mesh(arrows, scalars="|B|", cmap="cool", clim=(2, 8),
                   show_scalar_bar=False)

    render_globe(tot, dem(), exaggeration=12, cmap="magma", clim=(0, 6),
                 view=(170, -30), extra=extra,
                 filename=OUT / "field_spa_arrows.png",
                 title="Crustal field at 30 km (LP+Kaguya) over South Pole-Aitken",
                 scalar_title="Field magnitude (nT)")
    render_globe(tot, dem(), exaggeration=12, cmap="magma", clim=(0, 6),
                 view=(-60, 8), extra=extra,
                 filename=OUT / "field_reiner_gamma_arrows.png",
                 title="Crustal field at 30 km: Reiner Gamma (7.5 N, 59 W)",
                 scalar_title="Field magnitude (nT)")
    print("field")


def reiner_terrain():
    import pyvista as pv
    win = {"lat": (0.0, 15.0), "lon": (-66.0, -52.0)}
    relief = lola_map(16, **win)
    fe = read_special("ironhd")
    tot = read_crustal_field("total")
    for name, layer, cmap, clim, lab in (
            ("feo", fe, "cividis", (10, 22), "LP FeO (wt%)"),
            ("field", tot, "magma", (0, 8), "Field magnitude at 30 km (nT)")):
        block = terrain_block(layer, relief, exaggeration=8, **win,
                              deg=1 / 16)
        p = pv.Plotter(off_screen=True, window_size=(2400, 1600))
        p.set_background("black")
        p.add_mesh(block, scalars="value", cmap=cmap, clim=clim,
                   smooth_shading=True, scalar_bar_args={
                       "title": lab, "color": "white", "title_font_size": 26,
                       "label_font_size": 20})
        p.add_light(pv.Light(position=(-400, 300, 300), focal_point=(0, 0, 0),
                             intensity=0.9, light_type="scene light"))
        p.add_text(f"Reiner Gamma region, LOLA 16 ppd relief x8: {lab}",
                   font_size=14, color="white")
        p.camera_position = [(-250, -420, 260), (0, 0, 0), (0, 0, 1)]
        p.screenshot(OUT / f"reiner_terrain_{name}.png")
        p.close()
    print("reiner_terrain")


ALL = {"th_nearside": th_nearside, "feo_nearside": feo_nearside,
       "th_spa": th_spa, "kaguya_vs_lp": kaguya_vs_lp,
       "field": field_farside, "reiner": reiner_terrain}

if __name__ == "__main__":
    for key in sys.argv[1:] or ALL:
        ALL[key]()
