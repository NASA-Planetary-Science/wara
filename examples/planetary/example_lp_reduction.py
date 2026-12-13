"""Reduce the LP-GRS mission: cache, Level-1 check, orientation correction.

Needs the RDR days on disk (wara.planetary.lp.download_products to
data_root("lp_grs_rdr")) and the optional ``lunar`` extra (cdflib) for the
Level-1 comparison. The first run builds the 2.6 GB mission cache (~3 min).
"""
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary import (
    LPGrsMission,
    PixelTable,
    build_mission_cache,
    compare_level1,
    energy_scale,
    fit_orientation,
    read_level1_spectra,
    reduce_pixels,
)
from wara.planetary.lp_mission import mission_dir
from wara.planetary.mapplot import plot_map

if not (mission_dir(create=False) / "records.npz").exists():
    build_mission_cache(progress=lambda i, k, n: print(f"{i}/{k}", end="\r"))
m = LPGrsMission.open()
E = energy_scale()
print(f"{m.n_records} records; periods:",
      {p: int(m.period(p).sum()) for p in ("high1", "high2", "low")})

# 1. Our binned RDR against the team's Level-1, Th window, high1.
L1 = read_level1_spectra("high1")
c = compare_level1(m, L1, (2.4, 2.8))
print(f"Level-1 / RDR scale {c.scale:.4f}; "
      f"residual sd {np.nanstd(c.z[c.good]):.2f} sigma")

# 2. The orientation response, measured from the spin flip.
table = PixelTable(L1.bounds)
R = fit_orientation(m, table.bounds, E)
print("high1 response at 75N / 75S, 2.6 MeV:",
      np.exp(R.log_response("high1", [75, -75], [2.6])).ravel().round(3))

# 3. Orientation-corrected Th window from both high-altitude periods.
red = reduce_pixels(m, table.bounds, E, R, ("high1", "high2"))
th, err = red.window(2.4, 2.8)
fig, ax = plt.subplots(figsize=(8, 4))
plot_map(red.as_map(th, "Th window 2.4-2.8 MeV, high altitude, orientation-corrected",
                    sigma=err), ax=ax, cmap="inferno")
plt.show()
