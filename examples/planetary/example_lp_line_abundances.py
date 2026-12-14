"""Th and K maps from the LP-GRS spectra: line fits and a modelled sensitivity.

Needs the mission cache (examples/planetary/example_lp_reduction.py builds
it) and the optional ``lunar`` extra (cdflib) for the Level-1 pixel table the
orientation fit uses. About 20 s on the 2-degree pixels.
"""
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary import (
    LPGrsMission,
    energy_scale,
    fit_orientation,
    line_abundances,
    read_level1_spectra,
    read_special,
    surface_line_flux,
)
from wara.planetary import lp_lines as L
from wara.planetary.mapplot import plot_map

# 1. The sensitivity, piece by piece: Lawrence et al. (2000)'s flux, our
#    attenuation and the MCNP photopeak area of the BGO.
e, i = L.THORIUM.lines(2.6, 2.7)[0]
q = L.THORIUM.decays_per_gram() * i
print(f"208Tl {e:.4f} MeV: {q:.3e} photons/s/g/ppm, mu/rho {L.mass_attenuation(e):.4f} cm2/g")
print(f"flux at 100 km {surface_line_flux(q, L.mass_attenuation(e)):.4f} /cm2/s/ppm "
      f"(Lawrence 2000: 0.0124); photopeak {L.photopeak_area(e):.2f} cm2")
print(f"-> {L.THORIUM.counts_per_ppm(e, i):.2f} photopeak counts per 32 s per ppm Th")

# 2. The maps, on the team's 2-degree pixels, both high-altitude periods.
m = LPGrsMission.open()
E = energy_scale()
R = fit_orientation(m, read_level1_spectra("high1").bounds, E)
pds = read_special("thoriumhigh")
res = line_abundances(m, pds.bounds, E, R)
print("line shapes:", {k: (round(1000 * float(s.offset), 1), round(float(s.resolution), 4))
                       for k, s in res.shapes.items()}, "(offset keV, FWHM/sqrt(E))")

# 3. Against the PDS map, pixel for pixel.
g = np.isfinite(res.th) & np.isfinite(pds.values)
k, c = np.polyfit(pds.values[g], res.th[g], 1)
print(f"ours = {k:.3f} x Lawrence {c:+.2f} ppm; median error {np.nanmedian(res.th_err):.2f} ppm")

# 4. The instrument's own 40K: the map's K-Th line against the soils', grouped
#    by the PDS Th so our Th's noise does not flatten it.
pds_th = read_special("thoriumhigh").values
offset, (a, b), (sa, sb) = L.instrumental_k(res.th, res.k, rank=pds_th)
print(f"K = {a:.0f} + {b:.0f} Th (ours) against {sa:.0f} + {sb:.0f} Th (soils): "
      f"instrumental K {offset:.0f} ppm")

# 5. The full instrument from orbit -- veto, phototubes, the disc's direction --
#    instead of the isotropic BGO: 2 % less sensitive at the equator, 7 % at
#    the poles, so the abundances rise by as much.
for lat in (0, 45, 90):
    print(f"lat {lat:2d}: sensitivity x {L.direction_factor('Th', lat):.3f} (Th), "
          f"x {L.direction_factor('K', lat):.3f} (K)")
full = line_abundances(m, pds.bounds, E, R, direction=True)
k6, _ = np.polyfit(pds.values[g], full.th[g], 1)
print(f"with the full instrument: ours = {k6:.3f} x Lawrence")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
plot_map(res.as_map("Th"), ax=axes[0], cmap="inferno", vmin=0, vmax=10, title="Th, this work")
plot_map(pds, ax=axes[1], cmap="inferno", vmin=0, vmax=10, title="Th, Lawrence et al. (2000)")
plt.show()
