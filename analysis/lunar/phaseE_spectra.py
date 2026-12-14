"""The measured spectra phase E unmixes: one mean spectrum per 2-degree pixel.

    python analysis/lunar/phaseE_spectra.py

Phase A's orientation-corrected reduction on Prettyman et al. (2006)'s
2-degree equal-area pixels, so every unmixed abundance sits on the pixel its
Level-5 counterpart does. Two sets, never combined (lp_reduce.reduce_pixels
says why): the high phases (high1 + high2, ~100 km) and the low one (median
32 km, the data Prettyman's 2-degree maps are made from). Writes
``<data_root>/phaseE/pixel_spectra.npz`` and ``pixel_spectra_low.npz``:
counts / 32 s per channel,
its variance, records per pixel, the pixels' bounds and mean latitude, and
the channel energies. Needs the mission cache (build_mission.py); a few
minutes.
"""
import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("phaseE")


def main():
    from wara.planetary import abundance
    from wara.planetary.lp_level1 import read_level1_spectra
    from wara.planetary.lp_mission import LPGrsMission, energy_scale
    from wara.planetary.lp_reduce import fit_orientation, reduce_pixels

    OUT.mkdir(parents=True, exist_ok=True)
    m, e = LPGrsMission.open(), energy_scale()
    # The orientation response is fitted on Level 1's 5-degree pixels, as in
    # phase A, and applied to the 2-degree ones.
    orient = fit_orientation(m, read_level1_spectra("high1").bounds, e)
    t = abundance.read_abundance(2)
    bounds = np.column_stack([t["lat_s"], t["lat_n"], t["lon_w"], t["lon_e"]])
    for name, periods in (("pixel_spectra", ("high1", "high2")), ("pixel_spectra_low", ("low",))):
        red = reduce_pixels(m, bounds, e, orient, periods=periods)
        np.savez(OUT / f"{name}.npz", mean=red.mean, var=red.var, n=red.n, lat=red.lat,
                 bounds=bounds, energy=e)
        print(f"{'+'.join(periods)}: {len(bounds)} pixels, median {np.median(red.n):.0f} "
              f"records each; wrote {OUT / name}.npz")


if __name__ == "__main__":
    main()
