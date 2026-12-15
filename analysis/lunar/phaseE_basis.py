"""Phase C's bases, refolded on a latitude grid and for the low phase (phase E).

    python analysis/lunar/phaseE_basis.py

Prettyman et al. (2006) map 2-degree pixels from the low-altitude phase
(Dec 1998 - Jul 1999, median 32 km at every latitude), where the footprint
is a third of the high phases'. Phase C's bases are folded at 100 km. The
leaking field is a surface quantity and ``field_spectrum`` carries it to any
altitude, so refolding needs no new transport: the tagged leakage is
re-read from phase C's runs (reused, not rerun) and the instrument response
is the stored fine grid.

The RDR is already scaled to 100 km by the Moon's solid angle (Lawrence et
al. 2004, eq. 6): S_corr = [S - (1 - W) S_cruise] / W, W = Omega(h) /
Omega(100 km). Its lunar part is therefore L(h) / W(h), and that is what is
stored here, averaged over the low phase's own altitude distribution. How
far it is from L(100 km) is how wrong the solid-angle assumption is
for a field that is not isotropic.

Phase C folded at three nadirs (equator, 75N in each spin orientation). The
reduction removes the odd part of the orientation response, so what a
corrected pixel holds is the flip average. Here every basis is folded at
``LATITUDES`` with nadir at -sin(lat) and +sin(lat) and the two averaged:
``folded[label, latitude, channel]``, for 100 km (``basis-lat.npz``) and the
low phase (``basis-low.npz``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phaseC_basis as C

MOON_RADIUS_KM = 1737.4
#: Altitudes folded, km, and the low phase's share of records nearest each
#: (filled from the mission cache when it is there).
ALTITUDES = (18.0, 25.0, 32.0, 40.0, 50.0)
LATITUDES = (0.0, 15.0, 30.0, 45.0, 60.0, 70.0, 80.0, 90.0)


def solid_angle(h):
    """The Moon's solid angle from altitude *h* km, sr."""
    s = MOON_RADIUS_KM / (MOON_RADIUS_KM + np.asarray(h, float))
    return 2 * np.pi * (1 - np.sqrt(1 - s * s))


def altitude_weights():
    """Share of the low phase's records nearest each of ALTITUDES."""
    from wara.planetary.lp_mission import LPGrsMission
    m = LPGrsMission.open()
    a = m.alt[m.period("low")]
    near = np.argmin(np.abs(a[:, None] - np.array(ALTITUDES)[None]), 1)
    return np.bincount(near, minlength=len(ALTITUDES)) / len(a)


def main(parts=None, tag="", low=True):
    """Fold *parts* (phase C's tagged leakage by default) into
    ``basis-lat{tag}.npz`` and, with *low*, ``basis-low{tag}.npz``."""
    from mcstudio import planetary as P

    z = dict(np.load(C.OUT / "basis.npz"))
    edges, deposits = z["channel_edges"], z["deposits"]
    if parts is None:
        parts, _ = C.leakage()
    lk = parts["total"]
    centres = np.sqrt(lk.energy[1:] * lk.energy[:-1])
    matrix = np.array([[P.stretched_response(C.ENERGIES, deposits[:, d], edges, e)
                        for d in range(len(C.COSINES))] for e in centres])
    labels = [str(x) for x in z["labels"]]

    def fold(h):
        """``(label, latitude, channel)`` at *h* km, flip-averaged, per the RDR's
        solid-angle scaling."""
        scale = solid_angle(h) / solid_angle(100.0)
        out = np.zeros((len(labels), len(LATITUDES), len(edges) - 1))
        for j, lat in enumerate(LATITUDES):
            for sign in (-1.0, 1.0):
                nadir = sign * np.sin(np.radians(lat))
                for i, k in enumerate(labels):
                    out[i, j] += 16.0 * P.field_spectrum(parts[k], h, nadir, C.COSINES,
                                                          lk.energy, matrix) / scale
        return out

    keep = {k: v for k, v in z.items() if k not in ("folded", "nadirs", "nadir_labels")}
    if tag:                         # the currents go with the leakage they came from
        keep["leak_current"] = np.array([parts[k].current for k in labels])
    high = fold(100.0)
    print("100 km: total at 75 / at the equator "
          f"{high[-1, LATITUDES.index(70.0)].sum() / high[-1, 0].sum():.4f} (70 deg)", flush=True)
    np.savez(C.OUT / f"basis-lat{tag}.npz", folded=high, latitudes=np.array(LATITUDES), **keep)
    if not low:
        print(f"wrote basis-lat{tag}.npz in", C.OUT)
        return
    w = altitude_weights()
    print("low-phase altitude shares:", dict(zip(ALTITUDES, np.round(w, 3))))
    by_alt = []
    for h in ALTITUDES:
        by_alt.append(fold(h))
        print(f"{h:.0f} km: total / total(100 km) at the equator "
              f"{by_alt[-1][-1, 0].sum() / high[-1, 0].sum():.4f}", flush=True)
    by_alt = np.array(by_alt)
    np.savez(C.OUT / f"basis-low{tag}.npz", folded=np.tensordot(w, by_alt, axes=1),
             latitudes=np.array(LATITUDES), altitudes=np.array(ALTITUDES),
             altitude_weights=w, folded_by_altitude=by_alt, **keep)
    print(f"wrote basis-lat{tag}.npz and basis-low{tag}.npz in", C.OUT)


if __name__ == "__main__":
    main()
