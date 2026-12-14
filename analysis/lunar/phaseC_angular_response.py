"""The LP GRS's response by arrival direction, with the flight veto (phase C).

    python analysis/lunar/phaseC_angular_response.py

Phase B's sensitivity assumed the gamma rays arrive equally from every
direction. They do not: the Moon fills a cone of half-angle 71 deg about nadir,
and LP's spin axis -- which the GRS's long axis is parallel to -- swings
through that cone with latitude. Over the equator the Moon is side-on to the
crystal; over the poles it is end-on, through the thick bottom of the
anticoincidence shield on one side and the open (photomultiplier) end on the
other.

This script measures the response one direction at a time: parallel beams of
the Th (2.6145 MeV) and K (1.4608 MeV) lines on mcstudio's LP GRS
(``mcstudio.lunar_prospector``, BGO in its BC-454 well, with the flight
55 keV veto, ``GRS_VETO``), at 21 cosines of the angle between the GRS axis
(+z, the open end) and where the beam comes from. An isotropic run at each
energy is the check: the mean over directions must give it back.

For each run: the accepted photopeak (unbroadened, the channel(s) the line
falls in), the accepted and the rejected totals, all as effective areas in
cm2 (counts/s per photon/cm2/s). Writes decks, outputs and
``angular_response.json`` to ``<data_root>/mcnp/phaseC/angular``. Needs MCNP
configured for mcstudio; about 10 min. Rerunning reuses outputs whose deck is
unchanged.
"""
import json
import sys

import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseC/angular")
ENERGIES = (2.6145, 1.4608)
COSINES = tuple(np.round(np.linspace(-1.0, 1.0, 21), 3))
NPS_BEAM = 2e5
#: Feldman et al. (2004, figs. 9-10): 22Na and 60Co, accepted spectra at -90,
#: 0 and +90 deg from the normal to the GRS axis, +90 the end that faced the
#: south pole before the flip -- the closed end. Photopeak heights read off
#: the figures, relative to side-on. Read to ~3 %; the figures' absolute scale
#: is not usable (their table 3 implies a different A_d for 137Cs than for the
#: other three sources).
CALIBRATION = {1.2745: {"open": 230 / 300, "side": 1.0, "closed": 110 / 300},
               1.3325: {"open": 280 / 355, "side": 1.0, "closed": 125 / 355}}
#: Prettyman's MCNPX model in the same figures, same reading.
CALIBRATION_MODEL = {1.2745: {"open": 225 / 295, "side": 1.0, "closed": 115 / 295},
                     1.3325: {"open": 275 / 365, "side": 1.0, "closed": 145 / 365}}
NPS_ISOTROPIC = 4e5


def _run(text, name):
    from mcstudio.mcnprun import run_mcnp

    deck, output = OUT / f"{name}.i", OUT / f"{name}.o"
    if not (output.exists() and deck.exists()
            and deck.read_text(encoding="utf-8") == text):
        for stale in (output, OUT / f"{name}.r"):
            stale.unlink(missing_ok=True)
        deck.write_text(text, encoding="utf-8")
        result = run_mcnp(deck, out_dir=OUT, name=name)
        if not result.ok:
            sys.exit(f"MCNP failed for {name}: {result.errors}")
    return output


#: First guess at the phototubes' areal densities (crystal's, shield's),
#: g/cm2: ln(no-tube ratio / calibration ratio) / (mu/rho ~ 0.054 cm2/g).
TRIAL_TUBES = (4.4, 6.1)


def end_ratios(det, label):
    """Photopeak open/side and closed/side for *det*, averaged over the two
    calibration lines."""
    out = []
    for energy in CALIBRATION:
        a = {end: measure(det, energy, mu, label)["photopeak"]
             for end, mu in (("open", 1.0), ("side", 0.0), ("closed", -1.0))}
        out.append((a["open"] / a["side"], a["closed"] / a["side"]))
    return np.mean(out, axis=0)


def calibrate_tubes(det):
    """The two tube masses that give the calibration's end-on ratios.

    Photopeak attenuation is exponential in the mass crossed, so one trial
    run beside the no-tube one fixes the effective mu/rho of each end; the
    solution is then run to check it."""
    from dataclasses import replace

    target = np.mean([[r["open"], r["closed"]] for r in CALIBRATION.values()], axis=0)
    bare = end_ratios(replace(det, crystal_tube=0.0, shield_tube=0.0), "")
    trial = end_ratios(replace(det, crystal_tube=TRIAL_TUBES[0],
                               shield_tube=TRIAL_TUBES[1]), "-trial")
    mu = np.log(bare / trial) / np.array(TRIAL_TUBES)
    mass = np.round(np.log(bare / target) / mu, 2)
    fitted = replace(det, crystal_tube=float(mass[0]), shield_tube=float(mass[1]))
    check = end_ratios(fitted, None)
    print(f"tubes: bare ends {bare.round(3)}, trial {trial.round(3)}, "
          f"mu/rho {mu.round(4)} cm2/g -> {mass} g/cm2 gives {check.round(3)}, "
          f"calibration {target.round(3)}")
    return fitted, {"bare": bare.tolist(), "trial_tubes": TRIAL_TUBES,
                    "trial": trial.tolist(), "mu_rho": mu.tolist(),
                    "tubes": mass.tolist(), "fitted": check.tolist(),
                    "target": target.tolist()}


def measure(det, energy, direction, label=None):
    from mcstudio.planetary import OrbitFlux, detector_deck, read_detector

    line = OrbitFlux("p", np.array([energy - 5e-4, energy + 5e-4]), np.array([1.0]), 100.0)
    tag = "iso" if direction is None else f"mu{direction:+.2f}"
    if label is None:
        label = (f"-tubes{det.crystal_tube:g}-{det.shield_tube:g}"
                 if det.crystal_tube or det.shield_tube else "")
    name = f"grs{label}-{energy * 1000:.1f}keV-{tag}"
    # The tubes make the detector longer and the source bigger: keep the
    # histories per unit source area.
    area = (det.bounding_radius() / 11.6619) ** 2
    nps = (NPS_ISOTROPIC if direction is None else NPS_BEAM) * area
    out = _run(detector_deck(det, line, nps=nps, direction=direction), name)
    r = read_detector(out, det, line, direction=direction)
    lo, hi = np.searchsorted(r.energy, [energy - 5e-4, energy + 5e-4]) - 1
    return {"energy": energy, "cosine": direction,
            "tubes": [det.crystal_tube, det.shield_tube],
            "photopeak": float(r.unbroadened[lo:hi + 1].sum()),
            "accepted": float(r.rate), "rejected": float(r.rejected.sum()),
            "error": float(r.error)}


def grid(det, rows):
    """Every line at every direction, the isotropic run, and the calibration
    lines end-on and side-on, for *det*; appended to *rows*."""
    for energy in ENERGIES:
        iso = measure(det, energy, None)
        beams = [measure(det, energy, mu) for mu in COSINES]
        rows += [iso, *beams]
        mu = np.array([b["cosine"] for b in beams])
        peak = np.array([b["photopeak"] for b in beams])
        # The isotropic mean is the average over direction: (1/2) int dmu.
        mean = 0.5 * np.trapezoid(peak, mu)
        print(f"tubes {det.crystal_tube:g}/{det.shield_tube:g} g/cm2, {energy:.4f} MeV: "
              f"photopeak {peak.min():.2f}-{peak.max():.2f} cm2 by direction; their "
              f"mean {mean:.2f}, isotropic run {iso['photopeak']:.2f}")
    for energy in CALIBRATION:
        rows += [measure(det, energy, mu) for mu in (1.0, 0.0, -1.0)]


def main():
    from dataclasses import replace

    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR

    OUT.mkdir(parents=True, exist_ok=True)
    det = next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS)
    fitted, tubefit = calibrate_tubes(det)
    rows = []
    grid(replace(det, crystal_tube=0.0, shield_tube=0.0), rows)
    grid(fitted, rows)
    meta = {"model": "mcstudio.lunar_prospector GRS, veto GRS_VETO, geb GRS_GEB",
            "veto_MeV": det.veto, "geb": det.geb,
            "axis": "+z is the open end of the shield's well (the photomultiplier "
                    "side); cosine is to where the beam comes from",
            "nps_beam": NPS_BEAM, "nps_isotropic": NPS_ISOTROPIC,
            "unit": "cm2 (counts/s per photon/cm2/s)",
            "tube_fit": tubefit,
            "calibration": {f"{e}": r for e, r in CALIBRATION.items()},
            "calibration_model": {f"{e}": r for e, r in CALIBRATION_MODEL.items()},
            "rows": rows}
    (OUT / "angular_response.json").write_text(json.dumps(meta, indent=1))
    print("wrote", OUT / "angular_response.json")


if __name__ == "__main__":
    main()
