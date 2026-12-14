"""Model gamma-ray spectra of Th, U and K at Lunar Prospector, from MCNP.

    python analysis/lunar/phaseB_model_spectra.py

Phase B's sensitivities use only the unscattered line: an analytic flux
(Lawrence et al. 2000, eq. A5) times the BGO's photopeak area. This script
runs the whole chain in MCNP, through mcstudio's planetary module, so that
what the soil scatters is in the model too:

1. **Regolith** (``radioactivity_deck``): a Moon-sized sphere of the
   representative soil of ``wara.planetary.lp_lines.LUNAR_SOIL``, holding one
   emitter at a time (Th 1 ppm, U 1 ppm or K 1000 ppm, chains in
   equilibrium), the decay lines born uniformly through the top metre. Photon
   current leaving the surface is tallied in energy (10 keV) and cosine.
2. **To orbit** (``orbit_flux``): the current integrated over the visible
   disc at 100 km. Photons fly straight, so this is closed form; MCNP's own
   flux tally on a 100 km shell is the check on it.
3. **Detector** (``detector_deck``): that flux thrown isotropically at the LP
   BGO in its BC-454 well, with the resolution measured from the data
   (FWHM = 0.1025 sqrt(E), fig. B02) in place of mcstudio's 0.0854. Run
   twice per emitter: the whole orbital flux, and only the bins holding a
   decay line. The difference is what the soil scattered.

Spectra are per ppm and per 32 s accumulation. Needs MCNP configured for
mcstudio; writes decks, outputs and ``model_spectra.npz`` to
``<data_root>/mcnp/phaseB/spectra``. Rerunning reuses outputs whose deck is
unchanged.
"""
import sys
from dataclasses import replace

import numpy as np

from wara.planetary.datadir import data_root
from wara.planetary.lp_lines import ACCUMULATION_S

OUT = data_root("mcnp/phaseB/spectra")
#: Emitter -> ppm put in the soil. K at 1000 ppm keeps its line well above
#: MCNP's noise; everything is divided back to per ppm.
EMITTERS = {"Th": 1.0, "U": 1.0, "K": 1000.0}
#: Oxides of wara's LUNAR_SOIL, K2O left out so each run holds one emitter.
OXIDES = {"SiO2": 45.0, "Al2O3": 22.0, "CaO": 13.5, "FeO": 9.0, "MgO": 8.0,
          "TiO2": 1.0, "Na2O": 0.45}
RESOLUTION = 0.1025
ALTITUDE = 100.0
NPS_SOIL = 2e7
NPS_DETECTOR = 2e6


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


def emitter(element, ppm, det):
    """Orbital flux and detector spectra for one emitter, per ppm."""
    from mcstudio.planetary import (
        Composition,
        as_regolith,
        decay_lines,
        detector_deck,
        orbit_flux,
        radioactivity_deck,
        radioactivity_source,
        read_detector,
        read_leakage,
        read_orbit_tally,
    )

    soil = Composition.from_oxides(f"LP soil, {element} {ppm:g} ppm", OXIDES,
                                   {element: ppm}, density=1.8)
    rate, _ = radioactivity_source(as_regolith(soil))
    out = _run(radioactivity_deck(soil, nps=NPS_SOIL, altitudes=(ALTITUDE,)),
               f"soil-{element}")
    leak = read_leakage(out, "p", rate)
    flux = orbit_flux(leak, ALTITUDE)
    shell = read_orbit_tally(out, "p", rate, (ALTITUDE,))[ALTITUDE]

    # The bins a decay line was born in: what reaches orbit there unscattered
    # (plus the little scattered flux that shares the bin).
    edges = flux.energy
    born = np.zeros(len(edges) - 1, bool)
    for e, _ in decay_lines(soil):
        i = np.searchsorted(edges, e, side="right") - 1
        if 0 <= i < len(born):
            born[i] = True
    lines_only = replace(flux, flux=np.where(born, flux.flux, 0.0))

    spectra = {}
    for part, f in (("all", flux), ("lines", lines_only)):
        o = _run(detector_deck(det, f, nps=NPS_DETECTOR), f"bgo-{element}-{part}")
        spectra[part] = read_detector(o, det, f)
    per = ACCUMULATION_S / ppm
    return {
        "flux_edges": edges, "flux": flux.flux / ppm, "shell": shell / ppm,
        "born": born, "leak_error": leak.error.max(axis=1),
        "channel_edges": spectra["all"].energy,
        "all": spectra["all"].spectrum * per,
        "lines": spectra["lines"].spectrum * per,
        "error": spectra["all"].error,
    }


def main():
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR

    OUT.mkdir(parents=True, exist_ok=True)
    det = replace(next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS),
                  geb=RESOLUTION)
    save = {"resolution": RESOLUTION, "altitude": ALTITUDE}
    for element, ppm in EMITTERS.items():
        r = emitter(element, ppm, det)
        for key, value in r.items():
            save[f"{element}_{key}"] = value
        f, s = r["flux"], r["shell"]
        print(f"{element}: {f.sum():.4g} photons/cm2/s per ppm at {ALTITUDE:g} km "
              f"(MCNP shell {s.sum():.4g}); lines {f[r['born']].sum():.4g}; "
              f"BGO {r['all'].sum():.4g} counts/32 s per ppm, "
              f"{r['lines'].sum() / r['all'].sum():.1%} from unscattered lines")
    np.savez_compressed(OUT / "model_spectra.npz", **save)
    print("wrote", OUT / "model_spectra.npz")


if __name__ == "__main__":
    main()
