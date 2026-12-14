"""The LP BGO's response to gamma-ray lines, from MCNP (mcstudio's model).

    python analysis/lunar/phaseB_bgo_response.py

Phase B turns line counts into abundances, and that needs how many counts a
line photon arriving at the spacecraft makes. This script asks mcstudio's
existing Lunar Prospector GRS model (BGO 7.1 x 7.6 cm in its BC-454 well,
``mcstudio.lunar_prospector``) for it, at mono-energetic lines from 1.0 to
3.0 MeV, the K and Th lines included exactly. The source is mcstudio's
isotropic orbital flux (``detector_deck``): 1 photon / cm2 / s of the line, so
every count rate it returns is an effective area in cm2.

Two decks per energy, identical but for the energy broadening:

* **no broadening** (the ``ft8 geb`` card removed): the full-energy peak is the
  one channel the line falls in, so ``photopeak`` is exact and does not depend
  on the resolution the model assumes;
* **broadened** (``geb`` as the model has it, FWHM = 0.0854 sqrt(E)): the
  counts inside Lawrence et al. (2000)'s 2.5-2.7 MeV window, to put beside
  their a * eps = 54 cm2 * 0.322.

Needs MCNP configured for mcstudio (File -> MCNP settings, or
``mcstudio.mcnprun.save_settings``). Writes the decks, outputs and
``bgo_response.json`` to ``<data_root>/mcnp/phaseB``; about 90 s.
"""
import json
import sys

import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseB")
ENERGIES = sorted({*np.round(np.arange(1.0, 3.01, 0.1), 3), 1.4608, 2.6145})
NPS = 2e6


def run(energy, broadened):
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR
    from mcstudio.mcnprun import run_mcnp
    from mcstudio.planetary import OrbitFlux, detector_deck, read_detector

    det = next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS)
    flux = OrbitFlux("p", np.array([energy - 5e-4, energy + 5e-4]),
                     np.array([1.0]), 100.0)
    name = f"bgo-{energy * 1000:.1f}keV-{'geb' if broadened else 'raw'}"
    deck = OUT / f"{name}.i"
    text = detector_deck(det, flux, nps=NPS)
    if not broadened:
        text = "\n".join(line for line in text.splitlines()
                         if not line.startswith("ft8 geb"))
    output = OUT / f"{name}.o"
    if not (output.exists() and deck.exists()
            and deck.read_text(encoding="utf-8") == text):
        for stale in (output, OUT / f"{name}.r"):
            stale.unlink(missing_ok=True)
        deck.write_text(text, encoding="utf-8")
        result = run_mcnp(deck, out_dir=OUT, name=name)
        if not result.ok:
            sys.exit(f"MCNP failed for {name}: {result.errors}")
    return det, read_detector(output, det, flux)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in ENERGIES:
        det, raw = run(e, broadened=False)
        _, geb = run(e, broadened=True)
        edges = raw.energy
        # The channels the source line (E +- 0.5 keV) falls in: one, or two
        # when a channel edge cuts it (1.4608 MeV sits on one).
        lo, hi = np.searchsorted(edges, [e - 5e-4, e + 5e-4]) - 1
        centres = 0.5 * (edges[1:] + edges[:-1])
        window = (centres >= 2.5) & (centres < 2.7)
        rows.append({"energy": e, "photopeak": float(raw.spectrum[lo:hi + 1].sum()),
                     "total": raw.rate, "window_2500_2700": float(geb.spectrum[window].sum()),
                     "geb": det.geb})
        print(f"{e:7.4f} MeV  photopeak {rows[-1]['photopeak']:6.2f} cm2  "
              f"total {raw.rate:6.2f} cm2")
    th = next(r for r in rows if r["energy"] == 2.6145)
    print(f"Th window (2.5-2.7 MeV): {th['window_2500_2700']:.2f} cm2 "
          f"(Lawrence et al. 2000: 54 x 0.322 = {54 * 0.322:.2f})")
    meta = {"model": "mcstudio.lunar_prospector GRS (GammaSpectrometer)",
            "source": "isotropic orbital flux, 1 photon/cm2/s", "nps": NPS,
            "unit": "cm2 (counts/s per photon/cm2/s)", "rows": rows}
    (OUT / "bgo_response.json").write_text(json.dumps(meta, indent=1))
    print("wrote", OUT / "bgo_response.json")


if __name__ == "__main__":
    main()
