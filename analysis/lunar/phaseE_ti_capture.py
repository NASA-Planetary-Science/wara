"""Phase C's basis with Ti's capture photons from ENDF/B-VI (phase E revisit).

    python analysis/lunar/phaseE_ti_capture.py      # ~12 min MCNP, ~5 min folding

ENDF/B-VIII's Ti-48 (``22048.80c``) gives back the binding energy per capture
but puts it in the wrong place: per 100 captures, 45 photons at 1.382 MeV,
9 at 6.760 and 8 at 6.418 MeV, against the IAEA's adopted 85, 49 and 32
(phaseE_capture_energy.py). ENDF/B-VI's natural Ti (``22000.62c``) has the
adopted lines, but no inelastic lines at all (phaseE_inelastic_lines.py: no
0.984 MeV line, which ``.80c`` puts at 600-900 mb), so it cannot simply
replace ``.80c`` as Ca's table did.

The basis is tagged by producer, so it need not. This reruns phase C's
tagged cascade with Ti as ``22000.62c`` and takes only its "Ti capture"
part; every other part, Ti's inelastic lines among them, stays phase C's.
The total is phase C's with the Ti capture part exchanged. Writes
``basis-lat-ti62.npz`` and ``basis-low-ti62.npz`` for phaseE_unmix.py's
"Ti capture from ENDF-B-VI" variant.
"""
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phaseC_basis as C
import phaseE_basis as B


def main():
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import LUNAR_PROSPECTOR, map_composition
    from mcstudio.mcnprun import load_settings
    from mcstudio.parallel import recommended_tasks

    parts, _ = C.leakage()
    tables = P.CAPTURE_PHOTON_TABLES
    P.CAPTURE_PHOTON_TABLES = {**tables, 22: "22000.62c"}
    try:
        settings = load_settings()
        ground = P.as_regolith(map_composition(C.REGION))
        source = P.GalacticCosmicRays(phi=LUNAR_PROSPECTOR.phi)
        deck = P.surface_deck(ground, source, C.NPS_GCR, (LUNAR_PROSPECTOR.altitude,),
                              settings=settings, tagged=True)
        assert "22000.62c" in deck and "22048.80c" not in deck
        run = P._run(deck, "highlands-gcr-tagged-ti62", recommended_tasks(C.NPS_GCR), C.OUT,
                     settings, reuse=True)
        ti = P.read_tagged_leakage(run.outputs, source.rate, ground)["Ti capture"]
    finally:
        P.CAPTURE_PHOTON_TABLES = tables
    old = parts["Ti capture"]
    print("Ti capture, photons/cm2/s leaving: .80c "
          f"{old.current.sum():.4g}, .62c {ti.current.sum():.4g}")
    parts["total"] = dataclasses.replace(
        parts["total"], current=parts["total"].current - old.current + ti.current)
    parts["Ti capture"] = ti
    B.main(parts, tag="-ti62", low=True)


if __name__ == "__main__":
    main()
