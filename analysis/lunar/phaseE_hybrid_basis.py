"""Phase C's cascade with Ca from ENDF/B-VI and Mg from ENDF/B-VIII (phase E
revisit).

    python analysis/lunar/phaseE_hybrid_basis.py      # ~12 min MCNP, ~5 min folding

mcstudio writes both Ca and Mg as ENDF/B-VI natural tables
(``CAPTURE_PHOTON_TABLES``), for their capture lines. The fast-neutron test
(phaseE_inelastic_lines.py) splits the two:
- ``20000.62c`` carries Ca's inelastic lines with the same integrals as
  ``.80c``, spread into 40-50 keV boxes;
- ``12000.62c`` has a third of ``.80c``'s 1.369 MeV yield near threshold,
  and almost none of the 2.754, 1.809 and 0.585 MeV lines that 24Mg, 26Mg
  and 25Mg emit.

Mg's capture photons are ~6 % of its photons. This reruns phase C's tagged
cascade with Ca alone swapped, keeps the K, Th and U decay runs, and folds
``basis-lat-ca62.npz`` for phaseE_unmix.py's "Ca from ENDF-B-VI, Mg from
ENDF-B-VIII" variant.
"""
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

    tables = P.CAPTURE_PHOTON_TABLES
    P.CAPTURE_PHOTON_TABLES = {20: "20000.62c"}
    settings = load_settings()
    ground = P.as_regolith(map_composition(C.REGION))
    source = P.GalacticCosmicRays(phi=LUNAR_PROSPECTOR.phi)
    deck = P.surface_deck(ground, source, C.NPS_GCR, (LUNAR_PROSPECTOR.altitude,),
                          settings=settings, tagged=True)
    assert "20000.62c" in deck and "12000.62c" not in deck and "12024.80c" in deck
    run = P._run(deck, "highlands-gcr-tagged-ca62", recommended_tasks(C.NPS_GCR), C.OUT,
                 settings, reuse=True)
    parts = P.read_tagged_leakage(run.outputs, source.rate, ground)
    parts["total"] = P.read_leakage(run.outputs, "p", source.rate)
    P.CAPTURE_PHOTON_TABLES = tables       # phase C's own runs, as they were made
    old, _ = C.leakage()
    for k in ("K decay", "Th decay", "U decay"):
        parts[k] = old[k]
    B.main(parts, tag="-ca62", low=False)


if __name__ == "__main__":
    main()
