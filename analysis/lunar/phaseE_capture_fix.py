"""Phase C's cascade again, with Ca and Mg from ENDF/B-VI (phase E revisit).

    python analysis/lunar/phaseE_capture_fix.py      # ~10 min MCNP, ~5 min folding

The ENDF/B-VII and VIII evaluations of Ca-40 (``20040.70c``-``.80c``) emit
their capture photons at 1.94, 2.00, 2.58 and 2.61 MeV and none at 6.42,
4.42, 3.61 or 5.90 MeV, where ENSDF puts 43.5, 17.1, 6.0 and 7.0 per 100
captures; the 2.61 MeV line sits under Th's photopeak. Mg-24's ``.80c`` has
no discrete capture lines at all. The natural-element ENDF/B-VI tables
(``20000.62c``, ``12000.62c``) carry the measured lines. This reruns phase
C's tagged cascade with those two elements swapped (the deck is otherwise
the same, token for token), keeps phase C's K, Th and U decay runs, and
folds ``basis-lat-endf6.npz`` for phaseE_unmix.py's "Ca and Mg from
ENDF/B-VI" variant.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phaseC_basis as C
import phaseE_basis as B

#: Isotopic tables replaced, by the natural-element table that replaces them.
SWAP = {"20000.62c": r"200(?:40|42|43|44|46|48)\.80c", "12000.62c": r"1202[456]\.80c"}


def swapped(deck):
    """*deck* with each element's isotopes folded into its natural table: the
    first isotope's token carries the sum of their mass fractions."""
    for natural, pattern in SWAP.items():
        tokens = re.findall(rf"({pattern})\s+(-[0-9.eE+-]+)", deck)
        total = sum(float(f) for _, f in tokens)
        first = True
        for zaid, frac in tokens:
            old = f"{zaid} {frac}"
            new = f"{natural} {-abs(total):.6e}" if first else ""
            deck = deck.replace(old, new, 1)
            first = False
    # A continuation line whose tokens were all removed must go, not stay
    # blank: MCNP reads a blank line as the end of a block.
    return "\n".join(line.rstrip() for line in deck.splitlines()
                     if line.strip() or not line) + "\n"


def main():
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import LUNAR_PROSPECTOR, map_composition
    from mcstudio.mcnprun import load_settings
    from mcstudio.parallel import recommended_tasks

    settings = load_settings()
    ground = P.as_regolith(map_composition(C.REGION))
    source = P.GalacticCosmicRays(phi=LUNAR_PROSPECTOR.phi)
    deck = P.surface_deck(ground, source, C.NPS_GCR, (LUNAR_PROSPECTOR.altitude,),
                          settings=settings, tagged=True)
    blanks = deck.count("\n\n")
    deck = swapped(deck)
    assert max(len(line) for line in deck.splitlines()) <= 80
    assert deck.count("\n\n") == blanks, "the swap changed the deck's block structure"
    run = P._run(deck, "highlands-gcr-tagged-endf6", recommended_tasks(C.NPS_GCR), C.OUT,
                 settings, reuse=True)
    parts = P.read_tagged_leakage(run.outputs, source.rate, ground)
    parts["total"] = P.read_leakage(run.outputs, "p", source.rate)
    old, _ = C.leakage()
    for k in ("K decay", "Th decay", "U decay"):
        parts[k] = old[k]
    B.main(parts, tag="-endf6", low=False)


if __name__ == "__main__":
    main()
