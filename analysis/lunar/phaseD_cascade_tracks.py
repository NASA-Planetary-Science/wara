"""Cosmic-ray cascades in the regolith, history by history (phase D, plan 1.3 3D).

    python analysis/lunar/phaseD_cascade_tracks.py

The emulator's deck (``surface_deck``: cosine-law GCR at LP's modulation over
the whole Moon) with a PTRAC card, for a highland and a high-Ti mare soil
from the emulator's anchors, a few dozen histories each. Every history
enters at its own place on the sphere; phaseD_figures.py (D08) moves each
into the frame of its entry point -- depth below the surface, distance along
it -- and overlays them, so the figure shows what a cosmic ray does under
one spot: where the neutrons are born, slow down and leak. Writes the runs
to ``<data_root>/mcnp/phaseD/tracks``; a minute or two of MCNP.
"""
from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseD/tracks")
HISTORIES = 40
SOILS = {"highland": "anchor: Apollo 16 highland", "mare": "anchor: high-Ti mare (Apollo 17)"}


def run(case):
    from mcstudio import planetary as P
    from mcstudio.mcnprun import load_settings
    from mcstudio.ptrac import with_ptrac

    from wara.planetary.lp_emulator import design, to_regolith

    entry = next(e for e in design() if e["name"] == SOILS[case])
    ground = to_regolith(entry)
    settings = load_settings()
    deck = P.surface_deck(ground, P.GalacticCosmicRays(phi=550.0), HISTORIES, (100.0,),
                          settings=settings)
    deck = with_ptrac(deck, histories=HISTORIES, max_events=5_000_000)
    return P._run(deck, f"cascade-{case}", 1, OUT, settings, reuse=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for case in SOILS:
        r = run(case)
        print(case, r.outputs)


if __name__ == "__main__":
    main()
