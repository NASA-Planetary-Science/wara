"""What the LP GRS veto does, history by history (phase C step 5).

    python analysis/lunar/phaseC_veto_tracks.py

For each of ``CASES`` (a line and the direction it arrives from) the GRS
model (veto, fitted phototubes) runs twice with the same random numbers
(``mcstudio.planetary.veto_track_decks``). The first run writes each
history's deposit in the crystal and the shield (PTRAC ``COINC=COL``); the
second writes the tracks of every history that reached the crystal. Joined
on the history number, every track is accepted or vetoed exactly as the
anticoincidence decided it, and ``veto_fates`` reproduces the ``FT8 PHL``
tally's accepted and rejected counts.

Writes the runs to ``<data_root>/mcnp/phaseC/tracks``; phaseC_figures.py
(C11-C12) draws them. A few minutes; reruns reuse outputs.
"""
import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseC/tracks")
NPS = 2e4
#: (name, line energy MeV, cosine of the arrival direction to the GRS axis).
CASES = (("th-side", 2.6145, 0.0), ("th-closed", 2.6145, -1.0), ("o-side", 6.129, 0.0))


def run(name, energy, mu):
    """``(fates frame, tracks output paths)`` for one case."""
    from mcstudio import planetary as P
    from mcstudio import read_coincidence
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR
    from mcstudio.mcnprun import load_settings

    det = next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS)
    flux = P.OrbitFlux("p", np.array([energy, energy * 1.001]), np.array([1.0]), 100.0)
    scores, tracks = P.veto_track_decks(det, flux, NPS, direction=mu)
    settings = load_settings()
    a = P._run(scores, f"{name}-scores", 1, OUT, settings, reuse=True)
    b = P._run(tracks, f"{name}-tracks", 1, OUT, settings, reuse=True)
    fates = P.veto_fates(read_coincidence(a.outputs[0].parent / "ptrac"), det, threshold=0.0)
    return fates, b.outputs[0], a.outputs[0]


def main():
    from mcstudio import planetary as P

    OUT.mkdir(parents=True, exist_ok=True)
    for name, energy, mu in CASES:
        fates, _, scores_o = run(name, energy, mu)
        counts = fates["fate"].value_counts().to_dict()
        frame = P._tally_frame(scores_o, 8)
        rows = frame[~frame["total"].astype(bool)]
        tally = [rows[rows["user_bin"] == u]["value"].to_numpy()[2:].sum() * NPS
                 for u in list(dict.fromkeys(rows["user_bin"]))[:2]]
        print(f"{name}: {counts}; FT8 PHL accepted/rejected {tally[0]:.0f}/{tally[1]:.0f}")


if __name__ == "__main__":
    main()
