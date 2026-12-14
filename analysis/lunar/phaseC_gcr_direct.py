"""Cosmic rays striking the LP GRS directly, and the Moon's shadow on them.

    python analysis/lunar/phaseC_gcr_direct.py

Phase C step 3 left 1-2 points of the spin-flip asymmetry above 4 MeV that
the Moon's photons and neutrons do not give. Cosmic rays striking the
instrument are the last direct candidate that flips: the Moon blocks 34 % of
the sky at 100 km, and which end of the GRS it blocks follows latitude.

``mcstudio.planetary.cosmic_ray_deck`` sends cosmic rays at LP's solar
modulation (protons and alphas, the full cascade) into the GRS model (veto,
fitted tubes) from each of ``COSINES`` and from the whole sky. The rate at a
nadir cosine c is then

    F * [ <R>_sky - f_disc * disc_average(R, c) ],

with F the 4-pi flux and f_disc the disc's share of the sky:
phaseC_figures.py does that against the measured odd part.

Writes ``gcr_direct.npz`` and every run to ``<data_root>/mcnp/phaseC/direct``.
Needs MCNP configured for mcstudio; ~40 min on a many-core machine. Rerunning
reuses outputs whose deck is unchanged.
"""
import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseC/direct")
NPS = 5e5
COSINES = (-1.0, -0.95, -0.85, -0.65, -0.35, 0.0, 0.35, 0.65, 0.85, 0.95, 1.0)


def run(det, source, direction):
    from mcstudio import planetary as P
    from mcstudio.mcnprun import load_settings
    from mcstudio.parallel import recommended_tasks

    tag = "sky" if direction is None else f"mu{round(100 * direction):+04d}"
    deck = P.cosmic_ray_deck(det, source, NPS, direction=direction)
    done = P._run(deck, f"gcr-direct-{tag}", recommended_tasks(NPS), OUT, load_settings(),
                  reuse=True)
    return P.read_cosmic(done.outputs, det, direction)


def main():
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR

    OUT.mkdir(parents=True, exist_ok=True)
    det = next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS)
    source = P.GalacticCosmicRays(phi=LUNAR_PROSPECTOR.phi)
    sky = run(det, source, None)
    beams = [run(det, source, mu) for mu in COSINES]
    accepted = np.array([b.spectrum for b in beams])
    mean = 0.5 * np.trapezoid(accepted.sum(1), COSINES)
    print(f"accepted, per unit 4-pi flux: whole-sky run {sky.rate:.3f} cm2, mean of the beams "
          f"{mean:.3f} cm2; by direction {accepted.sum(1).min():.3f}-{accepted.sum(1).max():.3f}")
    print(f"4-pi flux {source.flux():.3f} /cm2/s: {source.flux() * sky.rate * 32:.1f} accepted "
          "counts / 32 s from the whole sky")
    np.savez(OUT / "gcr_direct.npz", cosines=COSINES, accepted=accepted,
             rejected=np.array([b.rejected for b in beams]), sky_accepted=sky.spectrum,
             sky_rejected=sky.rejected, channel_edges=det.channel_edges(),
             flux=source.flux(), altitude=LUNAR_PROSPECTOR.altitude, nps=NPS)
    print("wrote", OUT / "gcr_direct.npz")


if __name__ == "__main__":
    main()
