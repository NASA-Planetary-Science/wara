"""Per-element basis spectra of the LP GRS in lunar orbit (phase C step 4).

    python analysis/lunar/phaseC_basis.py

Step 3 put the GRS in the Moon's whole field, but in nine energy groups,
each beam spread as the *whole* field is inside its group: right for a band,
wrong for a line. This step splits the field by what made each photon and
gives the instrument a response fine enough for lines:

1. the step 3 cascade again (same ground, modulation and histories), its
   photon leakage tagged by producer (``surface_deck(tagged=True)``): per
   element, neutron capture apart from everything else; bremsstrahlung,
   annihilation and K x-rays from electrons; "everything else". The bins
   re-sum to the untagged leakage. [MCNP]
2. K, Th and U decay, one run each. [MCNP]
3. the GRS (veto, fitted tubes) to mono-energetic beams at ``ENERGIES`` from
   each of ``COSINES``: the accepted deposit, unbroadened. Between grid
   energies ``planetary.stretched_response`` stretches the neighbours onto the
   photon's energy. ``CHECKS`` are line energies run directly, to test that.
   [MCNP]

Folded with ``planetary.field_spectrum`` at ``NADIRS``, each basis is the
accepted spectrum it puts into the GRS, counts/32 s per channel. Writes
``basis.npz`` (and every run) to ``<data_root>/mcnp/phaseC/basis``.
phaseC_figures.py (C06-C08) reads it. About 30 min; reruns reuse outputs.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseC/basis")
REGION = "Farside highlands"
NPS_GCR = 2e5
NPS_DECAY = 2e6
NPS_MONO = 5e5
#: Mono-energetic grid, MeV: 16 % steps, fine enough that a stretched
#: neighbour's escape and 511 keV features land within the resolution.
ENERGIES = tuple(np.round(np.geomspace(0.3, 10.0, 25), 4))
COSINES = (-1.0, -0.95, -0.85, -0.65, -0.35, 0.0, 0.35, 0.65, 0.85, 0.95, 1.0)
#: Lines run directly, off the grid, at three directions: the interpolation's test.
CHECKS = (0.847, 1.461, 2.614, 6.129, 7.631)
CHECK_COSINES = (-1.0, 0.0, 1.0)
#: Where the folded bases are computed: (label, nadir cosine to the GRS axis).
#: In high1 the open end points north, so nadir is at -sin(latitude).
NADIRS = (("equator", 0.0), ("75N high1", -np.sin(np.radians(75.0))),
          ("75N high2", np.sin(np.radians(75.0))))
#: How many single-task MCNP runs go at once.
WORKERS = 12


def leakage():
    """``({label: Leakage}, ground)``: the tagged cascade and K, Th, U decay."""
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import LUNAR_PROSPECTOR, map_composition
    from mcstudio.mcnprun import load_settings
    from mcstudio.parallel import recommended_tasks

    settings = load_settings()
    composition = map_composition(REGION)
    ground = P.as_regolith(composition)
    source = P.GalacticCosmicRays(phi=LUNAR_PROSPECTOR.phi)
    shells = (LUNAR_PROSPECTOR.altitude,)
    deck = P.surface_deck(ground, source, NPS_GCR, shells, settings=settings, tagged=True)
    run = P._run(deck, "highlands-gcr-tagged", recommended_tasks(NPS_GCR), OUT, settings,
                 reuse=True)
    parts = P.read_tagged_leakage(run.outputs, source.rate, ground)
    parts["total"] = P.read_leakage(run.outputs, "p", source.rate)
    others = {"K", "Th", "U"}
    for symbol in sorted(others):
        keep = [(s, w) for s, w in composition.weights if s not in others - {symbol}]
        alone = P.as_regolith(P.Composition(f"{composition.name}, {symbol} only", keep,
                                            composition.density))
        rate, _ = P.radioactivity_source(alone)
        deck = P.radioactivity_deck(alone, NPS_DECAY, shells, settings=settings)
        run = P._run(deck, f"highlands-decay-{symbol}", 1, OUT, settings, reuse=True)
        parts[f"{symbol} decay"] = P.read_leakage(run.outputs, "p", rate)
    return parts, ground


def mono(det, energy, mu):
    """Accepted deposit, unbroadened, counts/s per channel per photon/cm2/s."""
    from mcstudio import planetary as P
    from mcstudio.mcnprun import load_settings

    flux = P.OrbitFlux("p", np.array([energy, energy * 1.001]), np.array([1.0]), 100.0)
    deck = P.detector_deck(det, flux, NPS_MONO, direction=mu)
    name = f"mono-{1000 * energy:05.0f}keV-mu{round(100 * mu):+04d}"
    run = P._run(deck, name, 1, OUT, load_settings(), reuse=True)
    return P.read_detector(run.outputs, det, flux, direction=mu).unbroadened


def grid(det, energies, cosines):
    """``deposits[k, d, channel]`` for every pair, WORKERS runs at a time."""
    pairs = [(e, mu) for e in energies for mu in cosines]
    with ThreadPoolExecutor(WORKERS) as pool:
        out = list(pool.map(lambda pair: mono(det, *pair), pairs))
    return np.array(out).reshape(len(energies), len(cosines), -1)


def response(deposits, edges, energies):
    """``R[i, d, channel]`` at each leakage bin centre, by stretching."""
    from mcstudio.planetary import stretched_response

    return np.array([[stretched_response(ENERGIES, deposits[:, d], edges, e)
                      for d in range(len(COSINES))] for e in energies])


def main():
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR

    OUT.mkdir(parents=True, exist_ok=True)
    det = next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS)
    edges = det.channel_edges()
    parts, _ = leakage()
    deposits = grid(det, ENERGIES, COSINES)
    checks = grid(det, CHECKS, CHECK_COSINES)
    columns = [COSINES.index(mu) for mu in CHECK_COSINES]
    stretched = response(deposits, edges, CHECKS)[:, columns]
    for k, e in enumerate(CHECKS):
        ratio = stretched[k].sum(-1) / checks[k].sum(-1)
        print(f"{e:.3f} MeV: interpolated/direct accepted at cos -1, 0, +1: "
              + ", ".join(f"{r:.3f}" for r in ratio))

    lk = parts["total"]
    centres = np.sqrt(lk.energy[1:] * lk.energy[:-1])
    matrix = response(deposits, edges, centres)
    altitude = LUNAR_PROSPECTOR.altitude
    labels = [k for k in parts if k != "total"]
    folded = np.array([[32.0 * P.field_spectrum(parts[k], altitude, nadir, COSINES,
                                                lk.energy, matrix)
                        for _, nadir in NADIRS] for k in labels + ["total"]])
    tagged = folded[:-1].sum(0) - sum(folded[labels.index(f"{s} decay")] for s in ["K", "Th", "U"])
    print("tagged cascade bases re-sum to the untagged one: "
          f"{tagged[0].sum() / folded[-1][0].sum():.6f}")
    np.savez(OUT / "basis.npz", labels=np.array(labels + ["total"]), folded=folded,
             nadirs=np.array([n for _, n in NADIRS]), nadir_labels=np.array([s for s, _ in NADIRS]),
             channel_edges=edges, geb=det.geb, energies=ENERGIES, cosines=COSINES,
             deposits=deposits, checks=CHECKS, check_cosines=CHECK_COSINES,
             check_deposits=checks, check_stretched=stretched, leak_energy=lk.energy,
             leak_mu=lk.mu, leak_current=np.array([parts[k].current for k in labels + ["total"]]),
             leak_error=np.array([parts[k].error for k in labels + ["total"]]))
    print("wrote", OUT / "basis.npz")


if __name__ == "__main__":
    main()
