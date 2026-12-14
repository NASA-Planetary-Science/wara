"""The LP GRS in the Moon's whole photon field, by direction (phase C step 3).

    python analysis/lunar/phaseC_gcr_field.py

Phase C steps 1-2 gave the GRS's response to the K and Th lines by arrival
direction. But the counts in every energy band are 96-98 % something else:
the photons cosmic rays make in the ground (and the spacecraft, and the
crystal itself). This script gives the instrument the lunar part of that, with
its directions:

1. cosmic rays at LP's solar modulation into the farside highlands (the
   ground under +-75 deg is highland), and the K, Th and U of the same ground:
   the photons leaving the surface by energy and emergence cosine; [MCNP]
2. the GRS (``mcstudio.lunar_prospector``, veto and fitted phototubes) to a
   parallel beam from each of ``COSINES`` to its axis, in each energy group
   of ``GROUPS``, each beam spread in energy as the field is within the
   group. [MCNP]

``planetary.field_spectrum`` then folds the two for any nadir angle: each
surface cosine bin is a ring of sky with its own radiance (limb brightening
included). phaseC_figures.py does that against the spin-flip measurement.

Writes ``gcr_field.npz`` (and every run) to ``<data_root>/mcnp/phaseC/gcr``.
Needs MCNP configured for mcstudio; about 90 min. Rerunning reuses outputs
whose deck is unchanged.
"""
import sys

import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseC/gcr")
REGION = "Farside highlands"
NPS_GCR = 2e5
NPS_DECAY = 2e6
NPS_BEAM = 1e6
#: Energy groups of the beams, MeV, on the leakage's 10 keV grid. Below 0.3 MeV
#: a photon cannot reach the spectrum's first band.
GROUPS = (0.3, 0.5, 0.75, 1.1, 1.6, 2.3, 3.2, 4.5, 6.5, 10.0)
#: Neutron groups, MeV: 1 eV up (below it gravity and the spacecraft's speed
#: bend the paths, which straight-line rings cannot hold) to 1 GeV. Above
#: 20 MeV MCNP leaves the tables for its physics models, and charged
#: secondaries deposit where they are made (``mode n p e``); the flux there
#: is 0.6 n/cm2/s against 1.1 for 1-20 MeV, so it cannot be left out.
NEUTRON_GROUPS = (1e-6, 1e-3, 0.1, 1.0, 3.0, 8.0, 20.0, 100.0, 1000.0)
NPS_NEUTRON = 5e5
#: Thermal neutrons, below 1 eV, as a separate *estimate*: straight lines, as
#: if gravity and the spacecraft's 1.6 km/s (a 13 meV neutron's speed) did not
#: bend and Doppler-shift them. Kept apart so it can be shown as what it is.
THERMAL_GROUPS = (1e-11, 1e-6)
#: Beam directions, denser toward the ends, where the response changes fastest.
COSINES = (-1.0, -0.95, -0.85, -0.65, -0.35, 0.0, 0.35, 0.65, 0.85, 0.95, 1.0)


def field():
    """The photon leakage (cosmic rays + radioactivity) of REGION."""
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import LUNAR_PROSPECTOR, map_composition
    from mcstudio.mcnprun import load_settings
    from mcstudio.parallel import recommended_tasks

    settings = load_settings()
    ground = P.as_regolith(map_composition(REGION))
    source = P.GalacticCosmicRays(phi=LUNAR_PROSPECTOR.phi)
    shells = (LUNAR_PROSPECTOR.altitude,)
    deck = P.surface_deck(ground, source, NPS_GCR, shells, settings=settings)
    run = P._run(deck, "highlands-gcr", recommended_tasks(NPS_GCR), OUT, settings,
                 reuse=True)
    photons = P.read_leakage(run.outputs, "p", source.rate)
    neutrons = P.read_leakage(run.outputs, "n", source.rate, emax=source.emax)
    rate, _ = P.radioactivity_source(ground)
    deck = P.radioactivity_deck(ground, NPS_DECAY, shells, settings=settings)
    run = P._run(deck, "highlands-decay", 1, OUT, settings, reuse=True)
    decay = P.read_leakage(run.outputs, "p", rate)
    return photons, decay, neutrons, ground


def beam(det, flux, g, mu, groups=GROUPS, nps=NPS_BEAM, tag=""):
    """Counts/s per channel per particle/cm2/s of group *g* from cosine *mu*."""
    from mcstudio import planetary as P
    from mcstudio.mcnprun import load_settings

    lo, hi = np.searchsorted(flux.energy, [groups[g] * (1 - 1e-9), groups[g + 1] * (1 - 1e-9)])
    group = P.OrbitFlux(flux.particle, flux.energy[lo:hi + 1], flux.flux[lo:hi], flux.altitude)
    deck = P.detector_deck(det, group, nps, direction=mu)
    run = P._run(deck, f"grs{tag}-g{g}-mu{mu:+.2f}", 1, OUT, load_settings(), reuse=True)
    response = P.read_detector(run.outputs, det, group, direction=mu)
    total = float(group.flux.sum())
    return response.spectrum / total, response.rejected / total


def main():
    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR

    OUT.mkdir(parents=True, exist_ok=True)
    det = next(d for d in LUNAR_PROSPECTOR.detectors if d.name == GRS)
    gcr, decay, neutrons, ground = field()
    flux = P.orbit_flux(gcr + decay, LUNAR_PROSPECTOR.altitude)
    accepted = np.zeros((len(GROUPS) - 1, len(COSINES), det.channels))
    rejected = np.zeros_like(accepted)
    for g in range(len(GROUPS) - 1):
        for k, mu in enumerate(COSINES):
            accepted[g, k], rejected[g, k] = beam(det, flux, g, mu)
        print(f"group {GROUPS[g]}-{GROUPS[g + 1]} MeV: accepted "
              f"{accepted[g, -1].sum():.1f} (open end) {accepted[g, 5].sum():.1f} (side) "
              f"{accepted[g, 0].sum():.1f} (closed end) cm2", flush=True)
    # The Moon's neutrons, straight-line, into the same instrument; the shield
    # vetoes on their recoil protons and capture alphas too ("-nv": mcstudio
    # _neutron_veto; the "-n" runs on disk were without it).
    nflux = P.orbit_flux(neutrons, LUNAR_PROSPECTOR.altitude, gravity=False, decay=False)
    n_acc = np.zeros((len(NEUTRON_GROUPS) - 1, len(COSINES), det.channels))
    n_rej = np.zeros_like(n_acc)
    for g in range(len(NEUTRON_GROUPS) - 1):
        for k, mu in enumerate(COSINES):
            n_acc[g, k], n_rej[g, k] = beam(det, nflux, g, mu, NEUTRON_GROUPS, NPS_NEUTRON,
                                            "-nv")
        print(f"neutrons {NEUTRON_GROUPS[g]:g}-{NEUTRON_GROUPS[g + 1]:g} MeV: accepted "
              f"{n_acc[g, -1].sum():.2f} (open end) {n_acc[g, 5].sum():.2f} (side) "
              f"{n_acc[g, 0].sum():.2f} (closed end) counts/s per n/cm2/s", flush=True)
    t_acc = np.zeros((1, len(COSINES), det.channels))
    for k, mu in enumerate(COSINES):
        t_acc[0, k], _ = beam(det, nflux, 0, mu, THERMAL_GROUPS, NPS_NEUTRON, "-nvt")
    print(f"thermal neutrons (estimate): accepted {t_acc[0, -1].sum():.2f} (open end) "
          f"{t_acc[0, 5].sum():.2f} (side) {t_acc[0, 0].sum():.2f} (closed end) "
          "counts/s per n/cm2/s", flush=True)
    np.savez(OUT / "gcr_field.npz", thermal_groups=THERMAL_GROUPS, thermal_accepted=t_acc,
             neutron_groups=NEUTRON_GROUPS, neutron_accepted=n_acc, neutron_rejected=n_rej,
             neutron_energy=neutrons.energy, neutron_mu=neutrons.mu,
             neutrons=neutrons.current, groups=GROUPS, cosines=COSINES,
             accepted=accepted, rejected=rejected, channel_edges=det.channel_edges(),
             energy=gcr.energy, mu=gcr.mu, gcr=gcr.current, gcr_error=gcr.error,
             decay=decay.current, altitude=LUNAR_PROSPECTOR.altitude,
             ground_fe=ground.top.weight("Fe"), ground_th=ground.top.weight("Th"),
             ground_k=ground.top.weight("K"))
    print("wrote", OUT / "gcr_field.npz")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
