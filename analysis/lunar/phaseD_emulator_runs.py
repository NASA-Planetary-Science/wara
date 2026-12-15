"""The composition library the emulator is fitted on (phase D, plan 1.3).

    python analysis/lunar/phaseD_emulator_runs.py

Per-pixel MCNP is out of reach (~10^4 pixels). Instead a library of
compositions spanning the lunar range is run once, and phase D fits how each
element's line yield and each neutron rate depend on a few transport
parameters (``wara.planetary.lp_emulator``).

The library is ``lp_emulator.design()``: 30 Latin-hypercube points in FeO,
TiO2, Al2O3, Th, Sm/Th, H and regolith temperature, with the oxides tied
together the way lunar rocks tie them, and six anchors (three Apollo soils,
a ferroan anorthosite, a high-Ti mare, a cold wet polar highland).

For each composition, at LP's modulation and 100 km:

1. the cosmic-ray cascade, photon leakage tagged by producer (``tagged=True``),
   with the regolith at its temperature (``tmp``, free gas); [MCNP]
2. K, Th and U decay; [MCNP]
3. the three LP neutron detectors (Cd- and Sn-covered 3He, borated plastic)
   in the orbital neutron flux (gravity, the spacecraft's speed). [MCNP]

The GRS is not run per composition: its fine direction-resolved response
(phase C step 4) folds any leakage. Writes ``emu-NN.npz`` per composition
to ``<data_root>/mcnp/phaseD/emulator``. About 4 h on 32 cores; reruns reuse
finished stages, so it resumes after an interruption.
"""
import sys
import time

import numpy as np

from wara.planetary.datadir import data_root

OUT = data_root("mcnp/phaseD/emulator")
NPS = 1e5
NPS_DECAY = 5e5
NPS_DETECTOR = 1e6


def run_one(index, ground, settings):
    from dataclasses import replace

    from mcstudio import planetary as P
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR
    from mcstudio.parallel import recommended_tasks

    name = f"emu-{index:02d}"
    target = OUT / f"{name}.npz"
    if target.exists():
        return target
    mission = LUNAR_PROSPECTOR
    source = P.GalacticCosmicRays(phi=mission.phi)
    altitude = mission.altitude
    deck = P.surface_deck(ground, source, NPS, (altitude,), settings=settings, tagged=True)
    run = P._run(deck, f"{name}-gcr", recommended_tasks(NPS), OUT, settings, reuse=True)
    tagged = P.read_tagged_leakage(run.outputs, source.rate, ground)
    neutrons = P.read_leakage(run.outputs, "n", source.rate, emax=source.emax)
    photons = P.read_leakage(run.outputs, "p", source.rate)
    decay = {}
    for symbol in ("K", "Th", "U"):
        others = {"K", "Th", "U"} - {symbol}
        comp = ground.top
        keep = [(s, w) for s, w in comp.weights if s not in others]
        alone = replace(ground, layers=(P.Layer(P.Composition(f"{comp.name}, {symbol}", keep,
                                                              comp.density), ground.depth),))
        rate, pieces = P.radioactivity_source(alone)
        if not pieces:
            continue
        deck = P.radioactivity_deck(alone, NPS_DECAY, (altitude,), settings=settings)
        drun = P._run(deck, f"{name}-decay-{symbol}", 1, OUT, settings, reuse=True)
        decay[symbol] = P.read_leakage(drun.outputs, "p", rate).current
    flux = P.orbit_flux(neutrons, altitude, speed=mission.orbital_speed(altitude))
    rates, errors = {}, {}
    for k, det in enumerate(mission.detectors):
        if det.name == GRS:
            continue
        deck = P.detector_deck(det, flux, NPS_DETECTOR, settings=settings)
        drun = P._run(deck, f"{name}-det{k + 1}", 1, OUT, settings, reuse=True)
        response = P.read_detector(drun.outputs, det, flux)
        rates[det.name], errors[det.name] = response.rate, response.error
    comp = ground.top
    labels = list(tagged)
    # fast_gate: read_detector applies BoronPlastic's capture gate (mcstudio
    # since 2026-12-14); phaseD_figures.library() gates older entries itself.
    np.savez(target, fast_gate=True, symbols=np.array([s for s, _ in comp.weights]),
             weights=np.array([w for _, w in comp.weights]), density=comp.density,
             temperature=ground.temperature, name=comp.name,
             tag_labels=np.array(labels), tagged=np.array([tagged[k].current for k in labels]),
             tag_error=np.array([tagged[k].error for k in labels]),
             photon_energy=photons.energy, mu=photons.mu, photons=photons.current,
             photon_error=photons.error,
             neutron_energy=neutrons.energy, neutrons=neutrons.current,
             neutron_error=neutrons.error,
             decay_symbols=np.array(list(decay)), decay=np.array(list(decay.values())),
             orbit_neutron_energy=flux.energy, orbit_neutron_flux=flux.flux,
             detectors=np.array(list(rates)), rates=np.array(list(rates.values())),
             rate_errors=np.array(list(errors.values())), nps=NPS)
    return target


def main():
    from mcstudio.mcnprun import load_settings

    from wara.planetary.lp_emulator import design, to_regolith

    OUT.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    grounds = [to_regolith(entry) for entry in design()]
    only = [int(a) for a in sys.argv[1:]] or range(len(grounds))
    for i in only:
        t = time.time()
        run_one(i, grounds[i], settings)
        print(f"emu-{i:02d} {grounds[i].top.name}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
