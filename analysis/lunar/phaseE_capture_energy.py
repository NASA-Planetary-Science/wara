"""Does each element's capture give back its binding energy? (phase E revisit)

    python analysis/lunar/phaseE_capture_energy.py     # 13 MCNP runs, ~5 min

A thermal neutron captured on nucleus A releases the neutron separation
energy S_n of A+1 (plus ~0 kinetic energy), and an ENDF photon-production
evaluation should give it all back as photons. Some do not, and a capture
spectrum that is too soft or too hard moves photons between the 0.75-1.4 MeV
and 2-3 MeV bands that phase E's residual says are wrong in high-Sigma_a
terrain (notes, E06).

Thermal neutrons start at the centre of a 10 cm sphere of one element, at a
density giving at most 0.3 g/cm2 along a radius (and at most 0.3 absorption
lengths), so photons leave it with a few per cent of Compton loss and almost
no absorption. Each element is written as mcstudio writes it in every
planetary deck (``Composition.material_lines``, ``.80c``; Ca as
``20000.62c``). Per capture: the photon count, the photon energy against the
capture-weighted S_n (``SN``), and how the energy splits by band.

Then the strongest lines of Fe, Ti, Sm and Gd against the IAEA's adopted
elemental partial cross-sections (``PGAA``: Choi et al., Database of Prompt
Gamma Rays from Slow Neutron Capture for Elemental Analysis, IAEA 2007),
as photons per 100 captures, and Ti in every installed evaluation
(``TI_TABLES``). Runs go to ``<data_root>/phaseE/capture_energy``.
"""
import re
import subprocess
from pathlib import Path

import numpy as np

from wara.planetary.datadir import data_root

AVOGADRO = 6.02214076e23
RADIUS = 10.0
#: Element thermal absorption cross-section (b, rounded) and mass, to set
#: each sphere's density only.
ELEMENTS = {"H": (0.333, 1.008), "Na": (0.53, 22.99), "Mg": (0.063, 24.305),
            "Al": (0.231, 26.98), "Si": (0.171, 28.09), "K": (2.1, 39.10), "Ca": (0.43, 40.08),
            "Ti": (6.1, 47.87), "Cr": (3.05, 52.00), "Mn": (13.3, 54.94), "Fe": (2.56, 55.85),
            "Sm": (5922.0, 150.36), "Gd": (48890.0, 157.25)}
#: Capture-weighted S_n (MeV): each isotope's abundance x thermal capture
#: cross-section, AME separation energies of the compound nucleus.
SN = {"H": 2.225, "Na": 6.959, "Mg": 8.39, "Al": 7.725, "Si": 8.50, "K": 7.79, "Ca": 8.36,
      "Ti": 8.27, "Cr": 9.24, "Mn": 7.270, "Fe": 7.78, "Sm": 7.96, "Gd": 8.05}
#: IAEA PGAA (2007) adopted elemental sigma_gamma (b) and sigma_0 (b, Ti from
#: its isotopes' values in the same tables).
PGAA = {"Fe": (2.56, {0.3523: 0.273, 1.6128: 0.153, 1.7253: 0.181, 5.9204: 0.225,
                      6.0185: 0.227, 7.6311: 0.653, 7.6455: 0.549}),
        "Ti": (6.08, {0.3417: 1.840, 1.3817: 5.18, 1.4987: 0.297, 1.5859: 0.624,
                      6.4184: 1.96, 6.7601: 2.97}),
        "Sm": (5615.0, {0.3340: 4790.0, 0.4394: 2860.0, 0.5055: 528.0, 0.7374: 597.0}),
        "Gd": (48770.0, {0.0795: 4010.0, 0.1819: 7200.0, 0.9442: 3090.0, 0.9621: 2050.0})}
#: Every installed Ti evaluation: by isotope (natural abundance) or natural.
TI_TABLES = ("80c", "71c", "70c", "66c", "62c", "60c", "50c", "42c")
TI_ISOTOPES = {22046: 8.25, 22047: 7.44, 22048: 73.72, 22049: 5.41, 22050: 5.18}
#: Sm-149 and Gd-157 alone (98.7 % and 81.5 % of natural Sm's and Gd's
#: thermal captures) in every installed evaluation, against PGAA per capture
#: on that isotope: sigma_gamma / (abundance x sigma_0 of the isotope).
ISOTOPE_TESTS = {"Sm149": (62149, ("80c", "71c", "70c", "66c", "50c"), 7.4, 150.0,
                           0.1382 * 40100.0, PGAA["Sm"][1]),
                 "Gd157": (64157, ("80c", "71c", "70c", "66c", "60c", "50c"), 7.9, 157.0,
                           0.1565 * 254000.0, {0.0795: 4010.0, 0.1819: 7200.0,
                                               0.9442: 3090.0, 0.9621: 2050.0})}
BANDS = ((0.0, 0.75), (0.75, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 11.0))
DECK = """capture photons per capture, {name}
1 1 -{rho:.6e} -1 imp:n,p=1
2 0 1 imp:n,p=0

1 so {radius}

mode n p
{material}
sdef erg=2.53e-8 pos=0 0 0
f1:p 1
e1 0.005 1098i 11
nps {nps}
prdmp 2j -1
"""


def density(sym):
    sigma, mass = ELEMENTS[sym]
    per_area = min(0.3, 0.3 * mass / (sigma * 1e-24 * AVOGADRO))   # g/cm2
    return per_area / RADIUS


def deck(sym, nps):
    from mcstudio import planetary as P
    comp = P.Composition(sym, ((sym, 1.0),), density(sym))
    lines = comp.material_lines(1, "80c", available=P._library_check("80c"))
    return DECK.format(name=sym, rho=density(sym), radius=RADIUS, nps=nps,
                       material="\n".join(lines[1:]))


def ti_deck(library, nps):
    if library in ("80c", "71c", "70c"):
        body = " ".join(f"{z}.{library} {a:g}" for z, a in TI_ISOTOPES.items())
    else:
        body = f"22000.{library} 1"
    return DECK.format(name=f"Ti {library}", rho=density("Ti"), radius=RADIUS, nps=nps,
                       material=f"m1 {body}")


def run(root, nps=20_000_000, tasks=4, parallel=7):
    from mcstudio import mcnprun
    settings = mcnprun.load_settings()
    env = mcnprun.mcnp_environment(settings)
    todo = []
    decks = {sym: (lambda s=sym: deck(s, nps)) for sym in ELEMENTS}
    decks.update({f"Ti-{lib}": (lambda lib=lib: ti_deck(lib, nps)) for lib in TI_TABLES})
    for name, (zaid, libs, _, _, _, _) in ISOTOPE_TESTS.items():
        sym = name[:2]
        decks.update({f"{name}-{lib}": (lambda z=zaid, lib=lib, sym=sym: DECK.format(
            name=f"{z}.{lib}", rho=density(sym), radius=RADIUS, nps=nps,
            material=f"m1 {z}.{lib} 1")) for lib in libs})
    for name, make in decks.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        if (d / "outp").exists():
            continue
        (d / "deck.i").write_text(make())
        todo.append(d)
    running = []
    while todo or running:
        while todo and len(running) < parallel:
            d = todo.pop(0)
            running.append(subprocess.Popen(
                [settings.executable, "i=deck.i", "o=outp", "r=runtpe", "tasks", str(tasks)],
                cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        running[0].wait()
        running = [p for p in running if p.poll() is None]


def read(path):
    """``(bin upper edges, photons per source per bin, captures per source)``."""
    text = Path(path).read_text(errors="ignore")
    block = text[text.index("1tally        1"):]
    block = block[block.index("energy"):]
    rows = re.findall(r"^\s+(\d\.\d+E[+-]\d+)\s+(\d\.\d+E[+-]\d+)\s+\d\.\d+", block, re.MULTILINE)
    e = np.array([float(a) for a, _ in rows])[:1100]
    c = np.array([float(b) for _, b in rows])[:1100]
    capture = float(re.search(r"capture\s+\d+\s+([\d.E+-]+)", text).group(1))
    return e, c, capture


def per_capture(root):
    out = {}
    for sym in ELEMENTS:
        e, c, capture = read(root / sym / "outp")
        lo = np.r_[0.0, e[:-1]]
        mid = 0.5 * (lo + e)
        n = c[1:].sum() / capture            # bin 0 is everything below 5 keV
        energy = (c[1:] * mid[1:]).sum() / capture
        bands = [(c[1:] * mid[1:])[(mid[1:] >= a) & (mid[1:] < b)].sum() / capture
                 for a, b in BANDS]
        out[sym] = {"photons": n, "energy": energy, "sn": SN[sym], "bands": bands,
                    "captures": capture}
    return out


def lines(path, wanted, width=0.012):
    """Photons per 100 captures in each line of *wanted* (MeV): the bins
    within *width* of it, over the median of the 60 keV either side."""
    e, c, capture = read(path)
    mid = 0.5 * (np.r_[0.0, e[:-1]] + e)
    out = {}
    for line in wanted:
        near = np.abs(mid - line) <= width
        side = (np.abs(mid - line) > width) & (np.abs(mid - line) <= width + 0.06)
        out[line] = 100 * (c[near].sum() - near.sum() * np.median(c[side])) / capture
    return out


def main():
    root = data_root("phaseE") / "capture_energy"
    run(root)
    res = per_capture(root)
    head = " ".join(f"{a:g}-{b:g}" for a, b in BANDS)
    print(f"{'':3s} {'photons':>8s} {'E_gamma':>8s} {'S_n':>6s} {'ratio':>6s}   "
          f"MeV per capture by band ({head})")
    for sym, r in res.items():
        print(f"{sym:3s} {r['photons']:8.2f} {r['energy']:8.3f} {r['sn']:6.2f} "
              f"{r['energy'] / r['sn']:6.3f}   " + " ".join(f"{b:5.2f}" for b in r["bands"]))
    print("\nlines per 100 captures: IAEA PGAA / MCNP as mcstudio writes it")
    for sym, (sigma0, table) in PGAA.items():
        got = lines(root / sym / "outp", table)
        print(f"{sym:3s} " + "  ".join(f"{k * 1000:.0f}: {100 * v / sigma0:5.1f} / {got[k]:5.1f}"
                                       for k, v in table.items()))
    print("\nTi by evaluation, per 100 captures (photons, MeV per capture, lines)")
    sigma0, table = PGAA["Ti"]
    print(f"{'PGAA':8s} {'':14s} " + "  ".join(f"{k * 1000:.0f}: {100 * v / sigma0:5.1f}"
                                               for k, v in table.items()))
    for lib in TI_TABLES:
        path = root / f"Ti-{lib}" / "outp"
        e, c, capture = read(path)
        mid = 0.5 * (np.r_[0.0, e[:-1]] + e)
        got = lines(path, table)
        print(f"{lib:8s} {c[1:].sum() / capture:5.2f} {(c[1:] * mid[1:]).sum() / capture:6.2f}   "
              + "  ".join(f"{k * 1000:.0f}: {got[k]:5.1f}" for k in table))
    for name, (_, libs, _, _, sigma, table) in ISOTOPE_TESTS.items():
        print(f"\n{name} by evaluation, per 100 captures on it")
        print(f"{'PGAA':8s} " + "  ".join(f"{k * 1000:.0f}: {100 * v / sigma:5.1f}"
                                          for k, v in table.items()))
        for lib in libs:
            got = lines(root / f"{name}-{lib}" / "outp", table)
            print(f"{lib:8s} " + "  ".join(f"{k * 1000:.0f}: {got[k]:5.1f}" for k in table))


if __name__ == "__main__":
    main()
