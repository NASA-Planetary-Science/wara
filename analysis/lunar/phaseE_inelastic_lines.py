"""Ca's and Mg's fast-neutron photon lines, table by table (phase E revisit).

    python analysis/lunar/phaseE_inelastic_lines.py     # 42 MCNP runs, ~15 min

The rebuild on ENDF/B-VI Ca and Mg changed their fast-neutron photon yields
too (Ca +23 %, Mg -13 % in phase C's basis), and the capture-line test says
nothing about those. Here neutrons of one energy start at the centre of a
0.5 cm sphere of the natural element. The photon current out of the sphere
is tallied in 10 keV bins and the neutron flux in it with F4. Each line's
counts in a window wide enough for ENDF/B-VI's histogrammed lines (``.62c``
spreads a line into a 40-160 keV box), over the sidebands' median, divided by
(atoms/cm3 x neutron path length), is its production cross-section, in mb.

The sphere is thin: a neutron crosses ~1 % of a mean free path, and a photon
loses 2-4 % on its way out. That loss is corrected with a mean exit path of
0.75 R and the photon attenuation of the element (``MU_RHO``).

Tables: ENDF/B-VIII.0 (``.80c``) and ENDF/B-VII.0 (``.70c``) by isotope, at
natural abundance, against ENDF/B-VI's natural ``.62c``. Runs go to
``<data_root>/phaseE/inelastic_lines``. The measured cross-sections it is
compared with (``MEASURED``) are TANGRA's angle-integrated values at 14.1
MeV, Prusachenko et al., arXiv:2508.19925 (submitted to Chinese Physics C).
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from wara.planetary.datadir import data_root

AVOGADRO = 6.02214076e23
RADIUS = 0.5
#: Natural abundances (atom %), IUPAC.
ISOTOPES = {"ca": {20040: 96.941, 20042: 0.647, 20043: 0.135, 20044: 2.086, 20046: 0.004,
                   20048: 0.187},
            "mg": {12024: 78.99, 12025: 10.00, 12026: 11.01},
            "ti": {22046: 8.25, 22047: 7.44, 22048: 73.72, 22049: 5.41, 22050: 5.18}}
ELEMENT = {"ca": (20000, 1.55, 40.078), "mg": (12000, 1.74, 24.305), "ti": (22000, 4.51, 47.867)}
#: Photon mass attenuation (cm2/g) near 1.5 and 3.5 MeV, NIST XCOM; linear
#: in log E between.
MU_RHO = {"ca": ((1.5, 0.0520), (3.5, 0.0346)), "mg": ((1.5, 0.0512), (3.5, 0.0322)),
          "ti": ((1.5, 0.0494), (3.5, 0.0336))}
LIBRARIES = ("80c", "70c", "62c")
ENERGIES = (2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 14.0)
#: Lines (MeV), their windows (MeV) and what makes them.
LINES = {"ca": [(3.737, 3.60, 3.80, "40Ca 3- -> g.s. (n,n')"),
                (3.904, 3.80, 4.00, "40Ca 2+ -> g.s. (n,n')"),
                (0.770, 0.70, 0.84, "40Ca(n,p)40K"), (0.891, 0.84, 0.93, "40Ca(n,p)40K"),
                (1.159, 1.10, 1.22, "40Ca(n,p)40K"), (2.814, 2.74, 2.88, "40Ca(n,d)39K")],
         "mg": [(1.369, 1.25, 1.45, "24Mg 2+ -> g.s. (n,n')"),
                (2.754, 2.68, 2.83, "24Mg 4123 -> 1369"), (1.809, 1.74, 1.88, "26Mg 2+ (n,n')"),
                (0.585, 0.53, 0.64, "25Mg (n,n')"), (0.975, 0.92, 1.03, "25Mg (n,n')")],
         "ti": [(0.984, 0.93, 1.04, "48Ti 2+ -> g.s. (n,n')"),
                (1.312, 1.26, 1.36, "48Ti 4+ -> 2+ (n,n')"),
                (0.889, 0.85, 0.93, "46Ti 2+ -> g.s. (n,n')"),
                (1.437, 1.39, 1.48, "48Ti (n,n') / 48Sc"),
                (2.241, 2.19, 2.29, "48Ti 2421 -> 2+? (n,n')")]}
#: TANGRA at 14.1 MeV, mb (Prusachenko et al. 2025, natural Ca).
MEASURED = {3.737: (88, 9), 3.904: (39, 5), 0.770: (40, 5), 0.891: (48, 5), 1.159: (29, 4),
            2.814: (28, 4)}
SIDEBAND = 0.06
DECK = """inelastic photons, {name}
1 1 -{rho} -1 imp:n,p=1
2 0 1 imp:n,p=0

1 so {radius}

mode n p
{material}
sdef erg={energy} pos=0 0 0
f1:p 1
e1 0.1 989i 10
f4:n 1
nps {nps}
prdmp 2j -1
"""


def material(element, library):
    if library == "62c":
        return f"m1 {ELEMENT[element][0]}.62c 1"
    body = " ".join(f"{z}.{library} {a:g}" for z, a in ISOTOPES[element].items())
    return f"m1 {body}"


def cases():
    for element in ELEMENT:
        for library in LIBRARIES:
            for energy in ENERGIES:
                yield f"{element}{library}-{energy:04.1f}", element, library, energy


def run(root, nps, tasks=4, parallel=7):
    from mcstudio import mcnprun
    settings = mcnprun.load_settings()
    env = mcnprun.mcnp_environment(settings)
    todo = []
    for name, element, library, energy in cases():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        if (d / "outp").exists():
            continue
        (d / "deck.i").write_text(DECK.format(
            name=name, rho=ELEMENT[element][1], radius=RADIUS, material=material(element, library),
            energy=energy, nps=nps))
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
    """``(energy, photons per source neutron per bin, neutron path length per
    source neutron in cm)``."""
    text = Path(path).read_text(errors="ignore")
    block = text[text.index("1tally        1"):]
    block = block[block.index("energy"):]
    rows = re.findall(r"^\s+(\d\.\d+E[+-]\d+)\s+(\d\.\d+E[+-]\d+)\s+\d\.\d+", block, re.MULTILINE)
    e = np.array([float(a) for a, _ in rows])[:990]
    c = np.array([float(b) for _, b in rows])[:990]
    f4 = text[text.index("1tally        4"):]
    flux = float(re.search(r"cell  1\s+([\d.E+-]+)", f4).group(1))
    volume = 4.0 / 3.0 * np.pi * RADIUS ** 3
    return e, c, flux * volume


def mu(element, line):
    (e0, m0), (e1, m1) = MU_RHO[element]
    t = np.log(line / e0) / np.log(e1 / e0)
    return (m0 + t * (m1 - m0)) * ELEMENT[element][1]


def cross_sections(root):
    """``{(element, library): {line: [mb at each of ENERGIES]}}``."""
    out = {}
    for name, element, library, energy in cases():
        e, c, path = read(root / name / "outp")
        n = ELEMENT[element][1] / ELEMENT[element][2] * AVOGADRO
        table = out.setdefault((element, library), {line[0]: [] for line in LINES[element]})
        for line, lo, hi, _ in LINES[element]:
            inside = (e > lo) & (e <= hi)
            side = ((e > lo - SIDEBAND) & (e <= lo)) | ((e > hi) & (e <= hi + SIDEBAND))
            excess = c[inside].sum() - inside.sum() * np.median(c[side])
            escape = np.exp(-mu(element, line) * 0.75 * RADIUS)
            table[line].append(excess / escape / (n * path) * 1e27)
    return out


def main():
    root = data_root("phaseE") / "inelastic_lines"
    run(root, nps=int(sys.argv[1]) if len(sys.argv) > 1 else 20_000_000)
    xs = cross_sections(root)
    print("production cross-sections (mb) at E_n =", ", ".join(f"{e:g}" for e in ENERGIES), "MeV")
    for element in ELEMENT:
        for line, _, _, what in LINES[element]:
            ref = MEASURED.get(line)
            ref = f"   (TANGRA, 14.1 MeV: {ref[0]} +- {ref[1]})" if ref else ""
            print(f"\n{element} {line:.3f} MeV  {what}{ref}")
            for library in LIBRARIES:
                vals = xs[(element, library)][line]
                print(f"  {library}  " + " ".join(f"{v:7.0f}" for v in vals))
    np.save(root / "cross_sections.npy", {f"{k[0]}-{k[1]}": v for k, v in xs.items()},
            allow_pickle=True)


if __name__ == "__main__":
    main()
