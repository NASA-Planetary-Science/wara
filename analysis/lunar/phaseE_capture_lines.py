"""Which ACE tables emit Ca's and Mg's capture lines (phase E revisit).

    python analysis/lunar/phaseE_capture_lines.py     # six MCNP runs, ~2 min

Thermal neutrons start at the centre of a 20 cm sphere of one element and the
photon current out of it is tallied in 10 keV bins. Each line's counts over
the local median, per 100 captures, are printed beside ENSDF's evaluated
thermal-capture intensity for 40Ca(n,gamma) (Nuclear Data Sheets, from the
NNDC). The sphere attenuates every line, the low ones most: compare the
pattern between tables, not absolute numbers. Runs go to
``<data_root>/phaseE/capture_lines``.
"""
import re
import subprocess
from pathlib import Path

import numpy as np

from wara.planetary.datadir import data_root

CASES = {"ca80": ("20040.80c", 1.55), "ca70": ("20040.70c", 1.55), "ca71": ("20040.71c", 1.55),
         "ca62": ("20000.62c", 1.55), "mg80": ("12024.80c", 1.74), "mg62": ("12000.62c", 1.74)}
#: (MeV, per 100 captures); ENSDF for 40Ca(n,g), None where not compared.
LINES = {"ca": [(0.5195, 13.4), (1.9426, 88.5), (2.0016, 18.9), (2.0098, 11.5),
                (2.5759, None), (2.6065, 1.6), (3.6102, 6.0), (4.4188, 17.1),
                (5.9004, 7.0), (6.4207, 43.5)],
         "mg": [(0.585, None), (0.975, None), (1.809, None), (2.828, None),
                (3.302, None), (3.917, None)]}
DECK = """capture photons, {zaid}
1 1 -{rho} -1 imp:n,p=1
2 0 1 imp:n,p=0

1 so 20

mode n p
m1 {zaid} 1
sdef erg=2.53e-8 pos=0 0 0
f1:p 1
e1 0.1 989i 10
nps 3000000
prdmp 2j -1
"""


def run(root):
    from mcstudio import mcnprun
    settings = mcnprun.load_settings()
    env = mcnprun.mcnp_environment(settings)
    procs = []
    for name, (zaid, rho) in CASES.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        if (d / "outp").exists():
            continue
        (d / "deck.i").write_text(DECK.format(zaid=zaid, rho=rho))
        procs.append(subprocess.Popen(
            [settings.executable, "i=deck.i", "o=outp", "r=runtpe", "tasks", "4"], cwd=d,
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()


def spectrum(path):
    text = Path(path).read_text(errors="ignore")
    block = text[text.index("1tally        1"):]
    block = block[block.index("energy"):]
    rows = re.findall(r"^\s+(\d\.\d+E[+-]\d+)\s+(\d\.\d+E[+-]\d+)\s+\d\.\d+", block, re.MULTILINE)
    e = np.array([float(a) for a, _ in rows])[:990]
    c = np.array([float(b) for _, b in rows])[:990]
    capture = float(re.search(r"capture\s+\d+\s+([\d.E+-]+)", text).group(1))
    return e, c, capture


def main():
    root = data_root("phaseE") / "capture_lines"
    run(root)
    for name in CASES:
        e, c, capture = spectrum(root / name / "outp")
        cells = []
        for line, ensdf in LINES[name[:2]]:
            k = np.searchsorted(e, line)
            excess = c[max(k - 1, 0):k + 2].sum() - 3 * np.median(c[max(k - 10, 0):k + 10])
            ref = "" if ensdf is None else f" ({ensdf})"
            cells.append(f"{line:.3f}: {100 * excess / capture:4.1f}{ref}")
        print(f"{name} {CASES[name][0]:10s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
