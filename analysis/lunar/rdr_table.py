"""Per-record summary of the LP-GRS RDR: housekeeping plus window counts.

    python analysis/lunar/rdr_table.py

One row per 32-s record of the whole mission. The spectra are summed into
energy windows on the Level-1 energy scale (the RDR spectra are already
gain-corrected onto it), so questions about subsets of records need not
re-read 5 GB. Cached as <data_root>/lp_grs_rdr/record_table.npz.
"""
import numpy as np

from wara.planetary.datadir import data_root
from wara.planetary.lp import read_grs_day
from wara.planetary.lp_level1 import read_level1_spectra

WINDOWS = {"total": (0.0, 99.0), "e03_1": (0.3, 1.0), "th": (2.4, 2.8),
           "k": (1.3, 1.5), "o6": (5.9, 6.4), "e7_9": (7.0, 9.0),
           "e8_9": (8.0, 9.0), "overflow": (9.05, 99.0)}


def build():
    root = data_root("lp_grs_rdr", create=False)
    energy = read_level1_spectra("high1").energy
    cols = {k: [] for k in ("t", "lat", "lon", "alt", "deadtime", "overload",
                            "temperature")}
    win = {f"acc_{k}": [] for k in WINDOWS} | {f"rej_{k}": [] for k in WINDOWS}
    peak = []
    for x in sorted(root.glob("*_grs.xml")):
        d = read_grs_day(x)
        cols["t"].append(d.time_doy - 1.0)
        cols["lat"].append(d.latitude)
        cols["lon"].append(d.longitude)
        cols["alt"].append(d.altitude_km)
        cols["deadtime"].append(d.deadtime)
        cols["overload"].append(d.overload)
        cols["temperature"].append(d.temperature)
        for name, (lo, hi) in WINDOWS.items():
            sel = (energy >= lo) & (energy < hi)
            win[f"acc_{name}"].append(d.spectra[:, sel].sum(1))
            win[f"rej_{name}"].append(d.rejected[:, sel].sum(1))
        # largest single channel above 7 MeV, and where: spike vs broad
        hi = d.spectra[:, energy >= 7.0]
        peak.append(np.column_stack([hi.max(1), hi.argmax(1)]))
    out = {k: np.concatenate(v) for k, v in (cols | win).items()}
    pk = np.concatenate(peak)
    out["acc_max_ch_7plus"], out["acc_argmax_7plus"] = pk[:, 0], pk[:, 1]
    np.savez_compressed(root / "record_table.npz", **out)
    return out


if __name__ == "__main__":
    t = build()
    print(len(t["t"]), "records;", ", ".join(sorted(t)))
