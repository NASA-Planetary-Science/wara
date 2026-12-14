"""Phase C figures: the LP GRS model -- veto, direction, and what they change.

    python analysis/lunar/phaseC_figures.py              # all
    python analysis/lunar/phaseC_figures.py angular      # some

Reads phaseC_angular_response.py's MCNP table from the data drive; C02 also
needs the mission cache (analysis/lunar/build_mission.py) for the measured
orientation response. Writes PNG (200 dpi) + PDF to
docs/lunar-maps/figures/phaseC/. Each figure is described in
docs/lunar-maps/notes.md under the phase-C entry.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary.datadir import data_root

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phaseC"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})
LINES = {"Th 2.614 MeV": 2.6145, "K 1.461 MeV": 1.4608}
ALTITUDE = 100.0
_cache = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def meta():
    if "meta" not in _cache:
        _cache["meta"] = json.loads((data_root("mcnp/phaseC/angular")
                                     / "angular_response.json").read_text())
    return _cache["meta"]


def tubes():
    """The two models: no phototubes, and the tubes fitted to the calibration."""
    return {"no phototubes": [0.0, 0.0], "phototubes fitted": meta()["tube_fit"]["tubes"]}


def table(model):
    """``{energy: (iso row, mu, photopeak, accepted, rejected)}`` for one model."""
    out = {}
    for e in LINES.values():
        sel = [r for r in meta()["rows"] if r["energy"] == e and r["tubes"] == model]
        iso = next(r for r in sel if r["cosine"] is None)
        beams = sorted((r for r in sel if r["cosine"] is not None), key=lambda r: r["cosine"])
        out[e] = (iso, *(np.array([r[k] for r in beams]) for k in
                         ("cosine", "photopeak", "accepted", "rejected")))
    return out


def by_latitude(lat, mu, area, flipped=False):
    """Disc-averaged area at each latitude. In high1 the spin axis -- and the
    GRS's open end -- points to ecliptic (lunar) north (Lawrence et al. 2004
    sec. 3.3.5; Feldman et al. 2004 sec. 4.1: the closed end faced the south
    pole before the flip), so nadir sits at cosine ``-sin(lat)`` to it."""
    from mcstudio.planetary import disc_average

    sign = 1.0 if flipped else -1.0
    return np.array([disc_average(mu, area, sign * np.sin(np.radians(la)), ALTITUDE)
                     for la in lat])


def angular():
    """C01: effective area by arrival direction; the calibration check."""
    models = tubes()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, (name, e) in zip(axes, LINES.items()):
        top = 0.0
        for (label, model), ls in zip(models.items(), (":", "-")):
            iso, mu, peak, acc, rej = table(model)[e]
            theta = np.degrees(np.arccos(mu))
            top = max(top, peak.max(), acc.max(), rej.max())
            fitted = ls == "-"
            ax.plot(theta, peak, ls, marker="o" if fitted else None, ms=3, c="C3",
                    label=f"accepted photopeak, {label}")
            ax.plot(theta, acc, ls, marker="s" if fitted else None, ms=3, c="C0",
                    label=f"accepted, all, {label}")
            if fitted:
                ax.plot(theta, rej, "^-", ms=3, c="0.5", label="rejected (vetoed)")
                mean = 0.5 * np.trapezoid(peak, mu)
                ax.text(0.03, 0.03, f"photopeak, isotropic run: {iso['photopeak']:.2f} cm$^2$\n"
                        f"mean of the 21 beams: {mean:.2f} cm$^2$", transform=ax.transAxes,
                        fontsize=8, bbox={"fc": "w", "ec": "0.8"})
        ax.set(xlabel="angle between the GRS axis (open, crystal-tube end) and the source (deg)",
               title=f"{name}: veto 55 keV, FWHM 0.103$\\sqrt{{E}}$")
        ax.set_xticks(np.arange(0, 181, 30))
        ax.set_ylim(0, 1.08 * top)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("effective area (cm$^2$)")
    axes[1].set_ylabel("effective area (cm$^2$)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=8, ncol=5, loc="lower left",
               bbox_to_anchor=(0.03, -0.06))
    ax = axes[2]
    m = meta()
    width = 0.2
    labels = []
    for k, energy in enumerate(("1.2745", "1.3325")):
        src = "$^{22}$Na" if k == 0 else "$^{60}$Co"
        bars = [[m["calibration"][energy][e] for e in ("open", "closed")],
                [m["calibration_model"][energy][e] for e in ("open", "closed")]]
        for model in models.values():
            cal = {r["cosine"]: r["photopeak"] for r in m["rows"] if r["tubes"] == model
                   and abs(r["energy"] - float(energy)) < 1e-6 and r["cosine"] is not None}
            bars.append([cal[1.0] / cal[0.0], cal[-1.0] / cal[0.0]])
        xs = np.array([2 * k, 2 * k + 1])
        for b, (vals, c, lab) in enumerate(zip(bars, ("k", "C1", "0.75", "C3"), (
                "measured (Feldman 2004, figs. 9-10)", "Prettyman's MCNPX, same figures",
                "ours, no phototubes", "ours, phototubes fitted"))):
            ax.bar(xs + (b - 1.5) * width, vals, width, color=c, label=lab if k == 0 else None)
        labels += [f"{src} {float(energy):.2f} MeV\nopen end", f"{src} {float(energy):.2f} MeV\nclosed end"]
    ax.set_xticks(np.arange(4), labels, fontsize=7)
    ax.axhline(1, c="0.5", lw=0.6)
    fit = m["tube_fit"]
    ax.set(ylabel="photopeak, end-on / side-on", ylim=(0, 1.25),
           title=f"Pre-flight calibration: tubes {fit['tubes'][0]:g} (crystal), "
                 f"{fit['tubes'][1]:g} (shield) g/cm$^2$")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.suptitle("The LP GRS (mcstudio model) to a parallel beam: 90 deg is side-on, "
                 "0 the crystal's phototube end, 180 the shield's thick bottom and its phototube")
    fig.tight_layout()
    save(fig, "C01_angular_response")


def orientation():
    """C02: the latitude response the model predicts, against the spin-flip measurement."""
    from wara.planetary.lp_level1 import read_level1_spectra
    from wara.planetary.lp_mission import LPGrsMission, energy_scale
    from wara.planetary.lp_reduce import fit_orientation

    models = tubes()
    lat = np.linspace(-85, 85, 69)
    orient = fit_orientation(LPGrsMission.open(), read_level1_spectra("high1").bounds,
                             energy_scale())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, (name, en) in enumerate(LINES.items()):
        ax = axes[1 + k]
        meas = orient.log_response("high1", lat, [en])[:, 0]
        ax.plot(lat, meas, c="k", lw=1.6,
                label="measured, spin flip (phase A): the whole band,\n"
                      "of which K, Th and U are 2-4 %")
        for (label, model), ls in zip(models.items(), (":", "-")):
            iso, mu, peak, acc, _ = table(model)[en]
            a1 = by_latitude(lat, mu, peak)
            odd = 0.5 * (np.log(a1) - np.log(a1[::-1]))
            ax.plot(lat, odd, ls, c="C3", label=f"model photopeak, {label}")
            aa = by_latitude(lat, mu, acc)
            ax.plot(lat, 0.5 * (np.log(aa) - np.log(aa[::-1])), ls, c="C0", lw=0.9,
                    label=f"model accepted, all, {label}")
            if ls == "-":
                c = "C3" if k == 0 else "C2"
                axes[0].plot(lat, a1 / iso["photopeak"], c=c, label=f"{name}, high1")
                axes[0].plot(lat, by_latitude(lat, mu, peak, flipped=True) / iso["photopeak"],
                             c=c, ls="--", label=f"{name}, high2 (flipped)")
        i75 = np.argmin(abs(lat - 75))
        ax.text(0.03, 0.03, f"at 75N: band, measured {np.exp(meas[i75]):.3f}; "
                f"line, model {np.exp(odd[i75]):.3f}", transform=ax.transAxes, fontsize=8,
                bbox={"fc": "w", "ec": "0.8"})
        ax.axhline(0, c="0.5", lw=0.6)
        ax.set(xlabel="latitude (deg)", ylabel="odd part of ln r (high1)", title=name)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
    ax = axes[0]
    ax.axhline(1, c="0.5", lw=0.6)
    ax.set(xlabel="latitude (deg)", ylabel="photopeak over the disc / isotropic",
           title="What the isotropic assumption misses (tubes fitted)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.suptitle("GRS axis along the spin axis: the Moon side-on at the equator, end-on at "
                 "the poles (100 km). The line's response is twice the band's: the band is "
                 "continuum, whose response needs the GCR run (phase C step 3)")
    fig.tight_layout()
    save(fig, "C02_orientation_model")


FIGS = {"angular": angular, "orientation": orientation}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
