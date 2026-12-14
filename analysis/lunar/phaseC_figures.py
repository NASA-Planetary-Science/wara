"""Phase C figures: the LP GRS model -- veto, direction, and what they change.

    python analysis/lunar/phaseC_figures.py              # all
    python analysis/lunar/phaseC_figures.py angular      # some

Reads phaseC_angular_response.py's MCNP table from the data drive; C02 also
needs the mission cache (analysis/lunar/build_mission.py) for the measured
orientation response. Writes PNG (200 dpi) + PDF to
docs/lunar-maps/figures/phaseC/. Each figure is described in
docs/lunar-maps/notes.md under the phase-C entry.
"""
import itertools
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
#: The flight BGO's lower threshold, MeV (Prettyman et al. 2006, app. C). The
#: model applies none, so bands reaching below it are not compared.
THRESHOLD = 0.5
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


def measured():
    """Phase A's orientation fit and per-pixel mean spectra (high1 + high2)."""
    if "orient" not in _cache:
        from wara.planetary.lp_level1 import read_level1_spectra
        from wara.planetary.lp_mission import LPGrsMission, energy_scale
        from wara.planetary.lp_reduce import fit_orientation, reduce_pixels

        m, e = LPGrsMission.open(), energy_scale()
        bounds = read_level1_spectra("high1").bounds
        orient = fit_orientation(m, bounds, e)
        _cache.update(orient=orient, e=e, red=reduce_pixels(m, bounds, e, orient))
    return _cache


def gcr():
    """The lunar photon field and the GRS's group-by-direction responses."""
    if "gcr" not in _cache:
        from mcstudio import planetary as P

        z = dict(np.load(data_root("mcnp/phaseC/gcr") / "gcr_field.npz"))
        z["leakage"] = P.Leakage("p", z["energy"], z["mu"], z["gcr"] + z["decay"],
                                 np.zeros_like(z["gcr"]))
        z["gcr_only"] = P.Leakage("p", z["energy"], z["mu"], z["gcr"], np.zeros_like(z["gcr"]))
        z["neutron_leakage"] = P.Leakage("n", z["neutron_energy"], z["neutron_mu"],
                                         z["neutrons"], np.zeros_like(z["neutrons"]))
        _cache["gcr"] = z
    return _cache["gcr"]


def lunar_counts(lat, flipped=False, neutrons=False, thermal=False):
    """Model counts / 32 s per channel at each latitude, ``(len(lat), channels)``:
    the Moon's photons, or with *neutrons* the photons the Moon's neutrons
    make in the instrument."""
    from mcstudio.planetary import field_spectrum

    z = gcr()
    sign = 1.0 if flipped else -1.0
    if thermal:
        args = (z["neutron_leakage"], z["thermal_groups"], z["thermal_accepted"])
        neutrons = True
    elif neutrons:
        args = (z["neutron_leakage"], z["neutron_groups"], z["neutron_accepted"])
    else:
        args = (z["leakage"], z["groups"], z["accepted"])
    return np.array([32.0 * field_spectrum(args[0], float(z["altitude"]),
                                           sign * np.sin(np.radians(la)), z["cosines"],
                                           args[1], args[2], straight=neutrons)
                     for la in lat])


def direct():
    """The direct cosmic-ray runs, or None before phaseC_gcr_direct.py."""
    if "direct" not in _cache:
        path = data_root("mcnp/phaseC/direct") / "gcr_direct.npz"
        _cache["direct"] = dict(np.load(path)) if path.exists() else None
    return _cache["direct"]


def direct_counts(lat, flipped=False):
    """Counts / 32 s per channel from cosmic rays striking the GRS, with the
    Moon's disc taken out of the sky: F [<R>_sky - f_disc <R>_disc(c)]."""
    from mcstudio.planetary import MOON, direction_weights

    z = direct()
    edge = np.arcsin(MOON.radius_km / (MOON.radius_km + float(z["altitude"])))
    share = 0.5 * (1.0 - np.cos(edge))
    sign = 1.0 if flipped else -1.0
    disc = np.array([direction_weights(z["cosines"], sign * np.sin(np.radians(la)),
                                       altitude=float(z["altitude"])) @ z["accepted"]
                     for la in lat])
    return 32.0 * float(z["flux"]) * (z["sky_accepted"][None] - share * disc)


#: How the bases are grouped for the figures: label -> the basis labels in it.
#: An element's capture and its other reactions are kept apart where it matters.
PRODUCERS = {
    "O": ["O capture", "O other"], "Si": ["Si capture", "Si other"],
    "Al": ["Al capture", "Al other"], "Mg": ["Mg capture", "Mg other"],
    "Ca": ["Ca capture", "Ca other"], "Fe capture": ["Fe capture"],
    "Fe other": ["Fe other"], "Ti": ["Ti capture", "Ti other"],
    "other elements": None,
    "bremsstrahlung": ["bremsstrahlung"], "annihilation": ["annihilation"],
    "K decay": ["K decay"], "Th decay": ["Th decay"], "U decay": ["U decay"],
}
#: Line windows of phase B and the strongest cosmic-ray lines, MeV.
WINDOWS = {"K 1.46": (1.25, 1.95), "Th 2.61": (2.40, 2.95), "O 6.13": (5.85, 6.40),
           "Ti 6.76": (6.55, 6.95), "Fe 7.63": (7.30, 7.95)}


def basis(name="basis.npz"):
    """step 4's folded bases, broadened: ``{label: counts/32 s per channel}``
    for each of the npz's nadirs, plus the npz itself. *name* picks the file:
    ``basis-low.npz`` is phaseE_basis.py's refold for the low phase."""
    key = f"basis:{name}"
    if key not in _cache:
        from mcstudio.mcnp_tally_reader import _broadened

        z = dict(np.load(data_root("mcnp/phaseC/basis") / name))
        edges = z["channel_edges"]
        centres = 0.5 * (edges[1:] + edges[:-1])
        percent = 100.0 * float(z["geb"]) / np.sqrt(0.662)
        wide = np.array([[_broadened(f, centres, percent) if f.max() > 0 else f for f in row]
                         for row in z["folded"]])
        labels = [str(x) for x in z["labels"]]
        z["by_label"] = {k: wide[i] for i, k in enumerate(labels)}
        named = {k for v in PRODUCERS.values() if v for k in v}
        rest = [k for k in labels if k not in named and k != "total"]
        z["groups"] = {g: sum(z["by_label"][k] for k in (v if v else rest))
                       for g, v in PRODUCERS.items()}
        z["model"] = sum(z["by_label"][k] for k in labels if k != "total")
        _cache[key] = z
    return _cache[key]


def equator_measured():
    """Measured mean spectrum within 30 deg of the equator, and its channel edges."""
    d = measured()
    red, e = d["red"], d["e"]
    eq = np.abs(red.lat) < 30
    obs = (red.mean[eq] * red.n[eq, None]).sum(0) / red.n[eq].sum()
    return obs, np.r_[e - np.gradient(e) / 2, e[-1] + np.gradient(e)[-1] / 2]


def response():
    """C06: the GRS's fine response, and the stretch between grid energies tested."""
    z = basis()
    edges = z["channel_edges"]
    c = 0.5 * (edges[1:] + edges[:-1])
    width = np.diff(edges)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    side = list(z["cosines"]).index(0.0)
    picks = [3, 8, 13, 18, 22]
    for k, col in zip(picks, plt.cm.viridis(np.linspace(0, 0.9, len(picks)))):
        ax.semilogy(c, z["deposits"][k, side] / width, c=col, lw=0.8,
                    label=f"{z['energies'][k]:.2f} MeV")
    ax.set(xlabel="deposit (MeV)", ylabel="accepted, per MeV per photon/cm2/s (cm2/MeV)",
           title="Mono-energetic photons side-on, unbroadened", xlim=(0, 9), ylim=(1e-3, None))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    k = list(z["checks"]).index(2.614)
    from mcstudio.mcnp_tally_reader import _broadened

    percent = 100.0 * float(z["geb"]) / np.sqrt(0.662)
    for j, (mu, col) in enumerate(zip(z["check_cosines"], ("C0", "C3", "C2"))):
        name = {-1.0: "closed end", 0.0: "side-on", 1.0: "open end"}[float(mu)]
        ax.plot(c, _broadened(z["check_deposits"][k, j], c, percent) / width, c=col,
                lw=1.2, label=f"{name}: run at 2.614 MeV")
        ax.plot(c, _broadened(z["check_stretched"][k, j], c, percent) / width, c=col,
                ls="--", lw=1.0, label=f"{name}: stretched from the grid")
    ax.set(xlabel="deposit (MeV)", ylabel="cm2/MeV, broadened",
           title="The Th line: stretched between grid energies vs run directly", xlim=(0.3, 3))
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[2]
    for j, (mu, m) in enumerate(zip(z["check_cosines"], "o^s")):
        tot = z["check_stretched"][:, j].sum(-1) / z["check_deposits"][:, j].sum(-1)
        peak = []
        for i, e in enumerate(z["checks"]):
            sel = (c > e - 0.05) & (c < e + 0.02)
            peak.append(z["check_stretched"][i, j, sel].sum() / z["check_deposits"][i, j, sel].sum())
        ax.plot(z["checks"], tot, m + "-", c="C0", ms=4, label=f"all accepted, cos {mu:+g}")
        ax.plot(z["checks"], peak, m + "--", c="C3", ms=4, label=f"full-energy peak, cos {mu:+g}")
    ax.axhline(1, c="k", lw=0.7)
    ax.set(xlabel="line energy (MeV)", ylabel="stretched / run directly",
           title="The interpolation at five line energies", ylim=(0.85, 1.15))
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.suptitle(f"The GRS's response on a {len(z['energies'])}-energy x "
                 f"{len(z['cosines'])}-direction grid, stretched in deposit between energies")
    fig.tight_layout()
    save(fig, "C06_fine_response")


def leakfig():
    """C07: the photons leaving the Moon, by what made them."""
    z = basis()
    labels = [str(x) for x in z["labels"]]
    edges = z["leak_energy"]
    c = 0.5 * (edges[1:] + edges[:-1])
    width = np.diff(edges)
    spectra = {k: z["leak_current"][i].sum(1) for i, k in enumerate(labels)}
    named = {k for v in PRODUCERS.values() if v for k in v}
    rest = [k for k in labels if k not in named and k != "total"]
    groups = {g: sum(spectra[k] for k in (v if v else rest)) for g, v in PRODUCERS.items()}
    colours = dict(zip(PRODUCERS, plt.cm.tab20(np.linspace(0, 1, 20))))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.semilogy(c, spectra["total"] / width, c="k", lw=0.8, label="all (untagged run)")
    for g in ("O", "Si", "Fe capture", "Fe other", "Ca", "Ti", "Al", "Mg", "Th decay",
              "K decay"):
        ax.semilogy(c, groups[g] / width, c=colours[g], lw=0.7, label=g)
    ax.set(xlabel="energy (MeV)", ylabel="photons/cm2/s/MeV leaving the surface",
           title="Farside highlands, LP's modulation: the leakage split by FT TAG 4",
           xlim=(0.3, 9), ylim=(1e-4, None))
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    ax = axes[1]
    bands = ((0.3, 0.6), (0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 6.0),
             (6.0, 7.0), (7.0, 9.0))
    total = band_sums(spectra["total"], edges, bands)
    bottom = np.zeros(len(bands))
    x = np.arange(len(bands))
    for g in PRODUCERS:
        share = 100 * band_sums(groups[g], edges, bands) / total
        ax.bar(x, share, 0.7, bottom=bottom, color=colours[g], label=g)
        bottom += share
    ax.set_xticks(x, [f"{lo:g}-{hi:g}" for lo, hi in bands], rotation=30)
    ax.set(xlabel="band (MeV)", ylabel="share of the photons leaving (%)", ylim=(0, 100),
           title="Who made the photons, by band")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    save(fig, "C07_leakage_by_producer")


def basesfig():
    """C08: the accepted spectrum, built from its bases, against the measurement."""
    z = basis()
    edges = z["channel_edges"]
    c = 0.5 * (edges[1:] + edges[:-1])
    width = np.diff(edges)
    obs, e_edges = equator_measured()
    e_c = 0.5 * (e_edges[1:] + e_edges[:-1])
    colours = dict(zip(PRODUCERS, plt.cm.tab20(np.linspace(0, 1, 20))))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    ax.semilogy(e_c, obs / np.diff(e_edges), c="k", lw=1.0, label="measured, |lat| < 30 deg")
    ax.semilogy(c, z["model"][0] / width, c="C3", lw=1.0,
                label="model: the Moon's photons, every basis summed")
    for g in ("O", "Si", "Fe capture", "Fe other", "Ca", "Al", "Mg", "Ti", "annihilation",
              "bremsstrahlung", "Th decay", "K decay"):
        ax.semilogy(c, z["groups"][g][0] / width, c=colours[g], lw=0.6, label=g)
    ax.axvspan(0, THRESHOLD, color="0.9", zorder=0)
    ax.set(ylabel="counts / 32 s / MeV, accepted", ylim=(1, None),
           title="The accepted spectrum at the equator, built from per-producer bases")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
    ax = axes[1]
    model_on_obs = np.diff(np.interp(e_edges, edges, np.r_[0, np.cumsum(z["model"][0])]))
    ax.plot(e_c, 100 * model_on_obs / obs, c="C3", lw=0.9)
    ax.axvspan(0, THRESHOLD, color="0.9", zorder=0)
    ax.set(xlabel="energy (MeV)", ylabel="model / measured (%)", xlim=(0.2, 9), ylim=(0, 100),
           title="The Moon's share, channel by channel: the rest does not come from the ground")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "C08_accepted_bases")


def windowsfig():
    """C09: what is under each line window -- the measurement split by producer."""
    z = basis()
    edges = z["channel_edges"]
    obs, e_edges = equator_measured()
    colours = dict(zip(PRODUCERS, plt.cm.tab20(np.linspace(0, 1, 20))))
    windows = list(WINDOWS.values())
    measured_counts = band_sums(obs, e_edges, windows)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(windows))
    bottom = np.zeros(len(windows))
    for g in PRODUCERS:
        share = 100 * band_sums(z["groups"][g][0], edges, windows) / measured_counts
        ax.bar(x, share, 0.6, bottom=bottom, color=colours[g], label=g)
        for i, v in enumerate(share):
            if v > 4:
                ax.text(i, bottom[i] + v / 2, f"{g} {v:.0f}%", ha="center", va="center",
                        fontsize=7)
        bottom += share
    ax.bar(x, 100 - bottom, 0.6, bottom=bottom, color="0.85", hatch="//",
           label="not from the ground (measured - model)")
    ax.set_xticks(x, [f"{k} ({lo}-{hi} MeV)" for k, (lo, hi) in WINDOWS.items()])
    ax.set(ylabel="share of the measured counts in the window (%)", ylim=(0, 100),
           title="What the line windows hold at the equator (farside-highland model)")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    save(fig, "C09_line_windows")


def step6():
    """Phase B's maps redone with the direction-resolved sensitivity, beside
    the isotropic ones, and every map they are compared with on our pixels."""
    if "step6" not in _cache:
        from dataclasses import replace

        import phaseB_figures as B

        from wara.planetary import lp_lines as L
        from wara.planetary.lp_mission import LPGrsMission, energy_scale

        d = B.data()
        bounds = d["lawrence"].bounds
        res = L.line_abundances(LPGrsMission.open(), bounds, energy_scale(),
                                measured()["orient"], direction=True)
        k_inst = L.instrumental_k(res.th, res.k, d["red"].n, rank=d["pret"]["Th"].values)
        res = replace(res, k=res.k - k_inst[0])
        ours = d["res"].as_map("Th")
        b = np.asarray(bounds, float)
        _cache["step6"] = {
            "iso": d["res"], "new": res, "k_inst": (d["k_inst"][0], k_inst[0]),
            "lat": 0.5 * (b[:, 0] + b[:, 1]),
            "refs": {"Th": {"Prettyman 2006": d["pret"]["Th"].values,
                            "Lawrence 2000": d["lawrence"].values,
                            "Kaguya": d["kaguya"]["Th"].to_pixels(ours).values},
                     "K": {"Prettyman 2006": d["pret"]["K"].values,
                           "Kaguya": d["kaguya"]["K"].to_pixels(ours).values}}}
    return _cache["step6"]


def slope_of(ref, ours, sel=None):
    """``ours = k ref + c`` by least squares on the finite pixels (as phase B)."""
    g = np.isfinite(ref) & np.isfinite(ours)
    if sel is not None:
        g &= sel
    k, c = np.polyfit(ref[g], ours[g], 1)
    return k, c


def sensitivity():
    """C10: phase B's sensitivity with the full instrument, by latitude."""
    from wara.planetary import lp_lines as L

    z = step6()
    lat = np.linspace(-90, 90, 181)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for el, c in (("Th", "C3"), ("K", "C0")):
        ax.plot(lat, L.direction_factor(el, lat), c=c, label=f"{el}: full GRS from orbit / isotropic BGO")
    ax.axhline(1, c="k", lw=0.7)
    ax.set(xlabel="latitude (deg)", ylabel="photopeak area ratio",
           title="The sensitivity phase B used, corrected: veto, tubes, the disc's direction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    edges = np.arange(-90, 91, 15)
    mid = 0.5 * (edges[1:] + edges[:-1])
    ref = z["refs"]["Th"]["Kaguya"]
    for label, res, ls in (("isotropic (phase B)", z["iso"], "--"),
                           ("direction-resolved (step 6)", z["new"], "-")):
        k = []
        for lo, hi in itertools.pairwise(edges):
            sel = (z["lat"] >= lo) & (z["lat"] < hi)
            k.append(slope_of(ref, res.th, sel)[0] if sel.sum() > 30 else np.nan)
        ax.plot(mid, k, "o" + ls, c="C3", ms=4, label=f"Th, {label}")
    ax.set(xlabel="latitude band centre (deg)", ylabel="slope of ours on Kaguya, within the band",
           title="Against Kaguya's independent scale, band by band (poles: little Th range)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.axis("off")
    rows = []
    for el in ("Th", "K"):
        for name, r in z["refs"][el].items():
            a = slope_of(r, getattr(z["iso"], el.lower()))
            b = slope_of(r, getattr(z["new"], el.lower()))
            rows.append([f"{el} on {name}", f"{a[0]:.3f} x {a[1]:+.3g}", f"{b[0]:.3f} x {b[1]:+.3g}"])
    rows.append(["instrument's own K (ppm)", f"{z['k_inst'][0]:.0f}", f"{z['k_inst'][1]:.0f}"])
    t = ax.table(cellText=rows, colLabels=["ours against", "isotropic (phase B)", "step 6"],
                 loc="center", cellLoc="left", colWidths=[0.44, 0.28, 0.28])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.6)
    ax.set_title("Least-squares scale, ours = k x theirs + c")
    for r in rows:
        print("  ".join(r))
    fig.suptitle("Phase C step 6: the phase B sensitivity with the full instrument")
    fig.tight_layout()
    save(fig, "C10_sensitivity")


#: Fate colours for the veto figures.
FATES = {"accepted": "#2ca02c", "vetoed": "#d62728", "below threshold": "0.6",
         "shield only": "#1f77b4"}
CASE_TITLES = {"th-side": "2.614 MeV (Th) side-on", "th-closed": "2.614 MeV from the closed end",
               "o-side": "6.129 MeV (O) side-on"}


def veto_cases():
    """Each phaseC_veto_tracks.py case: ``{name: (fates, tracks .o, scores .o)}``."""
    if "veto" not in _cache:
        import phaseC_veto_tracks as V

        _cache["veto"] = {name: V.run(name, e, mu) for name, e, mu in V.CASES}
    return _cache["veto"]


def render_case(name, fates, tracks_o, per_fate=25, size=(1400, 1500)):
    """One case in 3D: the instrument see-through, accepted tracks green and
    vetoed red. Returns the image as an array."""
    import pyvista as pv
    from mcstudio import OutputFile, read_ptrac
    from mcstudio.geometry_3d import plot_3d
    from mcstudio.ptrac_3d import track_polydata

    geom = OutputFile.from_file(tracks_o).geometry()
    ptrac = read_ptrac(Path(tracks_o).parent / "ptrac")
    solid = [n for n, c in geom.cells.items() if c.material]
    p = plot_3d(geom, cells=solid, opacity=0.22, show=False, off_screen=True,
                window_size=size, origin_axes=False, origin_axes_toggle=False,
                legend=False, legend_toggle=False, pick_points=False, hover_readout=False,
                axes=False, show_errors=False, segments=96)
    rng = np.random.default_rng(1)
    big = fates[fates["crystal"] > 0.3]
    for fate in ("vetoed", "accepted"):
        pool = big[big["fate"] == fate]["nps"].to_numpy()
        chosen = rng.choice(pool, min(per_fate, len(pool)), replace=False)
        mesh = track_polydata(ptrac, histories=[int(n) for n in chosen])
        if mesh is not None:
            p.add_mesh(mesh, color=FATES[fate], line_width=2.5, lighting=False,
                       reset_camera=False, pickable=False)
    p.camera_position = [(110.0, -85.0, 50.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    image = p.screenshot(return_img=True)
    p.close()
    del pv
    return image


def veto3d():
    """C11: tracks through the GRS model, accepted and vetoed, in 3D."""
    cases = veto_cases()
    fig, axes = plt.subplots(1, len(cases), figsize=(6 * len(cases), 6.8))
    for ax, (name, (fates, tracks_o, _)) in zip(axes, cases.items()):
        ax.imshow(render_case(name, fates, tracks_o))
        ax.set_axis_off()
        n = fates["fate"].value_counts()
        ax.set_title(f"{CASE_TITLES[name]}\naccepted {n.get('accepted', 0)}, vetoed "
                     f"{n.get('vetoed', 0)} of {n.get('accepted', 0) + n.get('vetoed', 0)} "
                     "crystal pulses", fontsize=11)
    handles = [plt.Line2D([], [], c=FATES[f], lw=2.5) for f in ("accepted", "vetoed")]
    fig.legend(handles, ["accepted: the shield took no more than 55 keV",
                         "vetoed: a Compton photon or an electron reached the plastic"],
               loc="lower center", ncol=2, fontsize=11, frameon=False)
    fig.suptitle("The LP GRS model: BGO in the BC-454 well, phototubes at both ends "
                 "(open end +z, up); 25 histories of each fate, crystal deposit > 0.3 MeV",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "C11_veto_tracks_3d")


def vetofates():
    """C12: crystal against shield deposit, history by history."""
    cases = veto_cases()
    fig, axes = plt.subplots(1, len(cases) + 1, figsize=(5 * len(cases) + 5, 4.6))
    for ax, (name, (fates, _, _)) in zip(axes, cases.items()):
        for fate in ("shield only", "accepted", "vetoed"):
            f = fates[fates["fate"] == fate]
            ax.scatter(f["crystal"], np.maximum(f["shield"], 1e-3), s=4, c=FATES[fate],
                       label=f"{fate} ({len(f)})", alpha=0.7, lw=0)
        ax.axhline(0.055, c="k", ls="--", lw=0.8)
        ax.text(0.02, 0.062, "veto 55 keV", fontsize=8)
        ax.set(yscale="log", ylim=(8e-4, 20), xlabel="crystal deposit (MeV)",
               ylabel="shield deposit (MeV; 0 drawn at 1 keV)", title=CASE_TITLES[name])
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    ax = axes[-1]
    edges = np.arange(0.0, 6.5, 0.25)
    for name, c in zip(cases, ("C3", "C1", "C0")):
        f = cases[name][0]
        pulses = f[f["crystal"] > 0]
        k = np.digitize(pulses["crystal"], edges) - 1
        vetoed = np.bincount(k, pulses["fate"] == "vetoed", len(edges))[:-1]
        total = np.bincount(k, minlength=len(edges))[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(total >= 8, 100 * vetoed / total, np.nan)
        ax.step(edges[:-1], share, where="post", c=c, label=CASE_TITLES[name])
    ax.set(xlabel="crystal deposit (MeV)", ylabel="vetoed (%)", ylim=(0, 100),
           title="What the veto removes: the Compton continuum,\nnot the full-energy peak")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("Each history's deposits (PTRAC COINC), classified as the anticoincidence does; "
                 "the counts equal MCNP's FT8 PHL tally exactly")
    fig.tight_layout()
    save(fig, "C12_veto_deposits")


def band_sums(spectra, edges, bands):
    """Sum channel spectra (rows) into energy *bands* by channel centre."""
    c = 0.5 * (edges[1:] + edges[:-1])
    return np.stack([spectra[..., (c >= lo) & (c < hi)].sum(-1) for lo, hi in bands], -1)


def gcrfield():
    """C03: the lunar photon field at orbit, and what part of the counts it is."""
    from mcstudio.planetary import orbit_rings

    from wara.planetary.lp_reduce import ORIENTATION_BANDS

    z, d = gcr(), measured()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    angles, flux = orbit_rings(z["gcr_only"], float(z["altitude"]))
    solid = 2 * np.pi * (np.cos(angles[:, 0]) - np.cos(angles[:, 1]))
    mid = np.degrees(angles.mean(1))
    for (lo, hi), c in zip(((0.3, 1.0), (1.0, 2.6), (2.6, 4.5), (4.5, 10.0)), plt.cm.viridis(
            np.linspace(0, 0.9, 4))):
        e = z["energy"]
        sel = (e[:-1] >= lo) & (e[1:] <= hi)
        rad = flux[sel].sum(0) / solid
        ax.plot(mid, rad / rad[-1], "o-", c=c, ms=3, label=f"{lo}-{hi} MeV")
    ax.axhline(1, c="0.5", lw=0.6)
    ax.set(xlabel="view angle from nadir at 100 km (deg)", ylabel="radiance / radiance at nadir",
           title="Cosmic-ray photons: limb-brightened above 1 MeV")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    red, e = d["red"], d["e"]
    eq = np.abs(red.lat) < 30
    obs = (red.mean[eq] * red.n[eq, None]).sum(0) / red.n[eq].sum()
    model = lunar_counts([0.0])[0]
    nmodel = lunar_counts([0.0], neutrons=True)[0]
    edges = z["channel_edges"]
    ax = axes[1]
    ax.step(e, obs / np.gradient(e), where="mid", c="k", lw=0.8, label="measured, |lat| < 30 deg")
    ax.step(0.5 * (edges[1:] + edges[:-1]), model / np.diff(edges), where="mid", c="C3", lw=0.8,
            label="model: the Moon's photons (cosmic rays, K, Th, U)")
    ax.step(0.5 * (edges[1:] + edges[:-1]), nmodel / np.diff(edges), where="mid", c="C0",
            lw=0.8, label="model: photons the Moon's neutrons "
                          f"({1e6 * z['neutron_groups'][0]:g} eV-{z['neutron_groups'][-1]:g} MeV) "
                          "make in the GRS")
    ax.axvspan(0.3, THRESHOLD, color="0.9", zorder=0)
    ax.set(yscale="log", xlim=(0.3, 9), xlabel="energy (MeV)", ylabel="counts / 32 s / MeV",
           title="Equator, high altitude, accepted spectrum")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    bands = ORIENTATION_BANDS
    centres = np.array([(a + b) / 2 for a, b in bands])
    ob = band_sums(obs, np.r_[e - np.gradient(e) / 2, e[-1] + np.gradient(e)[-1] / 2], bands)
    mb = band_sums(model, edges, bands)
    nb = band_sums(nmodel, edges, bands)
    ax.plot(centres, mb / ob, "o-", c="C3", label="the Moon's photons")
    ax.plot(centres, nb / ob, "s-", c="C0", label="its neutrons, in the GRS")
    ax.plot(centres, (mb + nb) / ob, "k^-", label="both")
    ax.legend(fontsize=8)
    ax.axvspan(0.3, 0.6, color="0.9", zorder=0)
    ax.text(1.0, 2.6, "grey: reaches below the flight 0.5 MeV threshold, not modelled",
            fontsize=7)
    ax.set(xlabel="band centre (MeV)", ylabel="model lunar counts / measured counts",
           title="The Moon's share of each orientation band", ylim=(0, None))
    ax.grid(alpha=0.3)
    fig.suptitle(f"Phase C step 3: cosmic rays at phi = LP's, into the farside highlands "
                 f"({100 * float(z['ground_fe']):.1f} % Fe), through the GRS by direction")
    fig.tight_layout()
    save(fig, "C03_lunar_field")


def bands():
    """C04: the odd latitude response of every band, predicted and measured."""
    from wara.planetary.lp_reduce import ORIENTATION_BANDS

    z, d = gcr(), measured()
    red, e, orient = d["red"], d["e"], d["orient"]
    lat = np.linspace(-85, 85, 35)
    l1 = band_sums(lunar_counts(lat), z["channel_edges"], ORIENTATION_BANDS)
    l2 = band_sums(lunar_counts(lat, flipped=True), z["channel_edges"], ORIENTATION_BANDS)
    n1 = band_sums(lunar_counts(lat, neutrons=True), z["channel_edges"], ORIENTATION_BANDS)
    n2 = band_sums(lunar_counts(lat, True, True), z["channel_edges"], ORIENTATION_BANDS)
    e_edges = np.r_[e - np.gradient(e) / 2, e[-1] + np.gradient(e)[-1] / 2]
    obs_pix = band_sums(red.mean, e_edges, ORIENTATION_BANDS)
    # Observed band rate by latitude: record-weighted 10 deg means, interpolated.
    lb = np.arange(-90, 91, 10)
    centre = 0.5 * (lb[1:] + lb[:-1])
    obs_lat = np.array([[np.average(obs_pix[(red.lat >= a) & (red.lat < b), k],
                                    weights=red.n[(red.lat >= a) & (red.lat < b)])
                         for k in range(len(ORIENTATION_BANDS))]
                        for a, b in itertools.pairwise(lb)])
    obs = np.array([np.interp(lat, centre, obs_lat[:, k]) for k in range(obs_lat.shape[1])]).T
    background = obs - 0.5 * (l1 + l2)
    predicted = 0.5 * (np.log(l1 + background) - np.log(l2 + background))
    rest = obs - 0.5 * (l1 + l2 + n1 + n2)
    with_n = 0.5 * (np.log(l1 + n1 + rest) - np.log(l2 + n2 + rest))
    t1 = band_sums(lunar_counts(lat, thermal=True), z["channel_edges"], ORIENTATION_BANDS)
    t2 = band_sums(lunar_counts(lat, True, thermal=True), z["channel_edges"], ORIENTATION_BANDS)
    rest_t = rest - 0.5 * (t1 + t2)
    with_t = 0.5 * (np.log(l1 + n1 + t1 + rest_t) - np.log(l2 + n2 + t2 + rest_t))
    with_d = None
    if direct() is not None:
        d1 = band_sums(direct_counts(lat), direct()["channel_edges"], ORIENTATION_BANDS)
        d2 = band_sums(direct_counts(lat, True), direct()["channel_edges"], ORIENTATION_BANDS)
        rest_d = rest_t - 0.5 * (d1 + d2)
        with_d = 0.5 * (np.log(l1 + n1 + t1 + d1 + rest_d) - np.log(l2 + n2 + t2 + d2 + rest_d))
    lunar_only = 0.5 * (np.log(l1) - np.log(l2))
    centres = np.array([(a + b) / 2 for a, b in ORIENTATION_BANDS])
    meas = orient.log_response("high1", lat, centres)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    i = np.argmin(abs(lat - 75))
    ok = centres > THRESHOLD + 0.1
    ax.plot(centres, 100 * meas[i], "ko-", label="measured from the spin flip (phase A)")
    ax.plot(centres[ok], 100 * predicted[i, ok], "s-", c="C3",
            label="predicted: the Moon's photons, by direction, over the rest")
    ax.plot(centres[ok], 100 * with_n[i, ok], "D-", c="C2",
            label="predicted, with the photons its neutrons make in the GRS")
    ax.plot(centres[ok], 100 * with_t[i, ok], "D:", c="C2", mfc="none",
            label="... and thermal neutrons (straight-line estimate)")
    if with_d is not None:
        ax.plot(centres[ok], 100 * with_d[i, ok], "v-", c="C4", ms=4,
                label="... and cosmic rays striking the GRS, the Moon's shadow out")
    ax.plot(centres, 100 * lunar_only[i], "^--", c="C0", lw=0.9,
            label="the Moon's photons alone")
    ax.axvspan(0.3, 0.6, color="0.9", zorder=0)
    ax.text(0.75, -0.9, "grey: reaches below the flight 0.5 MeV threshold, not compared",
            fontsize=7)
    ax.set_ylim(-14, 1)
    ax.axhline(0, c="0.5", lw=0.6)
    ax.set(xlabel="band centre (MeV)", ylabel="odd part of ln r at 75N, high1 (%)",
           title="Every band at 75N")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for k, c in zip((2, 7, 11), ("C0", "C3", "C2")):
        lo, hi = ORIENTATION_BANDS[k]
        ax.plot(lat, 100 * meas[:, k], c=c, lw=1.6, label=f"{lo}-{hi} MeV, measured")
        ax.plot(lat, 100 * with_n[:, k], c=c, ls="--", label=f"{lo}-{hi} MeV, predicted")
    ax.axhline(0, c="0.5", lw=0.6)
    ax.set(xlabel="latitude (deg)", ylabel="odd part of ln r, high1 (%)",
           title="Three bands by latitude")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
    fig.suptitle("The spin-flip asymmetry from first principles: the GRS model in the Moon's "
                 "photon field, diluted by the counts that do not flip (observed minus model)")
    fig.tight_layout()
    save(fig, "C04_band_asymmetry")
    for k, (lo, hi) in enumerate(ORIENTATION_BANDS):
        print(f"{lo:4.2f}-{hi:4.2f} MeV at 75N: measured {100 * meas[i, k]:+.2f} %, "
              f"predicted {100 * predicted[i, k]:+.2f} %, with neutrons "
              f"{100 * with_n[i, k]:+.2f} %, +thermal {100 * with_t[i, k]:+.2f} %, "
              + ("" if with_d is None else f"+direct {100 * with_d[i, k]:+.2f} %, ")
              + "lunar alone "
              f"{100 * lunar_only[i, k]:+.2f} %, lunar share {0.5 * (l1 + l2)[i, k] / obs[i, k]:.2f}")


def directfig():
    """C05: cosmic rays striking the GRS -- a bound, at the counts these runs have."""
    from mcstudio.lunar_prospector import GRS, LUNAR_PROSPECTOR
    from mcstudio.planetary import source_geometry

    z, d = direct(), measured()
    if z is None:
        return print("C05: run analysis/lunar/phaseC_gcr_direct.py first")
    det = next(x for x in LUNAR_PROSPECTOR.detectors if x.name == GRS)
    red, e = d["red"], d["e"]
    edges = z["channel_edges"]
    nps = float(z["nps"])
    bands = ((0.6, 1.35), (1.35, 4.0), (4.0, 8.5))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    theta = np.degrees(np.arccos(z["cosines"]))
    beam_area = source_geometry(det, 0.0)[1]
    val = band_sums(z["accepted"], edges, [(0.6, 8.5)])[:, 0]
    counts = val * nps / beam_area                      # histories that scored
    ax.errorbar(theta, val, np.sqrt(np.maximum(counts, 1)) * beam_area / nps, fmt="o-",
                c="C4", ms=4, capsize=2, label="beam, accepted 0.6-8.5 MeV (Poisson errors)")
    sky = band_sums(z["sky_accepted"], edges, [(0.6, 8.5)])[0]
    ax.axhline(sky, c="C4", ls="--", lw=0.8, label="the whole sky")
    ax.set(xlabel="angle between the GRS axis (open end) and the cosmic rays (deg)",
           ylabel="counts/s per cosmic ray/cm2/s (cm2)", ylim=(0, None),
           title=f"Cosmic rays striking the GRS: {nps:.0e} per direction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    eq = np.abs(red.lat) < 30
    obs = (red.mean[eq] * red.n[eq, None]).sum(0) / red.n[eq].sum()
    e_edges = np.r_[e - np.gradient(e) / 2, e[-1] + np.gradient(e)[-1] / 2]
    ob = band_sums(obs, e_edges, bands)
    sky_area = source_geometry(det)[1]
    sky_val = band_sums(z["sky_accepted"], edges, bands)
    sky_err = np.sqrt(np.maximum(sky_val * nps / sky_area, 1)) * sky_area / nps
    rate = 32.0 * float(z["flux"])
    x = np.arange(len(bands))
    ax.bar(x, 100 * rate * sky_val / ob, 0.5, yerr=100 * rate * sky_err / ob, color="C4",
           capsize=3, label="direct cosmic rays, whole sky / measured counts")
    ax.axhline(1.5, c="k", ls="--", lw=0.8)
    ax.text(-0.3, 1.58, "share a component needs to move the odd part by the 1.5 points "
            "missing above 4 MeV, even if it flipped fully", fontsize=7)
    ax.set_xticks(x, [f"{lo}-{hi} MeV" for lo, hi in bands])
    ax.set(ylabel="share of the measured counts at the equator (%)", ylim=(0, 2.0),
           title=f"{float(z['flux']):.2f} cosmic rays/cm2/s over 4 pi at LP's modulation")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle("The direct cosmic-ray background is ~0.1 % of the counts: what the veto "
                 "leaves of the primaries and their cascades cannot be the missing asymmetry")
    fig.tight_layout()
    save(fig, "C05_direct_cosmic_rays")


def orientation():
    """C02: the latitude response the model predicts, against the spin-flip measurement."""
    models = tubes()
    lat = np.linspace(-85, 85, 69)
    orient = measured()["orient"]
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


FIGS = {"angular": angular, "orientation": orientation, "gcrfield": gcrfield, "bands": bands,
        "direct": directfig, "response": response, "leakage": leakfig, "bases": basesfig,
        "windows": windowsfig, "sensitivity": sensitivity, "veto3d": veto3d,
        "vetofates": vetofates}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
