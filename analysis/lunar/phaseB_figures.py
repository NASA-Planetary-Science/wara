"""Phase B figures: Th and K maps from the RDR by line analysis.

    python analysis/lunar/phaseB_figures.py              # all
    python analysis/lunar/phaseB_figures.py maps globe   # some

Needs the mission cache (analysis/lunar/build_mission.py); the BGO response
behind ``wara.planetary.lp_lines.BGO_PHOTOPEAK`` is
analysis/lunar/phaseB_bgo_response.py (MCNP, via mcstudio). Writes PNG (200
dpi) + PDF to docs/lunar-maps/figures/phaseB/ (the globe as PNG). Each
figure is described in docs/lunar-maps/notes.md under the phase-B entry.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from wara.planetary import lp_lines as L
from wara.planetary.abundance import read_abundance
from wara.planetary.datadir import data_root
from wara.planetary.kaguya import read_kaguya
from wara.planetary.lp_level1 import read_level1_spectra
from wara.planetary.lp_mission import LPGrsMission, PixelTable, energy_scale
from wara.planetary.lp_reduce import fit_orientation, reduce_pixels
from wara.planetary.lp_special import read_special
from wara.planetary.mapplot import plot_map, scatter_compare

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phaseB"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})

#: Soil averages, ppm (Gillis et al. 2004, table 1, from Korotev 1998 and
#: Korotev et al. 2000; 95 % limits) and the sites' coordinates.
SITES = {
    "Apollo 11": (0.674, 23.473, 1.94, 0.11, 1120, 30),
    "Apollo 12": (-3.012, -23.422, 5.8, 0.27, 2000, 400),
    "Apollo 14": (-3.645, -17.471, 12.7, 0.2, 4500, 130),
    "Apollo 16": (-8.973, 15.501, 2.2, 0.07, 980, 40),
}

_cache = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def data():
    """Everything the figures share, computed once per run."""
    if "res" in _cache:
        return _cache
    m = LPGrsMission.open()
    e = energy_scale()
    orient = fit_orientation(m, read_level1_spectra("high1").bounds, e)
    lawrence = read_special("thoriumhigh")
    bounds = lawrence.bounds
    res = L.line_abundances(m, bounds, e, orient)
    red = reduce_pixels(m, bounds, e, orient)
    rate, _ = red.window(2.5, 2.7)
    diff, dvar = L.contrast(red.mean, red.var, red.n, rate)
    tab = PixelTable(bounds)
    a = read_abundance(deg=2)
    pb = np.column_stack([a["lat_s"], a["lat_n"], a["lon_w"], a["lon_e"]]).astype(float)
    lon = (0.5 * (pb[:, 2] + pb[:, 3]) + 180.0) % 360.0 - 180.0
    idx = tab.assign(0.5 * (pb[:, 0] + pb[:, 1]), lon)
    pret = {}
    for el in ("Th", "K", "FeO", "TiO2"):
        v = np.full(len(bounds), np.nan)
        v[idx[idx >= 0]] = np.asarray(a[el], float)[idx >= 0]
        pret[el] = tab.as_map(v, f"{el} (Prettyman et al. 2006)",
                              "ppm" if el in ("Th", "K") else "wt fraction",
                              source="LP Level 5, 2 deg")
    # The instrument's own 40K, measured against the soils' K-Th line and
    # taken off every K the figures show (notes, phase B item 9).
    k_inst, k_map, k_soil = L.instrumental_k(res.th, res.k, red.n, rank=pret["Th"].values)
    res_raw = res
    res = replace(res, k=res.k - k_inst)
    _cache.update(e=e, res=res, res_raw=res_raw, k_inst=(k_inst, k_map, k_soil), red=red, diff=diff, dvar=dvar, tab=tab,
                  lawrence=lawrence, pret=pret,
                  kspecial=read_special("potassium2d"),
                  kaguya={el: read_kaguya(f"nuclide_{el}") for el in ("Th", "K")})
    return _cache


def fit_line(x, y, w=None):
    g = np.isfinite(x) & np.isfinite(y)
    k, c = np.polyfit(x[g], y[g], 1, w=None if w is None else w[g])
    return k, c, g


# --- figures -------------------------------------------------------------------

def response():
    """B01: the BGO's effective area from MCNP, with Lawrence's."""
    path = data_root("mcnp/phaseB") / "bgo_response.json"
    rows = json.loads(path.read_text())["rows"] if path.exists() else None
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(L.BGO_PHOTOPEAK[:, 0], L.BGO_PHOTOPEAK[:, 1], "o-", ms=3,
            label="photopeak (MCNP, no broadening)")
    if rows:
        ax.plot([r["energy"] for r in rows], [r["total"] for r in rows], "s-", ms=3,
                label="any deposit")
        th = next(r for r in rows if r["energy"] == 2.6145)
        ax.plot(2.6145, th["window_2500_2700"], "D", c="C2", mfc="none", ms=7,
                label=f"2.5-2.7 MeV window, MCNP geb FWHM 0.0854$\\sqrt{{E}}$: {th['window_2500_2700']:.1f}")
    # The window keeps the part of the broadened photopeak between its edges; at the
    # resolution measured from the data (B02) that part is Lawrence's efficiency.
    from scipy.stats import norm
    e_th = 2.6145
    sig = 0.1025 * np.sqrt(e_th) / 2.3548
    frac = norm.cdf((2.7 - e_th) / sig) - norm.cdf((2.5 - e_th) / sig)
    ax.plot(e_th, L.photopeak_area(e_th) * frac, "D", c="C2", ms=7,
            label=f"same window, measured FWHM 0.1025$\\sqrt{{E}}$: "
                  f"{L.photopeak_area(e_th):.1f} x {frac:.3f} = {L.photopeak_area(e_th) * frac:.1f}")
    ax.plot(e_th, 54 * 0.322, "*", ms=11, c="k",
            label="Lawrence et al. (2000): 54 cm$^2$ x 0.322 = 17.4")
    for el, (e, _) in (("K", L.POTASSIUM.lines(1.4, 1.5)[0]), ("Th", L.THORIUM.lines(2.6, 2.7)[0])):
        ax.axvline(e, c="0.7", lw=0.6)
        ax.text(e, 52, f" {el}", fontsize=8, va="top")
        ax.plot(e, L.photopeak_area(e), "o", ms=9, mfc="none", mec="C3", mew=1.5,
                label="used in our sensitivity (line fit takes the whole peak)" if el == "K" else None)
        ax.annotate(f"{L.photopeak_area(e):.1f}", (e, L.photopeak_area(e)), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color="C3")
    ax.set(xlabel="photon energy (MeV)", ylabel="effective area (cm$^2$) = counts/s per photon/cm$^2$/s",
           title="LP BGO response to an isotropic line flux (mcstudio model)", ylim=(0, 55))
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    save(fig, "B01_bgo_response")


def contrast():
    """B02: the Th-rich minus Th-poor spectrum and the line fits."""
    d = data()
    e, diff, dvar, res = d["e"], d["diff"], d["dvar"], d["res"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, region, inter in ((axes[0], L.K_REGION, (L.THORIUM,)), (axes[1], L.TH_REGION, ())):
        shape = res.shapes[region.emitter.element]
        lo, hi = region.lo - 0.25, region.hi + 0.25
        s = (e >= lo) & (e < hi)
        ax.errorbar(e[s], diff[s], np.sqrt(dvar[s]), fmt=".", ms=3, c="k", lw=0.6,
                    label="top 5 % minus bottom 50 % of pixels by 2.5-2.7 MeV rate")
        x, parts, coef = L.fit_region(e, diff, region, shape, inter, dvar)
        total = sum(parts.values())
        ax.plot(x, total, c="C3", lw=1.4, label="fit")
        for i, (nm, curve) in enumerate(parts.items()):
            lab = f"{nm} ({coef[nm]:.3g} ppm)" if nm in coef and nm in ("Th", "K") else nm
            ax.plot(x, curve, lw=1, ls="--" if nm == "continuum" else "-", c=f"C{i}", label=lab)
        fw = 1000 * shape.resolution * np.sqrt(L.THORIUM.lines(2.6, 2.7)[0][0] if region is L.TH_REGION else 1.4608)
        ax.set(xlabel="energy (MeV, RDR scale)", ylabel="counts / 32 s / channel",
               title=f"{region.name} region {region.lo}-{region.hi} MeV: offset "
                     f"{1000 * shape.offset:+.1f} keV, FWHM {fw:.0f} keV")
        ax.axvspan(region.lo, region.hi, color="0.92", zorder=0)
        ax.legend(fontsize=6.5)
        ax.grid(alpha=0.3)
    fig.suptitle("Line shapes are measured where the lines stand out: the data's own Th-rich minus Th-poor pixels")
    save(fig, "B02_contrast_fit")


def regionscan():
    """B03: precision against scale for the Th fit region and continuum."""
    d = data()
    e, red, diff, dvar = d["e"], d["red"], d["diff"], d["dvar"]
    ok = red.n >= 30
    tot = (red.mean[ok] * red.n[ok, None]).sum(0) / red.n[ok].sum()
    ref = d["pret"]["Th"].values
    k_shape = d["res"].shapes["K"]
    rows = []
    for lo, hi, order, free in ((2.40, 2.95, 1, {"2.754": 2.754}), (2.40, 2.95, 2, {"2.754": 2.754}),
                                (2.40, 2.95, 1, {}), (2.30, 3.20, 1, {}), (2.30, 3.20, 2, {}),
                                (2.30, 3.20, 2, {"2.754": 2.754}), (2.20, 3.40, 2, {}),
                                (2.35, 3.00, 1, {}), (2.45, 2.80, 1, {})):
        reg = replace(L.TH_REGION, lo=lo, hi=hi, order=order, free=free)
        shape, chi = L.fit_shape(e, diff, reg, variance=dvar)
        row = L.abundance_rows(e, 1 / tot, shape, k_shape, th_region=reg)[0]
        th = red.mean @ row
        err = np.sqrt(red.var @ row ** 2)
        k, c, g = fit_line(ref, np.where(ok, th, np.nan))
        rows.append((f"{lo}-{hi}, order {order}{', +2.754' if free else ''}", k, c,
                     np.median(err[g]), chi, reg == L.TH_REGION))
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(11, 4.5), width_ratios=(1.4, 1))
    lines = []
    for j, (lab, k, c, err, chi, chosen) in enumerate(rows, 1):
        ax.plot(err, k, "o", ms=9 if chosen else 5, c="C3" if chosen else "C0")
        ax.annotate(str(j), (err, k), fontsize=7, xytext=(4, 3), textcoords="offset points")
        lines.append(f"{j}{'*' if chosen else ' '} {lab:28s} slope {k:.3f}  icpt {c:+.2f}  "
                     f"err {err:.2f}  chi2/dof {chi:.1f}")
    tx.axis("off")
    tx.text(0, 1, "MeV, continuum order, free lines\n\n" + "\n".join(lines)
            + "\n\n* the default (TH_REGION)", family="monospace", fontsize=6.5, va="top")
    ax.axhline(1, c="k", lw=0.6)
    ax.axhspan(0.95, 1.05, color="0.9", zorder=0, label="accept: 1 +- 0.05")
    ax.set(xlabel="median statistical error per 2-deg pixel (ppm Th)",
           ylabel="slope of ours on Prettyman et al. (2006)",
           title="Th fit region and continuum order: the scale does not depend on them",
           xlim=(0.2, 0.85), ylim=(0.6, 1.1))
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, "B03_th_region_scan")


def maps():
    """B04, B05: our Th and K beside the PDS maps, and the residual in sigma."""
    d = data()
    res, tab = d["res"], d["tab"]
    for el, ref2, refname, clim, name in (
            ("Th", d["pret"]["Th"], "Prettyman et al. (2006)", (0, 10), "B04_th_maps"),
            ("K", d["pret"]["K"], "Prettyman et al. (2006)", (0, 4000), "B05_k_maps")):
        ours = res.as_map(el)
        v, s = (res.th, res.th_err) if el == "Th" else (res.k, res.k_err)
        k, c, _ = fit_line(ref2.values, v)
        z = tab.as_map((v - (k * ref2.values + c)) / s, f"{el}: (ours - fit) / sigma", "")
        others = [ref2] + ([d["lawrence"]] if el == "Th" else [d["kspecial"]])
        fig = plt.figure(figsize=(12, 7))
        panels = [(ours, f"{el}, this work (modelled sensitivity)", "inferno", clim),
                  (others[0], f"{el}, {refname}", "inferno", clim),
                  (others[1], f"{el}, {'Lawrence et al. (2000)' if el == 'Th' else 'Prettyman et al. (2002), special'}",
                   "inferno", clim),
                  (z, f"residual from ours = {k:.3f} x Prettyman {c:+.3g}, in sigma", "RdBu_r", (-4, 4))]
        for i, (mp, title, cmap, cl) in enumerate(panels):
            ax = fig.add_subplot(2, 2, i + 1)
            plot_map(mp, ax=ax, cmap=cmap, vmin=cl[0], vmax=cl[1], title=title,
                     label="sigma" if cmap == "RdBu_r" else "ppm")
        fig.suptitle(f"{el} on the 2-deg equal-area pixels, high altitude (high1 + high2, orientation-corrected)")
        save(fig, name)


def scatter():
    """B06: ours against the PDS maps, pixel for pixel."""
    d = data()
    res = d["res"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, ours, err, ref, lab, lim in (
            (axes[0], res.th, res.th_err, d["pret"]["Th"].values, "Th, Prettyman et al. (2006)", (-1, 13)),
            (axes[1], res.th, res.th_err, d["lawrence"].values, "Th, Lawrence et al. (2000)", (-1, 13)),
            (axes[2], res.k, res.k_err, d["pret"]["K"].values, "K, Prettyman et al. (2006)", (-500, 5000))):
        k, c, g = fit_line(ref, ours)
        ax.hexbin(ref[g], ours[g], gridsize=70, bins="log", cmap="Greys", extent=(*lim, *lim))
        x = np.array(lim)
        ax.plot(x, x, c="k", lw=0.7, label="1:1")
        ax.plot(x, k * x + c, c="C3", label=f"ours = {k:.3f} x ref {c:+.3g}")
        z = (ours[g] - (k * ref[g] + c)) / err[g]
        ax.plot([], [], " ", label=f"r {np.corrcoef(ref[g], ours[g])[0, 1]:.3f}; "
                f"residual/sigma sd {z.std():.2f}\nmedian sigma {np.median(err[g]):.3g} ppm")
        ax.set(xlabel=f"{lab} (ppm)", ylabel="this work (ppm)", xlim=lim, ylim=lim)
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Scatter at the statistical level; scale 0.75 for both elements")
    save(fig, "B06_scatter")
    # The independent scale: Kaguya's Ge spectrometer, against ours and the PDS.
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), gridspec_kw={"hspace": 0.45})
    axes = axes.ravel()
    for ax, el, mp, lab in ((axes[0], "Th", res.as_map("Th"), "this work"),
                            (axes[1], "Th", d["lawrence"], "Lawrence et al. (2000)"),
                            (axes[2], "K", res.as_map("K"), "this work"),
                            (axes[3], "K", d["kspecial"], "Prettyman et al. (2002)")):
        c = mp.compare(d["kaguya"][el])
        scatter_compare(c, ax=ax, xlabel=f"{el}, LP {lab} (ppm)", ylabel=f"{el}, Kaguya GRS (ppm)",
                        title=f"{el}: Kaguya against LP {lab}")
    fig.suptitle("Kaguya's Ge spectrometer, calibrated independently: closer to our modelled scale than to the published LP one")
    save(fig, "B09_kaguya")


def sites():
    """B07: the Apollo landing sites, soils against the 2-deg pixels."""
    d = data()
    res, tab = d["res"], d["tab"]
    names = list(SITES)
    i = tab.assign(np.array([SITES[s][0] for s in names]), np.array([SITES[s][1] for s in names]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(names))
    for ax, el, soil_i, ours, err, refs in (
            (axes[0], "Th", 2, res.th, res.th_err,
             (("Lawrence 2000", d["lawrence"].values), ("Prettyman 2006", d["pret"]["Th"].values))),
            (axes[1], "K", 4, res.k, res.k_err,
             (("Prettyman 2002", d["kspecial"].values), ("Prettyman 2006", d["pret"]["K"].values)))):
        soil = np.array([SITES[s][soil_i] for s in names])
        soil_e = np.array([SITES[s][soil_i + 1] for s in names])
        ax.errorbar(x - 0.2, soil, soil_e, fmt="s", c="k", label="soils (Gillis et al. 2004, table 1)")
        ax.errorbar(x - 0.07, ours[i], err[i], fmt="o", c="C3", label="this work, 2-deg pixel")
        for j, (lab, v) in enumerate(refs):
            ax.plot(x + 0.07 + 0.13 * j, v[i], "^v"[j], c=f"C{j}", label=lab)
        ax.set_xticks(x, names)
        ax.set(ylabel=f"{el} (ppm)", title=f"{el} at the landing sites")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Ground truth: a 2-deg pixel (60 km) seen from 100 km (150 km FWHM) mixes a site with its surroundings")
    save(fig, "B07_landing_sites")


def globe():
    """B08: our Th beside Lawrence's on the 3D Moon (LOLA relief x12)."""
    from wara.planetary.lola import lola_map
    from wara.planetary.render3d import render_globe

    d = data()
    dem = lola_map(16).to_raster(0.25)
    imgs = []
    for mp, title in ((d["res"].as_map("Th"), "Th, this work (LP-GRS RDR, line fit, modelled sensitivity)"),
                      (d["lawrence"], "Th, Lawrence et al. (2000), PDS 2 deg")):
        imgs.append(render_globe(mp, dem, exaggeration=12, cmap="inferno", clim=(0, 10),
                                 view=(-20, 15), title=title, scalar_title="Th (ppm)",
                                 window_size=(1600, 1400)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3))
    for ax, img in zip(axes, imgs):
        ax.imshow(img)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "B08_globe_th.png", dpi=200)
    plt.close(fig)
    print("wrote B08_globe_th")


# --- model spectra (analysis/lunar/phaseB_model_spectra.py) ---------------------

EMIT_COLOURS = {"Th": "C3", "U": "C2", "K": "C0"}
#: ppm each emitter is drawn at: K per 1000 ppm, to sit on the same axes.
EMIT_PER = {"Th": 1.0, "U": 1.0, "K": 1000.0}


def model():
    """The MCNP model spectra, per ppm, or None when not yet run."""
    if "model" not in _cache:
        path = data_root("mcnp/phaseB/spectra") / "model_spectra.npz"
        _cache["model"] = dict(np.load(path)) if path.exists() else None
    return _cache["model"]


def on_channels(m, element, energy, part="all"):
    """Model counts / 32 s / channel per ppm, on the data's channels."""
    edges = m[f"{element}_channel_edges"]
    width = np.diff(edges)
    density = m[f"{element}_{part}"] / width
    return np.interp(energy, 0.5 * (edges[1:] + edges[:-1]), density) * np.gradient(energy)


def groups():
    """Th-rich and Th-poor pixel groups of the contrast spectrum, with
    their record-weighted mean spectra and mean abundances (ours, Prettyman's)."""
    d = data()
    if "groups" in d:
        return d["groups"]
    red, res = d["red"], d["res"]
    rate, _ = red.window(2.5, 2.7)
    top, bottom = L.contrast_groups(red.n, rate)
    out = {}
    for name, idx in (("rich", top), ("poor", bottom)):
        g = {"index": idx, "spectrum": L.group_mean(red.mean, red.n, idx)}
        for el, ours in (("Th", res.th), ("K", res.k)):
            ok = idx[np.isfinite(ours[idx]) & np.isfinite(d["pret"][el].values[idx])]
            g[el] = L.group_mean(ours, red.n, ok)
            g[f"{el}_pret"] = L.group_mean(d["pret"][el].values, red.n, ok)
        out[name] = g
    d["groups"] = out
    return out


def predicted(m, energy, th, k, part="all"):
    """Model spectrum for Th, U = Th / 3.7 and K, on the data's channels."""
    return (th * on_channels(m, "Th", energy, part)
            + th / L.TH_PER_U * on_channels(m, "U", energy, part)
            + k * on_channels(m, "K", energy, part))


def orbitflux():
    """B10: the photon flux at 100 km per ppm, MCNP, against the analytic lines."""
    m = model()
    if m is None:
        return print("B10: run analysis/lunar/phaseB_model_spectra.py first")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    missing = []
    for el, emitter in (("Th", L.THORIUM), ("U", L.URANIUM), ("K", L.POTASSIUM)):
        e, f, per = m[f"{el}_flux_edges"], m[f"{el}_flux"], EMIT_PER[el]
        dens = f * per / np.diff(e)
        lab = f"{el}, per {per:g} ppm" if per != 1 else f"{el}, per ppm"
        ax.stairs(dens, e, color=EMIT_COLOURS[el], lw=0.9, label=lab + " (MCNP)")
        # The unscattered line flux our sensitivity uses, where the NIST
        # table reaches (1-3 MeV), drawn as the density it makes in one bin.
        for i, (energy, inten) in enumerate(emitter.lines(1.0, 3.0, min_intensity=0.01)):
            q = emitter.decays_per_gram() * inten
            flux = L.surface_line_flux(q, L.mass_attenuation(energy)) * per
            j = np.searchsorted(e, energy, side="right") - 1
            if m[f"{el}_born"][j]:
                ax.plot(energy, flux / (e[j + 1] - e[j]), "o", mfc="none", ms=7, mec="k",
                        label="unscattered line, Lawrence eq. A5 + NIST" if el == "Th" and i == 0 else None)
            else:
                ax.plot(energy, flux / (e[j + 1] - e[j]), "x", ms=6, c="k",
                        label="line missing from mcstudio's DECAY_LINES" if el == "U" and not missing else None)
                missing.append(energy)
    ax.set(xscale="linear", yscale="log", xlim=(0.1, 3.0), ylim=(1e-4, 3),
           xlabel="photon energy (MeV)",
           ylabel="flux at 100 km (photons cm$^{-2}$ s$^{-1}$ MeV$^{-1}$)",
           title="Gamma rays reaching Lunar Prospector from Th, U and K in the regolith")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)
    save(fig, "B10_orbit_flux")


def modelspectra():
    """B11: the BGO spectrum per ppm, split into unscattered lines and soil scatter."""
    m = model()
    if m is None:
        return print("B11: run analysis/lunar/phaseB_model_spectra.py first")
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for ax, el in zip(axes, ("Th", "U", "K")):
        edges, per = m[f"{el}_channel_edges"], EMIT_PER[el]
        allc, lines = m[f"{el}_all"] * per, m[f"{el}_lines"] * per
        ax.stairs(allc, edges, color="k", lw=1.0, label="all photons reaching orbit")
        ax.stairs(lines, edges, color=EMIT_COLOURS[el], lw=1.0,
                  label="unscattered lines only (detector Compton included)")
        ax.stairs(allc - lines, edges, color="0.55", lw=1.0, label="scattered in the soil")
        c = 0.5 * (edges[1:] + edges[:-1])
        w = (c >= 2.5) & (c < 2.7)
        frac = (allc - lines)[w].sum() / allc[w].sum()
        ax.set(yscale="log", ylim=(max(1e-4, allc[c < 3].max() * 1e-4), allc.max() * 2),
               ylabel=f"counts / 32 s / channel\nper {per:g} ppm {el}")
        ax.text(0.99, 0.95, f"{el}: {allc.sum():.3g} counts / 32 s in all; "
                f"{lines.sum() / allc.sum():.0%} from unscattered photons"
                + (f"\n2.5-2.7 MeV window: {allc[w].sum():.2f}, of which {frac:.0%} scattered"
                   if el == "Th" else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[-1].set(xlim=(0.1, 3.2), xlabel="deposited energy (MeV)")
    fig.suptitle(f"LP BGO spectra of natural radioactivity, MCNP "
                 f"(FWHM {float(m['resolution']):g}$\\sqrt{{E}}$, isotropic, no veto)")
    fig.tight_layout()
    save(fig, "B11_model_spectra")


def datamodel():
    """B12: the Th-rich minus Th-poor spectrum against the MCNP model."""
    m = model()
    if m is None:
        return print("B12: run analysis/lunar/phaseB_model_spectra.py first")
    d, g = data(), groups()
    e, diff, dvar = d["e"], d["diff"], d["dvar"]
    rich, poor = g["rich"], g["poor"]
    s = (e >= 0.45) & (e <= 3.4)
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    ax.errorbar(e[s], diff[s], np.sqrt(dvar[s]), fmt=".", ms=2.5, c="k", lw=0.5,
                label=f"data: top 5 % minus bottom 50 % of pixels ({len(rich['index'])} - "
                      f"{len(poor['index'])} pixels)")
    for (key, label, c, ls) in (("", "ours", "C3", "-"), ("_pret", "Prettyman et al. 2006", "C0", "--")):
        dth, dk = rich["Th" + key] - poor["Th" + key], rich["K" + key] - poor["K" + key]
        model_all = predicted(m, e, dth, dk)
        ax.plot(e[s], model_all[s], c=c, lw=1.2, ls=ls,
                label=f"MCNP model, {label}: $\\Delta$Th {dth:.2f} ppm, $\\Delta$K {dk:.0f} ppm")
        axr.plot(e[s], (diff - model_all)[s], c=c, lw=0.9, ls=ls, label=f"data - model ({label})")
        if not key:
            lines = predicted(m, e, dth, dk, part="lines")
            ax.plot(e[s], lines[s], c="C1", lw=0.9,
                    label="  of which unscattered photons (ours)")
    # Delta Th from the data with the whole MCNP template (lines, detector
    # Compton and soil scatter; U at Th / 3.7, K fixed at ours) on a linear
    # background, 2.3-3.0 MeV: a third reading of the scale.
    dk = rich["K"] - poor["K"]
    thu = on_channels(m, "Th", e) + on_channels(m, "U", e) / L.TH_PER_U
    f = (e >= 2.3) & (e <= 3.0)
    a = np.column_stack([thu[f], np.ones(f.sum()), e[f] - 2.6])
    wt = 1 / np.sqrt(dvar[f])
    coef = np.linalg.lstsq(a * wt[:, None], (diff[f] - dk * on_channels(m, "K", e)[f]) * wt,
                           rcond=None)[0]
    ax.text(0.36, 0.30, f"Fit of the whole MCNP Th template to the data, 2.3-3.0 MeV,\n"
            f"on a linear background: $\\Delta$Th = {coef[0]:.2f} ppm, background "
            f"{coef[1]:.2f} counts/channel at 2.6 MeV", transform=ax.transAxes, fontsize=8,
            bbox={"fc": "w", "ec": "0.7"})
    for name, en in (("K", 1.4608), ("Th", 2.6145), ("Th", 0.9112), ("Th", 0.5832),
                     ("U", 1.7645)):
        ax.axvline(en, c="0.8", lw=0.6, zorder=0)
        ax.text(en, 0.98, f" {name} {en:g}", transform=ax.get_xaxis_transform(),
                fontsize=7, va="top", rotation=90)
    ax.set(ylabel="counts / 32 s / channel",
           title="What sets the Th-rich pixels apart, against MCNP's prediction from the abundances\n"
                 "(above 0.45 MeV; below it the spectra roll off at the discriminator)")
    ax.legend(fontsize=7.5, loc="center right", bbox_to_anchor=(1, 0.64))
    ax.grid(alpha=0.3)
    axr.axhline(0, c="0.5", lw=0.6)
    axr.set(xlabel="energy (MeV)", ylabel="data - model")
    axr.legend(fontsize=7.5)
    axr.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "B12_contrast_vs_model")


def fullspectra():
    """B13: whole spectra of the two groups, and how much is radioactivity."""
    m = model()
    if m is None:
        return print("B13: run analysis/lunar/phaseB_model_spectra.py first")
    d, g = data(), groups()
    e = d["e"]
    s = (e >= 0.45) & (e <= 9.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (name, title) in zip(axes, (("rich", "Th-rich: top 5 % of pixels"),
                                        ("poor", "Th-poor: bottom 50 % of pixels"))):
        grp = g[name]
        nat = predicted(m, e, grp["Th"], grp["K"])
        w = (e >= 2.5) & (e < 2.7)
        ax.plot(e[s], grp["spectrum"][s], c="k", lw=1.0, label="data (orientation-corrected)")
        ax.fill_between(e[s], nat[s], color="C3", alpha=0.35, lw=0,
                        label=f"MCNP: Th {grp['Th']:.2f}, U {grp['Th'] / L.TH_PER_U:.2f}, "
                              f"K {grp['K']:.0f} ppm (ours)")
        ax.plot(e[s], (grp["spectrum"] - nat)[s], c="0.5", lw=0.8,
                label="data - radioactivity: cosmic-ray lines, continuum, spacecraft")
        ax.text(0.98, 0.70, f"natural radioactivity is {nat[w].sum() / grp['spectrum'][w].sum():.0%}"
                f"\nof the 2.5-2.7 MeV window\nand {nat[s].sum() / grp['spectrum'][s].sum():.0%} "
                "of 0.45-9 MeV", transform=ax.transAxes, ha="right", fontsize=8)
        for lab, en in (("K", 1.4608), ("Th", 2.6145), ("O", 6.129), ("Fe", 7.646)):
            ax.axvline(en, c="0.8", lw=0.6, zorder=0)
            ax.text(en, 0.02, f" {lab}", transform=ax.get_xaxis_transform(), fontsize=7)
        ax.set(yscale="log", xlabel="energy (MeV)", title=title, ylim=(1e-2, None))
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("counts / 32 s / channel")
    fig.suptitle("LP GRS spectra from the 100 km orbit (high1 + high2), with the modelled radioactivity")
    fig.tight_layout()
    save(fig, "B13_full_spectra")


# --- phase B checks: the iron background and the instrument's K ----------------

#: FeO classes (wt fraction) inside which the map scales are compared.
FEO_CLASSES = ((0.0, 0.08, "highland, FeO < 8 %"), (0.08, 0.14, "8-14 %"),
               (0.14, 0.30, "mare, FeO > 14 %"))


def lat_of(d):
    b = np.asarray(d["lawrence"].bounds, float)
    return 0.5 * (b[:, 0] + b[:, 1])


def signatures():
    """Per-channel regression of the pixel spectra on Th, K (ours), FeO,
    TiO2 (Prettyman) and latitude: what each adds to the spectrum."""
    d = data()
    if "sig" in d:
        return d["sig"]
    red, res, P = d["red"], d["res_raw"], d["pret"]
    lat = lat_of(d) / 90.0
    cols = {"Th": res.th, "K": res.k, "FeO": P["FeO"].values, "TiO2": P["TiO2"].values,
            "lat": lat, "lat2": lat ** 2}
    ok = (red.n >= 30) & np.all([np.isfinite(v) for v in cols.values()], axis=0)
    x = np.column_stack([np.ones(ok.sum())] + [v[ok] for v in cols.values()])
    sw = np.sqrt(red.n[ok].astype(float))
    coef = np.linalg.lstsq(x * sw[:, None], red.mean[ok] * sw[:, None], rcond=None)[0]
    d["sig"] = {"names": list(cols), "coef": dict(zip(cols, coef[1:])), "cols": cols, "ok": ok}
    return d["sig"]


def geo_slope(x, y):
    """Geometric mean of the two least-squares slopes of y on x: symmetric in
    which map carries the noise."""
    return float(np.sqrt(np.polyfit(x, y, 1)[0] / np.polyfit(y, x, 1)[0]))


def ironbackground():
    """B14: the background under the Th line follows iron, not thorium."""
    d, sig = data(), signatures()
    e, red, res, P = d["e"], d["red"], d["res_raw"], d["pret"]
    m = model()
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.38, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    s = (e >= 0.45) & (e <= 9.0)
    ax.plot(e[s], 0.1 * sig["coef"]["FeO"][s], c="C1", lw=1.1, label="+10 wt % FeO (Prettyman's FeO)")
    ax.plot(e[s], sig["coef"]["Th"][s], c="C3", lw=1.1, label="+1 ppm Th (ours), FeO and TiO$_2$ held fixed")
    if m is not None:
        thu = on_channels(m, "Th", e) + on_channels(m, "U", e) / L.TH_PER_U
        ax.plot(e[s], thu[s], c="k", lw=0.8, ls="--", label="MCNP: +1 ppm Th with U = Th / 3.7")
    for lab, en in (("Fe", 0.847), ("Fe", 1.238), ("Ti", 1.381), ("K", 1.461), ("Th", 2.614),
                    ("O", 6.129), ("Ti", 6.760), ("Fe", 7.631)):
        ax.axvline(en, c="0.85", lw=0.6, zorder=0)
        ax.text(en, 0.97, f" {lab} {en:g}", transform=ax.get_xaxis_transform(), fontsize=7,
                va="top", rotation=90)
    ax.axhline(0, c="0.5", lw=0.6)
    ax.set(yscale="symlog", xlabel="energy (MeV)", ylabel="counts / 32 s / channel added",
           title="What each quantity adds to a pixel's spectrum: one least-squares fit per channel "
                 f"over {sig['ok'].sum()} pixels (Th, K, FeO, TiO$_2$, latitude)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)

    ok = sig["ok"]
    hi = (e >= 2.85) & (e <= 3.4)
    b = red.mean[:, hi].mean(1)
    for k, (xv, cv, xl, cl) in enumerate(((res.th, P["FeO"].values, "Th, ours (ppm)", "FeO (wt fraction)"),
                                          (P["FeO"].values, res.th, "FeO, Prettyman (wt fraction)",
                                           "Th (ppm)"))):
        ax2 = fig.add_subplot(gs[1, k])
        sc = ax2.scatter(xv[ok], b[ok], c=cv[ok], s=2, cmap="viridis", rasterized=True,
                         vmax=np.nanpercentile(cv[ok], 99))
        fig.colorbar(sc, ax=ax2, label=cl, pad=0.01)
        r = np.corrcoef(xv[ok], b[ok])[0, 1]
        ax2.set(xlabel=xl, ylabel="mean 2.85-3.4 MeV (counts/32 s/ch)",
                title=f"Above the Th line, no radioactivity: r = {r:.2f}")
        ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 2])
    lab = [c[2] for c in FEO_CLASSES] + ["whole Moon"]
    x0 = np.arange(len(lab))
    feo = P["FeO"].values
    for j, (name, ref) in enumerate((("Lawrence 2000", d["lawrence"].values), ("Prettyman 2006", P["Th"].values))):
        vals = []
        for lo, hi_, _ in [*FEO_CLASSES, (0.0, 1.0, "")]:
            s2 = ok & np.isfinite(ref) & (feo >= lo) & (feo < hi_)
            vals.append(geo_slope(ref[s2], res.th[s2]))
        ax3.bar(x0 + (j - 0.5) * 0.38, vals, 0.38, label=name, color=("C2", "C0")[j])
        for xx, v in zip(x0 + (j - 0.5) * 0.38, vals):
            ax3.text(xx, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax3.set_xticks(x0, lab, fontsize=7, rotation=15)
    ax3.set(ylim=(0.6, 1.0), ylabel="Th scale, ours / theirs (geometric-mean slope)",
            title="Inside an FeO class and across classes")
    ax3.legend(fontsize=7, loc="upper left")
    ax3.grid(alpha=0.3, axis="y")
    save(fig, "B14_iron_background")


def instrumentk():
    """B15: the instrument's own K, from the K-Th line against the soils."""
    d = data()
    res, red = d["res_raw"], d["red"]
    k_inst, (ma, mb), (sa, sb) = d["k_inst"]
    ok = (red.n >= 30) & np.isfinite(res.th) & np.isfinite(res.k)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.hexbin(res.th[ok], res.k[ok], gridsize=70, bins="log", cmap="Greys", mincnt=1,
              extent=(-1, 12, -500, 5500))
    x = np.linspace(-0.5, 12, 10)
    ax.plot(x, ma + mb * x, c="C3", lw=1.3,
            label=f"our map, Th < 4, grouped: K = {ma:.0f} + {mb:.0f} Th")
    ax.plot(x, sa + sb * x, c="C0", lw=1.3, label=f"soils + FLM: K = {sa:.0f} + {sb:.0f} Th")
    for (th, k), name in zip(L.SOIL_TH_K, ("A11", "A12", "A14", "A16", "FLM")):
        ax.plot(th, k, "o", c="C0", ms=5)
        ax.annotate(name, (th, k), xytext=(4, -10), textcoords="offset points", fontsize=8, color="C0")
    ax.set(xlim=(-1, 12), ylim=(-500, 5500), xlabel="Th, ours (ppm)", ylabel="K, ours before correction (ppm)",
           title=f"Same slope, intercept higher by {k_inst:.0f} ppm: the instrument's 40K")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax = axes[1]
    rank = d["pret"]["Th"].values
    sel = ok & np.isfinite(rank)
    edges = np.quantile(rank[sel], np.linspace(0, 1, 41))
    i = np.clip(np.digitize(rank[sel], edges) - 1, 0, 39)
    th_s, k_s = res.th[sel], res.k[sel]
    mid = np.array([th_s[i == j].mean() for j in range(40)])
    mean = np.array([k_s[i == j].mean() for j in range(40)])
    err = np.array([k_s[i == j].std() / np.sqrt((i == j).sum()) for j in range(40)])
    use = mid < 4
    ax.errorbar(mid[use], (mean - (sa + sb * mid))[use], err[use], fmt="o", c="C3", ms=4,
                label="our K minus the soils' line, in 40 groups by Prettyman's Th")
    th_n, k_n = res.th[ok & (res.th < 4)], res.k[ok & (res.th < 4)]
    eb = np.arange(-0.5, 4.01, 0.25)
    jb = np.digitize(th_n, eb) - 1
    xb = 0.5 * (eb[1:] + eb[:-1])
    yb = np.array([k_n[jb == j].mean() if np.any(jb == j) else np.nan for j in range(len(xb))])
    ax.plot(xb, yb - (sa + sb * xb), "x", c="0.5", ms=5,
            label="the same, grouped by our own (noisy) Th: biased")
    ax.axhline(k_inst, c="C3", lw=0.8, ls="--", label=f"offset applied: {k_inst:.0f} ppm")
    ax.axhline(0, c="0.5", lw=0.6)
    ax.set(xlabel="Th, ours (ppm)", ylabel="K excess (ppm)",
           title="No trend with Th: an additive constant (groups scatter by ~60 ppm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "B15_instrumental_k")


FIGS = {"response": response, "contrast": contrast, "regionscan": regionscan,
        "maps": maps, "scatter": scatter, "sites": sites, "globe": globe,
        "orbitflux": orbitflux, "modelspectra": modelspectra,
        "datamodel": datamodel, "fullspectra": fullspectra,
        "ironbackground": ironbackground, "instrumentk": instrumentk}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
