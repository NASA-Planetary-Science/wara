"""Phase E figures: the full spectral unmixing and its validation.

    python analysis/lunar/phaseE_figures.py              # all
    python analysis/lunar/phaseE_figures.py maps         # some

Reads phaseE_unmix.py's fits from ``<data_root>/phaseE``. Writes PNG (200
dpi) + PDF to docs/lunar-maps/figures/phaseE/. Each figure is described in
docs/lunar-maps/notes.md under the phase-E entry.
"""
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from wara.planetary.datadir import data_root
from wara.planetary.mapplot import plot_map

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phaseE"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})
ROOT = data_root("phaseE")
QUANTITIES = (("FeO", "wt%"), ("TiO2", "wt%"), ("MgO", "wt%"), ("Al2O3", "wt%"),
              ("CaO", "wt%"), ("SiO2", "wt%"), ("K", "ppm"), ("Th", "ppm"), ("U", "ppm"))
_cache = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def fit(name="main"):
    if name not in _cache:
        path = ROOT / f"unmixed-{name.replace(', ', '-').replace(' ', '_')}.pkl"
        with open(path, "rb") as f:
            _cache[name] = pickle.load(f)
    return _cache[name]


def level5():
    if "l5" not in _cache:
        from wara.planetary import abundance
        _cache["l5"] = abundance.read_abundance(2)
    return _cache["l5"]


def ours(name, q, out=None, anchor=True):
    """Our map of *q*; Th and K on the feldspathic-highland zero
    (phaseE_unmix.ANCHOR) unless *anchor* is false."""
    import phaseE_unmix as U
    out = out or fit(name)
    if q in out["oxides"]:
        return out["oxides"][q]
    return U.anchored(out, q) if anchor and q in U.ANCHOR else out["ppm"][q]


def theirs(q, good):
    t = level5()
    v = np.asarray(t[q], float)[good]
    return v if q in ("K", "Th", "U") else 100 * v


def gmr(x, y, y_err=None):
    """Spread ratio of *y* to *x* (the geometric-mean regression slope) and r.
    With *y_err*, our own statistical variance is taken out of *y*'s first:
    the slope a noiseless map of ours would have against Level 5."""
    r = np.corrcoef(x, y)[0, 1]
    var = np.var(y) - (np.mean(np.asarray(y_err) ** 2) if y_err is not None else 0.0)
    return np.sign(r) * np.sqrt(max(var, 0.0)) / np.std(x), r


def err(out, q):
    e = out.get("errors") or {}
    return e.get(q)


def full_map(values, good, name, unit):
    from wara.planetary.lunarmap import LunarMap
    t = level5()
    v = np.full(len(t["lat_s"]), np.nan)
    v[good] = values
    return LunarMap.from_pixels(t["lat_s"], t["lat_n"], t["lon_w"], t["lon_e"], v, name=name,
                                unit=unit, footprint_km=150.0)


def fig_pixel_fit():
    """E01: one highland and one mare pixel, unmixed."""
    out = fit()
    e, y, res, var = out["energy"], out["y"], out["residual"], out["var"]
    t = level5()
    good = out["good"]
    feo = 100 * np.asarray(t["FeO"], float)[good]
    lat = out["lat"]
    eq = np.abs(lat) < 20
    picks = {"highland": np.flatnonzero(eq & (feo < 5))[0],
             "mare": np.flatnonzero(eq & (feo > 18))[0]}
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    for col, (name, i) in enumerate(picks.items()):
        bkg = out["g"][i] @ out["bkg"]
        lunar = y[i] - res[i] - bkg
        ax = axes[0, col]
        ax.step(e, y[i], where="mid", color="k", lw=0.8, label="measured (2-deg pixel)")
        ax.plot(e, lunar, color="C3", label=f"lunar model x s = {out['s']:.3f}")
        ax.plot(e, bkg, color="C0", label="non-lunar (4 shapes, amplitudes tied to the GCR level)")
        ax.set(yscale="log", ylabel="Counts / 32 s / channel",
               title=f"{name}: {lat[i]:+.1f} deg, FeO {out['oxides']['FeO'][i]:.1f} % "
                     f"(L5 {feo[i]:.1f}), Th {out['ppm']['Th'][i]:.2f} ppm, "
                     f"chi2/dof {out['chi2'][i]:.2f}")
        top = ax.get_ylim()[1]
        for line, label in ((0.847, "Fe"), (1.461, "K"), (1.779, "Si"), (2.614, "Th"),
                            (6.129, "O"), (7.631, "Fe")):
            ax.axvline(line, color="0.8", lw=0.6, zorder=0)
            ax.text(line, top, label, fontsize=7, va="top")
        ax.legend(fontsize=8)
        ax = axes[1, col]
        ax.step(e, res[i] / np.sqrt(var[i]), where="mid", color="k", lw=0.6)
        ax.axhline(0, color="C3", lw=0.6)
        ax.set(xlabel="Energy (MeV)", ylabel="Residual / sigma", ylim=(-5, 5))
    fig.tight_layout()
    save(fig, "E01_pixel_fits")


def fig_maps():
    """E02: our unmixed maps beside Prettyman's Level 5."""
    out = fit()
    good = out["good"]
    lims = {"FeO": (0, 22), "TiO2": (0, 8), "MgO": (2, 14), "Th": (0, 10), "K": (0, 3500)}
    fig = plt.figure(figsize=(13, 17))
    for r, (q, lim) in enumerate(lims.items()):
        unit = "ppm" if q in ("K", "Th") else "wt%"
        for c, (v, who) in enumerate(((ours("main", q), "ours (unmixed)"),
                                      (theirs(q, good), "Prettyman 2006 Level 5"))):
            plot_map(full_map(v, good, f"{q}, {who}", unit), ax=fig.add_subplot(5, 2, 2 * r + c + 1),
                     cmap="cividis" if q != "Th" and q != "K" else "inferno",
                     vmin=lim[0], vmax=lim[1], title=f"{q} ({unit}), {who}")
    fig.suptitle(f"Full spectral unmixing on 2-deg pixels; model scale from oxide closure "
                 f"s = {out['s']:.3f}")
    fig.tight_layout()
    save(fig, "E02_unmixed_maps")


def fig_scatter():
    """E03: every quantity against Level 5."""
    out = fit()
    good = out["good"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 13))
    stats = {}
    for ax, (q, unit) in zip(axes.flat, QUANTITIES):
        a, b = ours("main", q), theirs(q, good)
        slope, r = gmr(b, a, err(out, q))
        ax.scatter(b, a, s=1.5, c=np.abs(out["lat"]), cmap="viridis", vmin=0, vmax=90,
                   rasterized=True)
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
        off = np.median(a - b)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"{q}, Level 5 ({unit})",
               ylabel=f"{q}, ours ({unit})",
               title=f"{q}: slope {slope:.2f}, r = {r:.2f}, offset {off:+.2f}, "
                     f"error {np.median(err(out, q)) if err(out, q) is not None else np.nan:.2f}"
                     + (" (anchored)" if q in ("Th", "K") else ""))
        stats[q] = (slope, r, off)
    fig.suptitle("Unmixed abundances against Prettyman et al. (2006), pixel for pixel "
                 "(colour = |lat|; slope = spread ratio with our own statistical noise removed; "
                 "error = median per-pixel 1-sigma)")
    fig.tight_layout()
    save(fig, "E03_against_level5")
    for q, (sl, r, off) in stats.items():
        print(f"{q:6s} slope {sl:.3f}  r {r:.3f}  offset {off:+.3f}")


def fig_background():
    """E04: the non-lunar component -- its shapes and where it is strong."""
    out = fit()
    e, bkg, g = out["energy"], out["bkg"], out["g"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    total = (g.mean(0) @ bkg)
    lunar = (out["y"] - out["residual"]).mean(0) - total
    ax = axes[0]
    ax.plot(e, out["y"].mean(0), "k", lw=0.8, label="measured, Moon mean")
    ax.plot(e, lunar, "C3", label="lunar model, Moon mean")
    ax.plot(e, total, "C0", label="non-lunar, Moon mean")
    ax.set(yscale="log", xlabel="Energy (MeV)", ylabel="Counts / 32 s / channel",
           title="What the measured spectrum is made of")
    ax.legend(fontsize=8)
    ax = axes[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ax.plot(e, lunar / out["y"].mean(0), "C3")
    ax.set(xlabel="Energy (MeV)", ylabel="Lunar share of the counts", ylim=(0, 1),
           title="The Moon's share, by energy (phase C predicted 35-60 %)")
    ax = axes[2]
    for m in range(bkg.shape[0]):
        ax.plot(e, bkg[m] / np.abs(bkg[m]).max(), lw=0.8, label=f"shape {m + 1}")
    ax.set(xlabel="Energy (MeV)", ylabel="normalised", title="The four non-lunar shapes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "E04_non_lunar")


def fig_robustness():
    """E05: how each choice moves the result, and the landing sites."""
    import phaseB_figures as B
    import phaseE_unmix as U

    from wara.planetary.kaguya import read_kaguya
    kag = {el: read_kaguya(f"nuclide_{el}") for el in ("Th", "K")}
    names = list(U.VARIANTS)
    cols = ("FeO", "TiO2", "MgO", "SiO2", "Th", "K")
    table = np.full((len(names), len(cols) + 4), np.nan)
    for i, n in enumerate(names):
        try:
            out = fit(n)
        except FileNotFoundError:
            continue
        good = out["good"]
        table[i, 0] = out["s"]
        table[i, 1] = np.median(out["chi2"])
        for j, q in enumerate(cols):
            table[i, j + 2] = gmr(theirs(q, good), ours(n, q, out), err(out, q))[0]
        b = out["bounds"]
        lon = 0.5 * (b[:, 2] + b[:, 3])
        for j, el in enumerate(("Th", "K")):
            v = kag[el].sample(lon, out["lat"])
            ok = np.isfinite(v)
            e_ = err(out, el)
            table[i, len(cols) + 2 + j] = gmr(v[ok], ours(n, el, out)[ok],
                                              None if e_ is None else e_[ok])[0]
    fig, axes = plt.subplots(1, 2, figsize=(20, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.axis("off")
    cells = [[f"{v:.3f}" if np.isfinite(v) else "-" for v in row] for row in table]
    tab = ax.table(cellText=cells, rowLabels=names,
                   colLabels=["scale s", "chi2/dof", *[f"{q} vs L5" for q in cols],
                              "Th vs Kaguya", "K vs Kaguya"],
                   loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.6)
    ax.set_title("Each variant's closure scale, and its slopes (spread ratio, own noise "
                 "removed) against Level 5 and Kaguya")
    ax = axes[1]
    out = fit()
    from wara.planetary.lp_mission import PixelTable
    t = level5()
    tab_ = PixelTable(np.column_stack([t["lat_s"], t["lat_n"], t["lon_w"], t["lon_e"]]))
    idx_good = np.flatnonzero(out["good"])
    where = {k: v for k, v in zip(idx_good, range(len(idx_good)))}
    names_s = list(B.SITES)
    pix = tab_.assign(np.array([B.SITES[s][0] for s in names_s]),
                      np.array([B.SITES[s][1] for s in names_s]))
    x = np.arange(len(names_s))
    soil = np.array([B.SITES[s][2] for s in names_s])
    th_ours = ours("main", "Th", out)
    mine = np.array([th_ours[where[p]] if p in where else np.nan for p in pix])
    l5 = np.array([float(t["Th"][p]) for p in pix])
    ax.bar(x - 0.25, soil, 0.25, label="soil (Gillis 2004)", color="0.3")
    ax.bar(x, mine, 0.25, label="ours, unmixed (anchored zero)", color="C3")
    ax.bar(x + 0.25, l5, 0.25, label="Level 5", color="C0")
    ax.set_xticks(x, names_s)
    ax.set(ylabel="Th (ppm)", title="Landing sites at 2 deg (150-km footprint)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "E05_robustness_and_sites")
    for n, row in zip(names, table):
        print(f"{n:28s} " + " ".join(f"{v:7.3f}" for v in row))
    for s, a, b, c in zip(names_s, soil, mine, l5):
        print(f"{s}: soil {a}, ours {b:.2f}, L5 {c:.2f}")


def th_contribution(name):
    """Each pixel's modelled Th-series counts (U folded in when tied), on the
    fitted channels, with its scale s."""
    import phaseE_unmix as U
    out = fit(name)
    z = np.load(ROOT / "pixel_spectra.npz")
    e = z["energy"]
    sel = (e >= U.FIT[0]) & (e < U.FIT[1])
    v = U.VARIANTS[name]
    comp, _, _ = U.components(e, "high", v.get("broaden"), v.get("basis"), v.get("tail", U.TAIL))
    col = U.at_latitude(comp["Th decay"][:, sel], out["lat"])
    th_u = U.VARIANTS[name].get("th_u", U.TH_U)
    if th_u:
        col = col + U.at_latitude(comp["U decay"][:, sel], out["lat"]) / th_u
    return out["s"] * col * out["ppm"]["Th"][:, None]


def photopeak_alpha(name, groups):
    """For each pixel group, the Th the 2.40-2.95 MeV region asks for, over
    the Th of the full fit: the Th counts plus the residual there, fitted as
    a times the model's Th counts plus a straight line."""
    out = fit(name)
    ee = out["energy"]
    win = (ee > 2.40) & (ee < 2.95)
    c = th_contribution(name)
    alphas = []
    for g in groups:
        r = (out["residual"][g] + c[g])[:, win].sum(0)
        cc, v = c[g][:, win].sum(0), out["var"][g][:, win].sum(0)
        x = ee[win]
        a = np.column_stack([cc, np.ones_like(x), x - 2.6]) / np.sqrt(v)[:, None]
        alphas.append(np.linalg.lstsq(a, r / np.sqrt(v), rcond=None)[0][0])
    return np.array(alphas)


def fig_excess():
    """E06: what the model misses in non-highland terrain, and what it does
    to Th."""
    l5 = fit("main")["l5"]
    feo, th = np.asarray(l5["FeO"], float) * 100, np.asarray(l5["Th"], float)
    ref = (feo < 6) & (th < 1)
    groups = {"low-Th mare (FeO > 14, Th < 2.5)": (feo > 14) & (th < 2.5),
              "KREEP highland (FeO < 10, Th > 4)": (feo < 10) & (th > 4),
              "KREEP mare (FeO > 14, Th > 5)": (feo > 14) & (th > 5)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    out = fit("main")
    ee = out["energy"]
    width = float(np.median(np.diff(ee)))
    kernel = np.ones(5) / 5
    for i, (label, g) in enumerate(groups.items()):
        d = out["residual"][g].mean(0) - out["residual"][ref].mean(0)
        ax.plot(ee, np.convolve(d, kernel, "same") / width, color=f"C{i}",
                label=f"{label}, n = {g.sum()}")
    c = th_contribution("main")
    g = groups["KREEP mare (FeO > 14, Th > 5)"]
    ax.plot(ee, (c[g].mean(0) - c[ref].mean(0)) / width * 0.1, "k--", lw=1,
            label="model Th series, KREEP mare, x 0.1")
    ax.axhline(0, color="0.6", lw=0.8)
    for line in (0.847, 1.238, 2.614):
        ax.axvline(line, color="0.8", lw=0.8, zorder=0)
    ax.set(xscale="log", xlabel="Energy (MeV)", ylabel="Data minus model, minus highland's (counts/MeV)",
           title="Residual against feldspathic highland (main fit, 5-channel mean)")
    ax.set_xticks([0.8, 1, 1.5, 2, 3, 4, 6, 8])
    ax.set_xticklabels(["0.8", "1", "1.5", "2", "3", "4", "6", "8"])
    ax.legend(fontsize=8)
    ax = axes[1]
    bins = ((1, 3), (3, 6), (6, 99))
    for i, (name, label) in enumerate((("main", "U tied (main)"), ("U free", "U free"),
                                       ("background follows fast neutrons",
                                        "background follows fast neutrons"),
                                       ("lines wider below 1.5 MeV",
                                        "lines 40 keV wider at 0.9 MeV"))):
        o = fit(name)
        t = o["ppm"]["Th"]
        a = photopeak_alpha(name, [(t >= lo) & (t < hi) for lo, hi in bins])
        ax.plot(range(len(bins)), a, "o-", color=f"C{i}", label=label)
    ax.axhline(1, color="0.6", lw=0.8)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{lo}-{hi}" if hi < 99 else f"> {lo}" for lo, hi in bins])
    ax.set(xlabel="Full-fit Th (ppm)", ylabel="Th from the 2.614 MeV region / full-fit Th",
           title="What the photopeak asks for", ylim=(0.5, 1.1))
    ax.legend(fontsize=8)
    save(fig, "E06_non_highland_excess")


FIGS = {"pixel": fig_pixel_fit, "maps": fig_maps, "scatter": fig_scatter,
        "background": fig_background, "robustness": fig_robustness, "excess": fig_excess}

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGS:
        FIGS[key]()
