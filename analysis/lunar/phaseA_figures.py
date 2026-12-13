"""Phase A figures: what the LP-GRS RDR carries, and what our reduction adds.

    python analysis/lunar/phaseA_figures.py              # all
    python analysis/lunar/phaseA_figures.py gain level1  # some

Needs the mission cache (analysis/lunar/build_mission.py). Writes PNG (200
dpi) + PDF to docs/lunar-maps/figures/phaseA/ (3D to .../phaseA/3d/). Each
figure is described in docs/lunar-maps/notes.md under the phase-A entry.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary.lp_level1 import read_level1_rates, read_level1_spectra
from wara.planetary.lp_mission import (
    LOWERING_T,
    PERIODS,
    SPIN_FLIP_T,
    LPGrsMission,
    PixelTable,
    energy_scale,
)
from wara.planetary.lp_reduce import (
    GAIN_LINES,
    WINDOWS,
    compare_level1,
    daily_lines,
    daily_windows,
    fit_orientation,
    moon_solid_angle,
)
from wara.planetary.mapplot import plot_map

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phaseA"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})
E = energy_scale()
PCOL = {"high1": "tab:blue", "high2": "tab:orange", "low": "tab:green"}
_cache = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def mission():
    if "m" not in _cache:
        _cache["m"] = LPGrsMission.open()
    return _cache["m"]


def level1(p):
    if p not in _cache:
        _cache[p] = read_level1_spectra(p)
    return _cache[p]


def binned():
    """Mean spectrum and record count per Level-1 pixel, per period."""
    if "b" not in _cache:
        m, tab = mission(), PixelTable(level1("high1").bounds)
        out = {}
        for p in PERIODS:
            sums, n = tab.bin(m, m.period(p))
            out[p] = (sums / np.maximum(n, 1)[:, None], n)
        _cache["b"] = out
    return _cache["b"]


def events(ax, label=True):
    """Spin flip and orbit lowering as vertical lines."""
    for t, txt in ((SPIN_FLIP_T, "spin flip"), (LOWERING_T, "to ~30 km")):
        ax.axvline(t, color="k", lw=0.8, ls="--")
        if label:
            ax.text(t + 2, ax.get_ylim()[1], txt, va="top", fontsize=8)


# ── A01 coverage ────────────────────────────────────────────────────────────
def fig_coverage():
    b = binned()
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.6))
    for j, p in enumerate(PERIODS):
        n = b[p][1].astype(float)
        tab = PixelTable(level1(p).bounds)
        plot_map(tab.as_map(n, f"{p}: RDR records per pixel", "records"),
                 ax=axes[0, j], cmap="viridis")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = n / level1(p).n_spectra
        plot_map(tab.as_map(r, f"{p}: RDR / Level-1 records", "ratio"),
                 ax=axes[1, j], cmap="RdBu", vmin=0.8, vmax=1.2)
    fig.suptitle("A01  Coverage: 32-s records per 5-deg pixel in the RDR, and against "
                 "the Level-1 Nspectra")
    save(fig, "A01_coverage")


# ── A02 gain ────────────────────────────────────────────────────────────────
def fig_gain():
    days, cent = daily_lines(mission(), E)
    hv = [51.639, 69.622, 121.737, 159.866, 208.681, 243.707, 249.329,
          276.7175, 316.692, 349.742]          # SIS auxiliary_v002, day-of-1998
    fig, axes = plt.subplots(len(cent), 1, figsize=(10, 9), sharex=True)
    for ax, (k, c) in zip(axes, cent.items()):
        e0 = GAIN_LINES[k][0]
        ax.plot(days, (c - np.nanmedian(c)) * 1e3, ".", ms=2.5)
        ax.set_ylabel(f"{k}\nkeV")
        ax.set_ylim(-25, 25)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axhline(17.8, color="0.8", lw=0.5, ls=":")
        ax.axhline(-17.8, color="0.8", lw=0.5, ls=":")
        for h in hv:
            ax.axvline(h - 1, color="tab:red", lw=0.5, alpha=0.5)
        events(ax, label=ax is axes[0])
        ax.text(0.01, 0.05, f"median {np.nanmedian(c):.3f} MeV (line {e0}), "
                f"daily sd {np.nanstd(c) * 1e3:.1f} keV",
                transform=ax.transAxes, fontsize=8)
    axes[-1].set_xlabel("t (days since 1998-01-01)")
    fig.suptitle("A02  Gain: daily line centroids minus their median (dotted: "
                 "one channel, 17.8 keV; red: HV changes)")
    save(fig, "A02_gain_line_centroids")


# ── A03 GCR normalisation ───────────────────────────────────────────────────
def fig_gcr():
    m = mission()
    pol = np.abs(m.lat) > 80
    d_pol, w_pol, _ = daily_windows(m, E, mask=pol, min_records=50)
    d_all, w_all, _ = daily_windows(m, E)
    sep = [(110.436, 116.010), (122.499, 124.501), (126.300, 128.001),
           (129.200, 130.501), (236.935, 243.5), (267.792, 268.325),
           (273.584, 276.622), (300.746, 302.030), (310.327, 312.500),
           (318.240, 321.164)]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, (d, w, k, lab) in zip(axes, (
            (d_pol, w_pol, "O 5.9-6.4", ("polar (>80 deg) O 6.13 MeV window: the "
                                         "team's GCR monitor")),
            (d_all, w_all, "7-8.5", "7-8.5 MeV, all latitudes"),
            (d_all, w_all, "0.3-8.5", "0.3-8.5 MeV, all latitudes"))):
        v = w[k]
        ax.plot(d, v / np.median(v), ".", ms=2.5)
        ax.set_ylabel("/ median")
        ax.set_title(lab, fontsize=9, loc="left")
        ax.set_ylim(0.85, 1.15)
        for a, b in sep:
            ax.axvspan(a - 1, b - 1, color="tab:red", alpha=0.15, lw=0)
        events(ax, label=ax is axes[0])
    axes[-1].set_xlabel("t (days since 1998-01-01)")
    fig.suptitle("A03  The RDR is GCR-normalised: the polar 6.13 MeV monitor is flat "
                 "to ~1 % (red: SEP periods, absent from the RDR).\nThe all-latitude "
                 "total swings +/-5 % with the 27.3-d sidereal month: the Moon turns "
                 "under the polar orbit, so each day samples other terranes")
    save(fig, "A03_gcr_monitor")


# ── A04 altitude ────────────────────────────────────────────────────────────
def fig_altitude():
    b = binned()
    lat = PixelTable(level1("high1").bounds).bounds[:, :2].mean(1)
    eq = (np.abs(lat) < 20) & (b["low"][1] > 30) & (b["high1"][1] > 30) & (
        b["high2"][1] > 30)
    hi = 0.5 * (b["high1"][0][eq] + b["high2"][0][eq]).mean(0)
    lo = b["low"][0][eq].mean(0)
    r = lo / hi
    k = np.convolve(np.ones(9) / 9, r, mode="same")
    m = mission()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ax = axes[0]
    for p, (rng, step) in (("high1", ((78, 122), 4)), ("low", ((15, 60), 3))):
        sel = m.period(p) & (np.abs(m.lat) < 20)
        h = m.alt[sel]
        for w, ls in (("Th 2.4-2.8", "-"), ("O 5.9-6.4", "--")):
            v = m.window(E, *WINDOWS[w], mask=sel)
            edges = np.arange(rng[0], rng[1] + step, step)
            i = np.digitize(h, edges) - 1
            ok = (i >= 0) & (i < len(edges) - 1)
            mean = np.bincount(i[ok], v[ok], len(edges) - 1) / np.maximum(
                np.bincount(i[ok], minlength=len(edges) - 1), 1)
            c = 0.5 * (edges[1:] + edges[:-1])
            good = mean > 0
            ax.plot(c[good], mean[good] / np.median(mean[good]), ls,
                    color=PCOL[p], label=f"{p} {w}")
    hh = np.linspace(15, 122, 100)
    ax.plot(hh, moon_solid_angle(hh) / moon_solid_angle(32), ":", color="0.4",
            label="raw-count expectation (solid angle, /32 km)")
    ax.set_xlabel("altitude (km)")
    ax.set_ylabel("rate / median")
    ax.set_ylim(0.8, 1.25)
    ax.legend(fontsize=7)
    ax.set_title("Equatorial rates vs altitude: corrected to flat", fontsize=9)
    ax = axes[1]
    ax.plot(E, k, lw=1)
    ax.axhline(1, color="0.6", lw=0.6)
    ax.set_xlim(0.2, 9)
    ax.set_ylim(0.8, 1.2)
    ax.set_xlabel("E (MeV)")
    ax.set_ylabel("low / high (flip-averaged)")
    ax.set_title("|lat| < 20 deg, same pixels, 9-channel mean", fontsize=9)
    fig.suptitle("A04  Altitude: the RDR's solid-angle correction (Lawrence et al. "
                 "2004 eq. 6: the rate above the cruise\nspectrum scales with the "
                 "Moon's solid angle) flattens each phase, but leaves a low/high "
                 "residual that depends on energy", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "A04_altitude")


# ── A05 Level-1 reproduction ────────────────────────────────────────────────
def fig_level1():
    m = mission()
    wins = ("K 1.3-1.5", "Th 2.4-2.8", "O 5.9-6.4")
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    stats = []
    for i, p in enumerate(PERIODS):
        L = level1(p)
        spike = L.spike_mask().any(1)
        for j, w in enumerate(wins):
            c = compare_level1(m, L, WINDOWS[w])
            g = c.good & ~spike
            ax = axes[i, j]
            ax.errorbar(c.scale * c.ours[g], c.level1[g], xerr=c.scale * c.ours_err[g],
                        yerr=c.level1_err[g], fmt=".", ms=2, lw=0.3, alpha=0.6,
                        color=PCOL[p])
            lim = np.percentile(c.level1[g], [0.5, 99.5])
            ax.plot(lim, lim, "k-", lw=0.6)
            z = c.z[g]
            ax.set_title(f"{p} {w}: scale {c.scale:.4f}, z sd {z.std():.2f}",
                         fontsize=9)
            if i == 2:
                ax.set_xlabel("ours x scale (counts/32 s)")
            if j == 0:
                ax.set_ylabel("Level-1 (counts/32 s)")
            stats.append((p, w, c.scale, z.std(), np.mean(np.abs(z) > 3)))
        b = binned()[p]
        ok = (b[1] > 30) & (L.n_spectra > 30) & ~spike
        ratio = L.accepted[ok].sum(0) / b[0][ok].sum(0)
        ax = axes[i, 3]
        ax.plot(E, ratio, lw=0.8, color=PCOL[p])
        ax.set_ylim(0.7, 1.3)
        ax.set_xlim(0, 9.2)
        ax.axvspan(8.6 if p == "low" else 9.05, 9.2, color="0.85")
        ax.set_title(f"{p}: Level-1 / RDR, summed over pixels", fontsize=9)
        if i == 2:
            ax.set_xlabel("E (MeV)")
    fig.suptitle("A05  Binned RDR against Level-1 (V001b/V002b/V003b), 5-deg pixels; "
                 "pixels with Level-1 spike contributions excluded")
    save(fig, "A05_level1_reproduction")
    for s in stats:
        print(f"   {s[0]:<5s} {s[1]:<11s} scale {s[2]:.4f}  z sd {s[3]:.2f}  "
              f"|z|>3 {100 * s[4]:.1f} %")


# ── A06 orientation ─────────────────────────────────────────────────────────
def fig_orientation():
    m = mission()
    L = level1("high1")
    R = fit_orientation(m, L.bounds, E)
    _cache["R"] = R
    b = binned()
    lat = L.bounds[:, :2].mean(1)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, w in zip(axes[0], ("K 1.3-1.5", "Th 2.4-2.8", "O 5.9-6.4")):
        s = (E >= WINDOWS[w][0]) & (E < WINDOWS[w][1])
        ok = (b["high1"][1] > 20) & (b["high2"][1] > 20) & (b["low"][1] > 20)
        r21 = b["high2"][0][ok][:, s].sum(1) / b["high1"][0][ok][:, s].sum(1)
        rl1 = b["low"][0][ok][:, s].sum(1) / b["high1"][0][ok][:, s].sum(1)
        ax.plot(lat[ok], r21, ".", ms=2, color=PCOL["high2"], label="high2 / high1")
        ax.plot(lat[ok], rl1 / np.median(rl1), ".", ms=2, color=PCOL["low"],
                label="low / high1 (/ median)")
        la = np.linspace(-88, 88, 200)
        em = np.array([E[s].mean()])
        f1 = R.log_response("high1", la, em)[:, 0]
        f2 = R.log_response("high2", la, em)[:, 0]
        fl = R.log_response("low", la, em)[:, 0]
        ax.plot(la, np.exp(f2 - f1), "k-", lw=1.2, label="fit: r2/r1 (odd part)")
        ax.plot(la, np.exp(fl - f1), "k--", lw=1.2, label="fit: r_low/r1")
        ax.set_ylim(0.85, 1.15)
        ax.set_xlabel("pixel latitude (deg)")
        ax.set_title(w, fontsize=9)
        ax.legend(fontsize=7, markerscale=4)
    ax = axes[1, 0]
    for p in PERIODS:
        for la, ls in ((75, "-"), (-75, "--")):
            ax.plot(R.band_centers, np.exp(R.log_response(p, [la], R.band_centers)[0]),
                    ls, color=PCOL[p], label=f"{p} lat {la:+d}")
    ax.axhline(1, color="0.6", lw=0.6)
    ax.set_xlabel("E (MeV)")
    ax.set_ylabel("r (odd part)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Response at 75 deg N and S, by energy band", fontsize=9)
    rates = {p: read_level1_rates(p) for p in PERIODS}
    for ax, el, (lo, hi) in ((axes[1, 1], "thorium", (2.4, 2.8)),
                             (axes[1, 2], "potassium", (1.3, 1.5))):
        x = np.sin(np.radians(lat))
        for p in PERIODS:
            w, _ = level1(p).window_rate(lo, hi)
            thk = np.asarray(rates[p][el].meta.get("raw", rates[p][el].values)).ravel()
            ok = np.isfinite(thk / w) & (level1(p).n_spectra > 20)
            c = np.polyfit(x[ok], thk[ok] / w[ok], 6)
            la = np.linspace(-88, 88, 200)
            team = np.polyval(c, np.sin(np.radians(la)))
            team_odd = np.sqrt(team / team[::-1])        # odd part of ln
            ours = R.correction(p, la, [(lo + hi) / 2])[:, 0]
            ax.plot(la, team_odd, "-", color=PCOL[p], label=f"team {p}")
            ax.plot(la, ours, "--", color=PCOL[p], label=f"ours {p}")
        ax.axhline(1, color="0.6", lw=0.6)
        ax.set_xlabel("latitude (deg)")
        ax.set_ylabel("correction factor (odd part)")
        ax.set_title(f"{el.title()} window: team's latitude polynomial vs our flip "
                     "fit", fontsize=9)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("A06  Orientation: the RDR is not corrected for it. The spin flip "
                 "reverses a north-south asymmetry; we measure it from the flip")
    save(fig, "A06_orientation")


# ── A07 maps before/after ───────────────────────────────────────────────────
def fig_maps():
    if "R" not in _cache:
        _cache["R"] = fit_orientation(mission(), level1("high1").bounds, E)
    R = _cache["R"]
    b = binned()
    tab = PixelTable(level1("high1").bounds)
    lat = tab.bounds[:, :2].mean(1)
    s = (E >= 2.4) & (E < 2.8)
    th = {p: b[p][0][:, s].sum(1) for p in PERIODS}
    corr = {p: th[p] * R.correction(p, lat, [2.6])[:, 0] for p in PERIODS}
    fig, axes = plt.subplots(2, 3, figsize=(15, 6))
    ok = (b["high1"][1] > 20) & (b["high2"][1] > 20)
    for row, (d, lab) in enumerate(((th, "as archived"), (corr, "orientation-corrected"))):
        plot_map(tab.as_map(np.where(b["high1"][1] > 20, d["high1"], np.nan),
                            f"high1 Th window, {lab}", "counts/32 s"),
                 ax=axes[row, 0], cmap="inferno")
        diff = np.where(ok, 100 * (d["high2"] / d["high1"] - 1), np.nan)
        plot_map(tab.as_map(diff, f"high2 / high1 - 1, {lab}", "%"),
                 ax=axes[row, 1], cmap="RdBu_r", vmin=-10, vmax=10)
        okl = (b["low"][1] > 20) & ok
        rl = d["low"] / d["high1"]
        diff = np.where(okl, 100 * (rl / np.nanmedian(rl[okl]) - 1), np.nan)
        plot_map(tab.as_map(diff, f"low / high1 (/ median) - 1, {lab}", "%"),
                 ax=axes[row, 2], cmap="RdBu_r", vmin=-10, vmax=10)
    fig.suptitle("A07  Th window (2.4-2.8 MeV) by period: the north-south gradient "
                 "between periods disappears once orientation is corrected")
    save(fig, "A07_orientation_maps")


# ── A08 high1 vs high2 after correction ─────────────────────────────────────
def fig_consistency():
    from wara.planetary.lp_reduce import reduce_pixels
    if "R" not in _cache:
        _cache["R"] = fit_orientation(mission(), level1("high1").bounds, E)
    m, b = mission(), level1("high1").bounds
    red = {(lab, p): reduce_pixels(m, b, E, o, (p,))
           for lab, o in (("as archived", None), ("corrected", _cache["R"]))
           for p in ("high1", "high2")}
    wins = ("K 1.3-1.5", "Th 2.4-2.8", "O 5.9-6.4", "7-8.5")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    zmap = None
    for j, lab in enumerate(("as archived", "corrected")):
        ax = axes[j, 0]
        for w in wins:
            a, ea = red[(lab, "high1")].window(*WINDOWS[w])
            c, ec = red[(lab, "high2")].window(*WINDOWS[w])
            g = (red[(lab, "high1")].n > 20) & (red[(lab, "high2")].n > 20)
            z = np.full(len(a), np.nan)
            z[g] = (c[g] - a[g] * np.median(c[g] / a[g])) / np.hypot(ea[g], ec[g])
            ax.hist(z[g], bins=np.linspace(-30, 30, 121) if j == 0
                    else np.linspace(-6, 6, 61), histtype="step",
                    label=f"{w}: sd {np.nanstd(z):.2f}")
            if w == "Th 2.4-2.8":
                zmap = z
                lat = red[(lab, "high1")].lat
                axes[j, 1].plot(lat[g], z[g], ".", ms=2)
                axes[j, 1].set_xlabel("pixel latitude (deg)")
                axes[j, 1].set_ylabel("z, Th window")
                axes[j, 1].set_title(f"Th window z vs latitude, {lab}", fontsize=9)
        xx = np.linspace(-6, 6, 200)
        if j == 1:
            ax.plot(xx, 1790 * 0.2 * np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), "k:",
                    label="N(0,1)")
        ax.set_xlabel("(high2 - k high1) / combined error")
        ax.set_title(f"per-pixel z, {lab}", fontsize=9)
        ax.legend(fontsize=7)
        plot_map(PixelTable(b).as_map(zmap, f"Th window z, {lab}", "sigma"),
                 ax=axes[j, 2], cmap="RdBu_r", vmin=-5 if j else -20,
                 vmax=5 if j else 20)
    fig.suptitle("A08  Acceptance: high1 and high2 are independent measurements of "
                 "the same surface. Before correction they differ by 6-10 sigma "
                 "per pixel; after, 1.3-1.8")
    save(fig, "A08_period_consistency")


# ── A09 ground tracks in 3D ─────────────────────────────────────────────────
def fig_tracks3d():
    from wara.planetary import lola_map
    from wara.planetary.lp_special import read_special
    from wara.planetary.render3d import orbit_polydata, render_globe
    out = OUT / "3d"
    out.mkdir(exist_ok=True)
    m = mission()
    th = read_special("thoriumhigh")
    dem = lola_map(16)
    for name, t0, kind, cmap, clim, view in (
            ("tracks_high_gcr", 100.0, "gcr", "viridis", None, (-30, 20)),
            ("tracks_low_altitude", 400.0, "altitude", "plasma", (15, 60), (-30, 20))):
        sel = (m.t >= t0) & (m.t < t0 + 0.75)
        idx = np.flatnonzero(sel)
        if kind == "gcr":
            v = m.window(E, 5.9, 6.4, mask=sel)
            v = np.convolve(v, np.ones(15) / 15, mode="same")
            title, stitle = "GCR monitor (6.13 MeV window, 8-min mean)", "counts/32 s"
            clim = tuple(np.percentile(v, (2, 98)))
        else:
            v = m.alt[idx]
            title, stitle = "spacecraft altitude", "km"

        def extra(pl, idx=idx, v=v, cmap=cmap, clim=clim, stitle=stitle):
            poly = orbit_polydata(m.lon[idx], m.lat[idx], m.alt[idx], v, t=m.t[idx],
                                  lift=3.0)
            pl.add_mesh(poly, scalars="value", cmap=cmap, clim=clim, line_width=9,
                        render_lines_as_tubes=True,
                        scalar_bar_args={"title": stitle, "color": "white",
                                         "position_x": 0.2, "position_y": 0.04,
                                         "width": 0.6, "title_font_size": 26,
                                         "label_font_size": 20})

        render_globe(th, dem, exaggeration=8, cmap="gray", clim=(0, 10), view=view,
                     filename=out / f"{name}.png", show_scalar_bar=False, extra=extra,
                     title=f"LP orbits t={t0:.0f}-{t0 + 0.75:.2f} d, {title} "
                     "(altitude x3) over LP Th", distance=5.2 * 1737.4)
        print("wrote", name)


ALL = {"coverage": fig_coverage, "gain": fig_gain, "gcr": fig_gcr,
       "altitude": fig_altitude, "level1": fig_level1,
       "orientation": fig_orientation, "maps": fig_maps,
       "consistency": fig_consistency,
       "tracks3d": fig_tracks3d}

if __name__ == "__main__":
    for key in sys.argv[1:] or ALL:
        ALL[key]()
