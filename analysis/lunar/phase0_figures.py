"""Phase 0 figures: every dataset as it arrives, and the first cross-checks.

    python analysis/lunar/phase0_figures.py            # all
    python analysis/lunar/phase0_figures.py mag kaguya # some

Writes PNG (200 dpi) + PDF to docs/lunar-maps/figures/phase0/. Each figure
is described in docs/lunar-maps/notes.md under the phase-0 entry.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary import abundance
from wara.planetary.kaguya import KAGUYA_PRODUCTS, read_kaguya
from wara.planetary.lp_mag import read_lp_mag_vector
from wara.planetary.lp_special import LP_SPECIAL, read_fast_spectra, read_special
from wara.planetary.lunarmap import LunarMap
from wara.planetary.mapplot import gallery, plot_map, scatter_compare

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phase0"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def level5(element, deg=2):
    t = abundance.read_abundance(deg)
    scale = 1.0 if element in ("Th", "K", "U") else 100.0   # wt fraction -> wt%
    return LunarMap.from_pixels(t["lat_s"], t["lat_n"], t["lon_w"], t["lon_e"],
                                t[element] * scale, name=f"{element} (Level 5)",
                                unit="ppm" if scale == 1 else "wt%",
                                footprint_km=150.0,
                                citation="Prettyman et al. (2006)")


CMAP = {"Th": "inferno", "K": "inferno", "U": "inferno", "Fe": "cividis",
        "FeO": "cividis", "Ti": "magma", "H": "Blues", "Sm": "inferno"}


def fig_special():
    neutron = [read_special(s) for s in ("therms", "epis", "fast")]
    save(gallery(neutron, ncols=3, cmaps=["viridis", "viridis", "viridis"],
                 suptitle="LP neutron spectrometer counting rates (special products, 2 deg)"),
         "01_lp_neutron_rates")
    five = [read_special(s) for s in LP_SPECIAL if s.endswith("5d")]
    save(gallery(five, ncols=4, cmaps="viridis",
                 suptitle="LP-GRS 5-degree abundances (Prettyman et al. 2002)"),
         "02_lp_5deg_abundances")
    two = [read_special(s) for s in ("samarium2d", "titanium2d", "potassium2d",
                                     "thoriumhigh", "thoriumlow", "hydrogenlow")]
    save(gallery(two, ncols=3, cmaps=["inferno", "magma", "inferno", "inferno",
                                      "inferno", "Blues"],
                 suptitle="LP 2-degree products"), "03_lp_2deg_products")
    hd = [read_special(s) for s in ("thoriumhd", "ironhd", "hydrogenhd")]
    save(gallery(hd, ncols=1, cmaps=["inferno", "cividis", "Blues"],
                 figsize=(10, 13), landmarks=True,
                 suptitle="LP half-degree maps (Lawrence et al. 2002; Feldman et al. 2001)"),
         "04_lp_halfdeg_maps")
    # Hydrogen belongs at the poles.
    h = read_special("hydrogenhd")
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"},
                             figsize=(11, 5))
    for ax, pole in zip(axes, ("north", "south")):
        plot_map(h, ax=ax, projection=pole, cmap="Blues", cap_lat=70,
                 title=f"H, {pole} pole (0.5 deg)")
    save(fig, "05_lp_hydrogen_poles")
    alphas = [read_special(s) for s in ("radon222", "polonium210")]
    save(gallery(alphas, ncols=2, cmaps="PuOr_r", symmetric=True,
                 suptitle="LP alpha-particle spectrometer: Rn-222 and Po-210"),
         "06_lp_alphas")


def fig_fast_spectra():
    maps, e = read_fast_spectra()
    sel = [0, 3, 7, 11, 15]
    save(gallery([maps[k] for k in sel], ncols=3, cmaps="viridis",
                 suptitle="LP fast-neutron spectra: five of sixteen channels"),
         "07_fast_spectra_maps")
    regions = {"Farside highlands": ((0, 40), (150, 180)),
               "Mare Tranquillitatis": ((0, 15), (20, 40)),
               "Imbrium (KREEP)": ((20, 40), (-40, -10)),
               "South Pole-Aitken": ((-60, -40), (-180, -150))}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ref = None
    for name, (lat, lon) in regions.items():
        y = np.array([m.mean(m.region_mask(lat, lon)) for m in maps])
        ref = y if ref is None else ref
        a1.semilogy(e, y, "o-", ms=3, label=name)
        a2.plot(e, y / ref, "o-", ms=3, label=name)
    a1.set(xlabel="Channel midpoint (MeV)", ylabel="counts / 32 s",
           title="Fast-neutron spectrum by region")
    a2.set(xlabel="Channel midpoint (MeV)", ylabel="ratio to farside highlands",
           title="Mare and KREEP are harder (higher mean atomic mass)")
    a1.legend(fontsize=8)
    save(fig, "08_fast_spectra_regions")


def fig_kaguya():
    nuc = [read_kaguya(k) for k in KAGUYA_PRODUCTS if k.startswith("nuclide")]
    save(gallery(nuc, ncols=2, cmaps=["inferno", "inferno", "inferno", "viridis"],
                 suptitle="Kaguya GRS nuclide maps (1 deg, DARTS v1.0)"),
         "10_kaguya_nuclide_maps")
    inten = [read_kaguya(k) for k in KAGUYA_PRODUCTS if k.startswith("intensity")]
    save(gallery(inten, ncols=4, cmaps="viridis",
                 suptitle="Kaguya GRS line count rates (no background correction)"),
         "11_kaguya_line_rates")
    # The offset sign, settled by the data.
    lp_th = read_special("thoriumhigh")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, sign in zip(axes, (-1, 1)):
        c = lp_th.compare(read_kaguya("nuclide_Th", offset_sign=sign))
        scatter_compare(c, ax=ax, xlabel="LP Th, 2 deg high altitude (ppm)",
                        ylabel="Kaguya Th (ppm)",
                        title=f"Kaguya value = stored x scale {'-' if sign < 0 else '+'} offset")
    save(fig, "12_kaguya_offset_sign")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (lp, kg, lab) in zip(axes, (
            ("thoriumhigh", "nuclide_Th", "Th (ppm)"),
            ("potassium2d", "nuclide_K", "K (ppm)"),
            ("uranium5d", "nuclide_U", "U (ppm)"))):
        c = read_special(lp).compare(read_kaguya(kg))
        scatter_compare(c, ax=ax, xlabel=f"Lunar Prospector {lab}",
                        ylabel=f"Kaguya {lab}", title=f"{lab}: LP vs Kaguya")
    save(fig, "13_lp_vs_kaguya_scatter")
    # Difference map on a common 2-degree grid, Kaguya smoothed to LP's look.
    lp = read_special("thoriumhigh").to_raster(2.0)
    kg = read_kaguya("nuclide_Th").to_raster(2.0)
    diff = LunarMap.from_raster(kg.values - lp.values, name="Kaguya - LP Th",
                                unit="ppm")
    fig, axes = plt.subplots(3, 1, figsize=(8, 11))
    plot_map(lp, ax=axes[0], cmap="inferno", vmin=0, vmax=10, title="LP Th (2 deg)")
    plot_map(kg, ax=axes[1], cmap="inferno", vmin=0, vmax=10,
             title="Kaguya Th (1 deg, averaged to 2 deg)")
    plot_map(diff, ax=axes[2], cmap="RdBu_r", symmetric=True,
             title="Kaguya - LP: largest where Th is highest (Procellarum)")
    save(fig, "14_lp_kaguya_th_difference")


def fig_level5_vs_special():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    pairs = (("thoriumhigh", "Th", "Th (ppm)"), ("titanium2d", "TiO2", "Ti"),
             ("ironhd", "FeO", "FeO (wt%)"))
    for ax, (sp, el, lab) in zip(axes, pairs):
        a = read_special(sp)
        b = level5(el)
        if el == "TiO2":   # special Ti is elemental wt%, Level 5 is TiO2
            b.values = b.values * 47.867 / 79.866
            lab = "Ti (wt%)"
        c = b.compare(a)
        scatter_compare(c, ax=ax, xlabel=f"Level 5, Prettyman 2006: {lab}",
                        ylabel=f"special product {sp}: {lab}",
                        title=f"{lab}: the two LP reductions")
    save(fig, "15_level5_vs_special")


def fig_mag():
    v = read_lp_mag_vector()
    tot = v["total"]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    plot_map(tot, ax=ax, cmap="magma", vmin=0, vmax=6, landmarks=True,
             title="Lunar Prospector magnetometer: |B| at 37 km (0.25 deg)")
    save(fig, "20_lp_mag_total")
    save(gallery([v["east"], v["north"], v["radial"]], ncols=3, cmaps="RdBu_r",
                 symmetric=True, suptitle="Crustal field components at 37 km (ENR)"),
         "21_lp_mag_components")
    counts = LunarMap.from_raster(np.log10(1 + tot.meta["counts"]),
                                  name="log10(1 + samples per bin)", unit="")
    fig, ax = plt.subplots(figsize=(11, 5.6))
    plot_map(counts, ax=ax, cmap="viridis",
             title="Magnetometer coverage: samples per 0.25 deg bin")
    save(fig, "22_lp_mag_counts")
    fig = plt.figure(figsize=(12, 5.4))
    ax1 = fig.add_subplot(1, 2, 1, projection="mollweide")
    plot_map(tot, ax=ax1, projection="mollweide", cmap="magma", vmin=0, vmax=6,
             title="|B| (Mollweide)")
    th = read_special("thoriumhd")
    ax2 = fig.add_subplot(1, 2, 2, projection="mollweide")
    plot_map(th, ax=ax2, projection="mollweide", cmap="inferno", vmin=0, vmax=10,
             title="Th, 0.5 deg (Mollweide)")
    save(fig, "23_mag_vs_thorium_mollweide")
    # Reiner Gamma and the SPA anomalies, close up.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, lon, lat) in zip(axes, (("Reiner Gamma", (-75, -45), (-5, 20)),
                                           ("Northern SPA rim", (140, 200), (-50, -10)))):
        plot_map(tot, ax=ax, cmap="magma", vmin=0, vmax=8, title=f"|B|: {name}")
        ax.set_xlim(*lon) if lon[1] <= 180 else ax.set_xlim(lon[0], 180)
        ax.set_ylim(*lat)
    save(fig, "24_mag_closeups")


def fig_level1():
    from wara.planetary.lp_level1 import read_level1_rates, read_level1_spectra
    periods = ("high1", "high2", "low")
    spec = {p: read_level1_spectra(p) for p in periods}
    rates = {p: read_level1_rates(p) for p in periods}

    # 40: our window sums against the team's rates, all three periods.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for col, p in enumerate(periods):
        for row, (key, lo, hi) in enumerate((("thorium", 2.4, 2.8),
                                             ("potassium", 1.3, 1.5))):
            ours, _ = spec[p].window_rate(lo, hi)
            team = rates[p][key].values
            ax = axes[row, col]
            ok = np.isfinite(team) & (spec[p].n_spectra > 0)
            ax.plot(team[ok], ours[ok], ".", ms=2, alpha=0.5)
            lim = [np.nanmin(team[ok]), np.nanmax(team[ok])]
            ax.plot(lim, lim, "k-", lw=0.7)
            med = np.nanmedian(ours[ok] / team[ok])
            ax.set_title(f"{key.title()} {lo}-{hi} MeV, {p}: median ratio {med:.3f}")
            ax.set_xlabel("Team rate (thk file), counts/32 s")
            ax.set_ylabel("Our window sum of binned spectra")
    fig.suptitle("LP-GRS Level 1: summing the binned accepted spectra over the "
                 "team's windows reproduces their rates\n(the scatter is the "
                 "team's latitude correction, which the binned spectra do not carry)")
    fig.tight_layout()
    save(fig, "40_level1_window_vs_team")

    # 41: the window rate maps from our sums (high1, then low altitude).
    maps = []
    for p in ("high1", "low"):
        th, sth = spec[p].window_rate(2.4, 2.8)
        k, sk = spec[p].window_rate(1.3, 1.5)
        maps += [spec[p].as_map(th, f"Th window 2.4-2.8 MeV ({p})", sigma=sth),
                 spec[p].as_map(k, f"K window 1.3-1.5 MeV ({p})", sigma=sk)]
    save(gallery(maps, ncols=2, cmaps="inferno",
                 suptitle="Window counting rates from the Level-1 binned spectra"),
         "41_level1_window_maps")

    # 42: mean spectra of three terranes, accepted vs rejected.
    s = spec["high1"]
    regions = {"Procellarum KREEP (Imbrium)": ((-30, 0), (20, 45)),
               "Feldspathic highlands (farside)": ((150, 180), (-10, 20)),
               "Mare Tranquillitatis": ((20, 40), (0, 15))}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    e = s.energy
    body = e < 9.0                      # the last channel is the overflow bin
    lon_c = 0.5 * (s.bounds[:, 2] + s.bounds[:, 3])
    lat_c = 0.5 * (s.bounds[:, 0] + s.bounds[:, 1])
    for (name, (lon, lat)), c in zip(regions.items(), ("C3", "C0", "C2")):
        sel = ((lon_c > lon[0]) & (lon_c < lon[1]) & (lat_c > lat[0])
               & (lat_c < lat[1]) & (s.n_spectra > 0))
        w = s.n_spectra[sel][:, None]
        acc = (s.despiked("accepted")[sel] * w).sum(0) / w.sum()
        rej = (s.despiked("rejected")[sel] * w).sum(0) / w.sum()
        a1.semilogy(e[body], acc[body], c, lw=0.8, label=f"{name} ({sel.sum()} px)")
        a1.semilogy(e[body], rej[body], c, lw=0.5, ls=":")
        a2.plot(e, acc, c, lw=0.9)
    lines = ((0.511, "511 keV"), (1.46, "K 1.46"), (2.61, "Th 2.61"),
             (4.44, "C 4.44"), (6.13, "O 6.13"), (7.63, "Fe 7.63"))
    for ax, (x0, x1) in ((a1, (0, 9.0)), (a2, (1.0, 3.2))):
        for en, lab in lines:
            if x0 < en < x1:
                ax.axvline(en, color="0.6", lw=0.5)
                ax.text(en, 0.97, lab, rotation=90, va="top", ha="right",
                        fontsize=8, transform=ax.get_xaxis_transform())
    for lo, hi, c in ((1.3, 1.5, "0.85"), (2.4, 2.8, "0.85")):
        a2.axvspan(lo, hi, color=c, alpha=0.5, lw=0)
    a1.set(xlabel="Energy (MeV)", ylabel="Counts / 32 s / channel", xlim=(0, 9),
           title="LP-GRS high1: accepted (solid) and rejected (dotted), despiked")
    a1.legend(fontsize=8, loc="lower left")
    a2.set(xlabel="Energy (MeV)", ylabel="Counts / 32 s / channel",
           xlim=(1.0, 3.2), title="1-3.2 MeV, team windows shaded")
    band = (e > 1) & (e < 3.2)
    ymax = max(np.asarray(line.get_ydata())[band].max() for line in a2.lines
               if len(line.get_ydata()) == len(e))
    a2.set_ylim(0, 1.1 * ymax)
    fig.tight_layout()
    save(fig, "42_level1_terrane_spectra")
    fig_level1_spikes(s)


def fig_level1_spikes(s, pixel=850):
    """Why fig. 42 showed 1-2 channel lines at 7.04 and 7.79 MeV."""
    from wara.planetary.datadir import data_root
    from wara.planetary.lp import read_grs_day

    e = s.energy
    b = s.bounds[pixel]
    lon_c = 0.5 * (s.bounds[:, 2] + s.bounds[:, 3])
    lat_c = 0.5 * (s.bounds[:, 0] + s.bounds[:, 1])
    near = np.flatnonzero((abs(lat_c - lat_c[pixel]) <= 5) & (abs(lon_c - lon_c[pixel]) <= 6)
                          & (np.arange(len(lat_c)) != pixel) & (s.n_spectra > 0))
    ratio = s.accepted_sigma[pixel] / np.sqrt(np.maximum(s.accepted[pixel], 0.05))
    mask = s.spike_mask()[pixel]

    rdr = []
    for x in sorted(data_root("lp_grs_rdr", create=False).glob("1998_*_grs.xml")):
        if not 16 <= int(x.stem[5:8]) <= 278:
            continue
        d = read_grs_day(x)
        m = ((d.latitude >= b[0]) & (d.latitude < b[1]) & (d.longitude >= b[2])
             & (d.longitude < b[3]))
        rdr.extend(d.spectra[m])
    rdr = np.asarray(rdr, float)

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    a = axes[0]
    a.semilogy(e, s.accepted[pixel], "C3", lw=0.9,
               label=f"Level 1, pixel {pixel} ({lat_c[pixel]:+.1f}, {lon_c[pixel]:.1f} E), "
                     f"{s.n_spectra[pixel]} spectra")
    a.semilogy(e, s.accepted[near].mean(0), "k", lw=0.7,
               label=f"mean of its {len(near)} neighbouring pixels")
    a.semilogy(e[mask], s.accepted[pixel][mask], "o", mfc="none", mec="C3", ms=8,
               label="flagged by spike_mask")
    a.set(ylabel="Counts / 32 s / channel",
          title="A 1-2 channel 'line' cannot be a gamma ray: BGO spreads 7 MeV over ~15 channels")
    a.legend(fontsize=8)
    a = axes[1]
    a.semilogy(e, ratio, "C3", lw=0.8)
    a.semilogy(e, s.accepted_sigma[near].mean(0)
               / np.sqrt(np.maximum(s.accepted[near].mean(0), 0.05)), "k", lw=0.7)
    a.axhline(20, color="C1", ls="--", lw=0.8)
    a.text(0.4, 25, "spike threshold (Poisson ~ 1)", color="C1", fontsize=8)
    a.set(ylabel="sigma / sqrt(mean)",
          title="The archive's sigma is the spread of the 32-s spectra: one corrupt "
                "spectrum of ~4,000-20,000 counts lifts it 60-140x")
    a = axes[2]
    a.semilogy(e, rdr.max(0), "C0", lw=0.8, label=f"max over the {len(rdr)} RDR spectra")
    a.semilogy(e, np.median(rdr, 0), "C0", lw=0.5, ls=":", label="median RDR spectrum")
    a.set(xlabel="Energy (MeV; RDR channels on the Level-1 scale)",
          ylabel="Counts / 32 s / channel",
          title="The RDR records of the same pixel are clean: the spike is in the "
                "Level-1 binning, not in the measurements")
    a.legend(fontsize=8)
    a.set_xlim(0.3, 9.0)
    fig.tight_layout()
    save(fig, "43_level1_spike_diagnosis")


def fig_level1_overflow():
    """Why Level-1 low-altitude spectra show excess spread at 7-9 MeV."""
    from wara.planetary.datadir import data_root
    from wara.planetary.lp_level1 import read_level1_spectra

    H, L = read_level1_spectra("high1"), read_level1_spectra("low")
    e = H.energy

    def mean(s):
        return (s.accepted * s.n_spectra[:, None]).sum(0) / s.n_spectra.sum()

    h, lo = mean(H), mean(L)
    band = (e > 1) & (e < 6)
    norm = np.median(lo[band] / h[band])
    ratio = lambda s: s.accepted_sigma / np.sqrt(np.maximum(s.accepted, 0.05))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    a = axes[0, 0]
    a.semilogy(e, h, "C0", lw=0.8, label="high1 (100 km)")
    a.semilogy(e, lo, "C3", lw=0.8, label="low (15-60 km)")
    a.semilogy(e, norm * h, "C0", lw=0.6, ls=":",
               label=f"high1 x {norm:.3f} (matched on 1-6 MeV)")
    a.axvspan(8.6, 9.12, color="C3", alpha=0.12, lw=0)
    a.set(xlim=(6, 9.15), ylim=(0.5, 600), xlabel="Energy (MeV)",
          ylabel="Mean counts / 32 s / channel",
          title="Level 1, mean over the Moon: the low-period overflow bin (9.1 MeV)\n"
                "is short, and the 25 channels below it are inflated")
    a.legend(fontsize=8)
    a = axes[0, 1]
    a.plot(e, lo / (norm * h), "C3", lw=0.9)
    a.axhline(1, color="k", lw=0.5)
    a.axvline(8.6, color="C1", ls="--", lw=0.8)
    a.text(8.55, 6, "trusted below 8.6 MeV", color="C1", ha="right", fontsize=8)
    a.set(xlim=(5, 9.15), ylim=(0, 12), xlabel="Energy (MeV)",
          ylabel="low / (scaled high1)",
          title="Shape ratio: 1.06-1.09 up to 8.5 MeV, then 2.5-11x")
    a = axes[1, 0]
    a.semilogy(e, np.median(ratio(H), 0), "C0", lw=0.8, label="high1")
    a.semilogy(e, np.median(ratio(L), 0), "C3", lw=0.8, label="low")
    a.semilogy(e, np.percentile(ratio(L), 90, axis=0), "C3", lw=0.5, ls=":",
               label="low, 90th percentile of pixels")
    a.axhline(8, color="C1", ls="--", lw=0.8)
    a.set(xlim=(6, 9.15), xlabel="Energy (MeV)", ylabel="sigma / sqrt(mean)",
          title="Spread over Poisson: normal (0.74-0.84) until 8.6 MeV")
    a.legend(fontsize=8)

    # The RDR records of the same period are clean: per-pixel Level-1 / RDR.
    z = dict(np.load(data_root("lp_grs_rdr", create=False) / "record_table.npz"))
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from rdr_table import WINDOWS
    names = ["e03_1", "k", "th", "o6", "e7_9", "e8_9"]
    labels = ["0.3-1", "K 1.3-1.5", "Th 2.4-2.8", "O 5.9-6.4", "7-9", "8-9"]
    a = axes[1, 1]
    for k, (per, tm, c) in enumerate((("high1", (z["t"] >= 15) & (z["t"] < 278), "C0"),
                                      ("low", z["t"] >= 353, "C3"))):
        s = H if per == "high1" else L
        idx = s.as_map(np.zeros(len(s.n_spectra)), "i").index(z["lon"][tm], z["lat"][tm])
        ok = idx >= 0
        n = np.bincount(idx[ok], minlength=len(s.n_spectra))
        g = (n > 20) & (s.n_spectra > 20)
        vals = []
        for w in names:
            sel = (e >= WINDOWS[w][0]) & (e < WINDOWS[w][1])
            rdr = np.bincount(idx[ok], z[f"acc_{w}"][tm][ok], len(n)) / np.maximum(n, 1)
            vals.append(np.median(s.accepted[:, sel].sum(1)[g] / rdr[g]))
        a.bar(np.arange(len(names)) + (k - 0.5) * 0.38, vals, 0.38, color=c, label=per)
    a.set_xticks(range(len(names)), labels, fontsize=8)
    a.axhline(1, color="k", lw=0.5)
    a.set(ylabel="Level-1 / RDR, median over pixels", xlabel="Window (MeV)",
          title="The RDR records are clean: the excess is in the Level-1 product")
    a.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "44_level1_low_overflow_spill")


def fig_lola_and_field():
    from wara.planetary.lola import lola_map
    from wara.planetary.lp_mag import read_crustal_field
    from wara.planetary.lunarmap import KM_PER_DEG
    from wara.planetary.mapplot import hillshade

    dem = lola_map(4)
    dx = KM_PER_DEG * 0.25 * np.cos(np.radians(dem.lat_centers))[:, None]
    shade = hillshade(dem.values, dx, KM_PER_DEG * 0.25)
    fig, axes = plt.subplots(2, 1, figsize=(11, 11))
    plot_map(dem, ax=axes[0], cmap="terrain", title="LOLA elevation (4 ppd)",
             label="Elevation (km)")
    th = read_special("thoriumhd").to_raster(0.25)
    plot_map(th, ax=axes[1], cmap="inferno", vmin=0, vmax=10, shade=shade,
             shade_alpha=0.45, title="LP thorium over LOLA hillshade",
             label="Th (ppm)")
    save(fig, "50_lola_and_th_hillshade")

    comps = [read_crustal_field(c) for c in ("total", "radial", "east", "north")]
    fig = plt.figure(figsize=(13, 7.5))
    for k, (m, cm) in enumerate(zip(comps, ("magma", "RdBu_r", "RdBu_r", "RdBu_r"))):
        ax = fig.add_subplot(2, 2, k + 1)
        plot_map(m, ax=ax, cmap=cm, symmetric=k > 0,
                 vmin=0 if k == 0 else None, vmax=8 if k == 0 else None,
                 title=m.name)
    fig.suptitle("Crustal field at 30 km from LP + Kaguya (Hood et al. 2021): "
                 "98.9 % of 65S-65N covered, vs 30 % for LP alone")
    fig.tight_layout()
    save(fig, "25_crustal_field_components")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_map(comps[0], ax=ax, cmap="magma", vmin=0, vmax=8, shade=shade,
             shade_alpha=0.35, landmarks=True,
             title="|B| at 30 km over LOLA hillshade")
    save(fig, "26_crustal_field_hillshade")


def main(which):
    table = {"special": fig_special, "fast": fig_fast_spectra,
             "kaguya": fig_kaguya, "level5": fig_level5_vs_special,
             "mag": fig_mag, "level1": fig_level1,
             "overflow": fig_level1_overflow,
             "lola": fig_lola_and_field}
    for key in which or table:
        table[key]()


if __name__ == "__main__":
    main(sys.argv[1:])
