"""Phase D figures: temperature at depth, ice, the emulator, neutron inversions.

    python analysis/lunar/phaseD_figures.py              # all
    python analysis/lunar/phaseD_figures.py temperature  # some

D01-D03 read Diviner GCP (fetch_diviner.py) and the LP-NS high-orbit
products (fetched on first use); D04 onwards read phaseD_emulator_runs.py's
library from the data drive. Writes PNG (200 dpi) + PDF to
docs/lunar-maps/figures/phaseD/. Each figure is described in
docs/lunar-maps/notes.md under the phase-D entry.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np

from wara.planetary.mapplot import plot_map

OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "figures" / "phaseD"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.bbox": "tight"})
MOON_KM = 1737.4
#: Half width at half maximum of LP-NS's epithermal footprint at 100 km
#: (Maurice et al. 2004: FWHM ~150 km for the high-altitude phase).
NS_HWHM_KM = 75.0
_cache = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def maps():
    if "maps" not in _cache:
        from wara.planetary.diviner import subsurface_maps
        _cache["maps"] = subsurface_maps(download=False)
    return _cache["maps"]


def zonal(values):
    lat = np.linspace(-89.75, 89.75, values.shape[0])
    with np.errstate(invalid="ignore"):
        return lat, np.nanmean(values, axis=1)


def fig_temperature():
    """D01: what the thermal neutrons see -- the regolith below the diurnal skin."""
    m = maps()
    fig = plt.figure(figsize=(13, 8))
    plot_map(m["mean"], ax=fig.add_subplot(2, 2, 1), cmap="inferno", vmin=60, vmax=280,
             title="Diurnal-mean surface temperature (K)")
    plot_map(m["depth"], ax=fig.add_subplot(2, 2, 2), cmap="inferno", vmin=60, vmax=280,
             title="Temperature below the diurnal skin (K), Kirchhoff-conserved")
    plot_map(m["pumping"], ax=fig.add_subplot(2, 2, 3), cmap="viridis", vmin=0, vmax=50,
             title="Thermal pumping: depth minus surface mean (K)")
    ax = fig.add_subplot(2, 2, 4)
    for key, label in (("max", "surface maximum"), ("depth", "below the skin"),
                       ("mean", "surface mean"), ("min", "surface minimum")):
        lat, prof = zonal(m[key].values)
        ax.plot(lat, prof, label=label)
    ax.axhline(110, color="k", ls=":", lw=0.8)
    ax.text(-88, 113, "ice stable < 110 K", fontsize=8)
    ax.set(xlabel="Latitude (deg)", ylabel="Zonal mean T (K)", xlim=(-90, 90),
           title="Zonal means: the free-gas tmp each latitude needs")
    ax.legend(fontsize=8)
    fig.suptitle("Diviner GCP -> regolith temperature at the depth thermal neutrons live "
                 "(Hayne 2017 conductivity, chi = 2.7)")
    fig.tight_layout()
    save(fig, "D01_temperature_at_depth")


def fig_ice():
    """D02: where water ice can survive, at the surface and below it."""
    m = maps()
    fig = plt.figure(figsize=(12, 11))
    for k, proj in enumerate(("north", "south")):
        ax = fig.add_subplot(2, 2, k + 1, projection="polar")
        plot_map(m["ice_depth"], ax=ax, projection=proj, cmap="viridis_r", vmin=0, vmax=30, cap_lat=80,
                 title=f"Ice-stability depth (cm), {proj} pole")
        ax = fig.add_subplot(2, 2, k + 3, projection="polar")
        plot_map(m["cold_fraction"], ax=ax, projection=proj, cmap="Blues", vmin=0, vmax=0.3, cap_lat=80,
                 title=f"Cold-trap area fraction per 2 deg, {proj} pole")
    fig.suptitle("Water-ice stability from Diviner (110 K; diurnal cycle only)")
    fig.tight_layout()
    save(fig, "D02_ice_stability")


def epithermal_grid(bin_deg=2.0):
    """LP-NS high-orbit epithermal counts per 32 s, mean per *bin_deg* cell."""
    if "epi" not in _cache:
        from wara.planetary.ns import neutron_bins, read_ns
        grid, lon_e, lat_e = neutron_bins(read_ns("epithermal", "high", 32), bin_deg)
        n, _, _ = neutron_bins(read_ns("epithermal", "high", 32), bin_deg, "samples")
        _cache["epi"] = grid, n, lon_e, lat_e
    return _cache["epi"]


def footprint_cold(lat_c, lon_c, t_max, hwhm_km=NS_HWHM_KM, t_ice=110.0):
    """Cold-trap fraction seen through a Gaussian footprint centred on each
    (lat_c, lon_c): area-weighted over the 0.5 deg Diviner bins."""
    lat = np.radians(np.linspace(-89.75, 89.75, 360))
    lon = np.radians(np.linspace(-179.75, 179.75, 720))
    rows = np.flatnonzero(np.abs(np.degrees(lat)) > 55)
    la, lo = np.meshgrid(lat[rows], lon, indexing="ij")
    t = t_max[rows]
    good = np.isfinite(t)
    cold = (t < t_ice) & good
    area = np.cos(la) * good
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)[good]
    w_area, w_cold = area[good], cold[good] * area[good]
    sigma = hwhm_km / MOON_KM / np.sqrt(2 * np.log(2))
    out = np.full(len(lat_c), np.nan)
    c = np.radians(np.asarray(lat_c)), np.radians(np.asarray(lon_c))
    centre = np.stack([np.cos(c[0]) * np.cos(c[1]), np.cos(c[0]) * np.sin(c[1]), np.sin(c[0])], -1)
    for i, v in enumerate(centre):
        d2 = 2.0 * (1.0 - np.clip(xyz @ v, -1, 1))          # chord^2 ~ angle^2
        near = d2 < (4 * sigma) ** 2
        g = np.exp(-0.5 * d2[near] / sigma ** 2)
        out[i] = np.sum(g * w_cold[near]) / np.sum(g * w_area[near])
    return out


def h_test():
    """Epithermal counts against the footprint cold-trap fraction, poleward of
    70 deg, with each latitude ring's median removed from both."""
    if "htest" in _cache:
        return _cache["htest"]
    grid, n, lon_e, lat_e = epithermal_grid()
    lat_c, lon_c = 0.5 * (lat_e[1:] + lat_e[:-1]), 0.5 * (lon_e[1:] + lon_e[:-1])
    la, lo = np.meshgrid(lat_c, lon_c, indexing="ij")
    keep = (np.abs(la) > 70) & np.isfinite(grid) & (n >= 20)
    cold = footprint_cold(la[keep], lo[keep], maps()["max"].values)
    epi = grid[keep]
    lat = la[keep]
    r_epi, r_cold = np.empty_like(epi), np.empty_like(cold)
    for ring in np.unique(lat):
        s = lat == ring
        r_epi[s] = epi[s] / np.median(epi[s]) - 1.0
        r_cold[s] = cold[s] - np.median(cold[s])
    _cache["htest"] = {"lat": lat, "lon": lo[keep], "epi": epi, "cold": cold, "r_epi": r_epi,
                           "r_cold": r_cold, "n": n[keep]}
    return _cache["htest"]


def fig_htest():
    """D03: do the epithermal deficits sit where ice is stable?"""
    h = h_test()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    rng = np.random.default_rng(0)
    for ax, (name, pole) in zip(axes[:2], (("north", h["lat"] > 0), ("south", h["lat"] < 0))):
        x, y = 100 * h["r_cold"][pole], 100 * h["r_epi"][pole]
        ax.scatter(x, y, s=6, c=np.abs(h["lat"][pole]), cmap="viridis", vmin=70, vmax=90)
        slope, icpt = np.polyfit(x, y, 1)
        boots = []
        for _ in range(400):
            i = rng.integers(0, len(x), len(x))
            boots.append(np.polyfit(x[i], y[i], 1)[0])
        r = np.corrcoef(x, y)[0, 1]
        xs = np.linspace(x.min(), x.max(), 2)
        ax.plot(xs, slope * xs + icpt, "r")
        ax.set(xlabel="Cold-trap fraction in the footprint, minus ring median (%)",
               ylabel="Epithermal counts / ring median - 1 (%)",
               title=f"{name}: slope {slope:.2f} +- {np.std(boots):.2f} %/%, r = {r:.2f}")
        h[f"slope_{name}"] = (slope, float(np.std(boots)), r, int(pole.sum()))
    ax = axes[2]
    bins = np.array([0, 0.5, 1, 2, 4, 8, 16, 40]) / 100
    for name, pole, colour in (("north", h["lat"] > 0, "C0"), ("south", h["lat"] < 0, "C3")):
        idx = np.digitize(h["cold"][pole], bins) - 1
        mid, mean, err = [], [], []
        for k in range(len(bins) - 1):
            s = idx == k
            if s.sum() >= 5:
                mid.append(100 * np.mean(h["cold"][pole][s]))
                mean.append(100 * np.mean(h["r_epi"][pole][s]))
                err.append(100 * np.std(h["r_epi"][pole][s]) / np.sqrt(s.sum()))
        ax.errorbar(mid, mean, err, fmt="o-", color=colour, label=name)
    ax.set(xscale="log", xlabel="Cold-trap fraction in the footprint (%)",
           ylabel="Epithermal, relative to ring median (%)",
           title="Binned by cold-trap fraction (mean +- s.e.)")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend()
    fig.suptitle("LP epithermal neutrons (high orbit, 2 deg, |lat| > 70) against Diviner "
                 f"cold traps seen through a {2 * NS_HWHM_KM:.0f}-km footprint")
    fig.tight_layout()
    save(fig, "D03_epithermal_vs_cold_traps")
    for name in ("north", "south"):
        s, e, r, k = h[f"slope_{name}"]
        print(f"{name}: slope {s:.3f} +- {e:.3f} %/% (r = {r:.2f}, {k} cells)")


# --- the emulator (plan 1.3) -------------------------------------------------

RATES = ("thermal", "epithermal", "fast")
YIELDS = ("O other", "Si other", "Mg other", "Al other", "Ca other", "Fe other",
          "Fe capture", "Ti capture", "Si capture", "Ca capture", "H capture", "Gd capture",
          "Sm capture")
CONTINUA = ("bremsstrahlung", "annihilation")
#: Lunar rocks' Gd/Sm (chondrite-normalised REE pattern flat between them); the
#: emulator library was built with the same ratio.
GD_PER_SM = 1.25


def library():
    """The emulator library. Entries written before mcstudio's BoronPlastic
    applied its 0.4-5.4 us capture gate (no ``fast_gate`` in the npz) get it
    here: a constant factor, 0.75, on the fast rate."""
    if "lib" not in _cache:
        from mcstudio.planetary import BoronPlastic

        from wara.planetary.datadir import data_root
        from wara.planetary.lp_emulator import load_library
        entries, params, outputs = load_library(data_root("mcnp/phaseD/emulator"))
        gate = BoronPlastic("fast").gate_efficiency
        old = []
        for e in entries:
            with np.load(e["path"]) as z:
                old.append("fast_gate" not in z.files)
        outputs["fast"] = np.where(old, outputs["fast"] * gate, outputs["fast"])
        _cache["lib"] = entries, params, outputs
    return _cache["lib"]


def emulator():
    """The fit on the whole library, and each entry predicted from the others."""
    if "em" not in _cache:
        from wara.planetary.lp_emulator import Emulator
        _entries, params, outputs = library()
        names = [k for k in (*RATES, *YIELDS, *CONTINUA)
                 if k in outputs and np.all(np.isfinite(outputs[k])) and np.all(outputs[k] > 0)]
        out = {k: outputs[k] for k in names}
        _cache["em"] = Emulator.fit(params, out), Emulator.leave_one_out(params, out)
    return _cache["em"]


def fig_library():
    """D04: the library in transport-parameter space, and what MCNP made of it."""
    entries, params, outputs = library()
    sa = np.array([p["sigma_a"] for p in params]) * 1e3
    am = np.array([p["mean_mass"] for p in params])
    h = np.array([p["hydrogen"] for p in params])
    t = np.array([p["temperature"] for p in params])
    anchor = np.array([e["name"].startswith("anchor") for e in entries])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    ax = axes[0, 0]
    sc = ax.scatter(sa, am, c=np.log10(h), s=20 + (t - 80) / 2, cmap="viridis",
                    edgecolor=np.where(anchor, "r", "none"))
    for e, x, y in zip(entries, sa, am):
        if e["name"].startswith("anchor"):
            ax.annotate(e["name"].split(": ")[1], (x, y), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
    fig.colorbar(sc, ax=ax, label="log10 H (ppm)")
    ax.set(xlabel="Thermal absorption sigma_a (1e-3 cm2/g)", ylabel="<A> (scatter-weighted)",
           title=f"{len(entries)} compositions (marker size = temperature; red = anchors)")
    rate = lambda k: 32 * outputs[k]
    ax = axes[0, 1]
    sc = ax.scatter(sa, rate("thermal"), c=np.log10(h), cmap="viridis")
    ax.set(xscale="log", yscale="log", xlabel="sigma_a (1e-3 cm2/g)",
           ylabel="Thermal (Sn - Cd), counts/32 s", title="Thermal neutrons: absorbers")
    fig.colorbar(sc, ax=ax, label="log10 H (ppm)")
    ax = axes[1, 0]
    sc = ax.scatter(h, rate("epithermal"), c=sa, cmap="magma")
    ax.set(xscale="log", xlabel="H (ppm)", ylabel="Epithermal (Cd), counts/32 s",
           title="Epithermal neutrons: hydrogen")
    fig.colorbar(sc, ax=ax, label="sigma_a (1e-3 cm2/g)")
    ax = axes[1, 1]
    sc = ax.scatter(am, rate("fast"), c=np.log10(h), cmap="viridis")
    ax.set(xlabel="<A>", ylabel="Fast (borated plastic), counts/32 s",
           title="Fast neutrons: mean atomic mass")
    fig.colorbar(sc, ax=ax, label="log10 H (ppm)")
    fig.suptitle("The emulator library: MCNP cascade (1e5 GCR, LP modulation), LP-NS at 100 km")
    fig.tight_layout()
    save(fig, "D04_emulator_library")


def fig_loo():
    """D05: leave-one-out -- each composition predicted from the other 35."""
    from wara.planetary.lp_emulator import FEATURE_NAMES
    em, loo = emulator()
    names = list(em.names)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for i, k in enumerate(names):
        e = 100 * loo[k]
        ax.scatter(np.full(len(e), i) + np.random.default_rng(i).uniform(-0.2, 0.2, len(e)),
                   e, s=8, color="C0" if k in RATES else "C1" if k in YIELDS else "C2")
        rms = np.sqrt(np.mean(e ** 2))
        ax.text(i, 9.3, f"{rms:.1f}", ha="center", fontsize=7, rotation=90)
    ax.axhspan(-2, 2, color="0.85", zorder=0)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set(ylabel="Left-out prediction / MCNP - 1 (%)", ylim=(-10, 10),
           title="Leave-one-out (rms % above each column; grey = the plan's 2 %)")
    ax = axes[1]
    im = ax.imshow(em.coef[1:].T, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xticks(range(len(FEATURE_NAMES) - 1), FEATURE_NAMES[1:], rotation=30, ha="right")
    for i in range(len(names)):
        for j in range(len(FEATURE_NAMES) - 1):
            ax.text(j, i, f"{em.coef[j + 1, i]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="coefficient of ln y")
    ax.set_title("What each output depends on")
    fig.tight_layout()
    save(fig, "D05_emulator_loo")
    for k in names:
        print(f"{k:18s} LOO rms {100 * np.sqrt(np.mean(loo[k] ** 2)):5.2f} %  "
              f"max {100 * np.max(np.abs(loo[k])):5.2f} %  fit rms {100 * em.rms[names.index(k)]:.2f} %")


# --- neutron inversions (plan 1.5) -----------------------------------------------


def pixels():
    """Prettyman's 2-deg pixels: the composition without Sm, Gd and H, the
    LP-NS corrected rates, and the Diviner temperature at depth."""
    if "pix" in _cache:
        return _cache["pix"]
    from wara.planetary import abundance
    from wara.planetary.lp_emulator import element_weights, transport_parameters
    from wara.planetary.lp_special import read_special as special_map
    t = abundance.read_abundance(2)
    lat = 0.5 * (t["lat_s"] + t["lat_n"])
    lon = 0.5 * (t["lon_w"] + t["lon_e"])
    lon = np.where(lon >= 180, lon - 360, lon)
    base = {"sigma_a": [], "mean_mass": []}
    for i in range(len(lat)):
        ox = {k: 100 * float(t[k][i]) for k in ("SiO2", "TiO2", "Al2O3", "FeO", "MgO", "CaO")}
        ox = {k: max(v, 0.0) for k, v in ox.items()}
        ox.update({"Na2O": 0.45, "Cr2O3": 0.25, "MnO": ox["FeO"] / 71.0})
        ppm = {"K": max(float(t["K"][i]), 0.0), "Th": max(float(t["Th"][i]), 0.0),
               "U": max(float(t["U"][i]), 0.0)}
        w = element_weights({"oxides": ox, "ppm": ppm})
        p = transport_parameters(w)
        base["sigma_a"].append(p["sigma_a"])
        base["mean_mass"].append(p["mean_mass"])
    rates = {k: special_map(stem).sample(lon, lat)
             for k, stem in (("thermal", "therms"), ("epithermal", "epis"), ("fast", "fast"))}
    out = dict(lat=lat, lon=lon, th=np.asarray(t["Th"], float), feo=100 * np.asarray(t["FeO"]),
               am_l5=np.asarray(t["am"], float), base={k: np.array(v) for k, v in base.items()},
               T=maps()["depth"].sample(lon, lat), **rates,
               sm_elphic=special_map("samarium2d").sample(lon, lat),
               h_feldman=special_map("hydrogenlow").sample(lon, lat))
    _cache["pix"] = out
    return out


def calibrate(em, px, temperature):
    """Model/measured scale per neutron band, on reference pixels whose
    unknowns are assumed: Sm = 2.7 Th (the Apollo 16 soil's ratio; Gd = 1.25
    Sm) and H = 50 ppm (solar-wind level), at |lat| < 50. The thermal band
    is calibrated on the feldspathic pixels (Th < 1.5 ppm) where Sm matters
    least; the epithermal and fast on all of them."""
    from wara.planetary.lp_emulator import absorption_per_ppm
    k = absorption_per_ppm("Sm") + GD_PER_SM * absorption_per_ppm("Gd")
    sm = 2.7 * np.clip(px["th"], 0, None)
    sa = px["base"]["sigma_a"] + k * sm
    params = {"sigma_a": sa, "mean_mass": px["base"]["mean_mass"],
              "hydrogen": np.full(len(sm), 50.0), "temperature": temperature,
              "ree_share": k * sm / sa}
    model = em.predict(params)
    ref = (np.abs(px["lat"]) < 50)
    scale = {}
    for band in RATES:
        sel = ref & np.isfinite(px[band]) & ((px["th"] < 1.5) if band == "thermal" else True)
        scale[band] = float(np.median(32 * model[band][sel] / px[band][sel]))
    return scale


def inversion(temperature="diviner"):
    key = f"inv-{temperature}"
    if key in _cache:
        return _cache[key]
    from wara.planetary.lp_emulator import invert_neutrons
    em, _ = emulator()
    px = pixels()
    temp = px["T"] if temperature == "diviner" else np.full(len(px["lat"]), float(temperature))
    temp = np.where(np.isfinite(temp), temp, 250.0)
    scale = calibrate(em, px, temp)
    got = invert_neutrons(em, scale["thermal"] * px["thermal"] / 32,
                          scale["epithermal"] * px["epithermal"] / 32, px["base"], temp,
                          gd_per_sm=GD_PER_SM)
    # <A> from the fast rate, Sm and H as found: ln F is linear in <A>.
    i = em.names.index("fast")
    params = {"sigma_a": got["sigma_a"], "mean_mass": px["base"]["mean_mass"],
              "hydrogen": np.clip(got["H"], 0, None), "temperature": temp,
              "ree_share": np.clip(1 - px["base"]["sigma_a"] / got["sigma_a"], 0, 1)}
    model = em.predict(params)["fast"]
    got["A"] = px["base"]["mean_mass"] + np.log(scale["fast"] * px["fast"] / 32 / model) / em.coef[2, i]
    got["scale"] = scale
    _cache[key] = got
    return got


def pixel_map(values, name, unit):
    from wara.planetary import abundance
    from wara.planetary.lunarmap import LunarMap
    t = abundance.read_abundance(2)
    return LunarMap.from_pixels(t["lat_s"], t["lat_n"], t["lon_w"], t["lon_e"], values,
                                name=name, unit=unit, footprint_km=150.0)


def fig_inversion():
    """D06: Sm, H and <A> from the LP neutrons, beside the published maps."""
    px, inv = pixels(), inversion()
    fig = plt.figure(figsize=(14, 12))
    panels = ((inv["Sm"], "Sm, ours (thermal + epithermal)", "ppm", (0, 40), "inferno"),
              (px["sm_elphic"], "Sm, Elphic et al. (2000)", "ppm", (0, 40), "inferno"),
              (inv["H"], "H, ours (epithermal + thermal)", "ppm", (0, 200), "Blues"),
              (px["h_feldman"], "H, Feldman et al. (2001), low altitude", "ppm", (0, 200), "Blues"),
              (inv["A"], "<A> from the fast rate", "", (20, 25), "cividis"),
              (px["base"]["mean_mass"], "<A> of Prettyman's oxides (same weighting)", "",
               (20, 25), "cividis"))
    for k, (v, name, unit, lim, cmap) in enumerate(panels):
        plot_map(pixel_map(v, name, unit), ax=fig.add_subplot(3, 2, k + 1), cmap=cmap,
                 vmin=lim[0], vmax=lim[1], title=name)
    s = inv["scale"]
    fig.suptitle("Neutron inversions on Prettyman's 2-deg pixels (Diviner temperature at depth); "
                 f"model/measured scales: thermal {s['thermal']:.3f}, epithermal "
                 f"{s['epithermal']:.3f}, fast {s['fast']:.3f}")
    fig.tight_layout()
    save(fig, "D06_neutron_inversions")


def fig_inversion_check():
    """D07: the inversions against the published maps, and what temperature did."""
    px, inv, flat = pixels(), inversion(), inversion(250.0)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    rows = ((inv["Sm"], px["sm_elphic"], "Sm (ppm)", "Elphic 2000"),
            (inv["H"], px["h_feldman"], "H (ppm)", "Feldman 2001 (low alt.)"),
            (inv["A"], px["base"]["mean_mass"], "<A>", "from Prettyman's oxides"))
    for ax, (ours, ref, label, who) in zip(axes[0], rows):
        ok = np.isfinite(ours) & np.isfinite(ref)
        ax.scatter(ref[ok], ours[ok], s=2, c=np.abs(px["lat"][ok]), cmap="viridis", vmin=0,
                   vmax=90)
        r = np.corrcoef(ref[ok], ours[ok])[0, 1]
        lo, hi = np.percentile(np.r_[ref[ok], ours[ok]], [1, 99])
        ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
        ax.set(xlabel=f"{label}, {who}", ylabel=f"{label}, ours", xlim=(lo, hi), ylim=(lo, hi),
               title=f"r = {r:.3f} (colour = |lat|)")
        _cache[f"r-{label}"] = r
    lat = px["lat"]
    bins = np.arange(-90, 91, 5)
    mid = 0.5 * (bins[1:] + bins[:-1])
    for ax, key, label in ((axes[1, 0], "Sm", "Sm (ppm)"), (axes[1, 1], "H", "H (ppm)")):
        d = inv[key] - flat[key]
        prof = [np.nanmedian(d[(lat >= a) & (lat < b)]) for a, b in itertools.pairwise(bins)]
        ax.plot(mid, prof, "o-")
        ax.axhline(0, color="k", lw=0.6)
        ax.set(xlabel="Latitude (deg)", ylabel=f"{label}: Diviner T minus 250 K",
               title=f"What the regolith temperature changes in {key}")
    ax = axes[1, 2]
    prof = [np.nanmedian(px["T"][(lat >= a) & (lat < b)]) for a, b in itertools.pairwise(bins)]
    ax.plot(mid, prof, "o-", color="C3")
    ax.set(xlabel="Latitude (deg)", ylabel="T below the diurnal skin (K)",
           title="The temperature that went in (pixel medians)")
    fig.tight_layout()
    save(fig, "D07_inversion_checks")
    for key in ("Sm", "H", "A"):
        d = inv[key] - flat[key]
        eq, pole = np.abs(lat) < 20, np.abs(lat) > 75
        print(f"{key}: Diviner - 250 K: equator {np.nanmedian(d[eq]):+.2f}, poles "
              f"{np.nanmedian(d[pole]):+.2f}")
    print("scales", inv["scale"])


# --- the cascade under one spot (plan 1.3, 3D) -----------------------------------

#: Half width and depth of the cut-away block, cm.
BLOCK, DEPTH = 150.0, 250.0


def local_events(case):
    """A cascade run's PTRAC events, each history moved into the frame of its
    entry point: x east, y north, z up (cm; depth is -z)."""
    key = f"ev-{case}"
    if key in _cache:
        return _cache[key]
    from mcstudio import read_ptrac
    from mcstudio.ptrac_3d import _events, track_numbers

    from wara.planetary.datadir import data_root
    root = data_root("mcnp/phaseD/tracks") / "generated-output-files" / f"cascade-{case}"
    f = _events(read_ptrac(root / "ptrac")).copy()
    f["track"] = track_numbers(f)
    src = f[f["event"] == "src"].set_index("nps")[["x", "y", "z"]]
    r0 = src.loc[f["nps"]].to_numpy(float)
    up = r0 / np.linalg.norm(r0, axis=1)[:, None]
    east = np.cross(np.array([0.0, 0.0, 1.0]), up)
    east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(up, east)
    d = f[["x", "y", "z"]].to_numpy(float) - r0
    f["lx"], f["ly"], f["lz"] = (d * east).sum(1), (d * north).sum(1), (d * up).sum(1)
    _cache[key] = f
    return f


def render_cascade(case, histories=15, size=(1400, 1150)):
    import pyvista as pv
    f = local_events(case)
    f = f[f["nps"] <= histories]
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    block = pv.Box(bounds=(-BLOCK, BLOCK, -BLOCK, BLOCK, -DEPTH, 0.0), level=8, quads=True)
    block = block.clip_box((0.0, BLOCK, -BLOCK, 0.0, -DEPTH, 0.0), invert=True)
    p.add_mesh(block, color="#b59a74", opacity=0.18, show_edges=False)
    p.add_mesh(block.extract_feature_edges(), color="#6b5a44", line_width=1)
    pieces = {"n": [], "p": [], "other": []}
    for _, part in f.groupby("track", sort=False):
        if len(part) < 2:
            continue
        pts = part[["lx", "ly", "lz"]].to_numpy(float)
        ipt = int(part["particle"].iloc[0])
        kind = "n" if ipt == 1 else "p" if ipt == 2 else "other"
        line = pv.lines_from_points(pts)
        line["logE"] = np.log10(np.clip(part["energy"].to_numpy(float), 1e-9, 1e4))
        pieces[kind].append(line)
    box = (-BLOCK, BLOCK, -BLOCK, BLOCK, -DEPTH, 60.0)
    style = {"n": {"scalars": "logE", "cmap": "turbo", "clim": (-8, 2), "line_width": 1.6,
                       "show_scalar_bar": False},
             "p": {"color": "#d4b000", "opacity": 0.25, "line_width": 1},
             "other": {"color": "black", "line_width": 2.5}}
    for kind, lines in pieces.items():
        if lines:
            mesh = pv.merge(lines).clip_box(box, invert=False)
            if mesh.n_points:
                p.add_mesh(mesh, lighting=False, **style[kind])
    p.camera_position = [(420.0, -560.0, 230.0), (0.0, 0.0, -90.0), (0.0, 0.0, 1.0)]
    image = p.screenshot(return_img=True)
    p.close()
    return image


def depth_profiles(case):
    """Depths (cm) where neutrons are born, are absorbed at thermal energy,
    and last collide before leaking; and the leaking neutrons' energies."""
    f = local_events(case)
    n = f[f["particle"] == 1]
    first = n.groupby("track").head(1)
    born = -first["lz"].to_numpy(float)
    last = n.groupby("track").tail(1)
    out_ = last["lz"].to_numpy(float) > 0           # left the ground
    in_ = ~out_
    thermal = last["energy"].to_numpy(float) < 1e-6
    cols = n[(n["event"] == "col") & n["track"].isin(last[out_]["track"])]
    leak_depth = -cols.groupby("track").tail(1)["lz"].to_numpy(float)
    return {"born": born, "absorbed": -last["lz"].to_numpy(float)[in_ & thermal],
                "leak_depth": leak_depth, "leak_energy": last["energy"].to_numpy(float)[out_],
                "n_tracks": len(last), "n_leak": int(out_.sum())}


def fig_cascade():
    """D08: the cascade under one spot, highland beside high-Ti mare."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cases = {"highland": "Highland (Apollo 16): FeO 5 %, Sm 5.5 ppm",
             "mare": "High-Ti mare (Apollo 17): FeO 17 %, TiO2 9.5 %, Sm 15 ppm"}
    fig = plt.figure(figsize=(15, 11.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.45, 1], hspace=0.18)
    top = outer[0].subgridspec(1, 3, width_ratios=[1, 1, 0.04], wspace=0.08)
    bottom = outer[1].subgridspec(1, 2, wspace=0.22)
    for k, (case, title) in enumerate(cases.items()):
        ax = fig.add_subplot(top[0, k])
        ax.imshow(render_cascade(case))
        ax.set_axis_off()
        d = depth_profiles(case)
        ax.set_title(f"{title}\n15 cosmic rays drawn at one entry point; of 40: "
                     f"{d['n_tracks']} neutrons, {d['n_leak']} leak", fontsize=9.5)
    fig.colorbar(ScalarMappable(Normalize(-8, 2), "turbo"), cax=fig.add_subplot(top[0, 2]),
                 label="log10 neutron energy (MeV): thermal < -6.6 < epithermal < -0.3 < fast")
    bins = np.linspace(0, 300, 31)
    ax = fig.add_subplot(bottom[0, 0])
    for case, ls in (("highland", "-"), ("mare", "--")):
        d = depth_profiles(case)
        for key, colour, label in (("born", "C3", "born"), ("absorbed", "C0", "absorbed thermal"),
                                   ("leak_depth", "C2", "last collision before leaking")):
            ax.hist(d[key], bins=bins, histtype="step", color=colour, ls=ls,
                    label=f"{label} ({case})")
    ax.set(xlabel="Depth (cm; 1.8 g/cm3)", ylabel="Neutron tracks", yscale="log",
           title="Where neutrons are born, die, and leave from")
    ax.legend(fontsize=7, ncol=2)
    ax = fig.add_subplot(bottom[0, 1])
    eb = np.logspace(-9, 3, 37)
    for case, ls in (("highland", "-"), ("mare", "--")):
        d = depth_profiles(case)
        ax.hist(d["leak_energy"], bins=eb, histtype="step", ls=ls, color="k", label=case)
    for e, name in ((4e-7, "Cd cut-off 0.4 eV"), (0.5, "0.5 MeV")):
        ax.axvline(e, color="0.5", lw=0.8)
        ax.text(e, ax.get_ylim()[1] * 0.9, name, rotation=90, fontsize=7, va="top")
    ax.set(xscale="log", xlabel="Energy of leaking neutrons (MeV)", ylabel="Neutrons",
           title="Energies of the leaking neutrons (40 histories each)")
    ax.legend()
    fig.suptitle("The GCR cascade in the regolith (MCNP PTRAC, LP modulation; black = charged "
                 "particles, yellow = photons)", y=0.93)
    save(fig, "D08_cascade_cutaway")
    for case in cases:
        d = depth_profiles(case)
        print(case, {k: (round(float(np.median(v)), 1) if len(v) else None, len(v))
                     for k, v in d.items() if isinstance(v, np.ndarray)})


FIGS = {"temperature": fig_temperature, "ice": fig_ice, "htest": fig_htest,
        "library": fig_library, "loo": fig_loo, "inversion": fig_inversion,
        "inversioncheck": fig_inversion_check, "cascade": fig_cascade}

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGS:
        FIGS[key]()
