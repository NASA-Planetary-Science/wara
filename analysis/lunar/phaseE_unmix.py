"""Full spectral unmixing of the LP-GRS (phase E, plan 1.6; Prettyman 2006 route).

    python analysis/lunar/phaseE_unmix.py

Per 2-degree pixel (phaseE_spectra.py), the measured spectrum is modelled as

    y(c) = s * L(c; w, theta) + sum_m g_m G_m(c)

* L is the lunar spectrum: for each element, its weight fraction w times its
  producers' yields per unit abundance Y_tag(theta) (the phase D emulator,
  at the pixel's transport parameters) times each producer's accepted
  spectrum per unit leaking current S_tag(c) (phase C step 4, folded through
  the direction-resolved GRS response at the pixel's latitude). K, Th and U
  enter per ppm through their decay spectra; the electron continuum
  (bremsstrahlung, annihilation) and the minor elements are carried at the
  emulator's amplitudes.
* G_m are the non-lunar components (spacecraft, the instrument's own
  activation, direct cosmic rays), taken from the data: the mean and leading
  principal components of what the lunar model leaves, iterated with it.
  Left free per pixel, their amplitudes absorb composition, so ``parametric``
  ties them to what can move a background: the cosmic-ray level (the
  overflow channel), and with ``latitude_terms`` latitude too.
* s is one number for the whole Moon: the model's absolute scale, set by
  oxide closure (the oxides of each pixel sum to 100 %).

Per pixel the fit is linear in w once theta and the background are fixed.
Theta is updated from the new abundances, with Sm and H from phase D's
neutron inversion. The fit range is 0.75-8.9 MeV, on the bases of
phaseE_basis.py (a latitude grid, flip-averaged; 100 km or the low phase).

**What the spectra cannot fix.** A Moon-wide constant of any element looks
exactly like part of the background's mean shape, so each map's zero is
undetermined. The contrasts (slopes against Level 5) are the result;
``anchored`` sets Th and K's zero on the feldspathic highlands, as Prettyman
et al. (2006) did. Writes ``<data_root>/phaseE/unmixed-<variant>.pkl``;
phaseE_figures.py draws E01-E05.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from wara.planetary.datadir import data_root

OUT = data_root("phaseE")
FIT = (0.75, 8.9)
#: Elements the unmixing solves for (weight fractions), and the oxide each
#: closes as: (oxide, cation mass fraction of the oxide).
MAJORS = {"O": None, "Si": ("SiO2", 0.4674), "Al": ("Al2O3", 0.5293), "Mg": ("MgO", 0.6030),
          "Ca": ("CaO", 0.7147), "Fe": ("FeO", 0.7773), "Ti": ("TiO2", 0.5995)}
DECAY = ("K", "Th", "U")
#: Th/U, tied. Lunar rocks and soils hold Th/U = 3.6-3.9 whatever their Th,
#: and Level 5 is 3.67 everywhere. Fitted free, U's weak lines take part of
#: Th's signal (Th/U 2.6 in KREEP terrain, Th's contrast 0.85 of Level 5's).
TH_U = 3.67
#: Fixed minor oxides, wt %, with MnO following FeO (lunar Fe/Mn ~ 70).
MINOR = {"Na": 0.0034, "Cr": 0.0017}
CONTINUA = ("bremsstrahlung", "annihilation", "K x-rays", "everything else")
#: The farside-highland ground behind phase C's bases (map_composition, 5 deg).
REFERENCE = "Farside highlands"


def rebin(spectrum, edges, centres_out, width):
    """Counts on channels *edges* -> channels of *width* centred at *centres_out*."""
    cum = np.concatenate([[0.0], np.cumsum(spectrum)])
    lo, hi = centres_out - width / 2, centres_out + width / 2
    return np.interp(hi, edges, cum) - np.interp(lo, edges, cum)


def extra_broadening(energy, sigma0, power):
    """A channel-to-channel matrix that widens every line by a Gaussian of
    sigma0 * (0.9 MeV / E)**power (MeV), in quadrature with what is there.
    Each source channel's counts are kept."""
    sig = sigma0 * (0.9 / energy) ** power
    k = np.exp(-0.5 * ((energy[:, None] - energy[None, :]) / sig[None, :]) ** 2)
    return k / k.sum(0, keepdims=True)


#: The phase C basis the fit uses, by period: phase C's, with its "Ti capture"
#: part from ENDF/B-VI (phaseE_ti_capture.py). ENDF/B-VIII's Ti-48 puts the
#: 6.76 and 6.42 MeV capture lines at a quarter of the IAEA's adopted
#: strength; ENDF/B-VI's natural Ti has them right but no inelastic lines, so
#: only the capture part is exchanged.
BASIS = {"high": "basis-lat-ti62.npz", "low": "basis-low-ti62.npz"}

#: The low-energy tail (fraction, e-folding / E) on every lunar component.
#: Without it the residual has a surplus below each strong line and a dip on
#: it, the photopeak asks for ~0.7 of the full fit's Th, and chi2 is 0.024
#: higher; a 40 % tail falling by e over 0.3 E removes all three (notes,
#: 2026-12-15). It stands in for matter the model leaves out between the
#: Moon and the crystal (spacecraft, boom, housing) and for nuclear data
#: still wrong; it is not yet physics.
TAIL = (0.4, 0.3)


def low_energy_tail(energy, fraction, scale):
    """A channel-to-channel matrix that moves *fraction* of each source
    channel's counts into an exponential tail below it, falling by e over
    *scale* x E. Photons that scatter in matter the model leaves out (the
    spacecraft, the boom) on their way to the crystal arrive this way: below
    their line, not around it."""
    below = energy[None, :] - energy[:, None]                  # E_source - E_target
    k = np.where(below > 0, np.exp(-np.clip(below, 0, None) / (scale * energy[None, :])), 0.0)
    norm = k.sum(0, keepdims=True)
    k = np.divide(k, norm, out=np.zeros_like(k), where=norm > 0) * fraction
    return k + np.diag(1.0 - fraction * (norm[0] > 0))


def components(energy, period="high", broaden=None, basis=None, tail=None):
    """The phase C bases on the data's channels, per unit:
    ``{tag: (latitudes, channels)}`` per unit leaking current above
    YIELD_EMIN for the element tags and continua, per ppm for decay, plus the
    reference composition's weights and yields. *broaden* = (sigma0, power)
    widens them with :func:`extra_broadening`; *basis* names another
    100-km basis file, relative to phase C's folder, in place of
    :data:`BASIS` (``basis-lat.npz`` is phase C's own, all ENDF/B-VIII but Ca;
    the archived
    ``../basis-80c/basis-lat.npz`` was built with ENDF/B-VIII Ca and Mg,
    ``../basis-camg62/basis-lat.npz`` with ENDF/B-VI Ca and Mg). *tail* =
    (fraction, scale) adds :func:`low_energy_tail` to every lunar part."""
    import phaseC_figures as C
    from mcstudio.lunar_prospector import map_composition

    from wara.planetary.lp_emulator import YIELD_EMIN
    z = C.basis(basis or BASIS[period])
    edges = z["channel_edges"]
    width = float(np.median(np.diff(energy)))
    ref = dict(map_composition(REFERENCE).weights)
    lk_e = z["leak_energy"][:-1]
    keep = lk_e >= YIELD_EMIN
    out, yields = {}, {}
    for i, label in enumerate(str(x) for x in z["labels"]):
        if label == "total":
            continue
        folded = np.array([rebin(f, edges, energy, width) for f in z["by_label"][label]])
        if broaden:
            folded = folded @ extra_broadening(energy, *broaden).T
        if tail:
            folded = folded @ low_energy_tail(energy, *tail).T
        if label.endswith("decay"):
            el = label.split()[0]
            out[label] = folded / (ref[el] * 1e6)              # per ppm
            continue
        current = float(z["leak_current"][i][keep].sum())
        if current <= 0:
            continue
        out[label] = folded / current                          # per photon/cm2/s
        el = label.split()[0]
        yields[label] = current / ref[el] if label.endswith(("capture", "other")) else current
    return out, yields, ref


#: The latitudes phaseE_basis.py folds at (flip-averaged), degrees.
LATITUDES = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 70.0, 80.0, 90.0])


def at_latitude(stack, lat):
    """A ``(latitude, channel)`` basis at each pixel's ``|lat|``, linear between
    the grid's latitudes."""
    a = np.abs(np.asarray(lat, float))
    j = np.clip(np.searchsorted(LATITUDES, a) - 1, 0, len(LATITUDES) - 2)
    t = (a - LATITUDES[j]) / (LATITUDES[j + 1] - LATITUDES[j])
    return (1 - t)[:, None] * stack[j] + t[:, None] * stack[j + 1]


#: Which emulated output carries a tag's dependence on the transport when the
#: tag itself was not emulated: captures follow the thermal flux (Fe capture),
#: the rest the fast flux (Si other).
PROXY = {"capture": "Fe capture", "other": "Si other"}


#: An emulated yield is used only if leave-one-out predicts it this well;
#: a noisier one (H capture at tens of ppm) borrows its class's proxy.
LOO_MAX = 0.05


def yield_ratio(em, params, ref_params, loo=None):
    """``{tag: Y(theta) / Y(theta_ref)}`` per pixel from the emulator; tags it
    does not carry, or carries worse than LOO_MAX (*loo*: the emulator's
    leave-one-out errors), borrow their reaction class's proxy."""
    now, ref = em.predict(params), em.predict(ref_params)
    good = {k for k in now
            if loo is None or np.sqrt(np.mean(np.asarray(loo[k]) ** 2)) <= LOO_MAX}

    def ratio(tag):
        key = tag if tag in good else PROXY.get(tag.split()[-1])
        if key is None or key not in now:
            return 1.0
        return now[key] / ref[key]
    return ratio


def pixel_weights(w, ppm, extra):
    """Element weight fractions of each pixel: solved majors *w*, decay
    *ppm*, and *extra* (Na, Cr, Mn, Sm, Gd, H) -- dict of arrays."""
    out = {k: np.clip(v, 0, None) for k, v in w.items()}
    out.update({k: np.clip(v, 0, None) * 1e-6 for k, v in ppm.items()})
    out.update(extra)
    return out


def transport(weights, temperature):
    """Arrays of the emulator's transport parameters, one per pixel."""
    from wara.planetary.lp_emulator import transport_parameters
    n = len(temperature)
    rows = [transport_parameters({k: float(v[i]) for k, v in weights.items()}, temperature[i])
            for i in range(n)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def design(comp, Y, ratio, lat, extra, th_u=None):
    """Per-pixel columns ``(n, channels, k)`` for the cations (O tied by
    stoichiometry) and K, Th, U per ppm, and the fixed part ``(n, channels)``.
    With *th_u* U is not a column: it is Th/th_u, folded into Th's."""
    def tag_sum(el):
        return sum(Y[t] * np.asarray(ratio(t))[..., None] * at_latitude(comp[t], lat)
                   for t in (f"{el} capture", f"{el} other") if t in comp)
    oxygen = tag_sum("O")
    cols = []
    for el, ox in MAJORS.items():
        if ox is None:
            continue
        cols.append(tag_sum(el) + (1.0 / ox[1] - 1.0) * oxygen)
    for x in decay_columns(th_u):
        col = at_latitude(comp[f"{x} decay"], lat)
        if x == "Th" and th_u:
            col = col + at_latitude(comp["U decay"], lat) / th_u
        cols.append(np.broadcast_to(col, oxygen.shape))
    fixed = sum(Y[t] * np.asarray(ratio(t))[..., None] * at_latitude(comp[t], lat)
                for t in CONTINUA if t in comp)
    for el, w in extra.items():
        fixed = fixed + np.asarray(w)[:, None] * tag_sum(el)
    return np.stack(cols, -1), fixed


def decay_columns(th_u=None):
    """The decay series fitted as free columns: U drops out when tied to Th."""
    return DECAY if th_u is None else tuple(x for x in DECAY if x != "U")


def pixel_design(comp, Y, ratio, lat, extra, b, th_u=None):
    """:func:`design` for the pixels in slice *b*."""
    return design(comp, Y, lambda tag: np.asarray(ratio(tag))[b], lat[b],
                  {k: v[b] for k, v in extra.items() if k != "O"}, th_u)


def solve(y, var, a, fixed, s, bkg):
    """Weighted least squares per pixel: y - s*fixed = s*a.w + bkg.g.
    Returns (w (n, k), g (n, m), chi2/dof, residual, covariance of w (n, k, k)),
    the covariance scaled by chi2/dof."""
    n, nc, k = a.shape
    m = bkg.shape[0]
    big = np.concatenate([s * a, np.broadcast_to(bkg.T[None], (n, nc, m))], -1)
    wt = 1.0 / np.maximum(var, 1e-6)
    rhs = y - s * fixed
    ata = np.einsum("ncj,nc,nck->njk", big, wt, big)
    atb = np.einsum("ncj,nc,nc->nj", big, wt, rhs)
    inv = np.linalg.inv(ata + 1e-9 * np.eye(k + m))
    x = np.einsum("njk,nk->nj", inv, atb)
    res = rhs - np.einsum("ncj,nj->nc", big, x)
    chi2 = (res ** 2 * wt).sum(1) / (nc - k - m)
    cov = inv[:, :k, :k] * np.maximum(chi2, 1.0)[:, None, None]
    return x[:, :k], x[:, k:], chi2, res, cov


def background(res, var, m):
    """The m leading non-lunar shapes: mean residual, then principal
    components of what is left, in noise-weighted units."""
    sd = np.sqrt(np.nanmedian(var, 0))
    r = res / sd
    mean = np.nanmean(r, 0)
    _, sv, vt = np.linalg.svd(np.nan_to_num(r - mean), full_matrices=False)
    shapes = [mean] + [vt[i] * sv[i] / np.sqrt(len(r)) for i in range(m - 1)]
    return np.array(shapes) * sd


def unmix(n_bkg=3, iterations=8, emulated=True, chunk=1500, start="uniform",
          parametric=False, period="high", latitude_terms=False, fit_range=FIT,
          th_u=TH_U, fast_tie=False, broaden=None, ree_scale=1.0, basis=None, tail=TAIL):
    """The whole fit. Returns a dict of per-pixel results and diagnostics.
    *tail* is :data:`TAIL` unless given (None for none).
    *th_u* ties U to Th at that ratio (None fits U free). *fast_tie* lets the
    background's amplitudes follow LP-NS's fast rate too: the lunar neutrons
    that reach the crystal make lines of its own (Ge, Bi), and they follow the
    terrain. *ree_scale* multiplies phase D's Sm and Gd (a test of their
    capture photons' share)."""
    import phaseD_figures as D

    from wara.planetary import abundance
    from wara.planetary.lp_emulator import transport_parameters
    z = np.load(OUT / ("pixel_spectra.npz" if period == "high" else "pixel_spectra_low.npz"))
    e = z["energy"]
    sel = (e >= fit_range[0]) & (e < fit_range[1])
    good = (z["n"] >= 10) & np.all(np.isfinite(z["mean"][:, sel]), 1)
    y, var, lat = z["mean"][good][:, sel], z["var"][good][:, sel], z["lat"][good]
    comp, Y, ref = components(e, period, broaden, basis, tail)
    comp = {k: v[:, sel] for k, v in comp.items()}
    t = abundance.read_abundance(2)
    l5 = {k: np.asarray(t[k], float)[good] for k in t}
    n = len(y)
    # Start from Level 5; Sm and H from phase D when there, else Sm = 2.7 Th, H 50 ppm.
    # *start*: "level5" begins from Prettyman's abundances, "uniform" from
    # their Moon-wide median everywhere -- the background shapes are taken
    # from the first pass's residual, so the start must not leak into them.
    pick = (lambda v: np.asarray(v, float)) if start == "level5" else \
        (lambda v: np.full(len(v), float(np.median(v))))
    cat = {el: pick(l5[ox[0]]) * ox[1] for el, ox in MAJORS.items() if ox}
    decay = decay_columns(th_u)
    ppm = {x: pick(l5[x]) for x in decay}
    sm, h, temp = 2.7 * np.clip(l5["Th"], 0, None), np.full(n, 50.0), np.full(n, 250.0)
    if emulated:
        try:
            inv = D.inversion()
            sm = np.clip(inv["Sm"][good], 0, None)
            h = np.clip(inv["H"][good], 0, None)
            t_px = D.pixels()["T"][good]
            temp = np.where(np.isfinite(t_px), t_px, 250.0)
        except Exception as exc:                               # noqa: BLE001
            print("phase D not available, using Sm = 2.7 Th, H = 50 ppm:", exc)
            emulated = False
    sm = sm * ree_scale
    extra = {"Na": np.full(n, MINOR["Na"]), "Cr": np.full(n, MINOR["Cr"]),
             "Sm": sm * 1e-6, "Gd": D.GD_PER_SM * sm * 1e-6, "H": h * 1e-6}
    em, loo = D.emulator() if emulated else (None, None)
    ref_params = transport_parameters(ref, 250.0)
    s, bkg = 1.0, None
    history = []
    for it in range(iterations):
        extra["Mn"] = cat["Fe"] / 0.7773 / 71.0 * 0.7745
        full = {**ppm, "U": ppm["Th"] / th_u} if th_u else ppm
        w_all = pixel_weights({**cat, "O": sum(cat[el] * (1 / MAJORS[el][1] - 1) for el in cat)},
                              full, extra)
        params = transport(w_all, temp)
        ratio = yield_ratio(em, params, ref_params, loo) if em else (lambda tag: np.ones(n))
        if bkg is None:                                         # first pass: Level 5 fixed
            res = np.empty_like(y)
            for a0 in range(0, n, chunk):
                b = slice(a0, a0 + chunk)
                a, fixed = pixel_design(comp, Y, ratio, lat, extra, b, th_u)
                lunar = s * (np.einsum("nck,nk->nc", a, np.column_stack(
                    [cat[el][b] for el in cat] + [ppm[x][b] for x in decay])) + fixed)
                res[b] = y[b] - lunar
            bkg = background(res, var, n_bkg)
            continue
        w_new, g, chi2 = np.empty((n, len(cat) + len(decay))), np.empty((n, n_bkg)), np.empty(n)
        res = np.empty_like(y)
        for a0 in range(0, n, chunk):
            b = slice(a0, a0 + chunk)
            a, fixed = pixel_design(comp, Y, ratio, lat, extra, b, th_u)
            w_new[b], g[b], chi2[b], _, _ = solve(y[b], var[b], a, fixed, s, bkg)
            lunar = s * (np.einsum("nck,nk->nc", a, w_new[b]) + fixed)
            res[b] = y[b] - lunar
        cat = {el: w_new[:, i] for i, el in enumerate(cat)}
        ppm = {x: w_new[:, len(cat) + i] for i, x in enumerate(decay)}
        closure = sum(cat[el] / MAJORS[el][1] for el in cat) + MINOR["Na"] / 0.742 \
            + MINOR["Cr"] / 0.684
        s_new = s * float(np.median(closure))
        history.append((it, s, float(np.median(closure)), float(np.median(chi2))))
        print(f"iteration {it}: s = {s:.4f}, median closure {np.median(closure):.4f}, "
              f"median chi2/dof {np.median(chi2):.3f}", flush=True)
        s = s_new
        bkg = background(res + np.einsum("nm,mc->nc", g, bkg), var, n_bkg)
    if parametric:
        # The background's amplitudes may depend on the cosmic-ray level (the
        # overflow channel, everything above 9.1 MeV) and on latitude, and on
        # nothing else: then no part of it can follow the ground's
        # composition. Fit that on the free amplitudes, fix it, and solve for
        # the abundances alone.
        over = z["mean"][good][:, -1]
        sl2 = np.sin(np.radians(lat)) ** 2
        x = np.column_stack([np.ones(n), over / np.median(over) - 1]
                            + ([sl2, sl2 ** 2] if latitude_terms else []))
        if fast_tie:
            fast = np.asarray(D.pixels()["fast"], float)[good]
            fast = np.where(np.isfinite(fast), fast, np.nanmedian(fast))
            x = np.column_stack([x, fast / np.median(fast) - 1])
        coef, *_ = np.linalg.lstsq(x, g, rcond=None)
        g_fixed = x @ coef
        explained = 1 - np.var(g - g_fixed, 0) / np.var(g, 0)
        print("background amplitudes explained by the tie:", np.round(explained, 3))
        cov = np.zeros((n, len(cat) + len(decay), len(cat) + len(decay)))
        for it in range(4):
            w_new = np.empty((n, len(cat) + len(decay)))
            for a0 in range(0, n, chunk):
                b = slice(a0, a0 + chunk)
                a, fixed = pixel_design(comp, Y, ratio, lat, extra, b, th_u)
                target = y[b] - g_fixed[b] @ bkg
                w_new[b], _, chi2[b], res[b], cov[b] = solve(target, var[b], a, fixed, s,
                                                             bkg[:0])
            cat = {el: w_new[:, i] for i, el in enumerate(cat)}
            ppm = {x_: w_new[:, len(cat) + i] for i, x_ in enumerate(decay)}
            closure = sum(cat[el] / MAJORS[el][1] for el in cat) + MINOR["Na"] / 0.742 \
                + MINOR["Cr"] / 0.684
            print(f"parametric {it}: s = {s:.4f}, closure {np.median(closure):.4f}, "
                  f"chi2/dof {np.median(chi2):.3f}", flush=True)
            history.append((f"parametric {it}", s, float(np.median(closure)),
                            float(np.median(chi2))))
            if it < 3:                      # the last pass keeps the s it was fitted at
                s = s * float(np.median(closure))
        g = g_fixed
    oxides = {MAJORS[el][0]: 100 * cat[el] / MAJORS[el][1] for el in cat}
    errors = {}
    if parametric:
        sd = np.sqrt(np.einsum("nii->ni", cov))
        errors = {MAJORS[el][0]: 100 * sd[:, i] / MAJORS[el][1] for i, el in enumerate(cat)}
        errors.update({x_: sd[:, len(cat) + i] for i, x_ in enumerate(decay)})
        if th_u:
            errors["U"] = errors["Th"] / th_u
    if th_u:
        ppm["U"] = ppm["Th"] / th_u
    return {"good": good, "lat": lat, "bounds": z["bounds"][good], "errors": errors,
            "oxides": oxides, "ppm": ppm, "s": s, "history": history, "chi2": chi2,
            "g": g, "bkg": bkg, "energy": e[sel], "l5": l5, "residual": res,
            "y": y, "var": var, "sm": sm, "h": h}


#: The fits phaseE_figures.py compares. "main" is the result: the high phases
#: (Level 5's 2-degree maps are high1 data), four non-lunar shapes whose
#: amplitudes follow only the cosmic-ray level (the spacecraft rides with the
#: GRS, so its background does not see latitude; letting it follow sin^2 lat
#: puts a 4 wt% SiO2 bias between pole and equator), started from a uniform
#: Moon, with the emulator's transport, on :data:`BASIS` with :data:`TAIL`.
#: The archived Ca/Mg bases keep ENDF/B-VIII Ti capture.
VARIANTS = {
    "main": {"n_bkg": 4, "parametric": True, "start": "uniform"},
    "background follows fast neutrons": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                         "fast_tie": True},
    "lines wider below 1.5 MeV": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                  "broaden": (0.040, 1.0)},
    "lines wider everywhere": {"n_bkg": 4, "parametric": True, "start": "uniform",
                               "broaden": (0.040, 0.0)},
    "Sm and Gd doubled": {"n_bkg": 4, "parametric": True, "start": "uniform",
                          "ree_scale": 2.0},
    "Ca and Mg from ENDF-B-VIII": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                   "basis": "../basis-80c/basis-lat.npz"},
    "Mg from ENDF-B-VI too": {"n_bkg": 4, "parametric": True, "start": "uniform",
                              "basis": "../basis-camg62/basis-lat.npz"},
    "Ti capture from ENDF-B-VIII": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                    "basis": "basis-lat.npz"},
    "low-energy tail 0.3, 0.15 E": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                    "tail": (0.3, 0.15)},
    "no low-energy tail": {"n_bkg": 4, "parametric": True, "start": "uniform", "tail": None},
    "U free": {"n_bkg": 4, "parametric": True, "start": "uniform", "th_u": None},
    "background follows latitude": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                    "latitude_terms": True},
    "low altitude": {"n_bkg": 4, "parametric": True, "start": "uniform", "period": "low"},
    "parametric, Level-5 start": {"n_bkg": 4, "parametric": True, "start": "level5"},
    "parametric, no emulator": {"n_bkg": 4, "parametric": True, "start": "uniform",
                                "emulated": False},
    "fit above 1.5 MeV": {"n_bkg": 4, "parametric": True, "start": "uniform",
                          "fit_range": (1.5, 8.9)},
    "3 shapes": {"n_bkg": 3, "parametric": True, "start": "uniform"},
    "5 shapes": {"n_bkg": 5, "parametric": True, "start": "uniform"},
    "free 4, uniform start": {"n_bkg": 4, "start": "uniform"},
    "free 4, Level-5 start": {"n_bkg": 4, "start": "level5"},
}
#: The one place ground truth enters, and only for each map's zero: the
#: non-lunar background's mean shape is free, so a Moon-wide constant of any
#: element trades against it and no spectrum can fix it. Prettyman et al.
#: (2006) fix it with the feldspathic lunar meteorites; so does ``anchored``,
#: for Th and K (Gillis et al. 2004: 0.37 ppm, 220 ppm), on the farside
#: highland region phase C's bases were made for.
ANCHOR = {"Th": 0.37, "K": 220.0}
ANCHOR_REGION = ((0.0, 40.0), (150.0, 180.0))


def anchored(out, q):
    """*q*'s map shifted so the farside-highland region's mean is ANCHOR's."""
    (la, lb), (oa, ob) = ANCHOR_REGION
    b = out["bounds"]
    lat, lon = out["lat"], 0.5 * (b[:, 2] + b[:, 3])
    sel = (lat >= la) & (lat < lb) & (lon >= oa) & (lon < ob)
    v = out["ppm"][q]
    return v - np.mean(v[sel]) + ANCHOR[q]


#: What is kept of every variant; "main" keeps the spectra too.
#: Variants saved whole, residuals included, for phaseE_figures.py's E06.
FULL = ("main", "U free", "background follows fast neutrons", "lines wider below 1.5 MeV",
        "lines wider everywhere", "Sm and Gd doubled", "Ca and Mg from ENDF-B-VIII",
        "Mg from ENDF-B-VI too", "Ti capture from ENDF-B-VIII", "low-energy tail 0.3, 0.15 E",
        "no low-energy tail")
LIGHT = ("good", "lat", "bounds", "errors", "oxides", "ppm", "s", "history", "chi2", "g", "bkg",
         "energy", "sm", "h")


def main(names=None):
    import pickle
    for name in names or VARIANTS:
        print(f"== {name}", flush=True)
        out = unmix(**VARIANTS[name])
        keep = out if name in FULL else {k: out[k] for k in LIGHT}
        path = OUT / f"unmixed-{name.replace(', ', '-').replace(' ', '_')}.pkl"
        with open(path, "wb") as f:
            pickle.dump(keep, f)
        print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1:])
