"""The composition emulator of the lunar-maps project (plan 1.3).

An MCNP run of the cosmic-ray cascade takes minutes; a map has ~10^4
pixels. Prettyman et al. (2006) solved this by running a library of
compositions once and fitting how each element's gamma-ray yield and each
neutron rate depend on a few **transport parameters** -- numbers computed
from a composition in microseconds that carry what the cascade cares about:

* ``sigma_a``, the macroscopic thermal-neutron absorption cross section
  (cm2/g, at 2200 m/s): how fast thermal neutrons die. Gd and Sm dominate it
  per atom, Fe and Ti per gram of rock;
* ``mean_mass``, the mean atomic mass <A> weighted by mass fraction over
  sigma-scattering, the moderating power's proxy (Gasnault et al. 2001):
  fast neutrons leak more from heavy-atom rock;
* ``hydrogen``, ppm: the best moderator by far, and what the epithermal
  rate measures;
* ``temperature``, K, at the depth thermal neutrons live (plan 2.3): it
  sets their Maxwellian, so the 1/v capture rates scale as sqrt(T0/T).

This module holds the library (:func:`design`), the parameters
(:func:`transport_parameters`) and the fit (:class:`Emulator`). The runs
themselves are ``analysis/lunar/phaseD_emulator_runs.py`` (MCNP, through
mcstudio, an optional dependency imported only by :func:`to_regolith`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Thermal (2200 m/s) absorption cross sections of the natural elements,
#: barns (Sears 1992, Neutron News 3, 26; Mughabghab 2006). Sm and Gd are
#: the lunar giants: 1 ppm of Gd absorbs as much as 0.7 wt % of Fe.
SIGMA_ABSORPTION = {
    "H": 0.3326, "O": 0.00019, "Na": 0.530, "Mg": 0.063, "Al": 0.231,
    "Si": 0.171, "K": 2.1, "Ca": 0.43, "Ti": 6.09, "Cr": 3.05, "Mn": 13.3,
    "Fe": 2.56, "Sm": 5922.0, "Gd": 49700.0, "Th": 7.37, "U": 7.57,
}
#: Bound-atom scattering cross sections, barns (Sears 1992): the weight in
#: the mean atomic mass the fast-neutron leakage follows.
SIGMA_SCATTER = {
    "H": 82.02, "O": 4.232, "Na": 3.28, "Mg": 3.71, "Al": 1.503, "Si": 2.167,
    "K": 1.96, "Ca": 2.83, "Ti": 4.35, "Cr": 3.49, "Mn": 2.15, "Fe": 11.62,
    "Sm": 39.0, "Gd": 180.0, "Th": 13.36, "U": 8.908,
}
MOLAR_MASS = {
    "H": 1.008, "O": 15.999, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "K": 39.098, "Ca": 40.078, "Ti": 47.867, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Sm": 150.36, "Gd": 157.25, "Th": 232.04,
    "U": 238.03,
}
AVOGADRO = 6.02214076e23

#: The axes of the library and their ranges. Oxides in wt %, traces in ppm,
#: temperature in K. The ranges are the lunar surface's (Lunar Sourcebook;
#: Prettyman et al. 2006 fig. 13), the temperature Diviner's from the
#: diurnal-mean at depth near the poles (~90 K) to the equator (~270 K).
AXES = {
    "FeO": (2.0, 22.0), "TiO2": (0.0, 1.0), "Al2O3": (-3.0, 3.0),
    "Th": (0.2, 14.0), "SmTh": (-0.6, 0.6), "H": (10.0, 2000.0),
    "temperature": (90.0, 300.0),
}


def soil(name, feo, tio2, al2o3, th, sm, h, temperature, k=None, density=1.8):
    """One library entry as plain numbers: oxides wt %, traces ppm.

    The oxides are tied the way lunar rocks tie them, so a Latin-hypercube
    point is a rock and not an impossible mixture: CaO follows plagioclase
    (``4.5 + 0.43 Al2O3``); SiO2 is 45 % (lunar soils span 42-48); Na2O,
    MnO, Cr2O3 are fixed small amounts; MgO fills what is left. K follows Th
    along the soils' K-Th line (``231 + 333 Th`` ppm; phase B), U is
    ``Th / 3.7`` and Gd ``1.25 Sm`` -- the chondritic-normalised REE pattern
    is flat between them in lunar rocks.
    """
    cao = 4.5 + 0.43 * al2o3
    fixed = {"Na2O": 0.45, "MnO": 0.15, "Cr2O3": 0.25}
    sio2 = 45.0
    mgo = 100.0 - (sio2 + feo + tio2 + al2o3 + cao + sum(fixed.values()))
    if mgo < 1.0:                       # an anorthosite: give SiO2 the room
        sio2 -= 1.0 - mgo
        mgo = 1.0
    oxides = {"SiO2": sio2, "TiO2": tio2, "Al2O3": al2o3, "FeO": feo, "MgO": mgo,
              "CaO": cao, **fixed}
    ppm = {"K": 231.0 + 333.0 * th if k is None else k, "Th": th, "U": th / 3.7,
           "Sm": sm, "Gd": 1.25 * sm, "H": h}
    return {"name": name, "oxides": oxides, "ppm": ppm, "temperature": float(temperature),
            "density": density}


def latin_hypercube(n, d, seed=0):
    """*n* points in ``[0, 1)^d``, one per row and column stratum."""
    rng = np.random.default_rng(seed)
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def design(n=30, seed=7):
    """The library: *n* Latin-hypercube soils then six anchors, as dicts
    (:func:`soil`). Turn one into an MCNP ground with :func:`to_regolith`.

    The hypercube's coordinates map onto rocks: Al2O3 is anticorrelated with
    FeO (``33 - 1.1 FeO``, +-3), TiO2 can be high only where FeO is
    (``0.6 (FeO - 6)``, mare basalts), Th and H are log-uniform, Sm is
    ``3.2 Th`` times ``exp(+-0.6)`` (KREEP's ratio, with the spread that lets
    Sm and Th be told apart), and temperature is uniform.
    """
    u = latin_hypercube(n, len(AXES), seed)
    out = []
    for i, row in enumerate(u):
        lo, hi = AXES["FeO"]
        feo = lo + row[0] * (hi - lo)
        tio2 = row[1] * min(12.0, 0.5 + 0.6 * max(feo - 6.0, 0.0))
        al2o3 = float(np.clip(33.0 - 1.1 * feo + (row[2] - 0.5) * 6.0, 8.0, 32.0))
        th = math.exp(math.log(0.2) + row[3] * math.log(14.0 / 0.2))
        sm = max(1.5, 3.2 * th * math.exp(-0.6 + 1.2 * row[4]))
        h = math.exp(math.log(10.0) + row[5] * math.log(2000.0 / 10.0))
        t = 90.0 + row[6] * 210.0
        out.append(soil(f"emulator {i:02d}", feo, tio2, al2o3, th, sm, h, t))
    out += [
        soil("anchor: Apollo 16 highland", 5.1, 0.54, 27.3, 2.0, 5.5, 50.0, 250.0, k=940),
        soil("anchor: Apollo 11 mare", 15.3, 7.8, 13.6, 2.0, 13.0, 50.0, 250.0, k=1300),
        soil("anchor: Apollo 14 KREEP", 10.4, 1.7, 17.4, 13.0, 28.0, 50.0, 250.0, k=4600),
        soil("anchor: ferroan anorthosite", 3.0, 0.2, 31.0, 0.3, 1.5, 30.0, 250.0),
        soil("anchor: high-Ti mare (Apollo 17)", 17.0, 9.5, 10.5, 1.5, 15.0, 50.0, 250.0),
        soil("anchor: cold wet polar highland", 4.5, 0.4, 28.0, 0.8, 3.0, 1500.0, 95.0),
    ]
    return out


def to_regolith(entry):
    """An mcstudio ``Regolith`` of a library entry, at its temperature."""
    from mcstudio.planetary import Composition, Regolith

    comp = Composition.from_oxides(entry["name"], entry["oxides"], entry["ppm"],
                                   density=entry["density"])
    return Regolith.uniform(comp, temperature=entry["temperature"])


def element_weights(entry):
    """Weight fractions of the elements of a library entry (oxides split)."""
    split = {"SiO2": ("Si", 1, 2), "TiO2": ("Ti", 1, 2), "Al2O3": ("Al", 2, 3),
             "FeO": ("Fe", 1, 1), "MgO": ("Mg", 1, 1), "CaO": ("Ca", 1, 1),
             "Na2O": ("Na", 2, 1), "MnO": ("Mn", 1, 1), "Cr2O3": ("Cr", 2, 3)}
    traces = {k: v * 1e-6 for k, v in entry["ppm"].items()}
    scale = (1.0 - sum(traces.values())) / sum(entry["oxides"].values())
    w = dict(traces)
    for oxide, amount in entry["oxides"].items():
        cation, n_c, n_o = split[oxide]
        mc, mo = n_c * MOLAR_MASS[cation], n_o * MOLAR_MASS["O"]
        share = amount * scale
        w[cation] = w.get(cation, 0.0) + share * mc / (mc + mo)
        w["O"] = w.get("O", 0.0) + share * mo / (mc + mo)
    return w


#: The absorbers whose thermal cross sections are resonances, not 1/v.
REE = ("Gd", "Sm")


def transport_parameters(weights, temperature=250.0):
    """``{sigma_a cm2/g, mean_mass, hydrogen ppm, temperature K, ree_share}``
    of a composition given as element weight fractions. *ree_share* is the
    part of sigma_a that Gd and Sm carry: their resonances sit inside the
    thermal Maxwellian, so the same sigma_a at 2200 m/s absorbs a thermal
    field differently when they carry it than when Fe and Ti do."""
    part = {s: w / MOLAR_MASS[s] * AVOGADRO * SIGMA_ABSORPTION.get(s, 0.0) * 1e-24
            for s, w in weights.items()}
    sa = sum(part.values())
    ss = {s: w / MOLAR_MASS[s] * SIGMA_SCATTER.get(s, 0.0) for s, w in weights.items()
          if s != "H"}
    mean_mass = sum(MOLAR_MASS[s] * v for s, v in ss.items()) / sum(ss.values())
    return {"sigma_a": sa, "mean_mass": mean_mass,
            "hydrogen": 1e6 * weights.get("H", 0.0), "temperature": float(temperature),
            "ree_share": sum(part.get(s, 0.0) for s in REE) / sa}


def features(params):
    """The regressors an emulator fit uses, from :func:`transport_parameters`.

    Scalars give a vector; arrays (one value per pixel) give
    ``(n_features, n)``.
    """
    p = {k: np.asarray(v, dtype=float) for k, v in params.items()}
    lh = np.log(p["hydrogen"] + 10.0)
    ree = p.get("ree_share", np.zeros_like(p["sigma_a"]))
    return np.array([np.ones_like(p["sigma_a"]), np.log(p["sigma_a"]), p["mean_mass"], lh,
                     np.log(p["temperature"] / 250.0), lh ** 2,
                     np.broadcast_to(ree, np.shape(p["sigma_a"]))])


#: Chosen by leave-one-out on the 36-entry library (notes, phase D): ln(H)^2
#: takes the epithermal rate from 7.8 to 2.4 %, the REE share the thermal
#: rate from 5.4 to 4.2 %; ln(sigma_a)^2 and the temperature cross terms do
#: not help.
FEATURE_NAMES = ("1", "ln sigma_a", "<A>", "ln(H + 10 ppm)", "ln(T / 250 K)",
                 "ln(H + 10 ppm)^2", "REE share of sigma_a")


@dataclass
class Emulator:
    """``ln y = features(theta) . coef`` for each output, by least squares.

    *outputs* is ``{name: values}`` over the library; for an element's line
    yield, divide by that element's weight fraction first, so the emulator
    learns the yield *per unit abundance* -- the transport, not the
    composition.
    """

    names: tuple
    coef: np.ndarray
    rms: np.ndarray

    @classmethod
    def fit(cls, params, outputs):
        x = np.array([features(p) for p in params])
        names = tuple(outputs)
        y = np.log(np.array([outputs[k] for k in names]).T)
        # Least squares by SVD: a feature the library does not carry (a zero
        # column) gets the minimum-norm coefficient, zero, and the near
        # collinearity of ln(H + 10) and its square costs nothing.
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        rms = np.sqrt(np.mean((x @ coef - y) ** 2, axis=0))
        return cls(names, coef, rms)

    def predict(self, params):
        """``{name: value}``; *params* may hold arrays, one value per pixel."""
        x = features(params)
        return dict(zip(self.names, np.exp(np.tensordot(self.coef.T, x, axes=1))))

    @classmethod
    def leave_one_out(cls, params, outputs):
        """Relative error of predicting each library entry from the others:
        ``{name: array over entries}``."""
        names = tuple(outputs)
        out = {k: np.zeros(len(params)) for k in names}
        for i in range(len(params)):
            keep = [j for j in range(len(params)) if j != i]
            em = cls.fit([params[j] for j in keep],
                         {k: np.asarray(outputs[k])[keep] for k in names})
            got = em.predict(params[i])
            for k in names:
                out[k][i] = got[k] / outputs[k][i] - 1.0
        return out


def absorption_per_ppm(symbol):
    """cm2/g of thermal absorption that 1 ppm of *symbol* adds."""
    return 1e-6 / MOLAR_MASS[symbol] * AVOGADRO * SIGMA_ABSORPTION[symbol] * 1e-24


def invert_neutrons(emulator, thermal, epithermal, base, temperature, gd_per_sm=1.25,
                    iterations=40):
    """Sm (with Gd = *gd_per_sm* Sm) and H per pixel from the thermal and
    epithermal rates, the rest of the composition known.

    *thermal* and *epithermal* are the measured rates already divided by
    their scale (model = scale x measured is the calibration's job, not
    this function's). *base* is :func:`transport_parameters` of each pixel
    **without** Sm, Gd and H, as arrays. Two equations, two unknowns --
    ``ln sigma_a`` and ``ln(H + 10)`` -- solved by Newton's method with the
    emulator's derivatives, taken numerically (``ln(H + 10)`` enters
    squared and the REE share follows ``sigma_a``). Returns
    ``{"Sm", "H", "sigma_a"}``; Sm comes out negative where the measured
    thermal rate exceeds what the base composition alone allows, which is
    noise or a wrong base, and is returned as is.
    """
    k_sm = absorption_per_ppm("Sm") + gd_per_sm * absorption_per_ppm("Gd")
    i_t, i_e = emulator.names.index("thermal"), emulator.names.index("epithermal")
    c = emulator.coef
    base_sa = np.asarray(base["sigma_a"], float)
    mass = np.asarray(base["mean_mass"], float)
    temp = np.broadcast_to(np.asarray(temperature, float), base_sa.shape)
    targets = np.log(np.stack([np.asarray(thermal, float), np.asarray(epithermal, float)]))
    u = np.log(base_sa)                       # ln sigma_a, starting at no Sm
    v = np.full_like(u, math.log(60.0))       # ln(H + 10), starting at 50 ppm
    def model(u, v):
        sa = np.exp(u)
        x = features({"sigma_a": sa, "mean_mass": mass, "hydrogen": np.exp(v) - 10.0,
                      "temperature": temp, "ree_share": np.clip(1.0 - base_sa / sa, 0.0, 1.0)})
        return np.stack([c[:, i_t] @ x, c[:, i_e] @ x])

    h = 1e-5
    for _ in range(iterations):
        m = model(u, v)
        du = (model(u + h, v) - model(u - h, v)) / (2 * h)
        dv = (model(u, v + h) - model(u, v - h)) / (2 * h)
        r = m - targets
        # 2x2 inverse by hand; a pixel at a turning point (det ~ 0) waits.
        det = du[0] * dv[1] - dv[0] * du[1]
        ok = np.abs(det) > 1e-12
        safe = np.where(ok, det, 1.0)
        step_u = np.where(ok, (dv[1] * r[0] - dv[0] * r[1]) / safe, 0.0)
        step_v = np.where(ok, (du[0] * r[1] - du[1] * r[0]) / safe, 0.0)
        # Backtracking: a pixel takes the longest of 1, 1/2, ... 1/64 of the
        # step that lowers its residual, kept where the library is (H 0-3000
        # ppm, sigma_a from half the base to 0.05 cm2/g).
        now = (r ** 2).sum(0)
        best_u, best_v, best = u, v, now
        for t in 0.5 ** np.arange(7):
            tu = np.clip(u - t * step_u, np.log(0.5 * base_sa), np.log(0.05))
            tv = np.clip(v - t * step_v, np.log(10.0), np.log(3010.0))
            cost = ((model(tu, tv) - targets) ** 2).sum(0)
            take = (cost < best) & (best == now)
            best_u, best_v = np.where(take, tu, best_u), np.where(take, tv, best_v)
            best = np.where(take, cost, best)
        u, v = best_u, best_v
    sigma_a = np.exp(u)
    return {"Sm": (sigma_a - base_sa) / k_sm, "H": np.exp(v) - 10.0, "sigma_a": sigma_a}


#: Photons below this are not in any line yield the emulator learns, MeV:
#: below it the leakage is the regolith's own Compton continuum.
YIELD_EMIN = 0.3


def load_library(directory):
    """The MCNP library ``emu-NN.npz`` in *directory* (written by
    ``analysis/lunar/phaseD_emulator_runs.py``) as ``(entries, params,
    outputs)``.

    *outputs* holds, per entry:

    * ``epithermal``, ``thermal``, ``fast``: LP-NS rates, counts/s (thermal is
      the Sn tube minus the Cd tube, as the mission defines it);
    * ``<El> capture`` and ``<El> other``: the photon current leaving the
      surface above :data:`YIELD_EMIN` that the element made, photons/cm2/s,
      **per unit weight fraction** of the element -- the transport, not the
      abundance;
    * ``bremsstrahlung``, ``annihilation``, ``everything else``: absolute.
    """
    from pathlib import Path

    paths = sorted(Path(directory).glob("emu-*.npz"))
    entries, params, outputs = [], [], {}
    for path in paths:
        with np.load(path) as z:
            weights = dict(zip(z["symbols"].tolist(), z["weights"].tolist()))
            entry = {"name": str(z["name"]), "weights": weights,
                     "temperature": float(z["temperature"]), "path": str(path)}
            rates = dict(zip(z["detectors"].tolist(), z["rates"].tolist()))
            cd = next(v for k, v in rates.items() if "Cd" in k)
            sn = next(v for k, v in rates.items() if "Sn" in k)
            fast = next(v for k, v in rates.items() if "fast" in k)
            out = {"epithermal": cd, "thermal": sn - cd, "fast": fast}
            keep = z["photon_energy"][:-1] >= YIELD_EMIN
            for label, current in zip(z["tag_labels"].tolist(), z["tagged"]):
                total = float(current[keep].sum())
                element = label.split()[0]
                if label.endswith(("capture", "other")):
                    w = weights.get(element, 0.0)
                    out[label] = total / w if w > 0 else np.nan
                else:
                    out[label] = total
        entries.append(entry)
        params.append(transport_parameters(weights, entry["temperature"]))
        for key, value in out.items():
            outputs.setdefault(key, []).append(value)
    return entries, params, {k: np.array(v, float) for k, v in outputs.items()}


__all__ = [
    "AXES",
    "FEATURE_NAMES",
    "SIGMA_ABSORPTION",
    "SIGMA_SCATTER",
    "YIELD_EMIN",
    "Emulator",
    "absorption_per_ppm",
    "design",
    "element_weights",
    "features",
    "invert_neutrons",
    "latin_hypercube",
    "load_library",
    "soil",
    "to_regolith",
    "transport_parameters",
]
