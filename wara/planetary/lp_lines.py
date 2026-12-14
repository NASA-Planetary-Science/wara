"""Th and K from the LP-GRS spectra by line analysis: phase B of the maps.

The route is Lawrence et al. (2000) -- one gamma-ray line per element,
counted in every pixel and turned into an abundance by a *modelled*
sensitivity -- with two changes, each of which removes an assumption the
paper had to make.

**A line fit, not a window.** Lawrence counts everything in 2.5-2.7 MeV and
takes the pixel with the fewest counts as 0 ppm Th (their assumption 2, which
they put at < 0.5 ppm wrong). Here each line is a Gaussian on a polynomial
continuum, fitted in every pixel, so the continuum is measured where it is
and the zero is wherever the line vanishes. The line shape -- one energy
offset and one resolution per fit region -- is measured once, on the
mission's summed spectrum (:func:`fit_shape`), and then held fixed: what is
left per pixel is linear in the counts. Each element's abundance is then a
single row of numbers dotted into a spectrum (:func:`abundance_rows`), and
:func:`~wara.planetary.lp_reduce.project_pixels` averages that row over a
pixel's 32-s records, with the error from their spread.

**A sensitivity from first principles.** Counts per 32 s per ppm =

    32 s  x  line flux at the spacecraft per ppm  x  photopeak area

* the **flux** is Lawrence et al. (2000), appendix A, eq. A5: a uniformly
  radioactive, attenuating Moon seen from height ``h``,
  ``q / (2 mu) [1 - sqrt(1 - (R / (R + h))^2)]``, with ``q`` photons per
  second per gram and ``mu`` the mass attenuation coefficient. The density
  cancels. ``q`` comes from the half-life, the isotopic abundance and the
  line intensity (wara's ``Natural_radiation.csv``; the 208Tl lines times
  the 35.94 % branch that makes 208Tl); ``mu`` from the NIST XCOM/Hubbell-
  Seltzer elemental tables for a representative soil (:data:`LUNAR_SOIL`;
  every lunar soil is within 1.5 % of it at these energies);
* the **photopeak area** is the BGO's full-energy response to an isotropic
  flux, from mcstudio's MCNP model of the instrument
  (:data:`BGO_PHOTOPEAK`; ``analysis/lunar/phaseB_bgo_response.py``).

Lawrence et al. (2000) used ``a eps = 54 cm2 x 0.322`` for their window and
``F = 0.0124 photons/s/cm2/ppm``; :func:`surface_line_flux` reproduces the
second exactly from their constants (a test pins it).

**Interferences** are the other lines of the same chains. The U chain's
214Bi lines sit under both fits and U is not measured here, so it rides on
Th at a fixed ``Th/U`` (3.7, the lunar value; :data:`TH_PER_U`). Th's own
228Ac lines (1.459, 1.588, 1.630 MeV) sit under K: the K row subtracts them
using the pixel's own Th, which stays linear. Cosmic-ray lines (Mg 1.369,
Si 1.779, the 1.634 and 2.754 lines) are free in every pixel.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

#: Seconds per RDR record.
ACCUMULATION_S = 32.0
#: Lunar radius Lawrence et al. (2000) used, km.
MOON_RADIUS_KM = 1738.0
#: Lunar Th/U by mass (KREEP and mare basalts alike, to ~10 %).
TH_PER_U = 3.7
AVOGADRO = 6.02214076e23
YEAR_S = 365.25 * 86400.0
#: Soil Th and K, ppm, at Apollo 11, 12, 14 and 16 and in the feldspathic
#: lunar meteorites (Gillis, Jolliff & Korotev 2004, table 1): the ground
#: truth :func:`instrumental_k` measures a map's K zero against.
SOIL_TH_K = np.array([[1.94, 1120.0], [5.8, 2000.0], [12.7, 4500.0],
                      [2.2, 980.0], [0.37, 220.0]])

#: NIST total mass attenuation coefficients mu/rho, cm2/g (Hubbell & Seltzer,
#: physics.nist.gov/PhysRefData/XrayMassCoef, element tables), at
#: :data:`NIST_ENERGIES` MeV.
NIST_ENERGIES = np.array([1.00, 1.25, 1.50, 2.00, 3.00])
NIST_MU = {
    "O": (6.372e-2, 5.697e-2, 5.185e-2, 4.459e-2, 3.597e-2),
    "Na": (6.100e-2, 5.454e-2, 4.968e-2, 4.282e-2, 3.487e-2),
    "Mg": (6.296e-2, 5.629e-2, 5.129e-2, 4.426e-2, 3.613e-2),
    "Al": (6.146e-2, 5.496e-2, 5.006e-2, 4.324e-2, 3.541e-2),
    "Si": (6.361e-2, 5.688e-2, 5.183e-2, 4.480e-2, 3.678e-2),
    "K": (6.216e-2, 5.556e-2, 5.068e-2, 4.399e-2, 3.666e-2),
    "Ca": (6.388e-2, 5.709e-2, 5.207e-2, 4.524e-2, 3.780e-2),
    "Ti": (5.891e-2, 5.263e-2, 4.801e-2, 4.180e-2, 3.512e-2),
    "Fe": (5.995e-2, 5.350e-2, 4.883e-2, 4.265e-2, 3.621e-2),
}

_OXIDES = {"SiO2": ("Si", 1, 28.0855), "Al2O3": ("Al", 2, 26.9815),
           "CaO": ("Ca", 1, 40.078), "FeO": ("Fe", 1, 55.845),
           "MgO": ("Mg", 1, 24.305), "TiO2": ("Ti", 1, 47.867),
           "Na2O": ("Na", 2, 22.9898), "K2O": ("K", 2, 39.0983)}
_O_PER = {"SiO2": 2, "Al2O3": 3, "CaO": 1, "FeO": 1, "MgO": 1, "TiO2": 2,
          "Na2O": 1, "K2O": 1}


def oxide_composition(oxides):
    """Element mass fractions (summing to 1) from oxide wt %."""
    out = {"O": 0.0}
    for ox, w in oxides.items():
        el, n, m = _OXIDES[ox]
        mol = n * m + _O_PER[ox] * 15.999
        out[el] = out.get(el, 0.0) + w * n * m / mol
        out["O"] += w * _O_PER[ox] * 15.999 / mol
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


#: A representative lunar soil, between the feldspathic highlands and the
#: maria (oxide wt %). The attenuation at 1-3 MeV moves < 1.5 % between them.
LUNAR_SOIL = oxide_composition({"SiO2": 45.0, "Al2O3": 22.0, "CaO": 13.5,
                                "FeO": 9.0, "MgO": 8.0, "TiO2": 1.0,
                                "Na2O": 0.45, "K2O": 0.12})


def mass_attenuation(energy, composition=None):
    """mu/rho (cm2/g) of *composition* at *energy* MeV (1-3 MeV).

    Log-log interpolation in the NIST elemental table, mixed by mass.
    """
    comp = LUNAR_SOIL if composition is None else composition
    e = np.asarray(energy, float)
    if np.any(e < NIST_ENERGIES[0] - 1e-9) or np.any(e > NIST_ENERGIES[-1] + 1e-9):
        raise ValueError("mass_attenuation covers 1-3 MeV")
    le = np.log(NIST_ENERGIES)
    mu = sum(w * np.exp(np.interp(np.log(e), le, np.log(NIST_MU[el])))
             for el, w in comp.items())
    return mu / sum(comp.values())


def surface_line_flux(production, mu, altitude_km=100.0,
                      radius_km=MOON_RADIUS_KM):
    """Unscattered line flux at the spacecraft, photons / cm2 / s.

    *production* is photons / s per gram of regolith, *mu* the mass
    attenuation (cm2/g). Lawrence et al. (2000), eq. A5: a sphere that emits
    uniformly through its depth, integrated over the visible cap.
    """
    s = radius_km / (radius_km + np.asarray(altitude_km, float))
    return production / (2.0 * mu) * (1.0 - np.sqrt(1.0 - s * s))


#: Full-energy peak of the LP BGO for an isotropic flux, cm2 (counts / s per
#: photon / cm2 / s), from mcstudio's MCNP model of the instrument at 2e6
#: histories each (analysis/lunar/phaseB_bgo_response.py; statistical error
#: < 0.3 %).
BGO_PHOTOPEAK = np.array([
    (1.0, 31.81), (1.1, 30.58), (1.2, 29.40), (1.3, 28.45), (1.4, 27.51),
    (1.4608, 27.00), (1.5, 26.64), (1.6, 25.84), (1.7, 25.06), (1.8, 24.39),
    (1.9, 23.84), (2.0, 23.23), (2.1, 22.77), (2.2, 22.36), (2.3, 21.95),
    (2.4, 21.56), (2.5, 21.17), (2.6, 20.84), (2.6145, 20.79), (2.7, 20.50),
    (2.8, 20.25), (2.9, 20.03), (3.0, 19.78)])


def photopeak_area(energy):
    """The BGO's photopeak area (cm2) at *energy* MeV, 1-3 MeV."""
    return np.interp(energy, BGO_PHOTOPEAK[:, 0], BGO_PHOTOPEAK[:, 1])


#: The LP GRS's photopeak area for the Moon's uncollided line flux, by
#: latitude, cm2: ``(latitude deg, at 2.6145 MeV, at 1.4608 MeV)``. The full
#: instrument -- the BC-454 veto at 55 keV and the phototubes fitted to the
#: ground calibration (Feldman et al. 2004, figs. 9-10) -- in parallel beams
#: from 21 directions, averaged over the lunar disc at 100 km (uniform
#: radiance, as eq. A5 has it) with nadir at cosine ``-+sin(lat)`` to the
#: axis, and over the two spin orientations: the even part, which the
#: orientation correction (phase A) leaves. Symmetric in latitude.
#: ``analysis/lunar/phaseC_angular_response.py`` (2e5 photons a beam,
#: statistical error < 0.7 %); lab notes, phase C step 6.
GRS_LINE_AREA = np.array([
    (0, 20.344, 26.770), (5, 20.325, 26.738), (10, 20.273, 26.651),
    (15, 20.195, 26.522), (20, 20.099, 26.362), (25, 19.992, 26.184),
    (30, 19.880, 26.001), (35, 19.772, 25.828), (40, 19.675, 25.674),
    (45, 19.594, 25.549), (50, 19.526, 25.449), (55, 19.472, 25.373),
    (60, 19.433, 25.323), (65, 19.407, 25.296), (70, 19.395, 25.289),
    (75, 19.392, 25.291), (80, 19.391, 25.295), (85, 19.391, 25.296),
    (90, 19.391, 25.296)])
_LINE_AREA_E = (2.6145, 1.4608)


def direction_factor(element, latitude):
    """How much the full instrument, seen from orbit, changes the isotropic
    sensitivity: :data:`GRS_LINE_AREA` at *latitude* over
    :data:`BGO_PHOTOPEAK` at the element's line (``"Th"`` 2.6145 MeV,
    ``"K"`` 1.4608 MeV). Divide an isotropic abundance by it."""
    column = 1 if element == "Th" else 2
    energy = _LINE_AREA_E[column - 1]
    lat = np.abs(np.asarray(latitude, float))
    return np.interp(lat, GRS_LINE_AREA[:, 0], GRS_LINE_AREA[:, column]) / photopeak_area(energy)


def with_direction(th, k, k_line, latitude):
    """Th and K with the direction-resolved sensitivity, from the isotropic
    ones: ``(th, k)``.

    Th scales by ``1 / f_Th``. K does not simply scale: its row is the 40K
    line *minus* what Th's chain puts in the K region (``beta * Th``), and
    the two sides change by different factors. *k_line* is the 40K line's
    amplitude alone, ``k + beta * th``, so ``k = k_line / f_K - beta th /
    f_Th``, both chains' K-region lines taking K's factor.
    """
    f_th = direction_factor("Th", latitude)
    f_k = direction_factor("K", latitude)
    th, k, k_line = (np.asarray(x, float) for x in (th, k, k_line))
    return th / f_th, k_line / f_k - (k_line - k) / f_th


_CHAIN_BRANCH = {"208Tl": 0.3594}   # 212Bi -> 208Tl; every other member ~1


@lru_cache(maxsize=1)
def _natural_lines():
    path = Path(__file__).resolve().parents[1] / "nuclear-data" / "Natural_radiation.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return tuple((r["Info"], r["Isotope"], float(r["Energy (keV)"]) / 1000.0,
                      float(r["Intensity (%)"]) / 100.0) for r in csv.DictReader(f))


@dataclass(frozen=True)
class Emitter:
    """A natural radioactive element: the parent and its chain's lines."""

    element: str
    chain: str            # the "Info" tag in Natural_radiation.csv
    molar_mass: float     # g/mol of the element
    isotopic: float       # atom fraction of the parent in the element
    half_life_y: float

    def lines(self, lo=0.0, hi=math.inf, min_intensity=0.005):
        """``[(energy MeV, photons per parent decay)]`` in ``[lo, hi]``."""
        out = []
        for info, iso, e, i in _natural_lines():
            if info == self.chain and lo <= e <= hi:
                i *= _CHAIN_BRANCH.get(iso, 1.0)
                if i >= min_intensity:
                    out.append((e, i))
        return sorted(out)

    def decays_per_gram(self):
        """Parent decays / s per gram of regolith per ppm of the element."""
        atoms = 1e-6 * AVOGADRO / self.molar_mass * self.isotopic
        return atoms * math.log(2.0) / (self.half_life_y * YEAR_S)

    def counts_per_ppm(self, energy, intensity, altitude_km=100.0,
                       composition=None, seconds=ACCUMULATION_S):
        """Photopeak counts per record per ppm, for one line."""
        q = self.decays_per_gram() * intensity
        flux = surface_line_flux(q, mass_attenuation(energy, composition),
                                 altitude_km)
        return seconds * flux * photopeak_area(energy)


THORIUM = Emitter("Th", "Nat-232Th", 232.0381, 1.0, 1.40e10)
URANIUM = Emitter("U", "Nat-238U", 238.0289, 0.992742, 4.468e9)
POTASSIUM = Emitter("K", "Nat-40K", 39.0983, 1.17e-4, 1.248e9)


@dataclass(frozen=True)
class LineShape:
    """Where lines sit and how wide they are, in one fit region.

    A line of true energy ``E`` appears at ``E + offset`` with
    ``FWHM = resolution * sqrt(E)`` (MeV) -- the BGO's scaling.
    """

    offset: float
    resolution: float

    def sigma(self, energy):
        return self.resolution * np.sqrt(energy) / 2.354820045

    def gaussian(self, channels, energy, width):
        """Counts per channel of a unit-area line at true *energy*."""
        mu, s = energy + self.offset, self.sigma(energy)
        return width * np.exp(-0.5 * ((channels - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))


@dataclass(frozen=True)
class LineRegion:
    """A fit region: the emitter it measures and the lines free beside it."""

    name: str
    lo: float
    hi: float
    emitter: Emitter
    free: dict = field(default_factory=dict)
    order: int = 2


#: Th: the 2.614 MeV line of 208Tl, the 2.754 MeV line beside it, on a
#: straight continuum. A quadratic continuum takes 2.5x the error for no
#: change in scale (notes, phase B: the region scan).
TH_REGION = LineRegion("Th", 2.40, 2.95, THORIUM, {"2.754": 2.754}, order=1)
#: K: the 1.461 MeV line of 40K between the Mg 1.369 and Si 1.779 inelastic
#: lines, on a quadratic continuum.
K_REGION = LineRegion("K", 1.25, 1.95, POTASSIUM,
                      {"Mg 1.369": 1.3686, "Si 1.779": 1.7790})


def emitter_template(emitter, region, shape, energy, altitude_km=100.0,
                     composition=None, th_per_u=TH_PER_U):
    """Counts per channel per record per ppm of *emitter*, in *region*.

    Every line of the chain that reaches the region (3 sigma), each at its
    own modelled sensitivity. For Th, the U chain rides along at
    ``U = Th / th_per_u``.
    """
    e = np.asarray(energy, float)
    width = float(np.median(np.diff(e)))
    pad = 3 * shape.sigma(region.hi)
    out = np.zeros_like(e)
    parts = [(emitter, 1.0)]
    if emitter is THORIUM and th_per_u:
        parts.append((URANIUM, 1.0 / th_per_u))
    for em, scale in parts:
        for line_e, inten in em.lines(max(region.lo - pad, 1.0),
                                      min(region.hi + pad, 3.0)):
            c = em.counts_per_ppm(line_e, inten, altitude_km, composition)
            out += scale * c * shape.gaussian(e, line_e, width)
    return out


def _design(region, shape, energy, templates):
    e = np.asarray(energy, float)
    sel = (e >= region.lo) & (e < region.hi)
    width = float(np.median(np.diff(e)))
    cols = [t[sel] for t in templates]
    cols += [shape.gaussian(e[sel], le, width) for le in region.free.values()]
    x = (e[sel] - 0.5 * (region.lo + region.hi)) / (region.hi - region.lo)
    cols += [x ** k for k in range(region.order + 1)]
    return sel, np.column_stack(cols)


def _projector(design, weights):
    w = np.asarray(weights, float)
    a = design * w[:, None]
    return np.linalg.solve(design.T @ a, a.T)          # (k, channels)


def fit_shape(energy, spectrum, region, interferences=(), variance=None,
              start=(0.0, 0.11), altitude_km=100.0):
    """Measure a region's :class:`LineShape` on a spectrum where it shows.

    Offset and resolution are the only nonlinear parameters; for each trial
    the emitter template, the *interferences* (other emitters, free
    amplitude here), the free lines and the continuum are solved linearly,
    weighted by ``1 / variance`` (default: the spectrum itself, Poisson).
    Returns ``(shape, chi2/dof)``; chi2 is meaningful only with a true
    *variance*.

    The spectrum should be one in which the line stands out: on the mission
    sum, mostly highland, the Th peak is a few % of the continuum and the
    offset wanders by tens of keV with the region chosen. :func:`contrast`
    gives a better one.
    """
    from scipy.optimize import least_squares

    e = np.asarray(energy, float)
    y = np.asarray(spectrum, float)
    v = np.abs(y) if variance is None else np.asarray(variance, float)

    def resid(p):
        shape = LineShape(*p)
        tmpl = [emitter_template(em, region, shape, e, altitude_km)
                for em in (region.emitter, *interferences)]
        sel, d = _design(region, shape, e, tmpl)
        w = 1.0 / np.maximum(v[sel], 1e-12)
        coef = _projector(d, w) @ y[sel]
        return (y[sel] - d @ coef) * np.sqrt(w)

    fit = least_squares(resid, start, x_scale=(0.01, 0.01),
                        bounds=((-0.1, 0.03), (0.1, 0.3)))
    dof = max(len(fit.fun) - len(start), 1)
    return LineShape(*fit.x), float(fit.fun @ fit.fun / dof)


def fit_region(energy, spectrum, region, shape, interferences=(),
               variance=None, altitude_km=100.0):
    """Fit one spectrum in *region* with a fixed *shape*; its parts.

    Returns ``(energy, {component: curve}, {component: coefficient})`` over
    the region's channels. The emitter's coefficient is in ppm (its template
    is per ppm), the interferences' too, free lines in counts, and the
    continuum is one curve. For plotting a fit and for checking one pixel.
    """
    e = np.asarray(energy, float)
    y = np.asarray(spectrum, float)
    v = np.abs(y) if variance is None else np.asarray(variance, float)
    ems = (region.emitter, *interferences)
    tmpl = [emitter_template(em, region, shape, e, altitude_km) for em in ems]
    sel, d = _design(region, shape, e, tmpl)
    coef = _projector(d, 1.0 / np.maximum(v[sel], 1e-12)) @ y[sel]
    names = [em.element for em in ems] + list(region.free)
    parts = {nm: d[:, i] * coef[i] for i, nm in enumerate(names)}
    k = len(names)
    parts["continuum"] = d[:, k:] @ coef[k:]
    return e[sel], parts, dict(zip(names, coef[:k]))


def contrast_groups(n, rate, high=0.05, low=0.5, min_records=30):
    """Indices of the brightest and faintest pixels, ``(top, bottom)``.

    *rate* ranks the pixels: the top *high* fraction and the bottom *low*
    fraction, among pixels with *min_records* records or more.
    """
    ok = np.flatnonzero((np.asarray(n) >= min_records) & np.isfinite(rate))
    order = ok[np.argsort(np.asarray(rate)[ok])]
    return (order[-max(1, int(high * len(order))):],
            order[:max(1, int(low * len(order)))])


def group_mean(values, n, index, var=None):
    """Record-weighted mean of *values* over the pixels *index*.

    With *var* (per-pixel variances of the means) also returns the
    variance of the group mean: ``(mean, variance)``.
    """
    w = np.asarray(n, float)[index]
    v = np.asarray(values)[index]
    shape = (-1,) + (1,) * (v.ndim - 1)
    m = (v * w.reshape(shape)).sum(0) / w.sum()
    if var is None:
        return m
    return m, (np.asarray(var)[index] * w.reshape(shape) ** 2).sum(0) / w.sum() ** 2


def instrumental_k(th, k, weights=None, rank=None, bins=40, th_max=4.0, soils=SOIL_TH_K):
    """The constant K a map carries that is not the Moon's, ppm.

    The 1.461 MeV line is also made by 40K in the instrument itself (the
    photomultiplier glass, most likely), which adds the same count rate
    everywhere. Lunar K and Th follow one line from the feldspathic
    meteorites to KREEP; *soils* (Th, K) fix it. The map's own K-Th line,
    over pixels with ``Th < th_max`` (where it is a line), has the same slope
    if the map's two scales agree, and an intercept higher by the
    instrumental K.

    A straight fit of K on a noisy Th flattens the slope and lifts the
    intercept (regression dilution). Given *rank* -- an independent map of
    the same pixels, e.g. another team's Th -- the pixels are grouped into
    *bins* quantiles of it and the line goes through the group means instead,
    where the noise of *th* averages out without selecting on it. Returns
    ``(offset, (map intercept, slope), (soil intercept, slope))``.
    """
    th, k = np.asarray(th, float), np.asarray(k, float)
    w = np.ones_like(th) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(th) & np.isfinite(k)
    if rank is not None:
        r = np.asarray(rank, float)
        ok &= np.isfinite(r)
        edges = np.quantile(r[ok], np.linspace(0.0, 1.0, bins + 1))
        group = np.clip(np.searchsorted(edges, r[ok], side="right") - 1, 0, bins - 1)
        ww = np.bincount(group, w[ok], bins)
        keep = ww > 0
        x = np.bincount(group, w[ok] * th[ok], bins)[keep] / ww[keep]
        y = np.bincount(group, w[ok] * k[ok], bins)[keep] / ww[keep]
        ww = ww[keep]
    else:
        x, y, ww = th[ok], k[ok], w[ok]
    use = x < th_max
    slope, intercept = np.polyfit(x[use], y[use], 1, w=np.sqrt(ww[use]))
    s_slope, s_intercept = np.polyfit(soils[:, 0], soils[:, 1], 1)
    return (float(intercept - s_intercept), (float(intercept), float(slope)),
            (float(s_intercept), float(s_slope)))


def contrast(mean, var, n, rate, high=0.05, low=0.5, min_records=30):
    """Mean spectrum of the brightest pixels minus that of the faintest.

    *rate* ranks the pixels (e.g. their 2.5-2.7 MeV window rate): the top
    *high* fraction minus the bottom *low* fraction, among pixels with
    *min_records* or more (:func:`contrast_groups`). In the difference the
    continuum the two share cancels and the radioactive lines stand on a
    residue of a few % -- the spectrum :func:`fit_shape` needs. Returns
    ``(difference, variance)``.
    """
    top, bottom = contrast_groups(n, rate, high, low, min_records)
    m1, v1 = group_mean(mean, n, top, var)
    m0, v0 = group_mean(mean, n, bottom, var)
    return m1 - m0, v1 + v0


def abundance_rows(energy, weights, th_shape, k_shape, altitude_km=100.0,
                   composition=None, th_per_u=TH_PER_U, th_region=TH_REGION,
                   k_region=K_REGION, k_line=False):
    """The two rows that turn one spectrum into ``(Th ppm, K ppm)``.

    Th: the emitter template's coefficient in the Th region. K: the 40K
    coefficient in the K region minus what Th's own chain (228Ac, and U by
    ratio) puts there, ``beta * Th`` -- folded into the row, so the K row is
    still one linear functional of the spectrum. *weights* (per channel,
    e.g. 1 / the mean spectrum) set the least-squares weighting. With
    *k_line*, a third row: the 40K line alone, before Th's share comes off
    (what :func:`with_direction` needs).
    """
    e = np.asarray(energy, float)
    w = np.asarray(weights, float)
    rows = np.zeros((2, len(e)))
    t_th = emitter_template(THORIUM, th_region, th_shape, e, altitude_km,
                            composition, th_per_u)
    sel, d = _design(th_region, th_shape, e, [t_th])
    rows[0, sel] = _projector(d, w[sel])[0]
    t_k = emitter_template(POTASSIUM, k_region, k_shape, e, altitude_km,
                           composition)
    t_thk = emitter_template(THORIUM, k_region, k_shape, e, altitude_km,
                             composition, th_per_u)
    sel, d = _design(k_region, k_shape, e, [t_k])
    pk = np.zeros(len(e))
    pk[sel] = _projector(d, w[sel])[0]
    beta = float(pk @ t_thk)
    rows[1] = pk - beta * rows[0]
    return np.vstack([rows, pk]) if k_line else rows


@dataclass
class LineAbundances:
    """Per-pixel Th and K (ppm) with errors, and how they were made."""

    bounds: np.ndarray
    th: np.ndarray
    th_err: np.ndarray
    k: np.ndarray
    k_err: np.ndarray
    n: np.ndarray
    shapes: dict
    rows: np.ndarray
    periods: tuple
    #: Whether the direction-resolved sensitivity (:func:`with_direction`)
    #: is in.
    direction: bool = False

    def as_map(self, element):
        from .lp_mission import PixelTable

        v, s = (self.th, self.th_err) if element == "Th" else (self.k, self.k_err)
        return PixelTable(self.bounds).as_map(
            v, f"{element} (line fit)", "ppm", sigma=s,
            source="LP-L-GRS-3-RDR, wara phase B (line fit, modelled sensitivity)")


def line_abundances(mission, bounds, energy, orientation=None,
                    periods=("high1", "high2"), altitude_km=100.0,
                    composition=None, th_per_u=TH_PER_U, min_records=10,
                    direction=False):
    """Th and K maps on *bounds* from the mission's spectra.

    1. :func:`~wara.planetary.lp_reduce.reduce_pixels` for the pixel means;
    2. each region's :class:`LineShape` (:func:`fit_shape`) on the
       :func:`contrast` of the pixels ranked by their 2.5-2.7 MeV rate --
       the data's own Th-rich minus Th-poor, no outside map involved;
    3. :func:`abundance_rows`, weighted by the mission-summed spectrum;
    4. :func:`~wara.planetary.lp_reduce.project_pixels` for values and the
       record-spread errors;
    5. with *direction*, the full instrument's sensitivity by latitude
       (:func:`with_direction`); errors scale with the line's own factor.
    """
    from .lp_reduce import project_pixels, reduce_pixels

    e = np.asarray(energy, float)
    red = reduce_pixels(mission, bounds, e, orientation, periods)
    ok = red.n >= min_records
    total = (red.mean[ok] * red.n[ok, None]).sum(0) / red.n[ok].sum()
    rate, _ = red.window(2.5, 2.7)
    diff, dvar = contrast(red.mean, red.var, red.n, rate,
                          min_records=min_records)
    th_shape, _ = fit_shape(e, diff, TH_REGION, variance=dvar,
                            altitude_km=altitude_km)
    k_shape, _ = fit_shape(e, diff, K_REGION, (THORIUM,), variance=dvar,
                           altitude_km=altitude_km)
    rows = abundance_rows(e, 1.0 / np.maximum(total, 1e-9), th_shape, k_shape,
                          altitude_km, composition, th_per_u, k_line=direction)
    mean, err, n = project_pixels(mission, bounds, e, rows, orientation, periods)
    bad = n < min_records
    mean[bad] = np.nan
    err[bad] = np.nan
    th, k = mean[:, 0], mean[:, 1]
    th_err, k_err = err[:, 0], err[:, 1]
    if direction:
        b = np.asarray(bounds, float)
        lat = 0.5 * (b[:, 0] + b[:, 1])
        th, k = with_direction(th, k, mean[:, 2], lat)
        th_err = th_err / direction_factor("Th", lat)
        k_err = k_err / direction_factor("K", lat)
        rows = rows[:2]
    return LineAbundances(np.asarray(bounds), th, th_err, k, k_err, n,
                          {"Th": th_shape, "K": k_shape}, rows, tuple(periods),
                          direction)


__all__ = [
    "ACCUMULATION_S",
    "BGO_PHOTOPEAK",
    "GRS_LINE_AREA",
    "K_REGION",
    "LUNAR_SOIL",
    "MOON_RADIUS_KM",
    "NIST_MU",
    "POTASSIUM",
    "SOIL_TH_K",
    "THORIUM",
    "TH_PER_U",
    "TH_REGION",
    "URANIUM",
    "Emitter",
    "LineAbundances",
    "LineRegion",
    "LineShape",
    "abundance_rows",
    "contrast",
    "contrast_groups",
    "direction_factor",
    "emitter_template",
    "fit_region",
    "fit_shape",
    "group_mean",
    "instrumental_k",
    "line_abundances",
    "mass_attenuation",
    "oxide_composition",
    "photopeak_area",
    "surface_line_flux",
    "with_direction",
]
