"""Reduction checks and corrections for the LP-GRS time series (plan phase A).

The RDR (LP-L-GRS-3-RDR) is described by Lawrence et al. (2004, JGR 109,
E07S05): dead time, gain (to the 0.478/6.129 MeV references of 16 Jan 1998),
the GCR flux (the 6.13 MeV rate poleward of 85 N, smoothed over 3 h) and the
Moon's solid angle (their eq. 6) are corrected, and the spin-flip, Leonid and
moderate-proton-event periods are left out. Its label also lists orientation,
but the paper applies that "latitude correction" only to a subset used for
the energy-band Th and Fe analyses. Our reduction therefore starts by
*testing* each correction, and applies only what is missing:

* :func:`line_centroid`, :func:`daily_lines` -- the gain: line positions
  day by day (0.511, 1.46, 2.61, 6.13, 7.63 MeV);
* :func:`daily_windows` -- the GCR normalisation: the polar 6.13 MeV rate
  (the team's monitor) and the 7-8.5 MeV continuum over the mission;
* :func:`moon_solid_angle`, :func:`height_factor` -- the Moon's solid
  angle (a sphere, R = 1738 km, normalised to 100 km). The RDR corrects
  ``S`` as ``[S - (1 - W0) S_cruise] / W0`` with ``W0 = W(h) / W(100)``: the
  rate above the cruise spectrum is taken to scale with the solid angle;
* :func:`compare_level1` -- binned RDR against the team's Level-1 5-deg
  spectra, pixel by pixel, with the scale between them and the residual
  in units of the combined error;
* :func:`fit_orientation` -- the orientation (spin-axis) response, which
  the RDR does **not** carry despite its label: it is measured from the
  1998-10-06 spin flip, see below.

Orientation. LP spun about an axis near the ecliptic normal, so in its
polar orbit the angle between nadir and the spin axis follows latitude: the
GRS on its boom sees the Moon side-on at the equator and nearer end-on over
the poles, through a different part of the spacecraft in each hemisphere.
With the axis to ecliptic north (high1), gamma rays from northern latitudes
cross the thick part of the anticoincidence shield and read low; from the
south they pass only the photomultiplier end and read high (Lawrence et al.
2004, sec. 3.3.5). Our fit agrees: 0.968 at 75 N and 1.033 at 75 S, 2.6 MeV.
The count rate is ``S(lat, lon) * r(lat)``. The flip reversed the axis, so
after it ``r(lat)`` became ``r(-lat)``. At the same pixel, then,
``ln(high1 / high2) = ln r(lat) - ln r(-lat)``: twice the *odd* part of
``ln r``, measured with the surface cancelled. The even part cannot be
separated from latitude trends in composition this way and is left at
zero; the team's Th/K latitude polynomial (SIS V001-V003) has one of about
2 % at the poles. The low-altitude phase flew after the flip; its odd part
is taken from ``low / high1`` once high1's own is known.

Everything streams the memory-mapped mission cache
(:class:`wara.planetary.lp_mission.LPGrsMission`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lp_mission import PERIODS, PixelTable, group_sum

R_MOON_SIS_KM = 1738.0       # the SIS V002 height correction's radius

#: Lines whose positions track the gain: (energy MeV, half-width MeV).
GAIN_LINES = {"e+e- 0.511": (0.511, 0.09), "K 1.46": (1.461, 0.13),
              "Th 2.61": (2.614, 0.20), "O 6.13": (6.129, 0.35),
              "Fe 7.63": (7.631, 0.30)}

#: The windows of the reduction checks, MeV.
WINDOWS = {"0.3-1": (0.3, 1.0), "K 1.3-1.5": (1.3, 1.5),
           "Th 2.4-2.8": (2.4, 2.8), "O 5.9-6.4": (5.9, 6.4),
           "7-8.5": (7.0, 8.5), "0.3-8.5": (0.3, 8.5)}


def moon_solid_angle(h_km, radius_km=R_MOON_SIS_KM):
    """Fraction of a half sphere filled by the Moon seen from height *h*.

    ``Omega / 2 pi = 1 - cos(theta)``, ``sin(theta) = R / (R + h)``: the
    SIS V002 form. 0.675 at 100 km, 0.817 at 30 km.
    """
    s = radius_km / (radius_km + np.asarray(h_km, float))
    return 1.0 - np.sqrt(1.0 - s * s)


def height_factor(h_km, ref_km=100.0, radius_km=R_MOON_SIS_KM):
    """Multiplier taking a rate measured at *h* to the reference height."""
    return (moon_solid_angle(ref_km, radius_km)
            / moon_solid_angle(h_km, radius_km))


def line_centroid(spectrum, energy, e0, half_width):
    """Centroid (MeV) of the line near *e0* above a straight background.

    The background is the line through the mean of the three channels at
    each end of ``[e0 - half_width, e0 + half_width]``. Works on one
    spectrum or on rows of a 2D array. NaN where the net area is not
    positive.
    """
    spec = np.atleast_2d(np.asarray(spectrum, float))
    sel = (energy > e0 - half_width) & (energy < e0 + half_width)
    x, y = np.asarray(energy)[sel], spec[:, sel]
    y0, y1 = y[:, :3].mean(1), y[:, -3:].mean(1)
    x0, x1 = x[:3].mean(), x[-3:].mean()
    bg = y0[:, None] + (y1 - y0)[:, None] * (x - x0) / (x1 - x0)
    net = y - bg
    area = net.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(area > 0, (net * x).sum(1) / area, np.nan)
    return c if np.ndim(spectrum) > 1 else c[0]


def _days(mission, mask):
    d = np.floor(mission.t).astype(np.int64)
    d0 = d.min()
    g = d - d0
    if mask is not None:
        g = np.where(mask, g, -1)
    return g, d0, int(d.max() - d0 + 1)


def daily_spectra(mission, mask=None):
    """Mean spectrum per calendar day: ``(days, spectra, n)``; *days* in
    ``t`` units (day start), rows with ``n == 0`` dropped."""
    g, d0, n_days = _days(mission, mask)
    sums, n = group_sum(mission, g, n_days)
    keep = n > 0
    return (np.arange(n_days)[keep] + d0, sums[keep] / n[keep, None],
            n[keep])


def daily_lines(mission, energy, lines=None, mask=None, min_records=200):
    """Line centroids of each day's mean spectrum.

    Returns ``(days, {name: centroids})``. Days with fewer than
    *min_records* records are dropped.
    """
    lines = GAIN_LINES if lines is None else lines
    days, spec, n = daily_spectra(mission, mask)
    ok = n >= min_records
    return days[ok], {k: line_centroid(spec[ok], energy, e0, w)
                      for k, (e0, w) in lines.items()}


def daily_windows(mission, energy, windows=None, mask=None, min_records=50):
    """Mean window rates per day: ``(days, {name: rate}, n)``."""
    windows = WINDOWS if windows is None else windows
    days, spec, n = daily_spectra(mission, mask)
    ok = n >= min_records
    e = np.asarray(energy)
    out = {k: spec[ok][:, (e >= lo) & (e < hi)].sum(1)
           for k, (lo, hi) in windows.items()}
    return days[ok], out, n[ok]


@dataclass
class Level1Comparison:
    """Binned RDR against Level-1 for one period, per 5-deg pixel."""

    period: str
    window: tuple             # (lo, hi) MeV
    ours: np.ndarray          # mean counts / 32 s
    ours_err: np.ndarray      # error of that mean
    level1: np.ndarray
    level1_err: np.ndarray
    n_ours: np.ndarray        # records per pixel
    n_level1: np.ndarray
    scale: float              # level1 / ours, error-weighted over good pixels

    @property
    def good(self):
        return ((self.n_ours >= 20) & (self.n_level1 >= 20)
                & np.isfinite(self.level1_err) & (self.level1_err > 0))

    @property
    def z(self):
        """(Level-1 - scale x ours) / combined error, per pixel."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return ((self.level1 - self.scale * self.ours)
                    / np.hypot(self.level1_err, self.scale * self.ours_err))


def compare_level1(mission, level1, window, mask=None):
    """Bin the RDR like *level1* (a :class:`Level1Spectra`) and compare one
    energy window pixel by pixel.

    Our error is the spread of the per-record window rates in a pixel over
    the square root of their number; Level-1's is its archived spread over
    ``sqrt(Nspectra)``. The scale is fitted on the good pixels by weighted
    least squares; :attr:`Level1Comparison.z` is then distributed as N(0, 1)
    if the two agree up to that one factor *within statistics*.
    """
    period = level1.period
    m = mission.period(period) if mask is None else (mask & mission.period(period))
    tab = PixelTable(level1.bounds)
    lo, hi = window
    rate = mission.window(level1.energy, lo, hi, mask=m)
    idx = np.flatnonzero(m)
    pix = tab.assign(mission.lat[idx], mission.lon[idx])
    ok = pix >= 0
    n = np.bincount(pix[ok], minlength=len(tab)).astype(float)
    s1 = np.bincount(pix[ok], rate[ok], len(tab))
    s2 = np.bincount(pix[ok], rate[ok] ** 2, len(tab))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        var = np.maximum(s2 / n - mean ** 2, 0.0) * n / np.maximum(n - 1, 1)
        err = np.sqrt(var / n)
    l1, l1_err = level1.window_rate(lo, hi)
    c = Level1Comparison(period, (lo, hi), mean, err, l1, l1_err, n,
                         np.asarray(level1.n_spectra, float), np.nan)
    g = c.good
    w = 1.0 / l1_err[g] ** 2
    c.scale = float((w * l1[g] * mean[g]).sum() / (w * mean[g] ** 2).sum())
    return c


#: Energy bands (MeV) in which the orientation response is fitted.
ORIENTATION_BANDS = ((0.3, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.05),
                     (1.05, 1.35), (1.35, 1.7), (1.7, 2.1), (2.1, 2.6),
                     (2.6, 3.2), (3.2, 4.0), (4.0, 5.0), (5.0, 6.0),
                     (6.0, 7.0), (7.0, 8.5))


@dataclass
class OrientationResponse:
    """Odd part of ``ln r(lat, E)`` per period, as odd polynomials in
    ``sin(lat)`` whose coefficients vary with energy.

    ``coef[period]`` is ``(n_bands, n_odd)`` for powers 1, 3, 5, ...;
    ``bands`` the energy bands they were fitted in.
    """

    bands: tuple
    coef: dict
    degree: int = 5

    @property
    def band_centers(self):
        return np.array([(a + b) / 2 for a, b in self.bands])

    def log_response(self, period, lat, energy):
        """``ln r`` (odd part) at each (lat, energy): ``(len(lat), len(energy))``."""
        x = np.sin(np.radians(np.atleast_1d(np.asarray(lat, float))))
        e = np.atleast_1d(np.asarray(energy, float))
        c = np.array([np.interp(e, self.band_centers, self.coef[period][:, k])
                      for k in range(self.coef[period].shape[1])])   # (n_odd, nE)
        powers = np.arange(1, self.degree + 1, 2)
        return (x[:, None, None] ** powers[None, :, None] * c[None]).sum(1)

    def correction(self, period, lat, energy):
        """Multiplier that removes the response: ``exp(-ln r)``."""
        return np.exp(-self.log_response(period, lat, energy))


def _odd_fit(x, y, w, degree):
    """Least-squares fit of y on all powers 0..degree of x, odd ones returned."""
    a = np.vander(x, degree + 1, increasing=True)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    return coef[1::2]


def fit_orientation(mission, level1_bounds, energy, bands=ORIENTATION_BANDS,
                    degree=5, min_records=20):
    """Measure the orientation response from the spin flip.

    Bins high1, high2 and low into the pixels of *level1_bounds*, then per
    energy band fits ``ln(high1 / high2)`` and ``ln(low / high1)`` with a
    full polynomial in ``sin(lat)`` and keeps the odd part:

    * high1: ``f = odd / 2``; high2: ``-f`` (the flip);
    * low: ``odd(ln(low / high1)) + f_high1``.

    Pixels are weighted by Poisson counts. Returns an
    :class:`OrientationResponse`.
    """
    tab = PixelTable(np.asarray(level1_bounds))
    lat = tab.bounds[:, :2].mean(1)
    x = np.sin(np.radians(lat))
    e = np.asarray(energy)
    mean, n = {}, {}
    for p in PERIODS:
        sums, n[p] = tab.bin(mission, mission.period(p))
        mean[p] = sums / np.maximum(n[p], 1)[:, None]
    coef = {p: [] for p in PERIODS}
    for lo, hi in bands:
        sel = (e >= lo) & (e < hi)
        w = {p: mean[p][:, sel].sum(1) for p in PERIODS}
        ok = (n["high1"] >= min_records) & (n["high2"] >= min_records)
        var = (1 / (w["high1"][ok] * n["high1"][ok])
               + 1 / (w["high2"][ok] * n["high2"][ok]))
        f1 = _odd_fit(x[ok], np.log(w["high1"][ok] / w["high2"][ok]), 1 / var,
                      degree) / 2
        ok = (n["low"] >= min_records) & (n["high1"] >= min_records)
        var = (1 / (w["low"][ok] * n["low"][ok])
               + 1 / (w["high1"][ok] * n["high1"][ok]))
        fl = _odd_fit(x[ok], np.log(w["low"][ok] / w["high1"][ok]), 1 / var,
                      degree) + f1
        coef["high1"].append(f1)
        coef["high2"].append(-f1)
        coef["low"].append(fl)
    return OrientationResponse(tuple(bands),
                               {p: np.array(c) for p, c in coef.items()}, degree)


@dataclass
class ReducedSpectra:
    """Per-pixel mean spectra of one or more periods, orientation-corrected.

    ``mean`` is counts / 32 s per channel, ``var`` the variance of that
    mean from the record-to-record spread (per channel, so it carries the
    RDR's non-Poisson scaling), ``n`` records per pixel, ``lat``/``alt``
    the record-mean latitude and altitude of each pixel.
    """

    periods: tuple
    bounds: np.ndarray
    energy: np.ndarray
    mean: np.ndarray
    var: np.ndarray
    n: np.ndarray
    lat: np.ndarray
    alt: np.ndarray

    def window(self, lo, hi):
        """``(rate, error)`` summed over ``lo <= E < hi`` (MeV)."""
        sel = (self.energy >= lo) & (self.energy < hi)
        return self.mean[:, sel].sum(1), np.sqrt(self.var[:, sel].sum(1))

    def as_map(self, values, name, unit="counts/32 s", sigma=None):
        return PixelTable(self.bounds).as_map(values, name, unit, sigma=sigma,
                                              source="LP-L-GRS-3-RDR, wara phase A")


def reduce_pixels(mission, bounds, energy, orientation=None,
                  periods=("high1", "high2")):
    """Bin *periods* into the pixels of *bounds*, correcting orientation.

    Each period's pixel sums are multiplied by its own orientation
    correction at the pixel's record-mean latitude (the response changes
    by < 0.25 % across a 5-deg pixel), then the periods are combined. The
    channel variance is accumulated from the per-record values, so
    ``var`` is the honest error of the mean. Low and high altitude are not
    meant to be combined: after the RDR's solid-angle correction (Lawrence
    et al. 2004, eq. 6) their ratio still depends on energy (notes, phase A).
    """
    tab = PixelTable(np.asarray(bounds))
    e = np.asarray(energy)
    nb = len(tab)
    tot = np.zeros((nb, len(e)))
    tot2 = np.zeros((nb, len(e)))
    n = np.zeros(nb)
    lat_s = np.zeros(nb)
    alt_s = np.zeros(nb)
    for p, pix, c in _period_pixels(mission, tab, e, orientation, periods):
        s1, k = group_sum(mission, pix, nb)
        sq, _ = group_sum(mission, pix, nb, power=2)
        ok = pix >= 0
        tot += s1 * c
        tot2 += sq * c ** 2
        n += k
        lat_s += np.bincount(pix[ok], mission.lat[ok], nb)
        alt_s += np.bincount(pix[ok], mission.alt[ok], nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = tot / n[:, None]
        var = (tot2 / n[:, None] - mean ** 2) / np.maximum(n - 1, 1)[:, None]
        lat, alt = lat_s / n, alt_s / n
    return ReducedSpectra(tuple(periods), tab.bounds, e, mean,
                          np.maximum(var, 0.0), n, lat, alt)


def _period_pixels(mission, tab, energy, orientation, periods):
    """Per period: ``(period, pixel of each record or -1, correction)``.

    The correction is the orientation multiplier at each pixel's record-mean
    latitude, ``(n_pixels, n_channels)``; ones without an *orientation*.
    """
    nb = len(tab)
    for p in periods:
        idx = np.flatnonzero(mission.period(p))
        pix = np.full(mission.n_records, -1, np.int64)
        pix[idx] = tab.assign(mission.lat[idx], mission.lon[idx])
        ok = pix >= 0
        k = np.bincount(pix[ok], minlength=nb)
        lat_p = np.bincount(pix[ok], mission.lat[ok], nb) / np.maximum(k, 1)
        c = (orientation.correction(p, lat_p, energy) if orientation is not None
             else np.ones((nb, len(energy))))
        yield p, pix, c


def project_pixels(mission, bounds, energy, rows, orientation=None,
                   periods=("high1", "high2"), chunk=100_000):
    """Per-pixel means of linear projections of the spectra, with errors.

    *rows* is ``(k, 512)``: each row a linear functional of one spectrum (a
    window sum, a line amplitude from :mod:`~wara.planetary.lp_lines`). Every
    record is orientation-corrected as in :func:`reduce_pixels`, projected,
    and the projections averaged per pixel, so the mean equals
    ``rows @ reduce_pixels(...).mean`` while the error is the spread of the
    *projected* records: it keeps the covariance between channels, which the
    per-channel ``var`` of :func:`reduce_pixels` drops.

    Returns ``(mean, error, n)``: ``(n_pixels, k)``, ``(n_pixels, k)`` and
    records per pixel.
    """
    tab = PixelTable(np.asarray(bounds))
    rows = np.atleast_2d(np.asarray(rows, float))
    used = np.flatnonzero(np.any(rows != 0, axis=0))
    r = rows[:, used]
    nb, nk = len(tab), len(rows)
    s1 = np.zeros((nb, nk))
    s2 = np.zeros((nb, nk))
    n = np.zeros(nb)
    for _, pix, c in _period_pixels(mission, tab, np.asarray(energy),
                                    orientation, periods):
        keep = np.flatnonzero(pix >= 0)
        n += np.bincount(pix[keep], minlength=nb)
        for a in range(0, len(keep), chunk):
            rec = keep[a:a + chunk]
            g = pix[rec]
            spec = np.asarray(mission.spectra[rec][:, used], float) * c[g][:, used]
            proj = spec @ r.T
            for j in range(nk):
                s1[:, j] += np.bincount(g, proj[:, j], nb)
                s2[:, j] += np.bincount(g, proj[:, j] ** 2, nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n[:, None]
        var = (s2 / n[:, None] - mean ** 2) / np.maximum(n - 1, 1)[:, None]
    return mean, np.sqrt(np.maximum(var, 0.0)), n


__all__ = [
    "GAIN_LINES",
    "ORIENTATION_BANDS",
    "PERIODS",
    "WINDOWS",
    "Level1Comparison",
    "OrientationResponse",
    "ReducedSpectra",
    "compare_level1",
    "daily_lines",
    "daily_spectra",
    "daily_windows",
    "fit_orientation",
    "height_factor",
    "line_centroid",
    "moon_solid_angle",
    "project_pixels",
    "reduce_pixels",
]
