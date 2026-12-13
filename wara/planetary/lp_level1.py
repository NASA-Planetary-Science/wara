"""Lunar Prospector Level-1 spectrometer data: the team's binned spectra.

The Level-1 release (PDS Geosciences, ``missions/lunarp/level1/``; SIS
V001-V003, Lawrence/Maurice/Feldman, LANL) sums the 32-s GRS spectra and NS
counts into the 1 790 equal-area 5-deg pixels, after the team's corrections:

* **dead time**, ``data / (1 - deadtime)``;
* **gain**: gain and offset refitted every 12 h on the 0.478, 2.21, 4.43
  and 6.13 MeV lines, and at every high-voltage change, back to the gain of
  1998-01-16 00:00;
* **solar energetic particle** periods removed;
* **cosmic-ray variation**: divided by the normalised 6.13 MeV (oxygen) rate,
  averaged poleward of 80 deg from V002 on (oxygen barely varies with
  composition, so it monitors the GCR flux);
* **height**: the Moon's solid angle, ``Omega = 2 pi (1 - cos theta)``,
  ``sin theta = R / (R + h)``, corrected to 100 km (V002);
* Th and K counting rates are sums of the *accepted* spectrum over
  2.4-2.8 and 1.3-1.5 MeV with a latitude-response polynomial in
  ``sin(lat)`` (4th order in V001, 6th in V002); no background subtraction.

These are the check of our own reduction (phase A of the plan): from the
RDR we must land on these rates. The files are CDF, read with the optional
``cdflib`` (``pip install wara[lunar]``).

Three periods: ``high1`` (1998-01-16 to 10-05, before the spin-axis flip),
``high2`` (10-07 to 12-19, after it), ``low`` (1998-12-19 to 1999-07-31).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lp import LP_DATA_DIR, _download_file
from .lunarmap import LunarMap

LEVEL1_BASE_URL = "https://pds-geosciences.wustl.edu/missions/lunarp/level1/"
LEVEL1_DIR = LP_DATA_DIR / "lp_level1"
LEVEL1_CITATION = ("Lawrence, Maurice, Feldman et al., LP Spectrometer SIS "
                   "V001-V003 (PDS Geosciences Node)")

LEVEL1_FILES = {
    "high1": {"spectra": "GRS_spectra_high1_V001b.cdf",
              "thk": "GRS_ThK_high1_V002.cdf", "ns": "NS_high1_V002.cdf"},
    "high2": {"spectra": "GRS_spectra_high2_V002b.cdf",
              "thk": "GRS_ThK_high2_V002.cdf", "ns": "NS_high2_V002.cdf"},
    "low": {"spectra": "GRS_spectra_low_V003b.cdf",
            "thk": "GRS_ThK_low_V003.cdf", "ns": "NS_low_V003.cdf"},
}
LEVEL1_DOCS = ("readme.txt", "sis_v001.pdf", "sis_v002.pdf", "sis_v003.pdf",
               "idd.pdf", "auxiliary_v002.txt")


def _cdflib():
    try:
        import cdflib
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("reading LP Level-1 CDF files needs cdflib: "
                          "pip install cdflib  (or wara[lunar])") from exc
    return cdflib


def download_level1(period="high1", kinds=("spectra", "thk", "ns"),
                    data_dir=LEVEL1_DIR, docs=True, timeout=300.0):
    """Fetch one period's CDF files (and the SIS documents); cached."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    names = [LEVEL1_FILES[period][k] for k in kinds]
    if docs:
        names += list(LEVEL1_DOCS)
    for name in names:
        dest = data_dir / name
        if not dest.exists():
            try:
                _download_file(LEVEL1_BASE_URL + name, dest, timeout=timeout)
            except Exception:                        # docs are optional
                if name.endswith(".cdf"):
                    raise
    return [data_dir / LEVEL1_FILES[period][k] for k in kinds]


def _open(period, kind, data_dir, download):
    path = Path(data_dir) / LEVEL1_FILES[period][kind]
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        download_level1(period, (kind,), data_dir, docs=False)
    return _cdflib().CDF(str(path))


#: Highest trustworthy energy (MeV) per period. Channel 511 is the
#: overflow bin (every event above ~9.1 MeV). In the low-altitude product
#: about half of it was moved into the channels just below it, 8.6-9.09
#: MeV, by the Level-1 rebinning: their counts there are 2-11x the
#: spectral shape and their spread 10x Poisson, while channels below
#: 8.6 MeV are normal. The high-altitude products show the same on a small
#: scale in the three channels under the bin (9.05-9.09 MeV, ~4x the
#: continuum). See mcstudio docs/lunar-maps/notes.md, Phase 0.
TRUSTED_EMAX = {"high1": 9.05, "high2": 9.05, "low": 8.6}


@dataclass
class Level1Spectra:
    """The 512-channel accepted/rejected spectra of the 1 790 pixels."""

    period: str
    bounds: np.ndarray        # (1790, 4) lat_s, lat_n, lon_w, lon_e
    n_spectra: np.ndarray     # (1790,) 32-s spectra per pixel
    accepted: np.ndarray      # (1790, 512) counts / 32 s, mean of the bin
    accepted_sigma: np.ndarray   # spread of the 32-s spectra (not the error
                                 # of the mean: divide by sqrt(n_spectra))
    rejected: np.ndarray
    rejected_sigma: np.ndarray
    energy: np.ndarray        # (512,) MeV

    def window_rate(self, lo, hi, which="accepted"):
        """Counts / 32 s summed over channels with ``lo <= E < hi`` (MeV).

        Returns ``(rate, error)``; the error is that of the bin's mean rate,
        i.e. the archive's per-spectrum spread over ``sqrt(n_spectra)``.
        """
        sel = (self.energy >= lo) & (self.energy < hi)
        spec = getattr(self, which)
        sig = getattr(self, which + "_sigma")
        spread = np.sqrt((sig[:, sel] ** 2).sum(axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            error = spread / np.sqrt(self.n_spectra)
        return spec[:, sel].sum(axis=1), error


    def trusted(self):
        """Boolean ``(512,)`` mask of channels whose counts can be used."""
        return self.energy < TRUSTED_EMAX.get(self.period, 9.05)

    def spike_mask(self, which="accepted", ratio=20.0, emin=0.3, max_width=3):
        """Channels of each pixel carrying a non-physical narrow spike.

        The archive's sigma is the spread of the 32-s spectra in a bin, not
        the error of their mean, so one corrupt spectrum shows up as a sigma
        far above Poisson: ``sigma / sqrt(mean) > ratio`` (Poisson gives ~1).
        Only runs of at most ``max_width`` channels count -- BGO's resolution
        spreads any real line over 10-20 channels -- and channels below
        ``emin`` MeV, where the discriminator threshold drifts, are left out.
        Returns a boolean ``(n_pixels, 512)`` array.
        """
        spec = getattr(self, which)
        sig = getattr(self, which + "_sigma")
        hot = ((sig / np.sqrt(np.maximum(spec, 0.05)) > ratio)
               & (self.n_spectra[:, None] > 1) & (self.energy[None, :] >= emin))
        mask = np.zeros_like(hot)
        for i, k in zip(*np.nonzero(hot)):
            if k > 0 and hot[i, k - 1]:
                continue                    # not the start of a run
            j = k
            while j + 1 < hot.shape[1] and hot[i, j + 1]:
                j += 1
            if j - k + 1 <= max_width:
                mask[i, k:j + 1] = True
        return mask

    def despiked(self, which="accepted", **kw):
        """The spectra with :meth:`spike_mask` channels interpolated across."""
        spec = getattr(self, which).astype(float)
        mask = self.spike_mask(which, **kw)
        ch = np.arange(spec.shape[1])
        for i in np.flatnonzero(mask.any(axis=1)):
            good = ~mask[i]
            spec[i, ~good] = np.interp(ch[~good], ch[good], spec[i, good])
        return spec

    def as_map(self, values, name, unit="counts/32 s", sigma=None):
        b = self.bounds
        return LunarMap.from_pixels(b[:, 0], b[:, 1], b[:, 2], b[:, 3], values,
                                    sigma=sigma, name=name, unit=unit,
                                    footprint_km=150.0 if self.period != "low"
                                    else 45.0, source=LEVEL1_BASE_URL,
                                    citation=LEVEL1_CITATION)


def _mean_error(spread, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, spread / np.sqrt(n), np.nan)


def read_level1_spectra(period="high1", data_dir=LEVEL1_DIR, download=True):
    c = _open(period, "spectra", data_dir, download)
    acc, rej = c.varget("Accepted"), c.varget("Rejected")
    return Level1Spectra(
        period=period, bounds=np.asarray(c.varget("Pixel"), float),
        n_spectra=np.asarray(c.varget("Nspectra")).ravel(),
        accepted=acc[:, 0, :], accepted_sigma=acc[:, 1, :],
        rejected=rej[:, 0, :], rejected_sigma=rej[:, 1, :],
        energy=np.asarray(c.varget("Energy"), float).ravel())


def read_level1_rates(period="high1", data_dir=LEVEL1_DIR, download=True):
    """Th and K (GRS) and thermal/epithermal (NS) counting-rate maps.

    Returns a dict of :class:`LunarMap`. The archive stores each pixel's
    ``[mean, std deviation]`` -- the spread of its 32-s rates -- so ``sigma``
    here is that over ``sqrt(Nspectra)``, the error of the mean; the spread
    and the counts are kept in ``meta``. The NS file of a period may be
    absent from the archive; then only Th and K.
    """
    out = {}
    c = _open(period, "thk", data_dir, download)
    b = np.asarray(c.varget("Pixel"), float)
    n = np.asarray(c.varget("Nspectra"), float).ravel()
    for var, name in (("Thorium", "Th window 2.4-2.8 MeV"),
                      ("Potassium", "K window 1.3-1.5 MeV")):
        a = np.asarray(c.varget(var), float)
        out[var.lower()] = LunarMap.from_pixels(
            b[:, 0], b[:, 1], b[:, 2], b[:, 3], a[:, 0], sigma=_mean_error(a[:, 1], n),
            meta={"spread": a[:, 1], "n_spectra": n},
            name=f"{name} ({period})", unit="counts/32 s",
            footprint_km=150.0 if period != "low" else 45.0,
            source=LEVEL1_BASE_URL, citation=LEVEL1_CITATION)
    try:
        c = _open(period, "ns", data_dir, download)
    except (OSError, ValueError):     # no NS file for this period
        return out
    b = np.asarray(c.varget("Pixel"), float)
    n = np.asarray(c.varget("Nspectra"), float).ravel()
    for var in ("Thermals", "Epithermals"):
        a = np.asarray(c.varget(var), float)
        out[var.lower()] = LunarMap.from_pixels(
            b[:, 0], b[:, 1], b[:, 2], b[:, 3], a[:, 0], sigma=_mean_error(a[:, 1], n),
            meta={"spread": a[:, 1], "n_spectra": n},
            name=f"{var[:-1]} neutrons ({period})", unit="counts/32 s",
            footprint_km=150.0 if period != "low" else 45.0,
            source=LEVEL1_BASE_URL, citation=LEVEL1_CITATION)
    return out
