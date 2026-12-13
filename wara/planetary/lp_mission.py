"""The whole LP-GRS mission as one array: cache, select, bin into pixels.

The RDR comes as 512 daily PDS4 products, 1 252 234 accepted spectra of 512
channels. Reading them all takes minutes, so :func:`build_mission_cache`
reads them once into ``<data_root>/lp_grs_rdr/mission/``:

* ``accepted.f32`` -- the spectra, raw float32, ``(n_records, 512)``
  (2.6 GB), opened as a read-only ``np.memmap`` so nothing is loaded
  until a slice of it is touched;
* ``records.npz`` -- one row per record: time, position, altitude, dead
  time, overload, temperature, and the index of the day it came from.

The rejected spectra are not cached: in this archive they are a copy of the
accepted ones (:func:`wara.planetary.lp.rejected_is_real`).

:class:`LPGrsMission` opens the cache. Records carry the period the team's
Level-1 product uses (:data:`PERIODS`), and :class:`PixelTable` bins any
subset into equal-area pixels, streaming the spectra in chunks.

Time is ``t``, days since 1998-01-01 00:00 (the RDR's ``time_doy - 1``), so
1999-01-01 is ``t = 365``.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import sparse

from .datadir import data_root
from .lunarmap import LunarMap

N_CHANNELS = 512

#: The RDR's (and Level-1's) energy scale, linear to 0.5 eV over 512
#: channels: the team's gain correction put every spectrum on it.
ENERGY_OFFSET_MEV = 0.01396200
ENERGY_GAIN_MEV = 0.01779470


def energy_scale(n=N_CHANNELS):
    """Channel energies (MeV) of the gain-corrected RDR spectra."""
    return ENERGY_OFFSET_MEV + ENERGY_GAIN_MEV * np.arange(n)


#: Ground-track colourings: key -> (label, unit).
TRACK_COLOURS = {"time": ("Time", "days"), "altitude": ("Altitude", "km"),
                 "gcr": ("GCR monitor", "counts/32 s"),
                 "deadtime": ("Dead time", "%")}


def track_colour(kind, t64=None, altitude=None, spectra=None, deadtime=None):
    """Per-record values to colour a ground track by, and the colour-bar title.

    ``"time"`` -- days since the first record (needs *t64*, datetime64);
    ``"altitude"`` -- km; ``"gcr"`` -- the 5.9-6.4 MeV (oxygen 6.13 MeV)
    window of each spectrum, the team's cosmic-ray monitor (needs
    *spectra*); ``"deadtime"`` -- percent. Raises ``ValueError`` when the
    input that kind needs is missing.
    """
    if kind not in TRACK_COLOURS:
        raise ValueError(f"unknown track colouring {kind!r}")
    need = {"time": t64, "altitude": altitude, "gcr": spectra,
            "deadtime": deadtime}[kind]
    if need is None:
        raise ValueError(f"colouring by {kind} needs data that is not loaded")
    if kind == "time":
        t0 = np.min(t64)
        return ((np.asarray(t64) - t0) / np.timedelta64(1, "D"),
                f"days since {np.datetime_as_string(t0, unit='D')}")
    if kind == "altitude":
        return np.asarray(altitude, float), "altitude (km)"
    if kind == "deadtime":
        return 100.0 * np.asarray(deadtime, float), "dead time (%)"
    e = energy_scale(np.shape(spectra)[-1])
    sel = (e >= 5.9) & (e < 6.4)
    return (np.asarray(spectra)[:, sel].sum(axis=1),
            "GCR monitor 5.9-6.4 MeV (counts/32 s)")

#: Spin-axis flip: in the 2-day data gap of 1998-10-05/06 (t 277.67-279.67).
SPIN_FLIP_T = 278.5
#: Orbit lowering to ~30 km: the burn sits in an 11-minute gap of
#: 1998-12-19 (t 352.798 at 78 km, then 352.806 at 55 km).
LOWERING_T = 352.802

#: Level-1 periods, as half-open ``[start, end)`` intervals of ``t``.
#: Lawrence et al. (2004, Table 5) number days from 1 on 1 January 1998, so
#: their times are ``t + 1``: both cuts fall in their gaps (the 2-day FLIP set,
#: and 353.799-353.806), the RDR holds none of their FLIP or LEONID sets, and
#: "low" is their LOW1 (40 km, to t 393.288) plus LOW2 (30 km).
PERIODS = {"high1": (0.0, SPIN_FLIP_T), "high2": (SPIN_FLIP_T, LOWERING_T),
           "low": (LOWERING_T, np.inf)}

_RECORD_FIELDS = ("t", "lat", "lon", "alt", "deadtime", "overload",
                  "temperature", "day")


def mission_dir(create=True):
    return data_root("lp_grs_rdr", create=create) / "mission"


def build_mission_cache(rdr_dir=None, out_dir=None, progress=None):
    """Read every ``*_grs.xml`` day under *rdr_dir* into the mission cache.

    Days are taken in file-name order, which is time order. Returns the
    output directory. Overwrites an existing cache.
    """
    from .lp import read_grs_day

    rdr_dir = Path(rdr_dir) if rdr_dir else data_root("lp_grs_rdr", create=False)
    out_dir = Path(out_dir) if out_dir else mission_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    days = sorted(rdr_dir.glob("*_grs.xml"))
    if not days:
        raise FileNotFoundError(f"no *_grs.xml under {rdr_dir}")
    cols = {k: [] for k in _RECORD_FIELDS}
    stems = []
    tmp = out_dir / "accepted.f32.part"
    with open(tmp, "wb") as f:
        for i, x in enumerate(days):
            d = read_grs_day(x)
            f.write(np.ascontiguousarray(d.spectra, np.float32).tobytes())
            n = d.n_records
            cols["t"].append(d.time_doy - 1.0)
            cols["lat"].append(d.latitude)
            cols["lon"].append(d.longitude)
            cols["alt"].append(d.altitude_km)
            cols["deadtime"].append(d.deadtime)
            cols["overload"].append(d.overload)
            cols["temperature"].append(d.temperature)
            cols["day"].append(np.full(n, i, np.int16))
            stems.append(d.stem)
            if progress:
                progress(i + 1, len(days), x.name)
    table = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez(out_dir / "records.npz", stems=np.array(stems), **table)
    tmp.replace(out_dir / "accepted.f32")
    return out_dir


@dataclass
class LPGrsMission:
    """The cached mission: per-record table plus memory-mapped spectra."""

    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    deadtime: np.ndarray
    overload: np.ndarray
    temperature: np.ndarray
    day: np.ndarray            # index into stems
    stems: np.ndarray          # day product names, e.g. "1998_016_grs"
    spectra: np.ndarray        # (n, 512) float32, memmap when opened from disk

    @classmethod
    def open(cls, directory=None):
        directory = Path(directory) if directory else mission_dir(create=False)
        z = np.load(directory / "records.npz")
        n = len(z["t"])
        spectra = np.memmap(directory / "accepted.f32", np.float32, "r",
                            shape=(n, N_CHANNELS))
        return cls(spectra=spectra, stems=z["stems"],
                   **{k: z[k] for k in _RECORD_FIELDS})

    @property
    def n_records(self):
        return len(self.t)

    def period(self, name):
        """Boolean mask of the records in Level-1 period *name*."""
        lo, hi = PERIODS[name]
        return (self.t >= lo) & (self.t < hi)

    def period_of(self):
        """Per-record period name (``"high1"``, ``"high2"`` or ``"low"``)."""
        out = np.empty(self.n_records, dtype="<U5")
        for name in PERIODS:
            out[self.period(name)] = name
        return out

    def window(self, energy, lo, hi, mask=None, chunk=200_000):
        """Per-record sum over channels with ``lo <= E < hi`` (MeV)."""
        sel = (np.asarray(energy) >= lo) & (np.asarray(energy) < hi)
        idx = np.flatnonzero(mask) if mask is not None else None
        n = self.n_records if idx is None else len(idx)
        out = np.empty(n)
        for a in range(0, n, chunk):
            rows = slice(a, a + chunk) if idx is None else idx[a:a + chunk]
            out[a:a + chunk] = self.spectra[rows][:, sel].sum(axis=1)
        return out


def group_sum(mission, groups, n_groups, weights=None, chunk=200_000, power=1):
    """Sum spectra by group: ``groups`` gives each record's group index in
    ``[0, n_groups)``, or -1 to leave it out.

    Returns ``(sums, n)``: ``(n_groups, 512)`` and the records per group.
    ``power=2`` sums the squared spectra instead (for variances).
    Streams the memory-mapped spectra in chunks of *chunk* records; each
    chunk is one sparse (group x record) product, far faster than
    ``np.add.at`` on ``(n, 512)`` rows.
    """
    groups = np.asarray(groups)
    keep = np.flatnonzero(groups >= 0)
    sums = np.zeros((n_groups, mission.spectra.shape[1]))
    n = np.bincount(groups[keep], minlength=n_groups)
    for a in range(0, len(keep), chunk):
        rows = keep[a:a + chunk]
        spec = np.asarray(mission.spectra[rows], float) ** power
        if weights is not None:
            spec *= np.asarray(weights)[rows][:, None]
        cols = np.arange(len(rows))
        s = sparse.csr_matrix((np.ones(len(rows)), (groups[rows], cols)),
                              shape=(n_groups, len(rows)))
        sums += s @ spec
    return sums, n


@dataclass
class PixelTable:
    """Equal-area pixels: latitude bands, each cut into equal longitude bins.

    ``bounds`` is ``(n, 4)``: lat_s, lat_n, lon_w, lon_e in degrees, lon in
    ``[-180, 180]``. The LP 5-deg table (1 790 pixels) is in the Level-1
    files (:meth:`from_level1`); its longitude counts per band are the
    team's choice, not a formula, so it is read rather than regenerated.
    """

    bounds: np.ndarray

    @classmethod
    def from_level1(cls, period="high1", **kw):
        from .lp_level1 import read_level1_spectra
        return cls(read_level1_spectra(period, **kw).bounds)

    @classmethod
    def regular(cls, deg):
        """A table of *deg*-degree bands with ``round(360 cos(lat) / deg)``
        longitude bins each (at least one): equal-area to within rounding."""
        rows = []
        edges = np.arange(-90.0, 90.0 + deg / 2, deg)
        for s, n_ in pairwise(edges):
            k = max(1, round(float(360 * np.cos(np.radians((s + n_) / 2)) / deg)))
            w = np.linspace(-180, 180, k + 1)
            rows += [(s, n_, a, b) for a, b in pairwise(w)]
        return cls(np.array(rows))

    def __len__(self):
        return len(self.bounds)

    def assign(self, lat, lon):
        """Pixel index of each (lat, lon); -1 outside every pixel."""
        lat = np.asarray(lat, float)
        lon = ((np.asarray(lon, float) + 180.0) % 360.0) - 180.0
        b = self.bounds
        bands = np.unique(b[:, 0])
        k = np.clip(np.searchsorted(bands, lat, side="right") - 1, 0, len(bands) - 1)
        out = np.full(lat.shape, -1, np.int64)
        for j, s in enumerate(bands):
            rows = np.flatnonzero(b[:, 0] == s)
            rows = rows[np.argsort(b[rows, 2])]
            m = (k == j) & (lat <= b[rows[0], 1])
            if not m.any():
                continue
            i = np.searchsorted(b[rows, 2], lon[m], side="right") - 1
            out[m] = rows[np.clip(i, 0, len(rows) - 1)]
        return out

    def bin(self, mission, mask=None, weights=None, chunk=200_000):
        """Sum the spectra of the selected records into pixels.

        Returns ``(sums, n)``: ``(len(self), 512)`` summed spectra and the
        number of records per pixel. *weights* (per record, e.g. a
        correction factor) multiplies each spectrum before it is summed.
        Divide by ``n`` for the mean spectrum per 32-s record, the Level-1
        convention.
        """
        pix = np.full(mission.n_records, -1, np.int64)
        idx = np.flatnonzero(mask) if mask is not None else slice(None)
        pix[idx] = self.assign(mission.lat[idx], mission.lon[idx])
        return group_sum(mission, pix, len(self), weights=weights, chunk=chunk)

    def as_map(self, values, name, unit="", sigma=None, **kw):
        b = self.bounds
        return LunarMap.from_pixels(b[:, 0], b[:, 1], b[:, 2], b[:, 3], values,
                                    sigma=sigma, name=name, unit=unit, **kw)
