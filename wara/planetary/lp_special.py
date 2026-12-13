"""Lunar Prospector "special products": the LP team's own derived maps.

The LP Spectrometer Team (LANL) released, through the PDS Geosciences Node,
a set of derived maps that predate and complement the peer-reviewed Level-5
archive of :mod:`wara.planetary.abundance`:

    https://pds-geosciences.wustl.edu/missions/lunarp/reduced_special.html

They are the **targets and priors** of the maps-from-scratch project: the
half-degree thorium and iron of Lawrence et al. (2002), the samarium of
Elphic et al. (2000), the neutron counting rates of Maurice et al., the 5-deg
elemental abundances of Prettyman et al. (2002) and the polar hydrogen of
Feldman et al. (2001). The page says plainly that they "do not represent a
PDS peer-reviewed archive".

Every product comes as an ASCII table and as a 720x360 binary image. This
reader takes the **ASCII** form: it keeps the native pixel boxes (equal-area,
1 790 pixels at 5 deg, 11 306 at 2 deg, a regular 0.5 deg grid for the
half-degree maps) and the standard deviations where the team gave them; the
binary images carry neither. Header lines start with ``#``; each row is
``lat_min, lat_max, lon_min, lon_max, value[, sigma]`` with east-positive
longitude (the radon and polonium tables use 0..360, which is wrapped).

Footprints: the team quotes bin sizes of 150 km (5 deg), 60 km (2 deg) and the
0.5 deg maps are from the 30-40 km low-altitude phase (~45 km FWHM for Th,
Lawrence et al. 2003). The bin is not the footprint at 100 km, where the GRS
saw a spot ~150 km across; :data:`LP_SPECIAL` records what each product is.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lp import LP_DATA_DIR, _download_file
from .lunarmap import LunarMap

LP_SPECIAL_BASE_URL = "https://pds-geosciences.wustl.edu/missions/lunarp/reduced/"
LP_SPECIAL_PAGE = ("https://pds-geosciences.wustl.edu/missions/lunarp/"
                   "reduced_special.html")
LP_SPECIAL_DIR = LP_DATA_DIR / "lp_special"

#: Approximate GRS/NS footprint FWHM (km) by orbit phase.
FOOTPRINT_HIGH_KM = 150.0
FOOTPRINT_LOW_KM = 45.0

FAST_SPECTRA_MEV = (0.743, 1.40, 2.09, 2.67, 3.24, 3.75, 4.23, 4.70, 5.18,
                    5.65, 6.11, 6.55, 6.98, 7.41, 7.82, 8.24)


@dataclass(frozen=True)
class SpecialProduct:
    """One special product: file stem, what it holds, and its provenance."""

    stem: str
    title: str
    unit: str
    footprint_km: float
    citation: str
    has_sigma: bool = False
    #: Exact zeros mark pixels with no estimate (only where a zero is
    #: physically impossible, checked on the maps themselves).
    zero_is_missing: bool = False


def _p(stem, title, unit, fp, cite, sigma=False, zero=False):
    return stem, SpecialProduct(stem, title, unit, fp, cite, sigma, zero)


H, L = FOOTPRINT_HIGH_KM, FOOTPRINT_LOW_KM
PRETTYMAN_2002 = "Prettyman et al. (2002), LPSC 33, #2012"
LAWRENCE_2002 = "Lawrence et al. (2002), New Views of the Moon; LPSC 33, #1970"

#: Every product on the page, keyed by file stem.
LP_SPECIAL = dict([
    _p("therms", "Thermal neutrons", "counts/32 s", H,
       "Feldman et al. (2000a); Maurice et al. (2001)", sigma=True),
    _p("epis", "Epithermal neutrons", "counts/32 s", H,
       "Feldman et al. (2000b); Maurice et al. (2001)", sigma=True),
    _p("fast", "Fast neutrons", "counts/32 s", H,
       "Maurice et al. (2000)", sigma=True),
    _p("oxygen5d", "O (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("silicon5d", "Si (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("titanium5d", "Ti (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("aluminum5d", "Al (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("iron5d", "Fe (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("magnesium5d", "Mg (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("calcium5d", "Ca (5 deg)", "wt%", H, PRETTYMAN_2002),
    _p("uranium5d", "U (5 deg)", "ppm", H, PRETTYMAN_2002),
    _p("potassium5d", "K (5 deg)", "ppm", H, PRETTYMAN_2002),
    _p("thorium5d", "Th (5 deg)", "ppm", H, PRETTYMAN_2002),
    _p("samarium2d", "Sm (2 deg)", "ug/g", L, "Elphic et al. (2000)",
       zero=True),
    _p("titanium2d", "Ti (2 deg)", "wt%", L, PRETTYMAN_2002),
    _p("potassium2d", "K (2 deg)", "ppm", L, PRETTYMAN_2002),
    _p("hydrogenlow", "H (2 deg, low altitude)", "ppm", L,
       "Feldman et al. (2001)"),
    _p("thoriumhigh", "Th (2 deg, high altitude)", "ppm", H,
       "Lawrence et al. (2000)", sigma=True),
    _p("thoriumlow", "Th (2 deg, low altitude)", "ppm", L,
       "Lawrence et al. (2000)", sigma=True),
    _p("thoriumhd", "Th (0.5 deg)", "ppm", L, LAWRENCE_2002),
    _p("ironhd", "FeO (0.5 deg)", "wt%", L, LAWRENCE_2002),
    _p("hydrogenhd", "H (0.5 deg)", "ppm", L, "Feldman et al. (2001)"),
    _p("radon222", "Rn-222 alphas", "counts/s", 450.0, "Lawson et al. (2002)"),
    _p("polonium210", "Po-210 alphas", "counts/s", 450.0,
       "Lawson et al. (2002)"),
])


def special_product(stem):
    try:
        return LP_SPECIAL[stem]
    except KeyError:
        raise ValueError(f"no special product {stem!r}; "
                         f"pick from {sorted(LP_SPECIAL) + ['fastspectra']}")


def download_special(stem, data_dir=LP_SPECIAL_DIR, timeout=120.0):
    """Fetch one product's ASCII table (cached). Returns the local path."""
    if stem != "fastspectra":
        special_product(stem)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / f"{stem}.txt"
    if not dest.exists():
        _download_file(LP_SPECIAL_BASE_URL + dest.name, dest, timeout=timeout)
    return dest


_OVERFLOW = re.compile(r"\*+")


def _read_table(path):
    # IDL wrote a field too wide for its format as a run of asterisks
    # (the samarium table has some): those become NaN, not a failed read.
    text = Path(path).read_text(encoding="latin-1")
    lines = [_OVERFLOW.sub("nan", ln) for ln in text.splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    rows = np.loadtxt(lines, delimiter=",", ndmin=2)
    lon_w, lon_e = rows[:, 2].copy(), rows[:, 3].copy()
    east = lon_w >= 180.0                       # 0..360 tables (Rn, Po)
    lon_w[east] -= 360.0
    lon_e[east] -= 360.0
    return rows, lon_w, lon_e


def read_special(stem, data_dir=LP_SPECIAL_DIR, download=True):
    """One special product as a :class:`~wara.planetary.lunarmap.LunarMap`."""
    product = special_product(stem)
    path = Path(data_dir) / f"{stem}.txt"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        download_special(stem, data_dir)
    rows, lon_w, lon_e = _read_table(path)
    values = rows[:, 4].copy()
    sigma = rows[:, 5].copy() if product.has_sigma and rows.shape[1] > 5 else None
    if product.zero_is_missing:
        values[values == 0.0] = np.nan
    return LunarMap.from_pixels(
        rows[:, 0], rows[:, 1], lon_w, lon_e, values, sigma=sigma,
        name=product.title, unit=product.unit,
        footprint_km=product.footprint_km,
        source=LP_SPECIAL_BASE_URL + path.name,
        citation=product.citation, meta={"stem": stem})


def read_fast_spectra(data_dir=LP_SPECIAL_DIR, download=True):
    """The 16-channel fast-neutron spectra (Maurice et al. 2000).

    Returns ``(maps, energies)``: one :class:`LunarMap` per channel (counts
    per 32 s with its standard deviation) and the channel midpoints in MeV.
    """
    path = Path(data_dir) / "fastspectra.txt"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        download_special("fastspectra", data_dir)
    rows, lon_w, lon_e = _read_table(path)
    n = len(FAST_SPECTRA_MEV)
    maps = [LunarMap.from_pixels(
        rows[:, 0], rows[:, 1], lon_w, lon_e, rows[:, 4 + k],
        sigma=rows[:, 4 + n + k], name=f"Fast neutrons {e:.2f} MeV",
        unit="counts/32 s", footprint_km=FOOTPRINT_HIGH_KM,
        source=LP_SPECIAL_BASE_URL + path.name,
        citation="Maurice et al. (2000)") for k, e in enumerate(FAST_SPECTRA_MEV)]
    return maps, np.array(FAST_SPECTRA_MEV)
