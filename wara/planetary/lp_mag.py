"""Lunar Prospector magnetometer: crustal field maps at 37 km.

LP carried a triaxial fluxgate magnetometer on a 2.5 m boom beside its
electron reflectometer (Acuña & Ness; Binder 1998) -- the lunar counterpart
of Psyche's twin-fluxgate gradiometer on a 2.15 m boom (Weiss et al. 2023),
and on **the same spacecraft as the GRS**, so the field and the composition
were mapped from one orbit.

The Level-4 product (PDS PPI, ``LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0``, doi
10.17189/1519726; Hood et al. 2001) maps the crustal field at a common
altitude of **37 km** on a 0.25 x 0.25 deg grid, in East/North/Radial
components and total magnitude:

    https://pds-ppi.igpp.ucla.edu/data/LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0/DATA/

Files are ``B_<range><E|N|S>_<EAS|NOR|RAD|TOT>.TAB``: six 60-degree
longitude strips over 60S-60N plus two polar caps, four columns each --
latitude, east longitude, field (nT), and the number of samples in the bin.
**A row's coordinates are the north-east corner of its bin**: the 0-60E strip
runs 0.25..60.00 E and -59.75..60.00 N, so bins tile [-60, 60] x [0, 60]
exactly. **Coverage is partial**: Hood et al. kept only passes quiet enough
(Moon in the geomagnetic tail or the solar-wind wake), and bins outside them
are stored as an exact zero with no samples -- read here as NaN. Many covered
bins have no sample of their own and carry an interpolated value; the sample
count is kept (``meta["counts"]``) so a user can tell them apart.

About 200 MB in all, so the files live on the data drive
(:func:`wara.planetary.datadir.data_root`), and the assembled global maps are
cached there as ``.npz``.

Why the field belongs in a composition project: crustal fields shield the
surface from the solar wind, so magnetic anomalies host the optically
immature **swirls** (Reiner Gamma) -- a maturity effect an optical FeO
algorithm would misread as composition -- and should hold less implanted
hydrogen; the strongest anomalies (northern South Pole-Aitken, basin
antipodes) are attributed to impactor iron (Wieczorek et al. 2012).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .datadir import data_root
from .lp import _download_file
from .lunarmap import LunarMap

LP_MAG_BASE_URL = ("https://pds-ppi.igpp.ucla.edu/data/"
                   "LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0/DATA/")
LP_MAG_DOI = "10.17189/1519726"
LP_MAG_CITATION = ("Hood et al. (2001), JGR 106, 27825; PDS "
                   "LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0, doi:" + LP_MAG_DOI)
LP_MAG_ALTITUDE_KM = 37.0
LP_MAG_STEP = 0.25

#: component key -> (file suffix, title)
COMPONENTS = {
    "east": ("EAS", "B east"),
    "north": ("NOR", "B north"),
    "radial": ("RAD", "B radial"),
    "total": ("TOT", "|B|"),
}
STRIPS = ("0-60E", "60-120E", "120-180E", "180-240E", "240-300E",
          "300-360E", "60-90N", "60-90S")


def mag_dir():
    return data_root("lp_mag")


def download_lp_mag(component="total", data_dir=None, timeout=300.0):
    """Fetch the eight files of one component (cached). Returns their paths."""
    suffix = COMPONENTS[component][0]
    data_dir = Path(data_dir) if data_dir else mag_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for strip in STRIPS:
        for ext in ("LBL", "TAB"):
            dest = data_dir / f"B_{strip}_{suffix}.{ext}"
            if not dest.exists():
                _download_file(LP_MAG_BASE_URL + dest.name, dest, timeout=timeout)
            if ext == "TAB":
                paths.append(dest)
    return paths


def _assemble(paths):
    """Tile the strips into a global (720, 1440) raster, 0..360 E, south up."""
    n_lat, n_lon = int(180 / LP_MAG_STEP), int(360 / LP_MAG_STEP)
    values = np.full((n_lat, n_lon), np.nan)
    counts = np.zeros((n_lat, n_lon))
    for path in paths:
        rows = np.loadtxt(path, ndmin=2).reshape(-1, 4)
        # NE corner -> cell index: the cell spans [lat - step, lat].
        i = np.rint((rows[:, 0] + 90.0) / LP_MAG_STEP).astype(int) - 1
        j = np.rint(rows[:, 1] / LP_MAG_STEP).astype(int) - 1
        ok = (i >= 0) & (i < n_lat) & (j >= 0) & (j < n_lon)
        values[i[ok], j[ok]] = rows[ok, 2]
        counts[i[ok], j[ok]] = rows[ok, 3]
    return values, counts


def read_lp_mag(component="total", data_dir=None, download=True):
    """One component of the 37-km crustal field as a :class:`LunarMap` (nT)."""
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {list(COMPONENTS)}")
    suffix, title = COMPONENTS[component]
    data_dir = Path(data_dir) if data_dir else mag_dir()
    cache = data_dir / f"lp_mag_{suffix}.npz"
    if cache.exists():
        with np.load(cache) as z:
            values, counts = z["values"], z["counts"]
    else:
        paths = [data_dir / f"B_{s}_{suffix}.TAB" for s in STRIPS]
        if not all(p.exists() for p in paths):
            if not download:
                raise FileNotFoundError(paths[0])
            paths = download_lp_mag(component, data_dir)
        values, counts = _assemble(paths)
        np.savez_compressed(cache, values=values, counts=counts)
    # The map covers only the passes quiet enough to keep (Hood et al.
    # 2001): bins outside them are stored as an exact 0 with no samples.
    values = np.where((values == 0.0) & (counts == 0), np.nan, values)
    m = LunarMap.from_raster(values, lon0=0.0, name=f"{title} at 37 km",
                             unit="nT", footprint_km=LP_MAG_ALTITUDE_KM,
                             source=LP_MAG_BASE_URL, citation=LP_MAG_CITATION,
                             meta={"component": component})
    shift = int(round(180.0 / LP_MAG_STEP))
    m.meta["counts"] = np.roll(counts, shift, axis=1)
    return m


def read_lp_mag_vector(data_dir=None, download=True):
    """``{"east", "north", "radial", "total"}`` maps, for field-line views."""
    return {c: read_lp_mag(c, data_dir, download) for c in COMPONENTS}


# ── The combined LP + Kaguya map (Hood et al. 2021) ─────────────────────────
#: PDS PPI bundle ``urn:nasa:pds:lunar-crust-magnetic.field-map`` (2021):
#: Lunar Prospector and Kaguya vector data at a common 30 km, 65S-65N,
#: 0.5 deg x 2/3 deg, boxcar-smoothed to ~1 2/3 x 3 1/3 deg. It fills most
#: of the gaps of the LP-only map; "zero values indicate no reliable data".
CRUSTAL_MAP_URL = ("https://pds-ppi.igpp.ucla.edu/data/lunar_crust_magnetic."
                   "field_map/data/Bm_30km_65S65N_0E360E.tab")
CRUSTAL_MAP_CITATION = ("Hood et al. (2021), JGR Planets 126, e2020JE006667; "
                        "PDS urn:nasa:pds:lunar-crust-magnetic.field-map")
CRUSTAL_MAP_ALTITUDE_KM = 30.0
_CRUSTAL_COLUMNS = {"total": 2, "radial": 3, "east": 4, "north": 5}


def read_crustal_field(component="total", data_dir=None, download=True):
    """One component of the LP + Kaguya 30-km map as a :class:`LunarMap`.

    The archive's grid nodes (0, 2/3, ... 359 1/3 E; -65 .. 65 N by 0.5) are
    cell centres. Latitude keeps them; longitude is interpolated (periodic,
    linear) onto centres offset by 1/3 deg so the cells tile -180..180 --
    a 10-km shift in a map smoothed over ~100 km. Rows outside 65S-65N are
    NaN, as are the archive's zeros (no reliable data).
    """
    if component not in _CRUSTAL_COLUMNS:
        raise ValueError(f"component must be one of {list(_CRUSTAL_COLUMNS)}")
    data_dir = Path(data_dir) if data_dir else mag_dir()
    path = data_dir / Path(CRUSTAL_MAP_URL).name
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        _download_file(CRUSTAL_MAP_URL, path, timeout=300.0)
    rows = np.loadtxt(path, skiprows=11)
    lon_n = np.unique(rows[:, 0])
    lat_n = np.unique(rows[:, 1])
    grid = np.full((lat_n.size, lon_n.size), np.nan)
    i = np.searchsorted(lat_n, rows[:, 1])
    j = np.searchsorted(lon_n, rows[:, 0])
    v = rows[:, _CRUSTAL_COLUMNS[component]]
    allzero = np.all(rows[:, 2:6] == 0.0, axis=1)
    grid[i, j] = np.where(allzero, np.nan, v)
    step = 360.0 / lon_n.size
    lon_c = -180.0 + step * (np.arange(lon_n.size) + 0.5)
    out = np.full_like(grid, np.nan)
    for k in range(grid.shape[0]):
        row = grid[k]
        good = np.isfinite(row)
        if good.sum() < 2:
            continue
        val = np.interp(lon_c % 360.0, lon_n, np.where(good, row, 0.0),
                        period=360.0)
        ok = np.interp(lon_c % 360.0, lon_n, good.astype(float), period=360.0)
        out[k] = np.where(ok > 0.999, val, np.nan)
    dlat = lat_n[1] - lat_n[0]
    lat_edges = np.concatenate([lat_n - dlat / 2, [lat_n[-1] + dlat / 2]])
    lon_edges = np.linspace(-180.0, 180.0, lon_n.size + 1)
    title = {"total": "|B|", "radial": "B radial", "east": "B east",
             "north": "B north"}[component]
    return LunarMap.from_raster(
        out, lat_edges, lon_edges, name=f"{title} at 30 km (LP+Kaguya)",
        unit="nT", footprint_km=100.0, source=CRUSTAL_MAP_URL,
        citation=CRUSTAL_MAP_CITATION, meta={"component": component})
