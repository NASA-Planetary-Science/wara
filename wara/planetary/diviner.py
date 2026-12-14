"""LRO Diviner surface temperatures: what the regolith's thermal neutrons see.

Thermal neutrons equilibrate with the regolith tens of centimetres down, so
the temperature that matters to a neutron spectrometer is not the surface's
100-390 K day-night swing but its average over depth, close to the diurnal
mean. The Diviner Lunar Radiometer's **Global Cumulative Products** (Williams
et al. 2017, Icarus 283, 300) give exactly the input for that: every nadir
observation from 2009-07-05 to 2015-04-01, binned at 0.5 x 0.5 deg and
0.25 h of local time, as brightness temperatures in seven channels and the
**bolometric** temperature ``tbol``:

    https://pds-geosciences.wustl.edu/lro/urn-nasa-pds-lro_diviner_derived1/data_derived_gcp/

Eighteen ASCII tables, one per 10-deg latitude band (~156 MB each, 2.8 GB in
all), so they live on the data drive. Each row is ``clon, clat, ltim, t3 ..
t9, tbol``; -9999 marks a bin with no observation.

This module reduces them once to a ``(96 local times, 360 lat, 720 lon)``
``float32`` cube of ``tbol`` (cached as ``.npz`` beside the tables) and
derives the diurnal statistics -- mean, min, max and coverage -- with
missing local times filled by periodic interpolation in local time. The
diurnal **mean surface** temperature is a lower bound on the temperature at
depth (the regolith's conductivity rises with temperature, "thermal
pumping", Vasavada et al. 2012); the depth model belongs to the forward
model (phase D of the plan), not to this reader.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .datadir import data_root
from .lp import _download_file
from .lunarmap import LunarMap

GCP_BASE_URL = ("https://pds-geosciences.wustl.edu/lro/"
                "urn-nasa-pds-lro_diviner_derived1/data_derived_gcp/")
GCP_CITATION = ("Williams et al. (2017), Icarus 283, 300-325; PDS "
                "LRO-L-DLRE-5-GCP-V1.0")
N_LT, N_LAT, N_LON = 96, 360, 720
COLUMNS = ("clon", "clat", "ltim", "t3", "t4", "t5", "t6", "t7", "t8", "t9",
           "tbol")


def _band_name(lat0):
    """File tag of the 10-deg band starting at *lat0* (e.g. -10 -> 10s00s)."""
    lo, hi = lat0, lat0 + 10

    def tag(x, south):
        return f"{abs(x):02d}{'s' if south else 'n'}"

    if lo >= 0:
        return tag(lo, False) + tag(hi, False)
    return tag(lo, True) + tag(hi, hi <= 0 and lo < 0)


GCP_BANDS = tuple(_band_name(lat0) for lat0 in range(-90, 90, 10))


def gcp_dir():
    return data_root("diviner_gcp")


def download_gcp(bands=GCP_BANDS, data_dir=None, timeout=600.0, progress=None):
    """Fetch the cumulative tables of the given bands (cached)."""
    data_dir = Path(data_dir) if data_dir else gcp_dir()
    paths = []
    for k, band in enumerate(bands):
        for ext in ("lbl", "tab"):
            dest = data_dir / f"global_cumul_avg_cyl_{band}_002.{ext}"
            if not dest.exists():
                if progress:
                    progress(dest.name, k + 1, len(bands))
                _download_file(GCP_BASE_URL + dest.name, dest, timeout=timeout,
                               chunk_size=1 << 20)
            if ext == "tab":
                paths.append(dest)
    return paths


def read_gcp_band(path, column="tbol"):
    """One band as ``(lt, lat, lon, value)`` arrays, -9999 as NaN."""
    import pandas as pd

    frame = pd.read_csv(path, skiprows=1, header=None, names=COLUMNS,
                        usecols=["clon", "clat", "ltim", column],
                        skipinitialspace=True, dtype=np.float32)
    v = frame[column].to_numpy(copy=True)
    v[v <= -9998] = np.nan
    return (frame["ltim"].to_numpy(), frame["clat"].to_numpy(),
            frame["clon"].to_numpy(), v)


def tbol_cube(data_dir=None, download=True, column="tbol"):
    """The ``(96, 360, 720)`` cube of one temperature column (K, float32).

    Axis 0 is local time (bin centres 0.125 .. 23.875 h), axis 1 latitude
    from the south, axis 2 longitude from -180. Built from the 18 tables on
    first use and cached as ``gcp_<column>_cube.npz``.
    """
    data_dir = Path(data_dir) if data_dir else gcp_dir()
    cache = data_dir / f"gcp_{column}_cube.npz"
    if cache.exists():
        with np.load(cache) as z:
            return z["cube"]
    paths = [data_dir / f"global_cumul_avg_cyl_{b}_002.tab" for b in GCP_BANDS]
    if not all(p.exists() for p in paths):
        if not download:
            raise FileNotFoundError(paths[0])
        paths = download_gcp(data_dir=data_dir)
    cube = np.full((N_LT, N_LAT, N_LON), np.nan, dtype=np.float32)
    for path in paths:
        lt, lat, lon, v = read_gcp_band(path, column)
        k = np.clip((lt / 0.25).astype(int), 0, N_LT - 1)
        i = np.clip(((lat + 90.0) / 0.5).astype(int), 0, N_LAT - 1)
        j = np.clip(((lon + 180.0) / 0.5).astype(int), 0, N_LON - 1)
        cube[k, i, j] = v
    np.savez_compressed(cache, cube=cube)
    return cube


def fill_local_time(cube, max_gap_h=3.0):
    """Fill missing local times by periodic linear interpolation.

    Columns (pixels) whose longest run of missing local times exceeds
    ``max_gap_h`` are left NaN: interpolating across most of a night would
    invent the temperature it is meant to measure.
    """
    out = cube.copy()
    n = cube.shape[0]
    lt = (np.arange(n) + 0.5) * 24.0 / n
    flat = out.reshape(n, -1)
    good = np.isfinite(flat)
    n_good = good.sum(axis=0)
    # longest periodic gap per column
    gap = np.zeros(flat.shape[1], dtype=int)
    run = np.zeros(flat.shape[1], dtype=int)
    for k in range(2 * n):
        miss = ~good[k % n]
        run = np.where(miss, run + 1, 0)
        gap = np.maximum(gap, np.minimum(run, n))
    ok = (n_good >= 2) & (gap * 24.0 / n <= max_gap_h)
    for col in np.flatnonzero(ok & (n_good < n)):
        g = good[:, col]
        flat[~g, col] = np.interp(lt[~g], lt[g], flat[g, col], period=24.0)
    flat[:, ~ok] = np.nan
    return out


def diurnal_maps(data_dir=None, download=True, max_gap_h=3.0):
    """Diurnal mean, min and max bolometric temperature, and coverage.

    Returns a dict of :class:`LunarMap` (``"mean"``, ``"min"``, ``"max"``,
    ``"coverage"`` -- the fraction of the 96 local-time bins observed).
    """
    cube = tbol_cube(data_dir, download)
    coverage = np.isfinite(cube).mean(axis=0)
    filled = fill_local_time(cube, max_gap_h)
    kw = {"unit": "K", "footprint_km": 0.5 * 30.3, "source": GCP_BASE_URL,
          "citation": GCP_CITATION}
    with np.errstate(invalid="ignore"):
        maps = {
            "mean": LunarMap.from_raster(np.nanmean(filled, axis=0),
                                         name="Diurnal mean T_bol", **kw),
            "min": LunarMap.from_raster(np.nanmin(filled, axis=0),
                                        name="Night minimum T_bol", **kw),
            "max": LunarMap.from_raster(np.nanmax(filled, axis=0),
                                        name="Day maximum T_bol", **kw),
        }
    maps["coverage"] = LunarMap.from_raster(
        coverage, name="Local-time coverage", unit="fraction",
        source=GCP_BASE_URL, citation=GCP_CITATION)
    return maps


def local_time_curve(cube, lon, lat):
    """Temperature against local time at one point: ``(hours, T)``."""
    i = int(np.clip((lat + 90.0) / 0.5, 0, N_LAT - 1))
    j = int(np.clip((lon + 180.0) / 0.5, 0, N_LON - 1))
    hours = (np.arange(cube.shape[0]) + 0.5) * 24.0 / cube.shape[0]
    return hours, cube[:, i, j]


# --- below the surface: what the thermal neutrons and the ice see ------------

#: Radiative share of the regolith's conductivity, ``k = kc (1 + chi (T /
#: 350 K)^3)`` (Hayne et al. 2017, JGR Planets 122, 2371; chi = 2.7).
HAYNE_CHI = 2.7
#: Water ice is stable against sublimation over geologic time below about
#: 110 K (Paige et al. 2010; Siegler et al. 2016).
ICE_STABLE_K = 110.0
#: Diurnal thermal skin depth of lunar regolith, cm (Hayne et al. 2017: the
#: diurnal wave dies by e every ~4-7 cm).
DIURNAL_SKIN_CM = 5.0


def kirchhoff(t, chi=HAYNE_CHI):
    """``F(T) = int k dT / kc``: the temperature whose mean is conserved with
    depth. Below the diurnal skin no heat flows on average, so the mean of
    ``F(T_surface)`` over a lunation is ``F`` of the temperature at depth."""
    t = np.asarray(t, dtype=float)
    return t + chi * t ** 4 / (4.0 * 350.0 ** 3)


def depth_temperature(cube, chi=HAYNE_CHI):
    """Temperature below the diurnal skin (~30 cm, where thermal neutrons
    live), from a filled ``(local time, lat, lon)`` cube of surface ``tbol``.

    Thermal pumping: conductivity rises with temperature, so the hot day
    pushes heat down more easily than the cold night pulls it back, and the
    mean at depth exceeds the surface mean -- by 20-40 K at the equator
    (Vasavada et al. 2012). Solved per pixel by inverting :func:`kirchhoff`
    with Newton's method; NaN where the surface curve is.
    """
    with np.errstate(invalid="ignore"):
        target = np.nanmean(kirchhoff(cube, chi), axis=0)
        t = np.nanmean(cube, axis=0).astype(float)
        for _ in range(30):
            f = kirchhoff(t, chi) - target
            t = t - f / (1.0 + chi * t ** 3 / 350.0 ** 3)
    return t


def ice_depth(t_deep, t_max, skin_cm=DIURNAL_SKIN_CM, t_ice=ICE_STABLE_K):
    """Depth (cm) below which water ice is stable, from the temperature at
    depth and the surface's maximum: the diurnal swing above the mean dies
    as ``exp(-z / skin)``, so ice survives where ``t_deep + (t_max - t_deep)
    exp(-z / skin) < t_ice``. Zero where the surface itself stays cold, NaN
    where even depth is too warm. The diurnal cycle only: the GCP bins do not
    separate seasons, so polar seasonal maxima are not in it.
    """
    t_deep, t_max = np.asarray(t_deep, float), np.asarray(t_max, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = skin_cm * np.log((t_max - t_deep) / (t_ice - t_deep))
    z = np.where(t_max < t_ice, 0.0, z)
    return np.where(t_deep < t_ice, np.maximum(z, 0.0), np.nan)


def cold_fraction(t_max, block=4, t_ice=ICE_STABLE_K):
    """Share of the 0.5-degree bins in each ``block x block`` group whose
    maximum stays below *t_ice*: the cold-trap area fraction per coarser
    pixel (4 -> 2 degrees). Bins with no data count as warm."""
    t = np.asarray(t_max, float)
    n_lat, n_lon = t.shape
    cold = np.where(np.isfinite(t), t < t_ice, False).astype(float)
    return cold.reshape(n_lat // block, block, n_lon // block, block).mean(axis=(1, 3))


def subsurface_maps(data_dir=None, download=True, max_gap_h=3.0, chi=HAYNE_CHI):
    """:func:`diurnal_maps` plus what lies beneath: ``"depth"`` (temperature
    below the diurnal skin), ``"pumping"`` (depth minus surface mean),
    ``"ice_depth"`` (cm) and ``"cold_fraction"`` (2-degree pixels)."""
    cube = fill_local_time(tbol_cube(data_dir, download), max_gap_h)
    maps = diurnal_maps(data_dir, download, max_gap_h)
    deep = depth_temperature(cube, chi)
    kw = {"source": GCP_BASE_URL, "citation": GCP_CITATION}
    maps["depth"] = LunarMap.from_raster(deep, name="T below the diurnal skin", unit="K",
                                         **kw)
    maps["pumping"] = LunarMap.from_raster(deep - maps["mean"].values,
                                           name="Thermal pumping", unit="K", **kw)
    maps["ice_depth"] = LunarMap.from_raster(ice_depth(deep, maps["max"].values),
                                             name="Ice-stability depth", unit="cm", **kw)
    maps["cold_fraction"] = LunarMap.from_raster(
        cold_fraction(maps["max"].values), name="Cold-trap area fraction",
        unit="fraction", **kw)
    return maps
