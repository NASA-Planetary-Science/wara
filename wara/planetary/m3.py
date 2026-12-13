"""Chandrayaan-1 Moon Mineralogy Mapper (M3): reflectance strips, as measured.

M3 (Pieters et al. 2009; Green et al. 2011) was an imaging spectrometer:
in **global mode** 85 bands from 461 to 2976 nm, 304 cross-track pixels of
~140 m (from 100 km; ~280 m from 200 km), in strips from pole to pole. The
**Level-2 reflectance** (``CH1-ORB-L-M3-4-L2-REFLECTANCE-V1.0``, PDS Imaging
Node) is photometrically and thermally corrected I/F; its pixels are located
by the **Level-1B ``LOC`` backplane** (longitude, latitude, radius per
pixel), which lives in a different volume.

Finding the strips over a place: the archive's own index has no footprints,
so this module asks the **PDS Geosciences Orbital Data Explorer** REST
service (``oderest.rsl.wustl.edu``), which returns each strip's bounds and
the URLs of all its files, L2 and L1B alike.

Sizes are heavy -- ~1.1 GB of reflectance and ~80 MB of location per strip,
887 strips -- so everything goes to the data drive
(:func:`wara.planetary.datadir.data_root`) and is read through memory maps.

The files are ENVI rasters: a text ``.HDR`` (samples, lines, bands,
interleave, data type, byte order, wavelengths) beside a raw ``.IMG``. The
reflectance is band-interleaved-by-line ``float32``; ``-999`` marks bad
data. **No spectral parameter is computed here** (that is phase H);
this is the measured cube, located.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from .datadir import data_root
from .lp import _download_file, _http_get_text
from .lunarmap import LunarMap

ODE_REST = "https://oderest.rsl.wustl.edu/live2/"
M3_CITATION = ("Pieters et al. (2009), Curr. Sci. 96, 500; Green et al. "
               "(2011), JGR 116, E00G19; PDS CH1-ORB-L-M3-4-L2-REFLECTANCE-V1.0")

_ENVI_TYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2"}


@dataclass
class M3Strip:
    """One M3 Level-2 strip, as ODE describes it."""

    pdsid: str
    center: tuple
    lat: tuple
    lon: tuple
    time: str
    files: dict = field(default_factory=dict)   # file name -> URL

    @property
    def stem(self):
        return self.pdsid.rsplit("_", 2)[0]     # M3G20090113T183344

    @property
    def is_global_mode(self):
        return self.pdsid.startswith("M3G")


def _ode(params, timeout=120.0):
    url = ODE_REST + "?" + urlencode({"output": "JSON", "target": "moon",
                                      "ihid": "CH1-ORB", "iid": "M3", **params})
    data = json.loads(_http_get_text(url, timeout=timeout))["ODEResults"]
    if data.get("Error"):
        raise RuntimeError(f"ODE: {data['Error']}")
    products = (data.get("Products") or {}).get("Product", [])
    return products if isinstance(products, list) else [products]


def _files(product):
    files = product.get("Product_files", {}).get("Product_file", [])
    files = files if isinstance(files, list) else [files]
    return {f["FileName"]: f["URL"] for f in files}


def search_m3(lat, lon, limit=100, global_mode=True, timeout=120.0):
    """Level-2 strips whose footprints touch the box *lat* x *lon*.

    *lon* is east longitude in [-180, 180] or [0, 360]. Returns a list of
    :class:`M3Strip`, the L2 files and the matching L1B ``LOC``/``OBS``
    backplanes merged in, sorted by how close the strip's centre longitude
    is to the box's.
    """
    west, east = (float(x) % 360.0 for x in lon)
    products = _ode({"query": "product", "results": "fmp", "pt": "REFIMG",
                     "minlat": lat[0], "maxlat": lat[1], "westlon": west,
                     "eastlon": east, "limit": limit}, timeout)
    out = []
    for p in products:
        if global_mode and not p["pdsid"].startswith("M3G"):
            continue
        out.append(M3Strip(
            pdsid=p["pdsid"],
            center=(float(p["Center_latitude"]), float(p["Center_longitude"])),
            lat=(float(p["Minimum_latitude"]), float(p["Maximum_latitude"])),
            lon=(float(p["Westernmost_longitude"]),
                 float(p["Easternmost_longitude"])),
            time=p.get("UTC_start_time", ""), files=_files(p)))
    mid = (0.5 * (west + east)) % 360.0
    out.sort(key=lambda s: abs(((s.center[1] - mid) + 180) % 360 - 180))
    return out


def l1b_files(strip, timeout=120.0):
    """The strip's Level-1B files (``LOC``, ``OBS``, ``RDN``...) from ODE."""
    products = _ode({"query": "product", "results": "f", "pt": "CALIV3",
                     "productid": f"{strip.stem}*"}, timeout)
    files = {}
    for p in products:
        files.update(_files(p))
    return files


def m3_dir():
    return data_root("m3")


def download_strip(strip, parts=("RFL", "SUP", "LOC"), data_dir=None,
                   timeout=900.0, progress=None):
    """Fetch the strip's reflectance and backplanes (cached); returns paths.

    ``parts`` picks among ``RFL`` (reflectance, ~1.1 GB), ``SUP``
    (supplementary L2 bands), ``LOC`` and ``OBS`` (L1B geometry).
    """
    data_dir = Path(data_dir) if data_dir else m3_dir()
    files = dict(strip.files)
    if any(p in ("LOC", "OBS") for p in parts):
        files.update(l1b_files(strip))
    got = {}
    for part in parts:
        for ext in ("HDR", "IMG"):
            name = next((n for n in files if n.upper().endswith(f"_{part}.{ext}")),
                        None)
            if name is None:
                raise FileNotFoundError(f"{strip.pdsid}: no {part}.{ext} on ODE")
            dest = data_dir / name
            if not dest.exists():
                if progress:
                    progress(name)
                _download_file(files[name], dest, timeout=timeout,
                               chunk_size=1 << 20)
            if ext == "IMG":
                got[part] = dest
    return got


def read_envi_header(path):
    """An ENVI ``.HDR`` as a dict; ``{...}`` lists become lists of str."""
    text = Path(path).read_text(encoding="latin-1")
    out = {}
    for m in re.finditer(r"^\s*([\w ]+?)\s*=\s*(\{.*?\}|[^\n]*)", text,
                         re.MULTILINE | re.DOTALL):
        key, val = m.group(1).strip().lower(), m.group(2).strip()
        if val.startswith("{"):
            out[key] = [v.strip() for v in val[1:-1].split(",") if v.strip()]
        else:
            out[key] = val
    return out


def open_envi(img_path):
    """Memory-map an ENVI image as ``(lines, bands, samples)`` (any interleave).

    Returns ``(array, header)``; the array is a view on disk.
    """
    img_path = Path(img_path)
    hdr = read_envi_header(img_path.with_suffix(".HDR")
                           if img_path.with_suffix(".HDR").exists()
                           else img_path.with_suffix(".hdr"))
    samples, lines, bands = (int(hdr[k]) for k in ("samples", "lines", "bands"))
    dtype = np.dtype(_ENVI_TYPES[int(hdr["data type"])])
    dtype = dtype.newbyteorder(">" if int(hdr.get("byte order", 0)) else "<")
    offset = int(hdr.get("header offset", 0))
    inter = hdr.get("interleave", "bsq").lower()
    shape = {"bil": (lines, bands, samples), "bip": (lines, samples, bands),
             "bsq": (bands, lines, samples)}[inter]
    raw = np.memmap(img_path, dtype=dtype, mode="r", offset=offset, shape=shape)
    view = {"bil": raw, "bip": raw.transpose(0, 2, 1),
            "bsq": raw.transpose(1, 0, 2)}[inter]
    return view, hdr


def wavelengths(header):
    return np.array([float(w) for w in header["wavelength"]])


def band_index(header, nm):
    """Index of the band nearest *nm*."""
    return int(np.argmin(np.abs(wavelengths(header) - nm)))


def strip_points(rfl_path, loc_path, nm=750.0, stride=1):
    """``(lon, lat, reflectance)`` of every pixel of one band of a strip.

    ``stride`` thins lines and samples (``stride=4`` reads 1/16 of the strip
    for a quick look). Bad values (<= -999 or non-finite) are dropped.
    Longitude comes back in [-180, 180).
    """
    rfl, hdr = open_envi(rfl_path)
    loc, _ = open_envi(loc_path)
    k = band_index(hdr, nm)
    n = min(rfl.shape[0], loc.shape[0])
    sl = slice(0, n, stride)
    value = np.asarray(rfl[sl, k, ::stride], dtype=float)
    lon = np.asarray(loc[sl, 0, ::stride], dtype=float)
    lat = np.asarray(loc[sl, 1, ::stride], dtype=float)
    lon = (lon + 180.0) % 360.0 - 180.0
    good = np.isfinite(value) & (value > -998) & np.isfinite(lat)
    return lon[good], lat[good], value[good]


def grid_points(lon, lat, value, deg, name, unit="", lat_box=None,
                lon_box=None, **kw):
    """Bin scattered pixels onto a raster :class:`LunarMap` (mean per cell).

    The grid spans *lat_box* x *lon_box* (default: the points' extent,
    snapped outward to whole cells).
    """
    lat_box = lat_box or (np.floor(lat.min() / deg) * deg,
                          np.ceil(lat.max() / deg) * deg)
    lon_box = lon_box or (np.floor(lon.min() / deg) * deg,
                          np.ceil(lon.max() / deg) * deg)
    lat_e = np.arange(lat_box[0], lat_box[1] + deg / 2, deg)
    lon_e = np.arange(lon_box[0], lon_box[1] + deg / 2, deg)
    n, _, _ = np.histogram2d(lat, lon, bins=[lat_e, lon_e])
    s, _, _ = np.histogram2d(lat, lon, bins=[lat_e, lon_e], weights=value)
    values = np.divide(s, n, out=np.full(n.shape, np.nan), where=n > 0)
    return LunarMap.from_raster(values, lat_e, lon_e, name=name, unit=unit,
                                citation=M3_CITATION,
                                meta={"samples_per_cell": n}, **kw)
