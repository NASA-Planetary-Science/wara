"""LRO LOLA global topography (Gridded Data Record DEMs).

The Lunar Orbiter Laser Altimeter (LOLA, on Lunar Reconnaissance Orbiter)
global cylindrical DEMs from the PDS Geosciences node:

    https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/

``ldem_<ppd>.img`` is a raw little-endian int16 raster at ``ppd`` pixels per
degree (4 ppd = 1440x720 ~2 MB, 16 ppd = 5760x2880 ~33 MB, ...), row 0 at
+90 deg latitude, column 0 at 0 deg east longitude. Height in meters =
DN * 0.5 relative to the 1737.4 km reference sphere (per the .lbl label,
which is parsed rather than trusted blindly).

Used by the Planetary tab to (a) drape an elevation colormap over the Moon
and (b) displace the globe mesh radially — real 3D relief that the elemental
abundance maps of :mod:`wara.planetary.abundance` can be draped onto, so
topography and composition can be correlated visually.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .lp import _USER_AGENT, LP_DATA_DIR

LOLA_BASE_URL = (
    "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/"
    "data/lola_gdr/cylindrical/img/"
)

# Global cylindrical DEMs offered (pixels per degree): 4 (2 MB), 16 (33 MB),
# 64 (531 MB) and 128 (2.1 GB). The last two are "heavy": they download to the
# data drive (:func:`wara.planetary.datadir.data_root`), not the package.
LOLA_RESOLUTIONS = (4, 16, 64, 128)
HEAVY_PPD = 64


def lola_dir(ppd, data_dir=None):
    """Where a DEM of *ppd* lives: *data_dir*, else package or data drive."""
    if data_dir is not None:
        return Path(data_dir)
    if ppd >= HEAVY_PPD:
        from .datadir import data_root
        return data_root("lola")
    return LP_DATA_DIR


def lola_filename(ppd=4, ext="img"):
    if ppd not in LOLA_RESOLUTIONS:
        raise ValueError(f"resolution must be one of {LOLA_RESOLUTIONS} "
                         f"pixels/degree")
    return f"ldem_{ppd}.{ext}"


def download_lola_dem(ppd=4, data_dir=None, timeout=120.0):
    """Fetch one LOLA DEM (.img raster + .lbl label) into ``data_dir``.
    Cached: nothing is re-downloaded. Returns the local .img path."""
    data_dir = lola_dir(ppd, data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("lbl", "img"):
        dest = data_dir / lola_filename(ppd, ext)
        if dest.exists():
            continue
        req = Request(LOLA_BASE_URL + dest.name,
                      headers={"User-Agent": _USER_AGENT})
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dest)
    return data_dir / lola_filename(ppd, "img")


def _label_value(text, key):
    m = re.search(rf"^\s*{key}\s*=\s*([^\s<]+)", text, re.MULTILINE)
    if m is None:
        raise ValueError(f"key {key!r} not found in LOLA label")
    return m.group(1)


def read_lola_dem(ppd=4, data_dir=None):
    """Read a downloaded LOLA DEM into ``{"elev_km": 2D array, "ppd": ppd}``.

    ``elev_km`` has shape ``(180*ppd, 360*ppd)`` with row 0 at +90 latitude
    and column 0 at 0 east longitude; values are elevation in km relative to
    the 1737.4 km reference sphere. Raster geometry and scaling are taken
    from the .lbl label.
    """
    data_dir = lola_dir(ppd, data_dir)
    label = (data_dir / lola_filename(ppd, "lbl")).read_text(errors="replace")
    lines = int(_label_value(label, "LINES"))
    samples = int(_label_value(label, "LINE_SAMPLES"))
    bits = int(_label_value(label, "SAMPLE_BITS"))
    stype = _label_value(label, "SAMPLE_TYPE")
    scale = float(_label_value(label, "SCALING_FACTOR"))
    if bits != 16 or stype != "LSB_INTEGER":
        raise ValueError(f"unexpected LOLA sample format: {bits}-bit {stype}")
    raw = np.fromfile(data_dir / lola_filename(ppd, "img"), dtype="<i2")
    if raw.size != lines * samples:
        raise ValueError(f"LOLA raster size mismatch: {raw.size} values for "
                         f"{lines}x{samples}")
    elev_km = raw.reshape(lines, samples).astype(float) * scale / 1000.0
    return {"elev_km": elev_km, "ppd": ppd}


def elevation_grid(dem, lon_axis, lat_axis):
    """Sample a LOLA DEM onto a regular lon/lat grid.

    ``lon_axis`` (degrees east in [-180, 180]) and ``lat_axis`` ([-90, 90]),
    both ascending — e.g. the globe's :func:`~wara.planetary.moon.sphere_mesh`
    axes. Returns elevation in km, shape ``(len(lat_axis), len(lon_axis))``.
    """
    elev = dem["elev_km"]
    h, w = elev.shape
    lon = np.asarray(lon_axis, dtype=float) % 360.0        # raster starts at 0E
    lat = np.asarray(lat_axis, dtype=float)
    col = np.clip((lon / 360.0 * w).astype(int), 0, w - 1)
    row = np.clip(((90.0 - lat) / 180.0 * h).astype(int), 0, h - 1)
    return elev[np.ix_(row, col)]


def lola_map(ppd=4, lat=(-90.0, 90.0), lon=(-180.0, 180.0), data_dir=None,
             download=True):
    """LOLA elevation (km above 1737.4 km) as a :class:`LunarMap`.

    *lat*/*lon* crop a window (snapped outward to whole pixels) read through a
    memory map, so a 2 GB 128-ppd DEM never has to sit in memory whole. The
    window may not cross the -180/180 seam.
    """
    from .lunarmap import LunarMap

    data_dir = lola_dir(ppd, data_dir)
    img = data_dir / lola_filename(ppd, "img")
    if not img.exists():
        if not download:
            raise FileNotFoundError(img)
        download_lola_dem(ppd, data_dir)
    label = (data_dir / lola_filename(ppd, "lbl")).read_text(errors="replace")
    lines = int(_label_value(label, "LINES"))
    samples = int(_label_value(label, "LINE_SAMPLES"))
    scale = float(_label_value(label, "SCALING_FACTOR"))
    raw = np.memmap(img, dtype="<i2", mode="r", shape=(lines, samples))
    step = 1.0 / ppd
    r0 = int(np.floor((90.0 - lat[1]) * ppd))
    r1 = int(np.ceil((90.0 - lat[0]) * ppd))
    # The raster starts at 0 E: put the window's columns in 0..360 order.
    c0 = int(np.floor(((lon[0] + 360.0) % 360.0) * ppd))
    width = int(np.ceil((lon[1] - lon[0]) * ppd))
    cols = (c0 + np.arange(width)) % samples
    block = np.asarray(raw[r0:r1][:, cols], dtype=np.float32) * (scale / 1000.0)
    lat_edges = 90.0 - np.arange(r1, r0 - 1, -1) * step
    lon_w = c0 * step
    lon_w = lon_w - 360.0 if lon_w >= 180.0 else lon_w
    lon_edges = lon_w + np.arange(width + 1) * step
    if lon_edges[-1] > 180.0 + 1e-9:
        raise ValueError("the window crosses the 180 deg seam; split it")
    return LunarMap.from_raster(
        block[::-1], lat_edges, lon_edges, name=f"LOLA elevation ({ppd} ppd)",
        unit="km", source=LOLA_BASE_URL + img.name,
        citation="Smith et al. (2010); LRO LOLA GDR",
        meta={"ppd": ppd})
