"""Kaguya (SELENE) gamma-ray spectrometer maps from JAXA's DARTS archive.

Kaguya carried a high-purity germanium spectrometer (Hasebe et al. 2008;
Kobayashi et al. 2010): ~0.3 % resolution at 1.3 MeV against Lunar
Prospector's ~10 % BGO, so lines LP blends -- U among the Th series, Fe
7.631/7.646 MeV beside Ti, Si, O -- stand apart. Two derived products, each
a 1 pixel/degree simple-cylindrical image (360 x 180, north up, -180..180),
live under ``https://data.darts.isas.jaxa.jp/pub/pds3/``:

* ``sln-l-grs-5-nuclide-map-v1.0`` -- **mass concentrations** of K, Th, U
  (2007-12-14 to 2008-12-16, 100 km) and Ca (2009, ~50 km).
* ``sln-l-grs-5-gamma-ray-map-v1.0`` -- **line count rates** of Al, Ca, Fe,
  K, Mg, O, Si, Th, Ti, U. The archive says plainly the net counts are
  *not* corrected for spacecraft or instrument backgrounds: use them for
  shape and ratios, not absolute level.

Both are labelled preliminary. **Acknowledgement:** DARTS asks users to
acknowledge the SELENE GRS team and the SELENE Data Archive, and that
SELENE is a JAXA mission.

The nuclide labels carry a comment that *true value = stored x scaling -
offset*, against the PDS3 convention (``+ OFFSET``). Which is right is
settled by the data -- regress on Lunar Prospector's thorium, which agrees
with Kaguya's to ~10 % in the literature -- and :data:`NUCLIDE_OFFSET_SIGN`
records the answer (see the lab notes, phase 0).
"""
from __future__ import annotations

from pathlib import Path

from .lp import LP_DATA_DIR, _download_file
from .lunarmap import KM_PER_DEG, LunarMap
from .pds3 import read_image

DARTS_BASE_URL = "https://data.darts.isas.jaxa.jp/pub/pds3/"
KAGUYA_DIR = LP_DATA_DIR / "kaguya"
KAGUYA_CITATION = ("SELENE GRS team / SELENE Data Archive (JAXA DARTS); "
                   "Kobayashi et al. (2010); Yamashita et al. (2010)")

NUCLIDE_SET = "sln-l-grs-5-nuclide-map-v1.0"
INTENSITY_SET = "sln-l-grs-5-gamma-ray-map-v1.0"

#: product key -> (data set, file stem, title, unit)
KAGUYA_PRODUCTS = {
    **{f"nuclide_{el}": (NUCLIDE_SET, f"GRS_NMAP_{el}_{period}",
                         f"{el} (Kaguya GRS)", unit)
       for el, period, unit in (("K", "071214_081216", "ppm"),
                                ("Th", "071214_081216", "ppm"),
                                ("U", "071214_081216", "ppm"),
                                ("Ca", "090210_090527", "wt%"))},
    **{f"intensity_{el}": (INTENSITY_SET, f"GRS_IMAP_{el}_071214_081216",
                           f"{el} line rate (Kaguya GRS)", "counts/s")
       for el in ("Al", "Ca", "Fe", "K", "Mg", "O", "Si", "Th", "Ti", "U")},
}

#: How the nuclide maps' OFFSET applies (-1: subtracted, as their label
#: comment says). Settled against LP thorium in phase 0; see the notes.
NUCLIDE_OFFSET_SIGN = -1.0

#: Kaguya's spatial resolution at 100 km is comparable to LP's at 100 km
#: (an unshielded detector sees ~150 km across).
FOOTPRINT_KM = 150.0


def download_kaguya(key, data_dir=KAGUYA_DIR, timeout=120.0):
    """Fetch one product's .lbl and .img (cached). Returns the label path."""
    if key not in KAGUYA_PRODUCTS:
        raise ValueError(f"no Kaguya product {key!r}; pick from "
                         f"{sorted(KAGUYA_PRODUCTS)}")
    dataset, stem, _, _ = KAGUYA_PRODUCTS[key]
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("lbl", "img"):
        dest = data_dir / f"{stem}.{ext}"
        if not dest.exists():
            _download_file(f"{DARTS_BASE_URL}{dataset}/data/{dest.name}", dest,
                           timeout=timeout)
    return data_dir / f"{stem}.lbl"


def read_kaguya(key, data_dir=KAGUYA_DIR, download=True, offset_sign=None):
    """One Kaguya GRS map as a :class:`~wara.planetary.lunarmap.LunarMap`.

    ``offset_sign`` overrides :data:`NUCLIDE_OFFSET_SIGN` for the nuclide
    maps (the intensity maps use the PDS3 ``+ OFFSET``).
    """
    dataset, stem, title, unit = KAGUYA_PRODUCTS[key]
    label = Path(data_dir) / f"{stem}.lbl"
    if not label.exists():
        if not download:
            raise FileNotFoundError(label)
        download_kaguya(key, data_dir)
    if offset_sign is None:
        offset_sign = NUCLIDE_OFFSET_SIGN if dataset == NUCLIDE_SET else 1.0
    values, lbl = read_image(label, offset_sign=offset_sign)
    proj = lbl["IMAGE_MAP_PROJECTION"]
    if str(proj["MAP_PROJECTION_TYPE"]) != "SIMPLE CYLINDRICAL" or \
            float(proj["WESTERNMOST_LONGITUDE"]) != -180.0:
        raise ValueError(f"{stem}: unexpected projection {proj}")
    return LunarMap.from_raster(
        values, north_up=True, name=title, unit=unit,
        footprint_km=FOOTPRINT_KM,
        source=f"{DARTS_BASE_URL}{dataset}/data/{stem}.img",
        citation=KAGUYA_CITATION,
        meta={"key": key, "km_per_pixel": KM_PER_DEG,
              "comment": lbl.get("COMMENT_TEXT", "")})
