"""One type for every map of the Moon: :class:`LunarMap`.

Lunar datasets come on two kinds of grid, and comparing, fusing or drawing
them needs both to speak one language:

* **pixels** -- an equal-area table, each row a lat/lon box (the LP-GRS
  Level-5 abundances, the LP "special products" in their ASCII form). Boxes
  widen in longitude toward the poles so every pixel covers the same ground.
* **raster** -- a regular grid in simple cylindrical projection (LOLA,
  Kaguya, the LP magnetometer, Diviner). Its cells shrink as ``cos(lat)``,
  which every average here weights for.

A :class:`LunarMap` carries the values, their **uncertainty** when the
product has one, and the instrument's **footprint** (FWHM on the ground, km)
-- the quantity fusion needs most, since a gamma-ray pixel is not a sample of
the ground under its centre but a blur of everything within a footprint.

Conventions follow :mod:`wara.planetary.moon`: planetocentric, east-positive
longitude in ``[-180, 180)``, latitude ascending from south to north. Raster
``values`` are ``(n_lat, n_lon)`` with row 0 at the **south** edge; readers of
north-up products flip on the way in.

Plotting (:mod:`wara.planetary.mapplot`) and 3D (:mod:`wara.planetary
.render3d`) take a :class:`LunarMap` and nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .moon import R_MOON_KM, wrap_lon

KM_PER_DEG = np.pi * R_MOON_KM / 180.0      # 30.32 km per degree of arc


def _ascending(edges, name):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be 1-D and strictly ascending")
    return edges


def regular_edges(deg):
    """Lon and lat edges of a global grid of ``deg``-degree cells."""
    n_lon, n_lat = int(round(360 / deg)), int(round(180 / deg))
    if not np.isclose(n_lon * deg, 360) or not np.isclose(n_lat * deg, 180):
        raise ValueError(f"{deg} deg does not divide the globe evenly")
    return (np.linspace(-180.0, 180.0, n_lon + 1),
            np.linspace(-90.0, 90.0, n_lat + 1))


@dataclass
class LunarMap:
    """A quantity over the Moon, with its uncertainty and footprint.

    Build one with :meth:`from_raster` or :meth:`from_pixels`; readers do.
    ``kind`` is ``"raster"`` or ``"pixels"``. For a raster, ``lat_edges`` and
    ``lon_edges`` bound the cells; for pixels, ``bounds`` is ``(n, 4)`` of
    ``(lat_s, lat_n, lon_w, lon_e)``.
    """

    name: str
    unit: str
    kind: str
    values: np.ndarray
    sigma: np.ndarray | None = None
    lat_edges: np.ndarray | None = None
    lon_edges: np.ndarray | None = None
    bounds: np.ndarray | None = None
    footprint_km: float | None = None
    source: str = ""
    citation: str = ""
    meta: dict = field(default_factory=dict)

    # ── construction ────────────────────────────────────────────────────────
    @classmethod
    def from_raster(cls, values, lat_edges=None, lon_edges=None, *, name,
                    unit="", sigma=None, north_up=False, lon0=-180.0, **kw):
        """A raster map. Edges default to the global grid the shape implies.

        ``north_up`` flips products whose row 0 is the north edge.
        ``lon0`` is the western edge of column 0 (``0`` for 0..360 products,
        which are rolled to start at -180).
        """
        values = np.asarray(values, dtype=float)
        if values.ndim != 2:
            raise ValueError("raster values must be 2-D (n_lat, n_lon)")
        sigma = None if sigma is None else np.asarray(sigma, dtype=float)
        if north_up:
            values = values[::-1]
            sigma = None if sigma is None else sigma[::-1]
        n_lat, n_lon = values.shape
        if lon0 != -180.0:
            if not np.isclose((lon0 + 180.0) % (360.0 / n_lon), 0) and \
                    not np.isclose(lon0 % 360.0, 0):
                raise ValueError("lon0 must fall on a cell edge")
            shift = int(round(((lon0 + 180.0) % 360.0) / (360.0 / n_lon)))
            values = np.roll(values, shift, axis=1)
            sigma = None if sigma is None else np.roll(sigma, shift, axis=1)
        if lat_edges is None:
            lat_edges = np.linspace(-90.0, 90.0, n_lat + 1)
        if lon_edges is None:
            lon_edges = np.linspace(-180.0, 180.0, n_lon + 1)
        lat_edges = _ascending(lat_edges, "lat_edges")
        lon_edges = _ascending(lon_edges, "lon_edges")
        if (len(lat_edges) - 1, len(lon_edges) - 1) != values.shape:
            raise ValueError(f"edges imply {(len(lat_edges) - 1, len(lon_edges) - 1)}"
                             f" cells but values are {values.shape}")
        if sigma is not None and sigma.shape != values.shape:
            raise ValueError("sigma must have the shape of values")
        return cls(name=name, unit=unit, kind="raster", values=values,
                   sigma=sigma, lat_edges=lat_edges, lon_edges=lon_edges, **kw)

    @classmethod
    def from_pixels(cls, lat_s, lat_n, lon_w, lon_e, values, *, name, unit="",
                    sigma=None, **kw):
        """An equal-area (or any box) pixel table."""
        bounds = np.column_stack([lat_s, lat_n, lon_w, lon_e]).astype(float)
        values = np.asarray(values, dtype=float).ravel()
        if len(values) != len(bounds):
            raise ValueError("one value per pixel")
        if np.any(bounds[:, 1] <= bounds[:, 0]) or np.any(bounds[:, 3] <= bounds[:, 2]):
            raise ValueError("every pixel needs lat_n > lat_s and lon_e > lon_w")
        sigma = None if sigma is None else np.asarray(sigma, float).ravel()
        return cls(name=name, unit=unit, kind="pixels", values=values,
                   sigma=sigma, bounds=bounds, **kw)

    # ── geometry ────────────────────────────────────────────────────────────
    @property
    def shape(self):
        return self.values.shape

    @property
    def lat_centers(self):
        self._need("raster")
        return 0.5 * (self.lat_edges[1:] + self.lat_edges[:-1])

    @property
    def lon_centers(self):
        self._need("raster")
        return 0.5 * (self.lon_edges[1:] + self.lon_edges[:-1])

    @property
    def resolution_deg(self):
        """Cell size in degrees (raster), or the equatorial pixel width."""
        if self.kind == "raster":
            return float(np.median(np.diff(self.lat_edges)))
        return float(np.median(self.bounds[:, 1] - self.bounds[:, 0]))

    def areas(self):
        """Cell or pixel areas in km^2 (exact on the sphere)."""
        r2 = R_MOON_KM ** 2
        if self.kind == "raster":
            band = np.diff(np.sin(np.radians(self.lat_edges)))
            width = np.radians(np.diff(self.lon_edges))
            return r2 * np.outer(band, width)
        b = self.bounds
        return r2 * (np.sin(np.radians(b[:, 1])) - np.sin(np.radians(b[:, 0]))) \
            * np.radians(b[:, 3] - b[:, 2])

    def _need(self, kind):
        if self.kind != kind:
            raise ValueError(f"needs a {kind} map, this one is {self.kind}")

    # ── lookup ──────────────────────────────────────────────────────────────
    def _pixel_index(self):
        """Per latitude band: (lat_s, lat_n, sorted lon_w, row indices)."""
        if "_bands" not in self.meta:
            b = self.bounds
            keys = np.round(b[:, :2], 6)
            bands = []
            for key in np.unique(keys, axis=0):
                rows = np.flatnonzero(np.all(keys == key, axis=1))
                rows = rows[np.argsort(b[rows, 2])]
                bands.append((key[0], key[1], b[rows, 2], b[rows, 3], rows))
            bands.sort(key=lambda t: t[0])
            self.meta["_bands"] = bands
        return self.meta["_bands"]

    def index(self, lon, lat):
        """Indices of the cell or pixel holding each (lon, lat); -1 outside.

        Raster: a tuple ``(i_lat, j_lon)``. Pixels: one row index array.
        """
        lon = wrap_lon(np.asarray(lon, dtype=float))
        lat = np.asarray(lat, dtype=float)
        if self.kind == "raster":
            i = np.searchsorted(self.lat_edges, lat, side="right") - 1
            j = np.searchsorted(self.lon_edges, lon, side="right") - 1
            i = np.where(lat == self.lat_edges[-1], len(self.lat_edges) - 2, i)
            j = np.where(lon == self.lon_edges[-1], len(self.lon_edges) - 2, j)
            bad = (i < 0) | (i >= self.shape[0]) | (j < 0) | (j >= self.shape[1])
            return np.where(bad, -1, i), np.where(bad, -1, j)
        out = np.full(np.shape(lon), -1, dtype=int)
        flat_lon, flat_lat, flat_out = lon.ravel(), lat.ravel(), out.ravel()
        for lat_s, lat_n, lon_w, lon_e, rows in self._pixel_index():
            inside = (flat_lat >= lat_s) & ((flat_lat < lat_n) | (lat_n >= 90.0)
                                            & (flat_lat <= lat_n))
            if not inside.any():
                continue
            k = np.searchsorted(lon_w, flat_lon[inside], side="right") - 1
            k = np.clip(k, 0, len(rows) - 1)
            hit = flat_lon[inside] <= lon_e[k]
            idx = np.where(hit, rows[k], -1)
            flat_out[np.flatnonzero(inside)] = idx
        return flat_out.reshape(np.shape(lon))

    def sample(self, lon, lat, which="values"):
        """Values (or ``which="sigma"``) at points; NaN outside the map."""
        data = self.values if which == "values" else self.sigma
        if data is None:
            raise ValueError(f"{self.name} carries no {which}")
        if self.kind == "raster":
            i, j = self.index(lon, lat)
            out = data[np.clip(i, 0, None), np.clip(j, 0, None)]
            return np.where(i < 0, np.nan, out)
        k = self.index(lon, lat)
        return np.where(k < 0, np.nan, data[np.clip(k, 0, None)])

    # ── regridding ──────────────────────────────────────────────────────────
    def to_raster(self, deg=None, lat_edges=None, lon_edges=None):
        """This map on a regular grid.

        A pixel table is painted cell by cell (each cell takes the pixel under
        its centre). A raster is **block-averaged** with area weights when
        the target is an integer multiple of its cell, and sampled at cell
        centres otherwise (refining).
        """
        if lat_edges is None or lon_edges is None:
            if deg is None:
                raise ValueError("give deg or both edge arrays")
            lon_edges, lat_edges = regular_edges(deg)
        lat_c = 0.5 * (lat_edges[1:] + lat_edges[:-1])
        lon_c = 0.5 * (lon_edges[1:] + lon_edges[:-1])
        if self.kind == "raster":
            f_lat = (len(self.lat_edges) - 1) / (len(lat_edges) - 1)
            f_lon = (len(self.lon_edges) - 1) / (len(lon_edges) - 1)
            aligned = (np.allclose(lat_edges[[0, -1]], self.lat_edges[[0, -1]])
                       and np.allclose(lon_edges[[0, -1]], self.lon_edges[[0, -1]]))
            if aligned and f_lat >= 1 and f_lon >= 1 and \
                    float(f_lat).is_integer() and float(f_lon).is_integer():
                return self._block_mean(int(f_lat), int(f_lon), lat_edges,
                                        lon_edges)
        lon_g, lat_g = np.meshgrid(lon_c, lat_c)
        values = self.sample(lon_g, lat_g)
        sigma = None if self.sigma is None else self.sample(lon_g, lat_g, "sigma")
        return replace(self, kind="raster", values=values, sigma=sigma,
                       lat_edges=np.asarray(lat_edges, float),
                       lon_edges=np.asarray(lon_edges, float), bounds=None,
                       meta={k: v for k, v in self.meta.items()
                             if not k.startswith("_")})

    def _block_mean(self, f_lat, f_lon, lat_edges, lon_edges):
        n_lat, n_lon = len(lat_edges) - 1, len(lon_edges) - 1
        w = self.areas()
        good = np.isfinite(self.values)
        wv = np.where(good, w, 0.0)

        def blocks(a):
            return a.reshape(n_lat, f_lat, n_lon, f_lon).sum(axis=(1, 3))

        wsum = blocks(wv)
        mean = blocks(np.where(good, self.values, 0.0) * wv)
        values = np.divide(mean, wsum, out=np.full((n_lat, n_lon), np.nan),
                           where=wsum > 0)
        sigma = None
        if self.sigma is not None:
            # Independent cells: sigma of a weighted mean.
            var = blocks(np.where(good, self.sigma, 0.0) ** 2 * wv ** 2)
            sigma = np.divide(np.sqrt(var), wsum,
                              out=np.full((n_lat, n_lon), np.nan), where=wsum > 0)
        return replace(self, values=values, sigma=sigma,
                       lat_edges=np.asarray(lat_edges, float),
                       lon_edges=np.asarray(lon_edges, float),
                       meta={k: v for k, v in self.meta.items()
                             if not k.startswith("_")})

    def to_pixels(self, template):
        """Area-weighted mean of this map inside every pixel of *template*.

        *template* is a pixel :class:`LunarMap` (e.g. the PDS 2-degree
        table), so two products can be compared pixel for pixel. This map is
        sampled on a grid ~8x finer than the template's pixels first.
        """
        template._need("pixels")
        step = min(self.resolution_deg, template.resolution_deg / 8.0)
        step = 180.0 / int(np.ceil(180.0 / step))
        fine = self if (self.kind == "raster" and
                        np.isclose(self.resolution_deg, step)) \
            else self.to_raster(step)
        lon_g, lat_g = np.meshgrid(fine.lon_centers, fine.lat_centers)
        k = template.index(lon_g, lat_g).ravel()
        w = fine.areas().ravel()
        v = fine.values.ravel()
        good = (k >= 0) & np.isfinite(v)
        n = len(template.values)
        wsum = np.bincount(k[good], weights=w[good], minlength=n)
        vsum = np.bincount(k[good], weights=(w * v)[good], minlength=n)
        values = np.divide(vsum, wsum, out=np.full(n, np.nan), where=wsum > 0)
        return LunarMap.from_pixels(*template.bounds.T, values, name=self.name,
                                    unit=self.unit,
                                    footprint_km=self.footprint_km,
                                    source=self.source, citation=self.citation)

    # ── smoothing ───────────────────────────────────────────────────────────
    def smoothed(self, fwhm_km):
        """Convolved with a Gaussian of ``fwhm_km`` on the ground.

        Separable on the raster: along latitude with a fixed kernel, along
        each row with one widened by ``1/cos(lat)`` and wrapped in longitude.
        Within a few percent of the true spherical kernel below ~70 deg;
        rows nearer the poles are smoothed over the whole row at most. NaN
        cells are ignored (normalised convolution). The result's footprint is
        the quadrature sum of the two.
        """
        self._need("raster")
        from scipy.ndimage import convolve1d

        sigma_deg = fwhm_km / (2 * np.sqrt(2 * np.log(2))) / KM_PER_DEG
        dlat = np.diff(self.lat_edges).mean()
        dlon = np.diff(self.lon_edges).mean()
        good = np.isfinite(self.values)
        num = np.where(good, self.values, 0.0)
        den = good.astype(float)

        def kernel(sig_cells, n_max):
            half = int(min(np.ceil(4 * sig_cells), n_max))
            x = np.arange(-half, half + 1)
            k = np.exp(-0.5 * (x / max(sig_cells, 1e-6)) ** 2)
            return k / k.sum()

        k_lat = kernel(sigma_deg / dlat, self.shape[0] // 2)
        num = convolve1d(num, k_lat, axis=0, mode="nearest")
        den = convolve1d(den, k_lat, axis=0, mode="nearest")
        for i, lat in enumerate(self.lat_centers):
            c = max(np.cos(np.radians(lat)), 1e-3)
            k_lon = kernel(sigma_deg / c / dlon, self.shape[1] // 2)
            num[i] = convolve1d(num[i], k_lon, mode="wrap")
            den[i] = convolve1d(den[i], k_lon, mode="wrap")
        values = np.divide(num, den, out=np.full(self.shape, np.nan),
                           where=den > 1e-9)
        fp = fwhm_km if self.footprint_km is None else \
            float(np.hypot(fwhm_km, self.footprint_km))
        return replace(self, values=values, sigma=None, footprint_km=fp,
                       meta={**{k: v for k, v in self.meta.items()
                                if not k.startswith("_")},
                             "smoothed_km": fwhm_km})

    # ── statistics ──────────────────────────────────────────────────────────
    def region_mask(self, lat=(-90, 90), lon=(-180, 180)):
        """Cells/pixels whose centres fall in a lat/lon box."""
        if self.kind == "raster":
            lon_g, lat_g = np.meshgrid(self.lon_centers, self.lat_centers)
        else:
            lat_g = self.bounds[:, :2].mean(axis=1)
            lon_g = self.bounds[:, 2:].mean(axis=1)
        return ((lat_g >= lat[0]) & (lat_g <= lat[1])
                & (lon_g >= lon[0]) & (lon_g <= lon[1]))

    def mean(self, mask=None):
        """Area-weighted mean (over *mask* if given), NaNs ignored."""
        w = self.areas()
        good = np.isfinite(self.values)
        if mask is not None:
            good &= mask
        return float(np.sum(w[good] * self.values[good]) / np.sum(w[good]))

    def compare(self, other, template=None):
        """Pixel-for-pixel comparison with *other*.

        Both maps are brought onto *template*'s pixels (default: this map's
        own pixels, or a 2-degree grid for two rasters). Returns a dict with
        the paired values ``x`` (this) and ``y`` (other), their area weights,
        the weighted least-squares ``slope``/``intercept`` of y on x, the
        correlation ``r`` and the rms difference.
        """
        if template is None:
            template = self if self.kind == "pixels" else (
                other if other.kind == "pixels" else None)
        if template is None:
            a, b = self.to_raster(2.0), other.to_raster(2.0)
        else:
            a = self if self is template else self.to_pixels(template)
            b = other if other is template else other.to_pixels(template)
        x, y, w = a.values.ravel(), b.values.ravel(), a.areas().ravel()
        good = np.isfinite(x) & np.isfinite(y)
        x, y, w = x[good], y[good], w[good]
        slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(w))
        r = float(np.corrcoef(x, y)[0, 1])
        return {"x": x, "y": y, "w": w, "slope": float(slope),
                "intercept": float(intercept), "r": r,
                "rms": float(np.sqrt(np.average((y - x) ** 2, weights=w))),
                "n": int(good.sum())}

    # ── persistence ─────────────────────────────────────────────────────────
    def save(self, path):
        """Write to ``.npz`` (values, sigma, grid, and the text fields)."""
        arrays = {k: getattr(self, k) for k in
                  ("values", "sigma", "lat_edges", "lon_edges", "bounds")
                  if getattr(self, k) is not None}
        text = {k: str(getattr(self, k)) for k in
                ("name", "unit", "kind", "source", "citation")}
        np.savez_compressed(path, **arrays, **text,
                            footprint_km=np.nan if self.footprint_km is None
                            else self.footprint_km)
        return Path(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            fp = float(z["footprint_km"])
            return cls(name=str(z["name"]), unit=str(z["unit"]),
                       kind=str(z["kind"]), values=z["values"],
                       sigma=z.get("sigma"),
                       lat_edges=z.get("lat_edges"),
                       lon_edges=z.get("lon_edges"),
                       bounds=z.get("bounds"),
                       footprint_km=None if np.isnan(fp) else fp,
                       source=str(z["source"]), citation=str(z["citation"]))

    def __repr__(self):
        fp = f", footprint {self.footprint_km:g} km" if self.footprint_km else ""
        return (f"LunarMap({self.name!r} [{self.unit}], {self.kind} "
                f"{self.shape}, {self.resolution_deg:g} deg{fp})")
