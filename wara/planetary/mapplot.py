"""Quick, publication-grade 2D views of a :class:`~wara.planetary.lunarmap.LunarMap`.

Four projections, because each answers a different question:

* ``"equirect"`` -- simple cylindrical, the archive's own grid: what the data
  *are*, pixel for pixel.
* ``"mollweide"`` -- equal-area: what the Moon *looks like* in proportion; the
  polar regions are not inflated.
* ``"north"`` / ``"south"`` -- polar azimuthal-equidistant caps to a chosen
  latitude: hydrogen, cold traps and permanent shadow live here, and a
  cylindrical map smears them across its top and bottom rows.

Everything is matplotlib, so figures go straight into a paper. Colour limits
default to the 1st-99th percentile so a few hot pixels do not wash out a map.
"""
from __future__ import annotations

import numpy as np

from .lunarmap import LunarMap
from .moon import LUNAR_LANDMARKS

PROJECTIONS = ("equirect", "mollweide", "north", "south")


def _as_raster(m, max_cells=1440 * 720):
    if m.kind == "raster":
        if m.values.size > max_cells:
            f = int(np.ceil(np.sqrt(m.values.size / max_cells)))
            while (m.shape[0] % f) or (m.shape[1] % f):
                f += 1
            return m.to_raster(lat_edges=m.lat_edges[::f], lon_edges=m.lon_edges[::f])
        return m
    res = max(0.25, min(1.0, m.resolution_deg / 2))
    res = 180.0 / round(180.0 / res)
    return m.to_raster(res)


def color_limits(values, pct=(1, 99), symmetric=False):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, pct)
    if symmetric:
        a = max(abs(lo), abs(hi))
        return -a, a
    return float(lo), float(hi)


def hillshade(elev, dx_km, dy_km, azimuth=315.0, altitude=35.0):
    """Lambertian shading of a DEM (km) with the sun at (azimuth, altitude).

    ``dx_km`` may be a column (one value per row): on a lon/lat grid a cell
    narrows as cos(lat), and a scalar would flatten the high latitudes.
    """
    gy = np.gradient(elev, axis=0) / dy_km
    gx = np.gradient(elev, axis=1) / np.asarray(dx_km)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(azimuth), np.radians(altitude)
    shade = (np.sin(alt) * np.cos(slope)
             + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    return np.clip(shade, 0, 1)


def _draw(ax, projection, lon_e, lat_e, values, cap_lat, **kw):
    """One pcolormesh of a south-up raster in *projection*."""
    kw.update(shading="flat", rasterized=True)
    if projection == "equirect":
        return ax.pcolormesh(lon_e, lat_e, values, **kw)
    if projection == "mollweide":
        return ax.pcolormesh(np.radians(lon_e), np.radians(lat_e), values, **kw)
    north = projection == "north"
    rows = np.flatnonzero((lat_e >= cap_lat) if north else (lat_e <= -cap_lat))
    return ax.pcolormesh(np.radians(lon_e), 90.0 - np.abs(lat_e[rows]),
                         values[rows[0]:rows[-1]], **kw)


def plot_map(m: LunarMap, ax=None, projection="equirect", cmap="viridis",
             vmin=None, vmax=None, symmetric=False, colorbar=True,
             title=None, landmarks=False, cap_lat=60.0, shade=None,
             shade_alpha=0.35, label=None):
    """Draw *m* on *ax* (created if absent, with the right projection).

    ``shade`` is an optional hillshade (e.g. from LOLA) laid over the
    colours at ``shade_alpha``: a :class:`LunarMap`, or a global array whose
    shape gives its grid. It is drawn on its own cells, so it need not
    share the map's resolution. Returns the axes.
    """
    import matplotlib.pyplot as plt

    if projection not in PROJECTIONS:
        raise ValueError(f"projection must be one of {PROJECTIONS}")
    r = _as_raster(m)
    if vmin is None or vmax is None:
        lo, hi = color_limits(r.values, symmetric=symmetric)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    if ax is None:
        sub = {"mollweide": {"projection": "mollweide"},
               "north": {"projection": "polar"},
               "south": {"projection": "polar"}}.get(projection, {})
        _, ax = plt.subplots(figsize=(9, 4.8) if projection in
                             ("equirect", "mollweide") else (6, 6),
                             subplot_kw=sub)
    kw = {"cmap": cmap, "vmin": vmin, "vmax": vmax}
    mesh = _draw(ax, projection, r.lon_edges, r.lat_edges, r.values, cap_lat,
                 **kw)
    if shade is not None:
        if not isinstance(shade, LunarMap):
            shade = LunarMap.from_raster(np.asarray(shade), name="shade")
        _draw(ax, projection, shade.lon_edges, shade.lat_edges, shade.values,
              cap_lat, cmap="gray", vmin=0, vmax=1, alpha=shade_alpha)
    if projection == "equirect":
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xticks(range(-180, 181, 60))
        ax.set_yticks(range(-90, 91, 30))
        ax.set_xlabel("East longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        ax.set_aspect("equal")
    elif projection == "mollweide":
        ax.grid(True, alpha=0.3)
        ax.set_xticklabels([])
    else:
        north = projection == "north"
        ax.set_ylim(0, 90.0 - cap_lat)
        ax.set_theta_zero_location("S" if north else "N")
        ax.set_theta_direction(1 if north else -1)
        ax.set_yticks(np.arange(5, 90.0 - cap_lat + 0.1, 10))
        ax.set_yticklabels([f"{'' if north else '-'}{90 - t:g}"
                            for t in np.arange(5, 90.0 - cap_lat + 0.1, 10)],
                           fontsize=7)
        ax.grid(True, alpha=0.3)
    if landmarks and projection in ("equirect", "mollweide"):
        for lon, lat, name in LUNAR_LANDMARKS:
            x, y = (lon, lat) if projection == "equirect" else \
                (np.radians(lon), np.radians(lat))
            ax.plot(x, y, "w+", ms=4, mew=0.8)
            ax.annotate(name, (x, y), fontsize=6, color="w",
                        xytext=(2, 2), textcoords="offset points")
    if colorbar:
        cb = ax.figure.colorbar(mesh, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label(label or (f"{m.name} ({m.unit})" if m.unit else m.name))
    ax.set_title(title if title is not None else m.name, fontsize=10)
    return ax


def gallery(maps, ncols=3, projection="equirect", cmaps=None, figsize=None,
            suptitle=None, **kw):
    """Small multiples: one panel per map. Returns the figure."""
    import matplotlib.pyplot as plt

    maps = list(maps)
    nrows = int(np.ceil(len(maps) / ncols))
    sub = {"mollweide": {"projection": "mollweide"},
           "north": {"projection": "polar"},
           "south": {"projection": "polar"}}.get(projection, {})
    w = 5.2 if projection in ("equirect", "mollweide") else 4.0
    h = 2.9 if projection in ("equirect", "mollweide") else 4.0
    fig, axes = plt.subplots(nrows, ncols, subplot_kw=sub,
                             figsize=figsize or (w * ncols, h * nrows),
                             squeeze=False)
    for k, (ax, m) in enumerate(zip(axes.flat, maps)):
        cmap = (cmaps[k] if isinstance(cmaps, (list, tuple)) else cmaps) \
            or "viridis"
        plot_map(m, ax=ax, projection=projection, cmap=cmap, **kw)
        if projection == "equirect":
            if k % ncols:
                ax.set_ylabel("")
            if k < len(maps) - ncols:
                ax.set_xlabel("")
    for ax in list(axes.flat)[len(maps):]:
        ax.set_visible(False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    return fig


def scatter_compare(result, ax=None, xlabel="", ylabel="", title="",
                    bins=80, one_to_one=True):
    """Density scatter of a :meth:`LunarMap.compare` result with its fit."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.6))
    x, y, w = result["x"], result["y"], result["w"]
    lo = np.nanmin([np.percentile(x, 0.5), np.percentile(y, 0.5)])
    hi = np.nanmax([np.percentile(x, 99.9), np.percentile(y, 99.9)])
    h = ax.hist2d(x, y, bins=bins, range=[[lo, hi], [lo, hi]], weights=w,
                  cmap="magma", norm=LogNorm(), rasterized=True)
    ax.figure.colorbar(h[3], ax=ax, shrink=0.8, label="area (km$^2$)")
    t = np.array([lo, hi])
    if one_to_one:
        ax.plot(t, t, "w--", lw=1, label="1:1")
    ax.plot(t, result["slope"] * t + result["intercept"], "c-", lw=1.5,
            label=f"y = {result['slope']:.3f} x {result['intercept']:+.3g}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title + f"\nr = {result['r']:.3f}, n = {result['n']}",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    return ax
