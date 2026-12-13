"""Publication-quality 3D renders of lunar maps (PyVista/VTK, optional).

The interactive globe of the Planetary tab is Plotly; this module is the
other engine, for figures: real relief from LOLA with vertical exaggeration,
a sun direction that matches a physical illumination, several draped layers,
vectors above the surface, and off-screen rendering to 4K stills.

``pip install wara[3d]`` brings PyVista; nothing here is imported by the rest
of wara, so the base install never needs it.

Geometry follows :mod:`wara.planetary.moon`: ``x`` toward (0 E, 0 N), ``y``
toward (90 E, 0 N), ``z`` north, kilometres.
"""
from __future__ import annotations

import numpy as np

from .lunarmap import LunarMap
from .moon import R_MOON_KM


def _pv():
    try:
        import pyvista as pv
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("3D renders need PyVista: pip install pyvista "
                          "(or wara[3d])") from exc
    return pv


def lonlat_xyz(lon, lat, r):
    lon, lat = np.radians(lon), np.radians(lat)
    return (r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon),
            r * np.sin(lat))


def globe_mesh(layer: LunarMap, relief: LunarMap | None = None,
               exaggeration=10.0, deg=0.25, lat=(-90, 90), lon=(-180, 180),
               radius=R_MOON_KM):
    """A structured surface carrying *layer* as point data ``"value"``.

    The surface is a lat/lon grid of ``deg`` spacing over the window; its
    radius is the Moon's plus ``exaggeration`` x the *relief* (km) when one
    is given. Values are sampled at the grid points (NaN kept, so missing
    data can be drawn in a neutral colour).
    """
    pv = _pv()
    lat_ax = np.arange(lat[0], lat[1] + deg / 2, deg)
    lon_ax = np.arange(lon[0], lon[1] + deg / 2, deg)
    lon_g, lat_g = np.meshgrid(lon_ax, lat_ax)
    # Sample at the grid point nudged off exact cell edges.
    eps = 1e-6
    lat_s = np.clip(lat_g, -90 + eps, 90 - eps)
    lon_s = np.clip(lon_g, -180 + eps, 180 - eps)
    r = np.full(lat_g.shape, float(radius))
    if relief is not None:
        h = relief.sample(lon_s, lat_s)
        r = r + exaggeration * np.nan_to_num(h, nan=0.0)
    x, y, z = lonlat_xyz(lon_g, lat_g, r)
    grid = pv.StructuredGrid(x, y, z)
    grid.point_data["value"] = layer.sample(lon_s, lat_s).ravel(order="F")
    if relief is not None:
        grid.point_data["elevation"] = np.nan_to_num(
            relief.sample(lon_s, lat_s), nan=0.0).ravel(order="F")
    return grid


def sun_light(lon, lat, intensity=1.0):
    """A directional light from the sun at (*lon*, *lat*) on the sky."""
    pv = _pv()
    pos = np.array(lonlat_xyz(lon, lat, 1e6))
    return pv.Light(position=tuple(pos), focal_point=(0, 0, 0),
                    intensity=intensity, light_type="scene light")


def camera_at(plotter, lon, lat, distance=4.2 * R_MOON_KM, up=(0, 0, 1),
              focus=(0.0, 0.0, 0.0), view_angle=30.0):
    plotter.camera.position = tuple(np.array(lonlat_xyz(lon, lat, distance))
                                    + np.array(focus))
    plotter.camera.focal_point = tuple(focus)
    plotter.camera.up = up
    plotter.camera.view_angle = view_angle


def render_globe(layer: LunarMap, relief: LunarMap | None = None,
                 exaggeration=10.0, cmap="inferno", clim=None, view=(0, 0),
                 sun=None, deg=0.25, filename=None,
                 window_size=(2400, 2000), title=None, scalar_title=None,
                 background="black", nan_color=(0.25, 0.25, 0.25),
                 extra=None, distance=4.2 * R_MOON_KM, show_scalar_bar=True,
                 plotter=None):
    """Render *layer* on a globe (optionally on exaggerated LOLA relief).

    ``view`` is the (lon, lat) the camera looks down on; ``sun`` the
    (lon, lat) of the sun (default: high over the view, a little west, so
    relief casts short shadows toward the viewer's east). ``extra`` is a
    callable ``extra(plotter)`` for overlays (vectors, tracks, markers).
    Writes *filename* if given and returns the plotter's screenshot array.
    """
    pv = _pv()
    if clim is None:
        v = layer.values[np.isfinite(layer.values)]
        clim = tuple(np.percentile(v, (1, 99)))
    own = plotter is None
    if own:
        plotter = pv.Plotter(off_screen=True, window_size=window_size,
                             lighting="none")
    plotter.set_background(background)
    mesh = globe_mesh(layer, relief, exaggeration, deg)
    plotter.add_mesh(mesh, scalars="value", cmap=cmap, clim=clim,
                     nan_color=nan_color, smooth_shading=True,
                     specular=0.05, ambient=0.12, diffuse=0.9,
                     show_scalar_bar=False)
    if sun is None:
        sun = (view[0] - 35.0, view[1] + 25.0)
    plotter.add_light(sun_light(*sun))
    if show_scalar_bar:
        plotter.add_scalar_bar(title=scalar_title or
                               (f"{layer.name} ({layer.unit})" if layer.unit
                                else layer.name),
                               color="white", title_font_size=28,
                               label_font_size=22, n_labels=5, fmt="%.3g",
                               position_x=0.2, position_y=0.04, width=0.6)
    if title:
        plotter.add_text(title, position="upper_left", font_size=16,
                         color="white")
    if extra is not None:
        extra(plotter)
    camera_at(plotter, *view, distance=distance)
    img = plotter.screenshot(filename) if filename else plotter.screenshot()
    if own:
        plotter.close()
    return img


def field_vectors(east: LunarMap, north: LunarMap, radial: LunarMap,
                  altitude_km=30.0, deg=2.0, scale=40.0, min_nT=0.5,
                  lat=(-65, 65)):
    """Arrows of the crustal field at *altitude_km*, one per ``deg`` cell.

    Returns a PyVista glyph mesh (arrows) with point data ``"|B|"``; arrows
    are ``scale`` km per nT long and drawn only where ``|B| >= min_nT``.
    """
    pv = _pv()
    lat_ax = np.arange(lat[0] + deg / 2, lat[1], deg)
    lon_ax = np.arange(-180 + deg / 2, 180, deg)
    lon_g, lat_g = np.meshgrid(lon_ax, lat_ax)
    be = east.sample(lon_g, lat_g)
    bn = north.sample(lon_g, lat_g)
    br = radial.sample(lon_g, lat_g)
    mag = np.sqrt(be ** 2 + bn ** 2 + br ** 2)
    keep = np.isfinite(mag) & (mag >= min_nT)
    lo, la = np.radians(lon_g[keep]), np.radians(lat_g[keep])
    # Local unit vectors east, north, up in the body frame.
    e_hat = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], axis=1)
    n_hat = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo),
                      np.cos(la)], axis=1)
    u_hat = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                      np.sin(la)], axis=1)
    vec = (be[keep, None] * e_hat + bn[keep, None] * n_hat
           + br[keep, None] * u_hat)
    pts = (R_MOON_KM + altitude_km) * u_hat
    cloud = pv.PolyData(pts)
    cloud["vectors"] = vec
    cloud["|B|"] = mag[keep]
    return cloud.glyph(orient="vectors", scale="|B|", factor=scale,
                       geom=pv.Arrow(tip_length=0.35, tip_radius=0.12,
                                     shaft_radius=0.04))


def terrain_block(layer: LunarMap, relief: LunarMap, exaggeration=5.0,
                  lat=None, lon=None, deg=None):
    """A flat-projected regional terrain (km east, km north, km up).

    For close-ups where the sphere's curvature only gets in the way: x and y
    are kilometres from the window's centre (equirectangular at its mean
    latitude), z is ``exaggeration`` x elevation. Point data ``"value"``.
    """
    pv = _pv()
    lat = lat or (relief.lat_edges[0], relief.lat_edges[-1])
    lon = lon or (relief.lon_edges[0], relief.lon_edges[-1])
    deg = deg or relief.resolution_deg
    lat_ax = np.arange(lat[0] + deg / 2, lat[1], deg)
    lon_ax = np.arange(lon[0] + deg / 2, lon[1], deg)
    lon_g, lat_g = np.meshgrid(lon_ax, lat_ax)
    lat0, lon0 = np.mean(lat), np.mean(lon)
    kpd = np.pi * R_MOON_KM / 180.0
    x = (lon_g - lon0) * kpd * np.cos(np.radians(lat0))
    y = (lat_g - lat0) * kpd
    h = np.nan_to_num(relief.sample(lon_g, lat_g), nan=0.0)
    grid = pv.StructuredGrid(x, y, exaggeration * h)
    grid.point_data["value"] = layer.sample(lon_g, lat_g).ravel(order="F")
    grid.point_data["elevation"] = h.ravel(order="F")
    return grid


def orbit_polydata(lon, lat, alt_km, values, t=None, max_gap_s=120.0,
                   lift=1.0):
    """The spacecraft path as poly-lines at its own altitude.

    One point per record at radius ``R + lift * alt_km``; *values* become the
    point scalars ``"value"``. The line is broken wherever consecutive
    records are more than *max_gap_s* apart (needs *t*, days) or jump more
    than 5 deg, so data gaps and the +/-180 seam are not bridged.
    """
    pv = _pv()
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    pts = np.column_stack(lonlat_xyz(lon, lat,
                                     R_MOON_KM + lift * np.asarray(alt_km, float)))
    br = np.hypot(np.diff(lon), np.diff(lat)) > 5.0
    if t is not None:
        br |= np.diff(np.asarray(t, float)) * 86400.0 > max_gap_s
    starts = np.r_[0, np.flatnonzero(br) + 1]
    ends = np.r_[starts[1:], len(lon)]
    cells = []
    for a, b in zip(starts, ends):
        if b - a >= 2:
            cells += [b - a, *range(a, b)]
    poly = pv.PolyData(pts, lines=np.array(cells, dtype=np.int64))
    poly["value"] = np.asarray(values, float)
    return poly
