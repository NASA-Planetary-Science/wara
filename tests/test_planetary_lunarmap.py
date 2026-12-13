"""Tests for LunarMap (wara.planetary.lunarmap) and the 2D map views.

Grids are kept tiny (2-10 deg) -- the assertions are about geometry and
bookkeeping, which a 36 x 18 raster exercises as well as a 1440 x 720 one.
"""
import numpy as np
import pytest

from wara.planetary.lunarmap import LunarMap, regular_edges


def lat_ramp(deg=10.0):
    lon_e, lat_e = regular_edges(deg)
    lat_c = 0.5 * (lat_e[1:] + lat_e[:-1])
    values = np.repeat(lat_c[:, None], len(lon_e) - 1, axis=1)
    return LunarMap.from_raster(values, name="lat", unit="deg")


def pixel_table():
    """A 3-band equal-area-like table: polar caps and a 4-pixel equator band."""
    return LunarMap.from_pixels(
        [-90, -30, -30, -30, -30, 30], [-30, 30, 30, 30, 30, 90],
        [-180, -180, -90, 0, 90, -180], [180, -90, 0, 90, 180, 180],
        [1, 2, 3, 4, 5, 6], name="table")


def test_raster_index_and_sample_follow_the_cells():
    m = lat_ramp()
    assert m.sample(0.0, 5.0) == pytest.approx(5.0)
    assert m.sample(179.9, -85.0) == pytest.approx(-85.0)
    # +180 and -180 are the same meridian; +90 belongs to the top row.
    assert m.sample(180.0, 90.0) == pytest.approx(85.0)


def test_pixel_lookup_including_poles_and_seam():
    t = pixel_table()
    assert t.sample(-100.0, 0.0) == 3 - 1     # (-180, -90) pixel holds 2
    assert t.sample(45.0, 10.0) == 4
    assert t.sample(0.0, 90.0) == 6           # the cap includes the pole
    assert t.sample(180.0, 0.0) == 2          # 180 wraps to -180


def test_north_up_and_lon0_are_normalised():
    v = np.arange(18 * 36, dtype=float).reshape(18, 36)
    m = LunarMap.from_raster(v, north_up=True, lon0=0.0, name="x")
    # row 0 of the stored array was the north edge, column 0 started at 0 E
    assert m.sample(5.0, 85.0) == v[0, 0]
    assert m.sample(-175.0, 85.0) == v[0, 18]


def test_block_mean_is_area_weighted():
    m = lat_ramp(10.0)
    coarse = m.to_raster(90.0)
    # The southern-hemisphere half-band mean of latitude, weighted by cos(lat).
    lat = np.arange(-85, 0, 10.0)
    w = np.sin(np.radians(lat + 5)) - np.sin(np.radians(lat - 5))
    assert coarse.values[0, 0] == pytest.approx(np.sum(w * lat) / np.sum(w))
    assert coarse.mean() == pytest.approx(m.mean(), abs=1e-9)


def test_to_pixels_and_compare_agree_with_identity():
    t = pixel_table()
    r = t.to_raster(5.0)
    back = r.to_pixels(t)
    np.testing.assert_allclose(back.values, t.values)
    c = t.compare(r)
    assert c["slope"] == pytest.approx(1.0) and c["r"] == pytest.approx(1.0)


def test_smoothing_keeps_a_constant_and_grows_the_footprint():
    m = LunarMap.from_raster(np.full((18, 36), 3.0), name="c",
                             footprint_km=100.0)
    s = m.smoothed(300.0)
    np.testing.assert_allclose(s.values, 3.0)
    assert s.footprint_km == pytest.approx(np.hypot(300, 100))


def test_areas_sum_to_the_sphere():
    from wara.planetary.moon import R_MOON_KM
    assert lat_ramp().areas().sum() == pytest.approx(4 * np.pi * R_MOON_KM ** 2)
    assert pixel_table().areas().sum() == pytest.approx(4 * np.pi * R_MOON_KM ** 2)


def test_save_load_roundtrip(tmp_path):
    m = LunarMap.from_raster(np.ones((18, 36)), sigma=np.full((18, 36), 0.1),
                             name="one", unit="ppm", footprint_km=45.0,
                             citation="me")
    back = LunarMap.load(m.save(tmp_path / "m.npz"))
    assert (back.name, back.unit, back.footprint_km) == ("one", "ppm", 45.0)
    np.testing.assert_array_equal(back.sigma, m.sigma)


@pytest.mark.parametrize("projection", ["equirect", "mollweide", "north"])
def test_plot_map_draws_every_projection(projection):
    import matplotlib.pyplot as plt

    from wara.planetary.mapplot import plot_map
    ax = plot_map(pixel_table(), projection=projection)
    assert ax.collections
    plt.close(ax.figure)


def test_render3d_globe_mesh_and_off_screen_render(tmp_path):
    pytest.importorskip("pyvista")
    from wara.planetary.render3d import field_vectors, globe_mesh, render_globe
    relief = LunarMap.from_raster(np.full((18, 36), 2.0), name="h", unit="km")
    mesh = globe_mesh(lat_ramp(), relief, exaggeration=10, deg=10.0)
    from wara.planetary.moon import R_MOON_KM
    radius = np.linalg.norm(mesh.points, axis=1)
    np.testing.assert_allclose(radius, R_MOON_KM + 20.0, rtol=1e-6)
    one = LunarMap.from_raster(np.full((18, 36), 3.0), name="b")
    arrows = field_vectors(one, one, one, deg=30.0, min_nT=0.1)
    assert arrows.n_points > 0
    render_globe(lat_ramp(), deg=10.0, window_size=(200, 160),
                 filename=tmp_path / "g.png")        # tiny window: < 1 s
    assert (tmp_path / "g.png").stat().st_size > 0


def test_hillshade_takes_a_per_row_cell_width():
    from wara.planetary.mapplot import hillshade
    ramp = np.tile(np.arange(6.0), (4, 1))                  # rises to the east
    dx = np.array([1.0, 1.0, 2.0, 2.0])[:, None]
    flat_sun = hillshade(np.zeros((4, 6)), dx, 1.0)
    east_sun = hillshade(ramp, dx, 1.0, azimuth=90.0)
    # Steeper rows (narrower cells) face the eastern sun less directly.
    assert east_sun[0, 2] < east_sun[3, 2]
    np.testing.assert_allclose(flat_sun, np.sin(np.radians(35.0)))
