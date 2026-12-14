"""Tests for the lunar dataset readers added for the maps-from-scratch project.

Every fixture writes a small file in the archive's real format (ASCII table,
PDS3 image + label, ENVI cube, LP-MAG strip) so the readers are exercised on
bytes, not mocks. Nothing touches the network.
"""
import numpy as np
import pytest

from wara.planetary import datadir, diviner, kaguya, lp_mag, lp_special, m3, pds3


# ── data root ────────────────────────────────────────────────────────────────
def test_data_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv(datadir.ENV_VAR, str(tmp_path))
    assert datadir.data_root("x") == tmp_path / "x"
    assert (tmp_path / "x").is_dir()


def test_choose_root_prefers_most_free_space(tmp_path, monkeypatch):
    listing = tmp_path / "data-path.txt"
    listing.write_text("A:/data\n# comment\nB:/data\n")
    room = {"A:/data": 5, "B:/data": 9, "D:/Data-LBL": 0, "F:/Data-LBL": 7}
    monkeypatch.setattr(datadir, "free_space",
                        lambda p: room.get(str(p).replace("\\", "/"), 0))
    assert datadir.choose_root(path=listing).as_posix() == "B:/data"


# ── LP special products ─────────────────────────────────────────────────────
def test_special_table_overflow_and_360_longitudes(tmp_path):
    (tmp_path / "samarium2d.txt").write_text(
        "# header\n#\n"
        "  -90.00, 0.00, -180.00, 180.00, 1.5\n"
        "    0.00, 90.00, -180.00, 0.00, **********\n"
        "    0.00, 90.00, 0.00, 180.00, 0.0\n")
    m = lp_special.read_special("samarium2d", data_dir=tmp_path, download=False)
    assert m.values[0] == 1.5 and np.isnan(m.values[1:]).all()  # *** and 0
    (tmp_path / "radon222.txt").write_text(
        "-90.0, 90.0, 0.0, 180.0, 0.1\n-90.0, 90.0, 180.0, 360.0, 0.2\n")
    rn = lp_special.read_special("radon222", data_dir=tmp_path, download=False)
    assert rn.sample(-90.0, 0.0) == 0.2      # 270 E is -90 E


# ── PDS3 / Kaguya ───────────────────────────────────────────────────────────
LABEL = """PDS_VERSION_ID = "PDS3"
^IMAGE = ("{name}.img", 1 <BYTES>)
COMMENT_TEXT = "true value = stored value*scaling factor - offset"
OBJECT = IMAGE_MAP_PROJECTION
  MAP_PROJECTION_TYPE = "SIMPLE CYLINDRICAL"
  WESTERNMOST_LONGITUDE = -180.0
END_OBJECT = IMAGE_MAP_PROJECTION
OBJECT = IMAGE
  LINES = 180
  LINE_SAMPLES = 360
  SAMPLE_BITS = 16
  SAMPLE_TYPE = LSB_UNSIGNED_INTEGER
  MISSING_CONSTANT = 0
  OFFSET = 1.0
  SCALING_FACTOR = 0.001
END_OBJECT = IMAGE
END
"""


def test_pds3_label_and_kaguya_offset_sign(tmp_path):
    stem = kaguya.KAGUYA_PRODUCTS["nuclide_Th"][1]
    (tmp_path / f"{stem}.lbl").write_text(LABEL.format(name=stem))
    raw = np.full((180, 360), 3000, dtype="<u2")
    raw[0, 0] = 0                                    # missing
    raw[0, 1] = 5000                                 # north-west corner pixel
    raw.tofile(tmp_path / f"{stem}.img")
    label = pds3.read_label(tmp_path / f"{stem}.lbl")
    assert label["IMAGE"]["LINES"] == 180
    th = kaguya.read_kaguya("nuclide_Th", data_dir=tmp_path, download=False)
    assert th.sample(0.0, 0.0) == pytest.approx(3.0 - 1.0)   # minus offset
    assert th.sample(-178.5, 89.5) == pytest.approx(4.0)     # north up
    assert np.isnan(th.sample(-179.5, 89.5))
    plus = kaguya.read_kaguya("nuclide_Th", data_dir=tmp_path, download=False,
                              offset_sign=1.0)
    assert plus.sample(0.0, 0.0) == pytest.approx(4.0)


# ── LP magnetometer ─────────────────────────────────────────────────────────
def _mag_rows(lat, lon, value, count):
    return "\n".join(f"{a:12.3f}{b:12.3f}{c:12.3f}{d:12.3f}"
                     for a, b, c, d in zip(lat, lon, value, count)) + "\n"


@pytest.mark.filterwarnings("ignore:loadtxt")
def test_lp_mag_bins_are_labelled_by_their_north_east_corner(tmp_path):
    for s in lp_mag.STRIPS:
        (tmp_path / f"B_{s}_TOT.TAB").write_text(  # empty strips: no passes
            _mag_rows([0.25, 0.25, 10.0], [0.25, 60.0, 30.0], [5.0, 7.0, 0.0],
                      [3, 0, 0]) if s == "0-60E" else "")
    m = lp_mag.read_lp_mag("total", data_dir=tmp_path, download=False)
    assert m.sample(0.1, 0.1) == 5.0                 # bin [0, 0.25] x [0, 0.25]
    assert m.sample(59.9, 0.1) == 7.0                # interpolated, kept
    assert np.isnan(m.sample(29.9, 9.9))             # 0 with no samples: no data
    assert m.meta["counts"].sum() == 3


def test_crustal_field_map(tmp_path):
    header = "\n" * 11
    lon = np.arange(0, 360, 120.0)
    lat = np.array([-1.0, 0.0, 1.0])
    rows = [f"{a:12.6f} {b:12.6f} {2.0:8.4f} {1.0:8.4f} {1.0:8.4f} {1.0:8.4f}"
            for a in lon for b in lat]
    (tmp_path / "Bm_30km_65S65N_0E360E.tab").write_text(header + "\n".join(rows))
    m = lp_mag.read_crustal_field("total", data_dir=tmp_path, download=False)
    assert m.shape == (3, 3)
    assert m.sample(10.0, 0.0) == pytest.approx(2.0)
    assert np.isnan(m.sample(10.0, 30.0))             # outside the map


# ── Diviner ─────────────────────────────────────────────────────────────────
def test_diviner_band_names_cover_the_globe():
    assert diviner.GCP_BANDS[0] == "90s80s"
    assert diviner.GCP_BANDS[8] == "10s00s" and diviner.GCP_BANDS[9] == "00n10n"
    assert len(diviner.GCP_BANDS) == 18


def test_fill_local_time_interpolates_short_gaps_only():
    t = np.linspace(0, 24, 96, endpoint=False) + 0.125
    curve = 250 + 100 * np.cos(2 * np.pi * (t - 12) / 24)
    cube = np.stack([curve, curve], axis=1)[:, :, None].astype(np.float32)
    cube[10:14, 0, 0] = np.nan                    # 1 h gap: filled
    cube[20:60, 1, 0] = np.nan                    # 10 h gap: refused
    out = diviner.fill_local_time(cube, max_gap_h=3.0)
    # linear interpolation across 1 h of a cosine: within 1 %
    np.testing.assert_allclose(out[10:14, 0, 0], curve[10:14], rtol=1e-2)
    assert np.isnan(out[:, 1, 0]).all()


# ── M3 / ENVI ───────────────────────────────────────────────────────────────
def test_thermal_pumping_warms_the_regolith_below_the_surface_mean():
    # A square day-night wave, 100 K and 390 K: the radiative conductivity
    # carries the day's heat down better than the night's cold, so the
    # temperature at depth sits above the 245 K surface mean.
    hours = np.arange(96)
    surface = np.where((hours >= 24) & (hours < 72), 390.0, 100.0)
    cube = surface[:, None, None] * np.ones((96, 1, 1))
    deep = diviner.depth_temperature(cube)[0, 0]
    assert 245.0 + 20 < deep < 245.0 + 60
    assert np.isclose(diviner.kirchhoff(deep), np.mean(diviner.kirchhoff(surface)))
    # With no radiative share the mean is the mean.
    assert np.isclose(diviner.depth_temperature(cube, chi=0.0)[0, 0], 245.0)


def test_ice_is_stable_where_the_regolith_stays_cold():
    deep = np.array([80.0, 100.0, 100.0, 150.0])
    t_max = np.array([105.0, 200.0, 100.0 + 10.0 * np.e, 300.0])
    z = diviner.ice_depth(deep, t_max, skin_cm=5.0)
    assert z[0] == 0.0                            # the surface stays cold
    assert z[1] > 0                               # buried, below a warm top
    assert np.isclose(z[2], 5.0)                  # swing dies to 10 K at one skin
    assert np.isnan(z[3])                         # too warm at any depth
    t = np.full((4, 8), 300.0)
    t[:2, :4] = 90.0                              # one 2x... block half cold
    assert diviner.cold_fraction(t, block=4).tolist() == [[0.5, 0.0]]


def test_envi_bil_cube_and_gridding(tmp_path):
    lines, bands, samples = 4, 3, 5
    cube = np.arange(lines * bands * samples, dtype="<f4").reshape(
        lines, bands, samples)
    cube.tofile(tmp_path / "X_RFL.IMG")
    (tmp_path / "X_RFL.HDR").write_text(
        "ENVI\nsamples = 5\nlines = 4\nbands = 3\ndata type = 4\n"
        "interleave = bil\nbyte order = 0\n"
        "wavelength = {\n 750.0 ,\n 950.0,\n 1500.0 }\n")
    arr, hdr = m3.open_envi(tmp_path / "X_RFL.IMG")
    assert arr.shape == (4, 3, 5) and arr[2, 1, 3] == cube[2, 1, 3]
    assert m3.band_index(hdr, 940) == 1
    g = m3.grid_points(np.array([0.1, 0.2, 1.5]), np.array([0.1, 0.3, 0.5]),
                       np.array([1.0, 3.0, 10.0]), 1.0, "r",
                       lat_box=(0, 1), lon_box=(0, 2))
    assert g.values[0, 0] == 2.0 and g.values[0, 1] == 10.0


# ── LP Level 1 ──────────────────────────────────────────────────────────────
def test_level1_spike_mask_catches_one_corrupt_spectrum_only():
    from wara.planetary.lp_level1 import Level1Spectra
    n, energy = 200, np.linspace(0.01, 9.1, 512)
    mean = np.tile(np.linspace(50, 2, 512), (3, 1))
    sigma = np.sqrt(mean)                              # Poisson-like spread
    mean[0, 400] += 4000 / n                           # one spectrum: +4000 counts
    sigma[0, 400] = 4000 / np.sqrt(n)
    sigma[1, 410:430] = 30 * np.sqrt(mean[1, 410:430])  # 20 wide: not a spike
    sigma[2, 5] = 50 * np.sqrt(mean[2, 5])              # below emin: ignored
    s = Level1Spectra("high1", np.zeros((3, 4)), np.full(3, n), mean, sigma,
                      mean.copy(), sigma.copy(), energy)
    mask = s.spike_mask()
    assert mask.sum() == 1 and mask[0, 400]
    clean = s.despiked()
    assert clean[0, 400] == pytest.approx(0.5 * (mean[0, 399] + mean[0, 401]))


def test_level1_trusted_channels_exclude_the_low_period_overflow_spill():
    from wara.planetary.lp_level1 import Level1Spectra
    energy = np.linspace(0.014, 9.107, 512)
    z = np.zeros((1, 512))

    def spectra(period):
        return Level1Spectra(period, np.zeros((1, 4)), np.ones(1), z, z, z, z,
                             energy)

    high = spectra("high1").trusted()
    assert not high[-4:].any()                  # the overflow bin + its spill
    assert high[energy < 9.05].all()
    low = spectra("low").trusted()
    assert low[energy < 8.6].all() and not low[energy >= 8.6].any()
