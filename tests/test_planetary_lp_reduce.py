"""LP-GRS mission cache, pixel binning and the phase-A reduction checks.

Everything runs on small synthetic missions: the real cache is 2.6 GB.
"""
from datetime import date

import numpy as np
import pytest

from wara.planetary import lp_mission as LM
from wara.planetary import lp_reduce as LR
from wara.planetary.lp import LPGrsDay
from wara.planetary.lp_level1 import Level1Spectra


def _mission(t, lat, lon, spectra, alt=None, deadtime=None):
    n = len(t)
    return LM.LPGrsMission(
        t=np.asarray(t, float), lat=np.asarray(lat, float),
        lon=np.asarray(lon, float),
        alt=np.full(n, 100.0) if alt is None else np.asarray(alt, float),
        deadtime=np.full(n, 0.04) if deadtime is None else np.asarray(deadtime),
        overload=np.zeros(n), temperature=np.full(n, -25.0),
        day=np.zeros(n, np.int16), stems=np.array(["1998_016_grs"]),
        spectra=np.asarray(spectra, np.float32))


def _two_pixel_table():
    return LM.PixelTable(np.array([[-90.0, 0.0, -180.0, 180.0],
                                   [0.0, 90.0, -180.0, 0.0],
                                   [0.0, 90.0, 0.0, 180.0]]))


def test_energy_scale_matches_level1_ends():
    e = LM.energy_scale()
    assert e.shape == (512,)
    assert e[0] == pytest.approx(0.013962) and e[-1] == pytest.approx(9.10705, abs=1e-4)


def test_periods_split_at_flip_and_lowering():
    m = _mission([100.0, 300.0, 400.0], [0, 0, 0], [0, 0, 0], np.ones((3, 512)))
    assert list(m.period_of()) == ["high1", "high2", "low"]


def test_pixel_assign_bands_seam_and_poles():
    tab = _two_pixel_table()
    idx = tab.assign([-45.0, 45.0, 45.0, 90.0, 10.0],
                     [0.0, -10.0, 10.0, 0.0, 180.0])
    assert list(idx) == [0, 1, 2, 2, 1]       # lon 180 wraps to -180


def test_regular_table_is_equal_area_to_rounding():
    tab = LM.PixelTable.regular(10.0)
    b = tab.bounds
    band = np.sin(np.radians(b[:, 1])) - np.sin(np.radians(b[:, 0]))
    area = band * (b[:, 3] - b[:, 2])
    mid = np.abs(b[:, :2].mean(1)) < 60
    assert area[mid].std() / area[mid].mean() < 0.05
    assert len(np.unique(tab.assign(np.linspace(-89, 89, 50), np.zeros(50)))) > 10


def test_bin_and_group_sum_with_weights():
    spec = np.arange(4)[:, None] * np.ones((4, 512))
    m = _mission([10] * 4, [-45, 45, 45, -45], [0, -10, 10, 0], spec)
    sums, n = _two_pixel_table().bin(m)
    assert list(n) == [2, 1, 1]
    assert sums[0, 0] == 0 + 3 and sums[1, 0] == 1 and sums[2, 0] == 2
    sums, _ = LM.group_sum(m, np.array([0, 0, -1, 1]), 2, weights=np.full(4, 2.0))
    assert sums[0, 5] == 2 * (0 + 1) and sums[1, 5] == 2 * 3


def test_window_sums_selected_channels():
    e = LM.energy_scale()
    m = _mission([10, 10], [0, 0], [0, 0], np.ones((2, 512)))
    w = m.window(e, 2.4, 2.8, mask=np.array([True, False]))
    assert w.shape == (1,) and w[0] == ((e >= 2.4) & (e < 2.8)).sum()


def test_cache_round_trip(tmp_path, monkeypatch):
    rdr = tmp_path / "rdr"
    rdr.mkdir()
    for doy in (16, 17):
        (rdr / f"1998_{doy:03d}_grs.xml").write_text("")

    def fake_day(path):
        doy = int(path.stem.split("_")[1])
        n = 3
        return LPGrsDay(stem=path.stem, day=date(1998, 1, doy),
                        spectra=np.full((n, 512), float(doy)),
                        rejected=np.zeros((n, 512)),
                        deadtime=np.full(n, 0.04), overload=np.zeros(n),
                        temperature=np.zeros(n), time_doy=np.full(n, doy + 0.5),
                        altitude_km=np.full(n, 100.0), latitude=np.zeros(n),
                        longitude=np.zeros(n))

    monkeypatch.setattr("wara.planetary.lp.read_grs_day", fake_day)
    out = LM.build_mission_cache(rdr, tmp_path / "mission")
    m = LM.LPGrsMission.open(out)
    assert m.n_records == 6 and isinstance(m.spectra, np.memmap)
    assert m.spectra[4, 0] == 17 and m.t[0] == 15.5 and list(m.stems) == [
        "1998_016_grs", "1998_017_grs"]


def test_solid_angle_and_height_factor():
    assert LR.moon_solid_angle(100) == pytest.approx(0.6746, abs=1e-4)
    assert LR.moon_solid_angle(30) == pytest.approx(0.8166, abs=1e-4)
    assert LR.height_factor(100) == pytest.approx(1.0)
    assert LR.height_factor(30) < 1 < LR.height_factor(150)


def test_line_centroid_recovers_a_gaussian_on_a_slope():
    e = LM.energy_scale()
    spec = 50 - 3 * e + 200 * np.exp(-0.5 * ((e - 2.62) / 0.08) ** 2)
    assert LR.line_centroid(spec, e, 2.614, 0.3) == pytest.approx(2.62, abs=0.005)
    two = LR.line_centroid(np.vstack([spec, spec]), e, 2.614, 0.3)
    assert two.shape == (2,)


def test_daily_windows_and_lines():
    e = LM.energy_scale()
    line = 100 * np.exp(-0.5 * ((e - 6.13) / 0.15) ** 2) + 5
    m = _mission(np.r_[np.full(60, 20.2), np.full(60, 21.7)], np.zeros(120),
                 np.zeros(120), np.tile(line, (120, 1)))
    days, rates, n = LR.daily_windows(m, e)
    assert list(days) == [20, 21] and list(n) == [60, 60]
    assert rates["O 5.9-6.4"][0] == pytest.approx(rates["O 5.9-6.4"][1])
    days, cent = LR.daily_lines(m, e, min_records=10)
    assert cent["O 6.13"] == pytest.approx([6.13, 6.13], abs=0.01)


def test_compare_level1_finds_scale_and_unit_z():
    rng = np.random.default_rng(1)
    e = LM.energy_scale()
    n = 400
    lat, lon = rng.uniform(-80, 80, n), rng.uniform(-170, 170, n)
    spec = rng.poisson(30.0, (n, 512)).astype(float)
    m = _mission(np.full(n, 50.0), lat, lon, spec)
    tab = _two_pixel_table()
    sums, cnt = tab.bin(m)
    mean = sums / cnt[:, None]
    spread = np.sqrt(30.0) * np.ones_like(mean)
    l1 = Level1Spectra("high1", tab.bounds, cnt.astype(float), 0.95 * mean,
                       0.95 * spread, mean * 0, spread, e)
    c = LR.compare_level1(m, l1, (2.4, 2.8))
    assert c.scale == pytest.approx(0.95, rel=1e-6)
    assert np.all(np.abs(c.z[c.good]) < 1e-6)


def test_fit_orientation_recovers_the_flip_asymmetry():
    e = LM.energy_scale()
    rng = np.random.default_rng(2)
    n = 3000
    lat = np.degrees(np.arcsin(rng.uniform(-0.99, 0.99, n)))
    lon = rng.uniform(-180, 180, n)
    surface = 1 + 0.3 * np.cos(np.radians(lon))         # longitude structure only
    a, b = 0.04, 0.025
    t = np.r_[np.full(n, 100.0), np.full(n, 300.0), np.full(n, 400.0)]
    x = np.sin(np.radians(lat))
    rate = np.r_[surface * np.exp(a * x), surface * np.exp(-a * x),
                 0.9 * surface * np.exp(b * x)]
    spec = 1e4 * rate[:, None] * np.ones((1, 512))
    m = _mission(t, np.tile(lat, 3), np.tile(lon, 3), spec)
    R = LR.fit_orientation(m, LM.PixelTable.regular(10.0).bounds, e,
                           bands=((1.0, 2.0), (5.0, 6.0)), degree=3, min_records=1)
    got = R.log_response("high1", [30.0], [1.5])[0, 0]
    assert got == pytest.approx(a * 0.5, abs=2e-3)
    assert R.log_response("high2", [30.0], [1.5])[0, 0] == pytest.approx(-got)
    low = R.log_response("low", [30.0], [5.5])[0, 0]
    assert low == pytest.approx(b * 0.5, abs=2e-3)
    assert R.correction("high1", [0.0], [3.0])[0, 0] == pytest.approx(1.0)


def test_track_colour_kinds():
    t64 = np.array(["1998-01-16T00:00", "1998-01-18T00:00"], dtype="datetime64[s]")
    v, title = LM.track_colour("time", t64=t64)
    assert list(v) == [0.0, 2.0] and title == "days since 1998-01-16"
    v, _ = LM.track_colour("gcr", spectra=np.ones((2, 512)))
    assert v[0] == ((LM.energy_scale() >= 5.9) & (LM.energy_scale() < 6.4)).sum()
    with pytest.raises(ValueError):
        LM.track_colour("gcr")
    with pytest.raises(ValueError):
        LM.track_colour("colour of money", t64=t64)
