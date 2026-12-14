"""Phase B: Th and K by line analysis with a modelled sensitivity.

Synthetic spectra only: the real mission cache is 2.6 GB.
"""
import numpy as np
import pytest

from wara.planetary import lp_lines as L
from wara.planetary import lp_mission as LM
from wara.planetary import lp_reduce as LR

E = LM.energy_scale()
SHAPE = L.LineShape(-0.004, 0.102)
WIDE = L.LineRegion("all", 1.0, 3.0, L.THORIUM)


def test_line_flux_reproduces_lawrence_2000():
    # Their constants: n_Th = 4.02e15 /cm3/ppm, Gamma = 5.6e-19 /s/atom,
    # mu = 0.0612 /cm, h = 100 km, R = 1738 km -> F = 0.0124 /s/cm2/ppm.
    assert L.surface_line_flux(4.02e15 * 5.6e-19, 0.0612, 100.0) == pytest.approx(0.0124, abs=5e-5)


def test_th_production_matches_lawrence_per_gram():
    e, i = L.THORIUM.lines(2.6, 2.7)[0]
    assert e == pytest.approx(2.6145, abs=1e-3)
    assert i == pytest.approx(0.3594 * 0.99, rel=1e-3)          # 208Tl branch
    # Lawrence: n Gamma / rho with rho = 1.549 g/cm3 implied by n_Th.
    assert L.THORIUM.decays_per_gram() * i == pytest.approx(4.02e15 * 5.6e-19 / 1.549, rel=0.01)


def test_mass_attenuation_is_the_nist_table_and_bounded():
    assert L.mass_attenuation(2.0, {"O": 1.0}) == pytest.approx(4.459e-2)
    mid = L.mass_attenuation(2.6145)
    assert 0.036 < mid < 0.042                                   # Lawrence: 0.0395
    with pytest.raises(ValueError):
        L.mass_attenuation(0.5)


def test_oxide_composition_sums_to_one():
    c = L.oxide_composition({"SiO2": 60.0, "Al2O3": 40.0})
    assert sum(c.values()) == pytest.approx(1.0)
    assert c["Si"] == pytest.approx(0.6 * 28.0855 / 60.083, rel=1e-3)


def test_photopeak_area_interpolates_the_mcnp_table():
    assert L.photopeak_area(2.6145) == pytest.approx(20.79)
    assert L.photopeak_area(2.65) == pytest.approx(0.5 * (20.84 + 20.50), rel=0.01)


def _spectrum(th, k, mg=4.0):
    t_th = L.emitter_template(L.THORIUM, WIDE, SHAPE, E)
    t_k = L.emitter_template(L.POTASSIUM, WIDE, SHAPE, E)
    width = E[1] - E[0]
    cont = 40.0 - 8.0 * E
    return th * t_th + k * t_k + mg * SHAPE.gaussian(E, 1.3686, width) + cont


def test_abundance_rows_recover_th_and_k_through_the_interferences():
    weights = 1.0 / _spectrum(2.0, 1000.0)
    rows = L.abundance_rows(E, weights, SHAPE, SHAPE)
    for th, k in ((0.5, 300.0), (10.0, 5000.0)):
        got = rows @ _spectrum(th, k, mg=7.0)
        # Lines beyond 3 sigma of a region are left out of its template: 1e-6.
        assert got == pytest.approx([th, k], rel=1e-5)


def test_direction_factor_is_the_full_instrument_over_the_isotropic_bgo():
    # At the equator the disc is side-on and nearly the isotropic area; at the
    # pole it looks out of an end, through the tubes: 6-7 % less.
    assert L.direction_factor("Th", 0.0) == pytest.approx(20.344 / 20.79)
    assert L.direction_factor("K", -90.0) == pytest.approx(25.296 / 27.00)
    assert L.direction_factor("Th", 30.0) == L.direction_factor("Th", -30.0)


def test_with_direction_recovers_th_and_k_seen_through_the_instrument():
    lat = 75.0
    f_th, f_k = L.direction_factor("Th", lat), L.direction_factor("K", lat)
    t_th = L.emitter_template(L.THORIUM, L.TH_REGION, SHAPE, E)
    t_thk = L.emitter_template(L.THORIUM, L.K_REGION, SHAPE, E)
    t_k = L.emitter_template(L.POTASSIUM, L.K_REGION, SHAPE, E)
    weights = 1.0 / (40.0 - 8.0 * E)
    rows = L.abundance_rows(E, weights, SHAPE, SHAPE, k_line=True)
    th, k = 6.0, 2500.0
    # The instrument at 75 deg: each region's lines by that line's factor.
    spectrum = (th * (f_th * t_th + f_k * t_thk) + k * f_k * t_k
                + 40.0 - 8.0 * E)
    iso = rows @ spectrum
    assert iso[0] == pytest.approx(th * f_th, rel=1e-5)
    got = L.with_direction(iso[0], iso[1], iso[2], lat)
    assert np.allclose(got, (th, k), rtol=1e-5)


def test_fit_shape_finds_offset_and_resolution():
    true = L.LineShape(0.012, 0.11)
    t = L.emitter_template(L.THORIUM, WIDE, true, E)
    y = 5.0 * t + 0.3 * (3.0 - E)
    shape, _ = L.fit_shape(E, y, L.TH_REGION, variance=np.full_like(E, 1e-4))
    assert shape.offset == pytest.approx(0.012, abs=1e-4)
    assert shape.resolution == pytest.approx(0.11, rel=1e-3)


def test_contrast_is_brightest_minus_faintest():
    mean = np.array([[1.0, 1.0], [2.0, 1.0], [9.0, 3.0], [1.5, 1.0]])
    var = np.full_like(mean, 0.01)
    diff, dvar = L.contrast(mean, var, np.full(4, 100), mean[:, 0], high=0.25, low=0.5, min_records=1)
    assert diff == pytest.approx([9.0 - 1.25, 2.0])
    assert np.all(dvar > 0)
    top, bottom = L.contrast_groups(np.full(4, 100), mean[:, 0], high=0.25, low=0.5, min_records=1)
    assert list(top) == [2] and sorted(bottom) == [0, 3]
    n = np.array([100, 100, 100, 300])
    assert L.group_mean(mean[:, 0], n, bottom) == pytest.approx((1.0 * 100 + 1.5 * 300) / 400)


def _mission(lat, lon, spectra):
    n = len(lat)
    return LM.LPGrsMission(
        t=np.full(n, 10.0), lat=np.asarray(lat, float), lon=np.asarray(lon, float),
        alt=np.full(n, 100.0), deadtime=np.full(n, 0.04), overload=np.zeros(n),
        temperature=np.full(n, -25.0), day=np.zeros(n, np.int16),
        stems=np.array(["1998_016_grs"]), spectra=np.asarray(spectra, np.float32))


def test_project_pixels_mean_and_record_spread():
    rng = np.random.default_rng(1)
    lat = np.where(np.arange(400) < 200, -30.0, 30.0)
    spec = rng.poisson(5.0, (400, 512)).astype(float)
    m = _mission(lat, np.zeros(400), spec)
    bounds = np.array([[-90.0, 0.0, -180.0, 180.0], [0.0, 90.0, -180.0, 180.0]])
    rows = np.zeros((2, 512))
    rows[0, 100:110] = 1.0
    rows[1, 300:302] = [1.0, -1.0]
    mean, err, n = LR.project_pixels(m, bounds, E, rows, periods=("high1",))
    red = LR.reduce_pixels(m, bounds, E, periods=("high1",))
    assert n.tolist() == [200, 200]
    assert mean == pytest.approx(red.mean @ rows.T)
    proj = spec[:200] @ rows.T
    assert err[0] == pytest.approx(proj.std(0, ddof=1) / np.sqrt(200))


def test_fit_region_parts_add_up_and_name_the_ppm():
    y = _spectrum(3.0, 1500.0)
    e, parts, coef = L.fit_region(E, y, L.K_REGION, SHAPE, (L.THORIUM,))
    assert e[0] >= L.K_REGION.lo and e[-1] < L.K_REGION.hi
    sel = (E >= L.K_REGION.lo) & (E < L.K_REGION.hi)
    assert sum(parts.values()) == pytest.approx(y[sel], rel=1e-4)
    assert coef["K"] == pytest.approx(1500.0, rel=1e-4)
    assert coef["Th"] == pytest.approx(3.0, rel=1e-3)


def test_instrumental_k_is_the_intercept_above_the_soils():
    th = np.linspace(0.1, 3.9, 50)
    soil_b, soil_a = np.polyfit(L.SOIL_TH_K[:, 0], L.SOIL_TH_K[:, 1], 1)
    offset, (a, b), (sa, sb) = L.instrumental_k(th, soil_a + 200.0 + soil_b * th)
    assert a == pytest.approx(soil_a + 200.0)
    assert offset == pytest.approx(200.0)
    assert b == pytest.approx(sb) and sa == pytest.approx(soil_a)
    # pixels at or above th_max are left out of the line
    off2, *_ = L.instrumental_k(np.r_[th, 10.0], np.r_[soil_a + 200.0 + soil_b * th, 0.0])
    assert off2 == pytest.approx(200.0)
    # with noise on th, binning on an independent rank undoes the dilution
    rng = np.random.default_rng(1)
    true = rng.uniform(0.0, 4.0, 20000)
    k = soil_a + 200.0 + soil_b * true
    noisy = true + rng.normal(0.0, 0.8, true.size)
    diluted, *_ = L.instrumental_k(noisy, k, th_max=99)
    binned, *_ = L.instrumental_k(noisy, k, rank=true + rng.normal(0.0, 0.3, true.size), th_max=99)
    assert diluted > 300.0
    assert binned == pytest.approx(200.0, abs=15.0)
