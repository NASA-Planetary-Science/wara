"""The composition emulator of the lunar-maps project (lp_emulator)."""
import numpy as np

from wara.planetary import lp_emulator as E


def test_the_library_is_made_of_lunar_rocks():
    lib = E.design()
    assert len(lib) == 36
    for entry in lib:
        assert np.isclose(sum(entry["oxides"].values()), 100.0)
        assert min(entry["oxides"].values()) >= 0.0
        w = E.element_weights(entry)
        assert np.isclose(sum(w.values()), 1.0)
        assert 90 <= entry["temperature"] <= 300
    # A Latin hypercube puts one point in each stratum of each axis.
    u = E.latin_hypercube(10, 3, seed=1)
    assert all(sorted((u[:, j] * 10).astype(int)) == list(range(10)) for j in range(3))


def test_gd_and_sm_dominate_thermal_absorption_per_atom_iron_per_gram():
    rock = E.element_weights(E.soil("x", 5.0, 0.5, 27.0, 2.0, 5.5, 50.0, 250.0))
    base = E.transport_parameters(rock)["sigma_a"]
    # A highland with 5.5 ppm Sm: the REE carry about a third of its absorption.
    assert 0.2 < E.transport_parameters(rock)["ree_share"] < 0.5
    gd = E.transport_parameters({**rock, "Gd": rock["Gd"] + 1e-6})["sigma_a"] - base
    fe = E.transport_parameters({**rock, "Fe": rock["Fe"] + 0.01})["sigma_a"] - base
    # 1 ppm Gd absorbs as much as 0.7 wt% Fe: 4.97e4 b / 157 against 2.56 b / 55.8.
    assert np.isclose(gd / fe, (49700 / 157.25e6) / (2.56 / 55.845 * 0.01), rtol=1e-3)
    assert 0.6 < gd / fe < 0.8
    # Heavier rock (more Fe) has the larger mean atomic mass.
    mare = E.element_weights(E.soil("m", 18.0, 8.0, 11.0, 2.0, 13.0, 50.0, 250.0))
    assert E.transport_parameters(mare)["mean_mass"] > E.transport_parameters(rock)["mean_mass"]


def test_an_exact_power_law_is_recovered_and_left_out_points_predicted():
    rng = np.random.default_rng(0)
    params = [{"sigma_a": s, "mean_mass": a, "hydrogen": h, "temperature": t}
              for s, a, h, t in zip(rng.uniform(4e-3, 2e-2, 12), rng.uniform(20, 26, 12),
                                    rng.uniform(10, 2000, 12), rng.uniform(90, 300, 12))]
    # thermal-like: falls as 1/sigma_a, sqrt(T)-free here, rises with H
    y = {"thermal": np.array([2.0 / p["sigma_a"] ** 0.8 * (p["hydrogen"] + 10) ** 0.1
                              for p in params])}
    em = E.Emulator.fit(params, y)
    assert em.rms[0] < 1e-5
    assert np.isclose(em.coef[1, 0], -0.8, atol=1e-4)
    loo = E.Emulator.leave_one_out(params, y)
    assert np.max(np.abs(loo["thermal"])) < 1e-4


def test_neutron_inversion_recovers_the_sm_and_h_that_made_the_rates():
    # The last two rows (ln(H + 10)^2 and the REE share) make the inversion
    # nonlinear in both unknowns.
    coef = np.array([[3.0, 2.5], [-0.8, -0.1], [0.01, 0.02], [0.15, -0.12], [-0.3, 0.02],
                     [0.01, -0.02], [0.3, 0.05]])
    em = E.Emulator(("thermal", "epithermal"), coef, np.zeros(2))
    rock = E.element_weights(E.soil("x", 8.0, 1.0, 22.0, 3.0, 0.0, 0.0, 250.0))
    rock = {k: v for k, v in rock.items() if k not in ("Sm", "Gd", "H")}
    base = E.transport_parameters(rock)
    sm = np.array([1.0, 10.0, 40.0])
    h = np.array([20.0, 150.0, 1500.0])
    temp = np.array([250.0, 120.0, 300.0])
    sa = base["sigma_a"] + sm * (E.absorption_per_ppm("Sm") + 1.25 * E.absorption_per_ppm("Gd"))
    rates = em.predict({"sigma_a": sa, "mean_mass": np.full(3, base["mean_mass"]),
                        "hydrogen": h, "temperature": temp,
                        "ree_share": 1.0 - base["sigma_a"] / sa})
    got = E.invert_neutrons(em, rates["thermal"], rates["epithermal"],
                            {"sigma_a": np.full(3, base["sigma_a"]),
                             "mean_mass": np.full(3, base["mean_mass"])}, temp)
    assert np.allclose(got["Sm"], sm, rtol=1e-6) and np.allclose(got["H"], h, rtol=1e-6)
