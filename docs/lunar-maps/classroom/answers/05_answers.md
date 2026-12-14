# 05 — answers

## Back of the envelope

1. **Thermal pumping.**
   - F(T) = T + 2.7·T⁴/(4·350³) = T + T⁴/6.35×10⁷.
   - The cos¼ day with a 100 K floor: the surface mean is **218 K**, and inverting the
     mean of F gives **261 K**. D01 measured 217 and 259 K. The toy model is almost
     exact, because the equator's curve really is close to radiative equilibrium by day
     and a slow cooling by night.
   - The square wave (390/100 K): the mean is 245 K and the deep value 300 K, so +55 K.
     It overestimates the pumping because it keeps the peak temperature for half the
     lunation. F grows as T⁴, so the time spent at the very top dominates the mean of F.
2. **Gd against Fe.**
   - Per unit mass, σₐ/A: Gd 310 b/u, Sm 39.4 b/u, Fe 0.0458 b/u.
   - 1 ppm Gd is 310×10⁻⁶ against Fe's 0.0458·w, so w = **0.68 wt% Fe**. 1 ppm Sm is
     **0.086 wt% Fe**.
   - At Gd = 1.25 Sm, Gd contributes 1.25 × 310 = 388 against Sm's 39.4: **91 % of the
     REE absorption is Gd**. A KREEP soil with 30 ppm Sm carries as much absorption in
     its REE as ~25 wt% extra FeO-iron. That is why Σₐ, not FeO, organises the thermal
     map in the Procellarum.
3. **Doppler.**
   - Δ = √(4 × 0.0314 × 0.0215/157) = **4.1 meV**, against Γ = 107 meV. The resonance
     is 25× wider than its Doppler broadening, so broadening changes the cross section
     by well under a percent.
   - What *does* matter is the neutrons' Maxwellian shifting with T, and the free-gas
     `tmp` card captures that.
   - `DBRC` matters for heavy nuclei with narrow resonances, such as ²³⁸U at reactor
     temperatures. It does not matter here.
4. **Ice depth.**
   - z = 5 cm × ln((200 − 100)/(110 − 100)) = 5 ln 10 = **11.5 cm**.
   - With T_deep = 112 K, ice is not stable at *any* depth: the deep temperature itself
     is above 110 K. `ice_depth` returns NaN.
5. **Why an emulator.**
   - Direct: 11,306 × 5 min × 8 iterations is 452,000 min, or **314 days** of one
     machine.
   - Emulator: 36 × ~6 min ≈ **4 h** once, then microseconds per pixel.

## Write it yourself (hints)

1. Newton on g(T) = F(T) − F̄, with g′ = 1 + χT³/350³: start from the surface mean,
   and three iterations converge to 0.01 K.
2. FeO moves Σₐ most among the majors, through Fe's 2.56 b. TiO₂ follows, through Ti's
   6.1 b at a lower mass fraction. Per wt% oxide, TiO₂ is in fact *stronger*: 6.1/47.9
   against 2.56/55.8 per gram of metal, and TiO₂ is 60 % Ti. Check it.
3. Fit ln(thermal) on the five features. Diffusion theory alone gives a Σₐ exponent near
   −1 for the thermal *density* in an infinite medium. The leaking current is shallower,
   because neutrons that leak have spent less time absorbing. Compare your exponent with
   the one in the phase D notes (D05).
4. Each `bnk` event is a secondary created at that point. Neutrons from spallation and
   evaporation have `ipt = 1`. Transform z into depth below the entry point, as
   `phaseD_figures.local_events` does.

## Quiz

1. Radiative conduction makes the day more conductive than the night, so heat goes down
   more easily than it comes up, and the deep regolith equilibrates warmer than the
   surface mean. With k independent of T, F is linear, the mean of F is the mean of T,
   and there is no pumping.
2. For a 1/v absorber, σv is constant, so the capture rate per neutron, nσv, does not
   depend on speed. Gd-157's resonance sits at 31 meV, *inside* the thermal
   Maxwellian (kT = 9 meV at 100 K, 21.5 meV at 250 K). There σv follows the
   resonance's Lorentzian (half-width 53 meV), not a constant. The mean of σv over the
   Maxwellian, relative to its peak, is:

   | T | mean σv / peak |
   |---|---|
   | 100 K | 0.870 |
   | 250 K | 0.866 |
   | 400 K | 0.770 |

   It is flat over the cold half of the Moon and falls 11 % by 400 K, as the hot tail
   climbs past the resonance.
   - Work it out: average L(E) = (Γ/2)²/((E − E₀)² + (Γ/2)²) over a Maxwellian
     density at 100, 250 and 400 K.
   - The surprise is how little it matters below the skin (115–260 K): Gd-157 behaves
     almost like a 1/v absorber there.
   - The temperature also enters through the leakage and the ³He detector's own 1/v
     response. That is why phase D needed Diviner.
3. Season averaging mixes summer and winter, and lowers the apparent maximum. A pixel
   that reaches 130 K in summer can show 105 K. So the cold-trap area is
   **overestimated**, and any H signal per unit cold area is underestimated.
4. Lost: anything that depends on *which* element absorbs or scatters, beyond Σₐ and
   ⟨A⟩. For example, resonance absorption above thermal (epithermal capture in Ti, Fe,
   Mn), and the inelastic photon yield's dependence on the fast spectrum's shape. It
   would break for compositions far outside the library: pure ilmenite, a
   metal-rich soil, ice-rich layers (layering itself is outside a uniform-ground model).
5. Two rates give two unknowns. Gd and Sm both enter only through Σₐ and are
   indistinguishable to the neutrons, so one REE amount is solved for, and the
   geochemical ratio of KREEP sets its split.
6. Escaping neutrons carry their *energy history*. An epithermal neutron at the surface
   slowed through the hydrogen along its whole path, and its chance of having been
   thermalised already depends on the H it crossed. The emission depth is shallow, but
   the moderation that sets the epithermal-to-fast ratio happens over the top ~1 m. That
   is the depth LP-NS's H is sensitive to.
7. (a) Season averaging overestimates the cold fraction, the denominator, and so flattens
   the slope. (b) Errors in x, the modelled cold fraction, bias a least-squares slope
   toward zero (regression dilution). (c) The ring-median removal subtracts part of the
   regional signal where cold traps cluster. (d) Not every cold trap is full: the
   slope measures H per unit cold area *as found*, not what a full trap would show.
