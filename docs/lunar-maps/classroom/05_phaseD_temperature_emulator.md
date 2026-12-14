# 05 — Phase D: temperature, ice and the emulator

## Lesson

Phase D prepares phase E. The unmixing needs two things the spectra cannot give:

1. the temperature the neutrons see;
2. a way to know, for any composition, how many photons each element sends to orbit,
   without running MCNP once per pixel.

**Part 1: the temperature below the skin.** Thermal neutrons are absorbed tens of
centimetres down. The day-night swing dies out within a few centimetres (the *diurnal
skin*, ~5 cm), so what matters is the temperature *below* the skin. That temperature is
**not** the mean of the surface curve:

- The regolith conducts heat partly by radiation between grains, and that term grows as
  T³. The conductivity is k = k_c(1 + χ(T/350 K)³), with χ = 2.7 (Hayne et al. 2017).
- Below the skin no heat flows on average, so the lunation mean of the *Kirchhoff
  transform* F(T) = ∫k dT / k_c = T + χT⁴/(4·350³) is the same at every depth.
- F is convex. The hot day pushes heat down more easily than the cold night pulls it
  back, so the deep temperature sits **above** the surface mean. This is *thermal
  pumping*.
- `diviner.depth_temperature` inverts the mean of F on Diviner's measured surface
  curve. No heat equation is solved; the conserved quantity does the work.

Results (D01):

| Where | Below the skin | Surface mean | Pumping |
|---|---|---|---|
| Equator | 259 K | 217 K | +41 K |
| ±60° | 203 K | 181 K | +23 K |
| 85°N | 115 K | 110 K | +5 K |

**Part 2: ice.** Water ice is stable for a billion years below ~110 K. Where the surface
maximum is below 110 K, ice can sit at the surface. Elsewhere the day's heat wave decays
as e^(−z/skin), so ice survives below the depth where the wave's amplitude has fallen to
110 K: z = skin·ln((T_max − T_deep)/(110 − T_deep)), where T_deep < 110 K (D02). Counts
of 0.5° bins:

- ice stable at the surface: 537;
- ice stable at depth: 9,224, of 259,200.

The caveat: Diviner's gridded product averages every local time over all seasons. Near
the poles that smooths the summer away, so the maximum it reports is a *lower bound* and
the cold areas are overestimated.

**The H test (D03).** If cold traps hold hydrogen, the epithermal neutron rate should dip
where the LP-NS footprint (~75 km half-width) holds more cold area. The residual
epithermal rate, after subtracting a ring median, falls with the footprint's cold
fraction:

- north: −1.05 ± 0.17 % per unit fraction;
- south: −0.21 ± 0.02 %.

The dips are 0.2–0.4 %, real but small, and the correlation is weak (r ≈ −0.16). Most of
the epithermal variation near the poles is not the cold traps.

**Part 3: the emulator.** One MCNP cascade run takes ~5 minutes. A map has 11,306
pixels, and the unmixing iterates. So, after Prettyman et al. (2006):

- **A library.** 30 compositions from a Latin hypercube in FeO, TiO₂, Al₂O₃, Th, Sm/Th,
  H and temperature, with the other oxides tied as lunar rocks tie them, plus six anchor
  soils (Apollo 11, 14, 16, 17, a ferroan anorthosite, a cold wet polar highland). MCNP
  runs once per composition, with tallies for the three LP-NS rates and each element's
  photons by producer (FT TAG, phase C).
- **Four transport parameters.** The neutron field depends on composition mostly
  through:
  1. Σₐ, the macroscopic thermal absorption (cm²/g);
  2. ⟨A⟩, the scatter-weighted mean atomic mass, which sets how fast neutrons slow down;
  3. H in ppm, the best moderator by far;
  4. the temperature below the skin.
- **A smooth fit.** ln(output) is linear in [1, ln Σₐ, ⟨A⟩, ln(H + 10), ln(T/250),
  ln(H + 10)², REE share of Σₐ]. Leave-one-out predicts each composition from the
  rest. The target was 2 %:
  - met by the inelastic ("other") lines and the continua (0.7–2 %), and by the fast
    and epithermal rates (1.3 and 2.5 %);
  - missed by the thermal rate and the capture lines (3.5–5 %). The fit's own residual
    is the same size, so this is the model's floor, not overfitting.
- **Two features earned their place by leave-one-out.** (ln H)² took the epithermal
  rate from 7.8 to 2.4 %. The REE share took the thermal rate from 5.4 to 4.2 %: per
  barn at 2200 m/s, Gd and Sm absorb a thermal field *less* than Fe does, because the
  Maxwellian average of a resonance falls below its 2200 m/s value.

**Part 4: the neutron inversion.** With the major elements fixed (from Level 5 now, and
from phase E later), the thermal and epithermal rates are two equations in two unknowns:

- ln Σₐ, whose part beyond the majors is Gd + Sm;
- ln(H + 10).

The fit is log-linear, so it solves exactly. **Gd is what the thermal neutrons see**: per
gram, natural Gd absorbs 8× more than Sm, and lunar rocks carry Gd ≈ 1.25 Sm (both are
KREEP). "Sm from neutrons" is therefore really Gd + Sm, converted at a fixed ratio.

**Part 5: the cascade, seen (D08).** PTRAC of 40 cosmic-ray histories into highland and
mare. Measured from the 3D tracks:

- neutrons are born at a median depth of 64–69 cm;
- they are absorbed at ~130 cm;
- the ones that escape had their last collision at a median 4.5 cm.

The neutrons LP counts are therefore a near-surface sample of a field made much deeper.

## Numbers to carry

| Quantity | Value |
|---|---|
| Diurnal skin depth | ~5 cm |
| χ (radiative conductivity) | 2.7 (Hayne 2017) |
| Thermal pumping, equator | +41 K (259 vs 217 K) |
| Ice stability | 110 K |
| 1 ppm Gd absorbs like | 0.68 wt% Fe |
| Gd/Sm in lunar rocks | ≈ 1.25 |
| Doppler width, Gd-157 at 250 K | 4 meV, against Γ = 107 meV |
| Neutron birth depth (median) | 64–69 cm |
| Last collision before escaping | 4.5 cm (median) |
| LP thermal rate, highland/mare | ~790 / ~310 counts per 32 s |
| Emulator library | 36 compositions, ~5 min of MCNP each |

## Back of the envelope

1. **Thermal pumping from a toy curve.** Take the equatorial surface temperature as
   390·cos(h)^¼ K during the day, with a 100 K floor, and 100 K at night. Compute the
   surface mean and the deep temperature, mean F inverted. Compare with D01's 217 and
   259 K. Then try a square wave (390 K for half the lunation, 100 K for the other
   half). Why does the square wave overestimate?
2. **Gd against Fe.** Natural Gd: σₐ = 48,800 b, A = 157.25. Fe: σₐ = 2.56 b,
   A = 55.85. How many wt% Fe absorb as many thermal neutrons as 1 ppm Gd? Do the same
   for Sm (5,922 b, A = 150.36). At Gd = 1.25 Sm, what share of the REE absorption is
   Gd?
3. **Doppler.** The Doppler width of a resonance at E₀ is Δ ≈ √(4E₀kT/A). Compute it
   for the Gd-157 resonance (0.0314 eV) at 250 K and compare with its natural width
   (107 meV). Why was MCNP's free-gas `tmp` card enough, with no `DBRC` or Doppler
   treatment of the cross sections?
4. **Ice depth.** Below the skin T_deep = 100 K, and the surface maximum is 200 K. How
   deep must you dig before ice is stable? What if T_deep is 112 K?
5. **Why an emulator.** 11,306 pixels × 5 min of MCNP each × 8 iterations: how long would
   a direct fit take? And the emulator?

## Write it yourself

1. Load Diviner's cube with `diviner.tbol_cube` and take one equatorial pixel's
   curve with `diviner.local_time_curve`. Implement F and its inverse yourself (Newton, five lines), and
   reproduce the 259 K. Plot T_deep − T_mean against latitude.
2. With `lp_emulator.transport_parameters`, compute Σₐ and ⟨A⟩ for the six anchors in
   `lp_emulator.design()`. Which oxide moves Σₐ most between highland and mare? Check
   this with a finite difference in FeO and in TiO₂.
3. Load the library (`lp_emulator.load_library`) and fit the thermal rate yourself with
   `np.linalg.lstsq` on the five features. Print the exponent of Σₐ. A naive
   diffusion argument says the thermal flux goes as 1/Σₐ; what does MCNP say?
4. Read one PTRAC of the cascade runs with `mcstudio.ptrac.read_ptrac` and histogram the
   depth of every neutron's birth (a `bnk` event). Compare with D08.

## Quiz

1. Why is the temperature below the skin higher than the mean surface temperature? What
   would happen if k did not depend on T?
2. Why does a 1/v absorber's capture rate per neutron *not* depend on the neutron
   temperature, while Gd-157's does?
3. Diviner's gridded product averages seasons. Which way does that bias the cold-trap
   area, and why?
4. The emulator uses four parameters, not 16 element abundances. What is lost? Which
   lunar compositions would break it?
5. Why does the neutron inversion give Sm "with Gd = 1.25 Sm" rather than Gd and Sm
   separately?
6. D08 shows neutrons are born at ~65 cm yet escape from ~5 cm. How can the escaping
   neutrons still carry information about H at depth?
7. The H test in the north gives −1 % per unit cold fraction. Give two reasons the
   true sensitivity to cold-trapped H could be larger than that.
