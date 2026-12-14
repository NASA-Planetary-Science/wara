# 06 — Phase E: unmixing the whole spectrum

## Lesson

Phase B used two lines, Th 2.614 and K 1.461 MeV, and threw away the rest. Every
channel, though, holds photons from every element. Phase E fits the *whole* spectrum of
each 2° pixel at once, as Prettyman et al. (2006) did for Level 5.

**The model.** For pixel p and channel c:

  y_pc = s · [ Σ_e w_pe · Σ_tag Y_tag(θ_p) · S_tag(c; lat_p)  +  Σ_X ppm_pX · D_X(c; lat_p)
              + continua ]  +  Σ_m g_pm · G_m(c)

Each piece, and where it comes from:
- **w_pe** is the weight fraction of element e, the unknown. O is tied to the cations
  by stoichiometry, so the fit solves for Si, Al, Mg, Ca, Fe and Ti, plus K, Th and U
  in ppm.
- **S_tag(c; lat)**: phase C step 4. The accepted GRS spectrum per unit leaking current
  of each producer (Fe capture, Fe "other", O other, …), folded through the direction
  response at the pixel's latitude. `phaseE_basis.py` refolds it on a latitude grid,
  averaged over the two spin orientations, because the reduction removed the odd part.
- **Y_tag(θ)**: phase D. The emulator's photons per unit abundance, at the pixel's
  transport parameters θ = (Σₐ, ⟨A⟩, H, T). This is what makes Fe *capture* weaker in
  mare: more absorbers compete for the same thermal neutrons.
- **D_X**: the K, Th and U decay spectra per ppm. These need no neutrons at all.
- **G_m**: the non-lunar background, meaning the spacecraft, the instrument's own
  activation and direct cosmic rays. Its shapes are taken from the data, as the mean and
  principal components of what the lunar model leaves.
- **s**: one number for the whole Moon, the model's absolute scale. It is set by
  **oxide closure**: the oxides must sum to 100 %.

**Why closure is a calibration.** O is ~45 wt% everywhere, and its 6.13 MeV inelastic
line is the brightest in the spectrum. If MCNP's absolute yields were 5 % too high, every
weight fraction would come out 5 % low and the oxides would sum to 95 %. Closure
measures that error and removes it. No ground truth is needed, and **this is how phase E
answers the 0.75 question.** If s comes out near 1, MCNP's absolute scale is right, and
a remaining Th slope below 1 belongs to the other maps or to the background.

**What the spectra cannot fix.** The background's mean shape G₁ is free, channel by
channel. Add a constant Δw of any element to every pixel and subtract A·Δw from G₁: the
fit is unchanged. So **every map's zero point is undetermined** by the spectra plus
MCNP. Only the contrasts are measured. Prettyman et al. (2006) fixed the zero with
ground truth: the farside highlands match the feldspathic lunar meteorites. Phase E
does the same for Th and K, and says so (`anchored`). It is the one place ground truth
enters the project.

**Why the background amplitudes are tied.** Left free per pixel, a background PC can
take on part of the composition. The fit then has as many unknowns as the spectrum has
independent shapes, and a principal component of the residuals *is* a mixture of lunar
shapes. Physically, a 2° pixel averages hundreds of orbits over the whole mission, so its
background can vary only with what changes systematically: the cosmic-ray level and the
latitude (through the instrument's orientation). `parametric` ties the amplitudes to
those two and nothing else.

## Results

- **s = 0.995.** MCNP, the GRS model and the leakage transport give oxides summing to
  100 % within 0.5 %, and 0.98–1.04 across every variant tried. The model's absolute
  scale is right.
- **The Moon's share of the counts:** 36 % at 0.75–2.5 MeV and 60 % at 5–8 MeV, as
  phase C predicted.
- **Against Level 5**, as the slope with our own noise removed and r:
  - Th 1.01 / 0.97;
  - K 0.89 / 0.95;
  - FeO 0.76 / 0.79;
  - TiO₂ 1.16 / 0.71;
  - MgO 1.13 / 0.70.

  Al₂O₃ and CaO trade against each other (r ≤ 0.55).
- **U is tied to Th (Th/U = 3.67).** Free, U took part of Th's signal: Th/U came out
  2.6 in KREEP terrain, and Th's contrast 0.85×.
- **The emulator lifts FeO's slope** from 0.46 to 0.76: Fe capture per unit Fe halves
  in mare.
- **The degeneracy, seen.** Free background amplitudes from a uniform start give a Th
  slope of −0.5. From a Level-5 start they give back Level 5.
- **Two Th scales (E06).** The 2.614 MeV photopeak alone asks for 0.76× the full fit's
  Th, which is phase B's 0.75 again. The rest comes from a 0.75–1.4 MeV excess in all
  non-highland terrain that the model does not make. Part of it is lines wider than
  the √E law at 0.9 MeV; the rest is open. Kaguya's photopeaks side with the low
  scale.

## Numbers to carry

| Quantity | Value |
|---|---|
| Pixels | 11,306 of 2°, median 51 records (high), 34 (low) |
| Fit range | 0.75–8.9 MeV, 9 unknowns + 4 background amplitudes |
| Lunar share of the counts | ~40 % below 2.5 MeV, 60–70 % at 5–8 MeV |
| Low-phase altitude | median 32 km, at every latitude |
| Solid angle, 32 vs 100 km | 1.20× (Ω/2π 0.81 vs 0.67) |
| RDR solid-angle scaling vs a folded field | within 1.5 % (0.985 at 32 km) |

## Back of the envelope

1. **The degeneracy, in one line.** Write the model as y_p = A_p w_p + G (one background
   shape, free in every channel). Show that (w_p + Δw, G − ĀΔw) fits as well as
   (w_p, G) when A_p ≈ Ā for every pixel. How much must A_p vary across the Moon to
   break this, and why does the orientation's latitude dependence not do it?
2. **Closure.** The unmixing returns oxides summing to 97.3 % at s = 1. What is s, and
   what does it say about MCNP's absolute yields?
3. **Solid angle.** Compute the Moon's solid angle from 32 km and from 100 km
   (R = 1737.4 km). The RDR multiplies the low-phase spectrum by Ω(100)/Ω(h) above the
   cruise spectrum. Why is the lunar field from MCNP 1.5 % *weaker* than that scaling
   says? Think about the radiance at the limb.
4. **The counts in a Th fit.** Using lesson 03's counts per 32 s per ppm in the Th
   photopeak and E01's continuum near 2.6 MeV, estimate the statistical error on Th
   for one 2° pixel with 51 records at 2 ppm. Compare with phase B's per-pixel scatter.
5. **A Fe-capture yield.** In mare, Σₐ is 2.5× the highland's. If the thermal flux
   falls roughly as Σₐ^(−0.8), by how much does the Fe capture yield *per unit Fe* fall?
   What happens to the fitted FeO if the model ignores it, and which variant of E05
   shows that?

## Write it yourself

1. Load `pixel_spectra.npz` (data drive, `phaseE/`) and plot the mean spectrum of the
   20 pixels with the highest and the lowest Level-5 Th. Divide them. Which lines
   stand out?
2. Load `basis-lat.npz` and plot the Fe capture and Fe "other" bases at the equator and
   at 80°. What changes, and why?
3. Write a three-component unmixing yourself: Th decay, K decay and a flat background,
   fitted to the 2.4–2.9 MeV and 1.3–1.6 MeV windows of each pixel by least squares.
   Compare with phase B's line method.
4. Reproduce the degeneracy: in your fit from (3), add 0.5 ppm Th to every pixel and
   refit the background. Show that χ² does not change.

## Quiz

1. What does oxide closure calibrate, and why does it not need ground truth?
2. Why can the spectra not fix the zero of the Th map? What fixed it in Prettyman's
   maps, and in ours?
3. Why must the background amplitudes be tied to the cosmic-ray level and latitude? What
   goes wrong when they are free?
4. Why do Fe-capture photons need the neutron emulator but Th decay photons do not?
5. The Level-5 2° maps are made from high1 data. Why does that matter for the
   comparison, and what would change with the low phase?
6. After phase E, where does the 0.75 of phase B stand?
