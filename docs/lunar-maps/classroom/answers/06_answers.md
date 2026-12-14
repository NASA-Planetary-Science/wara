# 06 — answers

## Back of the envelope

1. **The degeneracy.**
   - Let χ² = Σ_p |y_p − A_p w_p − G|². Replace w_p by w_p + Δw and G by G − ĀΔw. The
     residual of pixel p changes by (Ā − A_p)Δw, which is zero when A_p = Ā.
   - A_p varies with latitude, through the orientation, and with composition, through
     the emulator's yields. Each variation is a few per cent. That makes the offset
     *weakly* determined at best: the fit sets Δw from a few-per-cent lever arm on top
     of the noise.
   - The orientation does not help because the background has its own latitude term.
     Any latitude shape of A·Δw can move into it.
2. **Closure.**
   - At s = 1 the oxides sum to 97.3 %, so the model's yields are 2.7 % too high:
     w ∝ 1/s, and s = 0.973 brings the sum to 100 %.
   - It means MCNP's absolute photon production and transport, *with* the GRS model,
     are right to 3 %. A 25 % error, the size of phase B's 0.75, would show as oxides
     summing to 75 or 133 %.
3. **Solid angle.**
   - Ω/2π = 1 − √(1 − (R/(R + h))²): **0.811** at 32 km, **0.675** at 100 km, a ratio
     of 1.20.
   - The solid angle gained by descending is near the horizon, where the photons leave
     the surface at grazing angles.
   - The leaking radiance falls toward grazing: collided photons and the cascade's depth
     both darken the limb. So the extra solid angle is dimmer than average, and the
     field grows by less than 1.20×: the RDR's scaling overcorrects by 1.5 %.
4. **The counts in a Th fit.**
   - From lesson 03: 0.0127 /cm²/s/ppm × 20.8 cm² × 32 s = **8.4 photopeak counts per
     32 s per ppm**. At 2 ppm, 51 records give ~860 counts in the peak.
   - Under it: the measured spectrum near 2.6 MeV is ~12 counts per 32 s per channel
     (E01). A one-FWHM window is ~15 channels of ~18 keV, so ~165 continuum counts per
     record, or ~8,400 per pixel.
   - Error with the continuum subtracted from equal side windows:
     √(860 + 2 × 8,400)/860 ≈ 15 %, or **~0.3 ppm**. Phase B measured a 0.34 ppm
     per-pixel scatter against the PDS map.
   - The background, not the Th signal, sets the error. That is why removing what is not
     lunar matters more than counting longer.
5. **Fe capture in mare.**
   - (2.5)^(−0.8) = **0.48**. The capture yield per unit Fe roughly halves in mare.
   - A model at highland yields overpredicts mare Fe capture by 2×. The fit then lowers
     Fe until the 7.6 MeV doublet matches, and mare FeO comes out about half: the
     slope against Level 5 drops toward 0.5.
   - The "parametric, no emulator" row of E05 shows this.

## Quiz

1. It calibrates the model's **absolute scale**: photons per unit abundance, through
   the instrument, as counts. The oxides of any rock sum to 100 % by definition, so the
   constraint is free.
2. A Moon-wide constant of Th looks exactly like part of the background's free mean
   shape. Prettyman et al. (2006) set the zero from the feldspathic lunar meteorites in
   the highlands, and so does `anchored` (Th 0.37, K 220 ppm, Gillis et al. 2004).
3. A pixel's background is an average over hundreds of orbits, so it can only follow
   what changes systematically: the cosmic-ray flux and the orientation, which goes
   with latitude. Free amplitudes absorb composition instead: the PCs of the residuals
   are themselves mixtures of lunar shapes, and the fitted contrasts flatten (E05,
   "free" rows).
4. Fe capture needs a thermal neutron, and how many there are depends on the whole
   composition (Σₐ, H) and the temperature. Th decay is radioactivity: the rate per ppm
   is fixed by the half-life, and only the photons' attenuation (nearly
   composition-independent at 2.6 MeV) matters.
5. The footprint at 100 km is ~150 km across, three 2° pixels. Comparing our
   high-altitude maps with low-altitude ones would compare different spatial
   smoothings, and the regression slope would fall below 1 from resolution alone. The
   low phase would sharpen the maps 3×, with fewer records per pixel (median 34) and a
   background that the RDR's solid-angle scaling handles to 1.5 %.
6. Closure gives s = 0.995, so MCNP's absolute scale is right to 0.5 %. That rules
   out the model's scale as the source of phase B's 0.75. Then the revisit (E06): the
   2.614 MeV photopeak inside the full fit still asks for 0.76× Level 5. The full fit
   reaches 1.00× only by giving Th a 0.75–1.4 MeV excess that the model does not make.
   So the 0.75 lives in the spectrum: the photopeak (and Kaguya's resolved lines) say
   ~0.76×, and everything that lets Th-correlated low-energy counts count as Th says
   ~1.0×. What makes those counts is the open question.
