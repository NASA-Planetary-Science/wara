# 03 — answers

## Back of the envelope

1. **Counts per ppm.**
   - In the photopeak: 0.0127 × 20.8 × 32 = **8.45 counts/32 s/ppm**.
   - The window keeps Φ(1.22) − Φ(−1.62) = 0.889 − 0.053 = **0.836** of the peak, which
     is 7.06 counts/32 s/ppm.
   - In area: 20.8 × 0.836 = 17.39 cm², and Lawrence's ε·a = 0.322 × 54 = 17.39 cm².
     His ε is the window's share of the photopeak, and his 54 cm² is the photopeak area
     for *his* source geometry.
2. **Regression dilution.**
   - With x = x_true + e, cov(x, y) = b·S² and var(x) = S² + σ², so the fitted slope is
     b·S²/(S² + σ²) < b.
   - The fitted line passes through the means, so a flattened slope lifts the
     intercept: a' = ȳ − b'·x̄ > a when x̄ > 0.
   - Grouping by an independent x (Prettyman's Th) and averaging our Th within each
     group cuts our noise by √N per group, while the spread *between* groups stays. The
     ratio S²/(S² + σ²/N) → 1.
3. **Iron fakes Th.**
   - The window method infers 50.3/6.9 = **7.3 ppm**, the published ΔTh.
   - The line fit takes only the 40.7 counts in the peak shape: 40.7/7.34 = **5.5 ppm**.
   - The extra 1.8 ppm is the Fe/Ti continuum plus a sensitivity difference of 6 %.

## Quiz

1. On the mission sum the Th peak is a few % of the continuum, so the fitted width and
   offset are pulled by the continuum's shape and move with the region (FWHM 155–400
   keV). The contrast spectrum removes the common continuum, and the peak stands clear.
2. The effective area for which a photon of that energy deposits its full energy. It is
   smaller than the geometric area because many photons pass through without
   interacting, and many Compton-scatter once and escape, leaving a partial deposit.
3. The window counts a continuum that is not Th (+19 %), and Lawrence's counts per ppm
   are 6 % lower than our modelled ones. The two errors partly cancel, so agreement in
   one spectrum tests nothing.
4. Fitting y on a noisy x flattens the slope. In phase B: K against our Th per pixel
   flattened the K–Th slope and inflated the intercept that would read as instrumental
   K. Grouping by Prettyman's Th fixed it.
5. The 150 km footprint averages over kilometres-scale geology. Apollo 14 sits in a
   small Th high, so every map reads it low (9–11 against 12.7 ppm). The sites test
   maps at their own resolution, which is low altitude plus deconvolution (phase F).
6. A reviewer trusts the independent calibration: ours is modelled from first
   principles, and Kaguya's is independent of LP. To close the question:
   - show that the unmixing (phase E) gives the same scale with Fe and the continuum
     modelled;
   - show that the low-altitude, deconvolved map matches the soils;
   - find the term in Prettyman's calibration that differs, for example his
     background model or his effective area.
