# 07 — Answers

## Back of the envelope

1. Write the data line as A·g_σ(E) and the template as A·g_σm(E). A Gaussian obeys the
   heat equation, ∂g/∂(σ²) = ½ g″. To first order the residual is therefore
   data − template = ½ (σ² − σ_m²) · A · g″(E). The second derivative of a Gaussian is
   positive beyond ±σ and negative inside: wings above zero, centre below. That is the
   pattern around 0.9 and 1.46 MeV in E06.
2. The model's FWHM at 0.9 MeV is 0.103·√0.9 = 97.7 keV, so σ_m = 41.5 keV. With 40 keV
   more in quadrature, σ = 57.6 keV and FWHM = 136 keV.
   - Through (0.9 MeV, 136 keV) and (2.614 MeV, 166 keV): b² = (0.02756 − 0.01842)/1.714
     = 0.00533 and a² = 0.0136, so a = 117 keV.
   - At 1.461 MeV that law gives √(0.0136 + 0.00533·1.461) = 146 keV. Phase B measured
     124 keV.
   - So a constant noise term large enough to widen 0.9 MeV by that much would also
     widen K's line, and K's line is not that wide. The 0.9 MeV "width" is partly
     something else, such as blends whose relative intensities the model has wrong (Fe
     0.847, Ac-228 0.911/0.969).
3. U free: 0.85 × 0.90 = 0.77. U tied: 1.00 × 0.76 = 0.76. The photopeak region is the
   same counts in both fits, with nothing else strong there. The full fits differ in
   where the low-energy excess goes (into U, or into Th).
4. Atom ratio: 3.7 × 238/232 = 3.80 Th atoms per U atom. Activity (in secular
   equilibrium, each chain decays at its parent's rate) is ∝ N/T½:
   - A_Th/A_U = 3.80 × 4.47/14.0 = 1.21.
   - Photons: Th gives 1.21 × 0.36 = 0.44 at 2.614 MeV, U gives 0.15 at 1.764 MeV, per
     U decay.
   - Th makes ~3× more of these high-energy line photons. U's lines are weak, which is
     why a free U is poorly determined and drifts to absorb what is near its lines.

## Write it yourself (hints)

1. α moves little with the window if the continuum under the peak is right. If α
   rises with a wider window, the model's continuum beside the peak is low too.
2. Compare the 0.75–1.4 MeV sum against highland. If high-Mg terrain with low Fe and
   Th shows no excess, the excess follows Fe/Th (mare and KREEP), not "not highland" in
   general.
3. Use Spearman r. Σₐ combines Fe, Ti, Gd and Sm, so it follows both mare and KREEP. A
   better correlation with Σₐ than with FeO or Th alone would point at thermal-neutron
   capture: something capture-made at 0.75–1.4 MeV that the model underpredicts, or
   capture in the spacecraft. The project's answer: Σₐ +0.68, thermal rate −0.66,
   FeO +0.50, Th +0.58. After Σₐ, FeO adds +0.08 and Th +0.13. It is capture.

## Quiz

1. Closure fixes the sum of the oxides, the scale of everything the Moon emits. Th is
   at the ppm level and is not in the sum. Moving counts between Th and another column
   barely changes closure.
2. α is the Th that the 2.40–2.95 MeV region alone asks for, as a fraction of the full
   fit's Th. If the model is complete, the full fit's residual there is noise, so
   putting the model's Th counts back and refitting returns the same amplitude.
3. Free, U's columns took part of the excess (U's slope 1.44, Th/U 2.6). Tied, U cannot
   move on its own, and the excess goes to the Th + U/3.67 column, so Th rises.
4. The fast rate is a function of the composition (⟨A⟩, so FeO). Letting the
   background follow it gives the background a composition column, so it takes FeO's
   contrast (mare ΔFeO 8.3 → 1.5 wt%). Lower χ² from more freedom is not evidence.
5. 0.014 × 250 × 11,000 ≈ 39,000 units of χ², for two numbers fixed in advance. That is
   overwhelming: the low-energy line shape is a real effect.
6. Ge resolves each line from the continuum and from its neighbours. Kaguya's Th comes
   from photopeaks only, so a continuum excess cannot enter it, just as it cannot
   enter α.
7. Examples:
   - The low-altitude data with the footprint deconvolved (plan 3.8), photopeak-only,
     at Apollo 12 and 14. If the soils match at 0.76×, the low scale is right; if they
     match at 1.0×, the high one is.
   - Or find the excess's source: model it (spacecraft capture lines, BGO line shape),
     refit, and see α go to 1. Wherever Th then lands is the answer.
8. Ca capture is strongest where Ca is high and Σₐ is low: the feldspathic highland,
   where the anchor sets the zero. There the fake line explains part of the 2.61 MeV
   counts, and Th is pushed down (raw Th −1.25 ppm, against −0.76 with the right
   lines). In KREEP terrain Ca is lower and the captures go to Fe and REE, so the fake
   line matters less where the contrast is measured.
