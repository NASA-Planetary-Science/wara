# 07 — Revisit: two Th scales in one fit

*Read after lesson 06. Notes: phase E, "Revisit: two Th scales in one fit"; figure E06.*

## Lesson

Phase B measured Th on one line and got 0.75× the published maps. Phase E fitted the
whole spectrum and got 1.00×. Both use the same MCNP sensitivity, and phase E's
closure (s = 0.995) proves that sensitivity's absolute scale. Two honest measurements
disagreeing by a quarter is a gift: it says the spectrum contains something the model
does not, and it tells you where to look.

**Step 1: make the fit say what the photopeak wants.** Take the final fit. Add the
model's Th counts back to the residual in 2.40–2.95 MeV, and refit that region alone
as α × (model Th counts) + a straight line. If the model were complete, α = 1.
- With U tied, α = 0.76 in KREEP pixels.
- With U free, α = 0.90, but there the full-fit Th is already 0.85× Level 5.
- 0.76 × 1.00 ≈ 0.90 × 0.85 ≈ 0.76: **the photopeak gives one answer whatever U
  does.**

**Step 2: find where the extra Th comes from.** Subtract the highland residual from
the mare and KREEP residuals (E06, left).
- All non-highland terrain has more counts than the model at 0.75–1.4 MeV, 1.5–3 % of
  the counts.
- Th's series is strong exactly there: Ac-228's 0.911 and 0.969 MeV lines and its
  continuum. So the fit grows Th to cover the excess, and then overshoots the
  photopeak (the dip at 2.614 MeV).

**Step 3: test explanations, and let each one fail cleanly.**

| Idea | Test | Result |
|---|---|---|
| U steals or gives Th signal | tie or free U | the photopeak's answer does not move |
| The detector's own neutron lines (Ge, Bi), which follow the terrain | let the background follow LP-NS's fast rate | it takes FeO with it (mare ΔFeO 8.3 → 1.5 wt%): degenerate |
| The lines are wider than the model's at low energy | the residual against σ²/2 · model″; widen the basis by 40 keV at 0.9 MeV | χ² improves (1.079 → 1.065), α only 0.76 → 0.80 |

The residual has a width signature, so part of the excess is the resolution law.

**Step 4: ask what the excess follows.** Per pixel, the 0.75–0.9 MeV residual
correlates with phase D's Σₐ at +0.68, and once Σₐ is accounted for, FeO and Th add
almost nothing. High Σₐ means the neutrons are captured by Fe, Ti, Gd and Sm instead of
Si, Ca and O. The suspect is therefore the capture spectra, whose low-energy cascade
members are the least well known, and the Gd/Sm/H yields that phase E borrows from Fe's.
Doubling Sm and Gd moves α from 0.76 to 0.81. That is not the answer, but it points
the right way.

**Step 5: read the nuclear data.** Listing each capture tag's unscattered lines
showed Ca capture at 1.94, 2.00, 2.58 and 2.61 MeV, and nothing above 3 MeV.
ENSDF says 40Ca(n,γ) emits 6.42 MeV in 43.5 of 100 captures and 4.42 MeV in 17.1.
A 20 cm sphere test (`phaseE_capture_lines.py`) shows that every ENDF/B-VII and VIII
Ca-40 table in the installation lacks those lines, and Mg-24's `.80c` has no capture
lines at all. ENDF/B-VI's natural tables have them.
- The fake Ca line at 2.61 MeV sat under Th's photopeak and took 0.5 ppm of the
  highland's Th.
- Rebuilt with the right lines, the fit improves, but the two Th scales remain.

Two lessons: **a library is data, and data can be wrong**; and fixing a real error
need not fix the problem you were chasing.

**Why the fast-neutron test had to fail.** Any background term whose amplitude follows
a quantity correlated with composition is a composition term in disguise. That is
lesson 06's degeneracy, again: the background may follow only what composition cannot
explain (the cosmic-ray level).

**Where it stands.** The photopeak is one clean line whose sensitivity was checked
against the ground calibration. Kaguya's Ge, which resolves lines, sides with it (0.70×
Level 5). The full spectrum and Lawrence's window side with Level 5. The honest
statement is a range, **0.76–1.00×, with the evidence favouring the low end**, and a
named open problem: what makes 1.5–3 % more counts at 0.75–1.4 MeV over mare and KREEP?

## Numbers to carry

| Number | Value | From |
|---|---|---|
| α, photopeak / full-fit Th, KREEP, U tied | 0.76 | E06 |
| Full-fit Th contrast against Level 5 | 1.00 (U tied), 0.85 (U free) | E05 |
| Lunar Th/U | 3.6–3.9 at any Th | samples; Level 5 uses 3.67 |
| Free-U Th/U in KREEP | 2.6 | phase E, U free |
| Excess at 0.75–1.4 MeV, KREEP mare | 1.5–3 % of the counts | E06 |
| Extra line σ the residual asks for at 0.9 MeV | ~40 keV, on the model's 41 | derivative fit |
| Spearman r, 0.75–0.9 MeV residual against Σₐ | +0.68 (FeO after Σₐ: +0.08) | notes, revisit |
| BGO resolution at 2.614 MeV | FWHM 166 keV (0.1025·√E) | phase B |

## Back of the envelope

1. **A Gaussian widened.** A line of area A and width σ, refitted with a template of
   width σ_m < σ and fixed area, leaves a residual. Write the residual's shape to first
   order in (σ² − σ_m²): show that it is (σ² − σ_m²)/2 · A·g″(E). Sketch it. Where is
   it positive?
2. **The derivative test's number.** The fit gave 40 keV of extra σ at 0.9 MeV. The
   model has FWHM = 0.103·√0.9 MeV. What total FWHM does the data ask for at 0.9 MeV?
   If the law were FWHM² = a² + b²E through that point and through 166 keV at 2.614 MeV,
   what FWHM would it predict at 1.461 MeV? Phase B measured 124 keV there. What does
   that tell you about a constant (electronic-noise) term?
3. **α and the slope.** The U-free fit has full-fit Th at 0.85× Level 5 and α = 0.90.
   The tied fit has 1.00× and α = 0.76. Compute the photopeak's Th scale for each.
   Explain in one sentence why they agree and the full fits do not.
4. **Th/U as a constraint.** Th and U in ppm; Th-232's half-life is 14.0 Gyr, U-238's
   4.47 Gyr. Lunar Th/U by mass is ~3.7. What is the atom ratio? Which decay series
   makes more photons per gram of rock above 1.5 MeV? Use 2.614 MeV at 36 % per Th
   decay (Tl-208's branch) and 1.764 MeV at 15 % per U decay (Bi-214).

## Write it yourself

1. **α yourself.** Load `unmixed-main.pkl` and use `phaseE_figures.th_contribution`.
   Compute α for pixels with full-fit Th > 6 ppm. You should get ~0.76. Then change the
   window to 2.50–2.75 MeV, and to 2.30–3.00 MeV. Does α move? What does that say about
   the continuum model under the peak?
2. **Find a fourth group.** E06 uses low-Th mare, KREEP highland and KREEP mare. Add
   "high-Mg highland" (Level 5 MgO > 10 wt%, FeO < 8, Th < 2): South Pole–Aitken's
   floor. Does it show the 0.75–1.4 MeV excess? If not, which terrain property does the
   excess follow: Fe, Th, Ti, or the neutron absorption Σₐ?
3. **The excess against Σₐ.** For every pixel, sum the residual over 0.75–1.4 MeV.
   Plot it against phase D's Σₐ, against Level 5's FeO and against Th. Which
   correlates best? (Hint: `phaseD_figures.pixels()` and `transport_parameters`.)

## Quiz

1. Why does a closure scale of 0.995 *not* settle Th's contrast?
2. In one sentence each: what is α, and why does it equal 1 for a complete model?
3. Why did tying U to Th *raise* Th's contrast rather than lower it?
4. "The background follows fast neutrons" lowered χ² the most of any variant. Why is
   it still rejected?
5. Widening the lines improved χ² by 0.014 per degree of freedom. With ~250 channels
   and 11,000 pixels, roughly how many units of total χ² is that? Is it significant?
6. Kaguya's Ge detector resolves lines that BGO blends. Why does that make Kaguya's
   contrast a natural ally of the photopeak scale rather than of the full-fit scale?
7. Name one measurement that could decide the 0.76 against the 1.00, and say what
   each answer would look like.
8. The `.80c` Ca table puts capture photons at 2.61 MeV. Why does that bias Th's
   *zero* more than its *contrast*? (Think about where Ca capture is strongest.)
