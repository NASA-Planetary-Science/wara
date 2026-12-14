# 03 — Phase B: Th and K from the lines

## Lesson

Phase B made Th and K maps from the reduced spectra, with the sensitivity modelled
rather than borrowed.

**The chain from ppm to counts.**
1. *Emission.* Each ppm of Th emits 1.46×10⁻³ photons/g/s at 2.614 MeV (lesson 00).
2. *Escape.* The uncollided intensity leaving a thick slab is S/(4πμ) per sr, whatever
   the angle (μ = 0.0394 cm²/g at 2.6 MeV).
3. *Orbit.* The flux is that intensity times the Moon's solid angle: 0.0127 photons/cm²/s
   per ppm at 100 km.
4. *Detector.* The **photopeak area** is the effective area that records the full
   energy. MCNP gives 20.8 cm² at 2.614 MeV for an isotropic flux (K: 27.0 cm² at
   1.461 MeV). Counts per 32 s per ppm = 32 × flux × area ≈ 8.4 in the photopeak.

**The line fit.** The obvious approach is to fit the 2.614 MeV peak on the mission-
summed spectrum, but there it is a few % of the continuum, and the fitted width and
offset wander with the fit region. Phase B instead measured the line shape on the
**contrast spectrum** (Th-rich minus Th-poor pixels), where the line stands clear. The
result is FWHM = 0.1025·√E for both lines; mcstudio's model had 0.0854, 17 % too sharp.
With the shape fixed, each pixel's line area is a linear functional of its spectrum,
which makes it fast and its error exact.

**Precision passed.** The scatter about each PDS map is at the statistical level
(residual/σ sd 0.87–1.02).

**Accuracy did not: the 0.75.** Ours = 0.75 × PDS for both Th and K, two lines 1.2 MeV
apart. Kaguya, independently calibrated, sides with us: Kaguya = 0.86 × ours and 0.70 ×
PDS. Two findings explain part of it:

- *The window counts iron.* Lawrence's 2.5–2.7 MeV window holds the line plus a
  continuum that correlates with Th. It is not Th's own scattered radiation (MCNP puts
  only 4 % there). It is the cosmic-ray continuum of Fe- and Ti-rich ground, and
  Procellarum is both Th-rich and Fe-rich. A regression channel by channel shows that
  12 % of the window contrast is Fe, Ti and latitude.
- *The instrument's own ⁴⁰K.* The lunar K–Th line runs K = 231 + 333·Th (Apollo soils
  and meteorites). Our map's line, grouped by an independent Th to avoid regression
  dilution, gives K = 403 + 348·Th. The slopes agree within 4 %, and the 172 ppm
  intercept is the spacecraft's K. It is now subtracted.

The rest of the 0.75 (against Prettyman, who models Fe) needed the instrument model of
phase C. Phase C showed that the direction of arrival moves the scale by only 3–7 %,
so the gap is not the BGO.

**Landing sites do not decide it at 2°.** Apollo 14's 12.7 ppm soil sits in a small Th
high, which a 150 km footprint blurs to ~9–11 in every map.

## Numbers to carry

| Quantity | Value |
|---|---|
| Th photopeak area (isotropic) | 20.8 cm²; K 27.0 cm² |
| Th window counts/32 s/ppm | 7.25 (MCNP, 3.5 % scattered); Lawrence: 6.9 |
| Resolution | FWHM 0.1025·√E: 166 keV at 2.614, 124 keV at 1.461 |
| Ours / Prettyman 2006 | Th 0.747, K 0.671 |
| Kaguya / ours | Th 0.859 |
| Instrumental K | 172 ppm (165 ± 15) |
| Lunar K–Th line | K = 231 + 333·Th ppm |
| Per-pixel error at 2° | 0.34 ppm Th, 192 ppm K |

## Back of the envelope

1. **Counts per ppm.** From the flux (0.0127 /cm²/s/ppm) and the photopeak area
   (20.8 cm²), get the photopeak counts per 32 s per ppm. A 2.5–2.7 MeV window spans
   −1.62σ to +1.22σ of a σ = 70.4 keV Gaussian. What fraction of the peak does it keep?
   Compare with Lawrence's ε = 0.322 × 54 cm².
2. **Regression dilution.** You fit y = a + b·x where x carries noise of variance σ²
   and the true x has variance S². Show that the fitted slope is b·S²/(S² + σ²). Why
   does that lift the intercept, and why does grouping by an *independent* estimate of x
   fix it?
3. **Why iron fakes thorium in a window.** If the window holds 9.6 counts of continuum
   difference on top of 40.7 counts of Th+U, what ΔTh does a window method infer with
   6.9 counts/ppm? What does a line fit infer?

## Write it yourself

1. Build the contrast spectrum: the mean spectrum of the 10 % most Th-rich pixels minus
   that of the 10 % poorest (use Prettyman's Th to choose). Fit a Gaussian plus a line
   at 2.4–2.95 MeV. Report the FWHM and the centroid offset.
2. With `wara.planetary.lp_lines.line_abundances`, make the Th map and scatter it against
   `thoriumhigh`. Fit with both least-squares directions and take the geometric mean of
   the slopes. Why the geometric mean?
3. Show the K–Th line: K against Th in 40 quantile groups of Prettyman's Th. Fit, and read
   off the intercept.

## Quiz

1. Why measure the line shape on a contrast spectrum rather than the mission sum?
2. What is a photopeak area, and why is it smaller than the geometric area?
3. Why did the window method and our model *agree* (7.27 against 7.22 counts/ppm) in
   the contrast spectrum, and why was that a coincidence?
4. What is regression dilution, and where did it bite in phase B?
5. Why can landing-site soils not settle the Th scale at 2° from 100 km?
6. Kaguya reads 0.86 × ours. Which result would a reviewer trust more, ours or the PDS
   map's, and what would you need to show to close the question?
