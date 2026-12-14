# 02 — Phase A: reducing the RDR ourselves

## Lesson

Phase A rebuilt the team's binned product from the 1.25 M raw spectra. The point was not
to repeat it, but to own every step: record selection, gain, normalisation, altitude and
orientation.

**Record selection and gain.** The RDR already drops flare and Leonid periods. The gain
is stable enough that O 6.129 MeV sits at channel 344.44, against the paper's 344.54.
Lines are summed in windows on a common energy scale.

**The comparison with Level 1.** Our sums and Level 1 differ by one number per period:
0.954 (high1), 0.954 (high2) and 0.858 (low). Within statistics there is nothing else.
The 0.954 is about 1 − dead time. The extra 10 % in the low period is the team's
normalisation, not physics.

**The orientation response: the finding of phase A.** LP spun about an axis near the
ecliptic normal, close to the Moon's own axis. In a polar orbit the angle between nadir
and the spin axis therefore follows latitude. The GRS sat on a boom with its axis
parallel to the spin axis. Its anticoincidence shield is a 12 × 20 cm plastic cylinder
with a 9 cm well: 2.2 cm thick around the side, 11 cm thick at the closed end, and open
at the crystal's phototube end. With the axis pointing to ecliptic north (high1),
photons from the north cross the thick shield and read low, while those from the south
enter through the phototube end and read high. On 1998-10-06 the spacecraft was
*flipped*, reversing the axis. Any composition is the same before and after the flip, so
any difference between high1 and high2 at the same place is the instrument's.

- We found a ±3–5 % north–south asymmetry in every window, and it reverses at the flip.
- The RDR does not correct it, despite its label. Only the Level-1 Th/K product does,
  with a sin(lat) polynomial.
- We measured the odd part of the response from the flip itself, with no composition
  assumption. The correction brings high1 and high2 from 6–10σ apart to 1.3–1.8σ per
  pixel.
- The *even* part (the same in both orientations) cannot be measured this way. Phase C
  models it.

**Altitude.** The RDR corrects altitude with the solid angle of the Moon, above a cruise
spectrum taken as the background (Lawrence 2004, eq. 6). After that correction, the
low/high ratio still depends on energy:

| Energy | Low/high ratio |
|---|---|
| 0.3–0.6 MeV | 1.12–1.15 |
| 1–3.5 MeV | 0.88–0.90 |
| 6–8.5 MeV | 0.97–0.98 |

A perfect correction would give 1 everywhere. The residual is a measurement of where the
model fails. One candidate is the efficiency's dependence on incidence angle, since at
30 km more of the flux arrives at grazing angles. Another is spacecraft gamma rays
excited by lunar neutrons, which grow with Ω but are not in the cruise spectrum. High
and low data are not combined until that is modelled.

**The sidereal month.** The all-latitude daily total swings ±5 % with a 27.3-day period.
The orbit is fixed in inertial space and the Moon turns beneath it, so each day samples
different terranes. It is geology, not the GCR flux; the GCR monitor is flat.

## Numbers to carry

| Quantity | Value |
|---|---|
| Level 1 / RDR | 0.954 (high1, high2), 0.858 (low) |
| Orientation asymmetry | ±3–5 % N–S, reverses at the flip |
| high1 vs high2 after correction | 1.3–1.8σ per pixel (from 6–10σ) |
| Low/high after RDR correction | 0.88–0.90 at 1–3.5 MeV |
| Sidereal month | 27.3 d, ±5 % daily total |

## Back of the envelope

1. **Solid-angle scaling.** If the lunar part of a line scales with Ω, by what factor
   should it rise from 100 km to 30 km? (Lesson 00.) The RDR divides that out. If the
   background were 50 % of the 100-km rate and did *not* scale, what would the corrected
   low/high ratio read?
2. **The flip as an experiment.** A detector reads (1 + a·sin(lat))·C in high1 and
   (1 − a·sin(lat))·C in high2, where C is the composition signal. Show that the half-
   difference over the half-sum measures a·sin(lat) without knowing C. What does the
   method miss if the response is (1 + a·sin(lat) + b·sin²(lat))?
3. **Dead time.** A whole 32-s spectrum holds ~6,000 counts, about 190 counts/s in the
   crystal. What dead time per event would lose 4.6 % (1 − 0.954)? Is that plausible
   for a pulse-height analyser? Which other, much higher rate in the instrument could set
   the dead time instead?

## Write it yourself

1. With the mission cache (`wara.planetary.lp_mission`), bin the 2.5–2.7 MeV window by
   latitude separately for high1 and high2. Plot the two profiles and their ratio. Where
   does the ratio cross 1?
2. Fit a·sin(lat) to the ratio you just made and compare with `lp_reduce.fit_orientation`.
3. Plot the daily all-latitude total against day number and find the 27.3-day period with
   a periodogram.

## Quiz

1. Why does the spin flip measure the orientation response without any assumption about
   composition?
2. Which part of the response can the flip *not* measure, and why not?
3. Name two reasons the low/high ratio could depend on energy after a solid-angle
   correction.
4. The daily total swings with a 27.3-day period. Why is that not the GCR flux?
5. Our reduction and Level 1 differ by 0.954. Why is it fine to ignore that factor for
   the maps from scratch?
6. In high1, does the north read high or low? What in the instrument makes it so?
7. The fit gives 0.968 at 75°N and 1.033 at 75°S at 2.6 MeV in high1. What would a map
   that mixed high1 and high2 without the correction show at the poles?
