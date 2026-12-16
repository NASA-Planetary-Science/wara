# 08 — Revisit: auditing what the model was given

*Read after lesson 07. Notes: the phase E revisit entries ("Ca and Mg capture
photons", "phase A's line shifts", "phase D's fast-neutron factor").*

## Lesson

Lesson 07 found a disagreement inside the fit. This lesson is about where such
disagreements are born: in inputs that nobody re-read. Three audits, three outcomes.

**1. The nuclear data (a real defect).** List each producer's strongest unscattered
lines and compare them with evaluated data.
- Ca-40(n,γ) in every ENDF/B-VII and VIII table has no 6.42 MeV line. ENSDF gives 43.5
  photons per 100 captures there. Instead the tables emit at 2.58 and 2.61 MeV, right
  under Th's photopeak.
- Mg-24's `.80c` has no capture lines at all.
- ENDF/B-VI's natural tables (`20000.62c`, `12000.62c`) are right.
- A 20 cm sphere and thermal neutrons are a 30-second MCNP test for this
  (`phaseE_capture_lines.py`).

Fixing it improved the fit and gave back 0.5 ppm of highland Th, and did not resolve
lesson 07's two scales. A true error and the problem you are chasing need not be the
same thing.

**2. The energy scale (a clean bill).** Phase A saw lines 15–40 keV low. Fit the final
model's Moon-wide residual as offset·M′ + gain·E·M′ + width·M″. Under 2 keV and
0.06 %: the scale is right, and phase A's shifts were the continuum pulling the line
fits.

**3. The electronics (a missing factor).** The fast-neutron counter accepted a ¹⁰B
capture only 0.4–5.4 µs after the recoil. The capture time is set by the boron loading
alone, so the gate is a fixed fraction. The model counted every capture, and its
docstring claimed the cut was "in the energy window". Model over measured went from
2.04 to 1.53. What is left is the light threshold on the first pulse.

**The habit to keep.** For every number a model uses, ask where it came from and
whether anyone looked. Here the answers were: an evaluation nobody had checked against
ENSDF; a calibration that was fine; and a timing cut described in a comment but never
applied.

**Postscript: the rebuild.** The maintainer took the fix into mcstudio, and phases
C–E were rerun on it. The data agreed with the measured lines: χ² fell, the free zeros
moved toward the meteorites, and ⟨A⟩ from the fast rate went from r 0.89 to 0.96
against Level 5. Th did not move. MgO, FeO and TiO₂ got worse, because the two
evaluations also disagree on Ca and Mg *inelastic* yields (+23 % and −13 %). Swapping a
table to fix one reaction brings in all of its other reactions too. Notes: "The chain
rebuilt on ENDF/B-VI Ca and Mg".

A fast-neutron sphere test then split the two. ENDF/B-VI stores inelastic photons as
40–160 keV histogram boxes, not lines. For Ca the integrals still match ENDF/B-VIII.
Mg's `.62c` is missing lines that exist (0.585, 2.754, much of 1.809 MeV). A basis
with Ca from ENDF/B-VI and Mg from ENDF/B-VIII restores MgO. Notes: "Ca's and Mg's
fast-neutron lines, table by table".

So mcstudio now swaps Ca alone, and the chain was rebuilt a third time. The Ca fix
turned out to be a fix of *zeros*: χ² hardly changed, but Th's highland zero moved
+0.34 ppm and CaO's offset fell from 2.5 to 0.5 wt%. ⟨A⟩'s earlier improvement went
away with Mg's ENDF/B-VI table, so it had come from Mg's neutron scattering. One table
swap changed three things at once: capture photons, inelastic photons and neutron
transport.

Two more audits followed.
- **Energy conservation.** Every element's capture gives back its binding energy
  (0.98–1.01 of S_n), so nothing is missing. The question is only where the energy
  goes.
- **Lines against the IAEA's adopted values.**
  - Fe is right.
  - ENDF/B-VIII Ti-48 has its 1.38 MeV line at half strength and its 6.4–6.8 MeV
    primaries at a quarter. ENDF/B-VI Ti has them right, but no inelastic lines at
    all.
  - Taking only Ti's capture part from ENDF/B-VI (the basis is tagged by producer)
    halves TiO₂'s error and moves its slope from 1.53 to 0.57. The excess is
    untouched.
- **The excess is a tail.** The residual has a dip on every strong line and a surplus
  just below it. Moving 40 % of each line's counts into a tail below it removes the
  excess and gives Th one scale. `main` now carries it, as a stand-in for detector and
  spacecraft matter the model leaves out. The price is contrasts 1.2–1.7× Level 5.

## Numbers to carry

| Number | Value | From |
|---|---|---|
| Ca-40(n,γ) 6.42 MeV line | 43.5 per 100 captures (ENSDF); 0 in `.80c` | capture-line check |
| Ca-40(n,γ) 1.943 MeV line | 88.5 per 100 captures | ENSDF |
| ¹⁰B capture time in BC-454 | 2.09 µs computed, 2.2 measured | gate |
| Fast-counter gate efficiency | 0.75 | e^(−0.4/τ) − e^(−5.4/τ) |
| Fast model / measured | 2.04 → 1.53 | phase D, revisited |
| Energy offset / gain of the final fit | < 2 keV / < 0.06 % | mean residual |

## Back of the envelope

1. **The capture time.** BC-454: density 1.026 g/cm³, 5 % natural B by mass, 18.4 %
   ¹⁰B by atoms (take it as by mass, close enough), σ₀ = 3837 b at v₀ = 2200 m/s. Compute
   N_¹⁰B, then τ = 1/(N σ₀ v₀). Why is the answer the same for every neutron that is
   captured, whatever its energy when it entered?
2. **The gate.** With your τ, what fraction falls in 0.4–5.4 µs? What fraction did the
   0.4 µs dead start lose, and what did the 5.4 µs end lose? If the electronics had
   used 0.4–25.6 µs (the full gate window), what would the efficiency be, and why might
   the designers still have chosen 5.4?
3. **Energy balance of a capture.** Ca-40(n,γ) releases S_n = 8.363 MeV. With ENSDF's
   main cascade, 6.42 + 1.943 MeV, check the sum. In the `.80c` table the photons are
   mostly at 1.94–2.61 MeV. How many photons per capture must it emit to carry 8.36 MeV?
   What does that do to the count of photons near 2 MeV?
4. **A fake line's size.** In the highland basis the fake Ca line put 1.38 counts in
   the 2.5–2.7 MeV window, against 5.36 from Th. If highland Th is ~1 ppm, how many ppm
   of Th did the fake line impersonate? Compare with the 0.5 ppm the refit gave back.

## Write it yourself

1. **Audit one more element.** Copy `phaseE_capture_lines.py`'s deck and run Ti-48
   (`22048.80c`). Compare its 1.381, 6.418 and 6.760 MeV lines with your own lookup of
   ENSDF's Ti-49 thermal-capture table. (Hint: per 100 captures, roughly 70, 30 and 24.)
2. **The residual's derivative fit.** Reproduce the offset/gain fit on `unmixed-main.pkl`
   (`y`, `residual`, `energy`, `var`). Then do it only on KREEP pixels. Does a gain change
   appear there? What would one mean physically?

## Quiz

1. Why was the Ca defect invisible in phases B–D, and visible only through the
   per-tag line list?
2. The 2.61 MeV fake line was "Th-like" but strongest in the highlands. Which way does
   that bias Th's zero, and which way its contrast?
3. Why does the gate efficiency not depend on where the neutron came from, or on its
   energy?
4. The fast factor fell from 2.04 to 1.53, but the ⟨A⟩ map did not change at all. Why?
5. Phase A's 15–40 keV shifts turned out not to be calibration. Name the mechanism, and
   say why the full fit is immune to it while a single-line fit is not.
6. Mixing ENDF/B-VI Ca and Mg into an otherwise ENDF/B-VIII.0 material: what could go
   wrong, and what would you check before making it the default?
7. After the rebuild, ⟨A⟩ from the fast rate improved but MgO from the spectrum got
   worse. Both come from the same swap. Which reactions does each depend on?
8. A table can conserve energy per capture and still be wrong for mapping. How? Why does
   Ti's TiO₂ *contrast* fall when its lines get *stronger*?
9. With the tail, the raw highland Th before anchoring went from −0.92 to +0.85 ppm. Why
   is that evidence for the tail, and why is it not proof?
