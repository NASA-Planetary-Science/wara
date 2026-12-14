# 04 — Phase C: the instrument, modelled

## Lesson

Phase B left a scale question. Phase C built the GRS in MCNP well enough to *predict*
something measured in flight that nothing had been fitted to.

**Step 1: the veto.** The BGO crystal (7.1 cm diameter × 7.6 cm long, 2145 g) sits in a
well of borated plastic (BC454, 1902 g). An event that leaves more than 55 keV in the
plastic is rejected. The archive keeps only the accepted spectrum.

- In MCNP this is a *pulse-height* tally over two regions: `FT8 PHL`, with an `F6:e`
  energy deposition in each.
- MCNP refuses `GEB` on a `PHL` tally, so the resolution is applied in Python.
- The veto takes out Compton events whose scattered photon escapes *through the plastic*,
  and any charged particle that crosses it. It never vetoes a full-energy event, because
  nothing escapes. Step 5 shows this history by history (C11, C12): the veto removes
  50–90 % below 1 MeV and 20–40 % near the Compton edge.

**Step 2: direction.** The photopeak area depends on where a photon comes from:

- 21.3 cm² side-on;
- about 16 cm² through the phototube end ("open");
- 10.0 cm² through the thick, closed end.

The phototubes were missing from the first model. Their areal density was then fitted to
the *pre-flight calibration* (Feldman 2004: ²²Na and ⁶⁰Co at three angles), giving
4.11 and 6.16 g/cm².

LP's GRS axis is parallel to the spin axis, and in a polar orbit nadir sits at cosine
−sin(lat) to the open end in high1. The equator is seen side-on; the poles are seen
end-on. That is the whole orientation story of phase A, now from first principles.

**Step 3: the test, and why it is convincing.** Phase C ran the cosmic-ray cascade into
the highlands and the radioactivity of the same ground, then sent the leaking field's
photons and neutrons into the GRS at 11 directions in 9 + 8 groups. From that it
predicted the spin-flip asymmetry, with **no flight data fitted**:

- 0.6–4 MeV: within 0.1–0.8 points of the measured −3 to −5 %;
- above 4 MeV: 1–2 points short.

The asymmetry is a 5–10 % direction response on the lunar half of the counts, diluted by
the half that does not flip: the spacecraft, and the instrument's own interactions. Direct
cosmic rays in the GRS turned out to be ~0.1 % of the counts, so they cannot close the gap
above 4 MeV. The suspect is spacecraft emission that flips with the spin axis.

**Step 4: who made each photon.** `FT TAG` labels every photon leaving the ground by its
producer: the nucleus and the reaction (capture, or "other" = inelastic and the rest),
plus bremsstrahlung and annihilation for the electron continuum. These are the **basis
spectra** of phase E's unmixing. Two findings:

- bremsstrahlung (45 %) and annihilation (19 %) are most of the leaking *photons*;
- in the Th window, only 1.9 % of the counts are Th decay at the equator. Most of the
  rest does not come from the ground at all.

**Step 6: the phase B scale, revisited.** The direction-aware sensitivity moves the scale
by only 2–7 % (Th 0.979 at the equator to 0.933 at the poles). The slopes against
Prettyman go from 0.747 to 0.775 (Th) and from 0.671 to 0.691 (K). **The 0.75 is not the
BGO model.** It stays an open question for phase E. Prettyman's own unmixing calibrates
on a different principle, so the answer may be there.

## Numbers to carry

| Quantity | Value |
|---|---|
| Crystal / shield mass | 2145 g BGO / 1902 g BC454 |
| Veto threshold | 55 keV in the plastic |
| Th photopeak, isotropic | 20.0 cm² (with tubes, veto) |
| Side / open / closed | 21.3 / ~16 / 10.0 cm² |
| Nadir cosine (high1) | −sin(lat) to the open end |
| Lunar share of counts | 35 % at 1–2 MeV to 60 % at 5–8.5 MeV (equator) |
| Spin-flip asymmetry at 75°N | −3 to −5 %; predicted within 0.1–0.8 points (0.6–4 MeV) |
| Direct GCR in the GRS | ~0.1 % of the counts |
| direction_factor, Th | 0.979 (equator) to 0.933 (poles) |

## Back of the envelope

1. **Dilution.** The lunar counts L respond as (1 ± ε) to the flip, and B counts do not
   respond. Show that the measured odd part is ≈ ε·L/(L + B). With ε = 7 % and L/(L+B) =
   0.45, what do you expect? Compare with the 2.6–3.2 MeV band.
2. **Why the closed end is dark.** The shield is 20 cm long with a 9 cm well, so the
   closed end is 11 cm of plastic (1.03 g/cm³) plus the shield's phototube (6.16 g/cm²).
   The side wall is 2.2 cm. With μ/ρ ≈ 0.045 cm²/g at 2.6 MeV, what fraction of photons
   crosses each unscattered? Does that explain 10 against 21 cm²?
3. **Masses.** Check the crystal mass from its size and BGO's density (7.13 g/cm³).
4. **The veto and the Compton continuum.** A 2.6 MeV photon Compton-scatters in the
   crystal and the photon escapes. Why does the escaping photon's direction decide
   whether the event is vetoed? Which escape directions are safe?

## Write it yourself

1. With `mcstudio.planetary.GammaSpectrometer` and `detector_deck`, write the deck for a
   2.614 MeV beam side-on and end-on (do not run it). Find the `FT8 PHL` card and explain
   each number.
2. Load C06's fine response (`basis.npz` on the data drive) and plot the accepted spectrum
   of a 2.614 MeV line at three cosines. Measure the photopeak areas.
3. Use `mcstudio.planetary.veto_fates` on the step-5 COINC fixture
   (`test-output-files/planetary/bgo-veto-coinc.ptrac`). Count each fate and check that
   it matches the FT8 PHL tally.
4. With `direction_weights` and `disc_average`, compute the disc-averaged Th photopeak
   area at the equator and at 75°N in high1.

## Quiz

1. What does the archive's "accepted" spectrum exclude, and why does the veto never
   remove a full-energy event?
2. Why could the first model, without phototubes, not reproduce the calibration's
   open-end/side-on ratio?
3. What was predicted in step 3 with no flight data fitted, and why is that a stronger
   test than reproducing a map?
4. Why is the measured asymmetry *smaller* than the lunar photons' own direction response?
5. FT TAG gave the basis spectra. Why does the unmixing of phase E need them per producer,
   instead of one spectrum per element?
6. After step 6, what is left of the 0.75? Where would you look next?
