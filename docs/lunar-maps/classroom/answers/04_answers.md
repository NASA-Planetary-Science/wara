# 04 — answers

## Back of the envelope

1. **Dilution.**
   - With h1 ∝ L(1 + ε) + B and h2 ∝ L(1 − ε) + B, the measured odd part is
     ½ ln(h1/h2) ≈ ε·L/(L + B).
   - With ε = 7 % and a lunar share of 0.45: **3.2 %**. The 2.6–3.2 MeV band measured
     −3.39 % and the model predicted −2.90 %.
   - The undiluted lunar response is 5–10 %, and the background that does not flip
     halves it.
2. **The closed end.**
   - Closed end: 11 cm × 1.03 g/cm³ = 11.3 g/cm², plus the tube's 6.16, is 17.5 g/cm².
     The unscattered fraction is e^(−17.5×0.045) = **0.46**.
   - Side wall: 2.2 cm, or 2.3 g/cm², gives e^(−0.10) = **0.90**.
   - The ratio, 0.46/0.90 = 0.51, matches 10.0/21.3 = 0.47. The rest is the crystal's
     own geometry end-on: a 39.6 cm² face against a 54 cm² side.
   - Attenuation in the plastic is the whole story of the dark end.
3. **Masses.** π·3.55²·7.6·7.13 = **2145 g**.
4. **Veto and Compton.**
   - A photon that Compton-scatters in the crystal and escapes leaves a partial deposit
     in the Compton continuum.
   - If it escapes *through the plastic* and interacts there (> 55 keV), the event is
     vetoed and the continuum shrinks. That is the point of a Compton-suppression
     shield.
   - The safe escape routes, where the event is kept, are through the open end (no
     plastic) and through the plastic without interacting.
   - That is why the veto removes 20–40 % near the Compton edge (C12), not all of it.

## Quiz

1. It excludes every event with more than 55 keV in the plastic in coincidence. A
   full-energy event has no escaping photon to reach the plastic, so it cannot be
   vetoed, except by an unrelated random coincidence.
2. The open end was bare, so photons through it hit the crystal unattenuated: 0.99 of
   side-on, against the 0.77–0.79 measured. The ~4 g/cm² phototube and light guide on
   that end supply the missing attenuation.
3. The spin-flip asymmetry per energy band and latitude, from the instrument model plus
   the lunar field, with nothing fitted to flight data. A map can be matched by tuning a
   scale; an *asymmetry* against energy needs the direction response, the lunar share
   and the field's angular distribution all to be right at once.
4. Only the lunar counts flip, and they are 35–60 % of the total. The rest (spacecraft,
   instrument activation, direct GCR) dilutes the lunar ±5–10 % to the measured ±3–5 %.
5. Each producer has its own spectral shape, whose amplitude scales differently with
   composition and transport:
   - *capture* lines follow the thermal flux (Σₐ, H, T);
   - *inelastic* lines follow the fast flux (⟨A⟩);
   - the electron continuum follows the total.

   One spectrum per element would fix their ratio, which is wrong from pixel to pixel.
6. The direction response moved the slopes by only 3–4 % (0.747 → 0.775), so most of
   the gap is still there. Next places to look:
   - Prettyman's sensitivity and background model, through the unmixing of phase E;
   - the spacecraft's flipping emission above 4 MeV;
   - the absolute GCR normalisation, through the fitted continuum.
