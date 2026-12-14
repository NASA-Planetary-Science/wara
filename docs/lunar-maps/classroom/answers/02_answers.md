# 02 — answers

## Back of the envelope

1. **Solid-angle scaling.**
   - The lunar part rises by 5.13/4.24 = **1.21**.
   - With 50 % non-scaling background at 100 km, the raw low rate is 0.5·1.21 + 0.5 =
     1.105 of the high rate.
   - Dividing *everything* by 1.21 leaves **0.913**.
   - The RDR's eq. 6 does subtract a background (the cruise spectrum) first. The
     measured 0.88–0.90 at 1–3.5 MeV therefore says the *true* non-scaling part differs
     from the cruise spectrum, or the lunar part does not scale as Ω (direction response).
2. **The flip.**
   - (h1 − h2)/(h1 + h2) = a·s/(1 + b·s²) ≈ a·s with s = sin(lat). C cancels exactly
     because it is the same surface.
   - The even term b·s² appears identically in both and cancels in the difference. It
     is invisible to the flip, but it is still in every map. That is why phase C had to
     *model* it: Th equator-to-pole +1.6 % to −3.3 %.
3. **Dead time.**
   - Losing 4.6 % at 190 counts/s needs τ = 0.046/190 ≈ **240 µs** per event. That is
     long for a pulse-height analyser (typically 5–50 µs).
   - The plastic shield sees every charged particle crossing its ~1000 cm² (GCR ≈
     1 /cm²/s through a surface), so ~1–2 kHz. If shield events also hold the
     electronics for ~25 µs, the loss is 2.5–5 %.
   - The shield, not the crystal, is the likely clock. This is reasoning to check, not a
     result: the notes call 0.954 "about 1 − dead time" without proving it.

## Quiz

1. The same ground is measured in both orientations. In the ratio high1/high2 at one
   pixel the surface term S(lat, lon) cancels exactly, leaving r(lat)/r(−lat), which
   is instrument only.
2. The even part, r(lat) = r(−lat). It is the same in both orientations, so the ratio
   cancels it.
3. Any two of:
   - the detector's efficiency depends on the direction of arrival, and at 30 km more
     flux arrives at grazing angles;
   - spacecraft gamma rays excited by lunar neutrons grow with Ω but are missing from
     the cruise spectrum;
   - the cruise spectrum (January 1998, near solar minimum, before activation built up)
     is not the true orbital background.
4. The orbit is fixed in inertial space while the Moon rotates once per 27.3 days, so
   the ground track sweeps across terranes on that period. The GCR monitor is flat, so
   it is geology.
5. Phase B and later calibrate the absolute scale from MCNP, counts per ppm modelled
   from first principles. A uniform normalisation of the counts would cancel only if we
   calibrated empirically against Level 1. We don't, but we do need to know which
   convention the RDR counts carry (the paper's eq. 6 normalisation to 16 Jan 1998).
6. Low. The axis points to ecliptic north, so northern photons cross the 11 cm closed
   end of the shield; southern photons enter through the open, phototube end.
7. high1 holds 602 k spectra and high2 159 k, so an exposure-weighted mix is 79 % / 21 %.
   The odd parts cancel only partly: (0.79 − 0.21) × (−3.2 %) ≈ **−1.9 %** at 75°N and
   +1.9 % at 75°S. That is a spurious north–south gradient of ~4 % pole to pole.
