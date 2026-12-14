# 00 — answers

## Back of the envelope

1. **The cone.**
   - The half-angle is θ = asin(R/(R+h)): 71.0° at 100 km and 79.4° at 30 km.
   - The solid angle is Ω = 2π(1 − cos θ): **4.24 sr** at 100 km and **5.13 sr** at 30 km,
     which is 34 % and 41 % of 4π.
   - Going down multiplies a signal that scales with Ω by 5.13/4.24 = **1.21**.
   - The footprint shrinks far more than that (FWHM ~150 km → ~45 km). That is the
     point of the low-altitude phase: resolution, not counts.
2. **Th against K.**
   - 1 ppm Th = 10⁻⁶ g/g = 2.60×10¹⁵ atoms/g. Its decay constant is
     λ = ln 2/(1.405×10¹⁰ y) = 1.56×10⁻¹⁸ s⁻¹, so A = 4.06×10⁻³ Bq/g. With 35.9 % at
     2.614 MeV, that is **1.46×10⁻³ photons/g/s**.
   - 1 ppm K holds 1.80×10¹² ⁴⁰K atoms/g. With λ = 1.76×10⁻¹⁷ s⁻¹ and a 10.7 %
     yield, that is **3.4×10⁻⁶ photons/g/s**.
   - The ratio is **~430**. Lunar K (300–5000 ppm) and Th (0.2–13 ppm) therefore give
     line fluxes of the same order.
3. **The flux at orbit.**
   - In a slab emitting S per gram, the intensity along a ray at angle θ is the integral
     of S/(4π) e^(−μρs) ρ ds along the path, which is S/(4πμ). The path geometry drops
     out, so a thick emitter is a uniform-radiance disc.
   - The flux at orbit is then the radiance times the solid angle:
     1.46×10⁻³/(4π·0.0394)·4.24 = **0.0125 photons/cm²/s/ppm**. MCNP gives 0.0127.
   - The 2 % is μ (NIST against the soil's exact composition) and the curvature that
     MCNP has and the slab does not.
4. **Moderation.** The number of collisions is ln(E₀/E)/ξ, with
   ln(2×10⁶/0.025) = 18.2.
   - O: 18.2/0.120 = **~150 collisions**.
   - H: **~18**.
   - Per gram, H is better still: there are 16× more atoms in a gram of H than in a gram
     of O, each moderating ~8× more per collision. That is why 0.1 % water changes the
     epithermal rate by percents.
5. **Per gram.** Emission is per gram (S) and attenuation is per gram (μ = σ/m). The
   escaping intensity S/(4πμ) has no ρ in it. Neutrons are the same: every macroscopic
   cross section is per gram times ρ, and the leakage depends on ratios of them. Density
   changes depths in cm, not the orbital signal. (Layering is the exception: a layer's
   effect depends on its g/cm², not its cm.)

## Quiz

1. The cosmic rays are the source. Spallation neutrons excite nuclei (inelastic lines)
   and are captured (capture lines). Radioactivity (K, Th, U) adds lines of its own.
   Having no atmosphere is *why* it works: on Earth the air stops cosmic rays long before
   they reach the ground.
2. O 6.129 MeV (inelastic on ¹⁶O). O is ~43 wt % everywhere, so its contrast is small,
   and its line is sensitive to the fast-neutron flux, which itself depends on
   composition. In practice O comes by stoichiometry from the cations.
3. Per collision, O: lighter nuclei take more energy per bounce (ξ = 0.12 for O against
   0.035 for Fe). Per gram, also O, by far: ~3.5× more atoms per gram on top of the
   better ξ. Fe matters for neutrons as an *absorber*, not a moderator.
4. Any two of:
   - the footprint shrinks, so the resolution improves;
   - more of the flux arrives at grazing angles, which changes the direction mix seen by
     the detector (phase A's energy-dependent low/high);
   - the relative weight of the spacecraft background falls;
   - the orbit is eccentric, so the altitude varies along it.
5. Epithermal neutrons are those still slowing down. Hydrogen removes their energy in
   ~18 collisions instead of ~150, so they thermalise quickly and the epithermal
   population falls. Absorbers act mostly on thermal neutrons, so the epithermal band
   isolates moderation, which in lunar regolith means hydrogen.
6. Decay rates are nuclear constants: the photons per ppm are known without any cascade.
   The radiation still has to escape and be detected, but that is photon transport
   only. Fe, Ti and O lines need the neutron flux at each depth, which depends on the
   whole composition (Σₐ, H, ⟨A⟩): that is the cascade, and why the emulator exists.
7. A dry layer thicker than ~30 g/cm² hides the ice from the GRS's H 2.223 MeV line,
   while the NS still sees it through its effect on the neutrons from ~1 m. NS and GRS
   can therefore disagree about H legitimately. The ice-stability depth of lesson 05 is
   that layer.
