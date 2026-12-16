# 08 — Answers

## Back of the envelope

1. N_¹⁰B = 1.026 × 0.05 × 0.184 / 10.013 × 6.022 × 10²³ = 5.68 × 10²⁰ cm⁻³.
   σ₀v₀ = 3837 × 10⁻²⁴ × 2.2 × 10⁵ = 8.44 × 10⁻¹⁶ cm³/s. τ = 1/(N σ₀v₀) = 2.09 µs.
   Because ¹⁰B's cross-section goes as 1/v, σv is constant: the capture rate per unit
   time is the same at every energy below a few eV. And capture happens only once the
   neutron is slow, which takes ~0.1 µs in plastic, far shorter than τ.
2. e^(−0.4/2.09) = 0.826 and e^(−5.4/2.09) = 0.075, so the gate keeps 0.751. The dead
   start loses 17.4 %, the end 7.5 %. A 25.6 µs end would give 0.826 − 0.000 = 0.826.
   Chance coincidences grow with the gate's length, at a constant background rate per
   µs, while the true captures die away. Past ~2.5τ the gate adds more chance than
   signal. Feldman subtracts chance using the 20–25 µs region, which only works if the
   accepted gate ends well before it.
3. 6.42 + 1.943 = 8.363 MeV, the whole of S_n, in two photons. At ~2.2 MeV per photon
   the `.80c` table needs ~3.8 photons per capture to carry 8.36 MeV. That is roughly
   twice the real number of photons near 2 MeV and none of the real high-energy ones:
   Ca's capture signal is moved from 6.42/4.42 MeV down into the Th/H region.
4. 5.36 counts for ~1 ppm means ~5.4 counts/ppm in highland, so 1.38 counts is ~0.26
   ppm of Th. The refit gave back 0.49 ppm: the same order. The rest is the fit
   rearranging (Ca and Mg now have high-energy lines to compete for).

## Write it yourself (hints)

1. Ti `.80c` is right; the strongest lines come out in the expected ratios once you
   allow for attenuation in the sphere (the high lines escape more easily).
2. A gain change confined to KREEP pixels would mean a count-rate effect: pile-up or
   gain sag at high rate. KREEP pixels are not much hotter, so expect none.

## Quiz

1. Every check before it compared summed spectra or fitted amplitudes. A wrong line
   position moves counts from one place to another and is absorbed by the fit's other
   columns (Th, the background). Only listing what each producer emits, line by line,
   against an independent evaluation exposes it.
2. Ca capture is strongest in the highland, so the fake line adds Th-like counts
   there. The fit explains them as Ca, and highland Th is pushed **down** (raw −1.25 →
   −0.76 ppm once fixed): the zero. The contrast moves less, because KREEP terrain also
   has Ca, just less of it.
3. τ depends only on the ¹⁰B density in the plastic (σv is constant). The gate starts
   at the recoil, and a neutron is thermal within ~0.1 µs whatever its starting energy.
4. The calibration fits one scale per band. A constant factor on the model's fast rate
   is absorbed into that scale, and ⟨A⟩ comes from the rate's variation, which a
   constant cannot change.
5. On a sloping continuum, a Gaussian fitted with too simple a continuum is pulled
   toward the side where the continuum is higher (lower energy). The full fit models
   the continuum from physics, so nothing is left to pull the line.
6. The neutron cross-sections differ between evaluations (capture, elastic,
   resonances), so transport, and with it Σₐ and the thermal flux, changes a little
   alongside the photon data. Check before making it the default:
   - Ca's and Mg's capture and scattering cross-sections against the `.80c` ones;
   - the thermal-flux change in a reference soil;
   - that no `.62c` table lacks data a `.80c` one had (photon production for
     inelastic, for instance).
7. ⟨A⟩ comes from the fast-neutron leakage. It depends on the elastic and inelastic
   *scattering* cross-sections that moderate the neutrons, and the rebuild changed
   Ca's and Mg's. MgO comes from photon lines: Mg's 1.37 MeV inelastic line, and now
   its capture lines. Its per-Mg inelastic photon yield fell 13 %, so the fit needs
   more MgO for the same counts. One swap, two different reactions: the scattering
   matches the data better, and the photon yields are unverified.
8. Energy conservation fixes the total, S_n, not how it is shared. ENDF/B-VIII Ti-48
   spreads 8.2 MeV over the wrong lines and continuum: the 6.76/6.42 MeV primaries the
   maps are made from are a quarter of the adopted strength. For a fixed number of
   counts at 6.4–6.8 MeV, weaker lines per Ti atom need *more* Ti. The fit inflated
   TiO₂'s contrast (slope 1.53) to make up for them. With the real line strengths, the
   same counts need less Ti contrast (0.57), and each pixel's TiO₂ is twice as well
   determined.
9. With no tail, the fit had no lunar shape that could make counts just below the lines.
   It used the only freedom it had, the anchored zero. Highland Th went negative, which
   lowered the line part everywhere and let the continuum grow. With the tail, the lines
   alone account for the data, and the unanchored highland value lands near the true
   0.37 ppm without being told. That is evidence: a model closer to the truth needs less
   help from the anchor. It is not proof, because any extra low-energy freedom shaped
   like the missing physics would do the same. The tail shows the *shape* of what is
   missing, not its *cause*. Modelling the matter is what would prove it.

