# 00 — How the Moon glows

## Lesson

The Moon has no atmosphere and almost no magnetic field. Galactic cosmic rays (GCRs)
therefore hit the regolith at full energy: mostly protons, ~7 % alpha particles by
number, with a spectrum peaking near 1 GeV/nucleon and a power-law tail. At LP's epoch
(solar modulation φ ≈ 550 MV) the omnidirectional flux is about 3 particles/cm²/s. An
isotropic flux F puts F/4 through each cm² of a surface, so about 0.8 particles enter each
cm² of ground every second.

A GeV proton in rock is a nuclear-cascade machine. Each spallation reaction shatters a
nucleus and releases a handful of **fast neutrons** (MeV). These neutrons carry the
signal; the GCRs only start it. The neutrons then:

1. **Scatter inelastically** off O, Si, Mg, Al, Fe and others, at a few MeV. Each
   scattering leaves the nucleus excited, and it de-excites with a **line** (O 6.129,
   Si 1.779, Mg 1.369, Fe 0.847 MeV...). These are the *inelastic lines*, and they measure
   the major elements.
2. **Slow down** by elastic collisions. A neutron loses on average a fraction
   ~2A/(A+1)² of its energy per collision, so light nuclei moderate best, and hydrogen
   best of all. On the way the neutrons are **epithermal** (0.4 eV–0.5 MeV).
3. **Thermalise** at the regolith temperature (kT ≈ 0.02 eV) and wander until something
   **captures** them. Capture emits a line too (Fe 7.631/7.646, Ti 6.760, Si 4.934...),
   and the capture rate depends on what absorbs best: Gd and Sm per atom, Fe and Ti per
   gram.
4. **Leak** out of the surface. A neutron spectrometer in orbit counts these, in three
   bands: fast, epithermal and thermal.

The rock is also naturally radioactive: ⁴⁰K (1.461 MeV), and the ²³²Th and ²³⁸U chains
(2.614 MeV from ²⁰⁸Tl, 1.765 MeV from ²¹⁴Bi...). These lines need no cosmic rays at all.

Gamma rays escape from the top **~20–30 g/cm²**, about 15 cm of regolith; neutrons come
from ~1 m. What the orbit sees is therefore a skin, not the bulk.

From orbit, the Moon fills a cone of half-angle asin(R/(R+h)). The detector sums
everything in that cone, weighted by how its efficiency depends on direction. The ground
under the spacecraft dominates, but the footprint is wide: a FWHM of about 1.5 times the
altitude.

**What LP flew** (1998–99): a polar orbit at 100 km for a year, then 30–40 km for seven
months. The instruments:

- the **GRS**: a 7.1 × 7.6 cm BGO crystal inside a borated-plastic anticoincidence shield;
- the **NS**: two ³He tubes, one wrapped in Cd and one in Sn;
- the shield, which doubles as the **fast-neutron** detector;
- a magnetometer and an electron reflectometer.

## Numbers to carry

| Quantity | Value | Why it matters |
|---|---|---|
| Moon radius | 1737.4 km | geometry of everything |
| Moon half-angle at 100 / 30 km | 71.0° / 79.4° | the cone the GRS sees |
| Solid angle at 100 / 30 km | 4.24 / 5.13 sr | 34 % / 41 % of 4π |
| GCR flux, LP epoch (φ = 550 MV) | 2.9 p + 0.21 α /cm²/s omnidirectional; 0.77 /cm²/s into the ground | drives every line except decay |
| Th: activity per ppm | 4.06 Bq/kg | 1 ppm = 2.6×10¹⁵ atoms/g, t½ 1.4×10¹⁰ y |
| ⁴⁰K: activity per ppm K | 0.0317 Bq/kg | 0.0117 % of K is ⁴⁰K, t½ 1.25×10⁹ y |
| 2.614 MeV yield per Th decay | 35.9 % | via ²⁰⁸Tl's 36 % branch |
| 1.461 MeV yield per ⁴⁰K decay | 10.7 % | electron capture branch |
| Gamma escape depth | ~20–30 g/cm² | the skin the GRS sees |
| Th line flux at 100 km | 0.0127 photons/cm²/s/ppm | phase B, MCNP and analytic |

## Back of the envelope

1. **The Moon's cone.** Derive the half-angle and solid angle at 100 km and 30 km. By how
   much does the lunar signal grow on going down, if the signal scales with Ω?
2. **Th against K.** How many 2.614 MeV photons does 1 ppm Th emit per gram per second?
   How many 1.461 MeV photons does 1 ppm K emit? Their ratio explains why K maps are
   quoted in thousands of ppm and Th maps in single ppm.
3. **The line flux at orbit.** A thick slab emits S photons/g/s isotropically, with mass
   attenuation μ (cm²/g). Show that the uncollided intensity leaving the surface is
   S/(4πμ) per steradian, independent of angle: the path length cancels. Then the flux
   at orbit is S/(4πμ)·Ω. Evaluate it for Th with μ(2.6 MeV) = 0.0394 cm²/g and compare
   with phase B's MCNP number.
4. **Moderation.** A neutron starts at 2 MeV. About how many elastic collisions take it
   to 0.025 eV in pure O (A = 16)? In H? Use the mean logarithmic energy loss
   ξ = 1 + (A−1)²/(2A)·ln((A−1)/(A+1)), which is ξ = 1 for H and 0.120 for O.
5. **Why "per gram".** The regolith density (1.5–1.9 g/cm³) drops out of almost every
   orbital observable. Why? Hint: what does the ratio emission/attenuation depend on?

## Write it yourself

1. Plot the GCR proton and alpha spectra for φ = 400, 550 and 900 MV with
   `mcstudio.planetary.gcr_spectrum`. What fraction of the proton flux is above 1 GeV?
2. With `mcstudio.sources.DECAY_LINES`, list the Th-chain lines above 0.5 MeV with
   yields over 5 %. Which ones does a BGO at FWHM 0.1025·√E resolve from their
   neighbours?
3. Load the LP thermal, epithermal and fast special products (`wara.planetary.lp_special`)
   and draw them side by side. Name the terranes you see in each.

## Quiz

1. Why does the Moon emit gamma rays at all, with no atmosphere to make them?
2. Which line would you use to map oxygen, and why is it a poor map of oxygen in practice?
3. Which is the better moderator per collision, Fe or O? Per gram?
4. A spacecraft goes from 100 km to 30 km. Name two things that change in the GRS's
   measurement besides the count rate.
5. The fast-neutron rate tracks mean atomic mass. The thermal rate tracks absorbers.
   What does the epithermal rate track, and why is it the hydrogen channel?
6. Why can the radioactive lines (K, Th, U) be mapped without any model of the
   cosmic-ray cascade, while Fe, Ti and O cannot?
7. The GRS sees the top 20–30 g/cm². The NS sees ~1 m. What does that mean when a
   thin dry layer covers ice?
