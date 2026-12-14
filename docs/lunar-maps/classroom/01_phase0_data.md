# 01 — Phase 0: the data and their traps

## Lesson

Phase 0 gathered every dataset into one map type, `LunarMap`, and looked at each before
trusting it. Four of those first looks changed the project, and each one teaches a habit.

**The archives.** These are the datasets the rest of the project reads:

- **LP-GRS RDR.** 1,252,234 spectra, each 32 s long, with 512 channels to ~9 MeV and
  ephemeris and housekeeping beside them. This is the raw material: 512 days, 5.2 GB.
- **LP Level 1.** The team's binned spectra on 5° equal-area pixels, plus their Th, K
  and neutron rates.
- **LP special products.** The team's maps: Th, K, FeO, Ti, Sm, H, and the neutron rates.
- **Prettyman et al. (2006) Level 5.** The full-unmixing abundances on 2° equal-area
  pixels (11,306): MgO, Al2O3, SiO2, CaO, TiO2, FeO, K, Th, U, plus mean atomic mass
  and neutron number density. This is the reference for phase E.
- **Kaguya GRS.** A Ge detector (~0.2 % resolution, against BGO's ~10 %), calibrated
  independently of LP.
- **Diviner GCP.** Bolometric temperature at 0.5° × 0.25 h of local time, 2009–2015.
- **LOLA** topography, **LP MAG** and the Hood (2021) crustal field, and **M3**
  reflectance (one strip over Reiner Gamma).

**Trap 1: a sign in a label.** Kaguya's labels define `true = stored × scale − offset`.
Read with `+` instead, the feldspathic highlands come out at 1.9 ppm Th. No anorthosite
has that much, so the sign is `−`. *Habit:* test a convention against a physical floor.

**Trap 2: a single-channel "line".** Sharp features 1–2 channels wide appeared in Level 1
at 7.04 and 7.79 MeV. BGO spreads a 7 MeV line over ~15 channels, so no gamma ray can make
one. They came from one pixel. The archive's "error" column is the *spread* of the 32-s
spectra, and in those channels spread/√mean was 60–140 against ~1 elsewhere: one
corrupt spectrum carrying thousands of counts. *Habit:* know what your error column is,
and ask what the instrument can physically produce.

**Trap 3: the overflow bin.** At low altitude, Level 1 showed a 7–9 MeV "excess" in every
pixel. The RDR records underneath were clean, so the excess came in during binning. It
was additive and confined to the top 0.5 MeV, and the overflow channel was missing
exactly as many counts as appeared below it. The gain-matching had treated the
overflow channel (everything above 9.1 MeV) as an ordinary 18 keV channel and spread it
downward. *Habit:* conserve counts. When some appear in one place, look for where they
went missing.

**Trap 4: the rejected spectrum is a copy.** In the PDS4 RDR, the anticoincidence-
*rejected* spectrum is byte-identical to the accepted one in 99.86 % of records. A real
rejected spectrum holds ~18 % of the accepted counts (Level 1 shows this). The data were
lost in the archive, not in the instrument. *Habit:* compare two quantities that ought to
differ.

**Diviner, first look.** The diurnal mean is ~198 K (median), the equatorial noon maximum
390–395 K, and the night minimum ~95 K. The GCP averages each local-time bin over all
seasons. Near the poles its maximum is therefore below the true annual maximum, which is
what decides where ice is stable. Lesson 05 uses it anyway, and says so.

## Numbers to carry

| Quantity | Value |
|---|---|
| RDR | 1.25 M spectra × 512 channels, 32 s each; 512 days |
| BGO resolution | FWHM ≈ 0.1025·√E (10 % at 1 MeV, 6.3 % at 2.6 MeV) |
| Channel width | ≈ 17.8 keV (E ≈ 0.014 + 0.0178·ch MeV) |
| Equal-area pixels | 2°: 11,306; 5°: 1,790 (Level 1) |
| LP vs Kaguya Th | Kaguya = 0.70 × LP − 0.46 ppm (r = 0.97) |
| Mapping orbit | 100 ± 20 km to 19 Dec 1998, then 15–60 km to 31 Jul 1999 |

## Back of the envelope

1. **Counts per pixel.** About 0.76 M high-altitude spectra (high1 602 k + high2 159 k)
   spread over 11,306 pixels. If
   the Th window holds ~150 counts per 32 s, what is the Poisson error of one pixel's
   mean window rate? Convert it to ppm with ~7 counts/32 s per ppm. Compare with the
   0.34 ppm that phase B measured, and say why the measured error is larger.
2. **The spike.** One corrupt spectrum among n = 226 carries X counts in one channel.
   Show that the channel's spread is ≈ X/√n when X is much larger than the normal
   content. Given a spread of ~290 counts, what is X?
3. **Footprint.** At 100 km, what ground distance does 2° of latitude cover? 5°? How do
   they compare with the ~150 km FWHM footprint, and what does that mean for neighbouring
   pixels' errors?

## Write it yourself

1. Read one RDR day (`wara.planetary.lp.read_grs_day`). Plot the summed accepted
   spectrum on a log scale and mark K 1.461, Th 2.614, O 6.129, Fe 7.63 and 0.511 MeV.
   Find the overflow channel.
2. Show that the rejected spectrum equals the accepted one: count the records whose two
   arrays are identical.
3. Plot Kaguya Th against LP Th on LP's 2° pixels, and fit both signs of the offset.
   Which one gives a physical highland floor?
4. Using `wara.planetary.diviner.local_time_curve`, plot the diurnal curve at the
   equator and at 85°S. Where is the sunrise jump, and how big is it?

## Quiz

1. What does the Level-1 archive's second column hold, and why did it matter?
2. A BGO detector shows a feature 2 channels wide at 7 MeV. Line or artefact? Why?
3. Why did the overflow-bin artefact appear in the low-altitude data far more than in
   the high-altitude data? (This is open in the notes. Give a candidate.)
4. Which dataset is independent of the LP calibration, and what did it say about LP's
   Th scale?
5. Why is the GCP's maximum temperature a *lower bound* on the annual maximum near the
   poles, and what does that do to an ice-stability map made from it?
6. Name the habit each of the four traps teaches.
