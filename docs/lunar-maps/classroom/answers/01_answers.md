# 01 — answers

## Back of the envelope

1. **Counts per pixel.**
   - 761 k spectra over 11,306 pixels is about **67 spectra per pixel**.
   - The window rate's Poisson error of the mean is √(150/67) = 1.50 counts/32 s, so
     1.50/7 ≈ **0.21 ppm**.
   - Phase B measured 0.34 ppm, for three reasons:
     - the line fit subtracts a fitted continuum, which brings its own variance;
     - the record spread includes gain drift and GCR variation, not only Poisson noise;
     - the RDR's channels are correlated, which adds ~20 % (notes, phase B item 4).
2. **The spike.**
   - Take n − 1 clean spectra with ~0 counts in the channel and one with X. The mean is
     X/n and the variance is X²(n−1)/n², so the spread is ≈ X/√n.
   - X ≈ 290·√226 ≈ **4,400 counts**, against the 4,300 in the notes.
   - A whole real spectrum holds ~6,000 counts in *all* channels, so this is not a
     gamma ray.
3. **Footprint.**
   - 2° of latitude is 1737.4·(2π/180) = **60.6 km**, and 5° is **152 km**.
   - The ~150 km FWHM footprint spans about two and a half 2° pixels. Neighbouring 2°
     pixels share most of their signal: their *noise* is independent (different
     spectra), but their *signal* is smoothed.
   - A 2° map therefore over-samples the true resolution. Its scatter against another map
     reflects noise, and its sharpness reflects the footprint.

## Quiz

1. The **spread** (standard deviation) of the 32-s spectra in each bin, not the error of
   the mean. Read as an error it inflates uncertainties √n-fold. Read correctly, it
   exposed the corrupt spectra (spread/√mean of 60–140 against ~1).
2. An artefact. BGO's FWHM at 7 MeV is ~0.1025·√7 = 270 keV, about 15 channels. No
   photon makes a 2-channel peak; a corrupt record or a binning error does.
3. Open. The candidate in the notes is a different gain state after the high-voltage
   changes at the start of the low phase. That would map the overflow bin's edges below
   9.1 MeV more often, spilling its content into real channels.
4. Kaguya GRS: a Ge detector, calibrated independently. Kaguya = 0.70 × LP PDS Th, so it
   reads the PDS scale ~30 % high at the KREEP end. Against our modelled scale (phase B)
   it is 0.86.
5. Each GCP local-time bin averages every season's observations. Near the poles the
   summer and winter curves differ a lot, so the averaged noon is below the summer noon:
   the GCP maximum is at most the annual maximum, and usually below it. An ice map from
   it marks too much area as cold, and its ice-stability depths are too shallow.
   Lesson 05's D02 and D03 inherit this. The fix is Diviner's polar seasonal products
   (Williams 2019).
6. The habits:
   - Kaguya's sign: test conventions against a physical floor.
   - The spike: know what the error column is, and what the instrument can produce.
   - The overflow bin: conserve counts.
   - The rejected copy: compare things that should differ.
