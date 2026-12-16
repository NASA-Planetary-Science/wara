# Lunar Prospector compositional maps from first principles — lab notes

Working notes toward an article or proposal. Plan: `docs/lunar-maps-plan.md`. Entries are
dated and in the past tense; figures live in `docs/lunar-maps/figures/` and are made by the
scripts in `analysis/lunar/`. The figures are not tracked in git: `analysis/lunar/reproduce.py`
rebuilds every one from the data on the data drive.

## Abstract

*(written last)*

## 1. Introduction

*(motivation, prior work: Lawrence et al. 1998–2003, Prettyman et al. 2006, Shkuratov et al.
2005, Wilson et al. 2018; what is new here)*

## 2. Data

Provenance table: product, PDS ID/DOI or DARTS ID, URL, date fetched, size, SHA-256, local
path, reader.

SHA-256 checksums for every file are in `docs/lunar-maps/provenance/<set>.sha256`
(sha256sum format), written by `analysis/lunar/provenance.py`. `pkg` is the wara package's
data folder `wara/planetary/data/`, and `F:` is `F:/Data-LBL/lunar/`. The data drive is the
one `wara.planetary.data_root()` picks; see §0 of the plan.

| Product | ID | URL (base) | Fetched | Size | Manifest | Path | Reader (`wara.planetary`) |
|---|---|---|---|---|---|---|---|
| LP reduced "special" products (24) | LP-GRS/NS reduced | pds-geosciences.wustl.edu/missions/lunarp/reduced/ | 2026-12-13 | 55.1 MB | `lp_special` | pkg/lp_special | `read_special`, `read_fast_spectra` |
| LP Level-1 GRS/NS binned spectra and rates (CDF), high1/high2/low, with SIS/IDD | LP Level 1 | pds-geosciences.wustl.edu/missions/lunarp/level1/ | 2026-12-13 | 45.0 MB | `lp_level1` | pkg/lp_level1 | `read_level1_spectra`, `read_level1_rates` |
| LP Level-5 abundances (Prettyman 2006), LP-NS series, LOLA 4 and 16 ppd, the first LP-GRS RDR days | various | (earlier wara work; LOLA 16 ppd added 2026-12-13) | ≤ 2026-12-13 | 240.0 MB | `package_top` | pkg | `read_abundance`, `read_ns`, `lola_map` |
| Kaguya GRS nuclide maps (K, Th, U, Ca) | `sln-l-grs-5-nuclide-map-v1.0` | data.darts.isas.jaxa.jp/pub/pds3/ | 2026-12-13 | 1.8 MB with the row below | `kaguya` | pkg/kaguya | `read_kaguya("nuclide_*")` |
| Kaguya GRS line-intensity maps (10 elements) | `sln-l-grs-5-gamma-ray-map-v1.0` | as above | 2026-12-13 | (above) | `kaguya` | pkg/kaguya | `read_kaguya("intensity_*")` |
| LP MAG surface field, 37 km, 0.25° (E, N, R, total; 8 strips) | `LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0` | pds-ppi.igpp.ucla.edu/data/LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0/DATA/ | 2026-12-13 | 216.7 MB with the row below | `lp_mag` | F:/lp_mag | `read_lp_mag` |
| LP + Kaguya crustal field at 30 km, 65°S–65°N (Hood et al. 2021) | `lunar_crust_magnetic.field_map` | pds-ppi.igpp.ucla.edu/data/lunar_crust_magnetic.field_map/data/ | 2026-12-13 | (above) | `lp_mag` | F:/lp_mag | `read_crustal_field` |
| M3 L2 reflectance + L1B LOC/OBS, strip M3G20090113T183344 (Reiner Gamma) | CH1M3_0004 (L2), CH1M3_0003 (L1B) | PDS Imaging, located through ODE REST (oderest.rsl.wustl.edu) | 2026-12-13 | 1481 MB | `m3` | F:/m3 | `search_m3`, `open_envi`, `strip_points` |
| Diviner global cumulative products (18 latitude bands) | `lro_diviner_derived1`, `data_derived_gcp` | pds-geosciences.wustl.edu/lro/urn-nasa-pds-lro_diviner_derived1/data_derived_gcp/ | 2026-12-13 | 2811.9 MB | `diviner` | F:/diviner_gcp | `tbol_cube`, `diurnal_maps` |
| LP-GRS Level-3 RDR, full mission (512 days, 1024 files) | LP-GRS RDR | wara `LP_GRS_BASE_URL` | 2026-12-13 | 5169.4 MB | `lp_grs_rdr` | F:/lp_grs_rdr | `read_grs_day` |
| LOLA LDEM 64 ppd | LOLA GDR | wara `LOLA_BASE_URL` | 2026-12-13 | 530.8 MB | `lola_heavy` | F:/lola | `lola_map(64)` |

## 3. Methods

### 3.1 Data reduction of the LP-GRS 32-s spectra

*Input.* We use the corrected time series, LP-L-GRS-3-RDR (Lawrence et al. 2004): 512
daily products from 1998-01-16 to 1999-07-31, holding 1,252,234 accepted spectra.
Each spectrum covers 512 channels over 32 s, on one linear energy scale,
E = 0.013962 + 0.0177947·ch MeV.

*Mission cache.* The products are read once into a single array of the whole
mission. The 2.6 GB float32 spectra are memory-mapped, and a per-record table holds
time, sub-spacecraft position, altitude, dead time, overload, temperature and day.
Every later step streams the array in chunks of 2×10⁵ records. Pixel and day sums are
one sparse group-by-record product per chunk (`wara.planetary.lp_mission`).

*Periods.* We split the mission into the team's three periods:
- **high1:** before the spin-axis flip, which falls in the data gap of t = 277.67–279.67
  d (t = days since 1998-01-01 00:00);
- **high2:** from the flip to the orbit-lowering burn, which falls in an 11-minute gap
  at t = 352.798–352.806 d (78 km before it, 55 km after);
- **low:** after the burn.

Lawrence et al. (2004, Table 5) count days from 1 on 1 January, so their times are
t + 1. On their clock both cuts fall inside their gaps:
- the flip cut is inside their 2-day FLIP data set;
- the lowering cut is between HIGH2 (to 353.799) and LOW1 (from 353.806).

The RDR holds none of their FLIP or LEONID records. LEONID is 4 days in mid-HIGH2 when
the spin axis was off the ecliptic. The RDR also has only 79 records inside their 15
moderate-proton-event windows (Table 4), all at the edge of one window. Our "low" is
their LOW1 (40.6 km mean) plus LOW2 (30.2 km).

Each period holds 602,028, 159,213 and 490,993 records respectively.

*What the RDR already carries.* The RDR label says it is corrected for GCR
variation, gain, orientation and altitude, and that bad data are removed. The paper
that describes it (Lawrence et al. 2004) was not available during phase A. We tested
each correction on the data, then checked the results against the paper once we had
it:

1. *Gain.* Daily centroids of the 0.511, 1.46, 2.61, 6.13 and 7.63 MeV features, on a
   linear background, are stable to 0.4, 3.0, 5.5, 3.3 and 16 keV (1σ, day to day)
   over the 19 months. That is a fraction of one 17.8-keV channel, with no steps at
   the ten HV changes (fig. A02). Only the first ~15 days of the Th 2.61 MeV centroid
   sit up to +20 keV high. **Carried.**

   The paper anchors the gain to two lines on 16 January 1998: 0.478 MeV from the
   neutron-coincidence spectrum, and 6.129 MeV at channel 344.54. Its scale is
   E = 0.0026 + 0.0178·ch MeV; the PDS label's is E = 0.013962 + 0.0177947·ch. In the
   summed high1 spectrum the 6.13 MeV line sits at channel 344.44, so the gain anchor
   holds.

   Neither linear scale places every line, which suggests BGO non-linearity:
   - the paper's scale puts 6.13 MeV at 6.134 MeV, closer than the label's 6.143;
   - the K, Th and Fe lines read 15–40 keV low on either scale.

   The two scales differ by about 11 keV, under one channel, so the windows are
   unaffected. We keep the label's scale.
2. *Solar energetic particles.* No record falls inside the Level-1 SEP windows.
   **Carried.**
3. *GCR.* The polar (|lat| > 80°) 6.13 MeV rate varies by 0.7–1.0 %
   (1σ) from day to day. It stays at 92.9–93.3 counts/32 s through 1998 and 91.5
   through 1999, during the rise to solar maximum (fig. A03). **Carried.**

   The team's monitor is the same line poleward of 85°N only, smoothed over 3 h and
   normalised to 16 January 1998. It correlates with the South Pole neutron monitor,
   R = 0.911.
4. *Altitude.* Equatorial window rates do not change with altitude, within 15–60 km or
   within 80–120 km. Raw counts would follow the Moon's solid angle, −0.3 %/km
   (fig. A04a). **Carried.**

   The paper's correction (its eq. 6) is
   S_corr = [S − (1 − Ω₀) S_cruise] / Ω₀, with Ω₀ = Ω(h)/Ω(100 km).
   It assumes that the rate above the cruise spectrum scales with the Moon's solid
   angle. It is exact for any background linear in Ω whose free-space limit is the
   cruise spectrum. That includes the spacecraft's own cosmic-ray background,
   which drops as the Moon blocks more of the sky.
5. *Orientation.* **Not carried** (below). The paper confirms this: its "latitude
   correction" was applied only to a subset used for the energy-band Th and Fe analyses
   (sec. 3.3.5). That correction is a 4th-order polynomial in sin(lat), fitted to the
   10th percentile of the rate and normalised to the equator, so it includes the even
   part.

*Orientation response, measured from the spin flip.*
- **Geometry.** LP spun about an axis near the ecliptic normal, so in the polar orbit
  the angle between nadir and the spin axis follows latitude. The count rate is
  therefore S(lat, lon)·r(lat, E). The flip of 1998-10-06 reversed the axis, so after
  it r(lat) became r(−lat).
- **Physical cause** (Lawrence et al. 2004, sec. 3.3.5). With the axis to ecliptic north
  (high1), gamma rays from northern latitudes cross the thick part of the
  anticoincidence shield and read low. From the south they pass only the
  photomultiplier end and read high. The paper says simulations and pre-flight
  calibration confirm this. Our fit gives the same sign: 0.968 at 75°N and 1.033 at
  75°S at 2.6 MeV.
- **Measurement.** At the same 5° pixel, ln(high1/high2) = ln r(lat) − ln r(−lat).
  This is twice the odd part of ln r, with the surface cancelled exactly. We fit it
  per pixel in 14 energy bands (0.3–8.5 MeV), with a 6th-order polynomial in sin(lat)
  weighted by Poisson counts, and keep the odd terms.
- **Low phase.** It flew after the flip. Its odd part is the odd part of
  ln(low/high1) plus high1's own.
- **Even part.** It cannot be separated from latitude trends in composition in this
  way, so we set it to zero. The team's Th/K polynomial has about 2 % at the poles.

The response at 75° rises from ±3 % at 0.5 MeV to ±4.5 % at 6–8 MeV (fig. A06). The
team's latitude polynomials for the Th and K products bracket ours: a smaller
asymmetry in high1, a larger one in high2. Our method gives the flip-symmetric
average by construction. Applying the correction:
- the north–south gradient between periods disappears (fig. A07);
- per-pixel agreement of high2 with high1 improves from 6–10σ (SD of the residual
  over the combined error) to 1.3–1.8σ in the K, Th, O and 7–8.5 MeV windows
  (fig. A08).

The remaining excess is about 0.6 % per pixel, the size of the day-to-day scatter of
the GCR monitor. Below 1 MeV the periods still disagree at 4.5σ.

*Reproducing Level 1.* We bin our RDR into the Level-1 pixels and compare one window
at a time. The two products differ by one scale factor per period: 0.954 (high1),
0.954 (high2) and 0.858 (low). Within a period the factor does not depend on energy
between 0.3 and 8.5 MeV, apart from the overflow spill of §Phase 0.

With that factor applied, our K, Th and O window rates reproduce Level 1 within
statistics in both high periods:

| Window | high1 residual SD (σ) | high2 residual SD (σ) |
|---|---|---|
| K | 1.28 | 0.78 |
| Th | 1.01 | 0.59 |
| O | 0.64 | 0.41 |

The products share most of their counts, so an SD below 1 is expected (fig. A05).

The low period agrees only to 1.5–2.0σ. Level 1 holds 3 % (high) and 9 % (low) more
records than the RDR, and our bad-data selection cannot be matched to the team's
without their record list. No per-record factor tried closes the gap: dead time
raised to the powers −1, 1 and 2, and a second height correction.

The Level-1 Th/K product is the spectra product's window times a 6th-order polynomial
in sin(lat), to 0.13–0.38 % (high) and 0.75 % (low). This polynomial is the team's
orientation correction. Its north–south asymmetry reverses with the flip.
### 3.2 Forward model: GCR cascade, orbit transport, BGO with anticoincidence
### 3.3 Regolith temperature from Diviner
### 3.4 Composition emulator
### 3.5 Th and K by peak analysis

Implementation: `wara.planetary.lp_lines` (phase B). The route is Lawrence et al.
(2000), changed in two places.

**1. A line fit replaces the window.** Lawrence et al. (2000) sum every count in
2.5–2.7 MeV and call the pixel with the fewest 0 ppm (their assumption 2). Here each line
is a Gaussian on a polynomial continuum, fitted in every pixel.

- **Th:** 2.614 MeV (208Tl). Fit over 2.40–2.95 MeV with a straight continuum and the
  2.754 MeV line free.
- **K:** 1.461 MeV (40K). Fit over 1.25–1.95 MeV with a quadratic continuum and the Mg
  1.369 and Si 1.779 inelastic lines free.

The other lines of the Th and U chains (228Ac 1.459/1.588/1.630; 214Bi 1.120–1.847,
2.204, 2.448) are not free parameters. They are part of a per-ppm Th template, with U
at Th/3.7.

The line shape is measured once per region on the **contrast spectrum**: the
pixel-weighted mean of the 5 % of pixels with the highest 2.5–2.7 MeV rate, minus that of
the lowest 50 % (`contrast`, `fit_shape`). The shape is one energy offset and one
resolution (FWHM = r·√E). With the shape fixed, each abundance is linear in the counts.
Every element is then one row of 512 weights (`abundance_rows`). The K row has the
Th-chain contribution folded in as `−β·(Th row)`, where β is the K row applied to the
Th template.

`project_pixels` applies the rows to every orientation-corrected 32-s record. It
averages per pixel and takes the error from the record-to-record spread, which keeps
the channel-to-channel covariance.

**2. A modelled sensitivity replaces the empirical constant.** Photopeak counts per
32 s per ppm = 32 s × Φ × A_pk. Th gives 8.37 and K gives 0.0189 per ppm.

- **Φ, the uncollided line flux at 100 km per ppm.** Lawrence et al. (2000), eq. A5:
  Φ = q/(2μ)·[1 − √(1 − (R/(R+h))²)].
  - q = (N_A/M)·10⁻⁶·(isotopic fraction)·(ln 2/T½)·I, from wara's
    `Natural_radiation.csv`, with 208Tl lines times 0.3594.
  - μ = NIST mass attenuation for a representative soil: 0.0388 cm²/g at 2.614 MeV and
    0.0521 at 1.461 MeV.
  - The density cancels. With their own constants the function returns their 0.0124
    exactly (a test). With ours it gives 0.0126 for Th.
- **A_pk, the BGO photopeak area for an isotropic flux.** From mcstudio's MCNP model of
  the instrument, run without energy broadening: 20.79 cm² at 2.6145 MeV and 27.00 at
  1.4608 MeV (`analysis/lunar/phaseB_bgo_response.py`, 2×10⁶ histories, table
  `BGO_PHOTOPEAK`).
### 3.6 Neutron-derived Sm+Gd, H, mean atomic mass
### 3.7 Full spectral unmixing
### 3.8 Low-altitude deconvolution with LOLA terrain
### 3.9 Fusion: Kaguya GRS, M3, LP magnetometer

## 4. Results

## 5. Validation

## 6. Discussion

## 7. References

- Lawrence, D. J., et al. (2004), Gamma-ray measurements from Lunar Prospector: Time series
  data, *J. Geophys. Res.*, 109, E07S05, doi:10.1029/2003JE002206. The RDR's reduction:
  dead time, gain, GCR, solid angle (eq. 6), data sets and gaps (Tables 4–5), and the
  latitude correction (sec. 3.3.5). Local copy: `docs/Planetary Nuclear Spectroscopy/Lunar
  prospector/`.

- Lawrence, D. J., et al. (2000), Thorium abundances on the lunar surface, *J. Geophys.
  Res.*, 105(E8), 20307–20331, doi:10.1029/1999JE001177. The window method, eq. 1–4, and
  the flux per ppm (appendix A, eq. A5).
- Gillis, J. J., B. L. Jolliff and R. L. Korotev (2004), Lunar surface geochemistry:
  Global concentrations of Th, K, and FeO as derived from Lunar Prospector and
  Clementine data, *Geochim. Cosmochim. Acta*, 68, 3791–3805,
  doi:10.1016/j.gca.2004.03.024. Landing-site soil averages (table 1).
- Prettyman, T. H., et al. (2006), Elemental composition of the lunar surface: Analysis
  of gamma ray spectroscopy data from Lunar Prospector, *J. Geophys. Res.*, 111, E12007,
  doi:10.1029/2005JE002656. The Level-5 maps; collided and uncollided gamma rays (sec.
  3).
- Hubbell, J. H., and S. M. Seltzer, X-ray mass attenuation coefficients (NIST Standard
  Reference Database 126), physics.nist.gov/PhysRefData/XrayMassCoef: μ/ρ for O, Na,
  Mg, Al, Si, K, Ca, Ti and Fe at 1.00, 1.25, 1.50, 2.00 and 3.00 MeV.

## Log

### 2026-12-13 — Planning

- Surveyed what existed. wara read the LP-GRS Level-3 RDR, the LP-NS time series, the
  Prettyman et al. (2006) Level-5 abundances and LOLA at 4 ppd. mcstudio modelled the chain
  from galactic cosmic rays through the regolith to orbit and into the four LP sensors, all
  in MCNP 6.2 with ENDF/B-VII.1. Against flight data, that model got epithermal rates within
  3–6 %, thermal within ~10 % and fast rates 1.9× high. One composition at 2×10⁵ cosmic
  rays took about 9 min on 32 cores.
- Identified the archives:
  - the PDS Geosciences LP "reduced/special" products: 0.5° Th, FeO and H; 2° Sm, Ti and K;
    5° oxides; neutron maps; fast-neutron spectra;
  - the LP Level-1 CDF count-rate maps;
  - the DARTS Kaguya GRS nuclide maps (K, Th, U, Ca), line-intensity maps (10 elements,
    no background correction) and summed spectra;
  - the LP magnetometer surface-field maps (`LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0`, 37 km,
    0.25°).
- Decisions:
  - M3 data is used as measured, with no synthetic Psyche-band camera.
  - Diviner provides regolith temperature.
  - The LP magnetometer stands in for Psyche's fluxgate gradiometer (Weiss et al. 2023).
  - Heavy data goes on the D: or F: drive, whichever has more free space.
  - Dependencies are optional extras.
  - wara owns `LunarMap`.

### 2026-12-13 — Phase 0: data in hand, one map type, first looks

**What was built.** Everything below lives in `wara.planetary` (branch `lunar-maps`).

- Tests: `tests/test_planetary_lunarmap.py` and `tests/test_planetary_lunar_readers.py`,
  22 tests, offline, each run on a small synthetic file written in its archive's real
  format.
- Example: `examples/planetary/example_lunar_maps.py`. Docs page: `docs/lunar_maps.md`.
- Figure scripts: `analysis/lunar/phase0_figures.py`, `phase0_m3.py` and `phase0_3d.py`.
  Their output goes to `docs/lunar-maps/figures/phase0/`.

The components:

- *`LunarMap`* (`lunarmap.py`) is one type for both regular rasters and LP's equal-area pixel
  tables.
  - It stores longitude −180…180 E and rasters south-up. Each map carries sigma, its
    footprint (km), the source URL and the citation.
  - Point lookup uses per-latitude-band pixel indices.
  - `to_raster` gives an area-weighted block mean for integer factors, and centre sampling
    otherwise. `to_pixels` averages over a grid 8× finer.
  - `smoothed(fwhm_km)` is a Gaussian of fixed ground width. It widens as 1/cos(lat) in
    longitude and is applied as a normalised convolution, so NaNs do not spread.
  - `compare` returns an area-weighted linear fit, r and the rms difference.
  - Exact spherical cell areas sum to 4πR² (tested).
- *Data root* (`datadir.py`). If `$WARA_LUNAR_DATA` is set, it is used. Otherwise the root
  is whichever of `data-path.txt`'s entries, `D:/Data-LBL` and `F:/Data-LBL` has the most
  free space. On this machine that is F: (880 GB free, no D:).
- *Readers*:
  - `lp_special.py`: the 24 reduced products. IDL overflow fields (`*****`) are read as
    NaN, and Rn/Po's 0…360 longitudes are wrapped.
  - `lp_level1.py`: the CDF binned spectra and the team's Th/K/neutron rates. The spectra
    are 1790 pixels × 512 channels, accepted and rejected, each with σ. Needs `cdflib`,
    which is optional.
  - `pds3.py`: a generic PDS3 label and image reader.
  - `kaguya.py`: the DARTS GRS maps.
  - `lp_mag.py`: the LP MAG 37-km map and the LP+Kaguya 30-km map.
  - `diviner.py`: builds the GCP tables into a tbol cube of 96 local times × 360 × 720.
    Local-time gaps of 3 h or less are filled periodically; longer gaps stay NaN.
  - `m3.py`: ODE REST search, strip download, a memory-mapped ENVI BIL reader, and point and
    grid extraction from the LOC backplane.
  - `lola.lola_map(ppd, lat, lon)`: windows any LOLA resolution through a memory map.
- *Views*:
  - `mapplot.py`: `plot_map` in equirectangular, Mollweide and both polar projections.
    The LOLA hillshade is drawn on its own grid, and `hillshade` takes a per-row cell
    width because cells narrow as cos(lat). Also `gallery` and `scatter_compare`.
  - `render3d.py` (PyVista, optional): globes on LOLA relief with vertical exaggeration
    and one sun light, crustal-field arrows in local east/north/up, and regional terrain
    blocks. Renders are off screen.
- Packaging: optional extras `wara[lunar]` (cdflib) and `wara[3d]` (pyvista).
  `import wara.planetary` loads neither.

**Findings.**

1. *The LP special products read cleanly* (figs. 01–08).
   - Neutron rates: thermal 285–822, epithermal 531–616 and fast 376–500 counts/32 s.
   - Th is 0.32–12.9 ppm and FeO 2.6–26.6 wt% at 0.5°.
   - Ti at 5° and 2° is clipped at zero over the highlands.
   - Sm needs zeros treated as missing (634 pixels). Its minimum, −4 ppm, is noise.
   - H contains negative values.
   - At 0.5°, Th follows the Procellarum KREEP Terrane and FeO follows the maria, as
     published (fig. 04).
2. *Kaguya's offset sign.* The nuclide labels say `true = stored × scale − offset`, and the
   data agree. With `+` the highland Th floor would sit at 1.9 ppm, which is impossible;
   with `−` it is ≈0 (fig. 12).
3. *LP and Kaguya disagree in gain, not in pattern* (figs. 13–14). The fit is
   Kaguya = a·LP + b, on LP's own 2° pixels:

   | Element | a | b | r |
   |---|---|---|---|
   | Th | 0.699 | −0.46 ppm | 0.970 |
   | K | 0.644 | +325 ppm | 0.912 |
   | U (5°) | 0.514 | +0.23 ppm | 0.928 |

   With LP 0.5° Th averaged onto the same pixels, Th gives a = 0.687 and r = 0.967. Kaguya
   is about 30 % low at the KREEP end, and either calibration could be the cause. Testing
   this is a direct target for phase G, which cross-calibrates both instruments through
   our own forward model.
4. *LP-GRS Level 1 can be reproduced from its own spectra* (figs. 40–42). We summed the
   binned accepted spectra over channels whose centre lies in [lo, hi). The medians of our
   sum divided by the team's rate are:

   | Window | high1 | high2 | low |
   |---|---|---|---|
   | Th 2.4–2.8 MeV | 1.022 | 1.000 | 1.001 |
   | K 1.3–1.5 MeV | 0.953 | 0.931 | 0.936 |

   The scatter falls on two branches: the team's latitude polynomial, applied after
   binning. Changing the channel-edge convention does not close the K gap. Weighting
   channels by overlap brings K to 0.95–0.97 but pushes Th to 1.02–1.05.
   **Open item for phase 1.2:** reproduce the team's K rate exactly, which needs both the
   window edges and the latitude correction.

   In the terrane spectra (fig. 42), the 2.61 MeV Th peak stands out only in Procellarum,
   and K 1.46 MeV is strongest there. O 6.13, C 4.44, Fe 7.6 and the 511 keV line appear in
   all three terranes. Fig. 42 is now drawn from despiked spectra.

   *Single-channel "lines" in Level 1 (fig. 43).* The first version of fig. 42 showed sharp
   features in the highland spectrum at 7.04 and 7.79 MeV, and one at 2.65 MeV in the
   rejected spectrum. Each was 1–2 channels wide. No gamma-ray line can look like that:
   BGO's resolution spreads a 7 MeV line over ~15 channels (≈ 250 keV).

   All three come from one Level-1 pixel, #850 (5°S, 157.5°E), which holds 226 spectra.
   - The CDF attributes say the archive's second column is "[mean, std deviation]": the
     spread of the 32-s spectra in the bin, not the error of their mean. For a clean
     channel, σ/√mean is 0.8–1.3 (Poisson plus gain drift).
   - In the spiked channels it is 60–140. That is what one 32-s spectrum carrying ≈ X
     counts in 1–2 channels would produce, since σ ≈ X/√n. Here X ≈ 4,300 counts at
     7.04 MeV, ≈ 19,700 at 7.79 MeV and ≈ 11,600 in the rejected spectrum at 2.65 MeV.
     A whole real spectrum totals ≈ 6,000.
   - The RDR holds 225 records inside this pixel's bounds in the high1 period, and all are
     clean: no high-energy channel exceeds its median by more than 5σ. The corrupt
     contribution is therefore in the Level-1 binning, not in the archived measurements.
     Level 1 generally holds more spectra per pixel than the RDR, so it evidently included
     records that the later RDR processing dropped.

   `Level1Spectra.spike_mask()` flags channels with σ/√mean > 20 in runs of at most
   3 channels, ignoring channels below 0.3 MeV. `despiked()` interpolates across them.
   Flagged channels in the accepted spectra: 23 in 15 pixels (high1), 7 in 3 (high2), and
   403 in 210 (low).

   Consequences for the code:
   - `window_rate` now returns the error of the mean (spread/√n).
   - `read_level1_rates` now does the same for the team's rates, using the archive's
     `Nspectra`, and keeps the spread in `meta["spread"]`.
   - Th: the team's spread is 16.6 counts/32 s; the error of its mean is 1.0.

   Counted only over trusted channels (next item), the narrow spikes in the accepted
   spectra number 15 in 7 pixels (high1), 7 in 3 (high2) and 64 in 24 (low).

   *The low-altitude "7–9 MeV excess" is the overflow bin spilling into its neighbours
   (fig. 44).* Level-1 low spectra showed σ/√mean > 8 in 15,776 channels at 7–9 MeV,
   spread over every pixel. The investigation went as follows.
   - *The measurements are clean.* We tabulated all 1,252,234 RDR records: housekeeping
     plus window sums on the Level-1 energy scale, cached by `analysis/lunar/rdr_table.py`.
     The 490,476 low-period records have a 7–9 MeV rate of 131 ± 13.6 counts/32 s
     (Poisson: 11.5). No record lies more than 8σ out. The high1 numbers are the same
     (134 ± 14.1).
   - *The excess is in the Level-1 product, and it is additive.* We binned the RDR records
     onto the Level-1 pixels and took Level 1 / RDR per window:

     | Period | 0.3–1, K, Th, O windows | 7–9 MeV | 8–9 MeV |
     |---|---|---|---|
     | high1, high2 | 0.95 | 0.95 | 0.95 |
     | low | 0.85–0.86 | 1.81 | 3.39 |

     The flat 0.95 is the high periods' normalisation, ≈ 1 − deadtime. In the low period
     the low-energy windows sit at a lower 0.86, which is unexplained and logged below.
     A gain error would distort every peak, so it cannot produce this pattern. Counts were
     added, and they rise toward the top of the range.
   - *It is confined to the top 0.5 MeV.* Matched to the high1 shape on 1–6 MeV, the low
     spectrum is 1.06–1.09× up to 8.5 MeV, then 2.5× at 8.8 MeV and 11× at 9.0 MeV. The
     spread is normal (σ/√mean 0.74) up to 8.6 MeV; 97 % of the flagged channels lie
     above it.
   - *The counts are conserved.* The overflow channel (511: every event above ~9.1 MeV)
     holds 185 counts/32 s in the low period, where the high1 shape predicts 389. The
     channels from 8.6 to 9.09 MeV hold 221 where 29 are expected. That is 203 missing
     and 192 extra.
   - *It is instrumental.* The excess is the same at every latitude (124–131 counts per
     band) and does not track the lunar surface.

   *Interpretation.* The Level-1 processing gain-matches every 32-s spectrum onto a common
   energy scale. It appears to have treated the overflow bin, which really integrates
   everything above 9.1 MeV, as an ordinary 18-keV channel and rebinned it with the rest.
   Wherever a spectrum's gain correction maps the bin's edges below 9.1 MeV, its large
   content lands on the channels underneath. The gain varies from spectrum to spectrum, so
   where it lands varies too. That accounts for the 10× spread, and for the ragged shape
   across the 25 channels.

   Why the low period is affected much more strongly than high1 is open. A different gain
   state after the high-voltage changes the SIS lists is a candidate. The high periods show
   the same thing on a small scale in the three channels just below the bin (9.05–9.09 MeV,
   ≈ 4× the continuum).

   *Remedy.* `Level1Spectra.trusted()` excludes E ≥ 8.6 MeV in the low period and
   E ≥ 9.05 MeV in the high periods (`TRUSTED_EMAX`). Fe 7.63 MeV and its escape peaks
   are unaffected. Our own spectra, rebuilt from the RDR in phase 1.1, must keep the
   overflow channel out of any gain rebinning.

   **Open item:** the low period's 0.86 against the high periods' 0.95 Level-1/RDR
   normalisation, below 6.4 MeV.

   *The RDR's "Rejected Spectrum" is a copy of the accepted one.* While tabulating, we
   found that the two groups hold byte-identical data in 1,250,513 of the 1,252,234
   records (99.86 %): all of 509 days. The other three days, 6 Oct, 19 Nov and 19 Dec
   1998, are not genuine either. Their rejected totals are 0.95–1.00 of the accepted, where
   a real anticoincidence-rejected spectrum holds ~18 %. Those dates coincide with
   operational changes (the spin flip, and the start of the low-altitude phase).

   The defect is in the PDS4 files themselves. Their labels put the groups correctly at
   bytes 1 and 2049, and the original PDS3 format description (`lp_grns_summary.txt`)
   specifies distinct `acc[512]` and `rej[512]` arrays. Nothing in the archive documents
   the duplication: no errata, and none in the instrument and reduction papers (Feldman
   et al. 2004; Lawrence et al. 2004; Prettyman et al. 2006), which use the accepted
   spectrum for science.

   **The instrument's rejected channel worked.** The Level-1 binned rejected spectra are
   physically sensible in all three periods. They carry 18–21 % of the accepted counts
   below 9 MeV, with a rejected/accepted ratio of:
   - 0.41–0.54 at 511 keV, where annihilation photons escape into the shield;
   - 0.14 at 1–2 MeV;
   - 0.21 at 4 MeV;
   - 0.27–0.30 at 8 MeV, where charged-particle and escape events dominate.

   The loss is therefore in the time-series archive, not in the measurement.

   `read_grs_day` sets `LPGrsDay.rejected_valid` by count ratio (`rejected_is_real`:
   median rejected/accepted below 0.5), so all 512 days read as invalid.
   **Consequence:** anticoincidence spectra are available only binned, from Level 1, unless
   the original PDS3 RDR volumes still carry the real arrays. Asking the PDS Geosciences
   Node is worthwhile, and so is reporting the defect. This limits any per-record
   anticoincidence background model in phase 1; a per-pixel one from Level 1 remains
   possible.
5. *The magnetometer layer.* In the LP-only 37-km map, |B| equals √(E² + N² + R²) to within
   10⁻⁴ nT. It covers only 30 % of the Moon: bins with no value and no samples are stored as
   0, and are now read as NaN (figs. 20–24). The Hood et al. (2021) LP+Kaguya 30-km map
   covers 98.9 % of 65°S–65°N (figs. 25–26), so it is the fusion layer. It still has a few
   all-zero meridional gaps near 90°W and 0°, at 30–65°N. Its strongest anomalies are:
   - the northern rim of South Pole–Aitken;
   - Reiner Gamma, which exceeds 8 nT at 30 km (6.3–6.5 nT in the LP-only 37-km map);
   - Mare Ingenii, at 6.2 nT.
6. *M3 over Reiner Gamma* (figs. 30–32 and 3D). Strip M3G20090113T183344 is 304 × 11713
   pixels with 85 bands from 461 to 2976 nm, and crosses the swirl at 7.5°N. Compared with
   the surrounding mare, the swirl (fig. 31):
   - is about twice as bright at 750 nm: the median spectrum of the brightest 3 % reads
     ≈0.077, against ≈0.040 for the darkest 30 %;
   - has a deeper 1-µm band, with the continuum (750–1500 nm) minimum at 0.85 against
     0.91;
   - has a shallower red slope beyond 1.5 µm.

   That is the signature of less space weathering. The 950/750 ratio (fig. 30) outlines
   both the swirl and fresh craters. The crustal-field maximum (>8 nT at 30 km) is centred
   on the swirl's bright core (fig. 32). This is our first multi-sensor view of magnetic
   shielding of the regolith, and a natural pilot region for the fusion work.

**3D figures** (`figures/phase0/3d/`):

- `th_nearside_relief`, `feo_nearside_relief` and `th_spa_relief`: LP 0.5° layers on
  LOLA 16 ppd relief ×12, lit by a single sun.
- `th_lp_globe` and `th_kaguya_globe`: the two Th maps on one colour scale.
- `field_spa_arrows` and `field_reiner_gamma_arrows`: |B| at 30 km, with scaled arrows
  where the field exceeds 2 nT.
- `reiner_terrain_feo` and `reiner_terrain_field`: regional blocks. At this scale the 0.5°
  FeO is visibly too coarse.
- `reiner_m3_field_3d`: the M3 750-nm strip draped on LOLA ×10, with a translucent |B|
  sheet above it.

LOLA 64 ppd (530.8 MB) arrived during the entry. Its mean over the Reiner Gamma window,
−1.775 km, matches the 4-ppd mean to 1 m.

**LP-GRS RDR, full mission.** The whole mission arrived in 36.8 min: 512 days, 1024 files,
5.17 GB, manifest `lp_grs_rdr`. It holds 1,252,234 32-s spectra (fig. 70).

- The mapping orbit sat at 100 ± 20 km and oscillated with latitude.
- The descent began on 19 December 1998 (day 353).
- The low-altitude phase ran at 15–60 km, mostly 20–45 km, until the end of July 1999
  (day 574). The spacecraft impacted on 31 July.
- Every 1° cell holds 10–28 spectra. There are bands of lower density near 170°W, 15°E and
  105°E, and pile-ups at the polar turnarounds.

One thing to know about the RDR: `LPGrsDay.time_doy` counts days from 1998 continuously
(1999-001 is day 366); it is not a per-year day of year. The wara docstring now says so.

**Diviner GCP** (figs. 60–62; 3D `diviner_max_nearside`, `diviner_max_south_pole`).
- The 18 bands, 2.81 GB, took 74 min to download, manifest `diviner`. They make a tbol cube
  of 96 local-time bins (0.25 h) × 360 × 720 at 0.5°, spanning 19–439 K.
- Raw local-time coverage is 58 % at the equator and over 90 % poleward of 80°. Every
  remaining gap is ≤ 3 h, so periodic interpolation completes all 259,200 pixels and the
  diurnal mean is not biased by missing night or day bins. The residual error is
  interpolation across sunrise, where T jumps by ~150 K within an hour.
- Diurnal mean: 198 K median, from 40 K in polar cold traps to 231 K.
- Maximum: equatorial noon ≈ 390–395 K, and 439 K at the hottest pixel.
- Night minimum: ≈ 95 K at low latitude, ≈ 85 K at 60°N.
- Physical checks pass:
  - noon maxima fall off with latitude as expected;
  - fresh craters stand out in the night-minimum map, where rocky ejecta (Tycho,
    110–125 K) stays warm;
  - Reiner Gamma's diurnal curve is indistinguishable from mare.
- **Caveat for the ice fusion (plan §2.3, Use 2):** the GCP averages each local-time bin
  over all seasons. Near the poles its "maximum" is therefore a lower bound on the annual
  maximum, which is what decides ice stability. The cold-trap and ice-stability maps must
  come from Diviner's polar products (Paige et al. 2010; Williams et al. 2017), not from
  this cube. For Use 1, regolith temperature at the neutrons' depth, the diurnal mean
  from the GCP is the right starting point before the Hayne et al. (2017) depth
  correction.

All Phase-0 downloads are complete.

### 2026-12-13 — Plan change: two uses of the Diviner temperature

Added to plan §2.3, phase D.
1. *Thermal-capture corrections.* The regolith temperature sets the thermal-neutron
   Maxwellian. MCNP is run with `tmp` and Doppler-broadened cross sections at each
   pixel's Diviner temperature, and the emulator carries temperature as an axis. This
   matters most for the non-1/v absorbers ¹⁵⁷Gd and ¹⁴⁹Sm, and so for the Sm + Gd
   inversion and the capture lines.
2. *Fusion with the neutron spectrometer for H.* From Diviner we make three maps:
   annual-maximum temperature, ice-stability depth, and the cold-trap area fraction per NS
   footprint.
   - *Test:* do the epithermal deficits concentrate where ice is stable?
   - *Prior:* in the H inversion and the deconvolution, excess H goes to the ice-stable
     sub-pixel area.

   Both uses take the same temperature, so they stay consistent.

### 2026-12-13 — Reproducibility

Every Phase-0 figure comes from a standalone script in `analysis/lunar/`. They run in order
through `reproduce.py`, which also holds the figure → command index; that index is
mirrored in `analysis/lunar/README.md`.

A clean rebuild from the archives on disk took 6.5 min, 3.2 of them for the RDR record
table.
- The 34 matplotlib figures came back pixel-identical.
- The 12 PyVista renders differ by a mean of 2×10⁻⁶ to 6×10⁻⁵ of full scale. That is
  GPU rasterisation, not data.

### 2026-12-13 — Phase 0 close-out

**Done.**
- *Library (wara).* `data_root()` and `LunarMap`, with 2D projections and PyVista 3D.
  Readers that download on first use, for:
  - the LP reduced and special products, the fast-neutron spectra and Level 1;
  - the full LP-GRS RDR (512 days, 1.25 M spectra);
  - the Kaguya GRS nuclide and line maps;
  - LP MAG and the Hood (2021) crustal field;
  - LOLA 4–128 ppd, Diviner GCP and M3 L2 strips.

  Tests, an example and RTD docs are all in. wara master is `e8ead7f`, plus a QtWebEngine
  fix (`c8ae407`): the Planetary tab is blank under PyQt5 with plotly ≥ 6.
- *Data.* 9 SHA-256 manifests in `provenance/`. The heavy sets are on F: (RDR 5.2 GB,
  Diviner 2.8 GB, LOLA 64 ppd 0.5 GB, one M3 strip).
- *Figures.* 46, every one rebuilt by `analysis/lunar/reproduce.py`.
- *Findings that shape phase A.* Each is in the Phase 0 entry above:
  1. the Level-1 spike contributions (`spike_mask`);
  2. the overflow spill above 8.6 MeV in the low-altitude Level 1 (`trusted`);
  3. the PDS4 RDR rejected spectrum, a copy of the accepted one on every day;
  4. the LP-to-Kaguya Th gain of 0.70 and the sign of Kaguya's offset.

**Carried forward**, each to the phase that first needs it:

| Item | Needed by | Why it waits |
|---|---|---|
| Level-1/RDR normalisation, 0.86 low against 0.95 high; K window 5–7 % low | A (1.1) | It *is* the reduction check |
| Diviner H-parameter map; polar annual-maximum temperature and ice-stability depth (Paige 2010, Williams 2017, Siegler 2016) | D (2.3) | The GCP averages seasons, so it cannot give the annual maximum |
| LOLA polar-stereographic DEMs | F, and the polar 3D views | Removes the pole convergence of the lon/lat mesh |
| Kaguya GRS summed spectra (4 periods) | G (2.4) | Joint inversion only |
| M3 tiles beyond Reiner Gamma | H (2.5) | Chosen once phase E fixes the study regions |
| LROC WAC mosaic as 3D texture | Obj. 3 | Display only |
| Apollo/Luna/Chang'e-5 soil table as data | E (validation) | Literature tables are in `docs/` |
| Papers in plan §2 not yet in `docs/` (Lawrence 2003/2007, Elphic 2000, Kobayashi 2010, Hood 2001, Paige 2010, Hayne 2017 …) | as cited | Open-access copies first |
| Ask the PDS Geosciences Node about the rejected spectra in the original PDS3 RDR, and report the defect | C (1.2, veto model) | A per-pixel model from Level 1 works meanwhile |

Phase A starts from here: reduce the RDR ourselves and check the result against Level 1.

### 2026-12-13 — Phase A: our own reduction of the RDR

What was built:
- **wara `lp_mission`:** the mission cache, `LPGrsMission`, `PixelTable` (the Level-1
  5° table, or a regular one), `group_sum`, the period boundaries, the energy scale,
  and `track_colour`.
- **wara `lp_reduce`:** the checks (`daily_lines`, `daily_windows`, `compare_level1`),
  the geometry (`moon_solid_angle`, `height_factor`), and the orientation fit and
  correction (`fit_orientation`, `reduce_pixels`).
- **wara Planetary tab:** the orbit path can now be coloured by time, altitude, GCR
  monitor or dead time.
- **render3d:** `orbit_polydata` for orbits in 3D.
- **Tests, docs and example:** 13 new tests and 2 GUI tests; RTD section "The whole
  LP-GRS mission"; `example_lp_reduction.py`.
- **mcstudio:** `analysis/lunar/build_mission.py` and `phaseA_figures.py` (figs A01–A08,
  3D tracks), indexed in `reproduce.py`.

Method and numbers are in §3.1. The findings, in the order they change the project:

1. **The RDR has no orientation correction, despite its label.** The spin flip
   reverses a ±3–5 % north–south asymmetry in every window, and the same asymmetry
   is in the Level-1 spectra product. Only the Level-1 Th/K product corrects it, with
   its sin(lat) polynomial.

   We measure the response from the flip itself, with no composition assumption, and
   correcting it brings high1 and high2 from 6–10σ apart to 1.3–1.8σ per pixel
   (figs A06–A08). This is the step our reduction adds. Every map that combines the
   periods, the team's included, depends on it.
2. **Level 1 and the RDR differ by one normalisation per period:** 0.954 / 0.954 /
   0.858. Within the high periods they otherwise agree within statistics in Th, K and
   O (fig. A05). The absolute scale is a convention our MCNP calibration will replace.
   The 10 % extra step in low is the team's V003 normalisation, not physics. The
   RDR's own low/high levels agree to 1–3 % at 6–8 MeV.
3. **After the RDR's altitude correction, low/high still depends on energy.** At the
   equator, flip-averaged, the RDR's low/high ratio is:
   - 0.88–0.90 at 1–3.5 MeV;
   - 0.97–0.98 at 6–8.5 MeV;
   - 1.12–1.15 at 0.3–0.6 MeV (fig. A04).

   A perfect correction would leave the ratio at 1 at every energy. The correction is
   the paper's eq. 6 (§3.1, item 4): it takes the rate above the cruise spectrum to
   scale with the Moon's solid angle. The residual therefore measures where that model
   fails. Candidates for phase C:
   - the cruise spectrum is not the free-space limit of the orbital background. It was
     taken in January 1998, near solar minimum, before activation of the spacecraft
     built up; the paper notes it shows different peaks from the orbital spectra;
   - albedo neutrons from the Moon make gamma rays in the spacecraft, including the
     boron of the shield. This background grows with Ω but is missing from the cruise
     spectrum; it is the likely reason the ratio exceeds 1 below 0.6 MeV;
   - the detector's efficiency depends on incidence angle. At 30 km more of the lunar
     flux arrives at grazing angles, so the lunar signal is not exactly ∝ Ω, and the
     error varies with energy.

   *Withdrawn:* an earlier version of this entry assumed the RDR scaled everything by
   Ω(100)/Ω(h), with no background term. On that basis it gave a "non-lunar share of
   the 100-km rate" (~46 % at 1–2.6 MeV, 7 % at 7.8 MeV). The paper shows that
   assumption is wrong, so those numbers do not stand.

   **Consequence (unchanged):** high and low data are not combined until phase C
   models this residual.
4. **Low-altitude Th is relatively higher over the PKT** (fig. A07, low/high1). The
   difference is +5–10 % in Th-rich pixels, from the smaller footprint (45 against
   150 km) and the residual of item 3. This is what phase F's deconvolution
   is for.
5. **The day-to-day level.** The all-latitude total swings ±5 % with the 27.3-day
   sidereal month: the Moon turns under the polar orbit, so each day samples other
   terranes (fig. A03). It is not a GCR residual; the polar monitor is flat.

**Acceptance (plan 1.1).** Our 5° binned spectra and Th/K windows reproduce Level 1
within statistics in high1 and high2. The low period reaches 1.5–2σ, limited by record
selection.

**Open, carried to the next phases:**
- the even part of the orientation response (phase C: the instrument model can
  predict it);
- the energy-dependent altitude behaviour and the sub-0.6 MeV component (phase C);
- the 0.6 % per-pixel systematic floor;
- the first-fortnight Th centroid offset.

**3D:** one day's orbits are drawn over the LP Th map at three times their altitude.
`tracks_high_gcr` is coloured by the GCR monitor and shows its modulation along each
orbit. `tracks_low_altitude` is coloured by altitude and shows the eccentric 30-km
orbit.

### 2026-12-13 — Phase A checked against Lawrence et al. (2004)

The RDR paper (Lawrence et al. 2004), unavailable during phase A, was added to the
bibliography and read. Against the phase A findings:

- **Confirmed: no orientation correction in the RDR.** The paper's latitude correction
  was applied only to the energy-band Th and Fe subset (sec. 3.3.5). Its physical
  cause, the thick part of the shield facing north in high1, gives the sign our fit
  finds.
- **Confirmed: gain, GCR and record selection.**
  - The 6.13 MeV line sits at channel 344.44, against the paper's reference of 344.54.
  - The RDR holds no FLIP, LEONID or moderate-proton-event records.
  - Our period cuts fall inside the paper's gaps; its day numbers are our t + 1.
- **Corrected: the altitude interpretation.** The RDR's solid-angle correction already
  includes a background term, the cruise spectrum (eq. 6). The energy-dependent
  low/high ratio stands as a measurement. The "non-lunar share" numbers derived from
  it assumed no background term and are withdrawn (§3.1 item 4, Phase A item 3, fig.
  A04 redrawn without that panel, plan phase C revised).
- **New note: energy scale.** The paper's scale (0.0026 + 0.0178·ch) and the PDS label's
  (0.013962 + 0.0177947·ch) differ by about 11 keV. Neither places every line, which
  points to BGO non-linearity. The windows are unaffected.
- **Fixed:** the wara docs had the orientation sign backwards ("north reads high"). In
  high1 the north reads low.
- **Still open: record counts.** HIGH1 and LOW in the paper (623,896 and 518,978) exceed
  the RDR's (602,028 and 490,993) by 3.5 % and 5.4 %. Level 1 has 622,237 in high1,
  close to the paper's data-set total, so Level 1 may keep records the RDR drops.
  This bears on the low-period mismatch with Level 1.

### 2026-12-13 — Project moved from mcstudio to wara

All the work so far (phases 0 and A) is data reduction and analysis on wara alone; no
script imports mcstudio and no MCNP has run. The scripts, these notes, the plan and the
provenance manifests therefore moved from mcstudio to wara, at the same relative paths.
Their history up to the move is in mcstudio (commits e066ee1 and b53f4a1). MCNP work from
phase C on (the forward model) belongs in mcstudio and will be referenced from here.

- Figures are no longer tracked: they total 56 MB against wara's 45 MB history.
  `reproduce.py` rebuilds every one.
- The bibliography (`docs/Planetary Nuclear Spectroscopy/`, ~0.8 GB of papers) moved too
  and stays untracked.
- The scripts were brought up to wara's lint rules. Network retries now catch `OSError`
  only, and the figure index holds tuples. The figure sections touched were re-run and
  reproduce their outputs.

### 2026-12-13 — Phase B: Th and K by line analysis

What was built:
- **wara `lp_lines`:**
  - the sensitivity chain: `surface_line_flux`, `mass_attenuation`, `Emitter` with
    `THORIUM`, `URANIUM` and `POTASSIUM`, `photopeak_area`;
  - the line fit: `LineShape`, `LineRegion`, `emitter_template`, `fit_shape`,
    `fit_region`, `contrast`, `abundance_rows`;
  - `line_abundances`, which runs the whole chain.
- **wara `lp_reduce.project_pixels`:** per-pixel means of linear functionals, with
  record-spread errors.
- **Tests, docs and example:** 10 tests, 1.5 s in all; RTD section "Th and K from the
  spectra"; `examples/planetary/example_lp_line_abundances.py`.
- **Scripts:** `phaseB_bgo_response.py` (MCNP through mcstudio, ~90 s; 46 decks and
  outputs on `<data_root>/mcnp/phaseB`), `phaseB_model_spectra.py` (MCNP model spectra
  of Th, U and K, ~8 min, on `<data_root>/mcnp/phaseB/spectra`) and `phaseB_figures.py`
  (B01–B15), indexed in `reproduce.py`.

All numbers are for the high-altitude periods (high1 + high2, orientation-corrected) on
the team's 2° equal-area pixels (11 306). The comparison maps are on the same pixels:

- Lawrence et al. (2000), PDS special product `thoriumhigh`;
- Prettyman et al. (2002), special product `potassium2d`;
- Prettyman et al. (2006), Level 5;
- Kaguya GRS.

**1. The window method is reproduced first.** On Lawrence's pixels our 2.5–2.7 MeV rate
runs 122.3–205.7 counts/32 s. They give 115–194; the ratio 0.94–0.95 is the
Level-1/RDR scale of phase A. With their 6.9 counts/ppm and the minimum pixel at 0, the
fit is ours = 1.070 × theirs, r = 0.992, with a 0.28 ppm rms difference against a 0.20
ppm statistical error. The 1.070 is that same count scale (1/0.954 = 1.048) and 2 %
more.

**2. The BGO response (fig. B01).** MCNP gives a photopeak area of 20.8 cm² at 2.614 MeV
for an isotropic flux. A deposit of any size is 44.3 cm². With the model's resolution,
0.0854·√E, the window holds 18.7 cm², against Lawrence's a·ε = 54 × 0.322 = 17.4 cm²
(+7.7 %). The whole difference is the resolution. With the FWHM measured from the data in
item 3, 0.1025·√E (σ = 70.4 keV at 2.6145 MeV), the 2.5–2.7 MeV window spans −1.62σ to
+1.22σ of the peak and keeps 83.6 % of it: 20.79 × 0.836 = 17.38 cm², against
Lawrence's 17.39. His ε = 0.322 is therefore the photopeak fraction that survives the
window. MCNP and his 54 cm² agree on the area that sees full-energy photons, as long as
the source is isotropic. Our line fit integrates the whole Gaussian, so our
sensitivities use the photopeak areas: 20.79 cm² (Th) and 27.00 cm² (K). Lawrence (2000)
gives no K counterpart, because his K came from other work.

**3. Measure the line shape on the contrast spectrum, not on the mission sum (figs. B02,
B03).** On the mission sum, which is mostly highland, the Th peak is a few % of the
continuum. There the fitted offset wanders from −20 to +66 keV and the FWHM from 155
to 400 keV as the region changes. On the contrast spectrum the shape is stable:
- Th: offset −3.5 keV, FWHM 166 keV.
- K: +0.5 keV, FWHM 124 keV.
- Both follow one resolution curve, FWHM = 0.1025·√E. mcstudio's model has 0.0854, which
  is 17 % too sharp; this goes to plan 1.2.
- Phase A had K, Th and Fe reading 15–40 keV low. On the contrast spectrum the Th and K
  lines sit within 4 keV of their energies, so that reading should be checked against
  this. It may be the same continuum pull.

**4. Precision: scatter at the statistical level (figs. B04–B06).** The median
record-spread error per 2° pixel is 0.34 ppm Th and 192 ppm K. The scatter of ours
about a straight line in each PDS map is statistical: the residual/σ sd is 0.95
(Prettyman Th), 1.02 (Lawrence Th) and 0.87 (Prettyman K). That error is 20 % above the
per-channel estimate (0.28), because the RDR's channels are correlated.

The region scan (B03) covers nine choices of region, continuum order and free lines:
- the scale stays 0.73–0.80;
- the error ranges from 0.24 to 0.75 ppm;
- a quadratic continuum on the narrow region costs ×2.5 in error.

The default (2.40–2.95 MeV, linear, 2.754 free) has 0.28 ppm and χ²/ν = 1.4 on the
contrast spectrum.

**5. Accuracy: the scale fails the plan's test, and the published scale is the outlier
(figs. B06, B07, B09).**

Our K here is after the instrument's own 172 ppm is taken off (item 9).

| Comparison | Th | K |
|---|---|---|
| ours / Prettyman 2006 | 0.747·x + 0.15, r 0.977 | 0.671·x + 182, r 0.955 |
| ours / Lawrence 2000 (Th), Prettyman 2002 (K) | 0.786·x − 0.39, r 0.975 | 0.752·x + 185, r 0.958 |
| Kaguya / ours | 0.859·x − 0.07, r 0.962 | 0.808·x + 202, r 0.899 |
| Kaguya / LP PDS (phase 0) | 0.699·x − 0.46, r 0.970 | 0.644·x + 325, r 0.912 |
| Prettyman 2006 / Lawrence 2000 | 1.039·x − 0.69 | |

The plan's test was a slope of 1 ± 0.05 against the PDS maps. Both elements read 0.75
times the PDS scale. The fit region, the continuum order and the line shape do not move
this (item 4), and it is common to two lines 1.2 MeV apart.

Kaguya's Ge spectrometer was calibrated independently of LP. It puts the PDS maps at 0.70
and ours at 0.86, with the zero right (−0.07 ppm). Kaguya's K intercept is 325 ppm against
the PDS map and 202 ppm against ours. Against ours it is positive, so Kaguya's K map
appears to carry an offset of its own. So the modelled sensitivity sits between the published LP scale and Kaguya's,
much nearer Kaguya's.

What the contrast spectrum shows about the window (corrected by item 8, which models
the scattered photons in MCNP):
- Lawrence's window holds the photopeak and a Th-correlated continuum under it. Item 8
  shows this continuum is **not** Th's own radiation scattered in the regolith: MCNP puts
  only 4 % of the window's Th counts there. It is a flat background, 0.84 counts/channel
  at 2.6 MeV in the contrast spectrum, still 0.39 counts/channel above 2.9 MeV where
  nothing radioactive emits. It is a difference between the Th-rich and Th-poor terrains
  that is not radioactivity.
- The window counts it as Th.
- That the window agrees with our model (7.27 against 7.22 counts/ppm in the contrast
  spectrum) is a coincidence of these two effects, not a confirmation.

Prettyman et al. (2006) model collided gamma rays and agree with Lawrence (1.04×). Their
Th zero sits 0.69 ppm below Lawrence's. Our zero agrees with Prettyman's (+0.15),
which shows that the minimum-pixel assumption is off by about 0.5 ppm, as Lawrence et al.
(2000) themselves allowed.

The landing-site soils (fig. B07; Gillis et al. 2004, table 1) do not decide the scale
at 2° from 100 km:

| Site | Soil Th | Ours | Lawrence | Prettyman | Soil K | Ours | Prettyman 2006 |
|---|---|---|---|---|---|---|---|
| Apollo 11 | 1.94 | 0.57 ± 0.40 | 2.33 | 1.49 | 1120 | 857 ± 219 | 1132 |
| Apollo 12 | 5.8 | 5.94 ± 0.39 | 8.23 | 7.80 | 2000 | 2113 ± 220 | 3194 |
| Apollo 14 | 12.7 | 9.02 ± 0.39 | 11.04 | 10.74 | 4500 | 3186 ± 229 | 4041 |
| Apollo 16 | 2.2 | 2.56 ± 0.37 | 2.59 | 2.45 | 980 | 1137 ± 222 | 904 |

- Ours matches the soils within 1σ at Apollo 12 and 16 (Th) and at Apollo 11, 12 and 16
  (K, with the instrumental K removed).
- Every map is low at Apollo 14, a small Th high blurred by the 150 km footprint.

The test that decides the scale is the low-altitude data with the footprint deconvolved
(plan 3.8).

**6. The remaining factor 0.86 against Kaguya: candidates, for plan 1.2.**
- The isotropic source. The Moon fills the nadir cone of half-angle 71°, and the crystal
  turns with the spin; Lawrence's equatorial 54 cm² against the isotropic mean projected
  area of 62 cm² is −13 %.
- Material between crystal and Moon: the boom and bus.
- Random vetoes by the anticoincidence shield.
- The RDR's own normalisations (GCR to 16 Jan 1998; the Level-1/RDR 0.954).

Item 3's resolution (0.1025 against 0.0854) does not touch the photopeak area.

**7. Systematics left in the maps.**
- **Residual against Prettyman, by latitude band (fig. B04, bottom right):** −0.11 ppm
  Th at 10–30°N, +0.18 at 30–50°S and +0.13 north of 70°N. K follows the same pattern
  (−7 %, +6 %, +23 %). This is the even part of the orientation response, which the spin
  flip cannot measure (phase A), or a difference between Prettyman's latitude correction
  and our odd-only correction. It is ≤ 0.5σ per pixel at 2°.
- **K carried a constant from the instrument's own 40K.** It is now measured
  (172 ppm) and subtracted (item 9). The +350 ppm first read here was the intercept
  against Prettyman's map, and it mixed in that map's different scale.

**8. Model spectra from MCNP, against the data (figs. B10–B13).**
`analysis/lunar/phaseB_model_spectra.py` runs mcstudio's whole chain for one emitter at a
time in the LUNAR_SOIL matrix (Th 1 ppm, U 1 ppm, K 1000 ppm; 2×10⁷ photons through a
Moon-sized sphere; 8 min). The steps:
1. the photon leakage, by energy and cosine;
2. the closed-form flux at 100 km;
3. the BGO in its well at FWHM 0.1025·√E.

The detector is run twice per emitter: with the whole flux, and with only the bins that
hold a decay line.
- **The chain checks out (B10).** The disc-integrated flux matches MCNP's own tally on
  the 100 km shell to 4 figures. The 2.6145 MeV bin holds 0.01269 photons/cm²/s per ppm
  against the analytic 0.01258 (Lawrence eq. A5 with NIST μ, +0.9 %). Every line with
  NIST coverage (1–3 MeV) agrees as well.
- **mcstudio's line table was completed for this.** The first run showed that
  `mcstudio.sources.DECAY_LINES` left out lines that the 1–3 MeV comparison needs:
  - ²¹⁴Bi at 1.155, 1.281, 1.401, 1.661 and 2.118 MeV;
  - ²²⁸Ac at 0.965 and 1.630 MeV;
  - several more below 0.9 MeV.

  It now holds every Th- and U-series line above 0.2 MeV with a yield of 1 % or more:
  26 for Th, 25 for U. The numbers here are from the rerun. Adding the lines raised Th's
  flux at orbit by 18 % (0.108 → 0.128 photons/cm²/s per ppm), all of it below 1 MeV,
  and closed the gap at the 0.58 MeV peak in B12. The Th window moved by MCNP noise only.
- **The soil scatters most photons, but not into the Th window (B11).** Photons
  scattered in the regolith make 55 % of Th's counts, 62 % of U's and 68 % of K's,
  almost all of them below 1 MeV. In the 2.5–2.7 MeV window Th makes 7.25 counts/32 s
  per ppm, 3.5 % of them scattered. With U at Th/3.7 the window holds 7.34 counts/ppm,
  against Lawrence's 6.9.
- **The contrast spectrum against the model (B12):**
  - ΔTh from our map is 5.43 ppm and from Prettyman's 7.21.
  - The whole MCNP template fitted to the data at 2.3–3.0 MeV on a linear background
    gives ΔTh = 5.54 ppm (5.73 over 1.8–3.4 MeV), plus a background of 0.84
    counts/channel at 2.6 MeV.
  - The data's window difference is 50.3 counts. It is 40.7 counts of Th and U (5.54 ×
    7.34) and 9.6 counts of that background.
  - Read as Lawrence reads it, 50.3/6.9 = 7.28 ppm: the published ΔTh.
  - In the contrast spectrum, the published ΔTh is therefore 6.9/7.34 (sensitivity,
    −6 %) times 40.7/50.3 (background counted as Th, −19 %) away from the model's.
  - Item 9 tests what this background is. It is iron and titanium, and it accounts for
    part of the gap to Lawrence's window. It does not explain the gap to Prettyman's
    unmixing.
- **Below 1.8 MeV the data exceed both models (B12)** by 1–10 counts/channel at 0.6–1.4
  MeV, with the lines complete. The likely source is the same non-radioactive terrain
  difference: the Th-rich pixels are Procellarum mare and KREEP, with more Fe and Ti,
  and so different cosmic-ray lines and continuum.
- **Most of what is measured is not radioactivity (B13).** Natural radioactivity is 25 %
  of the 2.5–2.7 MeV window in the Th-rich group and 3 % in the Th-poor group. Over
  0.45–9 MeV it is 13 % and 2 %. The rest is cosmic-ray lines and continuum, and the
  spacecraft.
- **Caveats.** The MCNP detector has no anticoincidence veto, so its continuum is an
  upper bound, which strengthens the conclusion. The isotropic source and the missing
  spacecraft (item 6) are still open, so ΔTh = 5.54 inherits the 0.86 against Kaguya.

**9. The two checks on phase B: the background is iron, and the instrument's K is 172
ppm (figs. B14, B15).**

*The background under the Th line (B14).* Above the Th line (2.85–3.4 MeV) no
radioactivity emits. Across the 11,280 pixels the mean rate there correlates with our Th
at r = 0.59 and with Prettyman's FeO at r = 0.79. Fitted on both together, the
regression gives:
- FeO: 2.8 counts/32 s/channel per unit weight fraction;
- Th: 0.009 counts/32 s/channel per ppm, against 0.075 when Th is fitted alone.

Adding TiO₂ and latitude lowers the rms further, from 0.103 to 0.091.

The same regression, done channel by channel with Th, K (ours), FeO, TiO₂ (Prettyman),
latitude and latitude², gives each quantity's spectral signature (B14, top):
- **Th.** Its signature has the template's 2.614 MeV peak at 0.92 of the template's
  height per ppm of ours, and is zero above 2.85 MeV (−0.003 counts/channel/ppm). Between
  1.0 and 1.8 MeV it lies above the template, by up to 0.3 counts/channel. Th and K
  are collinear in the KREEP terrains, so the per-channel split between them is only
  approximate there.
- **FeO.** Its signature is a continuum over the whole range, with the Fe capture
  doublet at 7.63 MeV and the inelastic line at 0.847 MeV. This is what cosmic rays make
  in Fe-rich ground: lines, and their Compton continua.
- **The window contrast.** The Th-rich minus Th-poor window difference (50.3 counts)
  decomposes as:

  | Term | Counts | Change between the groups |
  |---|---|---|
  | Th | 36.8 | |
  | K (collinear with Th) | 5.8 | |
  | FeO | 4.7 | 11.9 wt % |
  | TiO₂ | 0.7 | 2.9 wt % |
  | latitude terms | 0.9 | +19° against −16° mean latitude |
  | sum | 48.9 | |

  About 6 counts, 12 %, is iron, titanium and latitude: a true non-radioactive
  background that the window counts as Th.

*Which maps does it bias?* Our Th against each published map, as the geometric mean of
the two least-squares slopes, inside FeO classes and over the whole Moon (B14, bottom
right):

| | FeO < 8 % | 8–14 % | > 14 % | whole Moon |
|---|---|---|---|---|
| ours / Lawrence 2000 | 0.90 | 0.88 | 0.91 | 0.81 |
| ours / Prettyman 2006 | 0.86 | 0.76 | 0.78 | 0.76 |

- **Lawrence's map:** within one FeO class it reads 0.88–0.91 of ours. Across the Moon
  it reads 0.81, because the window adds the iron background in proportion to FeO, and
  FeO correlates with Th (Procellarum). The rest, about 0.90, is close to the
  sensitivity ratio 6.9/7.34 = 0.94.
- **Prettyman's map:** its scale is the same inside and across classes. His unmixing
  models Fe, so his 0.76 is a sensitivity difference, not this background. Of the
  published scale, that difference is what is left to explain, and it is where Kaguya
  sides with us (item 5).

*The instrument's own K (B15).*
- **The soil line.** Lunar K and Th lie on one line from the feldspathic meteorites to
  KREEP. The Apollo 11, 12, 14 and 16 soils and the FLM (`SOIL_TH_K`) give K = 231 +
  333·Th.
- **Our map's line.** Fitted on pixels, K on our noisy Th flattens the slope and lifts
  the intercept (regression dilution). Grouped instead into 40 quantiles of Prettyman's
  Th, whose noise is independent of ours, our map gives K = 403 + 348·Th for Th < 4 ppm.
  The slope agrees with the soils' to 4 %, so our K and Th scales agree with each other.
- **The offset.** The intercept is higher by **172 ppm**. It varies with the choices
  made: 159–178 for fit ranges Th < 3, 4 and 5, and 150 when the groups are taken by
  Lawrence's Th without record weights (the example script). Read it as
  165 ± 15 ppm. The excess shows no trend with Th; the groups scatter about it by
  ~60 ppm, which reads as geological K/Th spread.
- **Correction.** `lp_lines.instrumental_k` measures the offset. The figures subtract
  it from every K map (B05–B07, B09, B13).
- Prettyman et al. (2006) anchored their K zero on the FLM the same way.

Phase B is therefore not closed against the plan's test as written. The precision and
the method pass. The scale is a finding that needs the BGO model of plan 1.2 (non-isotropic
source, spacecraft, veto) before any empirical rescaling.


### 2026-12-13 — Phase C, steps 1–2: the veto, the phototubes, and the response by direction

**1. The veto.** mcstudio's `GammaSpectrometer` now models the anticoincidence the
instrument has. With `veto` set, MCNP runs the crystal and the BC454 shield as one
pulse-height tally (`FT8 PHL` over two `F6:e` regions, `mode p e`, electrons cut at
50 keV). An event that leaves more than 55 keV in the plastic is rejected. Two MCNP
limits shape the deck:
- `F6:p` alone scores the expected deposit per collision and has no photopeak, so
  electrons are transported;
- MCNP refuses `GEB` on a `PHL` tally, so `read_detector` broadens with wara's
  resolution model instead.

The Lunar Prospector GRS now flies Prettyman et al. (2006, app. C)'s values:
- FWHM 0.103√E (`GRS_GEB`);
- a 55 keV threshold (`GRS_VETO`).

The archive's spectra are the accepted ones. For the 2.614 MeV line at 1 photon/cm²/s,
isotropic:
- accepted 34.2 cm², rejected 10.9 cm²;
- photopeak 21.0 cm², all but 0.35 cm² of it accepted.

The isotropic photopeak area drops from 20.79 to 20.45 cm² with the veto.

**2. The response by direction (fig. C01).** `detector_deck(..., direction=μ)` replaces
the isotropic source by a parallel beam from the direction at cosine μ to the GRS
axis. The axis is +z, pointing out of the well's open end, which is the crystal's
phototube end. `phaseC_angular_response.py` runs the Th and K lines at 21 cosines,
plus an isotropic run each:
- **Isotropic check.** Averaged over direction, the beams give back the isotropic run:
  19.87 against 20.02 cm² (Th) and 26.01 against 26.36 cm² (K).
- **Range.** The Th photopeak runs from 21.3 cm² side-on down to 10.0 cm² through the
  thick bottom, the closed end.

**3. The phototubes, from the pre-flight calibration (C01, right).** Feldman et al.
(2004) figs. 9–10 give 22Na and 60Co accepted spectra at three angles from the
normal to the axis: −90°, 0° and +90°. +90° is the end that faced the south pole
before the flip, which is the closed end (consistent with Lawrence et al. 2004,
sec. 3.3.5). The 22Na 1.275 and 60Co 1.333 MeV photopeak heights, read off the figures
relative to side-on:

| End-on / side-on | measured | Prettyman's MCNPX (same figs.) | ours, bare | ours, tubes |
|---|---|---|---|---|
| open end, 1.27 / 1.33 MeV | 0.77 / 0.79 | 0.76 / 0.75 | 0.99 | 0.78 |
| closed end, 1.27 / 1.33 MeV | 0.37 / 0.35 | 0.39 / 0.40 | 0.51 | 0.36 |

The absolute scale of those figures is not usable. Their table 3 gives the incident
rates, and the area those rates imply is 0.73 cm² for 137Cs against 2.92 cm² for the
other three sources.

The bare crystal-in-shield has no phototubes, and Feldman's fig. 1 shows one at each
end. Each assembly is now a 7.6 × 15 cm cylinder of smeared glass and metal
(`PHOTOTUBE`), whose areal density is the one free number. The fit:
- one trial run (4.4 and 6.1 g/cm²) gives the effective μ/ρ: 0.058 and 0.056 cm²/g,
  as Compton scattering at 1.3 MeV should;
- the solution is **4.11 g/cm²** (crystal's tube) and **6.16 g/cm²** (shield's), about
  190 g and 280 g;
- run back through MCNP, it gives 0.777 and 0.359 against 0.778 and 0.359.

These are mcstudio's `GRS_TUBES`. Prettyman's team set theirs from a tomographic scan
of the flight spare's tube assembly; ours rests on the calibration they published.
Side-on, nothing changes. The isotropic Th photopeak falls 2 %, to 20.02 cm².

**4. What latitude does to the line sensitivity (fig. C02).** LP's GRS axis is
parallel to the spin axis, and the spin makes the response axisymmetric, so the
direction to nadir is all that matters. Nadir sits at cosine −sin(lat) to the open end
in high1. The unscattered line radiance is uniform over the disc (half-angle 71° at
100 km). `planetary.disc_average` weights the beam response over the disc, and is
checked against the exact cap average of a linear response. For the photopeak, with
the tubes:

| Latitude | Th, high1 / isotropic | Th, flip-averaged | K, high1 | K, flip-averaged |
|---|---|---|---|---|
| 0° | 1.016 | 1.016 | 1.016 | 1.016 |
| 45°N | 0.930 | 0.977 | 0.908 | 0.967 |
| 75°N | 0.908 | 0.967 | 0.882 | 0.956 |
| 75°S | 1.029 | 0.967 | 1.037 | 0.956 |

- **The odd part** at 75° is −6.3 % (Th) and −8 % (K) in high1, which is the sign
  phase A measured. Phase A, however, measured **0.968**, for the whole band (A06).
  The Th band (2.1–3.2 MeV) and the K band (1.35–1.7 MeV) are 2–4 % K + Th + U by
  our phase B model. The rest is cosmic-ray continuum and the spacecraft's own counts,
  so the flip measured *their* response, not the line's. The comparison in C02 is
  therefore not a test. The test is the cosmic-ray run (step 3), which should predict
  the band's ±3 %.
- **Consequence for the lines.** Phase A corrected the line windows with the band's
  response. In each period that leaves about half the line's own odd response
  uncorrected. It cancels in a map that sums high1 and high2 equally, but not in the
  low-altitude phase, which flew after the flip only.
- **The even part,** which the flip cannot see and phase A set to zero, is
  equator-to-pole **+1.6 % to −3.3 % for Th** and +1.6 % to −4.4 % for K. An
  isotropic-calibrated map therefore reads Th about 5 % low at 75° against the
  equator. The published maps carry this trend too, unless their correction took it
  out. Feldman et al. (2004, sec. 4.1) say the team's reduction used the full
  energy–angle response. The team's own Th/K latitude polynomial is about 2 % at the
  poles (phase A).

Scripts: `phaseC_angular_response.py` (MCNP, ~45 min, reuses outputs) and
`phaseC_figures.py` (C01–C02). Steps 3–6 remain: the cosmic-ray background and the
spacecraft, basis spectra by FT TAG, the instrument in 3D, and the phase B sensitivity
redone with this response.

### 2026-12-13 — Phase C, step 3: the whole lunar field, and what the spin flip measured

**1. The field with its directions.** `phaseC_gcr_field.py` runs MCNP in three parts.
- **Cascade.** Cosmic rays at LP's modulation go into the farside highlands (3.5 % Fe;
  the ground under ±75° is highland), 2×10⁵ primaries. The K, Th and U of the same
  ground are run as well, 2×10⁶ photons.
- **Photon beams.** The GRS (veto and fitted tubes) takes beams in 9 photon groups
  (0.3–10 MeV) × 11 directions. Each beam has the field's own spectrum within its
  group.
- **Neutron beams.** The same 11 directions, in 8 groups from 1 eV to 1 GeV, plus a
  thermal group run separately as an estimate.

mcstudio folds these with three new library calls:
- `orbit_rings` turns each surface cosine bin into a ring of sky about nadir, at its
  own radiance;
- `direction_weights` spreads a ring over the beam grid for a given nadir angle;
- `field_spectrum` sums the result into counts per channel.

Two findings come straight out of the field:
- **The cosmic-ray photons are limb-brightened above 1 MeV** (C03, left). The radiance
  at the limb is 1.5× nadir at 1–2.6 MeV and 2.3× at 4.5–10 MeV. Below 1 MeV they are
  limb-darkened (0.8×). The line model of steps 1–2 assumed uniform radiance; the
  continuum does not have it.
- **The Moon's photons are 35–60 % of the accepted counts** at the equator above
  0.6 MeV (C03, right): 35 % at 1–2 MeV, rising to 60 % at 5–8.5 MeV. The rest is the
  spacecraft, the instrument's own cosmic-ray interactions and activation. Below
  0.6 MeV the model exceeds the data, because the flight BGO's 500 keV threshold
  (Prettyman et al. 2006) is not modelled, so those bands are not compared.

**2. The neutrons in the instrument, and the veto on them.** In `mode n p e` MCNP
deposits a recoil proton's or a capture alpha's energy as neutron heating, not as
electrons, so a veto on `F16:e` alone misses them. The real shield sees them: they are
prompt, and the capture alpha is what Feldman et al. (2004) use to tag neutrons.
mcstudio now adds the shield's `F26:n`, converted to light by DE/DF, to the veto region
of a neutron-source deck (`_neutron_veto`):
- recoil protons: Cecil et al. (1979) light, 0.12 MeVee/MeV at 1 MeV and 0.51 at 20 MeV;
- 10B(n,α): 4 %, i.e. 93 keVee of 2.31 MeV.

With it, fast neutrons side-on fall from 14.7 to 0.12 accepted counts/s per n/cm²/s
(3–8 MeV); all of the change is recoils in the plastic. **Through the open end 4.0
remain**, because a neutron entering there reaches the BGO without crossing plastic.
Through the closed end, 0.02. Neutron heating in F6 is the expected deposit along the
track, not sampled event by event, which is an approximation to the veto. The
neutron-induced photons are only ~1 % of the counts above 0.6 MeV. Their open/closed
contrast of ~100×, however, makes them count in the asymmetry. That contrast rests on
the crystal-end phototube model (smeared, no hydrogen).

Thermal neutrons below 1 eV mostly make 478 keV (boron in the tube's glass, which
nothing vetoes), and above 2.4 MeV they add under 1 count/32 s. They do not change any
compared band.

**3. The test: the spin-flip asymmetry from first principles (C04).** At each latitude
the model gives the lunar counts L in high1 and in high2. The counts that do not flip,
B, are the observed band rate minus the lunar model, with no fit. The prediction is
½ ln[(L₁ + B)/(L₂ + B)], against phase A's measured odd part. At 75°N, high1:

| Band (MeV) | measured | lunar photons | + lunar neutrons | photons alone, undiluted |
|---|---|---|---|---|
| 0.6–0.8 | −4.40 % | −4.26 % | −5.23 % | −10.7 % |
| 0.8–1.05 | −4.62 | −3.95 | −5.11 | −9.3 |
| 1.05–1.35 | −3.71 | −2.94 | −3.61 | −8.3 |
| 1.35–1.7 | −3.28 | −2.49 | −3.09 | −7.3 |
| 2.1–2.6 | −3.10 | −2.18 | −2.82 | −5.8 |
| 2.6–3.2 | −3.39 | −2.21 | −2.90 | −5.2 |
| 4.0–5.0 | −4.15 | −2.40 | −3.09 | −4.4 |
| 5.0–6.0 | −4.68 | −2.54 | −3.11 | −4.3 |
| 7.0–8.5 | −4.58 | −2.08 | −2.52 | −3.5 |

- **0.6–4 MeV.** With the neutrons the prediction is within 0.1–0.8 points of the
  measurement, with nothing fitted to the flight data. The only fitted numbers are the
  tubes, fitted to the ground calibration. The spin flip's ~3–4 % is therefore
  understood: a direction response of 5–10 % on the lunar half of the counts, diluted
  by the half that does not flip.
- **Above 4 MeV.** The prediction falls 1.0–2.1 points short. At 5–8.5 MeV the measured
  asymmetry exceeds even the undiluted lunar photons (−4.6 against −3.5 to −4.3 %), so
  something non-lunar must flip there too. Two candidates are left:
  - Direct cosmic rays, which the Moon shadows over 34 % of the sky. The sign argument
    is against them: at 75°N in high1 the open end faces open sky, which would raise
    the northern counts.
  - A larger neutron-induced share through the open end than the smeared tube allows,
    for example the BGO's own phototube and light guide.

**4. What it changes.** The response that corrects the line windows is the lines' own,
twice the band's (steps 1–2), and the band's is now reproduced up to 4 MeV, which
validates the direction model that predicts it. The lunar fraction (35–60 %) and its
complement are what step 4's basis spectra must carry: the background under the lines
is about half the counts and does not flip.

Scripts: `phaseC_gcr_field.py` (MCNP: one cascade, 198 beam runs, ~2 h, reuses
outputs) and `phaseC_figures.py` (C03–C04). Not yet done from plan step 3: the
spacecraft's mass, which shadows the side-on directions and so affects the even part,
and a direct cosmic-ray run on the instrument.

### 2026-12-13 — Phase C, step 3: cosmic rays striking the GRS directly

**Method.** `mcstudio.planetary.cosmic_ray_deck` sends cosmic rays at LP's modulation
into the GRS model (veto and tubes), protons and alphas together with the full cascade,
4.73 /cm²/s over 4π. Both pulse-height regions count the energy that charged particles
deposit, `F6:e,h,d,t,s,a,/`, not electrons alone: a proton through the plastic must veto,
and one through the crystal is a pulse far above 9 MeV. The shield also counts neutron
heating as light, as in step 3. There are 5×10⁵ primaries per direction at the same 11
cosines, plus a whole-sky run (`phaseC_gcr_direct.py`). The rate at nadir cosine c is
F[⟨R⟩_sky − f·⟨R⟩_disc(c)], where f = 0.338 is the share of the sky the Moon blocks
at 100 km.

**Result (C05).** The veto leaves almost nothing.
- The whole sky gives 0.024 cm² of accepted counts in 0.6–8.5 MeV per unit 4π flux:
  4.5 counts/32 s, against about 5000 measured.
- That is 0.04 % (0.6–1.35 MeV), 0.08 % (1.35–4 MeV) and 0.13 % (4–8.5 MeV) of the
  equatorial counts, each ± about half itself. These runs have a few accepted counts per
  band and direction, so the numbers are a bound, not a shape.
- Moving the odd part by the 1.5 points still missing above 4 MeV needs a component of
  at least 1.5 % of the counts, even if it flipped completely, which is ten times this.
- In C04 the direct term moves the prediction by under 0.1 point, and toward less
  asymmetry. That is the sign the step 3 entry argued: at 75°N in high1 the open end
  faces open sky.

**Where that leaves the gap.** None of the four direct sources can supply the 1–2
points missing above 4 MeV:
- the Moon's photons;
- its neutrons in the instrument, including the thermal estimate;
- cosmic rays on the instrument.

What remains is the half of the counts this model treats as not flipping: the
spacecraft's own emission and the instrument's activation. Activation integrates over
days and cannot follow latitude within an orbit. The spacecraft can:
- the Moon shadows cosmic rays on the spacecraft, and its neutrons and photons strike
  the spacecraft, both from nadir;
- if the bus's mass is not symmetric about the spin plane (propellant tanks, engine, the
  boom's mounting height), that background flips with the spin axis.

Half the counts flipping by 2–4 % would close the gap. That is the spacecraft-mass item
of plan step 3, and it needs the bus geometry.

### 2026-12-14 — Phase C, step 4: per-producer basis spectra

**Method.** `phaseC_basis.py` has three MCNP parts.
- **Tagged cascade.** The step 3 cascade is rerun (farside highlands, LP's
  modulation, 2×10⁵ primaries) with a second photon-leakage tally under `FT TAG 4`
  (mcstudio `surface_deck(tagged=True)`, `leakage_tags`, `read_tagged_leakage`).
  - The bins: each element's neutron capture (MT 102), then everything else it made;
    then the photons electrons made (bremsstrahlung, annihilation, K x-rays); then
    "everything else".
  - Mode 4, not 3. Under mode 3 a Compton scatter re-tags a photon to the nuclide it
    scattered off, so an iron line's down-scattered continuum would land in oxygen's
    bin.
  - The bins re-sum to the untagged leakage to 10⁻⁶, and "everything else" is empty.
- **Decay.** K, Th and U decay, one run each.
- **A fine response for the GRS.** Mono-energetic beams on 25 energies (0.3–10 MeV,
  16 % steps) × the 11 directions of step 3, 5×10⁵ photons each, accepted and
  unbroadened.
  - Between grid energies, `planetary.stretched_response` stretches each neighbour's
    deposit spectrum onto the photon's energy and blends the two in ln E.
  - Tested against direct runs at five line energies (0.847, 1.461, 2.614, 6.129 and
    7.631 MeV) end-on and side-on: the accepted total is within 0.8 %, and the
    full-energy peak within 2.6 % (C06).

The bases are folded through the orbit rings as in step 3, each leakage bin at its
own energy, and broadened. Their sum agrees with step 3's nine-group fold to
0.0–3.8 % in every band above 0.45 MeV, so steps 3 and 4 tell one story.

**Who makes the photons (C07).** Of the photons leaving the surface above 0.1 MeV:
- 45 % are bremsstrahlung and 19 % annihilation radiation, made by electrons. These
  are mostly the electromagnetic showers of π⁰-decay photons, plus the pairs that
  energetic line photons make.
- The line producers by band:
  - 6–7 MeV: O makes 47 %, through 16O(n,n′) at 6.13 and 7.12 MeV;
  - 1–6 MeV: Si and Al together make 25–30 %;
  - 7–9 MeV: Fe capture makes 10 %.
- The electrons' continuum is about half of every band above 1 MeV. It carries the
  composition only through the shower physics, not through a line.

**The accepted spectrum (C08).** The Moon's photons are 35–40 % of the measured
counts at 1–3 MeV, 50–60 % at 3–7 MeV and 65 % at the Fe capture peak. The rest is
not from the ground; step 3 showed that it does not flip and is not cosmic rays on
the GRS itself.

**What the line windows hold (C09), at the equator, as % of measured counts:**

| | K 1.25–1.95 | Th 2.40–2.95 | O 5.85–6.40 | Ti 6.55–6.95 | Fe 7.30–7.95 |
|---|---|---|---|---|---|
| the line's own producer | K decay 0.6 | Th decay 1.9 | O 24.2 | Ti 0.5 | Fe capture 8.3 |
| other elements' lines and continua | 20 | 23 | 18 | 24 | 20 |
| electron continuum | 14.3 | 17.8 | 19.6 | 26.6 | 32.4 |
| not from the ground | 64 | 57 | 42 | 38 | 39 |

Over farside highland ground (0.74 ppm Th and 340 ppm K in this model), the Th window is 98 % other
things. Any Th abundance therefore rests on modelling those other things, which is
what phase B's background terms do empirically. Two further results:
- Ti's 6.76 MeV capture line is 0.5 % of its window in highlands, so a Ti map must
  come from the mare, not from this window.
- O at 6.13 MeV is the cleanest elemental signal in the spectrum: 24 % of its window,
  and its continuum below is mostly its own.

**What it gives the next steps.**
- **Step 6 (the phase B sensitivity).** The line responses are now on a fine energy
  grid with their directions.
- **Phase E (full unmixing).** It has per-producer bases computed with no fitting.
- **Open: ~40–65 % of the counts are not from the ground.** Spacecraft and instrument
  emission and activation need their own basis, the "free-amplitude component" of
  plan §1.2, or the spacecraft model that step 3 left open.

Scripts: `phaseC_basis.py` (MCNP: one tagged cascade, three decay runs, 290 mono
beams, about 25 min) and `phaseC_figures.py` (C06–C09).

### 2026-12-14 — Phase C, step 6: the phase B sensitivity with the full instrument

**Method.** Phase B's sensitivity used `BGO_PHOTOPEAK`, the bare crystal's
full-energy peak in an isotropic flux: 20.79 cm² at 2.6145 MeV and 27.00 at
1.4608 MeV. The model now has three things that table lacks:
- the BC-454 veto at 55 keV;
- the phototubes fitted to the ground calibration (4.11 and 6.16 g/cm²; steps 1–2);
- the direction of the flux. The uncollided line flux of eq. A5 arrives from the
  lunar disc with uniform radiance, and the disc's direction to the GRS axis follows
  latitude.

From the step 1–2 beams (21 directions per line), the photopeak area is averaged over
the disc at 100 km. Nadir is at cosine ∓sin λ to the axis, and the result is
averaged over the two spin orientations: the even part, which phase A's orientation
correction leaves in the data. The table is `GRS_LINE_AREA` in
`wara.planetary.lp_lines`.

`direction_factor` is that area divided by `BGO_PHOTOPEAK`:

| | Th 2.6145 MeV | K 1.4608 MeV |
|---|---|---|
| equator | 0.979 | 0.991 |
| 45° | 0.942 | 0.946 |
| poles | 0.933 | 0.937 |

Two parts contribute:
- **Veto and tubes, everywhere.** The isotropic area with them is 20.02 cm² for Th
  (0.963) and 26.36 for K (0.976).
- **The disc's direction, by latitude.** At the equator the disc is side-on, the
  GRS's most sensitive direction, which gives back 1.6 %. Toward the poles it sits
  over one end or the other, through the tubes.

`line_abundances(..., direction=True)` applies it per pixel (`with_direction`).
- **Th.** It divides by the Th factor.
- **K.** Its row is the 40K amplitude minus Th's chain lines in the K region, and the
  two parts change by different factors. So a third row (the 40K amplitude alone) is
  projected, and K = k_line/f_K − (k_line − k)/f_Th. A test recovers Th and K exactly
  from a synthetic spectrum built with the instrument's factors at 75°.

**Result (C10).** The abundances rise by 2 % at the equator and 7 % at the poles. On
the comparison maps (least squares, ours = k·theirs + c; the instrument's K
recomputed, 172 → 182 ppm):

| ours against | phase B (isotropic) | step 6 |
|---|---|---|
| Th, Prettyman 2006 | 0.747 | 0.775 |
| Th, Lawrence 2000 | 0.786 | 0.816 |
| Th, Kaguya | 1.076 | 1.118 |
| K, Prettyman 2006 | 0.671 | 0.691 |
| K, Kaguya | 1.002 | 1.034 |

As geometric-mean slopes, symmetric in which map carries the noise:
- Th: 0.764 → 0.794 against Prettyman, 1.118 → 1.162 against Kaguya;
- K: 0.702 → 0.726 against Prettyman, 1.114 → 1.151 against Kaguya.

**What it settles about the scale.**
- **The full instrument does not explain the 0.75.** It moves our scale 3 points
  toward the published one, out of 25. Phase B said the remaining gap waited on plan
  1.2's BGO model. That model is now built and calibrated on the ground lines, and
  the gap is still 0.78.
- **Kaguya was between us and the PDS; it is now below us.** Its Ge spectrometer was
  calibrated independently and reads 0.86–0.89× ours (geometric 1/1.16). Our
  sensitivity is therefore bracketed: the published LP scale is 22 % lower than ours,
  Kaguya's 14 % higher. The lunar-only basis of step 4 says why a line fit and a
  window disagree: under the Th line at the equator, 98 % of the counts are not Th.
- **Latitude.** Within 15° bands, our Th against Kaguya's falls toward the poles
  under the isotropic sensitivity, from 1.14 at the equator to 0.96 at 60–75°N. The
  direction-resolved sensitivity takes out about 0.07 of that, roughly half the
  trend. Polar bands hold little Th range, so their slopes carry the larger error.
  Kaguya's own latitude response (a Ge crystal on a three-axis-stabilised spacecraft)
  is not modelled here.

Scripts: `phaseC_figures.py` (C10, which reads phase B's maps and the step 1–2 table).
`GRS_LINE_AREA` comes from `phaseC_angular_response.py`'s table; `direction_factor`,
`with_direction` and `line_abundances(direction=True)` are in `lp_lines`, with the
example `example_lp_line_abundances.py` step 5.

**Phase C status.** Steps 1–4 and 6 are done. Step 5, the instrument in 3D, is left,
along with two open items:
- the non-lunar 40–65 % of the counts: the spacecraft and the instrument's
  activation;
- the >4 MeV part of the spin-flip asymmetry that the Moon does not give (step 3).

### 2026-12-14 — Phase C, step 5: the veto, history by history, in 3D

**Method.** An `FT8 PHL` tally says how many pulses the veto removed, not which
ones. The deposits that decide it, in the crystal and in the shield, are not event
columns in a PTRAC file. mcstudio gets them another way (`veto_track_decks`):
- **The same deck runs twice, with the same random numbers.**
  - The first run writes a `PTRAC COINC=COL` file: each history's crystal `F6` and
    shield `F16` score. `read_coincidence` reads it; times each cell's mass (2145 g
    of BGO, 1902 g of BC-454), those scores are MeV.
  - The second run writes the event tracks of every history that reached the
    crystal (`tally=6`).
- **Joining the two on the history number** gives every track its fate
  (`veto_fates`):
  - *accepted*: a crystal pulse with the shield at or below 55 keV;
  - *vetoed*: a crystal pulse with the shield above 55 keV;
  - *below threshold*;
  - *shield only*.
- **The check.** In all three cases the fates reproduce the `FT8 PHL` tally's
  accepted and rejected counts exactly:

  | Case (2×10⁴ photons each) | accepted | vetoed |
  |---|---|---|
  | 2.614 MeV side-on | 338 | 112 |
  | 2.614 MeV from the closed end | 159 | 88 |
  | 6.129 MeV side-on | 312 | 127 |

`phaseC_veto_tracks.py` runs the cases; `phaseC_figures.py` draws C11 and C12.

**What it shows.**
- **C11: the GRS in 3D**, with the fitted phototubes at both ends and 25 tracks of
  each fate.
  - Vetoed histories are photons that Compton-scatter in the BGO and carry the rest
    of their energy into the plastic.
  - From the closed end the beam must cross 11 cm of plastic and the shield's tube
    before reaching the crystal: about half as many crystal pulses as side-on.
- **C12: crystal against shield deposit.**
  - Full-energy events are never vetoed. A history that leaves all its energy in the
    crystal has none left for the shield.
  - The veto removes 50–90 % of the pulses below 1 MeV and 20–40 % near the Compton
    edge. That is the continuum it was built to suppress, and the reason the accepted
    spectrum's photopeak-to-continuum ratio is what Feldman et al. (2004, figs. 9–10)
    show.

**Not done from plan §1.2's 3D item.** The He-3 neutron spectrometer and the bus.
LP flew the GRS on its own 2.5 m boom, and the step 3 asymmetry test points at the
bus as the source of the non-lunar counts. A bus model therefore belongs with that
open item, not with this figure.

**Phase C closes here.** Steps 1–6 are done. Carried forward:
- the non-lunar 40–65 % of the counts (spacecraft, activation): a free-amplitude
  component in phase E, or a bus model;
- the 1–2 points of asymmetry above 4 MeV (step 3);
- the 0.78 scale against the PDS maps, with Kaguya at 0.86× ours (step 6).

### 2026-12-14 — Phase D: temperature at depth, ice, the composition emulator, the neutron inversion

Phase D prepares the unmixing (plan 1.3, 1.5, 2.3). The temperature the neutrons see
comes from Diviner. The composition dependence of every output comes from an MCNP
library, fitted as a smooth function of a few transport parameters. With that function,
the two neutron rates invert for Sm and H.

**Use 1: the temperature below the diurnal skin (D01).** Library code is in
`wara.planetary.diviner`: `kirchhoff`, `depth_temperature`, `subsurface_maps`.
- **Method.** The regolith's conductivity has a radiative term,
  k = k_c(1 + χ(T/350 K)³), with χ = 2.7 (Hayne et al. 2017). Below the skin the mean
  heat flux vanishes, so the lunation mean of the Kirchhoff transform
  F(T) = T + χT⁴/(4·350³) is conserved with depth. `depth_temperature` inverts the
  mean of F, by Newton, on each 0.5° bin's gap-filled Diviner GCP curve. No heat
  equation and no thermal-inertia map are needed.
- **Result.** Zonal means at depth, against the surface mean:

  | Where | Below the skin | Surface mean | Pumping |
  |---|---|---|---|
  | Equator | 259 K | 217 K | +41 K |
  | ±60° | 203 K | 181 K | +23 K |
  | 85°N | 115 K | 110 K | +5 K |
  | 85°S | 122 K | 116 K | +6 K |

- **A check by hand.** A toy equator, 390·cos(h)^¼ K by day with a 100 K floor and
  100 K at night, gives 218 → 261 K. That is the measured pair to 2 K.
- **Pixels.** The phase D inversion samples this map at the LP pixel centres: 136–262 K.

**Use 2: ice stability (D02, D03).**
- **Ice depth.** Below 110 K ice is stable for a billion years. `ice_depth` puts the
  table at skin·ln((T_max − T_deep)/(110 − T_deep)), with a 5 cm skin. It is zero where
  the surface maximum is below 110 K and NaN where T_deep ≥ 110 K. Counts of 0.5° bins:
  - stable at the surface: 537;
  - stable at depth: 9,224, of 259,200.
- **Cold fraction.** `cold_fraction` is the share of each 2° pixel's bins that are
  cold at the surface: at most 0.25 (north) and 0.5 (south).
- **Caveat.** The GCP averages each local time over all seasons. Near the poles its
  maximum is a lower bound on the annual one, and the cold areas are overestimated.
- **The H test (D03).** Smooth the cold fraction with LP-NS's footprint (Gaussian,
  75 km half-width at half-maximum). Remove a ring median from the epithermal rate,
  then regress it on the smoothed cold fraction, for |lat| > 70°:
  - north: −1.05 ± 0.17 % per unit fraction (r = −0.16, 1,720 cells);
  - south: −0.21 ± 0.02 % (r = −0.17, 1,745 cells).
  The binned deficits are 0.2–0.4 %. Real, but the cold traps explain little of the
  polar epithermal variance. The slope is a lower bound on the sensitivity: the
  overestimated cold area, regression dilution, and ring-median subtraction all flatten
  it.

**The emulator (plan 1.3).** Library code is in `wara.planetary.lp_emulator`; the runs
are `analysis/lunar/phaseD_emulator_runs.py`.
- **The library.** `design()` makes 30 Latin-hypercube compositions, plus six anchors.
  The hypercube's axes:
  - FeO 2–22 %;
  - TiO₂ up to 0.6·(FeO − 6), so high only in mare;
  - Al₂O₃ = 33 − 1.1·FeO ± 3;
  - Th 0.2–14 ppm, log-uniform;
  - Sm = 3.2·Th·e^(±0.6);
  - H 10–2,000 ppm, log-uniform;
  - T 90–300 K.

  The anchors:
  - Apollo 16 highland, Apollo 11 and 17 mare, Apollo 14 KREEP;
  - a ferroan anorthosite;
  - a cold wet polar highland (1,500 ppm H, 95 K).

  The other oxides are tied as in lunar rocks: CaO = 4.5 + 0.43·Al₂O₃, MgO closing to
  100 %, K = 231 + 333·Th, U = Th/3.7, Gd = 1.25·Sm. The library spans Σₐ
  3.7–21×10⁻³ cm²/g and ⟨A⟩ 20.3–26.3.
- **The runs.** Per composition:
  - the GCR cascade with FT TAG producers at 100 km (10⁵ histories; statistical errors
    0.3–0.6 % on the neutron leakage and 0.7–2 % on the line yields);
  - K, Th and U decay separately;
  - the three LP-NS detectors on the leaking neutron field.

  About 6 min each.
- **The model.** The transport parameters, computed from the composition alone by
  `transport_parameters`, are:
  - Σₐ, the thermal absorption per gram at 2200 m/s;
  - ⟨A⟩, the scatter-weighted mean atomic mass;
  - H (ppm);
  - T, at depth;
  - the share of Σₐ that Gd and Sm carry.

  Every output is fitted as
  ln y = c·[1, ln Σₐ, ⟨A⟩, ln(H + 10), ln(T/250), ln(H + 10)², REE share], by SVD
  least squares.
- **The MCNP free-gas `tmp`.** It is set to the pixel's T. The Gd-157 resonance's
  Doppler width at 250 K is 4 meV against Γ = 107 meV, so cross-section broadening is
  negligible and the Maxwellian shift is what matters. The Maxwellian average of
  Gd-157's Lorentzian is flat from 100 to 250 K (0.870 → 0.866 of the peak), so Gd acts
  nearly as a 1/v absorber below the skin.
- **Gd against Fe.** 1 ppm Gd absorbs as much as 0.68 wt% Fe, and at Gd = 1.25 Sm it
  carries 91 % of the REE absorption. The emulator's "Sm" is Gd + Sm in a fixed ratio.

**D04–D05: the library and its leave-one-out.** All 36 compositions ran, at ~6.5 min each.
- **D04.** The thermal rate falls with Σₐ, by a factor of 3.3 across the library. The
  epithermal rate is flat to ~100 ppm H and then falls by 45 % to 2,000 ppm. The fast
  rate rises with ⟨A⟩, and hydrogen pulls it down.
- **Choosing the features.** Leave-one-out was tested on candidate sets:

  | Feature set | thermal | epithermal | Fe capture |
  |---|---|---|---|
  | the five above | 6.9 % | 7.8 % | 6.8 % |
  | + ln(H + 10)² | 5.4 % | 2.4 % | 4.4 % |
  | + REE share | 4.2 % | 2.5 % | 3.8 % |

  (ln Σₐ)², the temperature cross terms and ⟨A⟩·ln Σₐ did not help.
- **The REE share's coefficient is +0.49 in the thermal rate.** At the same Σₐ (at
  2200 m/s), a soil whose absorption is Gd and Sm keeps more thermal neutrons than one
  whose absorption is Fe. The Maxwellian average of a resonance lies below its 2200 m/s
  value (Westcott g < 1).
- **D05: the result.**
  - The inelastic lines and the continua reach 0.7–2 %, the fast rate 1.3 % and the
    epithermal 2.5 %.
  - The thermal rate (4.2 %) and the capture lines (3.5–5 %) miss the plan's 2 %. The
    fit's own residual is as large (3.2 % thermal), so this is the model's floor, not
    overfitting.
  - H capture (80 %) and Gd/Sm capture (9–13 %) are MCNP-noise-limited at the
    library's 10⁵ histories.
  - Phase E uses an emulated yield only where leave-one-out is ≤ 5 %. Otherwise it
    uses its reaction class's proxy: Fe capture for captures, Si "other" for the rest.

**D06–D07: the neutron inversions.**
- **Calibration.** One scale per band, on reference pixels at |lat| < 50° with Sm = 2.7
  Th and H = 50 ppm; the thermal band on Th < 1.5 ppm pixels only. Model over measured:
  **thermal 0.996, epithermal 1.046**, fast 1.53. MCNP with the LP-NS model predicts
  the absolute thermal and epithermal rates to 5 %. The fast detector's factor is
  1.53 with the capture gate. It was 2.04 before the revisit below.
- **The inversion.** `invert_neutrons` solves the two rates for Sm and H by Newton's
  method. Two lessons from the first run:
  - **A backtracking line search.** A clipped Newton step left 2,599 pixels in a
    two-cycle, H = 50 ↔ 26 ppm, because (ln H)² gives the epithermal rate a turning
    point. With backtracking, every pixel converges.
  - **The REE share must be passed everywhere.** In the calibration and in the ⟨A⟩
    step alike; without it, Sm came out 6 ppm at the median.
- **Results** (D06, D07), against the published maps pixel for pixel (`.80c`; the
  rebuild at the end of phase E supersedes them):

  | | r | median difference |
  |---|---|---|
  | Sm vs Elphic et al. (2000) | 0.57 | +2.1 ppm |
  | H vs Feldman et al. (2001, low altitude) | 0.46 | +1.9 ppm |
  | ⟨A⟩ (fast rate) vs Level 5's oxides | 0.89 | +0.22 |

  - Our Sm follows Procellarum KREEP as Elphic's does. It is noisier, and higher in the
    highlands: a 1.6 ppm median on Th < 1.5 ppm pixels, where Elphic's is −0.1. The
    calibration *assumes* Sm = 2.7 Th there, so that offset is ours by construction.
  - H medians by |latitude|, ours against Feldman's:

    | Latitude | Ours | Feldman |
    |---|---|---|
    | 0–50° | 51 ppm | 56 ppm |
    | 50–70° | 41 ppm | 55 ppm |
    | 70–80° | 40 ppm | 60 ppm |
    | 80–90° | 72 ppm | 95 ppm |

    The polar excess is there; ours is smaller and stays flat to 80°.
- **The temperature (D07).** Diviner's T at depth against a uniform 250 K changes Sm by
  +0.1 ppm at the equator and −1.5 ppm at the poles. It changes H by +1 ppm and −10 ppm.
  The polar H sensitivity to T is a third of the polar H excess. The first, 12-entry
  emulator had the opposite sign (+13 ppm): this number needs the full library.

**The cascade, seen (D08).** `phaseD_cascade_tracks.py` writes PTRAC for 40 GCR
histories each into the Apollo 16 and high-Ti anchors, ~20 MB each. `local_events`
puts each history in its entry point's frame. From the tracks:
- neutrons are born at a median depth of 64–69 cm;
- thermal neutrons are absorbed at ~129 cm;
- neutrons that leak made their last collision at a median 4.5 cm;
- 215 of 762 neutron tracks leak in the highland, 168 of 728 in the mare, where Σₐ is
  2.5× higher.

LP-NS sees a near-surface sample of a field made about a metre down.

**Phase D closes here.** Carried forward:
- the thermal rate and capture yields, emulated to 3.5–5 % (the plan's 2 % is met by
  the inelastic lines, the continua and the fast and epithermal rates);
- the fast detector's factor (1.53 after the revisit's capture gate);
- the polar H temperature sensitivity, which the library must settle (−10 ppm now);
- Sm's zero, which is assumed (Sm = 2.7 Th on the calibration pixels).

### 2026-12-14 — Phase E: the full spectral unmixing

Plan 1.6, by Prettyman et al. (2006)'s route, with every model component from phases C
and D and one calibration: oxide closure.

**The spectra (`phaseE_spectra.py`).** Phase A's orientation-corrected reduction on
Level 5's own 2° equal-area pixels (11,306), so every abundance sits on the pixel its
Level-5 counterpart does. Two sets, never combined:
- the high phases (high1 + high2, ~100 km), median 51 records per pixel;
- the low phase (median 32 km at every latitude), median 34 records.

**Level 5's 2° maps are high1 data.** The PDS label is
`lpgrs_high1_elem_abundance_2deg`, so the high set is the like-for-like comparison. The
low phase is a variant.

**The bases (`phaseE_basis.py`).** Phase C step 4 folded each producer's leakage at three
nadirs. The leakage is a surface quantity and `field_spectrum` carries it to any
altitude, so the bases were refolded from phase C's runs, reused with no new transport.
- **Latitude grid.** 0–90° in 8 steps, each the average of the two spin orientations,
  because the reduction removed the odd part. At 100 km the flip-averaged total falls
  to 0.938 of the equator's at 70°.
- **The low phase.** Folded at 18–50 km and weighted by the phase's altitude histogram,
  then divided by the RDR's own solid-angle scaling (Lawrence et al. 2004, eq. 6).
  - The scaled lunar field is 0.980 (18 km) to 0.990 (50 km) of the 100 km one.
  - So eq. 6 overcorrects by 1–2 %: the solid angle gained by descending is near the
    limb, where the leaking radiance is dimmer.

**The model (`phaseE_unmix.py`).** Per pixel, channel by channel over 0.75–8.9 MeV:

  y = s·[Σ_e w_e Σ_tag Y_tag(θ) S_tag(lat) + Σ_X ppm_X D_X(lat) + continua] + Σ_m g_m G_m

- **Unknowns.** Si, Al, Mg, Ca, Fe and Ti weight fractions, with O tied by stoichiometry;
  K and Th in ppm. U is tied to Th at Th/U = 3.67 (lesson 4 below).
- **Fixed parts.** Na and Cr at 0.34 and 0.17 wt%, Mn at FeO/71; Sm and H from phase D's
  neutron inversion, Gd = 1.25 Sm.
- **Y_tag(θ).** Each producer's photons per unit abundance at the pixel's transport
  parameters, from the phase D emulator. An output whose leave-one-out exceeds 5 %
  borrows its reaction class's proxy (Fe capture for captures, Si "other" for the
  rest).
- **s.** One number for the Moon, set by oxide closure.
- **G_m.** The non-lunar background, taken from the data.

**Three things the first fits taught.**
1. **Free background amplitudes absorb the composition.** With four shapes whose
   amplitudes are free per pixel, the Th–Level 5 correlation fell to r = 0.18 from a
   uniform start. From a Level-5 start the same fit returned Level 5. A principal
   component of the residuals is itself a mixture of lunar shapes. A 2° pixel averages
   hundreds of orbits, so its background can only follow what changes systematically.
   `parametric` ties the amplitudes to the cosmic-ray level (the overflow channel),
   with the shapes still iterated.
2. **The spacecraft rides with the GRS, so its background does not see latitude.**
   Letting the amplitudes also follow sin²(lat) put a pole-minus-equator bias of
   −3.9 wt% SiO₂, +0.9 TiO₂ and +0.6 ppm Th into the maps. Without it, the biases are
   −0.1, −0.2 and +0.3.
3. **The spectra cannot fix any map's zero.** The background's mean shape is free in
   every channel. A Moon-wide constant of any element looks exactly like part of it, so
   only the contrasts are measured. Prettyman et al. (2006) fix the zero with ground
   truth: the farside highlands are the feldspathic lunar meteorites. `anchored` does
   the same for Th and K (0.37 and 220 ppm, Gillis et al. 2004), on phase C's
   farside-highland region. It is the only ground truth in the project, and it touches
   only those two zeros.
4. **U must be tied to Th.** Fitted free, U's weak lines take part of Th's signal:
   - Th/U comes out 2.6 in KREEP terrain, where lunar rocks and soils hold 3.6–3.9 at
     any Th;
   - Th's contrast is 0.85× Level 5's, U's 1.44×.

   Level 5's Th/U is 3.67 everywhere, so Prettyman tied it too. Tied (`TH_U`):
   - Th's contrast is 1.00× Level 5's;
   - the majors move toward Level 5: SiO₂ slope 1.94 → 1.23, TiO₂ 1.46 → 1.16, MgO
     0.86 → 1.13, K 0.75 → 0.89;
   - the landing sites move toward the soils.

   χ²/dof rises from 1.066 to 1.079: the tie is not free (see the revisit below).

**The emulator matters for FeO.** Without it the Fe capture yield per unit Fe is the
highland's everywhere. In mare, where Σₐ is 2.5× higher, that overpredicts capture by
~2×, and FeO comes out compressed: slope 0.49 against Level 5. With the emulator it is
0.76 (0.81 with U free), and the mare's Fe-capture yields are the emulator's (D05,
3.8 %).

**The result (`main`; E01–E06).** These are the `.80c` numbers. The chain was rebuilt on
ENDF/B-VI Ca and Mg the same day; the last entry below supersedes them.
- **The closure scale is s = 0.995.** Nothing was calibrated on flight data or ground
  truth. Even so, MCNP's absolute photon production, the leakage transport and the GRS
  model together put each pixel's oxides at 100 % to within 0.5 %. Across thirteen
  variants s stays within 0.978–1.035: start, background shapes and ties, emulator off,
  fit range, low altitude, U free, line widths. The model's absolute scale is verified.
- **The fit.** The median χ²/dof is 1.079. The residuals are flat to ±2σ in both a
  highland and a mare pixel (E01).
- **The Moon's share of the counts** (E04): 36 % at 0.75–2.5 MeV and 60 % at 5–8 MeV.
  Phase C predicted 35–60 % from the forward model alone.
- **Against Level 5** (E03). The slope is the spread ratio with our own statistical
  noise removed:

  | | slope | r | median offset | our 1σ per pixel |
  |---|---|---|---|---|
  | FeO | 0.76 | 0.79 | +2.3 wt% | 1.0 |
  | TiO₂ | 1.16 | 0.71 | −0.1 | 1.1 |
  | MgO | 1.13 | 0.70 | +1.7 | 2.4 |
  | Al₂O₃ | 0.62 | 0.33 | −6.1 | 4.6 |
  | CaO | 1.48 | 0.55 | +2.5 | 3.5 |
  | SiO₂ | 1.23 | 0.73 | +2.3 | 3.4 |
  | K (anchored) | 0.89 | 0.95 | −157 ppm | 141 |
  | Th (anchored) | 1.01 | 0.97 | −0.26 ppm | 0.13 |

  - Th, K and FeO are maps; TiO₂, MgO and SiO₂ follow Level 5 with more scatter.
  - Al₂O₃ and CaO are barely constrained per 2° pixel, and they trade against each
    other. In the anchor region ours are 18 and 23 wt%, Level 5's 26 and 17; the sum
    agrees. Their lines are weak or blended: Al 7.72 MeV with Fe 7.63, Al 2.21 with
    H 2.22, Ca's mostly under Fe's.
  - The majors' zeros are as free as Th's (lesson 3). FeO's +2.3 wt% offset is that:
    5.9 wt% in the anchor region, against the feldspathic meteorites' ~4.4.
- **Against Kaguya** (Ge spectrometer, calibrated independently; bin means, so noise
  enters neither axis): our Th contrast is 1.43× Kaguya's, Level 5's 1.43× and
  Lawrence's 1.34×. Our K is 1.41× Kaguya's.
- **The landing sites** (anchored Th, 2° pixels):

  | Site | Soil | Ours | Level 5 |
  |---|---|---|---|
  | Apollo 11 | 1.94 | 1.84 | 1.49 |
  | Apollo 12 | 5.8 | 6.50 | 7.80 |
  | Apollo 14 | 12.7 | 9.71 | 10.74 |
  | Apollo 16 | 2.2 | 2.06 | 2.45 |

  A 150-km footprint dilutes the Fra Mauro soil's 12.7 ppm in every map. At the other
  three sites ours is nearer the soil than Level 5.
- **Latitude.** Pole minus equator against Level 5: −0.2 wt% SiO₂, −0.1 TiO₂,
  +0.2 ppm Th, +1.7 wt% FeO. The FeO residue is the open latitude item.

**The variants** (E05; slopes against Level 5):
- **The degeneracy, shown.** Free amplitudes from a uniform start give a Th slope of
  −0.5. The same fit from a Level-5 start returns Level 5 (Th 1.07).
- **Tied fits are stable.** Varying the start, the number of shapes (3–5) or the
  latitude term moves the Th slope only within 0.95–1.03.
- **Low altitude** (32 km, sharper footprint): Th 1.14, K 1.00 against Level 5's high1
  maps. The sharper maps carry more contrast, as they should.
- **Fit above 1.5 MeV** loses Mg's 1.37 MeV line (MgO slope 2.5).
- **A background that follows LP-NS's fast rate fails.** The lunar neutrons that reach
  the crystal make lines of its own, and the fast rate does follow the terrain. But the
  fast rate is ⟨A⟩, so the background takes the composition with it: our mare ΔFeO
  falls from 8.3 to 1.5 wt% (Level 5: 12.9), and Th to 0.76.

**Revisit: two Th scales in one fit (E06).** Phase B measured Th on the 2.614 MeV
photopeak and found 0.75× the published maps; phase E's full fit finds 1.00×. Both use
the same MCNP sensitivity, so the difference had to be found in the spectrum.
- **What the photopeak asks for.** α refits the 2.40–2.95 MeV region alone: the Th
  counts plus the residual there, against a × the model's Th counts plus a line.
  - In KREEP pixels α = 0.76 with U tied and 0.90 with U free. The peak-only Th is
    0.76 × 1.00 = 0.89 × 0.85 ≈ **0.76× Level 5 either way**: phase B's number.
  - The 2.614 MeV photopeak gives one scale whatever else is assumed. The full fit's
    extra Th comes from the rest of the spectrum.
- **Where.** Against feldspathic highland, the data exceed the model between 0.75 and
  1.4 MeV in all non-highland terrain:
  - low-Th mare: +7 and +5 counts per pixel in 0.75–0.9 and 1.05–1.4 MeV;
  - KREEP highland: +11 and +9;
  - KREEP mare: +16 and +13;

  that is 1.5–3 % of the counts. Th, whose series is strong there (Ac-228's 0.911/0.969
  MeV and its continuum), grows to cover it and overshoots the photopeak by 30 %.
- **What it is partly.** The residual has a line-width signature: wings above zero,
  centres below, around 0.9 and 1.46 MeV. Its second-derivative fit asks for ~40 keV of
  extra σ at 0.9 MeV in every group, and explains ~46 % of the residual's variance
  below 1.6 MeV.
  - Widening the basis's lines by that amount (σ₀·(0.9/E), `broaden`) lowers χ²/dof
    from 1.079 to 1.065 over 11,000 pixels. BGO is wider at 0.9 MeV than √E from 2.6
    MeV says; for plan 1.2.
  - α only moves to 0.80, and Th stays at 0.99× Level 5.
- **What it follows: Σₐ.** Per pixel, the residual summed over 0.75–0.9 MeV correlates
  (Spearman) with phase D's Σₐ at +0.68 and with the thermal rate at −0.66:

  | Band (MeV) | Σₐ | FeO | Th | FeO after Σₐ | Th after Σₐ |
  |---|---|---|---|---|---|
  | 0.75–0.9 | +0.68 | +0.50 | +0.58 | +0.08 | +0.13 |
  | 1.05–1.4 | +0.55 | +0.50 | +0.60 | +0.17 | +0.24 |
  | 2.0–3.0 | −0.59 | −0.48 | −0.46 | −0.12 | −0.04 |

  Latitude (−0.05) and the cosmic-ray level (−0.15) do not enter. Where Σₐ is high,
  the model makes too few photons at 0.75–1.4 MeV and too many at 2–3 MeV. As Σₐ
  rises, the thermal neutrons are captured by Fe, Ti, Gd and Sm instead of Si, Ca and
  O. So the suspect is the **capture spectra**:
  - their low-energy cascade members (ENDF photon-production data are thinnest there);
  - the Gd, Sm and H capture yields, which phase E takes from the Fe-capture proxy
    because their leave-one-out exceeds 5 %.

  **Doubling phase D's Sm and Gd** lowers χ²/dof from 1.0795 to 1.0756 and moves α from
  0.76 to 0.81: the right direction, a fraction of the way. It also lifts FeO's slope
  from 0.76 to 0.96. FeO's compression and Th's two scales may share one cause.
- **What it is not.**
  - Not U: tied or free, the photopeak's answer is the same.
  - Not the detector's neutron lines following the terrain: that background takes FeO
    with it.
  - Not the resolution alone.
- **Where it stands.**
  - The photopeak is the cleanest Th signal: one line, its sensitivity checked against
    Lawrence's ground calibration (phase B item 2). It says 0.76× Level 5.
  - Kaguya's Ge resolves photopeaks, and its Th contrast is 0.70× Level 5's.
  - The full spectrum, and Lawrence's window with its Th-correlated continuum
    (phase B item 5), say ~1.0×, from counts below 1.4 MeV that the model does not
    make.
  - Until that excess has a source, **Th's contrast is 0.76–1.00× Level 5's, with
    the evidence favouring the low end**. `main` reports the full fit; E06 carries the
    photopeak's correction.
- **Next.** An MCNP check of Fe, Ti, Gd and Sm capture spectra below 1.5 MeV against
  evaluated capture-gamma data (EGAF/CapGam). Also an emulator library with ~10⁶
  histories, so that Gd, Sm and H capture yields need no proxy.

**Revisit: the Ca and Mg capture photons are wrong in ENDF/B-VII and VIII.** The Σₐ
correlation pointed at the capture spectra, so each capture tag's unscattered lines
were listed. Ca's were 1.94, 2.00, 2.58 and 2.61 MeV, with nothing above 3 MeV.
ENSDF's evaluated thermal-capture data for ⁴⁰Ca(n,γ) (Nuclear Data Sheets, via the
NNDC) disagree. A bare MCNP test settles which tables are at fault: thermal neutrons
at the centre of a 20 cm sphere of the element, photon current out of it in 10 keV
bins (`phaseE_capture_lines.py`, per 100 captures):

| Line (MeV) | ENSDF | `20040.80c` (also `.70c`, `.71c`) | `20000.62c` (ENDF/B-VI) |
|---|---|---|---|
| 1.943 | 88.5 | 20.6 | 27.1 |
| 2.002 + 2.010 | 30.4 | 26.6 | 18.8 |
| 2.576 + 2.607 | ≤ 1.6 | 9.2 | 0.6 |
| 3.610 | 6.0 | 0 | 3.1 |
| 4.419 | 17.1 | 0 | 9.0 |
| 5.900 | 7.0 | 0 | 3.5 |
| 6.421 | 43.5 | 0 | 19.8 |

(The sphere attenuates every line, the low ones most. Compare patterns, not absolute
numbers.)
- Mg-24's `.80c` has no discrete capture lines at all. `12000.62c` has 3.917, 2.828,
  0.585 and 1.809 MeV.
- **The rest of the basis checks out.** Every other tag was audited by listing its
  strongest unscattered lines; each significant producer's lines are where the
  evaluations put them:
  - capture: Al 7.72, Fe 7.63/7.65, Ti 1.38/6.56/6.76, Si 3.54/4.93, Cr 8.88,
    Na 0.47/6.39, H 2.22 MeV;
  - inelastic: Al 1.01/2.21, Ca 3.74/3.90, Mg 1.37, Si 1.78, Fe 0.847, Ti 0.98,
    O 6.13 MeV.

  Gd and Sm capture are mostly continuum, as their real cascades are. Ca and Mg
  capture are the only defects.
- So the modern Ca evaluation turns Ca's capture into photons at **2.58–2.61 MeV,
  under Th's photopeak**, and Ca's 6.42 and 4.42 MeV primaries are missing. Ca capture
  is strongest where Σₐ is low (feldspathic highland): a Th-like line in the model,
  in the terrain that sets Th's zero and contrast.
- **In phase C's basis**, at the highland reference, the `.80c` Ca capture lines put
  1.38 counts in Lawrence's 2.5–2.7 MeV Th window, against 5.36 from Th itself. That is
  a false Th signal a quarter the size of the real one, following Ca capture, and it
  was in every fit so far.
- **The test.** Phase C's tagged cascade was rerun with Ca and Mg swapped to
  `20000.62c` and `12000.62c`, the deck otherwise identical (a one-off script, since
  superseded by mcstudio itself, below). It was folded into a 100 km basis and phase E
  refitted on it.

- **The result.** With the measured Ca and Mg lines, Ca capture's counts above 4 MeV
  rise from 1.6 to 10.0 per 32 s, and its counts in the Th window fall from 1.38 to
  0.84 (what is left is the 4.4 and 6.4 MeV lines' Compton continuum). The refit:

  | | `main` (`.80c`) | Ca, Mg from ENDF/B-VI |
  |---|---|---|
  | χ²/dof | 1.0795 | 1.0759 |
  | s | 0.995 | 0.988 |
  | α at Th 1–3 / 3–6 / > 6 ppm | 0.62 / 0.70 / 0.76 | 0.73 / 0.73 / 0.77 |
  | Th contrast against Level 5 (bin means) | 1.00 | 0.99 |
  | raw Th, farside highland | −1.25 ppm | −0.76 ppm |
  | MgO slope, r | 1.13, 0.70 | 1.69, 0.65 |
  | TiO₂, farside highland | 0.3 wt% | −1.0 wt% |

  - The measured lines fit the data better.
  - The false 2.61 MeV Ca line had taken 0.5 ppm of the highland's Th. That is the size
    of the zero offset phase B found against Lawrence's minimum-pixel assumption.
  - **They do not resolve the two Th scales.** α at high Th is unchanged (0.77), and
    so is the full fit's contrast.
  - MgO and TiO₂ move, because Mg now has capture lines to compete for. The fit's
    other assumptions were tuned on the old basis, so these two are not yet results.
- **What followed.** The maintainer chose the fix in mcstudio, and the chain was
  rebuilt (last entry).
  - Every mcstudio planetary deck that uses Ca or Mg from `.80c` gets their capture
    photons wrong. Phases B–D did.
  - The fix belongs in mcstudio's material tables (a maintainer's decision: it mixes
    library generations, Ca and Mg only), followed by phase C's basis and phase D's
    emulator library rebuilt on it.
  - `main` stayed on `.80c` until the rebuild below, so every map in this entry comes
    from one consistent chain.
  - Phase B's item-8 model spectra carried the same false line. It is strongest in
    Ca-rich highland, so it lowered the model's Th contrast in Lawrence's window: about
    1.38 counts out of 7.27 counts/ppm × ~6 ppm of contrast, ~1.5 %. Too small to move
    phase B's 0.75.

**Revisit: phase A's line shifts.** Phase A had K, Th and Fe reading 15–40 keV low on
the mission sum, and phase B blamed the continuum's pull. The final fit settles it.
The Moon-wide mean residual, fitted as an energy offset, a gain change and a width
change of the whole model, asks for an offset under 2 keV and a gain under 0.06 %, in
both the 0.75–3 and the 3–8.9 MeV halves. The energy scale is right. The phase A
shifts were the continuum.

**Revisit: phase D's fast-neutron factor.** Model over measured was 2.04. Feldman et
al. (2004, §3.2.2 and §4.3) describe what the electronics accept:
- a prompt recoil pulse under 2.55 MeVee (neutrons below ~7.4 MeV, with their light
  law Eee = 0.0814·E^1.72);
- then the ¹⁰B capture's 93 keVee pulse, **only 0.4–5.4 µs later**.

The capture time is exponential, τ = 1/(N_¹⁰B·σ₀v₀) = 2.09 µs from BC-454's 5 %
natural boron; Feldman measured 2.2 µs. So the gate keeps e^(−0.4/τ) − e^(−5.4/τ) =
**0.75** of the captures. mcstudio's `BoronPlastic` counted every capture, and its
docstring claimed the timing cut was in the energy window, which a timing cut cannot
be.
- **Fixed in the library.** `BoronPlastic.gate`, `capture_time` and `gate_efficiency`,
  applied by `read_detector` (mcstudio test
  `test_the_fast_counter_keeps_only_captures_inside_its_gate`). Phase D's stored library
  predates it, and `phaseD_figures.library()` applies the same factor to it.
- **Model over measured is now 1.53.** Thermal and epithermal are unchanged, and so
  are the inversions: a constant factor lives in the band's scale.
- **What is left is the recoil-light threshold.** A side-on beam on the model plastic
  gives an area × efficiency of 38 cm² at 1 MeV, 25 at 2 and 14 at 4 (×0.75 for the
  gate). Feldman's calibration, 156 cm² × 0.082·E⁻⁰·⁹⁹, borrowed from Byrd & Urban's
  10 × 10 cm scintillator and called "cursory", gives 12.8, 6.4 and 3.2. Both fall with
  energy, ours more slowly.
- A capture count cannot model the first pulse's light: a neutron shares its energy
  over several recoils, each under the CFD threshold at low energy. That needs
  recoil-by-recoil light (MCNP's PTRAC on the plastic, or a pulse-height tally on
  proton recoils). It is plan 1.2's, with the BGO.

**Not done.** The plan asks for full covariance: per-pixel 1σ is out, the correlations
are not written yet. Also not done: validation against the returned soils' majors, the
half-degree deconvolution (1.7, phase F), and the source of the low-energy excess
(capture spectra, above).

### 2026-12-14 — The chain rebuilt on ENDF/B-VI Ca and Mg

**The change.** mcstudio (`c779e4c`) now writes Ca and Mg as `20000.62c` and
`12000.62c` in every planetary deck, whenever the installed xsdir has them
(`CAPTURE_PHOTON_TABLES`; the rest stays `.80c`). Rebuilt on it:
- phase C's basis: the tagged cascade, K/Th/U decay and the refolds to 100 km and
  the low phase;
- phase D's 36-composition library, ~4 h;
- all 16 phase E variants.

The `.80c` runs are kept beside the new ones (`mcnp/phaseC/basis-80c`,
`mcnp/phaseD/emulator-80c`, `phaseE/unmixed-80c`). The variant "Ca and Mg from
ENDF-B-VIII" refits on the old basis, with the new emulator.

**Not only the capture photons changed.** The two evaluations differ in fast-neutron
data too. At the farside-highland reference, per producer, summed over the spectrum
(counts/32 s):
- Ca capture 65 → 75. Its false peak at 2.56–2.66 MeV halves (0.82 → 0.47).
- Ca inelastic ("Ca other") 208 → 255, +23 % in every band.
- Mg inelastic 101 → 87, −13 %.
- Mg capture 5.7 → 5.9.

The lunar model's counts in phase C's five line windows rise 2–4.5 %. The capture-line
audit says which capture data are right. Nothing here yet says which inelastic data
are: **an open item**, and a 14 MeV/fission-spectrum version of the sphere test is how
to check it.

**Phase D.**
- **Calibration scales:** thermal 0.986, epithermal 1.040, fast 1.547. They were 0.996,
  1.046 and 1.531.
- **Leave-one-out:** within ±0.6 points of the old values, except two that cross phase
  E's 5 % cut on MCNP noise.
  - Ti capture went from 3.5 to 5.1 %, so it now borrows Fe capture's composition
    dependence.
  - Ca capture went from 5.1 to 4.7 %, so it no longer does.
  - The variant on the old basis shows this flip barely moves TiO₂'s slope (1.16).
    Still, a hard cut that flips on noise is fragile.
- **The inversions** (r, median difference, against the same references):

  | | `.80c` | rebuilt |
  |---|---|---|
  | Sm vs Elphic | 0.570, +2.07 ppm | 0.574, +1.95 ppm |
  | H vs Feldman | 0.464, +1.94 ppm | 0.480, −2.59 ppm |
  | ⟨A⟩ vs Level 5 | 0.894, +0.22 | **0.960, +0.04** |

  H medians by |latitude| (0–50, 50–70, 70–80, 80–90°): 50, 39, 35, 69 ppm. They were
  51, 40, 40, 72; Feldman's are 56, 55, 60, 95.
- **The fast rate's ⟨A⟩ improves markedly.** Ca's and Mg's fast-neutron cross-sections
  are part of what the fast leakage measures.
- **Temperature, Diviner minus 250 K:** Sm +0.1 ppm at the equator and −1.2 at the
  poles; H +0.6 and −6.5.

**Phase E (`main`).**

| | `.80c` | rebuilt |
|---|---|---|
| χ²/dof (median) | 1.0795 | **1.0755** |
| s | 0.995 | 0.998 |
| raw Th / K, farside highland (before anchoring) | −1.26 ppm / −271 ppm | **−0.96 / −139** |
| α at Th 1–3 / 3–6 / > 6 ppm | 0.62 / 0.70 / 0.76 | 0.68 / 0.72 / 0.77 |
| Th slope, r (against Level 5) | 1.01, 0.97 | 1.01, 0.97 |
| K slope, r | 0.89, 0.95 | 0.92, 0.96 |
| FeO slope, r, offset | 0.76, 0.79, +2.3 | 0.65, 0.75, +2.0 |
| TiO₂ slope, r, offset | 1.16, 0.71, −0.1 | 1.07, 0.73, −0.8 |
| MgO slope, r, offset | 1.13, 0.70, +1.7 | 1.68, 0.64, +4.2 |
| Al₂O₃ slope, r | 0.62, 0.33 | 0.62, 0.25 |
| CaO slope, r, offset | 1.48, 0.55, +2.5 | 1.36, 0.56, **+0.3** |
| SiO₂ slope, r, offset | 1.23, 0.73, +2.3 | 1.33, 0.72, +3.3 |
| per-pixel 1σ: FeO, MgO, CaO, K, Th | 1.0, 2.4, 3.5, 141, 0.13 | 1.0, 3.3, 3.0, 130, 0.13 |
| farside highland TiO₂, MgO, CaO (wt%) | 0.2, 5.6, 22.7 | −0.7, 7.1, 20.8 |
| Th vs Kaguya, K vs Kaguya (slopes) | 1.43, 1.41 | 1.47, 1.45 |
| lunar share 0.75–2.5 / 5–8 MeV | 36 % / 60 % | 38 % / 62 % |
| pole minus equator against Level 5: FeO, SiO₂ | +1.8, −0.3 | +1.7, +0.1 |

Landing sites, anchored Th (soil / ours / Level 5): Apollo 11 1.94 / 1.69 / 1.49;
Apollo 12 5.8 / 6.58 / 7.80; Apollo 14 12.7 / 9.64 / 10.74; Apollo 16 2.2 / 2.05 /
2.45.

**What it means.**
- **The data prefer the measured lines.** χ² falls, and the free zeros move toward
  the meteorites: highland raw Th −1.26 → −0.96 ppm, K −271 → −139 ppm. CaO's offset
  goes from +2.5 to +0.3 wt%.
- **Th does not move.** Its contrast stays 1.01× Level 5, and the photopeak still asks
  for 0.7–0.77 of it. The false Ca line was a zero problem, not the two-scale problem.
- **MgO, FeO and TiO₂ get worse.**
  - MgO's slope goes from 1.13 to 1.68 and its 1σ from 2.4 to 3.3 wt%. Mg now has
    capture lines and 13 % less inelastic yield, so more MgO is needed for the same
    1.37 MeV counts, and its constraint is weaker.
  - FeO's compression deepens (0.65).
  - Highland TiO₂ goes negative (−0.7 wt%).
  - The variant on the old basis with the new emulator returns MgO 1.13 and TiO₂ 1.16,
    so it is the basis that moves them, not the emulator.
  - These three trade against each other and against the background shapes. With
    the inelastic question open they are not results either way.
- **Carried forward:** `main` is the rebuilt chain. The open items are:
  - which Ca/Mg inelastic evaluation is right;
  - the low-energy excess and Th's two scales;
  - the MgO–TiO₂–FeO trade.

### 2026-12-15 — Ca's and Mg's fast-neutron lines, table by table

**The test** (`phaseE_inelastic_lines.py`, 42 MCNP runs).
- **Setup:** neutrons of one energy (2–14 MeV) at the centre of a 0.5 cm sphere of
  the natural element; ENDF/B-VIII.0 and VII.0 by isotope, against ENDF/B-VI's
  natural `.62c`.
- **Method:** each line's photons over its sidebands, per atom and per cm of neutron
  path, is its production cross-section. Photon self-absorption (2–4 %) is corrected.
- `.70c` and `.80c` are identical for every line here.

**First finding: `.62c` has no discrete inelastic lines.** ENDF/B-VI's natural Ca and
Mg tabulate their inelastic photons as histograms. Each line becomes a flat box 40–160
keV wide; Ca's 3.737 MeV, for example, is 32 mb in each of five 10 keV bins. Measured
over a window wide enough to hold the box:

| Line (MeV) | Library | 2 | 3 | 4.5 | 6 | 8 | 10 | 14 MeV | TANGRA, 14.1 MeV |
|---|---|---|---|---|---|---|---|---|---|
| Ca 3.737 (n,n′) | `.80c` | 0 | 0 | 138 | 165 | 178 | 207 | 135 | 88 ± 9 |
| | `.62c` | 0 | 0 | 135 | 165 | 208 | 261 | 163 | |
| Ca 3.904 (n,n′) | `.80c` | 0 | 0 | 146 | 171 | 155 | 139 | 61 | 39 ± 5 |
| | `.62c` | 0 | 0 | 129 | 159 | 159 | 173 | 80 | |
| Ca 0.891 (n,p) | `.80c` | 0 | 3 | 27 | 50 | 60 | 62 | 41 | 48 ± 5 |
| | `.62c` | 0 | 2 | 23 | 32 | 38 | 51 | 24 | |
| Ca 1.159 (n,p) | `.80c` | 15 | 23 | 40 | 74 | 77 | 69 | 32 | 29 ± 4 |
| | `.62c` | 9 | 8 | 24 | 35 | 64 | 60 | 22 | |
| Mg 1.369 (²⁴Mg) | `.80c` | 401 | 593 | 635 | 632 | 544 | 489 | (133)* | |
| | `.62c` | 111 | 394 | 578 | 402 | 395 | 388 | 268 | |
| Mg 2.754 (²⁴Mg) | `.80c` | 0 | 0 | 29 | 96 | 87 | 81 | — | |
| | `.62c` | 0 | 0 | 1 | 11 | 16 | 19 | 17 | |
| Mg 1.809 (²⁶Mg) | `.80c` | 18 | 55 | 108 | 124 | 133 | 44 | — | |
| | `.62c` | 5 | 24 | 50 | 56 | 62 | 53 | 37 | |
| Mg 0.585 (²⁵Mg) | `.80c` | 18 | 27 | 34 | 31 | 30 | 11 | 0 | |
| | `.62c` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | |

(mb per natural atom. *At 14 MeV `.80c` Mg-24 puts most of its photons in a continuum;
the 1.369 MeV line over the local median is 133 mb. The measured values are TANGRA's
angle-integrated ones, Prusachenko et al., arXiv:2508.19925. Measured Mg values
(Olacel et al. 2014, GELINA) were not reachable.)

**What it says.**
- **Ca: the two evaluations agree where it matters.** 3.737 and 3.904 MeV agree within
  ~10 % from 4.5 to 8 MeV, where most of the regolith's fast neutrons are.
  - At 14.1 MeV both overshoot TANGRA's 3.737 and 3.904 MeV (by 50–85 %).
  - `.80c` is nearer the measurement for four of six lines.
  - With BGO's resolution, a 50 keV box at 3.7 MeV is invisible. `.62c` is the right
    choice for Ca: its capture lines are the measured ones, and its inelastic lines
    are as good as `.80c`'s.
- **Mg: `.62c` is missing real lines.**
  - It has no 0.585 MeV line at all (²⁵Mg's first level).
  - It has about a tenth of `.80c`'s 2.754 MeV (²⁴Mg 4123 → 1369 keV) and half its
    1.809 MeV (²⁶Mg's 2⁺).
  - Near threshold, where nearly all ²⁴Mg inelastic scattering must end in one 1.369
    MeV photon, it has a quarter of `.80c`'s yield at 2 MeV and two-thirds at 3 MeV.
  - These are transitions that exist, so `.62c`'s Mg photon data are wrong in shape,
    whatever their total.
  - Mg's capture photons, the reason for the swap, are ~6 % of Mg's photons in the
    basis (5.7 against ~100 counts/32 s).

**A hybrid basis: Ca from `.62c`, Mg from `.80c`** (`phaseE_hybrid_basis.py`; variant
"Ca from ENDF-B-VI, Mg from ENDF-B-VIII"). Phase C's cascade was rerun with only Ca
swapped and refitted on the rebuilt emulator. Slopes against Level 5 (r for Al₂O₃):

| Basis | χ²/dof | FeO | TiO₂ | MgO (1σ) | Al₂O₃ r | CaO | SiO₂ | K | Th | raw Th, K at the anchor |
|---|---|---|---|---|---|---|---|---|---|---|
| all `.80c` (archived) | 1.0795 | 0.76 | 1.16 | 1.13 (2.4) | 0.33 | 1.48 | 1.23 | 0.89 | 1.01 | −1.26, −271 |
| Ca and Mg `.62c` (`main`) | 1.0755 | 0.65 | 1.07 | 1.68 (3.3) | 0.25 | 1.36 | 1.33 | 0.91 | 1.01 | −0.96, −139 |
| Ca `.62c`, Mg `.80c` | 1.0782 | **0.88** | 1.55 | **1.13 (2.4)** | **0.47** | 1.35 | **1.10** | 0.93 | 1.02 | −0.98, −179 |

- The hybrid keeps the Ca fix's gains: Th's zero, CaO's offset (+0.9 wt%).
- It restores MgO, and gives the best FeO, SiO₂ and Al₂O₃ of the three. TiO₂ is
  worse.
- **χ² still slightly prefers `.62c` Mg** (1.0755 against 1.0782).
  - It is not line width. With the lines widened as in E06, the gap stays: 1.0625
    against 1.0661.
  - `.62c`'s Mg box adds counts at 1.27–1.43 MeV. That is inside the 1.05–1.4 MeV band
    where the model already falls short of the data by 1.5–3 % (E06). A wrong shape can
    lower χ² by filling a gap that has another cause, so χ² cannot decide this alone.

**Where it stands.** The physics favours the hybrid: Ca's capture fixed, Mg's real lines
kept. Adopting it means:
- `CAPTURE_PHOTON_TABLES = {20: "20000.62c"}` in mcstudio (the maintainer's call);
- phase D's library rebuilt (~4 h), since ⟨A⟩'s improvement may have come from Ca or
  from Mg.

`main` stayed on the rebuilt Ca + Mg `.62c` chain until then. The maintainer adopted
the hybrid the same day (next entry).

### 2026-12-15 — The chain rebuilt with Ca alone from ENDF/B-VI

**The change.** mcstudio `31069a6`: `CAPTURE_PHOTON_TABLES = {20: "20000.62c"}`. Mg
goes back to `.80c` by isotope, and the docstring records why. Rebuilt as before:
- phase C's basis and its refolds;
- phase D's 36-composition library (4 h);
- all phase E variants.

The Ca + Mg `.62c` chain is archived (`basis-camg62`, `emulator-camg62`,
`unmixed-camg62`), and its basis is the variant "Mg from ENDF-B-VI too". The hybrid's
one-off script is gone: mcstudio now writes that basis itself.

**Phase D, three chains** (r and median difference against the same references):

| | all `.80c` | Ca + Mg `.62c` | **Ca `.62c` (now)** |
|---|---|---|---|
| scales: thermal, epithermal, fast | 0.996, 1.046, 1.531 | 0.986, 1.040, 1.547 | 0.993, 1.046, 1.539 |
| Sm vs Elphic | 0.570, +2.07 | 0.574, +1.95 | 0.577, +1.99 |
| H vs Feldman | 0.464, +1.94 | 0.480, −2.59 | **0.504, −0.55** |
| ⟨A⟩ vs Level 5 | 0.894, +0.22 | **0.960, +0.04** | 0.890, +0.21 |
| H medians by latitude (Feldman 56/55/60/95) | 51/40/40/72 | 50/39/35/69 | 50/39/38/72 |

- **⟨A⟩'s improvement came from Mg's ENDF/B-VI neutron data,** not from Ca's. The two
  Mg evaluations differ in fast-neutron scattering as well as in photons, and the fast
  leakage follows the scattering. Which is right is open. It is the same kind of
  question as the photon lines, with a different observable.
- Leave-one-out still flips on noise: Si capture is now 5.08 %, just over the cut; Ti
  capture is 4.93 %.

**Phase E (`main`), three chains:**

| | all `.80c` | Ca + Mg `.62c` | **Ca `.62c` (now)** |
|---|---|---|---|
| χ²/dof, s | 1.0795, 0.995 | 1.0755, 0.998 | 1.0792, 0.985 |
| raw Th / K at the anchor | −1.26 / −271 | −0.96 / −139 | **−0.92 / −154** |
| α at Th 1–3 / 3–6 / > 6 ppm | 0.62 / 0.70 / 0.76 | 0.68 / 0.72 / 0.77 | 0.68 / 0.71 / 0.76 |
| FeO slope, r, offset | 0.76, 0.79, +2.3 | 0.65, 0.75, +2.0 | **0.88, 0.78, +3.1** |
| TiO₂ | 1.16, 0.71, −0.1 | 1.07, 0.73, −0.8 | 1.53, 0.64, +0.6 |
| MgO (1σ) | 1.13, 0.70 (2.4) | 1.68, 0.64 (3.3) | **1.15, 0.69 (2.3)** |
| Al₂O₃ r | 0.33 | 0.25 | **0.46** |
| CaO slope, offset | 1.48, +2.5 | 1.36, +0.3 | 1.35, +0.5 |
| SiO₂ slope, offset | 1.23, +2.3 | 1.33, +3.3 | **1.10, +1.8** |
| K, Th slopes | 0.89, 1.01 | 0.91, 1.01 | 0.93, 1.02 |
| Th, K vs Kaguya | 1.43, 1.41 | 1.47, 1.45 | 1.50, 1.48 |
| farside highland TiO₂, MgO, CaO, FeO | 0.2, 5.6, 22.7, 6.1 | −0.7, 7.1, 20.8, 6.0 | 0.5, 6.5, 21.2, 6.6 |
| lunar share 0.75–2.5 / 5–8 MeV | 36 / 60 % | 38 / 62 % | 38 / 61 % |
| pole − equator against Level 5: FeO, SiO₂ | +1.8, −0.3 | +1.7, +0.1 | +1.6, −0.6 |

Landing sites, anchored Th (soil / ours / Level 5): Apollo 11 1.94 / 1.72 / 1.49;
Apollo 12 5.8 / 6.60 / 7.80; Apollo 14 12.7 / 9.86 / 10.74; Apollo 16 2.2 / 1.99 /
2.45.

**What it means.**
- **The Ca fix is a zero fix.**
  - χ² barely moves (1.0795 → 1.0792). The χ² gain of the Ca + Mg chain came from
    Mg's histogrammed 1.37 MeV box, in the band where the model is short (previous
    entry).
  - What the Ca fix does is move Th's free zero by +0.34 ppm and CaO's offset from
    +2.5 to +0.5 wt%. Those are the two places a false 2.61 MeV line and missing 6.42
    and 4.42 MeV lines should show.
- **FeO, MgO, SiO₂ and Al₂O₃ are the best of the three chains,** TiO₂ the worst
  (1.53, r 0.64). TiO₂ and FeO share the 6–8 MeV capture region with Ca's restored
  6.42 MeV line. More TiO₂ contrast is the likely place that trade lands; not yet
  tested.
- **Th is untouched** by any of the three: 1.01–1.02× Level 5, with the photopeak
  asking for 0.68–0.76 of it. The two Th scales remain the open item, with the
  low-energy excess that follows Σₐ.
- **Carried forward:** `main` is this chain. The open items are:
  - Th's two scales;
  - Mg's neutron scattering (⟨A⟩);
  - TiO₂;
  - a leave-one-out rule that does not flip on noise.

### 2026-12-15 — The capture spectra, element by element

The low-energy excess follows Σₐ, so the strong absorbers' capture spectra were next.
`phaseE_capture_energy.py` starts thermal neutrons at the centre of a dilute 10 cm
sphere of each element, at most 0.3 g/cm² along a radius, so photons leave with ~1 %
Compton loss. Each element is written exactly as mcstudio writes it in every deck.

**1. Every element gives back its binding energy.** Photon energy per capture over
the capture-weighted S_n is between 0.980 and 1.010 for:

H, Na, Mg, Al, Si, K, Ca, Ti, Cr, Mn, Fe, Sm, Gd.

Hydrogen, one 2.225 MeV line, reads 0.987: that is the sphere's Compton loss. **No
capture energy is missing.** The excess, if it is in the capture data, is in how
the energy is split.

**2. Lines against the IAEA's adopted values** (PGAA database, Choi et al. 2007;
photons per 100 captures, σγ/σ₀):

| Line (keV) | IAEA | MCNP |
|---|---|---|
| Fe 7631 / 7646 | 25.5 / 21.4 | 26.8 / 23.0 |
| Fe 5920 / 6018 | 8.8 / 8.9 | 8.9 / 9.1 |
| Fe 352 / 1613 / 1725 | 10.7 / 6.0 / 7.1 | 8.6 / 4.9 / 6.1 |
| Ti 1382 | 85.2 | **44.7** |
| Ti 6760 / 6418 | 48.8 / 32.2 | **9.1 / 7.6** (spread over 40 keV; ~12 / 10 in all) |
| Ti 1586 | 10.3 | **26.7** |
| Ti 342 | 30.3 | 16.5 |
| Sm-149: 334 / 439 / 737 | 86 / 52 / 11 per Sm-149 capture | **no lines** in any evaluation |
| Gd-157: 182 / 944 / 962 | 18 / 7.8 / 5.2 per Gd-157 capture | **no lines** in any evaluation |

- **Fe is right.**
- **ENDF/B-VIII's Ti-48 is wrong**, as Ca-40's was. It conserves energy but puts it
  into the wrong lines:
  - the 1.382 MeV line at half strength;
  - the 6.76 and 6.42 MeV primaries, Ti's mapping lines, at about a quarter;
  - 1.586 MeV at 2.6×.
- ENDF/B-VII.0 and VII.1 Ti and the natural `.66c`, `.60c`, `.50c` and `.42c` have no
  Ti capture lines at all. **ENDF/B-VI's `22000.62c` has the adopted ones:**

  | Line (keV) | IAEA | `.62c` |
  |---|---|---|
  | 1382 | 85 | 81 |
  | 6760 | 49 | 44 |
  | 6418 | 32 | 29 |
  | 1586 | 10.3 | 10.7 |
- Sm-149 and Gd-157 are continua in every installed evaluation. Sm's real 334 and 439
  keV lines become a smooth hump at 0.3–0.5 MeV. Gd's 944 and 962 keV lines (13 per
  100 Gd-157 captures, inside the excess band) are missing.

**3. But ENDF/B-VI Ti has no fast-neutron lines.** `phaseE_inelastic_lines.py`, now
with Ti:
- `22000.62c` has no 0.984 MeV line (⁴⁸Ti's 2⁺). `.80c` gives it 610–920 mb from 2 to
  14 MeV.
- It has no 1.312, 0.889 or 1.437 MeV lines either.
- (`.70c` agrees with `.80c` up to 3 MeV and falls off above.)

So Ti cannot simply move to `.62c` as Ca did: the inelastic loss would be worse than
the capture gain, as Mg's was.

**4. Ti's capture from ENDF/B-VI, its inelastic from ENDF/B-VIII.** The basis is
tagged by producer, so the two can be combined.
- **How** (`phaseE_ti_capture.py`; variant "Ti capture from ENDF-B-VI"):
  - phase C's tagged cascade rerun with Ti as `22000.62c`;
  - only its "Ti capture" part taken;
  - every other part, Ti's inelastic lines among them, kept from phase C;
  - the total adjusted to match.

  The Ti capture photons leaving the surface fall 13 % (0.00703 → 0.00610
  /cm²/s), with the energy moved into the right lines.
- **The refit** (slopes against Level 5):

  | | χ²/dof | TiO₂ slope, r (1σ) | FeO | MgO | CaO | SiO₂ | K | Th | α (Th 1–3/3–6/>6 ppm) |
  |---|---|---|---|---|---|---|---|---|---|
  | `main` | 1.0792 | 1.53, 0.64 (1.21) | 0.88 | 1.15 | 1.35 | 1.10 | 0.93 | 1.02 | 0.68/0.71/0.76 |
  | Ti capture `.62c` | 1.0789 | **0.57, 0.69 (0.56)** | 0.70 | 1.24 | 1.12 | 1.16 | 0.98 | 1.04 | 0.64/0.69/0.75 |

- **TiO₂ becomes twice as well constrained,** with its 1σ halved. The real 6.76 and
  6.42 MeV lines are four times stronger per Ti than the model said. Its contrast
  drops from 1.53 to 0.57× Level 5: the fit no longer needs extra Ti to make up for
  weak lines.
- FeO falls (0.88 → 0.70): Fe's 7.6 MeV and Ti's 6.4–6.8 MeV lines share a region,
  and some FeO contrast was standing in for Ti.
- **The low-energy excess does not move:**

  | Group | 0.75–0.9 MeV | 1.05–1.4 MeV |
  |---|---|---|
  | low-Th mare | +6.2 → +7.6 | +4.5 → +5.0 |
  | KREEP mare | +14.3 → +15.7 | +12.8 → +12.7 |

  Ti's 1.382 MeV line was half strength, and doubling it changes nothing there. The
  excess is not Ti.

**What it means.**
- ENDF/B-VIII Ti-48's capture photons are wrong in the same way as Ca-40's. Ti matters
  more for the maps, because its capture lines are the ones it is mapped by.
- The fix cannot be one table, because no installed evaluation has both Ti's capture
  and inelastic lines. It can be done per producer in the basis, as here. For phase D's
  library it would need the same tag exchange; its Ti capture yield comes from the
  `.80c` runs, used as a relative variation only.
- Gd's and Sm's capture spectra are continua with no lines. Gd's real 944/962 keV
  lines fall in the excess band, and KREEP is where Gd is. A capture spectrum built
  from the adopted lines (Gd, Sm) is the next test of the excess.
- `main` is unchanged. Whether "Ti capture from ENDF-B-VI" becomes `main` is the
  maintainer's call: it moves TiO₂ from 1.53 to 0.57× Level 5.

### 2026-12-15 — The excess is a low-energy tail

**Its shape, channel by channel.** The residual against feldspathic highland, KREEP
mare, in counts per two channels (36 keV):
- **Positive** at 0.75–0.85 and 1.02–1.30 MeV.
- **Negative** at 0.91–0.95 and 1.37–1.52 MeV.
- The dips sit on the model's strong lines: Ac-228's 911/969 keV (Th series), K's
  1.461, Mg's and Ti's 1.37–1.38.
- The excess sits just below each dip, and grows with Th in KREEP.

The data have counts below their lines that the model puts in the lines. A symmetric
widening (E06) explains part of it. A **tail below each line**, which is what photons
scattered on their way to the crystal make, is the shape the residual draws.

**The test.** `low_energy_tail(energy, fraction, scale)` in `phaseE_unmix.py` moves
*fraction* of every lunar component's counts in each channel into an exponential
below it, with e-folding *scale* × E. Counts are conserved; the non-lunar background
is untouched. `main` was refitted with 11 tails (the scan is kept in
`phaseE/tailscan`; two are variants):

| tail (fraction, scale) | χ²/dof | s | KREEP-mare excess 0.75–0.9 / 1.05–1.4 / 2–3 MeV | α (Th 1–3/3–6/>6) | Th | K | FeO | TiO₂ | MgO | SiO₂ |
|---|---|---|---|---|---|---|---|---|---|---|
| none (`main`) | 1.0792 | 0.985 | +14.3 / +12.8 / −8.6 | 0.68/0.71/0.76 | 1.02 | 0.93 | 0.88 | 1.53 | 1.15 | 1.10 |
| 0.1, 0.15 | 1.0710 | 0.984 | +10.7 / +9.7 / −7.5 | 0.70/0.75/0.81 | 1.07 | 0.99 | 0.93 | 1.61 | 1.15 | 1.08 |
| 0.2, 0.15 | 1.0637 | 0.978 | +6.9 / +6.7 / −6.1 | 0.76/0.80/0.86 | 1.12 | 1.06 | 1.01 | 1.72 | 1.15 | 1.04 |
| **0.3, 0.15** | 1.0590 | 0.968 | +3.2 / +3.9 / −4.3 | 0.84/0.87/0.94 | 1.18 | 1.13 | 1.10 | 1.87 | 1.13 | 1.00 |
| 0.4, 0.15 | 1.0578 | 0.966 | −0.5 / +1.3 / −2.3 | 0.83/0.95/1.02 | 1.24 | 1.21 | 1.20 | 2.05 | 1.11 | 0.95 |
| 0.3, 0.3 | 1.0577 | 0.975 | +4.1 / +3.8 / −3.1 | 0.82/0.84/0.91 | 1.22 | 1.17 | 1.11 | 1.84 | 1.26 | 1.10 |
| **0.4, 0.3** | **1.0548** | 0.969 | **+0.5 / +0.8 / −0.5** | **0.86/0.93/0.98** | 1.31 | 1.28 | 1.24 | 2.03 | 1.29 | 1.09 |
| 0.5, 0.3 | 1.0548 | 0.974 | −2.9 / −2.0 / +2.4 | 0.79/0.97/1.07 | 1.38 | 1.37 | 1.38 | 2.21 | 1.30 | 1.08 |

(slopes against Level 5; 0.05-scale tails do less for the same fraction).

**What it shows.**
- **One change removes the excess and the two Th scales together.** With 40 % of the
  lunar counts in a tail of e-folding 0.3 E:
  - the 0.75–0.9, 1.05–1.4 and 2–3 MeV residuals go to zero;
  - the photopeak asks for 0.86–0.98 of the full fit's Th;
  - χ² falls by 0.024, twice what the widening did.

  The two scales of the revisit were one mismodelled response.
- **But every contrast grows.** Weaker lines per unit of each element need more
  contrast for the same counts. At (0.4, 0.3): Th 1.31×, K 1.28×, FeO 1.24× and TiO₂
  2.03× Level 5. The closure scale stays 0.97, so the absolute level holds while the
  contrast grows.
- **The landing sites cannot choose.** Anchored Th against the soils (rms log ratio):

  | | rms | Apollo 12 |
  |---|---|---|
  | `main` | 0.162 | |
  | tail (0.3, 0.15) | 0.144 | |
  | tail (0.4, 0.3) | 0.196 | 8.35, against a 5.8 ppm soil |
  | Level 5 | 0.222 | |

  Four sites and a 150 km footprint are too few.
- **The source is unknown, and 30–40 % is large.**
  - It is not the shield. Phase C models the 55 keV veto, so photons that scatter in
    the plastic without vetoing are already in the response.
  - Unmodelled matter near the crystal (housing, electronics, the 2.5 m boom, the bus
    when the spin puts it nadir-ward) makes such a tail. A rough solid angle for the
    bus gives a few per cent, not 40.
  - A modelled leakage that is too hard would look the same, for instance photons
    made deeper than the model makes them.
  - The tail as fitted is a stand-in for whichever of these it is. It shows what shape
    the missing physics has, not what it is.
- **The tests that would decide:**
  - the LP GRS ground-calibration spectra (Feldman et al. 2004), whose peak-to-total
    the model must reproduce without a tail if the tail is in flight only;
  - an MCNP model with the boom and bus;
  - the regolith leakage's hardness against its depth and density profile.

`main` is unchanged; the two tails are variants. This is the leading open item, and
it supersedes "the low-energy excess follows Σₐ". Σₐ follows Th and FeO, and the tail
grows with the line strengths.

### 2026-12-15 — `main` takes Ti's ENDF/B-VI capture and the low-energy tail

**Decision (maintainer).**
- Phase E's result is now fitted on phase C's basis with its "Ti capture" part from
  ENDF/B-VI (`BASIS` in `phaseE_unmix.py`, built by `phaseE_ti_capture.py`).
- Every lunar component carries the low-energy tail `TAIL = (0.4, 0.3)`: 40 % of each
  channel's counts moved into an exponential below it, falling by e over 0.3 E.
- The tail is a stand-in "for now". The maintainer's reading is that it comes from
  spacecraft and detector geometry and materials the model leaves out, together with
  nuclear data still wrong.
- Gd's and Sm's line spectra are set aside.

All 20 variants were refitted on this basis, so each robustness test is now relative
to the new `main`. The previous fits are kept in `phaseE/before-ti62-tail`. Two
variants undo one choice each: "no low-energy tail" and "Ti capture from
ENDF-B-VIII".

| | χ²/dof | α (Th 1–3/3–6/>6) | KREEP-mare excess (0.75–0.9 / 1.05–1.4 / 2–3 MeV) | raw Th / K at the anchor |
|---|---|---|---|---|
| `main` | **1.0516** | **0.90/0.92/0.97** | +2.1 / +0.6 / −2.4 | **0.85 ppm / 549 ppm** |
| no tail | 1.0789 | 0.64/0.69/0.75 | +15.7 / +12.7 / −11.4 | −1.09 / −180 |
| Ti capture `.80c` | 1.0548 | 0.86/0.93/0.98 | +0.5 / +0.8 / −0.5 | 1.09 / 564 |

Slopes against Level 5 (r; median 1σ):

| | FeO | TiO₂ | MgO | Al₂O₃ | CaO | SiO₂ | K | Th |
|---|---|---|---|---|---|---|---|---|
| `main` | 0.96 (0.78; 1.6) | 0.90 (0.68; 0.9) | 1.32 (0.75) | 0.88 (0.43) | 1.67 (0.63) | 1.18 (0.78) | 1.31 (0.96) | 1.32 (0.97) |
| no tail | 0.70 (0.77; 1.0) | 0.57 (0.69; 0.6) | 1.24 (0.68) | 0.59 (0.28) | 1.12 (0.61) | 1.16 (0.73) | 0.98 (0.96) | 1.04 (0.97) |

Against Kaguya, K and Th are 1.92 and 2.07 (they were 1.52 and 1.56 with no tail).

**What changed.**
- **Th has one scale.** The photopeak agrees with the full fit to within 3–10 %. The
  two-scale problem is closed as a fitting question; it is open as a physics question.
- **The raw zero is physical without being told.** Before anchoring, the farside
  highlands' Th and K come out at 0.85 ppm and 549 ppm, against −0.92 and −154 with no
  tail. The anchor values are 0.37 and 220. With no tail, the fit had to put negative
  Th on the highlands to give the excess to the continuum. With the tail, the
  highlands come out nearly right before any anchor.
- **TiO₂ (0.90) and FeO (0.96) are close to Level 5's contrast.** The tail alone would
  have put TiO₂ at 2.03. ENDF/B-VI's Ti capture lines bring it back.
- **The costs.**
  - K, Th, MgO, SiO₂ and CaO contrasts are 1.2–1.7× Level 5, and 2× Kaguya for Th.
  - The per-pixel errors grow by about half: the tail takes counts out of the lines
    the fit reads.
  - The landing sites agree less well with the soils: rms log ratio 0.244 against
    0.146 with no tail (Apollo 12: 8.47 against 5.8 ppm; Apollo 14 right at 12.54
    against 12.7).
- **The residual is now line structure, not a continuum** (E06). KREEP minus highland
  swings ±30 counts/MeV around each strong line (dips at 0.91, 1.38, 2.2 and 2.6 MeV,
  peaks just above 1.0 and at 1.6 MeV), with the band sums near zero. A tail of one
  fixed shape on every line is too crude to place the counts line by line. Modelled
  matter would put them where they belong.

**What would replace the tail.** Prettyman et al. (2006, appendix C, fig. 11) modelled
the GRS in 71 zones from the engineering drawings. Two of them are missing from
mcstudio's `GammaSpectrometer`:
- the **packaging between the BGO and the shield**;
- the **instrument housing**.

They too left out the boom and its coupling. The next physics step is to give the
spectrometer model those zones (library work in mcstudio), refold the basis, and see
how much of the tail the model then makes. What is left measures the nuclear data.

**Next step (deferred, 2026-12-15): model the matter, retire the tail.**
1. In mcstudio, add the BGO packaging and the instrument housing as optional parts
   of `GammaSpectrometer`, with defaults unchanged, a test, an example and docs.
   Then give Lunar Prospector's GRS the values from Prettyman et al. (2006,
   fig. 11, appendix C) and Feldman et al. (2004). Where the papers give no
   thickness, use an engineering estimate and label it as one. Changing the LP
   default is the maintainer's call.
2. Refit the phototube masses to the ground calibration, since added matter changes
   that fit (`phaseC_angular_response.py`, ~10 min). Rerun phase C's beam responses
   and rebuild the phase E basis (`phaseC_basis.py`, `phaseE_basis.py`,
   `phaseE_ti_capture.py`, ~35 min). Phase D needs no rerun: its emulator works
   from what leaves the surface.
3. Rescan the tail on the new basis, then refit all variants (~1.5 h).
   - **If the tail's best fraction falls toward zero,** the matter was the cause:
     drop `TAIL`.
   - **If it stays,** what remains points to the boom (not modelled by Prettyman
     either) or to nuclear data.
   - Either way, the line-by-line residual in E06 is the test, along with whether
     the contrasts (now 1.2–1.7× Level 5) and the landing sites (rms 0.244) come
     back.

Estimated at 4–5 h in all, about half of it MCNP and fitting.

