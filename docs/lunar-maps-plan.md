# Lunar Prospector compositional maps from scratch, fused and shown — project plan

Drafted 2026-12-13, revised the same day with the maintainer's decisions (§8). Three
objectives:

1. **Recreate** the calibrated LP-GRS compositional maps (Prettyman et al. 2006 Level-5;
   Lawrence et al. Th/FeO) from the raw 32-s spectra, with MCNP as the only calibration.
2. **Fuse** other sensors into them: LOLA topography, Diviner temperature, Kaguya GRS beside
   LP GRS/NS, the M3 imaging spectrometer, and the LP magnetometer (the lunar counterpart of
   Psyche's) — to sharpen the maps, correct them, or explain them.
3. **Improve mcstudio and wara** for LP and the Moon along the way, with high-quality 3D
   visualisation wherever a 3D view says something a map cannot.

Rules that bind the work: mcstudio CLAUDE.md §0 (library first, an `examples/NN_*.py` per
subsystem), §1 (≥ 12 pt), §3 (sliders update on the GPU), §4 (decks drive everything), §10
(tests < 0.5 s); wara CLAUDE.md (implementation + test < 1 s + example + RTD page; GUI ≥ 12 pt);
no new top-level mcstudio tab (features land in Build/Output).

---

## 0. Working agreements for this project

- **Lab notes as we go** (§7): every phase ends with a written entry in
  `docs/lunar-maps/notes.md`, in the form of a paper's Methods/Results but with the technical
  detail a paper leaves out. A phase is not done until its notes are.
- **Heavy data on the biggest drive.** Anything over ~100 MB goes under `<drive>:/Data-LBL/lunar/`
  on whichever of **D:** or **F:** exists and has the most free space (this machine: F:,
  880 GB free; no D:). wara's `data-path.txt` lists the candidates; a `data_root()` helper
  picks among them at run time, so the same code works on both computers. Small products
  (< 100 MB) stay in `wara/planetary/data/` as now.
- **Dependencies are free to add but always optional.** Each goes into an extra
  (`pip install wara[lunar]`, `mcstudio[lunar]`), is imported lazily inside the function that
  needs it, and a missing one raises a message naming the extra. Base installs and the test
  suites run without them (tests that need one `importorskip`).
- **wara owns `LunarMap`** and the data reduction; mcstudio imports wara lazily, as
  `lunar_prospector.py` already does.
- **M3 is used as measured** — its own bands and published products; no synthetic camera.
- **A classroom beside the notes.** `docs/lunar-maps/classroom/` teaches each phase to the
  maintainer: a short lesson (the physics and the data, and what the phase found), a few
  scripts to write against the real archives, back-of-the-envelope calculations, and a quiz,
  with worked answers kept apart in `classroom/answers/`. A phase's lesson is written when
  its notes are; the aim is to know the data, the analysis and the physics well enough to
  defend every number in the notes without them.
- **Diviner and the magnetometer are in the fusion.** The other sensors of §3.7 are
  suggestions only and are not downloaded or used until the maintainer says so.

---

## 1. Where we start

| Have | Where | State |
|---|---|---|
| LP-GRS Level-3 RDR reader (512-ch accepted/rejected spectra, ephemeris, per 32 s) | `wara.planetary.lp` | Works; only DOY 016–031 of 1998 downloaded |
| LP-NS thermal/epithermal/fast time series + binning | `wara.planetary.ns` | Works |
| LP Level-5 abundances (Prettyman 2006, 2/5/20° equal-area) | `wara.planetary.abundance` | Works — the **target** of Obj. 1 |
| LOLA 4 ppd DEM | `wara.planetary.lola` | Works; only 4 and 16 ppd offered |
| 3D Moon, layer drape, region selection, summed spectrum | `wara/gui/planetary.py` | Works (Plotly globe, 0.35° mesh) |
| GCR → regolith → leakage → orbit → He-3 / BC-454 / BGO, all MCNP | `mcstudio.planetary`, `mcstudio.lunar_prospector` | Works; epithermal 3–6 %, thermal ~10 %, fast ×1.9 high |
| Per-element split of a gamma spectrum (PTRAC tags, `FT TAG`) | `mcstudio.ptrac_tags`, ex. 21 | Works — the basis of spectral unmixing |
| 3D tracks, heat maps, animations of a run (PyVista/VTK) | `mcstudio.ptrac_3d`, `ptrac_heatmap`, `ptrac_animation` | Works |
| Parallel MCNP | `mcstudio.parallel` | 200k GCR per composition ≈ 9 min on 32 cores |

Missing for Obj. 1: the full mission of RDR spectra, any reduction of them, a **BGO
spectrum model good enough to fit** (anticoincidence veto, spacecraft and crystal background,
per-element basis spectra), the inversion itself, and validation.

---

## 2. Data inventory (Phase 0 — readers that download, in wara)

All fetched by library functions (`download_*`, cached), never by hand. "Heavy" = goes to
`data_root()` on D:/F:.

| Dataset | Use | Source | Size |
|---|---|---|---|
| LP-GRS RDR, all days 1998-016 → 1999-212 | Obj. 1 input | PDS `lp-l-grs-3-rdr-v1/lp_2xxx/grs/` (reader exists) | ~4 GB, heavy |
| LP "reduced/special" maps: 0.5° Th, FeO, H; 2° Sm, Ti, K, Th hi/lo; 5° O, Si, Ti, Al, Fe, Mg, Ca, U, K, Th; thermal/epithermal/fast maps; 16-ch fast-neutron spectra; Rn/Po | Validation targets, priors | `pds-geosciences.wustl.edu/missions/lunarp/reduced/` (720×360 MSB int16, ×10) | ~100 MB |
| LP Level-1 CDF: 5° summed spectra, Th/K and NS count rates | Check of our reduction | `…/missions/lunarp/level1/*.cdf` | ~50 MB |
| LP magnetometer: surface-field vector maps (37 km, 0.25°), along-track 5-s field | Obj. 2 (§3.6) | PDS `LP-L-MAG-5-SURFACE-FIELD-MAP-V1.0` (doi 10.17189/1519726), `LP-L-MAG-4-LUNAR-FIELD-TS-V1.0`, via ODE | ~1 GB, heavy |
| LP + Kaguya combined crustal-field map (±65° lat, ~30 km) | Cross-check of the LP-only map | PDS "Lunar Crustal Magnetic Field Map" (Tsunakawa et al. 2015) | small |
| Kaguya GRS nuclide maps (K, Th, U; Ca) v1.0, SPA Th/K v2.0 | Obj. 2 | DARTS `sln-l-grs-5-nuclide-map-v1.0`, `-v2.0` (PDS3 .img/.lbl) | < 1 MB |
| Kaguya GRS line-intensity maps (Al, Ca, Fe, K, Mg, O, Si, Th, Ti, U; no background correction) | Obj. 2 | DARTS `sln-l-grs-5-gamma-ray-map-v1.0` | ~1.3 MB |
| Kaguya GRS summed spectra (4 periods) | Line energies and ratios | DARTS `sln-l-grs-3-eng-spectrum-v1.0` | 12 MB |
| LOLA 16/64/128 ppd + polar stereographic DEMs, slope | Obj. 2, 3D relief | PDS LOLA GDR (reader exists, extend) | 33 MB–2 GB, heavy above 16 ppd |
| Diviner: global bolometric temperature by local time, thermal-inertia (H-parameter) map, polar annual-maximum temperature and ice-stability depth | Regolith temperature for MCNP (§3.3); thermal-capture corrections and the ice prior for H (§2.3) | PDS Geosciences LRO Diviner GDR/Level 4 (Williams et al. 2017; Hayne et al. 2017) | ~1–5 GB, heavy |
| Chandrayaan-1 M3 Level-2 reflectance (85 bands, 460–2980 nm), global mode | Obj. 2 (§3.5) | PDS Imaging Node; tiles over study regions first, global mosaic after | 100s of GB–TB, heavy |
| Apollo/Luna/Chang'e-5 soil compositions | Ground truth | Literature tables (Lucey 2006 ch. 2, already in `docs/`) | small |
| Display base map: higher-resolution global albedo mosaic | Texture for 3D views only, not fused | USGS/LROC WAC global mosaic | ~1 GB, heavy |

Licence notes: DARTS asks for acknowledgement of the SELENE team/archive; PDS products are
cited by DOI. Every reader docstring states its citation, and the notes (§7) keep a
provenance table (URL, date fetched, size, SHA-256).

Papers to add to `docs/Planetary Nuclear Spectroscopy/Lunar prospector/` (open-access where
they are): Lawrence 2003 (LP-GRS reduction), Lawrence 2007 (Pixon Th), Lucey 2000
(FeO/TiO2), Kobayashi 2010, Yamashita 2010, Naito 2018 (Kaguya GRS), Elphic 2000 (Sm/Gd),
Gasnault 2001 (fast), Hood et al. 2001 and Tsunakawa et al. 2015 (crustal fields),
Blewett et al. 2011 (swirls), Wieczorek et al. 2012 (SPA impactor iron), Weiss et al. 2023
(Psyche magnetometer), Williams 2017 and Hayne 2017 (Diviner temperatures), Paige 2010
(Diviner cold traps), Siegler 2016 (ice-stability depth), Eke 2009 (polar H by Pixon), Pieters 2009 /
Green 2011 (M3). Already here and central: Prettyman 2006, Prettyman 2002 LLS, Lawrence
2000/2002/2006, Wilson 2018 (Pixon), Shkuratov 2005 (optical interpolation of LP-GRS).

---

## 3. Objective 1 — the maps from scratch

Strategy: **Lawrence's route first, Prettyman's second.** Th and K by peak analysis are the
shortest path to a map that can be checked; full-spectrum unmixing of all nine quantities is
the end state.

### 1.1 Reduce the RDR spectra (wara)
- Download the whole mission (heavy); a streaming reader (`LPGrsMission`) so 1.3 M spectra
  never sit in memory at once (parquet cache on the data drive).
- First establish what corrections the RDR already carries (Lawrence 2003 calls it "fully
  corrected"), then apply only what is missing, each as its own function with a diagnostic
  plot: live time, gain/offset drift on the 0.511, 1.46, 2.61, 6.13 MeV features per day,
  GCR normalisation (fast-neutron or > 8 MeV continuum as the monitor), altitude
  normalisation, orbit-phase split (100 / 40 / 30 km).
- Bin into the PDS equal-area pixel table (2°, 5°, 20°) so every comparison is pixel-for-pixel.
- **Accept:** our 5° summed spectra and Th/K window rates reproduce the Level-1 CDFs within
  statistics.
- **3D:** the mission's ground tracks on the globe coloured by time, altitude or GCR monitor;
  click a track segment → its spectra.

### 1.2 A BGO model worth fitting (mcstudio)
- **Anticoincidence as a veto:** BC-454 shield and crystal in one F8 with `FT8 PHL` (or PTRAC
  coincidence), so the model makes *accepted* and *rejected* spectra like the flight data.
- **Background:** GCR directly on a simplified spacecraft + the crystal itself (Bi/Ge/O
  activation and prompt lines), a separate MCNP run; a free-amplitude component later.
- **Per-element basis spectra:** the surface run tags every leaking photon by producing
  element and channel (capture / inelastic / decay) — `ptrac_tags` / `FT TAG` already do this.
- Non-isotropic detector source (from `orbit_flux`'s angular distribution) and the cascade
  run's error propagated into rates.
- **Accept:** modelled accepted spectrum for the five `REGIONS` matches flight in line
  positions, widths and ratios to a few %, continuum within ~10 %.
- **From phase A, to test:**
  - the energy-dependent low/high residual left by the RDR's solid-angle correction
    (Lawrence et al. 2004, eq. 6, with the cruise spectrum as background): 0.89 at
    1–3 MeV, 0.98 at 7–8 MeV, 1.13 below 0.6 MeV. Candidates are the cruise spectrum
    not being the orbital background's free-space limit, gamma rays that lunar
    neutrons make in the spacecraft, and the detector's angle-dependent efficiency;
  - the even part of the orientation response, which the spin flip cannot measure;
  - the spacecraft's own share of the 511 keV line.
- **3D:** the instrument (BGO in its BC-454 well, the He-3 tubes, a simplified bus) rendered
  in mcstudio's 3D view with tracks of vetoed vs accepted events.

### 1.3 Composition emulator
Per-pixel MCNP is impossible (~10⁴ pixels × 9 min). Instead:
- Library of ~60 compositions spanning the lunar range (Latin hypercube in FeO, TiO2, Al2O3,
  Th, H, Sm/Gd, **and regolith temperature from Diviner's range**), anchored on Apollo/Luna
  soils and lunar meteorites — ~9 h at 200k GCR on 32 cores; a `Study` sweep with reuse.
- Fit how each element's line yield and each neutron rate depend on a few transport
  parameters (macroscopic thermal absorption Σₐ, neutron number density, mean atomic mass, H,
  temperature) — Prettyman 2006's parameterisation, extended by temperature.
- **Accept:** leave-one-out prediction of line yields and neutron rates within 2 %.
- **3D:** a regolith cut-away with the GCR cascade (PTRAC tracks) for a highland and a mare
  soil side by side — where the neutrons are born, thermalise and leak.

### 1.4 Th and K maps (Lawrence 2000 route)
Peak fits on 2.61 / 1.46 MeV with wara's `peakfit` on the binned spectra → modelled
sensitivity → ppm. **Accept:** against PDS 2° Th and Prettyman Th, slope 1 ± 0.05, scatter at
the statistical level; landing-site soils within 1σ.

### 1.5 Neutron-derived quantities
Invert the neutron chain: Sm + Gd from thermal (Elphic 2000; replaces the `Gd = 3 Th`
assumption with the 2° Sm map), H from epithermal, mean atomic mass from fast (Gasnault
2001). Thermal rates use the **Diviner temperature of each pixel** (§3.3). Fix the fast ×1.9
with a double-pulse electronics model, or a documented empirical normalisation.

### 1.6 Full spectral unmixing (Prettyman 2006 route)
Per pixel: measured = Σ aᵢ Sᵢ(θ) + background, with θ the transport parameters from the
current abundances, the NS rates and the Diviner temperature; iterate to convergence. Oxide
closure and O by stoichiometry as constraints; full covariance out. **Accept:** MgO, Al2O3,
SiO2, CaO, TiO2, FeO, K, Th, U against Level-5 per pixel and against returned soils.

### 1.7 Low altitude, half degree
30-km phase, footprint PSF from geometry *and LOLA terrain* (§3.2), Jansson / Pixon
deconvolution (Wilson 2018). **Accept:** reproduce Lawrence half-degree Th and FeO; quote
resolution (target 45 → ~26 km for Th, as Wilson found).
- **3D:** the footprint as a cone from the spacecraft to the relief, the PSF draped on the
  ground, before/after deconvolution side by side.

Deliverable: `examples/NN_lp_maps_from_scratch.py`, maps with uncertainty layers, and the
validation section of the notes (scatter vs Level-5, residual maps, landing-site table).

---

## 4. Objective 2 — multisensor fusion

### 2.1 `LunarMap` (wara)
Values + uncertainty + **footprint/PSF** + grid (equal-area pixel table, equirectangular or
polar raster), with resample, reproject, convolve-with-PSF, mask, and `to_mesh()` for 3D.
Every dataset loads into it, so fusion, the GUI, comparisons and 3D all speak one type.

### 2.2 Topography — LRO LOLA
- **Physics:** spacecraft height above the *local terrain* across the footprint, not the
  sphere; relief of ±8 km against a 30 km orbit changes the solid angle by tens of percent.
  Feeds the response function and PSF (1.7).
- **Polar hydrogen:** LOLA-derived permanent shadow as a prior for H.
- **3D:** true relief (LOLA up to 128 ppd near the study regions) with adjustable vertical
  exaggeration; every composition layer drapes on it.

### 2.3 Temperature — LRO Diviner
- Thermal neutrons equilibrate with the regolith tens of centimetres down, where the
  temperature is near the diurnal mean, not the surface swing of 100–390 K. From Diviner's
  bolometric temperatures and H-parameter map, compute each pixel's mean temperature over the
  neutron-sampled depth (Hayne 2017 thermophysical model).
- That temperature enters MCNP (`tmp` on the regolith cells; free-gas today — approximation 5
  in `planetary-spectroscopy.md`) and is an emulator axis (1.3). Expect a few % on thermal
  rates (Lawrence 2006), largest at the poles, where it also changes the H inversion.
- **Use 1 — thermal-capture cross-section corrections.** The regolith temperature sets the
  Maxwellian of the thermal neutrons. That moves every capture rate the thermal count, and
  the capture gamma lines, depend on.
  - For 1/v absorbers (Fe, Ti, Cl, H…), the effective cross section scales as √(T₀/T).
  - For the non-1/v absorbers that dominate lunar thermal absorption, ¹⁵⁷Gd and ¹⁴⁹Sm, the
    0.03–0.1 eV resonances make the correction larger and not a simple power law.

  In practice:
  - Run MCNP at the Diviner temperature of each pixel: a `tmp` card plus Doppler-broadened
    cross sections at that temperature (NJOY/`makxsf`, or the nearest library
    temperatures).
  - Build the temperature dependence of the thermal rate and the capture-line yields into
    the emulator (1.3), so the Sm + Gd inversion (1.5) and the capture lines in the
    unmixing (1.6) are temperature-correct per pixel.
  - Quantify the effect pole to equator: ~100 K against ~250 K at depth.
- **Use 2 — fusion with the neutron spectrometer for hydrogen.** Water ice is stable only
  where the regolith stays cold:
  - at the surface where the annual maximum is below ~110 K (Paige et al. 2010);
  - at shallow depth over a wider area (the ice-stability depth; Siegler et al. 2016).

  From Diviner, make three maps: maximum surface temperature, the ice-stability depth, and
  the area fraction of cold traps per NS pixel. Then use them three ways:
  - **Test:** do LP epithermal deficits (excess H) concentrate where ice is stable? Correlate
    the epithermal rate against the cold-trap fraction within each pixel's footprint. This is
    the Lawrence et al. (2006) / Eke et al. (2009) question, answered here with Diviner.
  - **Prior:** in the H inversion (1.5) and the low-altitude deconvolution (1.7), let
    hydrogen beyond the solar-wind level (~50–150 ppm) concentrate in ice-stable sub-pixel
    areas instead of spreading evenly. Cold traps are km-scale, far below the 45–150 km
    footprint, so the prior acts through the area fraction convolved with the NS response,
    not through a pixel-by-pixel mask.
  - **Consistency:** the same temperature enters Use 1, so the thermal-neutron correction
    and the ice prior cannot contradict each other.
- **3D:** temperature draped on relief, animated over a lunation; polar cold traps in 3D, with
  the LP epithermal map and the ice-stability depth on the same polar terrain.

### 2.4 LP + Kaguya GRS
- Kaguya's Ge (~0.2 % resolution) separates lines that BGO (~10 %) blends — U, Fe 7.6/7.65, Ti.
- Cross-calibrate on shared quantities (Th, K, U; Fe/Ti/Si/O intensities) at matched
  resolution; quantify each map's bias.
- **Joint inversion:** one abundance field, two forward operators (each instrument's PSF,
  altitude, noise) — better S/N than either, and Kaguya's line ratios as priors in 1.6.
- Caveat: Kaguya v1.0 is labelled preliminary and its intensity maps carry no background
  correction — use them for shape and ratios, not absolute levels.

### 2.5 Imaging spectroscopy — Chandrayaan-1 M3
Used as measured (Level-2 reflectance, photometrically and thermally corrected).
- From its own bands: FeO by a Lucey-type 750/950 nm parameter, the 1 and 2 µm band
  depths and centres (pyroxene vs olivine), integrated band depth, maturity. TiO2 needs the
  near-UV (Lucey's 415/750 ratio), below M3's range, so M3 TiO2 is weak: it gets the
  visible slope with an honest error, and GRS TiO2 stays the reference.
- **Calibrate optical against nuclear** at the GRS footprint (optical sees microns and is
  maturity-biased; gamma sees decimetres) — the residual map is itself a science product.
- **Downscale GRS FeO with M3 covariates** under a hard constraint: the fine map, convolved
  with the GRS PSF, must reproduce the measured map within error (constrained
  regression-kriging, or Bayesian with a forward PSF operator). Prior art to beat: Shkuratov
  2005. Output: FeO at a few km with uncertainty.
- Th has no optical proxy: sharpen it by deconvolution (1.7) and geologic units.
- **3D:** M3 colour composites (e.g. 1 µm, 2 µm, maturity) on relief; a spectral-cube view
  of a study region (x, y, wavelength) with a draggable wavelength slice.

### 2.6 Magnetometer — Lunar Prospector MAG (the lunar counterpart of Psyche's)
Psyche carries two triaxial fluxgates on a 2.15 m boom as a gradiometer (Weiss et al. 2023).
The closest lunar data is on **the same spacecraft as the GRS**: LP's triaxial fluxgate on its
boom, with the electron reflectometer. Its Level-4 surface-field maps (37 km, 0.25°) and the
LP+Kaguya crustal-field map are what we use. The field does not change a gamma-ray count, so
here fusion means **explaining and correcting the other maps**, not sharpening them:
- **Swirls:** crustal fields shield the surface from the solar wind, so swirls (Reiner Gamma
  and others) are optically immature. |B| becomes a covariate/mask in the M3-vs-GRS
  calibration (2.5) so a maturity anomaly is not read as composition.
- **Hydrogen:** compare neutron-derived H with |B| — shielded ground should hold less
  solar-wind hydrogen.
- **Metal from impactors:** the strongest anomalies (northern SPA, basin antipodes) are
  attributed to impactor iron (Wieczorek 2012). Joint analysis of |B| with GRS FeO, Th and the
  fast-neutron mean atomic mass is the Psyche question — metallic iron and remanence — asked
  of the Moon.
- **3D:** field vectors and field lines (streamlines of the map's potential-field
  continuation) above the relief, coloured by |B|, with swirls visible under them.

### 2.7 Other sensors — suggestions only, not used yet

| Sensor | What it would add |
|---|---|
| Chandrayaan-2 CLASS (XRF) | Mg, Al, Si, Ca, Fe of the top microns — the GRS quantities measured independently |
| GRAIL | Crustal density/porosity → regolith density in the MCNP model |
| LRO LEND | Collimated epithermal neutrons → H at higher resolution than LP-NS |
| LROC WAC multispectral | Near-UV for TiO2 (Sato 2017), where M3 is weak |
| Diviner Christiansen feature | Silica — the hosts of silicic Th (Compton–Belkovich) |
| Mini-RF / Earth radar | Regolith depth and rocks → layering of the MCNP regolith |

### Validation for fusion
Hold out landing sites and half the Kaguya pixels; check that the fused map, degraded back to
each instrument's PSF, still matches that instrument; compare spatial power spectra so
"sharper" is not just "noisier".

---

## 5. Objective 3 — features

### High-quality 3D, both packages
Two engines, each where it is strong:
- **PyVista/VTK** (already mcstudio's) for publication renders and the heavy views: real
  relief meshes from LOLA with level of detail, physically based lighting and a sun direction
  (hillshade that matches a real illumination), multiple draped layers with opacity, orbit
  tracks, footprint cones, field lines, regolith cut-aways with MCNP tracks, the M3 cube.
  Off-screen rendering to 4K PNG/PDF and MP4 fly-overs for the article (`render_figure()`,
  `fly_over()`). An optional `wara[3d]` extra brings it to wara.
- **Plotly** (wara's GUI today) for the interactive globe, upgraded: relief mesh, layer stack,
  orbit tracks and field-vector overlays, so the GUI stays light where PyVista is not
  installed.
Each 3D item listed under the phases above is a library function first (§0), with a GUI
control second.

### wara (data, maps, GUI)
- Readers: LP reduced/special products, Level-1 CDF, LP MAG maps and time series, Kaguya PDS3
  .img/.lbl and spectra, LOLA higher ppd + polar, Diviner, M3 tiles. `data_root()` for the
  heavy ones. Optional extras: `cdflib`, `rasterio`, `spectral`, `pyvista`, `scikit-learn`,
  `pyarrow` — all lazy.
- `LunarMap` (2.1) and the reduction pipeline (1.1) as library code with examples and docs.
- Planetary tab:
  - **Layer stack** instead of one dataset dropdown: several maps, opacity, blend, hillshade.
  - **RGB composite** (e.g. Th/FeO/|B|) and **2D projections** (equirectangular, Mollweide,
    polar stereographic) beside the globe — poles cannot be read on a sphere.
  - **Map-vs-map scatter** with linked brushing to the globe (LP FeO vs M3 FeO, LP vs Kaguya
    Th, |B| vs maturity).
  - **Profile tool** along a great circle: composition + topography + |B|.
  - **Pixel inspector:** click a pixel → its binned spectrum, the fitted components (1.6),
    the abundances with errors, and every other layer's value.
  - Landing-site markers carrying returned-sample compositions.
  - Reduction diagnostics: gain drift, GCR monitor, altitude.

### mcstudio (forward model, Build/Output tools — no new tab)
- Planetary chain: anticoincidence veto, spacecraft/crystal background run, per-element basis
  spectra, angular detector source, error propagation, emulator (`Study` sweeps),
  terrain-aware altitude, Diviner temperature as a `Regolith` input.
- Build: "Lunar soil at (lat, lon)" from any map layer (LP, Kaguya, fused) into the material
  library, with its Diviner temperature.
- Output: simulated-vs-flight spectrum overlay and the per-element stacked spectrum as plot
  options; the `report` table in the Output tab; the cascade cut-away in the 3D pane.
- A `mcstudio → wara` bridge (like ex. 42/43) so a simulated orbital spectrum opens in wara's
  spectrum and peak-fit tools.

---

## 6. Order of work

| Phase | Content | Depends on | Rough size |
|---|---|---|---|
| 0 | `data_root()`, readers + downloads (§2), `LunarMap`, notes skeleton | — | 1 week |
| A | 1.1 reduction, checked against Level-1; ground-track 3D — **done 2026-12-13**: RDR lacks the orientation correction (measured from the spin flip); Level-1 reproduced in the high periods | 0 | 1–2 weeks |
| B | 1.4 Th/K maps from peak analysis — **built 2026-12-13, scale open**: line fits with a modelled sensitivity; scatter statistical, but 0.75× the PDS scale for Th and K (Kaguya: 0.86× ours). Closes with 1.2's BGO model | A, existing BGO model | 1 week |
| C | 1.2 BGO model (veto, background, basis spectra); instrument 3D — **done 2026-12-14**: veto and fitted phototubes reproduce the ground calibration; the spin-flip asymmetry predicted with no flight data fitted (0.6–4 MeV); per-producer bases; the full instrument moves phase B's scale by only 2–7 % | — (parallel with A) | 2 weeks + runs |
| D | 2.3 Diviner temperature (Use 1: thermal-capture corrections in MCNP and the emulator; Use 2: ice-stability maps and the H fusion test), then 1.3 emulator (≈ 9–12 h MCNP) and 1.5 neutron inversions — **done 2026-12-14**: thermal pumping +41 K at the equator; 36-entry library, LOO 0.7–2.5 % (lines, continua, fast and epithermal) and 3.5–5 % (thermal, captures); MCNP predicts LP-NS's thermal and epithermal rates to 5 %; Sm and H maps | C | 2–3 weeks |
| E | 1.6 full unmixing + validation — **done 2026-12-14**: closure scale s = 0.995 (MCNP's absolute scale verified); Th, K, FeO mapped (r 0.79–0.97 against Level 5); each map's zero is undetermined by the spectra (Th, K anchored as Prettyman did); U tied to Th. Open: the 2.614 MeV photopeak puts Th's contrast at 0.76× Level 5 (as phase B did), the full fit at 1.00×; the difference is a 0.75–1.4 MeV excess that follows Σₐ (partly line width; ENDF/B-VII/VIII Ca-40 and Mg-24 capture photons are wrong, fixing them moves highland Th +0.5 ppm but not the scale) (E06). Phases C–E rebuilt with Ca alone from ENDF/B-VI (mcstudio `CAPTURE_PHOTON_TABLES`; ENDF/B-VI Mg lacks real inelastic lines): Th's and CaO's zeros improve, FeO/MgO/SiO₂/Al₂O₃ are the best of three chains, Th unchanged; open: Mg's neutron scattering (⟨A⟩), TiO₂. ENDF/B-VIII Ti-48 capture lines wrong too (TiO₂ 1.53 → 0.57 with ENDF/B-VI Ti capture). The 0.75–1.4 MeV excess is a low-energy tail on every lunar line: a 30–40 % tail removes it and makes the photopeak's Th agree with the full fit's (α 0.86–0.98), at 1.2–1.3× Level 5's contrast; its physical source is open. **main now uses ENDF/B-VI Ti capture and the (0.4, 0.3 E) tail** (maintainer, 2026-12-15): one Th scale, χ² 1.0516, contrasts 1.2–1.7× Level 5; next step (deferred; notes 2026-12-15, ~4–5 h): GRS packaging and housing in mcstudio, refit tubes, rebuild basis, rescan the tail | B, D | 2 weeks |
| F | 2.2 LOLA + 1.7 low-altitude deconvolution; relief 3D | A | 1–2 weeks |
| G | 2.4 Kaguya cross-calibration / joint inversion | E | 1–2 weeks |
| H | 2.5 M3 products and FeO downscaling | E, M3 tiles | 2–3 weeks |
| I | 2.6 magnetometer: swirl mask, H and Fe correlations; field-line 3D | 0, E, H | 1–2 weeks |
| — | Obj. 3 GUI and 3D items alongside the phase that produces their data | | |

First visible result: phase B — a Th map made by us beside the PDS one, on the 3D globe.

## 7. Lab notes (for the article or proposal)

`docs/lunar-maps/notes.md`, written at the end of every phase (and when something fails),
organised like a paper:

1. **Data** — every product: source URL, PDS ID/DOI, date fetched, size, SHA-256, where it
   lives, the reader that loads it.
2. **Methods** — per phase: the physics, the equations, the parameter values and why, MCNP
   decks (path + commit), nps, libraries (ENDF/B-VII.1 `.80c`), run times and cores, software
   versions; what was tried and abandoned, and why.
3. **Results** — numbers with uncertainties, tables, figures. Every figure comes from a script
   in `analysis/lunar/` and is saved at 300 dpi PNG + PDF under `docs/lunar-maps/figures/`,
   with its caption written in the notes beside it.
4. **Validation** — the acceptance test of each phase, passed or not, with the numbers.
5. **Discussion seeds** — limitations, surprises, what a proposal could ask for next.
6. **References** — full citations, keyed to the PDFs in `docs/`.

Dated entries, in the past tense, precise enough that a reader could repeat the work.

## 8. Decisions taken (2026-12-13)

1. Heavy data on D: or F:, whichever has more free space; `data-path.txt` is the guide.
2. Any dependency may be added, always as an optional extra.
3. wara owns `LunarMap` and the reduction.
4. M3 is used as measured; no simulated Psyche-band camera — so the filter-curve vs
   Gaussian-band question no longer arises.
5. Diviner provides regolith temperature; the LP magnetometer joins the fusion as the lunar
   counterpart of Psyche's; the other sensors stay suggestions.
6. 3D visualisation wherever it says something a map cannot.
7. Lab notes kept as we go (§7).

## 9. Risks

- **The flight spectrum is mostly spacecraft.** If the background model (1.2) cannot reach a
  few %, unmixing of the weak lines (Mg, Al, Ca) fails; Th, K, Fe, Ti, O survive. Fallback: an
  empirical background component fitted globally, as Prettyman did.
- **The RDR may already carry corrections**; 1.1 must establish what is in it first.
- **M3 volume** is hundreds of GB to TB for full coverage: study-region tiles first, a
  downsampled global mosaic after.
- **M3 TiO2 is weak** (no near-UV); GRS stays the TiO2 reference.
- **The magnetometer explains rather than sharpens:** its value is in corrections and joint
  science, which should be said plainly in the article.
- **Fast neutrons ×1.9** feed mean atomic mass; until 1.5 fixes it, that constraint is
  normalised empirically and flagged.
