# Lunar maps

`wara.planetary` reads the orbital datasets used to map the Moon's surface
composition, and gives every one of them the same type: {class}`~wara.planetary.LunarMap`.
A map is either a **raster** (regular lon/lat cells) or an equal-area
**pixel table** (Lunar Prospector's native form). Either way it is stored with
longitude −180…180 east, rasters south-up, and carries its unit, a sigma
array when the archive gives one, the instrument footprint, the source URL
and the citation to use.

```python
from wara.planetary import read_special, read_kaguya

th_lp = read_special("thoriumhd")     # LP-GRS, 0.5° pixels, ppm
th_kg = read_kaguya("nuclide_Th")     # Kaguya GRS, 1° raster, ppm
th_lp.sample(-20.0, 10.0)             # value at (lon, lat)
result = th_lp.compare(th_kg, template=read_special("thoriumhigh"))
result["slope"], result["r"]
```

## Readers

| Function | Dataset | Archive |
|---|---|---|
| `read_special(stem)` | LP reduced/"special" products: neutron rates, Th/K/Fe/Ti/Sm/H maps, fast-neutron spectra, Rn/Po (`LP_SPECIAL` lists all 24) | PDS Geosciences |
| `read_level1_spectra(period)`, `read_level1_rates(period)` | LP-GRS Level-1 binned spectra (512 channels, accepted/rejected) and the team's Th/K/neutron rates | PDS Geosciences (CDF; needs `cdflib`) |
| `read_kaguya(key)` | Kaguya GRS nuclide maps (K, Th, U, Ca) and line-intensity maps | JAXA DARTS (PDS3) |
| `read_lp_mag(component)` | LP magnetometer field at 37 km, 0.25° | PDS PPI |
| `read_crustal_field(component)` | LP + Kaguya crustal field at 30 km, 65°S–65°N (Hood et al. 2021) | PDS PPI |
| `tbol_cube()`, `diurnal_maps()` | Diviner bolometric temperature in 0.5° × 0.25 h local-time bins; diurnal mean/min/max | PDS Geosciences |
| `lola_map(ppd, lat, lon)` | LOLA elevation at 4–128 pixels/degree, windowed by memory map | PDS Geosciences |
| `search_m3`, `download_strip`, `open_envi`, `strip_points` | Moon Mineralogy Mapper L2 reflectance strips | PDS Imaging (ODE search) |

The Kaguya nuclide labels state `true = stored × scale − offset`, and the data
bear that sign out (with `+` the highland thorium floor would sit at 1.9 ppm).
`read_kaguya` applies it; pass `offset_sign=1.0` to compare.

LP-MAG bins with neither a value nor a sample are stored as an exact 0. The
reader returns them as NaN: the map covers only about 30 % of the Moon.

## Where the data go

Small products are cached in the package's `planetary/data/` folder. Heavy
ones (the LP-GRS mission, Diviner, LOLA at 64 ppd and above, M3) go to
`data_root()`. It uses the `WARA_LUNAR_DATA` environment variable if that is
set. Otherwise it takes whichever root has the most free space, choosing
among the ones listed in `data-path.txt` and `D:/Data-LBL`/`F:/Data-LBL`.

## Comparing and regridding

* `to_raster(deg)` gives an area-weighted block mean when `deg` is a whole
  multiple of the cell size, and centre sampling otherwise.
* `to_pixels(template)` averages a raster onto another map's equal-area
  pixels.
* `smoothed(fwhm_km)` applies a Gaussian of fixed ground width, which is used
  to bring a sharp map down to a gamma-ray footprint before comparing.
* `compare(other, template)` returns the paired values, an area-weighted
  linear fit, `r` and the rms difference.
* `save`/`load` write and read `.npz`.

## Plots

`plot_map(m, projection=...)` draws one map in an `equirect`, `mollweide`,
`north` or `south` projection, with optional LOLA hillshade and landmarks.
`gallery` lays out several maps, and `scatter_compare` draws a
`compare` result as an area-weighted density with its fit line.

## 3D (optional)

With PyVista installed (`pip install wara[3d]`), `wara.planetary.render3d`
draws any map on the LOLA relief. All of these render off screen, so they
also work on a machine without a display.

* `render_globe(layer, relief, exaggeration, view=(lon, lat))` renders a
  sunlit globe to a PNG.
* `field_vectors(east, north, radial)` turns the crustal field into arrow
  glyphs to add to the globe.
* `terrain_block` gives a regional block, for example an M3 strip on
  LOLA relief.

The example `examples/planetary/example_lunar_maps.py` runs the whole chain.

## The whole LP-GRS mission, and its reduction

The RDR is 512 daily products holding 1 252 234 spectra of 32 s each.
`build_mission_cache()` reads them once, in about 3 minutes, into
`<data_root>/lp_grs_rdr/mission/`. `LPGrsMission.open()` then opens the cache.
Its per-record table (time, position, altitude, dead time) is in memory, and the
2.6 GB of spectra stay a read-only memory map. `mission.period("high1")` selects
one of the team's three periods. The spin flip at `t = 278.5` d and the orbit
lowering at `t = 352.802` d separate `high1`, `high2` and `low`.

`PixelTable` bins spectra into equal-area pixels. Use
`PixelTable.from_level1()` for the team's 1 790-pixel 5° table, or
`PixelTable.regular(deg)` for any other size.

`wara.planetary.lp_reduce` checks what the RDR already carries:

* gain, from daily line centroids with `daily_lines`;
* cosmic-ray normalisation, from `daily_windows` on the polar 6.13 MeV rate;
* altitude, with `moon_solid_angle` and `height_factor`.

`compare_level1` reproduces the team's Level-1 5° spectra pixel by pixel.

The RDR is **not** corrected for spacecraft orientation: Lawrence et al. (2004)
applied their latitude correction only to the energy-band Th and Fe analyses.
Before the spin flip the north reads low, because gamma rays from the Moon
cross the thick part of the anticoincidence shield there, and the south reads
high; after the flip, the reverse. The flip
reversed the response, so at the same pixel `ln(high1/high2)` measures the odd
part of the response with the surface cancelled. `fit_orientation` fits that
part in energy bands. `reduce_pixels(mission, bounds, energy, orientation)`
then gives orientation-corrected mean spectra per pixel, with errors from the
record-to-record spread.

```python
from wara.planetary import (LPGrsMission, PixelTable, energy_scale,
                            fit_orientation, reduce_pixels)
m = LPGrsMission.open()
table = PixelTable.from_level1()
R = fit_orientation(m, table.bounds, energy_scale())
red = reduce_pixels(m, table.bounds, energy_scale(), R, ("high1", "high2"))
th, th_err = red.window(2.4, 2.8)
```

`examples/planetary/example_lp_reduction.py` runs these steps. Do not
combine the low-altitude phase with the high one yet. The RDR's altitude
correction assumes that the rate above the cruise spectrum scales with the
Moon's solid angle; at the same pixels the corrected low/high ratio still
depends on energy (0.89 at 1-3 MeV, 0.98 at 7-8 MeV), so that model leaves a
residual.

In the Planetary tab, the orbit path can be coloured by time, altitude, GCR
monitor or dead time. The values come from `track_colour`.

## Th and K from the spectra

`wara.planetary.lp_lines` turns the reduced spectra into Th and K abundances,
one gamma-ray line per element, after Lawrence et al. (2000).

**The line.** Each line is a Gaussian on a polynomial continuum: 2.614 MeV
(208Tl) for Th, fitted over 2.40-2.95 MeV, and 1.461 MeV (40K) for K, over
1.25-1.95 MeV, with the Mg 1.369 and Si 1.779 lines free beside it. The other
lines of the Th and U chains (228Ac, 214Bi) are part of the Th template, with
U at `Th / 3.7`. Where each line sits and how wide it is (`LineShape`) is
measured once, by `fit_shape` on the `contrast` spectrum: the data's own
Th-rich pixels minus its Th-poor ones. After that every abundance is linear in
the counts, so each element is one row dotted into a spectrum
(`abundance_rows`). The K row subtracts what the pixel's own Th puts under the
K line.

**The sensitivity.** Counts per 32 s per ppm are computed, not fitted. The
three factors:

* the line flux at the spacecraft, from Lawrence et al. (2000), eq. A5
  (`surface_line_flux`);
* the decay data in wara's `Natural_radiation.csv`, and NIST attenuation for a
  representative lunar soil (`mass_attenuation`, `LUNAR_SOIL`);
* the BGO's photopeak area from an MCNP model of the instrument
  (`photopeak_area`, `BGO_PHOTOPEAK`).

**The maps.** `line_abundances` takes the mission and a pixel table and runs
the whole chain. It averages each row over the 32-s records of every pixel
with `lp_reduce.project_pixels`. The errors come from the record spread and
keep the covariance between channels.

```python
from wara.planetary import (LPGrsMission, energy_scale, fit_orientation,
                            line_abundances, read_level1_spectra, read_special)
m, E = LPGrsMission.open(), energy_scale()
R = fit_orientation(m, read_level1_spectra("high1").bounds, E)
res = line_abundances(m, read_special("thoriumhigh").bounds, E, R)
th_map, k_map = res.as_map("Th"), res.as_map("K")
```

**The full instrument, by latitude.** `BGO_PHOTOPEAK` is the bare crystal in an
isotropic flux. From orbit, the uncollided line flux comes from the lunar disc,
whose direction to the GRS axis follows latitude. The flight instrument also has its
anticoincidence shield and phototubes. `GRS_LINE_AREA` holds the photopeak area of
that full model (MCNP, veto at 55 keV, tubes fitted to the ground calibration),
averaged over the disc and over the two spin orientations. `direction_factor`
divides it by the isotropic area: 0.98 (Th) and 0.99 (K) at the equator, and 0.93
and 0.94 at the poles. `line_abundances(..., direction=True)` applies it per pixel
through `with_direction`. That is exact for K too, whose row subtracts Th's chain
lines at their own factor.

```python
full = line_abundances(m, read_special("thoriumhigh").bounds, E, R, direction=True)
```

**The instrument's own K.** 40K in the instrument adds the same 1.461 MeV
rate everywhere. `instrumental_k` measures it from the map itself. Lunar K and Th
lie on one line, fixed by the Apollo soils and the feldspathic meteorites
(`SOIL_TH_K`). The map's own K-Th line has the same slope and a higher intercept,
and the difference is the instrument. Pass another map of the same pixels as
`rank` (for example the PDS Th): the line is then fitted through group means, which
avoids the flattening a fit on noisy Th suffers. On LP the offset is 150-180 ppm.

```python
offset, _, _ = L.instrumental_k(res.th, res.k, rank=pds_th)
k = res.k - offset
```

On the 2° pixels the scatter against the PDS maps is at the statistical level
(0.34 ppm Th per pixel). The modelled sensitivity puts both Th and K at about
0.75 times the published maps (0.78 and 0.69 with `direction=True`). That scale is an open result of the lunar-maps
project, not a setting; see its notes. `examples/planetary/example_lp_line_abundances.py`
runs these steps.

## Below the surface: temperature, ice, and the composition emulator

**Temperature at depth.** Thermal neutrons live tens of centimetres down, below the
diurnal skin (~5 cm), where the regolith's temperature no longer swings with the day.
`diviner.depth_temperature` gets it from Diviner's surface curve without solving the
heat equation. Below the skin no heat flows on average, so the lunation mean of the
Kirchhoff transform F(T) = ∫k dT/k_c is conserved with depth. The radiative
conductivity term (Hayne et al. 2017, χ = 2.7) makes F rise faster than T. The hot day
therefore pushes heat down more easily than the night pulls it back, and the
temperature at depth sits above the surface mean: by ~40 K at the equator ("thermal
pumping"). `subsurface_maps` adds four maps to `diurnal_maps`:
- `depth`, the temperature below the skin;
- `pumping`, depth minus the surface mean;
- `ice_depth`, the depth below which water ice is stable (110 K; `ice_depth`);
- `cold_fraction`, the share of 0.5° bins per 2° pixel whose maximum stays below 110 K.

The GCP averages each local-time bin over all seasons, so near the poles its maximum
understates the annual one. The ice maps are for the diurnal cycle only.

```python
from wara.planetary import subsurface_maps
m = subsurface_maps()                 # Diviner GCP on the data drive
t_neutrons = m["depth"]               # what a thermal neutron sees, K
```

**The composition emulator.** A cascade MCNP run takes minutes; a map has ~10⁴
pixels. `lp_emulator` holds the alternative Prettyman et al. (2006) used:
- `design` builds a library of compositions spanning the lunar range: a Latin
  hypercube in FeO, TiO2, Al2O3, Th, Sm/Th, H and temperature, with the oxides tied as
  lunar rocks tie them, plus six anchor soils;
- MCNP runs the library once;
- `Emulator.fit` learns how each output depends on five transport parameters,
  computed in microseconds by `transport_parameters`:
  - the macroscopic thermal absorption Σₐ (cm²/g);
  - the scatter-weighted mean atomic mass ⟨A⟩;
  - H (ppm);
  - the temperature at depth;
  - the share of Σₐ that Gd and Sm carry (`ree_share`). Their resonances sit inside
    the thermal Maxwellian, so the same Σₐ at 2200 m/s absorbs a real thermal field
    less when they carry it.

  ln(output) is linear in ln Σₐ, ⟨A⟩, ln(H + 10), ln(H + 10)², ln(T/250) and the REE
  share. The features were chosen by leave-one-out (`FEATURE_NAMES`).

The outputs are the three LP-NS rates and each element's photon yield per unit
abundance. `Emulator.leave_one_out` predicts each composition from the others.

`invert_neutrons` inverts the thermal and epithermal rates of each pixel for Sm (with
Gd = 1.25 Sm) and H, given the rest of the composition. Two equations in two unknowns,
solved by Newton's method with a backtracking line search, inside the library's range.

```python
from wara.planetary import lp_emulator as E
entries, params, outputs = E.load_library(data_root("mcnp/phaseD/emulator"))
em = E.Emulator.fit(params, {k: outputs[k] for k in ("thermal", "epithermal", "fast")})
sm_h = E.invert_neutrons(em, thermal, epithermal, base_params, temperature)
```

`examples/planetary/example_lunar_emulator.py` runs these steps.
