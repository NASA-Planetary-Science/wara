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
