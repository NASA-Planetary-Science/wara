"""Planetary gamma-ray / neutron spectroscopy tools for WARA.

This subpackage hosts the data-visualization and analysis tools for NASA
planetary missions that carried gamma-ray and/or neutron spectrometers. The
first mission being wired in is **Lunar Prospector** (LP-GRS).

Step 1: a self-contained 3D Moon rendered with the correct latitude/longitude
coordinate system (:mod:`wara.planetary.moon`).
Step 2: search/download/read LP-GRS products from the NASA PDS and select/sum
spectra by date, (lat, lon), altitude, ... (:mod:`wara.planetary.lp`).
Step 3: the derived maps that go with them — elemental abundances
(:mod:`wara.planetary.abundance`), LOLA topography (:mod:`wara.planetary.lola`),
and the LP-NS neutron counts (:mod:`wara.planetary.ns`).
Step 4: one map type for every lunar dataset, :class:`LunarMap`
(:mod:`wara.planetary.lunarmap`), with readers for the LP reduced products,
LP Level-1 spectra, Kaguya GRS, the LP/Kaguya crustal field, Diviner and M3,
2D map views (:mod:`wara.planetary.mapplot`) and, with PyVista installed,
3D globes and terrain (:mod:`wara.planetary.render3d`, imported on use).
Step 5: the whole LP-GRS mission as one memory-mapped array
(:mod:`wara.planetary.lp_mission`) and the reduction checks and
corrections of the RDR, orientation included (:mod:`wara.planetary.lp_reduce`).
Step 6: Th and K maps by line analysis with a modelled sensitivity
(:mod:`wara.planetary.lp_lines`).
"""
from .abundance import (
    ABUNDANCE_ELEMENTS,
    ABUNDANCE_RESOLUTIONS,
    LP_ABUNDANCE_BASE_URL,
    abundance_grid,
    download_abundance,
    read_abundance,
)
from .datadir import data_root
from .diviner import (
    cold_fraction,
    depth_temperature,
    diurnal_maps,
    download_gcp,
    ice_depth,
    kirchhoff,
    local_time_curve,
    subsurface_maps,
    tbol_cube,
)
from .kaguya import KAGUYA_PRODUCTS, download_kaguya, read_kaguya
from .lola import (
    LOLA_BASE_URL,
    LOLA_RESOLUTIONS,
    download_lola_dem,
    elevation_grid,
    lola_map,
    read_lola_dem,
)
from .lp import (
    LOW_ALTITUDE_START,
    LP_DATA_DIR,
    LP_DOCUMENTS,
    LP_GRS_BASE_URL,
    LP_METADATA_CSV,
    LP_MISSION_PAGE_URL,
    LPGrsDay,
    LPGrsProduct,
    build_orbit_metadata,
    download_products,
    doy_to_date,
    fetch_document,
    filter_products,
    list_grs_products,
    load_orbit_metadata,
    read_grs_day,
)
from .lp_level1 import read_level1_rates, read_level1_spectra
from .lp_lines import (
    LineAbundances,
    abundance_rows,
    line_abundances,
    surface_line_flux,
)
from .lp_mag import read_crustal_field, read_lp_mag, read_lp_mag_vector
from .lp_mission import (
    PERIODS,
    LPGrsMission,
    PixelTable,
    build_mission_cache,
    energy_scale,
    track_colour,
)
from .lp_reduce import (
    compare_level1,
    fit_orientation,
    height_factor,
    line_centroid,
    moon_solid_angle,
    project_pixels,
    reduce_pixels,
)
from .lp_special import LP_SPECIAL, read_fast_spectra, read_special
from .lunarmap import LunarMap
from .m3 import download_strip, grid_points, open_envi, search_m3, strip_points
from .mapplot import gallery, plot_map, scatter_compare
from .moon import (
    LUNAR_LANDMARKS,
    R_MOON_KM,
    default_texture_path,
    graticule_traces,
    load_texture_intensity,
    lonlat_to_xyz,
    moon_figure,
    sphere_mesh,
    xyz_to_lonlat,
)
from .ns import (
    NS_BASE_URL,
    NS_CADENCES,
    NS_EPOCH,
    NS_KINDS,
    NS_PHASES,
    NS_PRODUCTS,
    NS_STATISTICS,
    LPNsData,
    NSProduct,
    continuous_doy,
    download_ns,
    neutron_bins,
    neutron_map,
    ns_product,
    read_ns,
    region_stats,
    zonal_profile,
)

__all__ = [
    "ABUNDANCE_ELEMENTS",
    "ABUNDANCE_RESOLUTIONS",
    "KAGUYA_PRODUCTS",
    "LOLA_BASE_URL",
    "LOLA_RESOLUTIONS",
    "LOW_ALTITUDE_START",
    "LP_ABUNDANCE_BASE_URL",
    "LP_DATA_DIR",
    "LP_DOCUMENTS",
    "LP_GRS_BASE_URL",
    "LP_METADATA_CSV",
    "LP_MISSION_PAGE_URL",
    "LP_SPECIAL",
    "LUNAR_LANDMARKS",
    "NS_BASE_URL",
    "NS_CADENCES",
    "NS_EPOCH",
    "NS_KINDS",
    "NS_PHASES",
    "NS_PRODUCTS",
    "NS_STATISTICS",
    "PERIODS",
    "R_MOON_KM",
    "LPGrsDay",
    "LPGrsMission",
    "LPGrsProduct",
    "LPNsData",
    "LineAbundances",
    "LunarMap",
    "NSProduct",
    "PixelTable",
    "abundance_grid",
    "abundance_rows",
    "build_mission_cache",
    "build_orbit_metadata",
    "cold_fraction",
    "compare_level1",
    "continuous_doy",
    "data_root",
    "default_texture_path",
    "depth_temperature",
    "diurnal_maps",
    "download_abundance",
    "download_gcp",
    "download_kaguya",
    "download_lola_dem",
    "download_ns",
    "download_products",
    "download_strip",
    "doy_to_date",
    "elevation_grid",
    "energy_scale",
    "fetch_document",
    "filter_products",
    "fit_orientation",
    "gallery",
    "graticule_traces",
    "grid_points",
    "height_factor",
    "ice_depth",
    "kirchhoff",
    "line_abundances",
    "line_centroid",
    "list_grs_products",
    "load_orbit_metadata",
    "load_texture_intensity",
    "local_time_curve",
    "lola_map",
    "lonlat_to_xyz",
    "moon_figure",
    "moon_solid_angle",
    "neutron_bins",
    "neutron_map",
    "ns_product",
    "open_envi",
    "plot_map",
    "project_pixels",
    "read_abundance",
    "read_crustal_field",
    "read_fast_spectra",
    "read_grs_day",
    "read_kaguya",
    "read_level1_rates",
    "read_level1_spectra",
    "read_lola_dem",
    "read_lp_mag",
    "read_lp_mag_vector",
    "read_ns",
    "read_special",
    "reduce_pixels",
    "region_stats",
    "scatter_compare",
    "search_m3",
    "sphere_mesh",
    "strip_points",
    "subsurface_maps",
    "surface_line_flux",
    "tbol_cube",
    "track_colour",
    "xyz_to_lonlat",
    "zonal_profile",
]
