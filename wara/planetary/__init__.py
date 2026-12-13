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
from .diviner import diurnal_maps, download_gcp, local_time_curve, tbol_cube
from .kaguya import KAGUYA_PRODUCTS, download_kaguya, read_kaguya
from .lola import (
    LOLA_BASE_URL,
    LOLA_RESOLUTIONS,
    download_lola_dem,
    elevation_grid,
    lola_map,
    read_lola_dem,
)
from .lp_level1 import read_level1_rates, read_level1_spectra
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
    reduce_pixels,
)
from .lp_mag import read_crustal_field, read_lp_mag, read_lp_mag_vector
from .lp_special import LP_SPECIAL, read_fast_spectra, read_special
from .lunarmap import LunarMap
from .m3 import download_strip, grid_points, open_envi, search_m3, strip_points
from .mapplot import gallery, plot_map, scatter_compare
from .lp import (
    LP_DATA_DIR,
    LP_DOCUMENTS,
    LP_GRS_BASE_URL,
    LP_METADATA_CSV,
    LP_MISSION_PAGE_URL,
    LOW_ALTITUDE_START,
    fetch_document,
    LPGrsDay,
    LPGrsProduct,
    build_orbit_metadata,
    doy_to_date,
    download_products,
    filter_products,
    list_grs_products,
    load_orbit_metadata,
    read_grs_day,
)
from .ns import (
    NS_BASE_URL,
    NS_EPOCH,
    NS_CADENCES,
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
from .moon import (
    LUNAR_LANDMARKS,
    R_MOON_KM,
    lonlat_to_xyz,
    xyz_to_lonlat,
    sphere_mesh,
    graticule_traces,
    default_texture_path,
    load_texture_intensity,
    moon_figure,
)

__all__ = [
    "LPGrsMission",
    "PERIODS",
    "PixelTable",
    "build_mission_cache",
    "compare_level1",
    "energy_scale",
    "fit_orientation",
    "height_factor",
    "line_centroid",
    "moon_solid_angle",
    "reduce_pixels",
    "track_colour",
    "ABUNDANCE_ELEMENTS",
    "ABUNDANCE_RESOLUTIONS",
    "LP_ABUNDANCE_BASE_URL",
    "abundance_grid",
    "download_abundance",
    "read_abundance",
    "LOLA_BASE_URL",
    "LOLA_RESOLUTIONS",
    "download_lola_dem",
    "elevation_grid",
    "read_lola_dem",
    "lola_map",
    "data_root",
    "LunarMap",
    "LP_SPECIAL",
    "read_special",
    "read_fast_spectra",
    "read_level1_rates",
    "read_level1_spectra",
    "KAGUYA_PRODUCTS",
    "download_kaguya",
    "read_kaguya",
    "read_lp_mag",
    "read_lp_mag_vector",
    "read_crustal_field",
    "download_gcp",
    "tbol_cube",
    "diurnal_maps",
    "local_time_curve",
    "search_m3",
    "download_strip",
    "open_envi",
    "strip_points",
    "grid_points",
    "plot_map",
    "gallery",
    "scatter_compare",
    "LP_DATA_DIR",
    "LP_DOCUMENTS",
    "LP_GRS_BASE_URL",
    "LP_MISSION_PAGE_URL",
    "fetch_document",
    "LP_METADATA_CSV",
    "LOW_ALTITUDE_START",
    "build_orbit_metadata",
    "load_orbit_metadata",
    "LPGrsDay",
    "LPGrsProduct",
    "doy_to_date",
    "download_products",
    "filter_products",
    "list_grs_products",
    "read_grs_day",
    "NS_BASE_URL",
    "NS_EPOCH",
    "continuous_doy",
    "NS_CADENCES",
    "NS_KINDS",
    "NS_PHASES",
    "NS_PRODUCTS",
    "NS_STATISTICS",
    "LPNsData",
    "NSProduct",
    "download_ns",
    "neutron_bins",
    "neutron_map",
    "ns_product",
    "read_ns",
    "region_stats",
    "zonal_profile",
    "LUNAR_LANDMARKS",
    "R_MOON_KM",
    "lonlat_to_xyz",
    "xyz_to_lonlat",
    "sphere_mesh",
    "graticule_traces",
    "default_texture_path",
    "load_texture_intensity",
    "moon_figure",
]
