"""Rebuild every lunar-maps figure from the archives, in order.

    python analysis/lunar/reproduce.py             # tables, figures, manifests
    python analysis/lunar/reproduce.py --download  # fetch the heavy sets first
    python analysis/lunar/reproduce.py phase0/42_level1_terrane_spectra
    python analysis/lunar/reproduce.py --list      # figure -> command
    python analysis/lunar/reproduce.py --check     # every figure is indexed

Each step runs one of the scripts beside this file in its own process, which is
exactly what running it by hand does: the scripts are the standalone record,
this file is only the order and the index.

Data: the light sets (LP special products, Level 1, Kaguya, LP MAG, Hood 2021,
LOLA) are fetched by the wara readers on first use. The heavy ones are fetched
only with --download: the LP-GRS RDR (5.2 GB, for figs 43, 44 and 70), Diviner
GCP (2.8 GB, figs 60-62 and the Diviner globes) and the M3 Reiner Gamma strip
(figs 30-32, `reiner_m3_field_3d`). All go to wara's
data_root (data-path.txt). 3D figures need the `3d` extra (pyvista); the
Level-1 figures need the `lunar` extra (cdflib).

Phases A and B read the mission cache, which build_mission.py makes from the RDR
(3 min, 2.6 GB); it is rebuilt whenever a phase-A or -B figure is asked for. The
BGO response that phase B's sensitivity uses is in the library
(lp_lines.BGO_PHOTOPEAK); phaseB_bgo_response.py remakes it with MCNP through
mcstudio, and is not run from here because it needs MCNP. Neither is
phaseB_model_spectra.py, the MCNP spectra of Th, U and K behind B10-B13: those
figures say so and are skipped until its model_spectra.npz is on the data drive.
Phase C's figures read phaseC_angular_response.py's MCNP table
(angular_response.json), phaseC_gcr_field.py's (gcr_field.npz) and
phaseC_gcr_direct.py's (gcr_direct.npz), phaseC_basis.py's (basis.npz) and
phaseC_veto_tracks.py's runs, which are likewise not run from here; C02-C10
also read the mission cache. Phase D's figures read the MCNP of
phaseD_emulator_runs.py (the emulator library, ~4 h) and
phaseD_cascade_tracks.py, not run from here either. Phase E's read the fits
of phaseE_spectra.py, phaseE_basis.py and phaseE_unmix.py (~20 min, after
phase D), which this script does not run.

Numbers quoted in docs/lunar-maps/notes.md come from these figures' scripts or
from the library calls the notes name beside them.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = HERE.parents[1] / "docs" / "lunar-maps" / "figures"

#: Heavy downloads, in the order they are needed. Safe to re-run: kept files stay.
DOWNLOADS = [["fetch_lp_rdr.py"], ["fetch_diviner.py"], ["fetch_m3_reiner.py"]]

#: Figure stem -> the command that writes it (script plus section).
FIGURES = {
    **dict.fromkeys(
        ["phase0/01_lp_neutron_rates", "phase0/02_lp_5deg_abundances", "phase0/03_lp_2deg_products",
         "phase0/04_lp_halfdeg_maps", "phase0/05_lp_hydrogen_poles", "phase0/06_lp_alphas"],
        ("phase0_figures.py", "special")),
    **dict.fromkeys(["phase0/07_fast_spectra_maps", "phase0/08_fast_spectra_regions"],
                    ("phase0_figures.py", "fast")),
    **dict.fromkeys(
        ["phase0/10_kaguya_nuclide_maps", "phase0/11_kaguya_line_rates", "phase0/12_kaguya_offset_sign",
         "phase0/13_lp_vs_kaguya_scatter", "phase0/14_lp_kaguya_th_difference"],
        ("phase0_figures.py", "kaguya")),
    "phase0/15_level5_vs_special": ("phase0_figures.py", "level5"),
    **dict.fromkeys(
        ["phase0/20_lp_mag_total", "phase0/21_lp_mag_components", "phase0/22_lp_mag_counts",
         "phase0/23_mag_vs_thorium_mollweide", "phase0/24_mag_closeups"],
        ("phase0_figures.py", "mag")),
    **dict.fromkeys(
        ["phase0/25_crustal_field_components", "phase0/26_crustal_field_hillshade",
         "phase0/50_lola_and_th_hillshade"],
        ("phase0_figures.py", "lola")),
    "phase0/30_m3_reiner_strip": ("phase0_m3.py", "quicklook"),
    "phase0/31_m3_reiner_spectra": ("phase0_m3.py", "spectra"),
    "phase0/32_m3_reiner_vs_field": ("phase0_m3.py", "field"),
    "phase0/3d/reiner_m3_field_3d": ("phase0_m3.py", "3d"),
    **dict.fromkeys(
        ["phase0/40_level1_window_vs_team", "phase0/41_level1_window_maps",
         "phase0/42_level1_terrane_spectra", "phase0/43_level1_spike_diagnosis"],
        ("phase0_figures.py", "level1")),
    "phase0/44_level1_low_overflow_spill": ("phase0_figures.py", "overflow"),
    **dict.fromkeys(
        ["phase0/60_diviner_diurnal_maps", "phase0/61_diviner_polar_max", "phase0/62_diviner_local_time",
         "phase0/3d/diviner_max_nearside", "phase0/3d/diviner_max_south_pole"],
        ("phase0_late.py", "diviner")),
    "phase0/70_rdr_coverage_altitude": ("phase0_late.py", "rdr"),
    "phase0/3d/th_nearside_relief": ("phase0_3d.py", "th_nearside"),
    "phase0/3d/feo_nearside_relief": ("phase0_3d.py", "feo_nearside"),
    "phase0/3d/th_spa_relief": ("phase0_3d.py", "th_spa"),
    **dict.fromkeys(["phase0/3d/th_lp_globe", "phase0/3d/th_kaguya_globe"],
                    ("phase0_3d.py", "kaguya_vs_lp")),
    **dict.fromkeys(["phase0/3d/field_spa_arrows", "phase0/3d/field_reiner_gamma_arrows"],
                    ("phase0_3d.py", "field")),
    **dict.fromkeys(["phase0/3d/reiner_terrain_feo", "phase0/3d/reiner_terrain_field"],
                    ("phase0_3d.py", "reiner")),
    # phase A (needs the mission cache: build_mission.py)
    "phaseA/A01_coverage": ("phaseA_figures.py", "coverage"),
    "phaseA/A02_gain_line_centroids": ("phaseA_figures.py", "gain"),
    "phaseA/A03_gcr_monitor": ("phaseA_figures.py", "gcr"),
    "phaseA/A04_altitude": ("phaseA_figures.py", "altitude"),
    "phaseA/A05_level1_reproduction": ("phaseA_figures.py", "level1"),
    "phaseA/A06_orientation": ("phaseA_figures.py", "orientation"),
    "phaseA/A07_orientation_maps": ("phaseA_figures.py", "maps"),
    "phaseA/A08_period_consistency": ("phaseA_figures.py", "consistency"),
    **dict.fromkeys(["phaseA/3d/tracks_high_gcr", "phaseA/3d/tracks_low_altitude"],
                    ("phaseA_figures.py", "tracks3d")),
    # phase B (needs the mission cache; B01 also reads phaseB_bgo_response.py's
    # MCNP table when it is on the data drive, and draws without it otherwise)
    "phaseB/B01_bgo_response": ("phaseB_figures.py", "response"),
    "phaseB/B02_contrast_fit": ("phaseB_figures.py", "contrast"),
    "phaseB/B03_th_region_scan": ("phaseB_figures.py", "regionscan"),
    "phaseB/B04_th_maps": ("phaseB_figures.py", "maps"),
    "phaseB/B05_k_maps": ("phaseB_figures.py", "maps"),
    **dict.fromkeys(["phaseB/B06_scatter", "phaseB/B09_kaguya"], ("phaseB_figures.py", "scatter")),
    "phaseB/B07_landing_sites": ("phaseB_figures.py", "sites"),
    "phaseB/B08_globe_th": ("phaseB_figures.py", "globe"),
    "phaseB/B10_orbit_flux": ("phaseB_figures.py", "orbitflux"),
    "phaseB/B11_model_spectra": ("phaseB_figures.py", "modelspectra"),
    "phaseB/B12_contrast_vs_model": ("phaseB_figures.py", "datamodel"),
    "phaseB/B13_full_spectra": ("phaseB_figures.py", "fullspectra"),
    "phaseB/B14_iron_background": ("phaseB_figures.py", "ironbackground"),
    "phaseB/B15_instrumental_k": ("phaseB_figures.py", "instrumentk"),
    "phaseC/C01_angular_response": ("phaseC_figures.py", "angular"),
    "phaseC/C02_orientation_model": ("phaseC_figures.py", "orientation"),
    "phaseC/C03_lunar_field": ("phaseC_figures.py", "gcrfield"),
    "phaseC/C04_band_asymmetry": ("phaseC_figures.py", "bands"),
    "phaseC/C05_direct_cosmic_rays": ("phaseC_figures.py", "direct"),
    "phaseC/C06_fine_response": ("phaseC_figures.py", "response"),
    "phaseC/C07_leakage_by_producer": ("phaseC_figures.py", "leakage"),
    "phaseC/C08_accepted_bases": ("phaseC_figures.py", "bases"),
    "phaseC/C09_line_windows": ("phaseC_figures.py", "windows"),
    "phaseC/C10_sensitivity": ("phaseC_figures.py", "sensitivity"),
    "phaseC/C11_veto_tracks_3d": ("phaseC_figures.py", "veto3d"),
    "phaseC/C12_veto_deposits": ("phaseC_figures.py", "vetofates"),
    # phase D (D01-D03 need Diviner GCP and LP-NS; D04-D07 read
    # phaseD_emulator_runs.py's MCNP library, D08 phaseD_cascade_tracks.py's runs)
    "phaseD/D01_temperature_at_depth": ("phaseD_figures.py", "temperature"),
    "phaseD/D02_ice_stability": ("phaseD_figures.py", "ice"),
    "phaseD/D03_epithermal_vs_cold_traps": ("phaseD_figures.py", "htest"),
    "phaseD/D04_emulator_library": ("phaseD_figures.py", "library"),
    "phaseD/D05_emulator_loo": ("phaseD_figures.py", "loo"),
    "phaseD/D06_neutron_inversions": ("phaseD_figures.py", "inversion"),
    "phaseD/D07_inversion_checks": ("phaseD_figures.py", "inversioncheck"),
    "phaseD/D08_cascade_cutaway": ("phaseD_figures.py", "cascade"),
    # phase E (read phaseE_unmix.py's fits, which read phaseE_spectra.py's pixel
    # spectra, phaseE_basis.py's refolded bases and phase D's emulator)
    "phaseE/E01_pixel_fits": ("phaseE_figures.py", "pixel"),
    "phaseE/E02_unmixed_maps": ("phaseE_figures.py", "maps"),
    "phaseE/E03_against_level5": ("phaseE_figures.py", "scatter"),
    "phaseE/E04_non_lunar": ("phaseE_figures.py", "background"),
    "phaseE/E05_robustness_and_sites": ("phaseE_figures.py", "robustness"),
    "phaseE/E06_non_highland_excess": ("phaseE_figures.py", "excess"),
}

#: Figures that read the RDR record table (rdr_table.py); it is built first
#: when any is asked for. Figs 43 and 70 read the RDR days directly.
NEEDS_TABLE = {"phase0/44_level1_low_overflow_spill"}


def on_disk():
    """Figure stems present under figures/ (PNG), relative, without suffix."""
    return {p.relative_to(FIGS).with_suffix("").as_posix()
            for p in FIGS.rglob("*.png")}


def plan(names):
    """The commands that rebuild *names* (all figures if empty), each once, in order."""
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        sys.exit(f"not an indexed figure: {', '.join(unknown)} (see --list)")
    wanted = names or list(FIGURES)
    steps = [["rdr_table.py"]] if set(wanted) & NEEDS_TABLE else []
    if any(FIGURES[n][0] in ("phaseA_figures.py", "phaseB_figures.py", "phaseC_figures.py")
           for n in wanted):
        steps.append(["build_mission.py"])
    for name in wanted:
        if FIGURES[name] not in steps:
            steps.append(FIGURES[name])
    return steps


def run(cmd):
    t0 = time.time()
    print(f"== {' '.join(cmd)}", flush=True)
    subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], check=True)
    print(f"   {time.time() - t0:.0f} s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figures", nargs="*", help="figure stems (default: all)")
    ap.add_argument("--download", action="store_true",
                    help="fetch the heavy datasets first")
    ap.add_argument("--list", action="store_true", help="print figure -> command")
    ap.add_argument("--check", action="store_true",
                    help="fail if a figure on disk is not indexed, or vice versa")
    ap.add_argument("--no-provenance", action="store_true",
                    help="skip rewriting the SHA-256 manifests")
    args = ap.parse_args(argv)

    if args.list:
        for name, cmd in FIGURES.items():
            print(f"{name:34s} python analysis/lunar/{' '.join(cmd)}")
        return
    if args.check:
        disk = on_disk()
        orphans, missing = sorted(disk - set(FIGURES)), sorted(set(FIGURES) - disk)
        for n in orphans:
            print("no script indexed for", n)
        for n in missing:
            print("indexed but not on disk:", n)
        sys.exit(1 if orphans or missing else 0)

    t0 = time.time()
    for cmd in (DOWNLOADS if args.download else []) + plan(args.figures):
        run(cmd)
    if not args.figures and not args.no_provenance:
        run(["provenance.py"])
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
