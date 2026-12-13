# Lunar maps: analysis scripts

Every figure in `docs/lunar-maps/figures/` is written by a script here; the lab notes
(`docs/lunar-maps/notes.md`) describe each one. The figures are not tracked in git:
regenerate them with `reproduce.py`. The scripts are standalone: run one
by hand, or run all of them in order with `reproduce.py`.

```
python analysis/lunar/reproduce.py --download   # first time: fetch the heavy sets
python analysis/lunar/reproduce.py              # tables, every figure, manifests
python analysis/lunar/reproduce.py phase0/42_level1_terrane_spectra
python analysis/lunar/reproduce.py --check      # every figure on disk is indexed
```

Needs wara with the `lunar` extra (cdflib, Level-1 CDFs) and the `3d` extra
(pyvista, everything under `3d/`). Data go to wara's `data_root()`, chosen from
`data-path.txt`. The light sets download on first use. The heavy ones download
only with `--download` (or through the `fetch_*` scripts):

| Dataset | Size | Figures |
|---|---|---|
| LP-GRS RDR | 5.2 GB | 43, 44, 70 |
| Diviner GCP | 2.8 GB | 60–62, Diviner globes |
| M3 Reiner Gamma strip | — | 30–32, `reiner_m3_field_3d` |

| Script | What it does |
|---|---|
| `fetch_lp_rdr.py`, `fetch_diviner.py`, `fetch_m3_reiner.py` | heavy downloads; safe to re-run |
| `rdr_table.py` | per-record RDR summary (`record_table.npz`), read by fig 44 |
| `build_mission.py [--force]` | the mission cache (2.6 GB memmap) every phase-A figure reads |
| `phaseA_figures.py [section…]` | phase A: what the RDR carries, Level-1 reproduction, orientation, tracks in 3D |
| `phase0_figures.py [section…]` | 2D figures 01–26, 40–44, 50 |
| `phase0_m3.py [section…]` | M3 figures 30–32 and the M3 3D view |
| `phase0_late.py diviner\|rdr` | Diviner figures 60–62 and globes, RDR fig 70 |
| `phase0_3d.py [section…]` | 3D globes and terrain blocks |
| `provenance.py [set…]` | SHA-256 manifests in `docs/lunar-maps/provenance/` |
| `reproduce.py` | the order, and the index below |

## Figure index

| Figure (`docs/lunar-maps/figures/`) | Command (`python analysis/lunar/…`) |
|---|---|
| `phase0/01_lp_neutron_rates` | `phase0_figures.py special` |
| `phase0/02_lp_5deg_abundances` | `phase0_figures.py special` |
| `phase0/03_lp_2deg_products` | `phase0_figures.py special` |
| `phase0/04_lp_halfdeg_maps` | `phase0_figures.py special` |
| `phase0/05_lp_hydrogen_poles` | `phase0_figures.py special` |
| `phase0/06_lp_alphas` | `phase0_figures.py special` |
| `phase0/07_fast_spectra_maps` | `phase0_figures.py fast` |
| `phase0/08_fast_spectra_regions` | `phase0_figures.py fast` |
| `phase0/10_kaguya_nuclide_maps` | `phase0_figures.py kaguya` |
| `phase0/11_kaguya_line_rates` | `phase0_figures.py kaguya` |
| `phase0/12_kaguya_offset_sign` | `phase0_figures.py kaguya` |
| `phase0/13_lp_vs_kaguya_scatter` | `phase0_figures.py kaguya` |
| `phase0/14_lp_kaguya_th_difference` | `phase0_figures.py kaguya` |
| `phase0/15_level5_vs_special` | `phase0_figures.py level5` |
| `phase0/20_lp_mag_total` | `phase0_figures.py mag` |
| `phase0/21_lp_mag_components` | `phase0_figures.py mag` |
| `phase0/22_lp_mag_counts` | `phase0_figures.py mag` |
| `phase0/23_mag_vs_thorium_mollweide` | `phase0_figures.py mag` |
| `phase0/24_mag_closeups` | `phase0_figures.py mag` |
| `phase0/25_crustal_field_components` | `phase0_figures.py lola` |
| `phase0/26_crustal_field_hillshade` | `phase0_figures.py lola` |
| `phase0/50_lola_and_th_hillshade` | `phase0_figures.py lola` |
| `phase0/30_m3_reiner_strip` | `phase0_m3.py quicklook` |
| `phase0/31_m3_reiner_spectra` | `phase0_m3.py spectra` |
| `phase0/32_m3_reiner_vs_field` | `phase0_m3.py field` |
| `phase0/3d/reiner_m3_field_3d` | `phase0_m3.py 3d` |
| `phase0/40_level1_window_vs_team` | `phase0_figures.py level1` |
| `phase0/41_level1_window_maps` | `phase0_figures.py level1` |
| `phase0/42_level1_terrane_spectra` | `phase0_figures.py level1` |
| `phase0/43_level1_spike_diagnosis` | `phase0_figures.py level1` |
| `phase0/44_level1_low_overflow_spill` | `phase0_figures.py overflow` |
| `phase0/60_diviner_diurnal_maps` | `phase0_late.py diviner` |
| `phase0/61_diviner_polar_max` | `phase0_late.py diviner` |
| `phase0/62_diviner_local_time` | `phase0_late.py diviner` |
| `phase0/3d/diviner_max_nearside` | `phase0_late.py diviner` |
| `phase0/3d/diviner_max_south_pole` | `phase0_late.py diviner` |
| `phase0/70_rdr_coverage_altitude` | `phase0_late.py rdr` |
| `phase0/3d/th_nearside_relief` | `phase0_3d.py th_nearside` |
| `phase0/3d/feo_nearside_relief` | `phase0_3d.py feo_nearside` |
| `phase0/3d/th_spa_relief` | `phase0_3d.py th_spa` |
| `phase0/3d/th_lp_globe` | `phase0_3d.py kaguya_vs_lp` |
| `phase0/3d/th_kaguya_globe` | `phase0_3d.py kaguya_vs_lp` |
| `phase0/3d/field_spa_arrows` | `phase0_3d.py field` |
| `phase0/3d/field_reiner_gamma_arrows` | `phase0_3d.py field` |
| `phase0/3d/reiner_terrain_feo` | `phase0_3d.py reiner` |
| `phase0/3d/reiner_terrain_field` | `phase0_3d.py reiner` |
| `phaseA/A01_coverage` | `phaseA_figures.py coverage` |
| `phaseA/A02_gain_line_centroids` | `phaseA_figures.py gain` |
| `phaseA/A03_gcr_monitor` | `phaseA_figures.py gcr` |
| `phaseA/A04_altitude` | `phaseA_figures.py altitude` |
| `phaseA/A05_level1_reproduction` | `phaseA_figures.py level1` |
| `phaseA/A06_orientation` | `phaseA_figures.py orientation` |
| `phaseA/A07_orientation_maps` | `phaseA_figures.py maps` |
| `phaseA/A08_period_consistency` | `phaseA_figures.py consistency` |
| `phaseA/3d/tracks_high_gcr` | `phaseA_figures.py tracks3d` |
| `phaseA/3d/tracks_low_altitude` | `phaseA_figures.py tracks3d` |

When you add a figure, add it to `FIGURES` in `reproduce.py`; `--check` fails until
you do.
