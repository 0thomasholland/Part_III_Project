# Report figures

The script behind each figure included in the report. Paths are relative to `work/` unless stated. The `report-2026-06` tag marks the code as it was when the report was last updated.

## Main text

| Figure | Script | Notes |
| --- | --- | --- |
| `ssh_vs_sl` | `poster/Figures/ssh_sl.svg` | Drawn by hand |
| `explainer` | `poster/Figures/sea_level_fingerprint_explainer.svg` | Drawn by hand |
| `04_variability_fields_side_by_side`, `04_variable_fields_thickness_load_polar_grid` | `99_plotting/04_ice_and_firn_plots.py` | |
| `03_Ocean_Dynamics_cell_2_01` to `cell_4_01` | `99_plotting/03_ocean_dynamics_plots.py` | |
| `major_source_altimetry_errors_scalar` | `01_major_source/major_source_plt_scalar.py` | Data from `major_source_scalar.py`, tracked |
| `10_ssh_expectations` | `99_plotting/10_ssh_combined.py` | |
| `6-1` to `6-11` | `99_plotting/06_simple_inversion_plots.py` | |
| `z_score_comparison_contour_b`, `z_score_comparison_kde` | `07_implementing_inversion/error/single case/no_shift_plots.py` | Data tracked in `master_results.csv` |
| `ridge_kde_all_z_score` | `07_implementing_inversion/error/sensitivity_runner/sensitivity_plots.py` | Data not in the current tree, see below |
| `double_distribution_66_80` | `00_whole_ice_sheets/all_ice_plt.py` | Data not in the current tree, see below |
| `9-1_true_fields`, `9-3_posterior_mean_maps` | `99_plotting/09_truth_prior_cross_test_plots.py` | |
| `joint_precon_grace_6panel` | `14_grace_joint_inversion/joint_precon_grace.py` | No random seed, so a rerun gives a different example |
| `knockout_grace_gmsl_bivariate_overlay` | `14_grace_joint_inversion/knockout_test.py` | |

## Title page and supplementary material

| Figure | Script | Notes |
| --- | --- | --- |
| `z_score_comparison_contour_a` | Unknown | No script in the repository writes this file. `no_shift_plots.py` makes the similar `contour_b` |
| `joint_precon_grace_ice_firn_gmsl_covariance` | `14_grace_joint_inversion/joint_precon_grace.py` | No random seed |
| `7-0` to `7-3` | `99_plotting/07_inversion_sensitivity_plots.py` | |
| `9-2_posterior_gmsl_pdfs` | `99_plotting/09_truth_prior_cross_test_plots.py` | |
| `knockout_grace_component_grid` | `14_grace_joint_inversion/knockout_test.py` | |

## Data not in the current tree

- **`ridge_kde_all_z_score`** reads `master_results_wide.csv`, which was removed in commit `3497555`. To restore that version, which is probably the one used:

  ```bash
  cd work/07_implementing_inversion/error/sensitivity_runner
  git show 3497555^:./master_results_wide.csv > master_results_wide.csv
  ```

- **`double_distribution_66_80`** reads two `.npz` files made by `determinant/all_ice_det.py` and `gaussian/all_ice_gauss_latitudes.py`, both in `00_whole_ice_sheets`. Run each from its own folder first.
