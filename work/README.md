# Experiments

Research scripts, numbered roughly in the order they were developed. They are not a single pipeline.

| Directory | Topic |
| --- | --- |
| `00_whole_ice_sheets` | Proxy error for all ice sheets together |
| `01_major_source` | Proxy error for each ice sheet |
| `02_altimetry_resolution` | Effect of altimetry spacing |
| `03_major_source_mixing` | Proxy error for mixtures of sources |
| `04_other_signal_effects` | Ocean dynamic topography |
| `06_altimetry_sampling` | Satellite-style sampling of gridded fields |
| `07_implementing_inversion` | Ice-only inversion of synthetic and observed altimetry, the 261 twin experiments (`error/single case`) and [sensitivity runs](07_implementing_inversion/error/sensitivity_runner/README.md) |
| `09_ice_depth_profiles` | Ice density profiles |
| `10_time_series_inversion` | Inversion of an altimetry time series |
| `11_realistic_ice` | Thickness-dependent ice and firn priors |
| `12_gmsl_averaging_comparison` | Methods of averaging sea level over the ocean |
| `14_grace_joint_inversion` | Joint inversion with GRACE, and tests with each data source removed |
| `15_regional_comparison` | Joint inversion compared between Greenland and Antarctica |
| `99_data_set_generators` | [Altimetry download and processing](99_data_set_generators/README.md) |
| `99_plotting` | Report figures exported from the notebooks |
| `figure_generation` | Poster figures |
| `supervisor_examples` | Random field examples from David Al-Attar |

`archive/` holds experiments that later work replaced. They keep their original numbers:

| Directory | Topic |
| --- | --- |
| `05_learning_inversions` | Small `pygeoinf` examples |
| `08_joint_inversion`, `08a_small_joint_inversion` | Joint inversion with tide gauges, replaced by 14 |
| `13_knockout_test` | Tests with each data source removed, using tide gauges, replaced by the version in 14 |

## Running a script

Most scripts read and write files relative to the current directory, so run each from its own folder:

```bash
cd work/12_gmsl_averaging_comparison
uv run python gmsl_averaging_comparison.py
```

This example takes about a minute and saves two PDFs in the same folder.

- Many scripts save to a `figs/`, `figs1/` or `figures/` folder that must already exist.
- The high-resolution inversions are slow.
- Scripts that use observed altimetry need [a separate download](99_data_set_generators/README.md).
